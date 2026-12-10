"""Compressed state-format pages with the standard SGLang pool API."""
import torch
from stepquant.formats import DUAL_MX_WIDE_FORMATS, MX_WIDE_FORMATS
from .pool import PackedStatePool
from .formats import codec, decode, codec_rows
from .fused import rows_kernel
from . import floating, microscale


def format_layout(plan, value_dim, spec):
    if spec.kind in ('micro', 'mx_wide', 'dual_mx_wide'):
        groups = plan.bits.numel() * (value_dim // spec.group_size)
        extra = 2 * plan.bits.shape[0] * value_dim if spec.kind == 'dual_mx_wide' else 0
        return [], [], [], groups * (spec.group_size * spec.bits // 8 + 1) + extra
    offsets, rows, columns = [], [], []
    cursor = 0
    for b in plan.bits.cpu().flatten().tolist():
        if b==16:cursor=(cursor+1)//2*2
        offsets.append(cursor)
        cursor += value_dim * b // 8
    cursor = (cursor + 3) // 4 * 4
    floating = spec.kind in ('fp32', 'bf16')
    dual = spec.kind == 'dsq'
    for b in plan.bits.cpu().flatten().tolist():
        rows.append(cursor if b!=16 and not floating else -1)
        cursor += 0 if floating or b==16 else (2 if dual else value_dim // spec.group_size * 4)
    cursor=(cursor+3)//4*4
    for _ in range(plan.bits.shape[0]):
        columns.append(cursor)
        cursor += value_dim * 4 if dual else 0
    return offsets, rows, columns, cursor


class FormatStatePool(PackedStatePool):
    def __init__(self, plan, slots, value_dim, spec, writeback_stream=None, layout=None):
        if writeback_stream is not None:
            raise ValueError('these fused formats require synchronous writeback')
        allowed=(spec.bits,)
        if not torch.isin(plan.bits,torch.tensor(allowed,device=plan.bits.device)).all():
            raise ValueError(f'precision map incompatible with {spec.name}')
        self.plan, self.spec = plan, spec
        self.heads, self.keys = plan.bits.shape
        self.values, self.device = value_dim, plan.bits.device
        if spec.kind == 'dual_mx_wide':
            raise ValueError('use DualMXWidePool for dual_mx_wide formats')
        self.mx_dtype = MX_WIDE_FORMATS.get(spec.name)
        if spec.name == 'mxfp4' and plan.architecture == 'gdn' and self.keys == 128 and value_dim == 128 and 1 <= self.heads <= 65535 and slots >= 1:
            self.mx_dtype = 'e2m1'
        if self.mx_dtype and (plan.architecture != 'gdn' or self.keys != 128 or value_dim != 128 or
                              not 1 <= self.heads <= 65535 or slots < 1):
            raise ValueError('Gluon MXFP4/MXFP6/MXFP8 requires GDN K=V=128, 1..65535 heads and a reserved slot zero')
        if spec.kind in ('micro', 'mx_wide', 'bf16') and self.heads*self.keys*value_dim > 2**31-1:
            raise ValueError('state exceeds 32-bit in-page indexing limit')
        if self.device.type != 'cuda':
            raise ValueError('fused format pool requires CUDA')
        if self.keys & (self.keys-1) or value_dim & (value_dim-1) or value_dim % 4:
            raise ValueError('key/value dimensions must be powers of two, value >= 4')
        self.micro = spec.kind in ('micro', 'mx_wide')
        if self.micro and torch.cuda.get_device_capability(self.device)[0] < 10:
            raise ValueError('native microscaled state requires Blackwell or newer')
        if spec.kind == 'dsq' and self.keys > 128:
            raise ValueError('dual-axis g128 requires key_dim <=128')
        if spec.kind not in ('dsq', 'fp32', 'bf16') and value_dim % spec.group_size:
            raise ValueError('group size must divide value dimension')
        if spec.name == 'mxfp4_mma' and self.keys < 16:
            raise ValueError('MMA projection requires key dimension >= 16')
        if (self.micro or spec.kind == 'bf16') and layout is not None and layout != format_layout(plan, value_dim, spec):
            raise ValueError('experimental format requires canonical layout')
        offsets, rows, columns, self.page_bytes = format_layout(plan, value_dim, spec) if layout is None else layout
        self.offsets = torch.tensor(offsets, device=self.device, dtype=torch.int32)
        self.rows = torch.tensor(rows, device=self.device, dtype=torch.int32)
        self.columns = torch.tensor(columns, device=self.device, dtype=torch.int32)
        self.bits = plan.bits.to(torch.int32).contiguous()
        self.impact = plan.impact.float().contiguous()
        self.data = torch.zeros(slots, self.page_bytes, device=self.device, dtype=torch.uint8)
        self.floating = spec.kind in ('fp32', 'bf16')
        dtype = torch.bfloat16 if spec.kind == 'bf16' else torch.float32
        self.float_data = self.data.view(dtype) if self.floating else None
        self.pending = False
        # Optional overrides for offline tuning, never autotune on decode.
        self.mx_lanes, self.mx_warps, self.mx_split_v = None, None, None
        self.dual=spec.kind == "dsq"
        self.tile=value_dim if spec.kind == "dsq" else min(value_dim,max(32,spec.group_size))
        width=spec.bits
        self.kw = dict(PAGE=self.page_bytes, H=self.heads, K=self.keys, V=value_dim,
                       GROUP=spec.group_size, KIND=spec.kind,
                        TILE=self.tile, WIDTH=width, num_warps=8 if self.tile>=128 else 4, enable_fp_fusion=False)

    def mx_config(self, batch):
        if self.mx_lanes is not None and self.mx_warps is not None:
            return self.mx_lanes, self.mx_warps, bool(self.mx_split_v)
        if self.spec.bits == 4:
            ctas = batch * self.heads * (self.values // 32)
            if ctas <= 64:
                return 8, 4, False
            if ctas <= 1536:
                return 2, 2, True
            return 2, 1, False
        fp6 = self.spec.bits == 6
        if batch == 1:
            return 8, 4, False
        if fp6:
            return 2, 2, False
        return (4, 2, False) if batch <= 16 else (2, 2, True)

    def _mx_slots(self, slots):
        if slots.device != self.device or slots.ndim != 1 or slots.dtype not in (torch.int32,torch.int64):
            raise ValueError('MX slots must be a one-dimensional int32/int64 tensor on the pool device')
        return slots.contiguous()

    def clear(self, slots):
        if self.mx_dtype:
            slots = self._mx_slots(slots)
            slots = slots[(slots > 0) & (slots < self.data.shape[0])]
        super().clear(slots)

    def copy(self, source, destination):
        if self.mx_dtype:
            source,destination = self._mx_slots(source),self._mx_slots(destination)
            source,destination = torch.broadcast_tensors(source,destination)
            valid = (source > 0) & (source < self.data.shape[0]) & (destination > 0) & (destination < self.data.shape[0])
            source,destination = source[valid],destination[valid]
        super().copy(source,destination)

    def encode(self, state, slots):
        self.wait()
        slots = self._mx_slots(slots) if self.mx_dtype else slots.contiguous()
        if self.mx_dtype and (state.device != self.device or state.dtype not in (torch.float16,torch.bfloat16,torch.float32)):
            raise ValueError('MX state must be FP16/BF16/FP32 on the pool device')
        if state.shape != (slots.numel(), self.heads, self.keys, self.values):
            raise ValueError('state shape mismatch')
        if slots.numel():
            if self.micro:
                self._micro_codec(state.contiguous(),slots,True)
                return
            if self.floating:
                self._float_codec(state.contiguous(),slots,True)
                return
            if self.dual:
                self._dual_writeback(state.contiguous(),slots)
                return
            self._group_codec(state.contiguous(),slots,True)

    def decode(self, slots):
        self.wait()
        slots = self._mx_slots(slots) if self.mx_dtype else slots.contiguous()
        state = torch.empty((slots.numel(), self.heads, self.keys, self.values), device=self.device, dtype=torch.float32)
        if slots.numel():
            if self.micro:self._micro_codec(state,slots,False)
            elif self.floating:self._float_codec(state,slots,False)
            elif not self.dual:self._group_codec(state,slots,False)
            else:codec[(slots.numel(), self.heads, self.values//self.tile)](*self._args(), slots, state, ENCODE=False, **self.kw)
        return state

    def step(self, q, k, v, g, beta, slots, *, normalize=False, scale=1., a_log=None, dt_bias=None):
        slots = self._mx_slots(slots) if self.mx_dtype else slots.contiguous()
        if self.mx_dtype and any(t is not None and (t.device != self.device or t.dtype not in (torch.float16,torch.bfloat16,torch.float32))
                                 for t in (q,k,v,g,beta,a_log,dt_bias)):
            raise ValueError('MX activations must be FP16/BF16/FP32 on the pool device')
        batch = slots.numel()
        out = torch.empty((batch, self.heads, self.values), device=self.device, dtype=q.dtype)
        if batch:
            gates_per_head = self.keys if self.plan.architecture == 'kda' else 1
            if beta.numel() != batch*self.heads or g.numel() != batch*self.heads*gates_per_head:
                raise ValueError('invalid gate or beta shape')
            if (a_log is None) != (dt_bias is None):
                raise ValueError('raw gates require both a_log and dt_bias')
            if a_log is not None:
                count = self.heads * gates_per_head
                if a_log.numel() != self.heads or dt_bias.numel() != count:
                    raise ValueError('invalid raw gate parameter shape')
                a_log, dt_bias = a_log.contiguous(), dt_bias.contiguous()
            q, k = q.reshape(batch, -1, self.keys), k.reshape(batch, -1, self.keys)
            v = v.reshape(batch, self.heads, self.values)
            if (self.heads % q.shape[1] or q.shape != k.shape or
                any(t.stride(-1) != 1 or (t.shape[1] > 1 and t.stride(1) != t.shape[2]) for t in (q,k,v))):
                raise ValueError('invalid head layout')
            if self.mx_dtype:
                from .mx_wide_gdn import decode as mx_decode
                lanes, warps, split_v = self.mx_config(batch)
                groups = self.heads * (self.values // 32) * self.keys
                align_mod = 2 if self.mx_dtype == 'e2m1' else 4
                aligned = (self.data.data_ptr() % align_mod == 0) and (groups % align_mod == 0)
                mx_decode[(batch,self.heads,self.values//32)](
                    self.data,slots,q,k,v,g.contiguous(),beta.contiguous(),out,a_log,dt_bias,
                    self.heads,q.shape[1],self.keys,self.values,self.mx_dtype,q.stride(0),k.stride(0),v.stride(0),
                    scale,normalize,a_log is not None,self.data.shape[0],LANES=lanes,WARPS=warps,
                    Columns=getattr(self,'column_data',None),
                    Impact=self.impact if hasattr(self,'column_data') else None,
                    InvImpact=getattr(self,'inv_impact',None),
                    DUAL=hasattr(self,'column_data'),
                    SPLIT_V=split_v,
                    ALIGNED=aligned,
                    num_warps=warps,enable_fp_fusion=False)
                return out
            if self.micro and self.spec.name != 'mxfp4_mma' and self.plan.architecture == 'gdn' and self.keys == 128:
                from .blackwell_pairs import decode as pair_decode
                group = self.spec.group_size
                pair_decode[(batch,self.heads,self.values//group)](
                    self.data,slots,q,k,v,g.contiguous(),beta.contiguous(),out,a_log,dt_bias,
                    self.heads,q.shape[1],self.keys,self.values,group,q.stride(0),k.stride(0),v.stride(0),
                    scale,normalize,a_log is not None,enable_fp_fusion=False,num_warps=4,
                    Columns=getattr(self,'column_data',None),Impact=self.impact if hasattr(self,'column_data') else None,
                    DUAL=hasattr(self,'column_data'))
                return out
            if self.floating or self.micro:
                tile=self.spec.group_size if self.micro else min(32,self.values)
                page=self.data if self.micro else self.float_data
                floating.decode[(batch,self.heads,self.values//tile)](page,slots,q,k,v,g.contiguous(),beta.contiguous(),out,a_log,dt_bias,
                    H=self.heads,HK=q.shape[1],K=self.keys,V=self.values,KDA=self.plan.architecture=='kda',
                    NORMALIZE=normalize,RAW_GATES=a_log is not None,SCALE=scale,QS=q.stride(0),KS=k.stride(0),VS=v.stride(0),
                    TILE=tile,MICRO=self.micro,MMA=self.spec.name=='mxfp4_mma',num_warps=4,enable_fp_fusion=False)
                return out
            temporary=torch.empty((batch,self.heads,self.keys,self.values),device=self.device,dtype=torch.float32) if self.dual else None
            decode[(batch, self.heads, self.values//self.tile)](*self._args(), slots, q,k,v,g.contiguous(),beta.contiguous(),out,a_log,dt_bias,
                HK=q.shape[1], KDA=self.plan.architecture=='kda', NORMALIZE=normalize, SCALE=scale,
                RAW_GATES=a_log is not None, QS=q.stride(0),KS=k.stride(0),VS=v.stride(0),
                State=temporary,UPDATE_ONLY=self.dual,**dict(self.kw,num_warps=16 if self.dual else self.kw["num_warps"]))
            if self.dual:self._dual_writeback(temporary,slots,rows_ready=True)
        return out


    def _dual_writeback(self,state,slots,rows_ready=False):
        if not rows_ready:
            rows_kernel[((self.heads*self.keys+7)//8,slots.numel())](state,self.data,self.bits,self.impact,self.offsets,
                self.rows,slots,PAGE=self.page_bytes,H=self.heads,K=self.keys,V=self.values,GROUP=self.values,
                KDA=True,ROWS=8,DSQ=self.spec.kind=='dsq',num_warps=4,enable_fp_fusion=False)
        tile=min(16,self.values)
        kw=dict(self.kw,TILE=tile,num_warps=4)
        codec[(slots.numel(),self.heads,self.values//tile)](*self._args(),slots,state,ENCODE=True,ROW_READY=True,**kw)


    def _micro_codec(self,state,slots,encode):
        if self.mx_dtype:
            from .mx_wide_codec import codec as mx_codec
            mx_codec(self.data,slots,state,self.mx_dtype,encode)
            return
        r, g = min(16, self.keys), self.spec.group_size
        microscale.codec[(slots.numel(),self.heads,self.keys//r*(self.values//g))](
            self.data,slots,state,self.heads,self.keys,self.values,g,r,encode)

    def _float_codec(self,state,slots,encode):
        n=self.heads*self.keys*self.values
        floating.codec[(slots.numel(),(n+1023)//1024)](self.float_data,slots,state,N=n,ENCODE=encode,num_warps=4)


    def _group_codec(self,state,slots,encode):
        rows=min(self.keys,max(1,1024//self.tile))
        codec_rows[(self.heads*self.keys//rows,slots.numel(),self.values//self.tile)](*self._args(),slots,state,
            ENCODE=encode,ROW_BLOCK=rows,**dict(self.kw,num_warps=4))
