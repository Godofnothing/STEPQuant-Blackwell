"""Frozen calibration and held-out recurrent drift on real Qwen3.8 layer-0 inputs.

Only the embedding, first input norm and GDN weights are needed: no hidden-state
approximation or preceding quantized layers. This is not a full-model PPL test.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from bench_formats import make_pool, NATIVE_BACKENDS
from stepquant.formats import DUAL_MX_WIDE_FORMATS, MX_WIDE_FORMATS
from stepquant.calibration import calibrate, _distortions
from stepquant.allocation import allocate_dp
from stepquant.core import lifetime_weight
from stepquant.kernels.pool import packed_layout
from stepquant.quantization import QuantizationPlan
from stepquant.core import impact_factors, row_impact
from stepquant.microscale_reference import fit


class Captured(Exception):
    pass


class FirstLayer:
    def __init__(self, path):
        from safetensors import safe_open
        from transformers import AutoTokenizer, Qwen3_5TextConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet, Qwen3_5RMSNorm
        cfg = Qwen3_5TextConfig(**json.loads((path/'config.json').read_text())['text_config'])
        if cfg.layer_types[0] != 'linear_attention' or cfg.linear_key_head_dim != 128 or cfg.linear_value_head_dim != 128:
            raise ValueError('expected first-layer GDN with K=V=128')
        index = json.loads((path/'model.safetensors.index.json').read_text())['weight_map']
        def load(name):
            name = 'model.language_model.' + name
            with safe_open(str(path/index[name]), framework='pt', device='cpu') as f:
                return f.get_tensor(name).to(device='cuda', dtype=torch.bfloat16)
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.embed = load('embed_tokens.weight')
        self.norm = Qwen3_5RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps).to('cuda', torch.bfloat16)
        self.norm.load_state_dict({'weight': load('layers.0.input_layernorm.weight')})
        self.attn = Qwen3_5GatedDeltaNet(cfg, 0).to('cuda', torch.bfloat16).eval()
        self.attn.load_state_dict({n: load('layers.0.linear_attn.'+n) for n in self.attn.state_dict()})
        self.heads = cfg.linear_num_value_heads
        self.attn.chunk_gated_delta_rule = self.capture

    @staticmethod
    def capture(q, k, v, *, g, beta, use_qk_l2norm_in_kernel, initial_state, **_):
        assert use_qk_l2norm_in_kernel and initial_state is None
        def norm(t):
            t = t.float()
            return t * torch.rsqrt(t.square().sum(-1, keepdim=True)+1e-6)
        ts = (norm(q)*q.shape[-1]**-.5, norm(k), v.float(), g.float(), beta.float())
        raise Captured(tuple(t.transpose(0,1).contiguous() for t in ts))

    def trace(self, ids):
        try:
            self.attn(self.norm(self.embed[ids.cuda()]))
        except Captured as e:
            return e.args[0]
        raise RuntimeError('HF module did not invoke the expected GDN kernel')


def segments(tokenizer, root, split, count, length, seed, skip=0):
    import pyarrow.parquet as pq
    files = sorted(root.glob(f'{split}-*.parquet'))
    if len(files) != 1:
        raise ValueError(f'expected one WikiText-2 parquet for {split}')
    text = '\n\n'.join(pq.read_table(files[0], columns=['text'])['text'].to_pylist())
    ids = tokenizer(text, return_tensors='pt', add_special_tokens=False).input_ids[0]
    rng = torch.Generator().manual_seed(seed)
    if split == 'train':  # Match stepquant.cli.calibration_segments, independent zero-start windows.
        offsets = torch.randint(len(ids)-length+1,(count,),generator=rng)
    else:
        if len(ids)//length < skip+count:
            raise ValueError('not enough disjoint held-out windows')
        offsets = torch.randperm(len(ids)//length, generator=rng)[skip:skip+count]*length
    windows = torch.stack([ids[o:o+length] for o in offsets])
    return windows, dict(split=split, starts=offsets.tolist(), token_sha256=hashlib.sha256(windows.numpy().tobytes()).hexdigest(),
                         parquet_sha256=hashlib.sha256(files[0].read_bytes()).hexdigest())


def statistics(model, ids, batch):
    n, length = ids.shape
    h = model.heads
    slots = torch.arange(1,batch+1,device='cuda')
    pool = make_pool('fp32','gdn',h,batch+1)
    omega = torch.zeros(h,128,device='cuda',dtype=torch.float64)
    decay = torch.zeros(h,device='cuda',dtype=torch.float64)
    # Uniform training snapshots without replacement among every eighth state.
    per = length//8
    sample = torch.randperm(n*per,generator=torch.Generator().manual_seed(0))[:64].tolist()
    wanted = {(s//per,(s%per+1)*8-1) for s in sample}
    snaps = []
    for start in range(0,n,batch):
        q,k,v,g,beta = model.trace(ids[start:start+batch])
        b = q.size(1)
        pool.clear(slots[:b])
        omega += row_impact(q,k,g,beta).sum((0,1), dtype=torch.float64)
        decay += g.sum((0,1),dtype=torch.float64)
        for t in range(length):
            pool.step(q[t],k[t],v[t],g[t],beta[t],slots[:b])
            selected = [j for j in range(b) if (start+j,t) in wanted]
            if selected:
                snaps.append(pool.decode(slots[selected]).cpu())
    return dict(architecture='gdn',tokens=n*length, snapshots=torch.cat(snaps),
                omega=omega.cpu()/(n*length),log_decay=decay.cpu()/(n*length))


def column_fit(s, name):
    """Frozen value preconditioner chosen on training snapshots. Not the paper's online dual-axis fit."""
    w2 = impact_factors(s['omega']).cuda().square()[...,None]
    samples = s['snapshots']
    # Estimate one typical magnitude per value channel, emphasizing important key rows.
    power = sum((x.cuda().square()*w2).sum(-2) for x in samples)/(len(samples)*w2.sum(-2))
    rms = power.sqrt().clamp_min(1e-8)
    candidates = torch.stack((torch.ones_like(rms), rms, rms/rms.mean(-1,keepdim=True)))
    losses = torch.zeros(candidates.shape[:2],device='cuda',dtype=torch.float64)
    for x in samples:
        x = x[None].cuda()
        for i,c in enumerate(candidates):
            rec = fit(x/c[:,None,:],name)[1]*c[:,None,:]
            losses[i] += ((x-rec).square()*w2).mean((0,2,3))
    losses /= len(samples)
    choice = losses.argmin(0)
    head = torch.arange(rms.shape[0],device='cuda')
    return candidates[choice,head].contiguous(), losses[choice,head].cpu(), choice.tolist()


def byte_matched(s,plan,nv_loss,byte_cap):
    """Keep the nominal hybrid pivot; allocate remaining heads by actual page bytes."""
    import math
    w = plan['impact'].cuda()
    candidates = [2,4,6,8]
    distort,_ = _distortions(s,candidates,w,torch.zeros_like(w,dtype=torch.bool),32,'cuda')
    distort[:,1] = nv_loss
    cost = distort*lifetime_weight(s['log_decay'])[:,None]
    def size(bit):
        if bit == 4:
            return 128*128//2+128*(128//16)
        q = QuantizationPlan('gdn',torch.full((1,128),bit),torch.ones(1,128))
        return packed_layout(q,128)[-1]
    sizes = [size(b) for b in candidates]
    unit = math.gcd(*sizes)
    live = plan['bits'][:,0] != 16
    budget = (byte_cap-int((~live).sum())*size(16))//unit
    sizes = [v//unit for v in sizes]
    assignment = allocate_dp(cost[live],sizes,budget)
    bits = plan['bits'].clone()
    bits[live] = torch.tensor(candidates)[torch.searchsorted(torch.tensor(sizes),assignment)][:,None]
    return dict(plan,bits=bits)


class Hybrid:
    """Accuracy prototype: partition whole heads into packed pools, gather/scatter the I/O.

    A frozen column c stores S/c; projecting v/c and rescaling y by c is an
    exact change of coordinates before quantization. No FP32 state shadow.
    """
    def __init__(self, name, plan, columns, heads, batch, **fp4_options):
        self.parts = []
        self.page_bytes = 0
        self.shared_scale_bytes = 0
        spec = name.removeprefix('scaled_')
        if plan is not None:
            nonfour = plan['bits'][:,0] != 4
            bits = int(name[-1])
            groups = [('stepquant'+str(bits),nonfour), ('nvfp4',~nonfour)]
        else:
            groups = [(spec,torch.ones(heads,dtype=torch.bool))]
        for fmt, mask in groups:
            if not mask.any():
                continue
            ix = mask.nonzero().flatten().cuda()
            sub = None if plan is None else dict(plan,bits=plan['bits'][mask],impact=plan['impact'][mask])
            pool = make_pool(fmt,'gdn',len(ix),batch+1,calibration=sub,**fp4_options)
            c = columns[ix] if columns is not None and fmt in ('nvfp4','mxfp4') else None
            if c is not None and (c == 1).all():
                c = None
            self.parts.append((ix,pool,c))
            self.page_bytes += pool.page_bytes
            self.shared_scale_bytes += 0 if c is None else c.numel()*c.element_size()
        self.heads = heads

    def clear(self, slots):
        for _,p,_ in self.parts:
            p.clear(slots)

    def step(self,q,k,v,g,beta,slots):
        if len(self.parts) == 1:
            _,p,c = self.parts[0]
            y = p.step(q,k,v if c is None else v/c,g,beta,slots)
            return y if c is None else y*c
        out = torch.empty_like(v)
        for ix,p,c in self.parts:
            args = [t.index_select(1,ix) for t in (q,k,v,g,beta)]
            if c is not None:
                args[2] = args[2]/c
            y = p.step(*args,slots)
            out.index_copy_(1,ix,y if c is None else y*c)
        return out

    def decode(self,slots):
        state = torch.empty(len(slots),self.heads,128,128,device=slots.device)
        for ix,p,c in self.parts:
            x = p.decode(slots)
            state.index_copy_(1,ix,x if c is None else x*c[:,None,:])
        return state


def evaluate(model, ids, pools, batch):
    slots = torch.arange(1,batch+1,device='cuda',dtype=torch.int32)
    errors = {n: [] for n in pools}
    for start in range(0,len(ids),batch):
        trace = model.trace(ids[start:start+batch])
        b = trace[0].shape[1]
        ix = slots[:b]
        for p in pools.values():
            p.clear(ix)
        err = {n: torch.zeros(b,device='cuda',dtype=torch.float64) for n in pools}
        energy = torch.zeros_like(err['fp32'])
        for args in zip(*trace):
            y = pools['fp32'].step(*args,ix)
            energy += y.square().sum((1,2),dtype=torch.float64)
            for n,p in pools.items():
                if n != 'fp32':
                    err[n] += (p.step(*args,ix)-y).square().sum((1,2),dtype=torch.float64)
        x = pools['fp32'].decode(ix)
        for n,p in pools.items():
            se = (p.decode(ix)-x).square().sum((1,2,3),dtype=torch.float64)
            sx = x.square().sum((1,2,3),dtype=torch.float64)
            errors[n].append(torch.stack((err[n],energy,se,sx),dim=-1).cpu())
    rows = {}
    for n,chunks in errors.items():
        vals = torch.cat(chunks)
        e,y,s,x = vals.sum(0).tolist()
        rows[n] = dict(output_relative_l2=(e/y)**.5, final_state_relative_l2=(s/x)**.5,
                       output_relative_l2_per_window=(vals[:,0]/vals[:,1]).sqrt().tolist(),
                       bytes_per_slot=pools[n].page_bytes, bits_per_value=pools[n].page_bytes*8/(model.heads*128**2),
                       shared_column_bytes=getattr(pools[n],'shared_scale_bytes',0))
    return rows


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--wikitext',type=Path,required=True,help='pinned wikitext-2-raw-v1 parquet directory')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--timings',action='store_true',help='time the held-out batch size with CUDA graphs, including hybrid gathers')
    p.add_argument('--gdn-backend',choices=('gluon','default','tilelang','cutedsl'),default='gluon',help='MX subpool backend; calibrated integer/pivot paths stay native')
    p.add_argument('--mx-formats',nargs='*',choices=MX_WIDE_FORMATS,help='additional uniform Gluon state formats (default: mxfp6 mxfp8 with Gluon)')
    p.add_argument('--dual-mx-formats',nargs='*',choices=DUAL_MX_WIDE_FORMATS,help='calibrated dual-axis Gluon MX formats (default: dual_* matching --mx-formats)')
    p.add_argument('--threads',type=int,choices=(64,128,256),default=128)
    p.add_argument('--groups-per-cta',type=int,choices=(1,2),default=1)
    p.add_argument('--train-segments',type=int,default=32)
    p.add_argument('--test-segments',type=int,default=16)
    p.add_argument('--test-offset',type=int,default=16,help='skip disjoint windows used in exploratory comparisons')
    p.add_argument('--length',type=int,default=2048)
    p.add_argument('--batch',type=int,default=4)
    a = p.parse_args()
    if min(a.train_segments,a.test_segments,a.batch)<1 or a.length<8 or a.test_offset<0:
        p.error('positive counts and length >= 8 required')
    if a.mx_formats is None:
        a.mx_formats = ['mxfp6','mxfp8'] if a.gdn_backend in NATIVE_BACKENDS else []
    if a.dual_mx_formats is None:
        a.dual_mx_formats = (['dual_mxfp4', *('dual_'+n for n in a.mx_formats)]
                             if a.gdn_backend in NATIVE_BACKENDS else [])
    if (a.mx_formats or a.dual_mx_formats) and a.gdn_backend not in NATIVE_BACKENDS:
        p.error('Gluon MX/dual-MX formats require Gluon')
    model = FirstLayer(a.model)
    train,train_meta = segments(model.tokenizer,a.wikitext,'train',a.train_segments,a.length,0)
    s = statistics(model,train,a.batch)
    print('Collected FP32 training statistics',flush=True)
    h = model.heads
    options = dict(gdn_backend=a.gdn_backend,threads=a.threads,groups_per_cta=a.groups_per_cta)
    pools = {n:make_pool(n,'gdn',h,a.batch+1,**options) for n in ('fp32','bf16','nvfp4','mxfp4',*a.mx_formats)}
    choices = {}
    cols = {}
    losses = {}
    for n in ('nvfp4','mxfp4'):
        cols[n],losses[n],choices[n] = column_fit(s,n)
        pools['scaled_'+n] = Hybrid('scaled_'+n,None,cols[n],h,a.batch,**options)
    w = impact_factors(s['omega']).cuda()
    ones = torch.ones_like(w)
    pools['dual_nvfp4'] = make_pool('dual_nvfp4','gdn',h,a.batch+1,calibration={'impact':w},**options)
    for n in a.dual_mx_formats:
        pools[n] = make_pool(n,'gdn',h,a.batch+1,calibration={'impact':w},**options)
        if n in ('dual_mxfp4','dual_mxfp6','dual_mxfp8'):
            pools[n+'_w1'] = make_pool(n,'gdn',h,a.batch+1,calibration={'impact':ones},**options)
    maps = {}
    for bits in (4,6):
        for hybrid in (False,True):
            # Paper has 32 pivots / 2,304 Qwen heads. One layer -> round to one pivot.
            n = ('hybrid_nvfp4_at' if hybrid else 'stepquant')+str(bits)
            plan = calibrate({'layer0':s},bits,pivots=round(32*h/2304),device='cuda',
                             nvfp4_mse={'layer0':losses['nvfp4']} if hybrid else None)['plans']['layer0']
            pools[n] = Hybrid(n,plan,cols['nvfp4'],h,a.batch,**options) if hybrid else make_pool(n,'gdn',h,a.batch+1,calibration=plan)
            maps[n] = plan['bits'][:,0].tolist()
            if not hybrid:
                # Identical map/pivots, change only the four-bit codec.
                key = 'nvfp4_fixed_map_at'+str(bits)
                pools[key] = Hybrid(key,plan,cols['nvfp4'],h,a.batch,**options)
                maps[key] = maps[n]
            elif bits == 4:
                cap = pools['nvfp4'].page_bytes
                matched = byte_matched(s,plan,losses['nvfp4'],cap)
                key = 'hybrid_byte_matched_at4'
                pools[key] = Hybrid(key,matched,cols['nvfp4'],h,a.batch,**options)
                assert pools[key].page_bytes <= cap
                maps[key] = matched['bits'][:,0].tolist()
    test,test_meta = segments(model.tokenizer,a.wikitext,'test',a.test_segments,a.length,1,a.test_offset)
    rows = evaluate(model,test,pools,a.batch)
    if a.timings:
        import triton
        count = min(a.batch,len(test))
        trace = model.trace(test[:count])
        args = [t[-1] for t in trace]
        slots = torch.arange(1,count+1,device='cuda',dtype=torch.int32)
        for n,pool in pools.items():
            def run():
                pool.step(*args,slots)
            run(); torch.cuda.synchronize()
            rows[n]['step_us_samples'] = [triton.testing.do_bench_cudagraph(run,rep=30)*1000 for _ in range(3)]
    report = dict(fp4_config=options,timing_batch=min(a.batch,len(test)) if a.timings else None, scope='Qwen3.8-27B BF16, first GDN layer only, teacher-forced WikiText-2',
                  device=torch.cuda.get_device_name(),torch=torch.__version__, checkpoint=a.model.resolve().name,
                  length=a.length,test_offset=a.test_offset,train=train_meta,test=test_meta,calibration_tokens=s['tokens'],snapshot_count=len(s['snapshots']),
                  precision_maps=maps,column_choices=choices,results=rows)
    a.output.parent.mkdir(exist_ok=True,parents=True)
    a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({n:[r['output_relative_l2'],r['bits_per_value']] for n,r in rows.items()},indent=2))


if __name__ == '__main__':
    main()
