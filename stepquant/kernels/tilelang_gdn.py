"""One-token SM100 GDN. Warm each shape/config on its device before capture.

Four adjacent lanes own one row of a value group. Column projections use
register accumulation, a strided warp butterfly, then one shared partial per
warp. The native row-scale fit stays within each four-lane cohort; dual
NVFP4 reuses the column projection reduction for its weighted scale fit.
"""
from functools import lru_cache

import torch


# Small scalar intrinsics; tiling, state update, reductions and memory accesses
# live in the TileLang program below. unpack returns the two native FP16 bits.
_INTRINSICS = r'''
#include <cuda_fp8.h>
__device__ __forceinline__ unsigned sq_unpack(unsigned char p) {
  unsigned u;
  asm("{ .reg .b8 a,b; mov.b16 {a,b}, %1; cvt.rn.f16x2.e2m1x2 %0,a; }"
      : "=r"(u) : "h"((unsigned short)p));
  return u;
}
__device__ __forceinline__ unsigned char sq_pack(float lo, float hi) {
  unsigned short u;
  asm("{ .reg .b8 a; cvt.rn.satfinite.e2m1x2.f32 a,%2,%1; mov.b16 %0,{a,0}; }"
      : "=h"(u) : "f"(lo), "f"(hi));
  return (unsigned char)u;
}
__device__ __forceinline__ float sq_nvscale(unsigned char b) {
  __nv_fp8_e4m3 x; x.__x=b; return (float)x;
}
__device__ __forceinline__ unsigned char sq_nvbits(float peak) {
  return __nv_fp8_e4m3(fminf(448.f, fmaxf(0x1p-9f, peak/6.f))).__x;
}
__device__ __forceinline__ float sq_mxscale(unsigned char b) {
  return b == 0 ? 0x1p-127f : b == 255 ? __int_as_float(0x7fc00000) : __int_as_float((int)b<<23);
}
__device__ __forceinline__ unsigned char sq_mxbits(float peak) {
  unsigned u=__float_as_uint(peak);
  return min(254,max(1,int(u>>23)-2+int((u&0x7fffff)>0x400000)));
}
'''


@lru_cache(None)
def _compile(s, b, h, group, threads, groups_per_cta, device, dual=False):
    import tilelang
    import tilelang.language as T

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError('warm the TileLang shape and configuration before graph capture')
    if torch.cuda.get_device_capability(device) != (10, 0):
        raise ValueError('TileLang GDN requires SM100')
    ng = 128 // group
    pairs = group // 2
    codes = h * 128 * 64
    page = codes + h * ng * 128
    warps = threads // (32 * groups_per_cta)
    rows = 128 // (8 * warps)
    cols = group // 4  # scalar values per lane
    decode_scale = 'sq_mxscale' if group == 32 else 'sq_nvscale'
    encode_scale = 'sq_mxbits' if group == 32 else 'sq_nvbits'

    @T.macro
    def project(acc, partial, w, lane, sub):
        for c in T.unroll(cols):
            for i in T.unroll(3):
                acc[c] += T.shfl_xor(acc[c], 4 << i)
            if lane < 4:
                partial[sub, w, lane * cols + c] = acc[c]
        T.sync_threads()
        for c in T.unroll(cols):
            acc[c] = 0
            for i in T.unroll(warps):
                acc[c] += partial[sub, i, lane % 4 * cols + c]

    @T.macro
    def body(Data, Slots, Q, K, V, G, Beta, Out, Columns, Impact):
        with T.Kernel(ng // groups_per_cta, h, b, threads=threads) as (tile, head, batch):
            T.import_source(_INTRINSICS)
            tx = T.get_thread_binding()
            sub = tx // (32 * warps)
            w = tx // 32 % warps
            lane = tx % 32
            vg = tile * groups_per_cta + sub
            slot = T.cast(Slots[batch], 'int64')
            col = lane % 4 * cols
            j = vg * group + col
            gr = (head * ng + vg) * 128
            state = T.alloc_local((rows, cols), T.float32)
            acc = T.alloc_local((cols,), T.float32)
            corr = T.alloc_local((cols,), T.float32)
            num = T.alloc_local((cols,), T.float32)
            den = T.alloc_local((cols,), T.float32)
            partial = T.alloc_shared((groups_per_cta, warps, group), T.float32)
            if slot > 0:
                decay = T.exp(G[batch, head])
                for c in T.unroll(cols):
                    acc[c] = 0
                    if dual:
                        num[c] = 0
                        den[c] = 0
                for r in T.unroll(rows):
                    row = (r * warps + w) * 8 + lane // 4
                    bits = Data[slot, codes + gr + row]
                    scale = T.call_pure_extern('float32', decode_scale, bits)
                    for p in T.unroll(cols // 2):
                        pair = Data[slot, (gr + row) * pairs + col // 2 + p]
                        u = T.call_pure_extern('uint32', 'sq_unpack', pair)
                        for n in T.unroll(2):
                            x = T.cast(T.reinterpret('float16', T.cast(u >> (16*n), 'uint16')), 'float32')
                            c = 2*p + n
                            if dual:
                                state[r, c] = x * scale * T.cast(Columns[slot, head, j+c], 'float32') * decay
                            else:
                                state[r, c] = x * scale * decay
                            acc[c] += K[batch, head, row] * state[r, c]
                project(acc, partial, w, lane, sub)
                for c in T.unroll(cols):
                    corr[c] = Beta[batch, head] * (V[batch, head, j+c] - acc[c])
                    acc[c] = 0
                for r in T.unroll(rows):
                    row = (r * warps + w) * 8 + lane // 4
                    peak = T.alloc_var('float32', init=0.)
                    for c in T.unroll(cols):
                        state[r, c] += K[batch, head, row] * corr[c]
                        acc[c] += Q[batch, head, row] * state[r, c]
                        peak = T.max(peak, T.abs(state[r, c]))
                    for i in T.unroll(2):
                        peak = T.max(peak, T.shfl_xor(peak, 1 << i))
                    bits = T.call_pure_extern('uint8', encode_scale, peak)
                    if lane % 4 == 0:
                        Data[slot, codes + gr + row] = bits
                    for p in T.unroll(cols // 2):
                        if group == 32:
                            inv = T.call_pure_extern('float32', decode_scale, T.cast(254 - T.cast(bits, 'int32'), 'uint8'))
                            lo = state[r, 2*p] * inv
                            hi = state[r, 2*p+1] * inv
                        else:
                            scale = T.call_pure_extern('float32', decode_scale, bits)
                            lo = T.call_pure_extern('float32', '__fdiv_rn', state[r, 2*p], scale)
                            hi = T.call_pure_extern('float32', '__fdiv_rn', state[r, 2*p+1], scale)
                        packed = T.call_pure_extern('uint8', 'sq_pack', lo, hi)
                        if dual:
                            provisional = T.call_pure_extern('uint32', 'sq_unpack', packed)
                            weight = Impact[head, row]
                            for n in T.unroll(2):
                                c = 2*p + n
                                half_bits = T.cast(provisional >> (16*n), 'uint16')
                                z = scale * T.cast(T.reinterpret('float16', half_bits), 'float32')
                                num[c] += (weight * weight) * z * state[r, c]
                                den[c] += (weight * weight) * (z * z)
                            # Readout has consumed x; retain x/r for the final pack.
                            state[r, 2*p] = lo
                            state[r, 2*p+1] = hi
                        else:
                            Data[slot, (gr + row)*pairs + col//2 + p] = packed
                if dual:
                    T.sync_threads()
                    project(num, partial, w, lane, sub)
                    T.sync_threads()
                    project(den, partial, w, lane, sub)
                    for c in T.unroll(cols):
                        ratio = T.if_then_else(den[c] > 0, T.call_pure_extern('float32', '__fdiv_rn', num[c], den[c]), 1.)
                        stored = T.cast(T.min(65504., T.max(2.**-24, ratio)), 'float16')
                        num[c] = T.cast(stored, 'float32')
                        if w == 0 and lane < 4:
                            Columns[slot, head, j+c] = stored
                    for r in T.unroll(rows):
                        row = (r * warps + w) * 8 + lane // 4
                        for p in T.unroll(cols // 2):
                            lo = T.call_pure_extern('float32', '__fdiv_rn', state[r, 2*p], num[2*p])
                            hi = T.call_pure_extern('float32', '__fdiv_rn', state[r, 2*p+1], num[2*p+1])
                            Data[slot, (gr + row)*pairs + col//2 + p] = T.call_pure_extern('uint8', 'sq_pack', lo, hi)
                T.sync_threads()  # partial is reused by the readout projection
                project(acc, partial, w, lane, sub)
            if w == 0 and lane < 4:
                for c in T.unroll(cols):
                    Out[batch, head, j+c] = T.if_then_else(slot > 0, acc[c], 0.)

    page_t = T.Tensor((s, page), T.uint8)
    slots_t = T.Tensor((b,), T.int32)

    # Each argument needs its own TileLang buffer, even for equal shapes.
    def vec_t():
        return T.Tensor((b, h, 128), T.float32)

    def gate_t():
        return T.Tensor((b, h), T.float32)

    if dual:
        @T.prim_func
        def kernel(Data: page_t, Slots: slots_t, Q: vec_t(), K: vec_t(), V: vec_t(), G: gate_t(),
                   Beta: gate_t(), Out: vec_t(), Columns: T.Tensor((s, h, 128), T.float16),
                   Impact: T.Tensor((h, 128), T.float32)):
            body(Data, Slots, Q, K, V, G, Beta, Out, Columns, Impact)
    else:
        @T.prim_func
        def kernel(Data: page_t, Slots: slots_t, Q: vec_t(), K: vec_t(), V: vec_t(), G: gate_t(),
                   Beta: gate_t(), Out: vec_t()):
            body(Data, Slots, Q, K, V, G, Beta, Out, None, None)

    return tilelang.compile(kernel, target={'kind': 'cuda', 'arch': 'sm_100a'}, execution_backend='tvm_ffi',
                            compile_flags=['--fmad=false'])


def run(data, slots, q, k, v, g, beta, out, *, group, threads, groups_per_cta, columns=None, impact=None) -> None:
    """Slots > 0 must be in bounds and distinct. For dual NVFP4, pass both
    mutable per-slot columns and already-normalized per-head impact weights.
    """
    if group not in (16, 32) or threads not in (64, 128, 256) or groups_per_cta not in (1, 2):
        raise ValueError('supported: group={16,32}, threads={64,128,256}, groups_per_cta={1,2}')
    b, h, d = q.shape
    page = h * 128 * (64 + 128 // group)
    if (d != 128 or data.ndim != 2 or data.shape[1] != page or slots.shape != (b,)
            or any(t.shape != q.shape for t in (k, v, out)) or g.shape != (b, h) or beta.shape != g.shape):
        raise ValueError('invalid GDN tensor shapes')
    if (not data.is_cuda or data.dtype != torch.uint8 or slots.dtype != torch.int32
            or any(t.dtype != torch.float32 for t in (q, k, v, g, beta, out))
            or any(t.device != data.device or not t.is_contiguous() for t in (data, slots, q, k, v, g, beta, out))):
        raise ValueError('expected contiguous CUDA tensors on one device with the GDN ABI dtypes')
    extra = ()
    if columns is not None or impact is not None:
        if (group != 16 or columns is None or impact is None
                or columns.shape != (data.shape[0], h, 128) or columns.dtype != torch.float16
                or impact.shape != (h, 128) or impact.dtype != torch.float32
                or any(t.device != data.device or not t.is_contiguous() for t in (columns, impact))):
            raise ValueError('dual NVFP4 requires group=16, contiguous FP16 columns[S,H,128] and FP32 impact[H,128] on the data device')
        extra = (columns, impact)
    with torch.cuda.device(data.device):
        fn = _compile(data.shape[0], b, h, group, threads, groups_per_cta, data.device.index, bool(extra))
        fn(data, slots, q, k, v, g, beta, out, *extra)
