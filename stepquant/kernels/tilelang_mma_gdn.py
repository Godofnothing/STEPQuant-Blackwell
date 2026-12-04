"""Experimental SM100 MXFP4 GDN. One CTA owns one 128-key x 32-value group.

Only rows 0 and 1 of the 128x32 TMEM product are useful. No normalization,
extra query scale, raw gate activation, or shared active slots.
"""
from functools import lru_cache

import tilelang
import tilelang.language as T
import torch


_CODEC = r'''
__device__ __forceinline__ float sq_scale(unsigned char e) {
    return e == 0 ? 0x1p-127f : e == 255 ? __int_as_float(0x7fffffff) : __int_as_float(int(e)<<23);
}
__device__ __forceinline__ float sq_unpack(unsigned char pair, int odd) {
    unsigned h;
    asm("{ .reg .b8 a,b; mov.b16 {a,b}, %1; cvt.rn.f16x2.e2m1x2 %0,a; }" : "=r"(h) : "h"((unsigned short)pair));
    float f;
    asm("cvt.f32.f16 %0,%1;" : "=f"(f) : "h"((unsigned short)(odd ? h >> 16 : h)));
    return f;
}
__device__ __forceinline__ void sq_store(unsigned char *dst, unsigned char *ex,
                                         const float *row, const float *delta, float k) {
    float x[32], peak = 0;
    #pragma unroll
    for(int j=0;j<32;++j) { x[j]=fmaf(k,delta[j],row[j]); peak=fmaxf(peak,fabsf(x[j])); }
    unsigned u=__float_as_uint(__fdiv_rn(peak,6.f));
    unsigned e=min(254u,max(1u,(u>>23)+((u&0x7fffff)!=0)));
    *ex=e;
    float inv=__fdiv_rn(1.f,sq_scale(e));
    #pragma unroll
    for(int j=0;j<16;++j) {
        unsigned short p;
        asm("{ .reg .b8 a; cvt.rn.satfinite.e2m1x2.f32 a,%2,%1; mov.b16 %0,{a,0}; }" : "=h"(p) : "f"(x[2*j]*inv), "f"(x[2*j+1]*inv));
        dst[j]=p;
    }
}
'''


@lru_cache(None)
def _kernel(S, B, H, device):
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError('warm the exact TileLang MMA specialization before capture')
    groups = H * 4 * 128
    @T.prim_func
    def step(Data: T.Tensor((S, groups*17), 'uint8'), Slots: T.Tensor((B,), 'int32'),
             Q: T.Tensor((B,H,128), 'float32'), K: T.Tensor((B,H,128), 'float32'),
             V: T.Tensor((B,H,128), 'float32'), G: T.Tensor((B,H), 'float32'),
             Beta: T.Tensor((B,H), 'float32'), Out: T.Tensor((B,H,128), 'float32')):
        with T.Kernel(4, H, B, threads=128) as (vg, h, b):
            T.import_source(_CODEC)
            a = T.alloc_shared((128,128), 'bfloat16')
            rhs = T.alloc_shared((128,32), 'bfloat16')
            retained = T.alloc_shared((128,32), 'float32')
            acc = T.alloc_tmem((128,32), 'float32')
            frag = T.alloc_fragment((128,32), 'float32')
            dots = T.alloc_shared((128,32), 'float32')
            bar = T.alloc_barrier(1)
            delta = T.alloc_shared((32,), 'float32')
            cross = T.alloc_shared((128,), 'float32')
            t = T.get_thread_binding()
            slot = Slots[b]
            s = T.int64(T.max(0, slot))
            base = (h*4+vg)*128
            for r,i in T.Parallel(128,128):
                a[r,i] = T.if_then_else(r==0,Q[b,h,i],K[b,h,i])
            for i,j in T.Parallel(128,32):
                pair = Data[s,(base+i)*16+j//2]
                scale = T.call_extern('float32','sq_scale',Data[s,groups*16+base+i])
                val = T.call_extern('float32','sq_unpack',pair,j%2)*scale*T.exp(G[b,h])
                retained[i,j] = T.if_then_else(slot>0,val,0.)
            for i,j in T.Parallel(128,32):
                rhs[i,j] = retained[i,j]
            T.tcgen05_gemm(a, rhs, acc, clear_accum=True, mbar=bar[0])
            T.mbarrier_wait_parity(bar[0],0)
            T.copy(acc,frag)
            T.copy(frag,dots)
            cross[t] = Q[b,h,t]*K[b,h,t]
            for lvl in T.unroll(7):
                T.sync_threads()
                if t < (64 >> lvl):
                    cross[t] += cross[t+(64 >> lvl)]
            T.sync_threads()
            if t < 32:
                delta[t] = Beta[b,h]*(V[b,h,vg*32+t]-dots[1,t])
                Out[b,h,vg*32+t] = T.if_then_else(slot>0,dots[0,t]+cross[0]*delta[t],0.)
            T.sync_threads()
            if slot > 0:
                T.call_extern('void','sq_store',T.address_of(Data[s,(base+t)*16]),
                              T.address_of(Data[s,groups*16+base+t]),T.address_of(retained[t,0]),
                              T.address_of(delta[0]),K[b,h,t])
    return tilelang.compile(step, target={'kind':'cuda', 'arch':'sm_100a'})


def run(data,slots,q,k,v,g,beta,out,*,group,threads,groups_per_cta):
    """Positive slots must be distinct and in bounds; out must not alias inputs."""
    if (group,threads,groups_per_cta) != (32,128,1):
        raise ValueError('requires group=32, threads=128, groups_per_cta=1')
    B,H,D = q.shape
    if D != 128 or data.ndim != 2 or data.shape[1] != H*4*128*17 or data.shape[0]<1:
        raise ValueError('requires K=V=128 and a contiguous MXFP4 page per slot')
    if slots.shape != (B,) or any(x.shape!=q.shape for x in (k,v,out)) or any(x.shape!=(B,H) for x in (g,beta)):
        raise ValueError('invalid slots, vector or scalar gate shape')
    args = (data,slots,q,k,v,g,beta,out)
    if not data.is_cuda or any(x.device!=data.device or not x.is_contiguous() for x in args):
        raise ValueError('expected contiguous tensors on a single CUDA device')
    if tuple(x.dtype for x in args)!=(torch.uint8,torch.int32)+(torch.float32,)*6:
        raise TypeError('expected uint8 pages, int32 slots and float32 operands')
    if q.data_ptr()%16 or k.data_ptr()%16:
        raise ValueError('MMA Q/K must be 16-byte aligned')
    if torch.cuda.get_device_capability(data.device)!=(10,0):
        raise ValueError('requires SM100')
    with torch.cuda.device(data.device):
        _kernel(data.shape[0],B,H,data.device.index)(*args)
