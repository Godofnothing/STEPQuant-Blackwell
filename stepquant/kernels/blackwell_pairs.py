"""GDN decode on packed pairs. Keep even/odd lanes separate through the update.

Each CTA owns one value group. Row reduction for the scale and column reduction
for the readout share a blocked register layout; neither needs a transpose of
an unpacked [K,V] tile. This optional Gluon module is loaded only on Blackwell.
"""
from triton.experimental import gluon
import triton.experimental.gluon.language as gl
from triton.experimental.gluon.language._layouts import BlockedLayout, SliceLayout


@gluon.jit
def _pack(lo,hi):
    return gl.inline_asm_elementwise(
        '{ .reg .b8 a; cvt.rn.satfinite.e2m1x2.f32 a, $2, $1; mov.b16 $0, {a,0}; }',
        constraints='=h,f,f',args=[lo,hi],dtype=gl.uint16,is_pure=True,pack=1)


@gluon.jit
def _unpack(pair):
    half2 = gl.inline_asm_elementwise(
        '{ .reg .b8 a,b; mov.b16 {a,b}, $1; cvt.rn.f16x2.e2m1x2 $0, a; }',
        constraints='=r,h', args=[pair.to(gl.uint16)], dtype=gl.uint32, is_pure=True, pack=1)
    lo = half2.to(gl.uint16).to(gl.float16, bitcast=True).to(gl.float32)
    hi = (half2>>16).to(gl.uint16).to(gl.float16, bitcast=True).to(gl.float32)
    return lo,hi


@gluon.jit
def _stored_col(c):
    return gl.minimum(gl.maximum(c,2.**-24),65504.).to(gl.float16).to(gl.float32)


@gluon.jit
def _refit(x,z,w2,c):
    num = gl.sum(w2[:,None]*z*x,0)
    den = gl.sum(w2[:,None]*(z*z),0)
    return _stored_col(gl.where(den>0,num/gl.where(den>0,den,1.),c))


@gluon.jit
def decode(Data, Slots, Q, Key, Val, Gate, Beta, Out, ALog, Bias,
           H: gl.constexpr, HK: gl.constexpr, K: gl.constexpr, V: gl.constexpr,
           G: gl.constexpr, QS: gl.constexpr, KS: gl.constexpr, VS: gl.constexpr,
           SCALE: gl.constexpr, NORMALIZE: gl.constexpr, RAW: gl.constexpr,
           LANES: gl.constexpr = 4, WARPS: gl.constexpr = 4,
           Columns=None, Impact=None, DUAL: gl.constexpr=False):
    batch, head, vg = gl.program_id(0).to(gl.int64), gl.program_id(1), gl.program_id(2)
    L: gl.constexpr = BlockedLayout([1, G//2//LANES], [32//LANES, LANES], [WARPS, 1], [1, 0])
    i = gl.arange(0, K, layout=gl.constexpr(SliceLayout(1, L)))
    j = gl.arange(0, G//2, layout=gl.constexpr(SliceLayout(0, L)))
    slot = gl.load(Slots+batch).to(gl.int64)
    active = slot > 0
    groups: gl.constexpr = H*K*(V//G)
    page = Data + gl.maximum(0, slot)*(groups*(G//2+1))
    group = (head*(V//G)+vg)*K+i
    ptr = page + group[:, None]*(G//2)+j[None, :]
    sptr = page + groups*(G//2)+group
    pair = gl.load(ptr, active, 0)
    bits = gl.load(sptr, active, 0)
    if G == 32:
        scale = (bits.to(gl.int32)<<23).to(gl.float32, bitcast=True)
        scale = gl.where(bits == 0, 2.**-127, gl.where(bits == 255, float('nan'), scale))
    else:
        scale = bits.to(gl.float8e4nv, bitcast=True).to(gl.float32)
    lo,hi = _unpack(pair)
    lo *= scale[:,None]
    hi *= scale[:,None]
    if DUAL:
        gl.static_assert(G == 16)
        cp = Columns + (gl.maximum(0,slot)*H+head)*V+vg*G+j*2
        lo *= gl.load(cp,active,0).to(gl.float32)[None,:]
        hi *= gl.load(cp+1,active,0).to(gl.float32)[None,:]
    q = gl.load(Q+batch*QS+head//(H//HK)*K+i).to(gl.float32)
    k = gl.load(Key+batch*KS+head//(H//HK)*K+i).to(gl.float32)
    g = gl.load(Gate+batch*H+head).to(gl.float32)
    beta = gl.load(Beta+batch*H+head).to(gl.float32)
    if RAW:
        u = g + gl.load(Bias+head).to(gl.float32)
        g = -gl.exp(gl.load(ALog+head).to(gl.float32))*gl.where(u>20.,u,gl.log(1.+gl.exp(gl.minimum(u,20.))))
        beta = 1./(1.+gl.exp(-beta))
    if NORMALIZE:
        q *= gl.rsqrt(gl.sum(q*q,0)+1e-6)
        k *= gl.rsqrt(gl.sum(k*k,0)+1e-6)
    q *= SCALE
    lo *= gl.exp(g)
    hi *= gl.exp(g)
    vp = Val+batch*VS+head*V+vg*G+j*2
    r0 = gl.load(vp).to(gl.float32)-gl.sum(k[:,None]*lo,0)
    r1 = gl.load(vp+1).to(gl.float32)-gl.sum(k[:,None]*hi,0)
    lo += k[:,None]*(beta*r0)[None,:]
    hi += k[:,None]*(beta*r1)[None,:]
    op = Out+(batch*H+head)*V+vg*G+j*2
    gl.store(op, gl.where(active, gl.sum(q[:,None]*lo,0), 0.))
    gl.store(op+1, gl.where(active, gl.sum(q[:,None]*hi,0), 0.))
    peak = gl.max(gl.maximum(gl.abs(lo), gl.abs(hi)),1)
    if DUAL:
        w = gl.load(Impact+head*K+i)
        # Start from the native NVFP4 fit: with columns=1 these are exactly
        # the ordinary block scales/codes. Fit the column using stored scales.
        r8 = gl.minimum(gl.maximum(peak/6.,2.**-9),448.).to(gl.float8e4nv)
        bits = r8.to(gl.uint8,bitcast=True)
        r = r8.to(gl.float32)[:,None]
        u0,u1 = gl.div_rn(lo,r),gl.div_rn(hi,r)
        z0,z1 = _unpack(_pack(u0,u1))
        c0,c1 = _refit(lo,r*z0,w*w,1.),_refit(hi,r*z1,w*w,1.)
        gl.store(cp,c0,active)
        gl.store(cp+1,c1,active)
        lo,hi = gl.div_rn(u0,c0[None,:]),gl.div_rn(u1,c1[None,:])
    elif G == 32:
        # 6 = 1.5 * 2^2: compare the significand directly instead of dividing by 6.
        u = peak.to(gl.int32, bitcast=True)
        bits = gl.minimum(254, gl.maximum(1, (u>>23)-2+((u & 0x7fffff)>0x400000))).to(gl.uint8)
        inv = ((254-bits.to(gl.int32))<<23).to(gl.float32, bitcast=True)
        inv = gl.where(bits == 254, 2.**-127, inv)
        lo *= inv[:,None]
        hi *= inv[:,None]
    else:
        s = gl.minimum(gl.maximum(peak/6.,2.**-9),448.).to(gl.float8e4nv)
        bits = s.to(gl.uint8,bitcast=True)
        lo = gl.div_rn(lo,s.to(gl.float32)[:,None])
        hi = gl.div_rn(hi,s.to(gl.float32)[:,None])
    packed = _pack(lo,hi)
    gl.store(ptr,packed.to(gl.uint8),active)
    gl.store(sptr,bits,active)
