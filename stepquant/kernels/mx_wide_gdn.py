"""Fused GDN decode for MXFP4/MXFP6/MXFP8. Launch on (batch, H, V // 32)
with num_warps=WARPS. Each CTA owns all K rows of one value block.
"""
from .mx_wide_codec import next_power_of_2
from triton.experimental import gluon
import triton.experimental.gluon.language as gl
from triton.experimental.gluon.language._layouts import BlockedLayout, SliceLayout
from triton.language.target_info import cuda_capability_geq

from .mx_wide_codec import _sum4, read_tile, write_tile, write_tile_dual


@gluon.jit
def _mul2(s, x, y):
    # Adjacent value coordinates are already in the same thread. Packing
    # registers for the SM100 ALU doesn't require any lane shuffles.
    if cuda_capability_geq(10):
        return gl.inline_asm_elementwise(
            "{ .reg .b64 a,b,c; mov.b64 a, {$2,$2}; mov.b64 b, {$3,$4}; "
            "mul.rn.f32x2 c, a, b; mov.b64 {$0,$1}, c; }",
            constraints="=f,=f,f,f,f", args=[s, x, y],
            dtype=(gl.float32, gl.float32), is_pure=True, pack=1,
        )
    else:
        return s * x, s * y


@gluon.jit
def _fma2(k, d0, d1, x0, x1):
    if cuda_capability_geq(10):
        return gl.inline_asm_elementwise(
            '{ .reg .b64 a,b,c; mov.b64 a, {$2,$2}; mov.b64 b, {$3,$4}; '
            'mov.b64 c, {$5,$6}; fma.rn.f32x2 c, a, b, c; mov.b64 {$0,$1}, c; }',
            constraints='=f,=f,f,f,f,f,f', args=[k, d0, d1, x0, x1],
            dtype=(gl.float32, gl.float32), is_pure=True, pack=1,
        )
    else:
        return x0 + k * d0, x1 + k * d1


@gluon.jit
def _step4(x0, x1, x2, x3, decay, q, k, beta, vp, op, active):
    x0, x1 = _mul2(decay, x0.to(gl.float32), x1.to(gl.float32))
    x2, x3 = _mul2(decay, x2.to(gl.float32), x3.to(gl.float32))
    k0, k1 = _mul2(k[:, None], x0, x1)
    k2, k3 = _mul2(k[:, None], x2, x3)
    s0, s1, s2, s3 = gl.reduce((k0, k1, k2, k3), 0, _sum4)
    d0 = beta * (gl.load(vp).to(gl.float32) - s0)
    d1 = beta * (gl.load(vp + 1).to(gl.float32) - s1)
    d2 = beta * (gl.load(vp + 2).to(gl.float32) - s2)
    d3 = beta * (gl.load(vp + 3).to(gl.float32) - s3)
    x0, x1 = _fma2(k[:, None], d0[None, :], d1[None, :], x0, x1)
    x2, x3 = _fma2(k[:, None], d2[None, :], d3[None, :], x2, x3)
    q0, q1 = _mul2(q[:, None], x0, x1)
    q2, q3 = _mul2(q[:, None], x2, x3)
    y0, y1, y2, y3 = gl.reduce((q0, q1, q2, q3), 0, _sum4)
    gl.store(op, gl.where(active, y0, 0.))
    gl.store(op + 1, gl.where(active, y1, 0.))
    gl.store(op + 2, gl.where(active, y2, 0.))
    gl.store(op + 3, gl.where(active, y3, 0.))
    return x0, x1, x2, x3


@gluon.jit
def decode(Data, Slots, Q, Key, Val, Gate, Beta, Out, ALog, Bias,
           H: gl.constexpr, HK: gl.constexpr, K: gl.constexpr, V: gl.constexpr,
           FMT: gl.constexpr, QS: gl.constexpr, KS: gl.constexpr, VS: gl.constexpr,
           SCALE: gl.constexpr, NORMALIZE: gl.constexpr, RAW: gl.constexpr, SLOTS: gl.constexpr,
           LANES: gl.constexpr = 4, WARPS: gl.constexpr = 4,
           Columns=None, Impact=None, InvImpact=None, DUAL: gl.constexpr = False,
           SPLIT_V: gl.constexpr = False, ALIGNED: gl.constexpr = False):
    gl.static_assert(FMT == 'e2m1' or FMT == 'e2m3' or FMT == 'e3m2' or FMT == 'e4m3' or FMT == 'e5m2')
    gl.static_assert(V % 32 == 0 and H % HK == 0)
    gl.static_assert(LANES == 1 or LANES == 2 or LANES == 4 or LANES == 8)
    gl.static_assert(WARPS == 1 or WARPS == 2 or WARPS == 4 or WARPS == 8)
    K_PAD: gl.constexpr = next_power_of_2(K)
    if SPLIT_V:
        gl.static_assert(LANES * WARPS <= 8)
        L: gl.constexpr = BlockedLayout([1, 8 // (LANES * WARPS)], [32 // LANES, LANES], [1, WARPS], [1, 0])
    else:
        L: gl.constexpr = BlockedLayout([1, 8 // LANES], [32 // LANES, LANES], [WARPS, 1], [1, 0])
    i = gl.arange(0, K_PAD, layout=gl.constexpr(SliceLayout(1, L)))
    p = gl.arange(0, 8, layout=gl.constexpr(SliceLayout(0, L)))
    batch = gl.program_id(0).to(gl.int64)
    head = gl.program_id(1).to(gl.int64)
    vg = gl.program_id(2).to(gl.int64)
    slot = gl.load(Slots + batch).to(gl.int64)
    active = (slot > 0) & (slot < SLOTS)
    GROUPS: gl.constexpr = H * (V // 32) * K
    PAYLOAD: gl.constexpr = 16 if FMT == 'e2m1' else 24 if FMT == 'e2m3' or FMT == 'e3m2' else 32
    safe_slot = gl.where(active, slot, 0)
    page = Data + safe_slot * (GROUPS * (PAYLOAD + 1))
    group = (head * (V // 32) + vg) * K + i
    live_rows = active & (i < K)
    v = vg * 32 + p * 4
    cp = Columns + (safe_slot * H + head) * V + v if DUAL else None
    x0, x1, x2, x3 = read_tile(page, group, p, live_rows, GROUPS, FMT, cp, active, DUAL, ALIGNED)

    hk = head // (H // HK)
    q = gl.load(Q + batch * QS + hk * K + i, i < K, 0).to(gl.float32)
    k = gl.load(Key + batch * KS + hk * K + i, i < K, 0).to(gl.float32)
    g = gl.load(Gate + batch * H + head).to(gl.float32)
    beta = gl.load(Beta + batch * H + head).to(gl.float32)
    if RAW:
        u = g + gl.load(Bias + head).to(gl.float32)
        softplus = gl.where(u > 20., u, gl.extra.libdevice.log1p(gl.exp(gl.minimum(u, 20.))))
        g = -gl.exp(gl.load(ALog + head).to(gl.float32)) * softplus
        beta = 1. / (1. + gl.exp(-beta))
    if NORMALIZE:
        q *= gl.rsqrt(gl.sum(q * q, 0) + 1e-6)
        k *= gl.rsqrt(gl.sum(k * k, 0) + 1e-6)
    q *= SCALE
    decay = gl.exp(g)
    vp = Val + batch * VS + head * V + v
    op = Out + (batch * H + head) * V + v
    x0, x1, x2, x3 = _step4(x0, x1, x2, x3, decay, q, k, beta, vp, op, active)
    if DUAL:
        w = gl.load(Impact + head * K + i, i < K, 0.)
        inv_w = gl.load(InvImpact + head * K + i, i < K, 0.)
        write_tile_dual(page, group, p, live_rows, active, x0, x1, x2, x3, cp, w, inv_w,
                        GROUPS, FMT, K_PAD != K, ALIGNED)
    else:
        write_tile(page, group, p, live_rows, x0, x1, x2, x3, GROUPS, FMT, ALIGNED)
