"""Blackwell MXFP4/6/8 pages: packed quartets followed by one E8M0 per group."""
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._layouts import BlockedLayout, SliceLayout
from triton.language.target_info import cuda_capability_geq
from .mx_wide_io import load_quartets, store_quartets


@triton.constexpr_function
def next_power_of_2(n):
    # SGLang replaces triton.next_power_of_2 with a plain Python function,
    # which cannot be referenced from a Gluon JIT kernel.
    return 1 << (n - 1).bit_length()


@gluon.jit
def _max4(a0, a1, a2, a3, b0, b1, b2, b3):
    return gl.maximum(a0, b0), gl.maximum(a1, b1), gl.maximum(a2, b2), gl.maximum(a3, b3)


@gluon.jit
def _sum4(a0, a1, a2, a3, b0, b1, b2, b3):
    return a0 + b0, a1 + b1, a2 + b2, a3 + b3


@gluon.jit
def _sum8(a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7):
    return a0 + b0, a1 + b1, a2 + b2, a3 + b3, a4 + b4, a5 + b5, a6 + b6, a7 + b7


@gluon.jit
def _mul2v(a, b, x, y):
    if cuda_capability_geq(10):
        return gl.inline_asm_elementwise(
            '{ .reg .b64 u,v,c; mov.b64 u, {$2,$3}; mov.b64 v, {$4,$5}; '
            'mul.rn.f32x2 c, u, v; mov.b64 {$0,$1}, c; }',
            constraints='=f,=f,f,f,f,f', args=[a, b, x, y],
            dtype=(gl.float32, gl.float32), is_pure=True, pack=1,
        )
    else:
        return a * x, b * y


@gluon.jit
def _fp16_scale(c):
    return gl.minimum(gl.maximum(c, 2.**-24), 65504.).to(gl.float16).to(gl.float32)


@gluon.jit
def _rcp(c):
    return gl.extra.libdevice.fast_dividef(1.0, c)


@gluon.jit
def _refit_encode_pair(u0, u1, c0, c1, metric, FMT: gl.constexpr):
    ic0, ic1 = _rcp(c0)[None, :], _rcp(c1)[None, :]
    q0, q1 = _mul2v(ic0, ic1, u0, u1)
    z0, z1 = _decode_pair(_encode_pair(q0, q1, FMT), FMT)
    mz0, mz1 = _mul2v(metric[:, None], metric[:, None], z0, z1)
    n0, d0 = _mul2v(mz0, mz0, u0, z0)
    n1, d1 = _mul2v(mz1, mz1, u1, z1)
    n0, d0, n1, d1 = gl.reduce((n0, d0, n1, d1), 0, _sum4)
    c0 = _fp16_scale(gl.where(d0 > 0., gl.extra.libdevice.fast_dividef(n0, gl.where(d0 > 0., d0, 1.)), c0))
    c1 = _fp16_scale(gl.where(d1 > 0., gl.extra.libdevice.fast_dividef(n1, gl.where(d1 > 0., d1, 1.)), c1))
    ic0, ic1 = _rcp(c0)[None, :], _rcp(c1)[None, :]
    q0, q1 = _mul2v(ic0, ic1, u0, u1)
    return _encode_pair(q0, q1, FMT), c0, c1


@gluon.jit
def _encode_pair(x, y, FMT: gl.constexpr):
    if FMT == 'e2m1':
        return gl.inline_asm_elementwise(
            '{ .reg .b8 a; cvt.rn.satfinite.e2m1x2.f32 a, $2, $1; mov.b16 $0, {a,0}; }',
            '=h,f,f', [x, y], dtype=gl.uint16, is_pure=True, pack=1).to(gl.uint32)
    else:
        return gl.inline_asm_elementwise(
            'cvt.rn.satfinite.' + FMT + 'x2.f32 $0, $2, $1;', '=h,f,f',
            [x, y], dtype=gl.uint16, is_pure=True, pack=1).to(gl.uint32)


@gluon.jit
def _decode_pair(pair, FMT: gl.constexpr):
    if FMT == 'e2m1':
        return gl.inline_asm_elementwise(
            '{ .reg .b32 h; .reg .b16 a,b; .reg .b8 p,z; mov.b16 {p,z}, $2; '
            'cvt.rn.f16x2.e2m1x2 h, p; mov.b32 {a,b}, h; cvt.f32.f16 $0, a; cvt.f32.f16 $1, b; }',
            '=f,=f,h', [pair.to(gl.uint16)],
            dtype=(gl.float32, gl.float32), is_pure=True, pack=1)
    else:
        return gl.inline_asm_elementwise(
            '{ .reg .b32 h; .reg .b16 a,b; cvt.rn.f16x2.' + FMT + 'x2 h, $2; '
            'mov.b32 {a,b}, h; cvt.f32.f16 $0, a; cvt.f32.f16 $1, b; }',
            '=f,=f,h', [pair.to(gl.uint16)],
            dtype=(gl.float32, gl.float32), is_pure=True, pack=1)


@gluon.jit
def _rescale(x, scale):
    # Scaling a finite FP4/6/8 element by E8M0 is exact in FP32, even at
    # 2^-127. At the top edge (e.g. 2^128 after element RNE), round toward
    # zero to materialize FLT_MAX instead of poisoning the next step with inf.
    return gl.inline_asm_elementwise('mul.rz.f32 $0, $1, $2;', '=f,f,f',
                                    [x,scale],dtype=gl.float32,is_pure=True,pack=1)


@gluon.jit
def read_tile(page, group, p, active, GROUPS: gl.constexpr, FMT: gl.constexpr,
              cp=None, col_active=True, DUAL: gl.constexpr = False,
              ALIGNED: gl.constexpr = False):
    Q: gl.constexpr = 2 if FMT == 'e2m1' else 3 if FMT == 'e2m3' or FMT == 'e3m2' else 4
    group = group.to(gl.int64)
    active = gl.full(group.shape, True, gl.int1, group.type.layout) & active
    w = load_quartets(page, group, p, active, Q, ALIGNED)
    if Q == 2:
        a = w & 0xff
        b = (w >> 8) & 0xff
    elif Q == 3:
        # PTX stores FP6 in the low six bits of each byte.
        a = (w & 63) | (((w >> 6) & 63) << 8)
        b = ((w >> 12) & 63) | ((w >> 18) << 8)
    else:
        a = w
        b = w >> 16
    x0, x1 = _decode_pair(a, FMT)
    x2, x3 = _decode_pair(b, FMT)
    if DUAL:
        # Apply FP16 column factor before E8M0 row scale: |z*c| <= 3.8e9 never
        # overflows FP32, avoiding premature saturation at the FLT_MAX edge.
        c0 = gl.load(cp, col_active, 0.).to(gl.float32)[None, :]
        c1 = gl.load(cp + 1, col_active, 0.).to(gl.float32)[None, :]
        c2 = gl.load(cp + 2, col_active, 0.).to(gl.float32)[None, :]
        c3 = gl.load(cp + 3, col_active, 0.).to(gl.float32)[None, :]
        x0, x1 = _mul2v(c0, c1, x0, x1)
        x2, x3 = _mul2v(c2, c3, x2, x3)
    bits = gl.load(page + GROUPS * (8 * Q) + group, active, 0).to(gl.uint32)
    scale = gl.where(bits == 0, 0x00400000, gl.where(bits == 255, 0x7fc00000, bits << 23))
    s = scale.to(gl.float32, bitcast=True)[:, None]
    return _rescale(x0,s), _rescale(x1,s), _rescale(x2,s), _rescale(x3,s)


@gluon.jit
def write_tile(page, group, p, active, x0, x1, x2, x3, GROUPS: gl.constexpr, FMT: gl.constexpr,
               ALIGNED: gl.constexpr = False):
    Q: gl.constexpr = 2 if FMT == 'e2m1' else 3 if FMT == 'e2m3' or FMT == 'e3m2' else 4
    # Max normals are 6, 7.5, 28, 448, 57344. Compare significands to
    # compute ceil(log2(peak / max_normal)) without a rounded division.
    E: gl.constexpr = 2 if FMT == 'e2m1' or FMT == 'e2m3' else 4 if FMT == 'e3m2' else 8 if FMT == 'e4m3' else 15
    M: gl.constexpr = 0x400000 if FMT == 'e2m1' else 0x700000 if FMT == 'e2m3' else 0x600000
    MIN_BITS: gl.constexpr = 1 if FMT == 'e2m1' else 0
    x0, x1 = x0.to(gl.float32), x1.to(gl.float32)
    x2, x3 = x2.to(gl.float32), x3.to(gl.float32)
    peak = gl.max(gl.maximum(gl.maximum(gl.abs(x0), gl.abs(x1)),
                             gl.maximum(gl.abs(x2), gl.abs(x3))), 1)
    u = peak.to(gl.int32, bitcast=True)
    bits = gl.minimum(254, gl.maximum(MIN_BITS, (u >> 23) - E + ((u & 0x7fffff) > M)))
    inv = gl.where(bits == 254, 0x00400000, (254 - bits) << 23).to(gl.float32, bitcast=True)[:, None]
    s0, s1 = _mul2v(inv, inv, x0, x1)
    s2, s3 = _mul2v(inv, inv, x2, x3)
    a = _encode_pair(s0, s1, FMT)
    b = _encode_pair(s2, s3, FMT)
    if Q == 2:
        w = (a & 0xff) | ((b & 0xff) << 8)
    elif Q == 3:
        w = (a & 63) | (((a >> 8) & 63) << 6) | ((b & 63) << 12) | (((b >> 8) & 63) << 18)
    else:
        w = a | (b << 16)
    group = group.to(gl.int64)
    active = gl.full(group.shape, True, gl.int1, group.type.layout) & active
    store_quartets(page, group, p, active, w, Q, ALIGNED)
    gl.store(page + GROUPS * (8 * Q) + group, bits.to(gl.uint8), active)


@gluon.jit
def write_tile_dual(page, group, p, active, col_active, x0, x1, x2, x3,
                    cp, w, inv_w, GROUPS: gl.constexpr, FMT: gl.constexpr,
                    K_PADDED: gl.constexpr = True, ALIGNED: gl.constexpr = False):
    """Key-row-aware dual-axis writeback: E8M0 row-group scale + weighted FP16 columns."""
    Q: gl.constexpr = 2 if FMT == 'e2m1' else 3 if FMT == 'e2m3' or FMT == 'e3m2' else 4
    QMAX: gl.constexpr = 6.0 if FMT == 'e2m1' else 7.5 if FMT == 'e2m3' else 28.0 if FMT == 'e3m2' else 448.0 if FMT == 'e4m3' else 57344.0
    group = group.to(gl.int64)
    active = gl.full(group.shape, True, gl.int1, group.type.layout) & active
    x0, x1 = x0.to(gl.float32), x1.to(gl.float32)
    x2, x3 = x2.to(gl.float32), x3.to(gl.float32)
    w, inv_w = w.to(gl.float32), inv_w.to(gl.float32)
    if K_PADDED:
        x0 = gl.where(active[:, None], x0, 0.)
        x1 = gl.where(active[:, None], x1, 0.)
        x2 = gl.where(active[:, None], x2, 0.)
        x3 = gl.where(active[:, None], x3, 0.)
        w = gl.where(active, w, 0.)
        inv_w = gl.where(active, inv_w, 0.)

    # Prescale each entry by 1/32 via SM100 f32x2 before summing so even
    # constant 2^126 or FLT_MAX blocks never overflow FP32 (exact on >= 2^-121).
    s0, s1 = _mul2v(0.03125, 0.03125, gl.abs(x0), gl.abs(x1))
    s2, s3 = _mul2v(0.03125, 0.03125, gl.abs(x2), gl.abs(x3))
    m = gl.sum((s0 + s1) + (s2 + s3), 1)
    y_sc = m * inv_w
    # Nearest power-of-two in log space (midpoint sqrt(2) -> mantissa 0x3504f4).
    # Clamps +inf (from FLT_MAX * inv_w) to 254 and zero/tiny blocks to 0.
    u_bits = y_sc.to(gl.int32, bitcast=True)
    bits = gl.where(u_bits >= 0x00800000,
                    gl.minimum(254, (u_bits >> 23) + ((u_bits & 0x7fffff) >= 0x3504f4).to(gl.int32)),
                    (u_bits >= 0x005a827a).to(gl.int32))
    inv_r = gl.where(bits == 254, 0x00400000, (254 - bits) << 23).to(gl.float32, bitcast=True)[:, None]
    u0, u1 = _mul2v(inv_r, inv_r, x0, x1)
    u2, u3 = _mul2v(inv_r, inv_r, x2, x3)

    # Single 4-tuple reduction for initial column maxima (saves 3 CTA barriers).
    m0, m1, m2, m3 = gl.reduce((gl.abs(u0), gl.abs(u1), gl.abs(u2), gl.abs(u3)), 0, _max4)
    c0, c1 = _fp16_scale(gl.extra.libdevice.fast_dividef(m0, QMAX)), _fp16_scale(gl.extra.libdevice.fast_dividef(m1, QMAX))
    c2, c3 = _fp16_scale(gl.extra.libdevice.fast_dividef(m2, QMAX)), _fp16_scale(gl.extra.libdevice.fast_dividef(m3, QMAX))

    # Floored relative-exponent shift of w * r (requires normal positive FP32 w,
    # enforced by normalized_dual_impact): keeps squared weights in [0, 4) without
    # FP32 overflow; rows > 60 exponents below CTA max are floored at 2^-60.
    w_bits = w.to(gl.int32, bitcast=True)
    ew = w_bits >> 23
    exp_wr = gl.where(active & (w_bits > 0), ew + bits, 0) if K_PADDED else gl.where(w_bits > 0, ew + bits, 0)
    shift = gl.max(exp_wr, 0)
    w_mant = ((w_bits & 0x7fffff) | 0x3f800000).to(gl.float32, bitcast=True)
    rel_e = gl.maximum(exp_wr - shift, -60) + 127
    t_norm = w_mant * (rel_e << 23).to(gl.float32, bitcast=True)
    if K_PADDED:
        t_norm = gl.where(active & (w_bits > 0), t_norm, 0.)
    else:
        t_norm = gl.where(w_bits > 0, t_norm, 0.)
    metric = t_norm * t_norm

    a, c0, c1 = _refit_encode_pair(u0, u1, c0, c1, metric, FMT)
    b, c2, c3 = _refit_encode_pair(u2, u3, c2, c3, metric, FMT)
    if Q == 2:
        word = (a & 0xff) | ((b & 0xff) << 8)
    elif Q == 3:
        word = (a & 63) | (((a >> 8) & 63) << 6) | ((b & 63) << 12) | (((b >> 8) & 63) << 18)
    else:
        word = a | (b << 16)
    store_quartets(page, group, p, active, word, Q, ALIGNED)
    gl.store(page + GROUPS * (8 * Q) + group, bits.to(gl.uint8), active)
    gl.store(cp, c0.to(gl.float16), col_active)
    gl.store(cp + 1, c1.to(gl.float16), col_active)
    gl.store(cp + 2, c2.to(gl.float16), col_active)
    gl.store(cp + 3, c3.to(gl.float16), col_active)


@gluon.jit
def _codec(Data, Slots, State, H: gl.constexpr, K: gl.constexpr, V: gl.constexpr,
           FMT: gl.constexpr, ENCODE: gl.constexpr, R: gl.constexpr, SLOTS: gl.constexpr,
           ALIGNED: gl.constexpr = False, Columns=None, DUAL: gl.constexpr = False):
    L: gl.constexpr = BlockedLayout([1, 1], [4, 8], [4, 1], [1, 0])
    batch = gl.program_id(0).to(gl.int64)
    hv = gl.program_id(1).to(gl.int64) * (V // 32) + gl.program_id(2) % (V // 32)
    key = (gl.program_id(2).to(gl.int64) // (V // 32)) * R + gl.arange(0, R, layout=gl.constexpr(SliceLayout(1, L)))
    p = gl.arange(0, 8, layout=gl.constexpr(SliceLayout(0, L)))
    slot = gl.load(Slots + batch).to(gl.int64)
    GROUPS: gl.constexpr = H * (V // 32) * K
    WIDTH: gl.constexpr = 17 if FMT == 'e2m1' else 25 if FMT == 'e2m3' or FMT == 'e3m2' else 33
    valid = (slot > 0) & (slot < SLOTS)
    safe_slot = gl.where(valid, slot, 0)
    page = Data + safe_slot * (GROUPS * WIDTH)
    head = hv // (V // 32)
    vg = hv % (V // 32)
    group = hv * K + key
    active = valid & (key < K)
    v = vg * 32 + p * 4
    row = (batch * H + head) * K + key
    ptr = State + row[:, None] * V + v[None, :]
    if ENCODE:
        x0 = gl.load(ptr, active[:, None], 0)
        x1 = gl.load(ptr + 1, active[:, None], 0)
        x2 = gl.load(ptr + 2, active[:, None], 0)
        x3 = gl.load(ptr + 3, active[:, None], 0)
        write_tile(page, group, p, active, x0, x1, x2, x3, GROUPS, FMT, ALIGNED)
    else:
        cp = Columns + (safe_slot * H + head) * V + v if DUAL else None
        x0, x1, x2, x3 = read_tile(page, group, p, active, GROUPS, FMT, cp, valid, DUAL, ALIGNED)
        gl.store(ptr, x0, key[:, None] < K)
        gl.store(ptr + 1, x1, key[:, None] < K)
        gl.store(ptr + 2, x2, key[:, None] < K)
        gl.store(ptr + 3, x3, key[:, None] < K)


def codec(data, slots, state, fmt, encode):
    """Encode from or materialize into contiguous [B,H,K,V] state in place."""
    b, h, k, v = state.shape
    if fmt not in ('e2m1', 'e2m3', 'e3m2', 'e4m3', 'e5m2') or v % 32:
        raise ValueError('expected an MXFP4/6/8 format and complete groups of 32')
    groups = h * (v // 32) * k
    aligned = (data.data_ptr() % 2 == 0 and groups % 2 == 0) if fmt == 'e2m1' else (data.data_ptr() % 4 == 0 and groups % 4 == 0)
    _codec[(b, h, (v // 32)*triton.cdiv(k, 16))](
        data, slots, state, h, k, v, fmt, encode, 16, data.shape[0], ALIGNED=aligned, num_warps=4)


@gluon.jit
def _codec_dual(Data, Columns, Impact, InvImpact, Slots, State,
                H: gl.constexpr, K: gl.constexpr, V: gl.constexpr,
                FMT: gl.constexpr, ENCODE: gl.constexpr, SLOTS: gl.constexpr,
                LANES: gl.constexpr = 4, WARPS: gl.constexpr = 4,
                ALIGNED: gl.constexpr = False):
    K_PAD: gl.constexpr = next_power_of_2(K)
    L: gl.constexpr = BlockedLayout([1, 8 // LANES], [32 // LANES, LANES], [WARPS, 1], [1, 0])
    i = gl.arange(0, K_PAD, layout=gl.constexpr(SliceLayout(1, L)))
    p = gl.arange(0, 8, layout=gl.constexpr(SliceLayout(0, L)))
    batch = gl.program_id(0).to(gl.int64)
    head = gl.program_id(1).to(gl.int64)
    vg = gl.program_id(2).to(gl.int64)
    slot = gl.load(Slots + batch).to(gl.int64)
    valid = (slot > 0) & (slot < SLOTS)
    GROUPS: gl.constexpr = H * (V // 32) * K
    WIDTH: gl.constexpr = 17 if FMT == 'e2m1' else 25 if FMT == 'e2m3' or FMT == 'e3m2' else 33
    safe_slot = gl.where(valid, slot, 0)
    page = Data + safe_slot * (GROUPS * WIDTH)
    group = (head * (V // 32) + vg) * K + i
    active = valid & (i < K)
    v = vg * 32 + p * 4
    cp = Columns + (safe_slot * H + head) * V + v
    row = (batch * H + head) * K + i
    ptr = State + row[:, None] * V + v[None, :]
    if ENCODE:
        x0 = gl.load(ptr, active[:, None], 0)
        x1 = gl.load(ptr + 1, active[:, None], 0)
        x2 = gl.load(ptr + 2, active[:, None], 0)
        x3 = gl.load(ptr + 3, active[:, None], 0)
        w = gl.load(Impact + head * K + i, i < K, 0.)
        inv_w = gl.load(InvImpact + head * K + i, i < K, 0.)
        write_tile_dual(page, group, p, active, valid, x0, x1, x2, x3, cp, w, inv_w,
                        GROUPS, FMT, K_PAD != K, ALIGNED)
    else:
        x0, x1, x2, x3 = read_tile(page, group, p, active, GROUPS, FMT, cp, valid, True, ALIGNED)
        gl.store(ptr, x0, i[:, None] < K)
        gl.store(ptr + 1, x1, i[:, None] < K)
        gl.store(ptr + 2, x2, i[:, None] < K)
        gl.store(ptr + 3, x3, i[:, None] < K)


def codec_dual(data, columns, impact, inv_impact, slots, state, fmt, encode, lanes=4, warps=4):
    """Encode from or materialize into contiguous [B,H,K,V] state with dual-axis columns."""
    b, h, k, v = state.shape
    if fmt not in ('e2m1', 'e2m3', 'e3m2', 'e4m3', 'e5m2') or v % 32:
        raise ValueError('expected an MXFP4/6/8 format and complete groups of 32')
    groups = h * (v // 32) * k
    aligned = (data.data_ptr() % 2 == 0 and groups % 2 == 0) if fmt == 'e2m1' else (data.data_ptr() % 4 == 0 and groups % 4 == 0)
    if not encode:
        _codec[(b, h, (v // 32) * triton.cdiv(k, 16))](
            data, slots, state, h, k, v, fmt, False, 16, data.shape[0],
            ALIGNED=aligned, Columns=columns, DUAL=True, num_warps=4)
        return
    _codec_dual[(b, h, v // 32)](
        data, columns, impact, inv_impact, slots, state, h, k, v, fmt, encode,
        data.shape[0], LANES=lanes, WARPS=warps, ALIGNED=aligned,
        num_warps=warps, enable_fp_fusion=False)
