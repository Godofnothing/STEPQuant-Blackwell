"""SM100 FP4 storage: one contiguous [key, group] tile per value group.

Each slot contains all nibble pairs, then all scale bytes, both ordered by
[head, value_group, key]. The low nibble holds the even value coordinate.
NVFP4 uses a fixed tensor scale of 1 (no cross-CTA max in the decode path).
"""
import triton as tr
import triton.language as tl


@tr.jit
def _scale(bits, MX: tl.constexpr):
    if MX:
        # The encoder emits normal power-of-two scales (codes 1..254).
        normal = (bits.to(tl.int32) << 23).to(tl.float32, bitcast=True)
        return tl.where(bits == 0, 2.**-127, tl.where(bits == 255, float('nan'), normal))
    else:
        return bits.to(tl.float8e4nv, bitcast=True).to(tl.float32)


@tr.jit
def load_group(page, group, active, GROUPS: tl.constexpr, G: tl.constexpr, R: tl.constexpr):
    pair = tl.load(page + group[:, None] * (G // 2) + tl.arange(0, G // 2)[None, :], active, 0)
    bits = tl.load(page + GROUPS * (G // 2) + group, active, 0)
    half2 = tl.inline_asm_elementwise(
        '{ .reg .b8 a,b; mov.b16 {a,b}, $1; cvt.rn.f16x2.e2m1x2 $0, a; }',
        constraints='=r,h', args=[pair.to(tl.uint16)], dtype=tl.uint32, is_pure=True, pack=1)
    lo = half2.to(tl.uint16).to(tl.float16, bitcast=True)
    hi = (half2 >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
    return tl.reshape(tl.join(lo, hi), (R, G)).to(tl.float32) * _scale(bits, G == 32)[:, None]


@tr.jit
def store_group(page, group, active, x, GROUPS: tl.constexpr, G: tl.constexpr, R: tl.constexpr):
    peak = tl.max(tl.abs(x), 1)
    target = peak / 6.
    if G == 32:
        # Round the positive block scale up to a normal FP32 power of two.
        u = target.to(tl.uint32, bitcast=True)
        bits = tl.minimum(254, tl.maximum(1, (u >> 23) + ((u & 0x7fffff) != 0))).to(tl.uint8)
    else:
        bits = tl.clamp(target, 2.**-9, 448.).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    s = _scale(bits, G == 32)
    if G == 32:
        # Reciprocal of an emitted MX power-of-two scale is exact.
        normalized = x * tl.div_rn(1., s)[:, None]
    else:
        normalized = tl.div_rn(x, s[:, None])
    lo, hi = tl.split(tl.reshape(normalized, (R, G // 2, 2)))
    pair = tl.inline_asm_elementwise(
        '{ .reg .b8 a; cvt.rn.satfinite.e2m1x2.f32 a, $2, $1; mov.b16 $0, {a,0}; }',
        constraints='=h,f,f', args=[lo, hi], dtype=tl.uint16, is_pure=True, pack=1)
    tl.store(page + group[:, None] * (G // 2) + tl.arange(0, G // 2)[None, :], pair.to(tl.uint8), active)
    tl.store(page + GROUPS * (G // 2) + group, bits, active)


@tr.jit
def codec(Data, Slots, State, H: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
          G: tl.constexpr, R: tl.constexpr, ENCODE: tl.constexpr):
    batch, head, block = tl.program_id(0).to(tl.int64), tl.program_id(1), tl.program_id(2)
    vg = block % (V // G)
    i = block // (V // G) * R + tl.arange(0, R)
    j = vg * G + tl.arange(0, G)
    slot = tl.load(Slots + batch).to(tl.int64)
    groups: tl.constexpr = H * K * (V // G)
    page = Data + tl.maximum(slot, 0) * (groups * (G // 2 + 1))
    group = (head * (V // G) + vg) * K + i
    ptr = State + ((batch * H + head) * K + i[:, None]) * V + j[None, :]
    if ENCODE:
        store_group(page, group, slot > 0, tl.load(ptr).to(tl.float32), groups, G, R)
    else:
        tl.store(ptr, load_group(page, group, slot > 0, groups, G, R))
