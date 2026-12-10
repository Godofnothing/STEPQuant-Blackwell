"""Word-wide I/O candidate for the tightly packed MX codec payload (not scales)."""
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def load_quartets(page, group, p, active, Q: gl.constexpr, ALIGNED: gl.constexpr = False):
    gl.static_assert(Q == 2 or Q == 3 or Q == 4)
    if Q == 2 and ALIGNED:
        row = page.to(gl.pointer_type(gl.uint16)) + group[:, None] * 8
        w = gl.load(row + p[None, :], active[:, None], 0).to(gl.uint32)
    elif Q != 2 and (ALIGNED or (page.to(gl.uint64) & 3) == 0):
        row = page.to(gl.pointer_type(gl.uint32)) + group[:, None] * (2 * Q)
        if Q == 4:
            w = gl.load(row + p[None, :], active[:, None], 0)
        else:
            # Three little-endian words per four lanes; the fourth lane
            # never dereferences its address, even at the end of the page.
            k = p & 3
            d = gl.load(row + ((p // 4) * 3 + k)[None, :],
                        active[:, None] & (k < 3)[None, :], 0)
            idx = gl.full(d.shape, 0, gl.int32, d.type.layout) + ((p & 4) | ((p - 1) & 3))[None, :]
            prev = gl.gather(d, idx, 1)
            # Low 24 bits of (prev:current byte window). For k=0 the
            # funnel shift returns d unchanged, so prev is irrelevant.
            w = gl.inline_asm_elementwise('shf.l.wrap.b32 $0, $1, $2, $3;',
                                          '=r,r,r,r', [prev, d, (k * 8)[None, :]],
                                          dtype=gl.uint32, is_pure=True, pack=1) & 0xffffff
    else:
        # Slot strides include the scale trailer and need not be aligned.
        ptr = page + group[:, None] * (8 * Q) + (p * Q)[None, :]
        w = gl.load(ptr, active[:, None], 0).to(gl.uint32)
        for i in gl.static_range(1, Q):
            w |= gl.load(ptr + i, active[:, None], 0).to(gl.uint32) << (8 * i)
    return w


@gluon.jit
def store_quartets(page, group, p, active, w, Q: gl.constexpr, ALIGNED: gl.constexpr = False):
    gl.static_assert(Q == 2 or Q == 3 or Q == 4)
    if Q == 2 and ALIGNED:
        row = page.to(gl.pointer_type(gl.uint16)) + group[:, None] * 8
        gl.store(row + p[None, :], w.to(gl.uint16), active[:, None])
    elif Q != 2 and (ALIGNED or (page.to(gl.uint64) & 3) == 0):
        row = page.to(gl.pointer_type(gl.uint32)) + group[:, None] * (2 * Q)
        if Q == 4:
            gl.store(row + p[None, :], w, active[:, None])
        else:
            k = p & 3
            idx = gl.full(w.shape, 0, gl.int32, w.type.layout) + ((p & 4) | ((p + 1) & 3))[None, :]
            nxt = gl.gather(w, idx, 1)
            # Word k starts k bytes into quartet k and ends in quartet k+1.
            d = ((w & 0xffffff) >> (8 * k)[None, :]) | (nxt << (24 - 8 * k)[None, :])
            gl.store(row + ((p // 4) * 3 + k)[None, :], d,
                     active[:, None] & (k < 3)[None, :])
    else:
        ptr = page + group[:, None] * (8 * Q) + (p * Q)[None, :]
        for i in gl.static_range(Q):
            gl.store(ptr + i, (w >> (8 * i)).to(gl.uint8), active[:, None])
