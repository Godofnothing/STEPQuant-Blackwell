"""CuTe DSL one-token FP4 GDN. Warm each shape/knob tuple before capture.

Each warp covers eight K rows by four pair lanes. A lane keeps both FP4
components in registers through the update. XOR shuffles along K implement
column projections; shuffles in the orthogonal direction fit each row scale.
Only per-warp column sums cross shared memory. With two groups, disjoint
contiguous warp teams own adjacent V groups (no cross-group reduction).
"""
from functools import lru_cache

import torch
import cutlass
import cutlass.cute as cute
from cutlass import Float16, Float32, Float8E4M3FN, Int32, Int64, Uint8, Uint16, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_compact_tensor
from cutlass.runtime import make_fake_stream
from cutlass.utils import SmemAllocator
from cuda.bindings import driver as cuda


@cute.jit
def _unpack(x):
    h = Uint32(llvm.inline_asm(
        Uint32.mlir_type, [Uint16(x).ir_value()],
        '{ .reg .b8 a,b; mov.b16 {a,b}, $1; cvt.rn.f16x2.e2m1x2 $0, a; }',
        '=r,h', has_side_effects=False, is_align_stack=False))
    return Float32(Uint16(h).bitcast(Float16)), Float32(Uint16(h >> 16).bitcast(Float16))


@cute.jit
def _pack(a, b):
    return Uint8(Uint16(llvm.inline_asm(
        Uint16.mlir_type, [a.ir_value(), b.ir_value()],
        '{ .reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p, $2, $1; mov.b16 $0, {p,0}; }',
        '=h,f,f', has_side_effects=False, is_align_stack=False)))


@cute.jit
def _pow2(bits):
    return (Int32(bits) << 23).bitcast(Float32) if bits != 0 else Float32(2.**-127)


@cute.jit
def _columns(acc, sm, tid, T: cutlass.Constexpr, G: cutlass.Constexpr, N: cutlass.Constexpr):
    # Column c belongs to (c//2)%4. The first four lanes publish each warp sum.
    for c in cutlass.range_constexpr(G // 4):
        x = acc[c]
        for d in cutlass.range_constexpr(3):
            x += cute.arch.shuffle_sync_bfly(x, 4 << d)
        if tid % 32 < 4:
            sm[tid // 32, (c // 2 * 4 + tid % 4) * 2 + c % 2] = x
    cute.arch.sync_threads()
    for c in cutlass.range_constexpr(G // 4):
        x = Float32(0)
        for w in cutlass.range_constexpr(T // N // 32):
            x += sm[tid // (T // N) * (T // N // 32) + w, (c // 2 * 4 + tid % 4) * 2 + c % 2]
        acc[c] = x


@cute.kernel
def _decode(data, slots, q, k, v, g, beta, out, G: cutlass.Constexpr,
            T: cutlass.Constexpr, N: cutlass.Constexpr, columns=None, impact=None,
            packed_math: cutlass.Constexpr = False):
    block, head, batch = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    team = T // N
    vg = block * N + tid // team
    lane = tid % 4
    row0 = tid % team // 4
    slot = Int64(slots[batch])
    sm = SmemAllocator().allocate_tensor(Float32, cute.make_layout((T // 32, G), stride=(G, 1)))
    if slot <= 0:
        if tid % team < G:
            out[batch, head, vg * G + tid % team] = Float32(0)
    else:
        decay = cute.math.exp(g[batch, head], fastmath=False)
        gate = beta[batch, head]
        rows = 128 // (team // 4)
        cols = G // 4
        vals = cute.make_rmem_tensor((cols, rows), Float32)
        acc = cute.make_rmem_tensor(cols, Float32)
        key = cute.make_rmem_tensor(rows, Float32)
        acc.fill(0.)
        first = (head * (128 // G) + vg) * 128
        scales = q.shape[1] * 128 * 64
        if cutlass.const_expr(columns is not None):
            factors = cute.make_rmem_tensor(cols, Float32)
            num = cute.make_rmem_tensor(cols, Float32)
            den = cute.make_rmem_tensor(cols, Float32)
            num.fill(0.)
            den.fill(0.)
            for c in cutlass.range_constexpr(cols):
                col = vg * G + (c // 2 * 4 + lane) * 2 + c % 2
                factors[c] = Float32(columns[slot, head, col])
        for i in cutlass.range_constexpr(rows):
            row = row0 + i * (team // 4)
            bits = data[slot, scales + first + row]
            if cutlass.const_expr(G == 16):
                scale = Float32(bits.bitcast(Float8E4M3FN))
            else:
                scale = _pow2(bits) if bits != 255 else Float32(float('nan'))
            key[i] = k[batch, head, row]
            for p in cutlass.range_constexpr(cols // 2):
                a, b = _unpack(data[slot, (first + row) * (G // 2) + 4 * p + lane])
                if cutlass.const_expr(packed_math):
                    c = 2 * p
                    pair = cute.arch.mul_packed_f32x2((a, b), (scale, scale))
                    pair = cute.arch.mul_packed_f32x2(pair, (decay, decay))
                    vals[c, i], vals[c+1, i] = pair
                    acc[c], acc[c+1] = cute.arch.fma_packed_f32x2(
                        (key[i], key[i]), pair, (acc[c], acc[c+1]))
                else:
                    a, b = a * scale, b * scale
                    if cutlass.const_expr(columns is not None):
                        a, b = a * factors[2*p], b * factors[2*p+1]
                    vals[2*p, i] = a * decay
                    vals[2*p+1, i] = b * decay
                    acc[2*p] += key[i] * vals[2*p, i]
                    acc[2*p+1] += key[i] * vals[2*p+1, i]
        _columns(acc, sm, tid, T, G, N)
        delta = cute.make_rmem_tensor(cols, Float32)
        for c in cutlass.range_constexpr(cols):
            col = vg * G + (c // 2 * 4 + lane) * 2 + c % 2
            delta[c] = gate * (v[batch, head, col] - acc[c])
        cute.arch.sync_threads()  # all warp sums consumed before sm is reused
        acc.fill(0.)
        for i in cutlass.range_constexpr(rows):
            row = row0 + i * (team // 4)
            query = q[batch, head, row]
            peak = Float32(0.)
            if cutlass.const_expr(packed_math):
                for p in cutlass.range_constexpr(cols // 2):
                    c = 2 * p
                    pair = cute.arch.fma_packed_f32x2((key[i], key[i]),
                        (delta[c], delta[c+1]), (vals[c, i], vals[c+1, i]))
                    vals[c, i], vals[c+1, i] = pair
                    acc[c], acc[c+1] = cute.arch.fma_packed_f32x2(
                        (query, query), pair, (acc[c], acc[c+1]))
                    peak = cute.arch.fmax(peak, cute.arch.fmax(abs(pair[0]), abs(pair[1])))
            else:
                for c in cutlass.range_constexpr(cols):
                    x = vals[c, i] + key[i] * delta[c]
                    vals[c, i] = x
                    acc[c] += query * x
                    peak = cute.arch.fmax(peak, abs(x))
            for d in cutlass.range_constexpr(2):
                peak = cute.arch.fmax(peak, cute.arch.shuffle_sync_bfly(peak, 1 << d))
            if cutlass.const_expr(G == 16):
                stored = Float8E4M3FN(cute.arch.fmin(448., cute.arch.fmax(2.**-9, peak / 6.)))
                bits = stored.bitcast(Uint8)
                divisor = Float32(stored)
            else:
                u = peak.bitcast(Int32)
                e = (u >> 23) - 2 + Int32((u & 0x7fffff) > 0x400000)
                bits = Uint8(min(254, max(1, e)))
                inv = _pow2(254 - Int32(bits))
            if cutlass.const_expr(columns is not None):
                w = impact[head, row]
                w2 = w * w
            if lane == 0:
                data[slot, scales + first + row] = bits
            for p in cutlass.range_constexpr(cols // 2):
                a, b = vals[2*p, i], vals[2*p+1, i]
                if cutlass.const_expr(G == 16):
                    a, b = a / divisor, b / divisor
                else:
                    a, b = a * inv, b * inv
                pair = _pack(a, b)
                if cutlass.const_expr(columns is not None):
                    lo, hi = _unpack(pair)
                    for j in cutlass.range_constexpr(2):
                        c = 2*p + j
                        z = divisor * (lo if j == 0 else hi)
                        num[c] += (w2 * z) * vals[c, i]
                        den[c] += w2 * (z * z)
                    vals[2*p, i], vals[2*p+1, i] = a, b
                else:
                    data[slot, (first + row) * (G // 2) + 4 * p + lane] = pair
        _columns(acc, sm, tid, T, G, N)
        if tid % team < 4:
            for c in cutlass.range_constexpr(cols):
                out[batch, head, vg * G + (c // 2 * 4 + lane) * 2 + c % 2] = acc[c]
        if cutlass.const_expr(columns is not None):
            cute.arch.sync_threads()  # finish reading output sums before reuse
            _columns(num, sm, tid, T, G, N)
            cute.arch.sync_threads()  # finish reading numerator sums before reuse
            _columns(den, sm, tid, T, G, N)
            for c in cutlass.range_constexpr(cols):
                fit = num[c] / den[c] if den[c] > 0 else Float32(1.)
                stored_col = Float16(cute.arch.fmin(65504., cute.arch.fmax(2.**-24, fit)))
                factors[c] = Float32(stored_col)
                if tid % team < 4:
                    col = vg * G + (c // 2 * 4 + lane) * 2 + c % 2
                    columns[slot, head, col] = stored_col
            for i in cutlass.range_constexpr(rows):
                row = row0 + i * (team // 4)
                for p in cutlass.range_constexpr(cols // 2):
                    pair = _pack(vals[2*p, i] / factors[2*p], vals[2*p+1, i] / factors[2*p+1])
                    data[slot, (first + row) * (G // 2) + 4 * p + lane] = pair


@cute.jit
def _launch(data, slots, q, k, v, g, beta, out, stream: cuda.CUstream,
            G: cutlass.Constexpr, T: cutlass.Constexpr, N: cutlass.Constexpr,
            packed_math: cutlass.Constexpr):
    _decode(data, slots, q, k, v, g, beta, out, G, T, N, packed_math=packed_math).launch(
        grid=(128 // G // N, q.shape[1], q.shape[0]), block=(T, 1, 1), stream=stream)


@cute.jit
def _launch_dual(data, slots, q, k, v, g, beta, out, columns, impact, stream: cuda.CUstream,
                 G: cutlass.Constexpr, T: cutlass.Constexpr, N: cutlass.Constexpr):
    _decode(data, slots, q, k, v, g, beta, out, G, T, N, columns, impact).launch(
        grid=(128 // G // N, q.shape[1], q.shape[0]), block=(T, 1, 1), stream=stream)


@lru_cache(maxsize=None)
def _compiled(device, s, page_bytes, b, h, group, threads, groups_per_cta, dual=False, packed_math=False):
    def descriptor(dtype, *shape):
        return make_fake_compact_tensor(dtype, shape, stride_order=tuple(reversed(range(len(shape)))))
    x = descriptor(Float32, b, h, 128)
    gate = descriptor(Float32, b, h)
    extra = (descriptor(Float16, s, h, 128), descriptor(Float32, h, 128)) if dual else ()
    return cute.compile(_launch_dual if dual else _launch,
                        descriptor(Uint8, s, page_bytes), descriptor(Int32, b),
                        x, x, x, gate, gate, x, *extra, make_fake_stream(use_tvm_ffi_env_stream=True),
                        group, threads, groups_per_cta, *((packed_math,) if not dual else ()),
                        options='--enable-tvm-ffi')


def run(data, slots, q, k, v, g, beta, out, *, group, threads, groups_per_cta,
        columns=None, impact=None, packed_math=False) -> None:
    """Launch on the current torch stream; active slots must be distinct and in bounds."""
    if group not in (16, 32) or threads not in (64, 128, 256) or groups_per_cta not in (1, 2):
        raise ValueError('supported: group=16/32, threads=64/128/256, groups_per_cta=1/2')
    b, h, width = q.shape
    s, page_bytes = data.shape
    if width != 128 or page_bytes != h * 128 * (128 // group) * (group // 2 + 1):
        raise ValueError('invalid packed page or head width')
    dual = columns is not None
    if dual != (impact is not None) or (dual and group != 16):
        raise ValueError('dual NVFP4 requires group=16 and both columns and impact')
    if packed_math and dual:
        raise ValueError('packed_math supports only uniform NVFP4/MXFP4')
    extra = ((columns, (s, h, 128), torch.float16), (impact, (h, 128), torch.float32)) if dual else ()
    for tensor, shape, dtype in (*extra, (data, data.shape, torch.uint8), (slots, (b,), torch.int32),
                                 *((x, q.shape, torch.float32) for x in (q, k, v, out)),
                                 *((x, (b, h), torch.float32) for x in (g, beta))):
        if (tensor.shape != shape or tensor.dtype != dtype or not tensor.is_contiguous()
                or tensor.device != data.device or not tensor.is_cuda):
            raise ValueError('expected contiguous CUDA tensors on one device with the specified shape/dtype')
    if b and h:
        with torch.cuda.device(data.device):
            if packed_math and torch.cuda.get_device_capability(data.device)[0] < 10:
                raise ValueError('packed_math requires SM100 or newer')
            fn = _compiled(data.device.index, s, page_bytes, b, h, group, threads,
                           groups_per_cta, dual, packed_math)
            if dual:
                fn(data, slots, q, k, v, g, beta, out, columns, impact)
            else:
                fn(data, slots, q, k, v, g, beta, out)
