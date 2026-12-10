"""Independent PyTorch reference for block-scaled FP4, FP6 and FP8 state pages."""
import torch


# Width, mantissa bits, exponent bias, largest finite positive code.
_FORMATS = {
    'mxfp4': (4, 1, 1, 0x07),
    'mxfp6': (6, 3, 1, 0x1f),
    'mxfp6_e3m2': (6, 2, 3, 0x1f),
    'mxfp8': (8, 3, 7, 0x7e),
    'mxfp8_e5m2': (8, 2, 15, 0x7b),
}


def _codebook(name, device):
    width, mbits, bias, last = _FORMATS[name]
    code = torch.arange(last + 1, device=device)
    exponent = code >> mbits
    fraction = (code % (1 << mbits)).double() / (1 << mbits)
    levels = torch.ldexp(fraction + (exponent != 0), exponent.clamp_min(1) - bias)
    mid = (levels[:-1] + levels[1:]) / 2
    return width, last, levels, mid


def _quantize(z, levels, mid, last):
    mag = z.abs().clamp_max(levels[-1])
    lower = torch.searchsorted(mid, mag.contiguous())
    tie = mag == mid[lower.clamp_max(last - 1)]
    rounded = lower + ((lower % 2 == 1) & tie)
    return rounded, levels[rounded].copysign(z)


def _pack_page(rounded, signbit, index, width):
    codes = rounded.byte() | (signbit.byte() << (width - 1))
    if width == 4:
        codes = codes[..., ::2] | (codes[..., 1::2] << 4)
    elif width == 6:
        a, b, c, d = codes.unflatten(-1, (8, 4)).unbind(-1)
        codes = torch.stack((a | (b << 6), (b >> 2) | (c << 4), (c >> 4) | (d << 2)), -1)
    return torch.cat((codes.flatten(1), index.byte().flatten(1)), 1)


def normalized_dual_impact(impact):
    """Geometric-mean normalize positive [H,K] row-impact factors per head."""
    if impact.ndim != 2 or not torch.isfinite(impact).all() or (impact <= 0).any():
        raise ValueError('row-impact factors must be finite, positive, and have shape [H,K]')
    log_w = impact.double().log()
    w = (log_w - log_w.mean(-1, keepdim=True)).exp().float()
    lo, hi = torch.finfo(torch.float32).tiny, torch.finfo(torch.float32).max
    if not torch.isfinite(w).all() or (w < lo).any() or (w > hi).any():
        raise ValueError('normalized row-impact factors exceed normal FP32 range')
    return w


def fit(state, name):
    """Encode finite [B,H,K,V] values; return [B,bytes] and FP32 reconstruction."""
    if name not in _FORMATS:
        raise ValueError(f'not an MX wide format: {name}')
    if state.ndim != 4 or state.shape[-1] % 32:
        raise ValueError('expected [B,H,K,V] with V divisible by 32')
    width, last, levels, mid = _codebook(name, state.device)
    x = state.double().unflatten(-1, (state.shape[-1] // 32, 32)).transpose(2, 3)
    if not torch.isfinite(x).all():
        raise ValueError('expected finite state values')

    # Find the first admissible scale whose largest level covers the block.
    # All thresholds are exactly representable in FP64, even outside FP32 range.
    exponents = torch.arange(-127, 128, device=x.device)
    thresholds = torch.ldexp(levels[-1].expand_as(exponents), exponents)
    index = torch.searchsorted(thresholds, x.abs().amax(-1, keepdim=True)).clamp_max(254)
    if width == 4:
        # Canonical MXFP4 pages emit normal power-of-two scale codes 1..254.
        index = index.clamp_min(1)
    scale = torch.ldexp(torch.ones_like(thresholds), exponents)[index]
    rounded, _ = _quantize(x / scale, levels, mid, last)
    page = _pack_page(rounded, x.signbit(), index, width)
    values = (levels[rounded] * scale).clamp_max(torch.finfo(torch.float32).max).copysign(x)
    return page, values.transpose(2, 3).reshape_as(state).float()


def fit_dual(state, name, impact):
    """Key-row-aware dual-axis MXFP4/6/8: E8M0 row-group scale + weighted FP16 column fit.

    Row-group scale uses E8M0(mean(|X_g|) * w_i^{-1/2}) (Sec. 4.3 adapted to power-of-2
    block scales); column scale minimizes sum_i w_i^2 (X_ij - r_ig c_j z_ij)^2 (Eq. 14).
    Returns uint8 [B,page_bytes], float16 [B,H,V] columns, and FP32 reconstruction.
    """
    base = name.removeprefix('dual_')
    if base not in _FORMATS:
        raise ValueError(f'not an MX wide format: {name}')
    if state.ndim != 4 or state.shape[-1] % 32:
        raise ValueError('expected [B,H,K,V] with V divisible by 32')
    b, h, k, v = state.shape
    if impact.shape != (h, k):
        raise ValueError(f'expected impact shape {(h, k)}, got {tuple(impact.shape)}')
    width, last, levels, mid = _codebook(base, state.device)
    x = state.double().unflatten(-1, (v // 32, 32)).transpose(2, 3)
    if not torch.isfinite(x).all():
        raise ValueError('expected finite state values')
    w = normalized_dual_impact(impact.to(state.device)).double()[None, :, None, :, None]

    # Row-impact-guided E8M0 scale: nearest power of 2 in log space to mean(|X_g|) * w^{-1/2}.
    exponents = torch.arange(-127, 128, device=x.device)
    mid_exp = torch.ldexp(torch.full((254,), 2.0 ** 0.5, device=x.device, dtype=torch.float64), exponents[:-1])
    y_sc = x.abs().mean(-1, keepdim=True) * w.rsqrt()
    index = torch.searchsorted(mid_exp, y_sc.contiguous(), right=True)
    r = torch.ldexp(torch.ones_like(exponents, dtype=torch.float64), exponents)[index]
    u = x / r

    def fp16_scale(c):
        return c.clamp(2**-24, 65504).half().double()

    c = fp16_scale(u.abs().amax(-2, keepdim=True) / levels[-1])
    _, z0 = _quantize(u / c, levels, mid, last)
    # Rescale w*r by its block-column max before squaring to prevent overflow/underflow.
    wr = w * (r / r.amax(-2, keepdim=True).clamp_min(2**-127))
    wr = wr / wr.amax(-2, keepdim=True).clamp_min(1e-300)
    metric = wr.square()
    num = (metric * z0 * u).sum(-2, keepdim=True)
    den = (metric * z0.square()).sum(-2, keepdim=True)
    c = fp16_scale(torch.where(den > 0, num / torch.where(den > 0, den, 1.0), c))
    rounded, _ = _quantize(u / c, levels, mid, last)
    page = _pack_page(rounded, x.signbit(), index, width)
    cols = c.squeeze(-2).reshape(b, h, v).half()
    values = (levels[rounded] * c * r).clamp_max(torch.finfo(torch.float32).max).copysign(x)
    return page, cols, values.transpose(2, 3).reshape_as(state).float()
