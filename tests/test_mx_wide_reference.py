"""CPU-only byte-layout and numerical contract tests for the wide MX oracle."""
import math

import pytest
import torch

from stepquant.mx_wide_reference import fit, fit_dual, normalized_dual_impact


# name, width, max normal, code for max normal, smallest subnormal
FORMATS = [
    ('mxfp4', 4, 6.0, 7, 2**-1),
    ('mxfp6', 6, 7.5, 31, 2**-3),
    ('mxfp6_e3m2', 6, 28, 31, 2**-4),
    ('mxfp8', 8, 448, 126, 2**-9),
    ('mxfp8_e5m2', 8, 57344, 123, 2**-16),
]


def packed(codes, width):
    word = sum(c << (width * i) for i, c in enumerate(codes))
    return word.to_bytes(len(codes) * width // 8, 'little')


@pytest.mark.parametrize('name,width,maximum,last,unit', FORMATS)
def test_layout_and_even_ties(name, width, maximum, last, unit):
    state = torch.empty(2, 2, 3, 64)
    expected = torch.empty_like(state)
    sign = 1 << (width - 1)
    values = [maximum, -0., -0.5 * unit, 1.5 * unit, 2.5 * unit, -3.5 * unit]
    result = [maximum, -0., -0., 2 * unit, 2 * unit, -4 * unit]
    codes = [last, sign, sign, 2, 2, sign + 4]
    pages = []
    for b in range(2):
        payload, scales = bytearray(), bytearray()
        for h in range(2):
            for g in range(2):
                for k in range(3):
                    exp = 12 * b + 6 * h + 3 * g + k - 10
                    neg = k % 2
                    factor = (-1 if neg else 1) * 2.**exp
                    loc = (b, h, k, slice(32 * g, 32 * (g + 1)))
                    state[loc] = torch.tensor(values + [0.] * 26) * factor
                    expected[loc] = torch.tensor(result + [0.] * 26) * factor
                    payload.extend(packed([c ^ (neg * sign) for c in codes + [0] * 26], width))
                    scales.append(127 + exp)
        pages.append(list(payload + scales))
    page, recon = fit(state, name)
    assert torch.equal(page, torch.tensor(pages, dtype=torch.uint8))
    assert torch.equal(recon.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize('name,width,maximum,last,unit', FORMATS)
@pytest.mark.parametrize('exp', [-127, -126, -110, 0, 110, 127])
def test_exact_thresholds(name, width, maximum, last, unit, exp):
    if width == 4 and exp == -127:
        pytest.skip('uniform mxfp4 emits normal E8M0 scale codes 1..254')
    limit = math.ldexp(maximum, exp)
    values = [math.nextafter(limit, 0.), limit, math.nextafter(limit, math.inf)]
    state = torch.tensor(values, dtype=torch.float64).view(3, 1, 1, 1).expand(-1, 1, 1, 32)
    page, _ = fit(state, name)
    assert page[:, -1].tolist() == [127 + exp, 127 + exp, min(254, 128 + exp)]


@pytest.mark.parametrize('name,width,maximum,last,unit', FORMATS)
def test_clamped_blocks(name, width, maximum, last, unit):
    state = torch.zeros(2, 1, 1, 32, dtype=torch.float64)
    state[1] = -2.**200
    page, recon = fit(state, name)
    assert page[:, -1].tolist() == [1 if width == 4 else 0, 254]
    assert not page[0, :-1].any() and not recon[0].any()
    assert bytes(page[1, :-1].tolist()) == packed([last + (1 << (width - 1))] * 32, width)


def test_mxfp4_matches_microscale_reference():
    from stepquant.microscale_reference import fit as fit_micro
    rng = torch.Generator().manual_seed(19)
    state = torch.randn(3, 2, 8, 64, generator=rng) * 0.4
    state[0, 0, 0, :32] = 0.0
    state[1, 1, 2, 32:] = torch.tensor([0., -.0, .25, -.25, .75, -.75, 1.25, -1.25,
                                         1.75, -1.75, 2.5, 3.5, 5., -5., 6., -6.] * 2)
    p_wide, r_wide = fit(state, 'mxfp4')
    p_micro, r_micro = fit_micro(state, 'mxfp4')
    assert torch.equal(p_wide, p_micro)
    assert torch.equal(r_wide, r_micro)


@pytest.mark.parametrize('name,width,maximum,last,unit', FORMATS)
def test_dual_scale_invariance_and_columns(name, width, maximum, last, unit):
    rng = torch.Generator().manual_seed(71)
    # Construct strong two-axis contrast: 20x column outliers + 10x row contrast.
    row_scale = torch.linspace(0.2, 2.0, 16)
    col_scale = torch.ones(64)
    col_scale[::8] = 20.0
    state = torch.randn(2, 2, 16, 64, generator=rng) * row_scale[:, None] * col_scale[None, :]
    impact = torch.exp(torch.linspace(-1.5, 1.5, 32)).reshape(2, 16)
    p1, c1, r1 = fit_dual(state, 'dual_' + name, impact)
    scaled_impact = impact * torch.tensor([[0.01], [100.0]])
    p2, c2, r2 = fit_dual(state, name, scaled_impact)
    assert torch.equal(p1, p2) and torch.equal(c1, c2) and torch.equal(r1, r2)
    assert c1.shape == (2, 2, 64) and c1.dtype == torch.float16
    # Dual-axis fitting should substantially beat uniform MX on strong column outliers.
    _, r_uni = fit(state, name)
    w2 = normalized_dual_impact(impact)[None, :, :, None].square()
    err_dual = ((r1 - state).square() * w2).sum().sqrt().item()
    err_uni = ((r_uni - state).square() * w2).sum().sqrt().item()
    assert err_dual < err_uni * 0.75


@pytest.mark.parametrize('name,width,maximum,last,unit', FORMATS)
def test_dual_edges_zero_and_fltmax(name, width, maximum, last, unit):
    state = torch.zeros(2, 1, 4, 32, dtype=torch.float32)
    state[1, 0, 0, :] = -torch.finfo(torch.float32).max
    state[1, 0, 1, :] = 2.**-130
    state[1, 0, 2, :] = 1.25
    impact = torch.tensor([[10.0, 1.0, 0.1, 1.0]])
    page, cols, recon = fit_dual(state, 'dual_' + name, impact)
    assert recon.isfinite().all()
    assert not recon[0].any()
    assert page.dtype == torch.uint8 and cols.dtype == torch.float16
    assert (recon[1, 0, 0] < -1e37).all()
    # Constant 2^126 block with unit impact must select exact E8M0 byte 253 (not 254).
    big = torch.full((1, 1, 2, 32), 2.**126, dtype=torch.float32)
    p_big, _, _ = fit_dual(big, 'dual_' + name, torch.ones(1, 2))
    assert p_big[0, -2:].tolist() == [253, 253]
    with pytest.raises(ValueError):
        normalized_dual_impact(torch.tensor([[1.0, 0.0]]))
    extreme = torch.full((1, 128), 2.**-120, dtype=torch.float32)
    extreme[0, 0] = 2.**120
    with pytest.raises(ValueError, match='normal FP32'):
        normalized_dual_impact(extreme)
    extreme_rev = torch.full((1, 128), 2.**120, dtype=torch.float32)
    extreme_rev[0, 0] = 2.**-120
    with pytest.raises(ValueError, match='normal FP32'):
        normalized_dual_impact(extreme_rev)
