import pytest
import torch

from stepquant.core import delta_step
from stepquant.formats import FormatPlan, experiment_format
from stepquant.microscale_reference import fit


@pytest.mark.parametrize('name', ['bf16', 'mxfp4', 'nvfp4', 'mxfp4_mma'])
def test_recurrent_page(name):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        pytest.skip('Blackwell GPU required')
    from stepquant.kernels.format_pool import FormatStatePool
    torch.manual_seed(47)
    spec = experiment_format(name)
    h, k, v = 2, 128, 128
    bits = torch.full((h, k), spec.bits, device='cuda')
    pool = FormatStatePool(FormatPlan('gdn', bits, torch.ones_like(bits)), 5, v, spec)
    slots = torch.tensor([3, 0, 1, 0], device='cuda', dtype=torch.int32)[::2]
    x = torch.randn(2, h, k, v, device='cuda') * .2
    # With peak 6, scale=1: check every rounding midpoint and both signs.
    edges = [0., -.0, .25, -.25, .75, -.75, 1.25, -1.25, 1.75, -1.75, 2.5, 3.5, 5., -5., 6., -6.]
    x[0, 0, 0, :] = torch.tensor(edges, device='cuda').repeat(v // 16)
    x[1, 0, 0, :] = 0
    pool.encode(x, slots)
    if name == 'bf16':
        expected = x.bfloat16().float()
    else:
        page, expected = fit(x, name)
        assert torch.equal(pool.data[slots.long()], page)
    torch.testing.assert_close(pool.decode(slots), expected, atol=0, rtol=0)
    for _ in range(3):
        q, key = [torch.nn.functional.normalize(torch.randn(2, 1, k, device='cuda'), dim=-1) for _ in range(2)]
        val = torch.randn(2, h, v, device='cuda')
        g = -torch.rand(2, h, device='cuda')
        beta = torch.rand_like(g)
        qh, kh = [t.expand(-1, h, -1) for t in (q, key)]
        initial = pool.decode(slots)
        out, updated = delta_step(initial, qh, kh, val, g, beta)
        if name == 'mxfp4_mma':
            retained = initial * g.exp()[..., None, None]
            rounded = retained.bfloat16().float()
            def proj(t):
                return (t.bfloat16().float().unsqueeze(-1) * rounded).sum(-2)
            corr = beta[..., None] * (val - proj(kh))
            updated = retained + kh.unsqueeze(-1) * corr.unsqueeze(-2)
            out = proj(qh) + (qh*kh).sum(-1, keepdim=True)*corr
        result = pool.step(q, key, val, g, beta, slots)
        torch.testing.assert_close(result, out, atol=1e-5, rtol=1e-4)
        expected = updated.bfloat16().float() if name == 'bf16' else fit(updated, name)[1]
        # The independent FP32 gate/reductions may differ by an ulp at a bin boundary.
        assert (pool.decode(slots) != expected).float().mean().item() < .0002
    pool.copy(slots[:1], slots[1:])
    assert torch.equal(*pool.decode(slots).unbind())
    saved = pool.data.clone()
    assert not pool.step(q, key, val, g, beta, -slots).count_nonzero()
    assert torch.equal(saved, pool.data)
    pool.clear(slots)
    assert not pool.decode(slots).count_nonzero()

    # Capture raw-input transforms too, and replay from the same state.
    a_log = torch.randn(2*h, device='cuda')[::2]
    bias = torch.randn(2*h, device='cuda')[::2]
    options = dict(a_log=a_log, dt_bias=bias, normalize=True, scale=k**-.5)
    q, key, val = [t.bfloat16() for t in (q, key, val)]
    pool.encode(x, slots)
    initial = pool.decode(slots)
    def norm(t):
        t = t.float()
        return (t*torch.rsqrt(t.square().sum(-1, keepdim=True)+1e-6)).expand(-1,h,-1)
    log_decay = -a_log.exp()*torch.nn.functional.softplus(g+bias)
    oracle, _ = delta_step(initial, norm(q)*k**-.5, norm(key), val, log_decay, beta.sigmoid())
    expected = pool.step(q, key, val, g, beta, slots, **options)
    torch.testing.assert_close(expected.float(), oracle, atol=4e-4, rtol=.01)
    page = pool.data.clone()
    pool.encode(x, slots)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = pool.step(q, key, val, g, beta, slots, **options)
    graph.replay()
    assert torch.equal(expected, captured)
    assert torch.equal(page, pool.data)
