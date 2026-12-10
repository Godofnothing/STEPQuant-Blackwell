"""Blackwell GDN tests: persistent bytes and complete recurrent updates."""
import pytest
import torch

from stepquant.core import delta_step
from stepquant.formats import FormatPlan, DUAL_MX_WIDE_FORMATS, MX_WIDE_FORMATS, experiment_format
from stepquant.kernels.dual_mx_wide import DualMXWidePool
from stepquant.kernels.format_pool import format_layout, FormatStatePool
from stepquant.mx_wide_reference import fit, fit_dual


@pytest.mark.parametrize('name', ('mxfp4', *MX_WIDE_FORMATS))
def test_layout(name):
    spec = experiment_format(name)
    plan = FormatPlan('gdn',torch.full((3,128),spec.bits),torch.ones(3,128))
    size = 3*128*128*spec.bits//8 + 3*128*4
    assert format_layout(plan,128,spec) == ([],[],[],size)


@pytest.mark.parametrize('name', ('mxfp4', *MX_WIDE_FORMATS))
def test_recurrent_page(name):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        pytest.skip('Blackwell GPU required')
    spec = experiment_format(name)
    b,h,k,v = 4,3,128,128
    seed = torch.Generator(device='cuda').manual_seed(513)
    def rnd(*dims):
        return torch.randn(*dims,device='cuda',generator=seed)
    plan = FormatPlan('gdn',torch.full((h,k),spec.bits,device='cuda'),torch.ones(h,k,device='cuda'))
    pool = FormatStatePool(plan,6,v,spec)
    slots = torch.tensor([4,3,-1,3,1,3,0,3],device='cuda',dtype=torch.int32)[::2]
    act = slots > 0
    ids = slots[act]
    assert pool.nbytes == 6*pool.page_bytes
    state = rnd(b,h,k,v)*.31
    state[0,0,0,:] = 0
    pool.data[0].fill_(43)
    pool.encode(state,slots)
    page,ref = fit(state[act],name)
    assert torch.equal(pool.data[ids],page)
    assert torch.equal(pool.decode(ids),ref)
    assert not pool.decode(slots[~act]).count_nonzero()
    inactive = pool.data[[0,2,3,5]].clone()
    for raw in (False,True,False):
        q,key = rnd(b,1,k),rnd(b,1,k)
        val,g,beta = rnd(b,h,v),rnd(b,h),rnd(b,h)
        if raw:
            q,key,val = [t.bfloat16() for t in (q,key,val)]
            a_log,bias = rnd(h),rnd(h)
            options = dict(a_log=a_log,dt_bias=bias,normalize=True,scale=k**-.5)
            def norm(t):
                x=t.float(); return x*(x.square().sum(-1,keepdim=True)+1e-6).rsqrt()
            qf,kf = norm(q)*k**-.5,norm(key)
            decay,gate = -a_log.exp()*torch.nn.functional.softplus(g+bias),beta.sigmoid()
        else:
            options = {}
            q,key = [torch.nn.functional.normalize(t,dim=-1) for t in (q,key)]
            qf,kf = q,key
            g,beta = -g.abs(),beta.sigmoid()
            decay,gate = g,beta
        y,x = delta_step(pool.decode(slots),qf.expand(-1,h,-1),kf.expand(-1,h,-1),val,decay,gate)
        actual = pool.step(q,key,val,g,beta,slots,**options)
        torch.testing.assert_close(actual[act].float(),y[act],atol=5e-4 if raw else 2e-5,rtol=.005 if raw else 1e-4)
        assert not actual[~act].count_nonzero()
        expected = fit(x[act],name)[1]
        # Reduction ordering may flip a code at an exact bin boundary.
        assert ((pool.decode(ids)-expected).norm()/expected.norm()).item() < .003
        assert torch.equal(pool.data[[0,2,3,5]],inactive)
    pool.encode(state,slots); expected = pool.step(q,key,val,g,beta,slots); page = pool.data.clone()
    pool.encode(state,slots); torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = pool.step(q,key,val,g,beta,slots)
    graph.replay(); torch.cuda.synchronize()
    assert torch.equal(out,expected) and torch.equal(pool.data,page)
    pool.copy(ids[:1],ids[1:]); assert torch.equal(*pool.decode(ids).unbind())
    pool.clear(ids); assert not pool.decode(ids).count_nonzero()
    bad = torch.tensor([6,0,-1,2**61],device='cuda')
    frozen = pool.data.clone()
    pool.encode(state,bad); pool.copy(bad,slots); pool.clear(bad)
    assert not pool.decode(bad).count_nonzero() and not pool.step(q,key,val,g,beta,bad).count_nonzero()
    assert torch.equal(frozen,pool.data)
    # Full E8M0 range and finite FP32 reconstruction at the overflow edge.
    state.fill_(1.); state[0,...,:32]=2.**-130; state[2,...,32:64]=-torch.finfo(torch.float32).max
    page,recon = fit(state[act],name)
    pool.encode(state,slots)
    assert torch.equal(page,pool.data[ids]) and torch.equal(recon,pool.decode(ids)) and recon.isfinite().all()
    # A naive log(1+exp(-20)) rounds to zero, incorrectly retaining all prior state.
    state.fill_(1.); pool.encode(state,slots)
    q = torch.zeros_like(q); q[...,0]=1
    y = pool.step(q,torch.zeros_like(key),val,g.fill_(-20),beta,slots,a_log=a_log.fill_(20),dt_bias=bias.zero_())
    torch.testing.assert_close(y[act],torch.full_like(y[act],0.36787944),atol=2e-6,rtol=1e-5)


@pytest.mark.parametrize('name', DUAL_MX_WIDE_FORMATS)
def test_dual_layout(name):
    spec = experiment_format(name)
    plan = FormatPlan('gdn', torch.full((3, 128), spec.bits), torch.ones(3, 128))
    size = 3 * 128 * 128 * spec.bits // 8 + 3 * 128 * 4 + 2 * 3 * 128
    assert format_layout(plan, 128, spec) == ([], [], [], size)


@pytest.mark.parametrize('name', DUAL_MX_WIDE_FORMATS)
def test_dual_recurrent_page(name):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        pytest.skip('Blackwell GPU required')
    spec = experiment_format(name)
    b, h, k, v = 4, 3, 128, 128
    seed = torch.Generator(device='cuda').manual_seed(617)
    def rnd(*dims):
        return torch.randn(*dims, device='cuda', generator=seed)
    impact = torch.exp(torch.linspace(-2.0, 2.0, h * k, device='cuda')).reshape(h, k)
    plan = FormatPlan('gdn', torch.full((h, k), spec.bits, device='cuda'), impact)
    pool = DualMXWidePool(plan, 6, v, spec)
    assert pool.nbytes == 6 * pool.page_bytes
    slots = torch.tensor([4, 3, -1, 3, 1, 3, 0, 3], device='cuda', dtype=torch.int32)[::2]
    act = slots > 0
    ids = slots[act]
    # Strong two-axis contrast + zero row across all LANES specializations.
    col_scale = torch.ones(v, device='cuda')
    col_scale[::16] = 12.0
    state = rnd(b, h, k, v) * 0.25 * col_scale[None, None, None, :]
    state[0, 0, 0, :] = 0
    pool.data[0].fill_(43)
    pool.column_data[0].fill_(7.0)
    for lanes in (1, 2, 4, 8):
        pool.mx_lanes, pool.mx_warps = lanes, 4
        pool.encode(state, slots)
        page, cols, ref = fit_dual(state[act], name, impact)
        assert ((pool.decode(ids) - ref).norm() / ref.norm()).item() < 1e-3
        torch.testing.assert_close(pool.column_data[ids].float(), cols.float(), atol=1e-3, rtol=2e-3)
        assert not pool.decode(slots[~act]).count_nonzero()
    pool.mx_lanes, pool.mx_warps = None, None
    pool.encode(state, slots)
    inactive_data = pool.data[[0, 2, 3, 5]].clone()
    inactive_cols = pool.column_data[[0, 2, 3, 5]].clone()
    for raw in (False, True, False):
        q, key = rnd(b, 1, k), rnd(b, 1, k)
        val, g, beta = rnd(b, h, v), rnd(b, h), rnd(b, h)
        if raw:
            q, key, val = [t.bfloat16() for t in (q, key, val)]
            a_log, bias = rnd(h), rnd(h)
            options = dict(a_log=a_log, dt_bias=bias, normalize=True, scale=k**-.5)
            def norm(t):
                x = t.float()
                return x * (x.square().sum(-1, keepdim=True) + 1e-6).rsqrt()
            qf, kf = norm(q) * k**-.5, norm(key)
            decay, gate = -a_log.exp() * torch.nn.functional.softplus(g + bias), beta.sigmoid()
        else:
            options = {}
            q, key = [torch.nn.functional.normalize(t, dim=-1) for t in (q, key)]
            qf, kf = q, key
            g, beta = -g.abs(), beta.sigmoid()
            decay, gate = g, beta
        y, x = delta_step(pool.decode(slots), qf.expand(-1, h, -1), kf.expand(-1, h, -1), val, decay, gate)
        actual = pool.step(q, key, val, g, beta, slots, **options)
        torch.testing.assert_close(actual[act].float(), y[act], atol=5e-4 if raw else 2e-5, rtol=.005 if raw else 1e-4)
        assert not actual[~act].count_nonzero()
        expected = fit_dual(x[act], name, impact)[-1]
        assert ((pool.decode(ids) - expected).norm() / expected.norm()).item() < .004
        assert torch.equal(pool.data[[0, 2, 3, 5]], inactive_data)
        assert torch.equal(pool.column_data[[0, 2, 3, 5]], inactive_cols)
    # CUDA graph capture exact equivalence.
    pool.encode(state, slots)
    expected = pool.step(q, key, val, g, beta, slots)
    saved_data, saved_cols = pool.data.clone(), pool.column_data.clone()
    pool.encode(state, slots)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = pool.step(q, key, val, g, beta, slots)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, expected) and torch.equal(pool.data, saved_data) and torch.equal(pool.column_data, saved_cols)
    # Copy, clear, and invalid/OOB slot safety.
    pool.copy(ids[:1], ids[1:])
    assert torch.equal(*pool.decode(ids).unbind())
    pool.clear(ids)
    assert not pool.decode(ids).count_nonzero()
    bad = torch.tensor([6, 0, -1, 2**61], device='cuda')
    frozen_data, frozen_cols = pool.data.clone(), pool.column_data.clone()
    pool.encode(state, bad)
    pool.copy(bad, slots)
    pool.copy(slots, bad)
    pool.clear(bad)
    assert not pool.decode(bad).count_nonzero() and not pool.step(q, key, val, g, beta, bad).count_nonzero()
    assert torch.equal(frozen_data, pool.data) and torch.equal(frozen_cols, pool.column_data)
    # Range-safe mean and exact E8M0 trailer bytes at 2^126 and both midpoint boundaries.
    unit_plan = FormatPlan('gdn', torch.full((1, k), spec.bits, device='cuda'), torch.ones(1, k, device='cuda'))
    upool = DualMXWidePool(unit_plan, 2, v, spec)
    edge = torch.full((1, 1, k, v), 1.0, device='cuda', dtype=torch.float32)
    lo_n = torch.tensor(0x3fb504f3, dtype=torch.int32).view(torch.float32).item()
    hi_n = torch.tensor(0x3fb504f4, dtype=torch.int32).view(torch.float32).item()
    lo_s = torch.tensor(0x005a8260, dtype=torch.int32).view(torch.float32).item()
    hi_s = torch.tensor(0x005a8280, dtype=torch.int32).view(torch.float32).item()
    edge[0, 0, 0, :32] = 2.**126
    edge[0, 0, 1, :32] = lo_n
    edge[0, 0, 2, :32] = hi_n
    edge[0, 0, 3, :32] = lo_s
    edge[0, 0, 4, :32] = hi_s
    edge[0, 0, 5, :32] = -torch.finfo(torch.float32).max
    s1 = torch.tensor([1], device='cuda', dtype=torch.int32)
    upool.encode(edge, s1)
    ref_page, _, ref_dec = fit_dual(edge, name, torch.ones(1, k, device='cuda'))
    payload_bytes = 1 * (v // 32) * k * (16 if spec.bits == 4 else 24 if spec.bits == 6 else 32)
    got_scales = upool.data[1, payload_bytes:payload_bytes + 6].tolist()
    ref_scales = ref_page[0, payload_bytes:payload_bytes + 6].tolist()
    assert got_scales == [253, 127, 128, 0, 1, 254] and got_scales == ref_scales
    dec_edge = upool.decode(s1)
    assert dec_edge.isfinite().all() and (dec_edge[0, 0, 5, :32] < -1e37).all()
    # Non-power-of-two K and deliberately unaligned page buffer via direct codec_dual.
    from stepquant.kernels.mx_wide_codec import codec_dual
    k_odd, v_odd = 96, 64
    groups_odd = 1 * (v_odd // 32) * k_odd
    width_odd = 17 if spec.bits == 4 else 25 if spec.bits == 6 else 33
    raw_buf = torch.zeros(3 * groups_odd * width_odd + 1, device='cuda', dtype=torch.uint8)
    unaligned_data = raw_buf[1:].view(3, groups_odd * width_odd)  # contiguous, odd byte address
    cols_odd = torch.zeros(3, 1, v_odd, device='cuda', dtype=torch.float16)
    w_odd = torch.ones(1, k_odd, device='cuda')
    st_odd = torch.randn(2, 1, k_odd, v_odd, device='cuda', generator=seed) * 0.5
    s_odd = torch.tensor([2, 1], device='cuda', dtype=torch.int32)
    codec_dual(unaligned_data, cols_odd, w_odd, w_odd, s_odd, st_odd, upool.mx_dtype, True)
    out_odd = torch.empty_like(st_odd)
    codec_dual(unaligned_data, cols_odd, w_odd, w_odd, s_odd, out_odd, upool.mx_dtype, False)
    ref_odd = fit_dual(st_odd, name, w_odd)[-1]
    assert ((out_odd - ref_odd).norm() / ref_odd.norm()).item() < 1e-3
    # Stable negative-tail raw softplus.
    state.fill_(1.0)
    pool.encode(state, slots)
    dec0 = pool.decode(ids)[:, :, 0, :]
    q = torch.zeros_like(q)
    q[..., 0] = 1.0
    y = pool.step(q, torch.zeros_like(key), val, g.fill_(-20), beta, slots, a_log=a_log.fill_(20), dt_bias=bias.zero_())
    torch.testing.assert_close(y[act], dec0 * 0.36787944, atol=2e-6, rtol=1e-5)
