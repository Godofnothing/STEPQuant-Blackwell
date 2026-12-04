"""Optional SM100 tests. Exercise real pages, not an isolated dot product."""
import importlib.metadata
import pytest
import torch

from stepquant.core import delta_step
from stepquant.formats import FormatPlan, experiment_format
from stepquant.microscale_reference import fit, fit_dual_nvfp4


@pytest.mark.parametrize('backend,name,threads,groups', [
    ('tilelang','nvfp4',64,2), ('tilelang','mxfp4',256,1),
    ('cutedsl','nvfp4',256,2), ('cutedsl','mxfp4',64,1),
    ('tilelang_mma','mxfp4',128,1), ('cutedsl_x2','mxfp4',64,1), ('cutedsl_x2','nvfp4',128,2),
    ('tilelang','dual_nvfp4',128,1), ('tilelang','dual_nvfp4',64,2), ('cutedsl','dual_nvfp4',128,2),
])
def test_fused_decode_graph(backend,name,threads,groups):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10,0):
        pytest.skip('SM100 required')
    try:
        importlib.metadata.version('nvidia-cutlass-dsl' if backend.startswith('cutedsl') else 'tilelang')
    except importlib.metadata.PackageNotFoundError:
        pytest.skip('optional dsl extra not installed')
    from stepquant.kernels.dsl_pool import DSLGDNPool, DSLDualNVFP4Pool
    seed = torch.Generator(device='cuda').manual_seed(411)
    def rand(*shape):
        return torch.randn(*shape,device='cuda',generator=seed)
    w = rand(2,128).abs()+.4
    plan = FormatPlan('gdn',torch.full((2,128),4,device='cuda'),w)
    cfg = dict(backend=backend,threads=threads,groups_per_cta=groups)
    dual = name == 'dual_nvfp4'
    pool = DSLDualNVFP4Pool(plan,6,**cfg) if dual else DSLGDNPool(plan,6,128,experiment_format(name),**cfg)
    slots = torch.tensor([4,-1,1,0],device='cuda',dtype=torch.int32)
    active = slots > 0
    state = rand(4,2,128,128)*.2
    pool.encode(state,slots)
    for _ in range(3):
        q,k = [torch.nn.functional.normalize(rand(4,2,128),dim=-1) for _ in range(2)]
        v = rand(4,2,128); g = -rand(4,2).abs(); beta = rand(4,2).sigmoid()
        x = pool.decode(slots)
        out,update = delta_step(x,q,k,v,g,beta)
        if backend == 'tilelang_mma':
            retained = x*g.exp()[...,None,None]
            def proj(vec):
                return (retained.bfloat16().float()*vec.bfloat16().float().unsqueeze(-1)).sum(-2)
            corr = beta.unsqueeze(-1)*(v-proj(k))
            update = retained+k.unsqueeze(-1)*corr.unsqueeze(-2)
            out = proj(q)+(q*k).sum(-1,keepdim=True)*corr
        if dual:
            _,cols,rec = fit_dual_nvfp4(update[active],w)
        else:
            rec = fit(update[active],name)[1]
        got = pool.step(q,k,v,g,beta,slots)
        torch.testing.assert_close(got[active],out[active],atol=2e-5,rtol=2e-4)
        assert not got[~active].count_nonzero()
        quant = pool.decode(slots[active])
        assert ((quant-rec).norm()/rec.norm()).item() < .005
        if dual:
            torch.testing.assert_close(pool.column_data[slots[active]],cols,atol=.002,rtol=.002)
        assert not pool.data[[0,2,3,5]].count_nonzero()
    # Replaying on a non-default stream must both return the output and persist
    # the exact same state as the eager step from the same starting pages.
    pool.encode(state,slots)
    expected = pool.step(q,k,v,g,beta,slots)
    packed = pool.data.clone()
    cols = pool.column_data.clone() if dual else None
    pool.encode(state,slots)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    with torch.cuda.graph(graph,stream=stream):
        actual = pool.step(q,k,v,g,beta,slots)
    with torch.cuda.stream(stream):
        graph.replay()
    stream.synchronize()
    assert torch.equal(actual,expected) and torch.equal(packed,pool.data)
    if dual:
        assert torch.equal(cols,pool.column_data)
    # Exact halfway cases in writeback (not just encode). A one-hot key writes
    # the unrounded v into one row of a zero page. Protect the reserved page.
    pool.clear(slots[active]); pool.data[0].fill_(0x36)
    if dual:
        pool.column_data[0].fill_(3.)
    q.zero_(); q[...,7] = 1.; k.copy_(q); g.zero_(); beta.fill_(1.)
    edges = [0.,.25,.75,1.25,1.75,2.5,3.5,5.,-.25,-.75,-1.25,-1.75,-2.5,-3.5,-5.,6.]
    v.copy_(torch.tensor(edges,device='cuda').repeat(8).expand_as(v))
    actual = pool.step(q,k,v,g,beta,slots)
    assert torch.equal(actual[active],v[active]) and not actual[~active].count_nonzero()
    x = torch.zeros_like(state[active]); x[:,:,7,:] = v[active]
    if dual:
        page,cols,_ = fit_dual_nvfp4(x,w)
        assert torch.equal(pool.column_data[slots[active]],cols)
        assert (pool.column_data[0]==3.).all() and (cols[...,0]==1.).all()
    else:
        page,_ = fit(x,name)
    assert torch.equal(pool.data[slots[active]],page) and (pool.data[0]==0x36).all()
    with pytest.raises(ValueError,match='prepared inputs'):
        pool.step(q,k,v,g,beta,slots,normalize=True)
