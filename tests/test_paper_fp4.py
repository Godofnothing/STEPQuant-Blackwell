"""Tests for the experimental Appendix C adaptations, independent of checkpoint files."""
import pytest
import torch

from stepquant.adapters import ModelAdapter
from stepquant.calibration import calibrate
from stepquant.core import delta_step
from stepquant.formats import FormatPlan
from stepquant.microscale_reference import fit_dual_nvfp4


@pytest.mark.parametrize('bits',[4,6])
def test_hybrid_substitutes_training_distortion(bits):
    rng = torch.Generator().manual_seed(7)
    stats = {'layer':dict(architecture='gdn',omega=torch.ones(8,8), log_decay=-torch.ones(8),
                          snapshots=torch.randn(3,8,8,32,generator=rng), tokens=128)}
    common = dict(nominal_bits=bits,pivots=0)
    # At zero distortion all heads can afford 4 bits; no upgrade can improve the objective.
    artifact = calibrate(stats,**common,nvfp4_mse={'layer':torch.zeros(8)})
    assert (artifact['plans']['layer']['bits']==4).all()
    with pytest.raises(ValueError,match='state format'):
        ModelAdapter(torch.nn.Identity(),artifact)
    with pytest.raises(ValueError,match='distortion'):
        calibrate(stats,**common,nvfp4_mse={'layer':torch.zeros(1)})


def test_dual_fit_invariant_to_head_weight_units():
    x = torch.linspace(-1.,1.,128*128).reshape(1,1,128,128)
    unit = torch.ones(1,128)
    ref = fit_dual_nvfp4(x,unit)
    for magnitude in (2.**-80,2.**80):
        actual = fit_dual_nvfp4(x,unit*magnitude)
        assert all(torch.equal(a,b) for a,b in zip(actual,ref))


def test_dual_packed_updates():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0]<10:
        pytest.skip('Blackwell required')
    from stepquant.kernels.dual_nvfp4 import DualNVFP4Pool
    torch.manual_seed(17)
    w = torch.rand(3,128,device='cuda')+.3
    pool = DualNVFP4Pool(FormatPlan('gdn',torch.full_like(w,4),w),6,128)
    assert pool.page_bytes == 3*(128*128//2+128*8+128*2)
    assert pool.nbytes == 6*pool.page_bytes
    slots = torch.tensor([4,1],device='cuda',dtype=torch.int32)
    state = torch.randn(2,3,128,128,device='cuda')*.3
    pool.encode(state,slots)
    _,cols,ref = fit_dual_nvfp4(state,w)
    torch.testing.assert_close(pool.decode(slots),ref,atol=0,rtol=0)
    assert torch.equal(pool.column_data[slots],cols)
    for _ in range(4):
        q,k = [torch.nn.functional.normalize(torch.randn(2,3,128,device='cuda'),dim=-1) for _ in range(2)]
        v = torch.randn_like(q)
        g = -torch.rand(2,3,device='cuda'); beta = torch.rand_like(g)
        out,x = delta_step(pool.decode(slots),q,k,v,g,beta)
        actual = pool.step(q,k,v,g,beta,slots)
        torch.testing.assert_close(actual,out,atol=1e-5,rtol=1e-4)
        _,c,ref = fit_dual_nvfp4(x,w)
        # Small differences in FP32 reduction order at rounding boundaries.
        assert ((pool.decode(slots)-ref).norm()/ref.norm()).item() < .005
        torch.testing.assert_close(pool.column_data[slots],c,rtol=.002,atol=.001)
    pool.copy(slots[:1],slots[1:]); assert torch.equal(*pool.decode(slots).unbind())
    before = pool.data.clone(),pool.column_data.clone()
    assert not pool.step(q,k,v,g,beta,-slots).count_nonzero()
    assert torch.equal(pool.data,before[0]) and torch.equal(pool.column_data,before[1])
    pool.clear(slots); assert not pool.decode(slots).count_nonzero()
