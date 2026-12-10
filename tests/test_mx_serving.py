"""Opt-in full-model MX serving: calibrated weights, uniform bits, TP sharding."""
from types import SimpleNamespace
import sys

import pytest
import torch

from stepquant.cli import fit_statistics
from stepquant.core import impact_factors
from stepquant.formats import get_format, serving_format
from stepquant.reproduction import commands


@pytest.mark.parametrize('name,bits', [('dual_mxfp4', 4), ('dual_mxfp6', 6), ('dual_mxfp8', 8)])
def test_dual_calibration_and_tp(monkeypatch, name, bits):
    omega = torch.arange(1, 513, dtype=torch.float64).reshape(4, 128)
    statistics = {'model.layers.2.linear_attn': dict(architecture='gdn', omega=omega)}
    artifact = fit_statistics(statistics, SimpleNamespace(state_format=name))
    plan = artifact['plans']['model.layers.2.linear_attn']
    assert artifact['format_version'] == 2
    assert artifact['state_format'] == name
    assert torch.all(plan['bits'] == bits)
    torch.testing.assert_close(plan['impact'], impact_factors(omega).float())
    from stepquant.sglang import runtime
    monkeypatch.setenv('STEPQUANT_STATE_FORMAT', name)
    monkeypatch.setattr(runtime, 'artifact', lambda: artifact)
    monkeypatch.setitem(sys.modules, 'sglang.srt.distributed', SimpleNamespace(
        get_tensor_model_parallel_rank=lambda: 1,
        get_tensor_model_parallel_world_size=lambda: 2))
    local = runtime.local_plans([2], 2, 'cpu')[0]
    torch.testing.assert_close(local.impact, plan['impact'][2:])
    assert torch.all(local.bits == bits)


def test_explicit_serving_formats():
    for name in ('mxfp4', 'mxfp6', 'mxfp8', 'dual_mxfp4', 'dual_mxfp6', 'dual_mxfp8'):
        with pytest.raises(ValueError):
            get_format(name)  # Paper presets remain unchanged.
        assert serving_format(name).calibrated == name.startswith('dual_')
    with pytest.raises(ValueError):
        serving_format('dual_nvfp4')


def test_dual_cpu_offload_preserves_columns(monkeypatch):
    from stepquant.sglang import runtime
    from stepquant.kernels.dual_mx_wide import DualMXWidePool
    pool = object.__new__(DualMXWidePool)
    pool.device = torch.device('cpu')
    pool.pending = False
    pool.wait = lambda: None  # CPU-only serialization test, no CUDA work to wait for.
    pool.data = torch.arange(24, dtype=torch.uint8).reshape(3, 8)
    pool.column_data = torch.arange(12, dtype=torch.float16).reshape(3, 2, 2)
    conv = torch.arange(6).reshape(1, 3, 2)
    cache = SimpleNamespace(conv=[conv], temporal=SimpleNamespace(pages=[pool]))
    server_pool = SimpleNamespace(mamba_cache=cache)
    indices = torch.tensor([1, 2])
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    snapshot = runtime.pool_get_cpu_copy(None, server_pool, indices)
    expected_data, expected_columns = pool.data.clone(), pool.column_data.clone()
    pool.data[indices] = 0
    pool.column_data[indices] = 0
    runtime.pool_load_cpu_copy(None, server_pool, snapshot, indices)
    torch.testing.assert_close(pool.data, expected_data)
    torch.testing.assert_close(pool.column_data, expected_columns)


def test_dual_reproduction_reuses_statistics(tmp_path):
    jobs = commands('qwen', dict(calibration_python='python', model_path='/model'),
                    tmp_path, ['dual_mxfp4', 'dual_mxfp6', 'dual_mxfp8'])
    assert jobs[0][3] == 'calibrate'
    assert jobs[1][3] == 'fit'
    assert jobs[2][3] == 'fit'
    assert jobs[0][jobs[0].index('--state-format') + 1] == 'dual_mxfp4'
    assert jobs[1][jobs[1].index('--state-format') + 1] == 'dual_mxfp6'
    assert jobs[2][jobs[2].index('--state-format') + 1] == 'dual_mxfp8'
    assert jobs[0][jobs[0].index('--segments') + 1] == '32'
    assert jobs[0][jobs[0].index('--sequence-length') + 1] == '2048'
