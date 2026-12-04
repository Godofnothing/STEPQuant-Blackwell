"""Synthetic multi-token GDN drift versus the same FP32 recurrence (not model quality)."""
import argparse
import json
from pathlib import Path

import torch
from bench_formats import make_pool, NATIVE_BACKENDS
from stepquant.core import delta_step


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--formats', nargs='+')
    p.add_argument('--gdn-backend',choices=('gluon','default','tilelang','cutedsl','cutedsl_x2','tilelang_mma'),default='gluon')
    p.add_argument('--threads',type=int,choices=(64,128,256),default=128)
    p.add_argument('--groups-per-cta',type=int,choices=(1,2),default=1)
    p.add_argument('--steps', type=int, default=128)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--heads', type=int, default=12)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if min(a.steps, a.batch, a.heads) < 1:
        p.error('steps, batch and heads must be positive')
    if a.gdn_backend in NATIVE_BACKENDS:
        a.formats = a.formats or ['bf16','mxfp4','nvfp4','mxfp6','mxfp8']
    else:
        quant = {'mxfp4'} if a.gdn_backend=='tilelang_mma' else {'mxfp4','nvfp4'}
        a.formats = a.formats or ['bf16',*sorted(quant)]
        if set(a.formats)-quant-{'bf16','fp32'} or not quant.intersection(a.formats):
            p.error('unsupported DSL drift formats')
    b, h = a.batch, a.heads
    slots = torch.arange(1, b+1, device='cuda',dtype=torch.int32)
    rng = torch.Generator(device='cuda').manual_seed(a.seed)
    def normal(*shape):
        return torch.randn(*shape, generator=rng, device='cuda')
    def uniform(*shape):
        return torch.rand(*shape, generator=rng, device='cuda')
    state = normal(b,h,128,128)*.1
    pools = {n: make_pool(n,'gdn',h,b+1,gdn_backend=a.gdn_backend,threads=a.threads,groups_per_cta=a.groups_per_cta) for n in a.formats}
    for pool in pools.values():
        pool.encode(state, slots)
    error = {n: torch.zeros((),device='cuda') for n in pools}
    energy = torch.zeros((),device='cuda')
    for _ in range(a.steps):
        q,k = [torch.nn.functional.normalize(normal(b,h,128),dim=-1) for _ in range(2)]
        v, g, beta = normal(b,h,128), -.1*uniform(b,h), uniform(b,h)
        out, state = delta_step(state,q,k,v,g,beta)
        energy += out.square().sum()
        for n, pool in pools.items():
            error[n] += (pool.step(q,k,v,g,beta,slots)-out).square().sum()
    rows = {n: {'output_relative_l2_all_tokens': (error[n]/energy).sqrt().item(),
                'state_relative_l2_last_token': ((pool.decode(slots)-state).norm()/state.norm()).item()}
            for n,pool in pools.items()}
    report = dict(gdn_backend=a.gdn_backend,fp4_backend=a.gdn_backend,threads=a.threads,groups_per_cta=a.groups_per_cta,steps=a.steps, batch=b, heads=h, seed=a.seed, device=torch.cuda.get_device_name(), results=rows)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(rows,indent=2))


if __name__ == '__main__':
    main()
