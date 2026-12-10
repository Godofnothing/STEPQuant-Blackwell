"""Correctness-gated CTA sweep for the *whole* quantized GDN token step.

Example: CUDA_VISIBLE_DEVICES=0 python benchmarks/tune_gdn_dsl.py --output /tmp/tune.json
Runs only a bounded number of graph replays per configuration. No tuning during serving.
"""
import argparse
import hashlib
import importlib.metadata
import itertools
import json
from pathlib import Path
import random
import statistics
import subprocess

import torch
from bench_formats import make_pool
from stepquant.core import delta_step
from stepquant.microscale_reference import fit, fit_dual_nvfp4


def expected(name, backend, state, args, impact=None):
    q,k,v,g,beta = args
    if backend != 'tilelang_mma':
        y,x = delta_step(state,*args)
    else:
        retained = state*g.exp()[...,None,None]
        rounded = retained.bfloat16().float()
        def project(vec):
            return (vec.bfloat16().float().unsqueeze(-1)*rounded).sum(-2)
        corr = (v-project(k))*beta.unsqueeze(-1)
        x = retained + k.unsqueeze(-1)*corr.unsqueeze(-2)
        y = project(q) + (q*k).sum(-1,keepdim=True)*corr
    if name in ('mxfp6','mxfp6_e3m2','mxfp8','mxfp8_e5m2'):
        from stepquant.mx_wide_reference import fit as fit_wide
        rec = fit_wide(x,name)[1]
    elif name in ('dual_mxfp4','dual_mxfp6','dual_mxfp6_e3m2','dual_mxfp8','dual_mxfp8_e5m2'):
        from stepquant.mx_wide_reference import fit_dual as fit_wide_dual
        rec = fit_wide_dual(x,name,impact)[-1]
    elif name == 'dual_nvfp4':
        rec = fit_dual_nvfp4(x,impact)[-1]
    elif name == 'bf16':
        rec = x.bfloat16().float()
    else:
        rec = fit(x,name)[1]
    return y,rec


def inputs(batch,heads):
    rng = torch.Generator(device='cuda').manual_seed(4837)
    def normal(*shape):
        return torch.randn(*shape,device='cuda',generator=rng)
    opts = dict(device='cuda',generator=rng)
    q,k = [torch.nn.functional.normalize(normal(batch,heads,128),dim=-1) for _ in range(2)]
    return (q,k,normal(batch,heads,128),-.1*torch.rand(batch,heads,**opts),torch.rand(batch,heads,**opts)), normal(batch,heads,128,128)*.1


def rel(y,x):
    return ((y-x).norm()/x.norm().clamp_min(1e-20)).item()


def check(pool,name,backend,slots,args,state):
    # Validate THIS specialization, not just another batch size or CTA layout.
    pool.encode(state,slots)
    probes = sorted({0,len(slots)//2,len(slots)-1})
    ids = slots[probes]
    y,x = expected(name,backend,pool.decode(ids),[t[probes] for t in args],pool.impact)
    actual = pool.step(*args,slots)
    errs = rel(actual[probes],y),rel(pool.decode(ids),x)
    # Independent reductions can land either side of an FP4 bin midpoint.
    if not (errs[0] < 2e-5 and errs[1] < .005):
        raise AssertionError(f'output/writeback relative errors {errs}')
    # Compare one captured replay to eager from byte-identical initial pages.
    # This covers every output and slot, including optional column writeback.
    saved = pool.data.clone()
    saved_cols = pool.column_data.clone() if hasattr(pool,'column_data') else None
    pool.encode(state,slots)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = pool.step(*args,slots)
    graph.replay(); torch.cuda.synchronize()
    if not torch.equal(actual,replayed) or not torch.equal(pool.data,saved) or (
            saved_cols is not None and not torch.equal(saved_cols,pool.column_data)):
        raise AssertionError('captured step differs from eager output or stored state')
    return errs


def graph_samples(fn,replays,rounds):
    # Warm external compiler, stream bridge and allocator before capture.
    fn(); torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(replays):
            fn()
    graph.replay(); torch.cuda.synchronize()
    samples = []
    for _ in range(rounds):
        begin,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        begin.record(); graph.replay(); end.record(); end.synchronize()
        samples.append(begin.elapsed_time(end)*1000/replays)
    return samples


def gpu_snapshot():
    proc = subprocess.run(['nvidia-smi','--query-gpu=index,name,memory.used,utilization.gpu,clocks.sm',
                           '--format=csv,noheader'],capture_output=True,text=True,check=False)
    return proc.stdout.splitlines()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backends',nargs='+',choices=['tilelang','cutedsl','cutedsl_x2','tilelang_mma'],default=['tilelang','cutedsl'])
    p.add_argument('--formats',nargs='+',choices=['nvfp4','mxfp4','dual_nvfp4'],default=['nvfp4','mxfp4'])
    p.add_argument('--batch-sizes',type=int,nargs='+',default=[1,16,64,256])
    p.add_argument('--heads',type=int,default=12)
    p.add_argument('--threads',nargs='+',type=int,choices=[64,128,256],default=[64,128,256])
    p.add_argument('--groups-per-cta',nargs='+',type=int,choices=[1,2],default=[1,2])
    p.add_argument('--replays',type=int,default=32,help='steps per graph')
    p.add_argument('--rounds',type=int,default=5)
    p.add_argument('--note',default='',help='record isolation / clock / shared-GPU conditions')
    p.add_argument('--output',type=Path,required=True)
    a = p.parse_args()
    if 'tilelang_mma' in a.backends and ('mxfp4' not in a.formats or 128 not in a.threads or 1 not in a.groups_per_cta):
        p.error('tilelang_mma needs mxfp4 and 128 threads, 1 group/CTA in the search grid')
    if min(*a.batch_sizes,a.heads,a.rounds,a.replays)<1:
        p.error('positive dimensions and timing counts required')
    a.output.parent.mkdir(exist_ok=True,parents=True)
    root = Path(__file__).resolve().parents[1]
    sources = [Path(__file__).resolve(),root/'benchmarks/bench_formats.py',root/'stepquant/microscale_reference.py']
    sources += [root/'stepquant/kernels'/n for n in ('tilelang_gdn.py','cutedsl_gdn.py','tilelang_mma_gdn.py',
                'dsl_pool.py','dual_nvfp4.py','blackwell_pairs.py','format_pool.py','floating.py','microscale.py')]
    def versions():
        result = {}
        for package in ('torch','triton','tilelang','nvidia-cutlass-dsl'):
            try:
                result[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                pass
        return result
    report = dict(gpu=torch.cuda.get_device_name(),capability=torch.cuda.get_device_capability(),versions=versions(),
                  driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).splitlines()[0],
                  torch_cuda=torch.version.cuda,seed=4837,
                  before=gpu_snapshot(),note=a.note,heads=a.heads,replays=a.replays,rounds=a.rounds,
                  scope='warm CUDA graph, prepared FP32 inputs, single-layer recurrent step including writeback',
                  sources={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sources if f.is_file()},
                  rows=[],observed_best=[])
    # This sweep is for timings/layout correctness; use bench_qwen_trace.py
    # for accuracy with real frozen calibration statistics.
    calibration = {'impact': torch.linspace(.4,2.,128,device='cuda').expand(a.heads,-1).contiguous()}
    for batch in a.batch_sizes:
        args,state = inputs(batch,a.heads)
        slots = torch.arange(1,batch+1,device='cuda',dtype=torch.int32)
        configs = [('default',n,128,1) for n in ('bf16',*a.formats)]
        configs.extend((b,n,t,g) for b,n,t,g in itertools.product(a.backends,a.formats,a.threads,a.groups_per_cta)
                       if (b!='tilelang_mma' or (n,t,g)==('mxfp4',128,1))
                       and not (b=='cutedsl_x2' and n=='dual_nvfp4'))
        random.Random(631+batch).shuffle(configs)
        for backend,name,t,g in configs:
            row = dict(batch=batch,format=name,backend=backend,threads=t,groups_per_cta=g)
            pool = make_pool(name,'gdn',a.heads,batch+1,calibration=calibration,gdn_backend=backend,threads=t,groups_per_cta=g)
            err = check(pool,name,backend,slots,args,state)
            pool.encode(state,slots)
            samples = graph_samples(lambda: pool.step(*args,slots),a.replays,a.rounds)
            row.update(step_us=statistics.median(samples),samples_us=samples,output_relative_l2=err[0],
                       writeback_relative_l2=err[1],bytes_per_slot=pool.page_bytes,graph_exact=True)
            report['rows'].append(row)
            print(row,flush=True)
            a.output.write_text(json.dumps(report,indent=2)+'\n')
        for backend,name in itertools.product(a.backends,a.formats):
            valid = [r for r in report['rows'] if (r['backend'],r['format'],r['batch'])==(backend,name,batch) and 'step_us' in r]
            if valid:
                report['observed_best'].append(min(valid,key=lambda r:r['step_us']))
    report['after'] = gpu_snapshot()
    a.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main()
