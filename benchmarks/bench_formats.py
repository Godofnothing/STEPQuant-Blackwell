"""CUDA-graph microbenchmarks: recurrent update and codec fitting, all formats.

FP32 is always included as the primary baseline on the same otherwise idle GPU.
These measurements exclude Python/HTTP overhead and do not imply model throughput.
"""
import argparse
import json
from pathlib import Path
import statistics
import hashlib
import torch
import triton
from stepquant.device import device_label, public_metadata
from stepquant.formats import BASELINE_NAMES, FORMAT_NAMES, EXPERIMENT_FORMATS, MX_WIDE_FORMATS, DUAL_MX_WIDE_FORMATS, FormatPlan, experiment_format as get_format
from stepquant.quantization import QuantizationPlan
from stepquant.kernels.pool import PackedStatePool
from stepquant.kernels.format_pool import FormatStatePool


NATIVE_BACKENDS = ('default','gluon')  # 'default' is the backward-compatible alias.


def make_pool(name, architecture, heads, slots, writeback_stream=None, calibration=None,storage='packed',
              *, gdn_backend='gluon', threads=128, groups_per_cta=1):
    if (name in MX_WIDE_FORMATS or name in DUAL_MX_WIDE_FORMATS) and gdn_backend not in NATIVE_BACKENDS:
        raise ValueError('MXFP6/MXFP8 are implemented in Gluon, not in the optional DSL backends')
    if name in DUAL_MX_WIDE_FORMATS:
        spec = get_format(name)
        w = calibration['impact'].to('cuda') if calibration is not None and 'impact' in calibration else torch.ones((heads,128),device='cuda')
        plan = FormatPlan(architecture,torch.full_like(w,spec.bits,dtype=torch.int32),w)
        from stepquant.kernels.dual_mx_wide import DualMXWidePool
        return DualMXWidePool(plan,slots,128,spec)
    if name == 'dual_nvfp4':
        if calibration is None or 'impact' not in calibration:
            raise ValueError('dual_nvfp4 requires supplied row-impact factors')
        w = calibration['impact'].to('cuda')
        plan = FormatPlan(architecture,torch.full_like(w,4,dtype=torch.int32),w)
        if gdn_backend not in NATIVE_BACKENDS:
            from stepquant.kernels.dsl_pool import DSLDualNVFP4Pool
            return DSLDualNVFP4Pool(plan,slots,backend=gdn_backend,threads=threads,groups_per_cta=groups_per_cta)
        from stepquant.kernels.dual_nvfp4 import DualNVFP4Pool
        return DualNVFP4Pool(plan,slots)
    spec=get_format(name)
    if spec.kind=='stepquant':
        validate_calibration(name,calibration)
        bits=calibration['bits'].to('cuda');impact=calibration['impact'].to('cuda')
        plan=QuantizationPlan(architecture,bits,impact,calibration.get('value_group_size',32))
        return PackedStatePool(plan,slots,128,writeback_stream=writeback_stream,storage=storage)
    bits=torch.full((heads,128),spec.bits,device='cuda',dtype=torch.int32)
    impact=torch.ones((heads,128),device='cuda')
    plan=FormatPlan(architecture,bits,impact)
    if gdn_backend not in NATIVE_BACKENDS and name in ('mxfp4','nvfp4'):
        from stepquant.kernels.dsl_pool import DSLGDNPool
        return DSLGDNPool(plan,slots,128,spec,backend=gdn_backend,threads=threads,groups_per_cta=groups_per_cta)
    return FormatStatePool(plan,slots,128,spec)


def validate_calibration(name, calibration):
    if calibration is None:
        raise ValueError(f'{name} requires --plan; no synthetic precision map is used')
    spec = get_format(name)
    allowed = (spec.bits,) if spec.kind == 'dual_mx_wide' else ((2,4,6,8,16) if spec.bits==4 else (4,6,8,16))
    if not torch.isin(calibration['bits'],torch.tensor(allowed,device=calibration['bits'].device)).all():
        raise ValueError(f'{name} plan contains precision outside {allowed}')


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--formats',nargs='+',choices=[*FORMAT_NAMES, *EXPERIMENT_FORMATS],
                   help='default: paper baselines without --plan; FP32 and the calibrated format with --plan')
    p.add_argument('--architectures',nargs='+',choices=['gdn','kda'],help='default: both; with --plan use its architecture')
    p.add_argument('--batch-sizes',nargs='+',type=int,default=[1,16,64,256])
    p.add_argument('--heads',type=int,help='default: one TP4 shard, GDN=12, KDA=8')
    p.add_argument('--plan',help='STEPQuant calibration plan; requires one architecture and matching STEPQuant format; optional FP32 or experimental baselines')
    p.add_argument('--layer',help='calibration layer name; defaults to the first layer')
    p.add_argument('--tp-size',type=int,default=4)
    p.add_argument('--tp-rank',type=int,default=0)
    p.add_argument('--raw-inputs',action='store_true',help='include Q/K normalization and raw model gate transforms')
    p.add_argument('--gdn-backend',choices=('gluon','default','tilelang','cutedsl','cutedsl_x2','tilelang_mma'),default='gluon',
                   help='Blackwell GDN MX uses Gluon by default; optional DSL overrides are FP4 only')
    p.add_argument('--tuning-report',help='apply measured per-shape knobs from tune_gdn_dsl.py, no JIT search')
    p.add_argument('--threads',type=int,choices=(64,128,256),default=128)
    p.add_argument('--groups-per-cta',type=int,choices=(1,2),default=1)
    p.add_argument('--rep',type=int,default=30)
    p.add_argument('--rounds',type=int,default=3)
    p.add_argument('--state-storage',choices=('packed','byte'),default='packed')
    p.add_argument('--async-writeback',action='store_true',help='compact STEPQuant path; timings include completed writeback')
    p.add_argument('--output',required=True)
    a=p.parse_args(argv)
    if a.tuning_report and a.gdn_backend in NATIVE_BACKENDS:
        p.error('--tuning-report requires an explicit DSL backend')
    if set(a.formats or ()) & (MX_WIDE_FORMATS.keys() | DUAL_MX_WIDE_FORMATS.keys()):
        a.architectures = a.architectures or ['gdn']
        if a.architectures != ['gdn'] or a.gdn_backend not in NATIVE_BACKENDS:
            p.error('Gluon MX/dual-MX formats require the Gluon GDN backend')
    if a.gdn_backend not in NATIVE_BACKENDS:
        a.architectures = a.architectures or ['gdn']
        fp4 = {'mxfp4'} if a.gdn_backend == 'tilelang_mma' else {'mxfp4','nvfp4'}
        a.formats = a.formats or ['bf16',*sorted(fp4)]
        if (a.plan or a.raw_inputs or a.async_writeback or a.architectures != ['gdn'] or
                not fp4.intersection(a.formats) or set(a.formats)-fp4-{'fp32','bf16'}):
            p.error('DSL backends require prepared GDN FP4 inputs (optional FP32/BF16 controls)')
    calibration=None;plan_metadata={}
    if a.plan:
        artifact=torch.load(a.plan,map_location='cpu',weights_only=True)
        if artifact.get('format_version')!=2:p.error('expected a version 2 STEPQuant calibration plan')
        plan_format=artifact.get('state_format')
        if plan_format=='stepquant':plan_format='stepquant'+str(artifact['settings']['nominal_bits'])
        a.formats=a.formats or ['fp32',plan_format]
        if plan_format not in ('stepquant4','stepquant6',*DUAL_MX_WIDE_FORMATS) or set(a.formats)-{'fp32',plan_format,*EXPERIMENT_FORMATS}:
            p.error('expected a calibration plan matching the requested format')
        layer=a.layer or next(iter(artifact['plans']))
        calibration=dict(artifact['plans'][layer])
        a.architectures=a.architectures or [calibration['architecture']]
        if len(a.architectures)!=1 or a.heads is not None:
            p.error('--plan requires one architecture and no --heads')
        try:
            validate_calibration(plan_format,calibration)
        except ValueError as error:
            p.error(str(error))
        if calibration['architecture']!=a.architectures[0] or a.tp_size<1 or not 0<=a.tp_rank<a.tp_size or calibration['bits'].shape[0]%a.tp_size:
            p.error('plan architecture or TP shard mismatch')
        a.heads=calibration['bits'].shape[0]//a.tp_size
        shard=slice(a.tp_rank*a.heads,(a.tp_rank+1)*a.heads)
        calibration.update(bits=calibration['bits'][shard].contiguous(),impact=calibration['impact'][shard].contiguous())
        if calibration['bits'].shape[1]!=128:p.error('benchmark currently requires key_dim=128')
        plan_metadata=dict(plan_sha256=hashlib.sha256(Path(a.plan).read_bytes()).hexdigest(),layer=layer,tp_size=a.tp_size,tp_rank=a.tp_rank)
    else:
        a.formats=a.formats or list(BASELINE_NAMES)
        a.architectures=a.architectures or ['gdn','kda']
        if any(get_format(name).kind == 'stepquant' for name in a.formats):
            p.error('STEPQuant benchmarks require --plan')
    if a.state_storage=='byte' and (not a.async_writeback or set(a.formats)-{'fp32','stepquant4','stepquant6'}):p.error('byte carriers require asynchronous STEPQuant')
    return a,calibration,plan_metadata


def tuned_config(tuning,name,backend,batch,heads):
    if tuning.get('heads') != heads or tuning.get('capability') != list(torch.cuda.get_device_capability()) or tuning.get('gpu') != torch.cuda.get_device_name():
        raise ValueError('tuning report head count/device does not match this run')
    values = [r for r in tuning['observed_best'] if (r['backend'],r['format'],r['batch'])==(backend,name,batch)]
    if len(values) != 1:
        raise ValueError(f'no unique tuned configuration for {(backend,name,batch)}')
    return values[0]['threads'],values[0]['groups_per_cta']


@torch.inference_mode()
def main():
    a,calibration,plan_metadata=parse_args()
    Path(a.output).parent.mkdir(parents=True,exist_ok=True)
    tuning=json.loads(Path(a.tuning_report).read_text()) if a.tuning_report else None
    stream=torch.cuda.Stream() if a.async_writeback else None
    a.formats=["fp32"]+[name for name in dict.fromkeys(a.formats) if name!="fp32"]
    report=dict(gdn_backend=a.gdn_backend,threads=a.threads,groups_per_cta=a.groups_per_cta,raw_inputs=a.raw_inputs,state_storage=a.state_storage,calibration=plan_metadata,async_writeback=a.async_writeback,primary_baseline="fp32",fp32_mode="auto",device=device_label(torch.cuda.get_device_name()),torch=torch.__version__,triton=triton.__version__,
                scope='CUDA-graph per-layer microbenchmark; STEPQuant uses calibrated precision maps and row-impact factors; one weighted fit per STEPQuant state',
                kernel_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path("stepquant/kernels").glob("*.py"))},results=[])
    for arch in a.architectures:
        for name in a.formats:
            for batch in a.batch_sizes:
                torch.manual_seed(42)
                h=a.heads or (12 if arch=='gdn' else 8)
                threads,groups=(tuned_config(tuning,name,a.gdn_backend,batch,h) if tuning is not None and name in ('mxfp4','nvfp4') else (a.threads,a.groups_per_cta))
                pool=make_pool(name,arch,h,batch+1,stream,calibration,a.state_storage,
                               gdn_backend=a.gdn_backend,threads=threads,groups_per_cta=groups)
                slots=torch.arange(1,batch+1,device='cuda',dtype=torch.int32 if a.gdn_backend not in NATIVE_BACKENDS else torch.int64)
                state=torch.randn(batch,h,128,128,device='cuda')*.1
                pool.encode(state,slots)
                q,k=[torch.nn.functional.normalize(torch.randn(batch,h,128,device='cuda'),dim=-1) for _ in range(2)]
                v=torch.randn_like(q);g=-torch.rand_like(q)*.1 if arch=='kda' else -torch.rand(batch,h,device='cuda')*.1
                beta=torch.rand(batch,h,device='cuda')
                options={}
                if a.raw_inputs:
                    q,k=[torch.randn(batch,h,128,device='cuda',dtype=torch.bfloat16) for _ in range(2)]
                    v=torch.randn_like(q)
                    g=torch.randn_like(q) if arch=='kda' else torch.randn(batch,h,device='cuda')
                    beta=torch.randn(batch,h,device='cuda')
                    options=dict(normalize=True,scale=128**-.5,a_log=torch.randn(h,device='cuda'),
                                 dt_bias=torch.randn(h*128 if arch=='kda' else h,device='cuda'))
                def step():
                    pool.step(q,k,v,g,beta,slots,**options)
                    pool.wait()  # Include background completion in isolated layer timing.
                fit=lambda:pool.encode(state,slots)
                # Warm compilation outside timing; fixed inputs to fitting, recurrent feedback to step.
                step();fit();torch.cuda.synchronize()
                times={}
                for label,fn in [('step_us',step),('fit_us',fit)]:
                    samples=[triton.testing.do_bench_cudagraph(fn,rep=a.rep)*1000 for _ in range(a.rounds)]
                    times[label]=statistics.median(samples)
                    times[label+'_samples']=samples
                row=dict(architecture=arch,format=name,batch=batch,heads=h,async_writeback=get_format(name).kind in ('stepquant',) and stream is not None,bytes_per_slot=pool.page_bytes,**times)
                if getattr(pool,'mx_dtype',None):
                    lanes,warps,split_v=pool.mx_config(batch)
                    row.update(lanes=lanes,warps=warps,split_v=split_v)
                if getattr(pool,'mx_dtype',None) or (a.gdn_backend in NATIVE_BACKENDS and arch=='gdn' and name in ('mxfp4','nvfp4')):
                    row.update(step_backend='gluon')
                if a.gdn_backend not in NATIVE_BACKENDS and name in ('mxfp4','nvfp4'):
                    row.update(step_backend=a.gdn_backend,threads=threads,groups_per_cta=groups)
                report['results'].append(row)
                Path(a.output).write_text(json.dumps(public_metadata(report),indent=2)+'\n')
                print(f'{arch} {name:26} B={batch:3} step={times["step_us"]:.2f} us fit={times["fit_us"]:.2f} us',flush=True)


if __name__=='__main__':main()
