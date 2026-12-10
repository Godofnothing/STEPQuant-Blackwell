"""Sweep Gluon MXFP4/MXFP6/MXFP8 warp layouts. No tuning during decode."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import random
import statistics

import torch
import triton
from bench_formats import make_pool
from stepquant.formats import DUAL_MX_WIDE_FORMATS, MX_WIDE_FORMATS
from tune_gdn_dsl import check, graph_samples, inputs, gpu_snapshot


ALL_MX_WIDE = ('mxfp4', *MX_WIDE_FORMATS, *DUAL_MX_WIDE_FORMATS)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--formats', choices=ALL_MX_WIDE, nargs='+', default=['mxfp4','mxfp6','mxfp8'])
    p.add_argument('--batch-sizes', nargs='+', type=int, default=[1,16,64,256])
    p.add_argument('--heads', type=int, default=12)
    p.add_argument('--lanes', type=int, choices=[1,2,4,8], nargs='+', default=[2,4,8])
    p.add_argument('--warps', type=int, choices=[1,2,4,8], nargs='+', default=[2,4,8])
    p.add_argument('--split-v', action='store_true', help='also sweep warps split along V (axis 1)')
    p.add_argument('--steps-per-graph', type=int, default=32)
    p.add_argument('--rounds', type=int, default=5)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if min(*a.batch_sizes,a.heads,a.steps_per_graph,a.rounds)<1:
        p.error('positive dimensions and trial counts required')
    root = Path(__file__).resolve().parents[1]
    files = ['stepquant/kernels/mx_wide_io.py','stepquant/kernels/mx_wide_codec.py','stepquant/kernels/mx_wide_gdn.py',
             'stepquant/kernels/dual_mx_wide.py','stepquant/kernels/format_pool.py',
             'stepquant/mx_wide_reference.py','benchmarks/tune_gluon_mx.py','benchmarks/tune_gdn_dsl.py']
    report = dict(backend='gluon', torch=torch.__version__, triton=triton.__version__, device=torch.cuda.get_device_name(),
                  before=gpu_snapshot(), heads=a.heads, steps_per_graph=a.steps_per_graph,rounds=a.rounds,
                  kernel_sha256={f:hashlib.sha256((root/f).read_bytes()).hexdigest() for f in files}, rows=[], observed_best=[])
    a.output.parent.mkdir(exist_ok=True,parents=True)
    for batch in a.batch_sizes:
        args,state = inputs(batch,a.heads)
        slots = torch.arange(1,batch+1,device='cuda',dtype=torch.int32)
        impact = torch.linspace(.4, 2.5, a.heads * 128, device='cuda').reshape(a.heads, 128)
        layouts = [(l, w, False) for l, w in itertools.product(a.lanes, a.warps)]
        if a.split_v:
            layouts += [(l, w, True) for l, w in itertools.product(a.lanes, a.warps) if l * w <= 8 and w > 1]
        controls = [('bf16', None, None, False)]
        if 'mxfp4' not in a.formats:
            controls.append(('mxfp4', None, None, False))
        work = [(n, l, w, sv) for n in a.formats for (l, w, sv) in layouts] + controls
        random.Random(631+batch).shuffle(work)
        for name,lanes,warps,sv in work:
            cal = {'impact': impact} if name in DUAL_MX_WIDE_FORMATS else None
            pool = make_pool(name,'gdn',a.heads,batch+1,calibration=cal)
            if lanes:
                pool.mx_lanes,pool.mx_warps,pool.mx_split_v = lanes,warps,sv
            err = check(pool,name,'gluon',slots,args,state)
            pool.encode(state,slots)
            times = graph_samples(lambda: pool.step(*args,slots),a.steps_per_graph,a.rounds)
            row = dict(batch=batch,format=name,lanes=lanes,warps=warps,split_v=sv if lanes else None,step_us=statistics.median(times),
                       samples_us=times,output_relative_l2=err[0],writeback_relative_l2=err[1],bytes_per_slot=pool.page_bytes)
            report['rows'].append(row)
            print(row,flush=True)
            a.output.write_text(json.dumps(report,indent=2)+'\n')
        for name in a.formats:
            report['observed_best'].append(min((r for r in report['rows'] if r['batch']==batch and r['format']==name),key=lambda r:r['step_us']))
    report['after'] = gpu_snapshot()
    a.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main()
