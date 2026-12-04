"""Opt-in single-token SM100 backends; encoding/page lifecycle stay canonical.

The narrow ABI is deliberate: no hidden data copies, normalization, grouped-head
expansion, or fallback to a different kernel in a backend timing.
"""
from importlib import import_module

import torch

from .format_pool import FormatStatePool
from .dual_nvfp4 import DualNVFP4Pool


MODULES = {'tilelang': 'tilelang_gdn', 'cutedsl': 'cutedsl_gdn',
           'tilelang_mma': 'tilelang_mma_gdn', 'cutedsl_x2': 'cutedsl_gdn'}


class _DSLStep:
    def _configure(self, plan, value_dim, spec, backend, threads, groups_per_cta):
        if backend not in MODULES:
            raise ValueError(f'unknown DSL backend {backend}')
        if (plan.architecture != 'gdn' or plan.bits.shape[1] != 128 or value_dim != 128
                or spec.name not in ('mxfp4','nvfp4')):
            raise ValueError('DSL backends require uniform MXFP4/NVFP4 GDN with K=V=128')
        if backend == 'tilelang_mma' and spec.name != 'mxfp4':
            raise ValueError('tilelang_mma currently targets MXFP4 only')
        if threads not in (64,128,256) or groups_per_cta not in (1,2):
            raise ValueError('invalid CTA configuration')
        if not plan.bits.is_cuda or torch.cuda.get_device_capability(plan.bits.device) != (10,0):
            raise ValueError('experimental DSL kernels target SM100 (B200)')
        self._run = import_module('.'+MODULES[backend],__package__).run
        self._kwargs = dict(group=spec.group_size,threads=threads,groups_per_cta=groups_per_cta)
        if backend == 'cutedsl_x2':
            self._kwargs['packed_math'] = True

    def step(self,q,k,v,g,beta,slots,*,normalize=False,scale=1.,a_log=None,dt_bias=None):
        if normalize or scale != 1. or a_log is not None or dt_bias is not None:
            raise ValueError('DSL kernels accept prepared inputs only')
        b = slots.numel()
        if b > 65535 or self.heads > 65535 or b*self.heads*128 >= 2**31:
            raise ValueError('input exceeds experimental launch/index limits')
        if slots.shape != (b,) or slots.dtype != torch.int32:
            raise ValueError('DSL slot indices must be an int32 vector')
        if (any(t.shape != (b,self.heads,128) for t in (q,k,v)) or
            any(t.shape != (b,self.heads) for t in (g,beta)) or
            any(t.dtype != torch.float32 for t in (q,k,v,g,beta))):
            raise ValueError('DSL kernels require FP32 q/k/v [B,H,128] and gates [B,H]')
        if any(t.device != self.device or not t.is_contiguous() for t in (q,k,v,g,beta,slots)):
            raise ValueError('all DSL inputs must be contiguous and on the page device')
        out = torch.empty_like(v)
        if b:
            with torch.cuda.device(self.device):
                self._run(self.data,slots,q,k,v,g,beta,out,**self._kwargs)
        return out


class DSLGDNPool(_DSLStep,FormatStatePool):
    def __init__(self,plan,slots,value_dim,spec,*,backend,threads=128,groups_per_cta=1):
        self._configure(plan,value_dim,spec,backend,threads,groups_per_cta)
        super().__init__(plan,slots,value_dim,spec)


class DSLDualNVFP4Pool(_DSLStep,DualNVFP4Pool):
    """Use exactly the existing calibrated FP16-column + NVFP4 page ABI."""
    def __init__(self,plan,slots,*,backend,threads=128,groups_per_cta=1):
        super().__init__(plan,slots)
        self._configure(plan,self.values,self.spec,backend,threads,groups_per_cta)
        self._kwargs.update(columns=self.column_data,impact=self.impact)
