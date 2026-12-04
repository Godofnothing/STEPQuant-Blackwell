"""Experimental GDN NVFP4 page plus a per-slot FP16 factor per value column."""
import torch
from stepquant.formats import experiment_format
from stepquant.microscale_reference import fit_dual_nvfp4, normalized_ls_impact
from .format_pool import FormatStatePool


class DualNVFP4Pool(FormatStatePool):
    def __init__(self, plan, slots, value_dim=128):
        if (plan.architecture != 'gdn' or plan.bits.shape[1] != 128 or
                value_dim != 128 or not 1 <= plan.bits.shape[0] <= 65535):
            raise ValueError('dual NVFP4 requires GDN K=V=128 and 1..65535 heads')
        super().__init__(plan,slots,value_dim,experiment_format('nvfp4'))
        self.impact = normalized_ls_impact(plan.impact.to(self.device)).contiguous()
        self.column_data = torch.zeros(slots,self.heads,value_dim,device=self.device,dtype=torch.float16)
        self.page_bytes += 2*self.heads*value_dim

    @property
    def nbytes(self):
        return self.data.nbytes + self.column_data.nbytes

    def encode(self,state,slots):
        # Reference initialization. Decode-step and recurrent writeback are fused.
        if state.shape != (slots.numel(),self.heads,self.keys,self.values):
            raise ValueError('state shape mismatch')
        if slots.numel():
            page,cols,_ = fit_dual_nvfp4(state,self.impact)
            valid = slots>0
            self.data[slots[valid].long()] = page[valid]
            self.column_data[slots[valid].long()] = cols[valid]

    def decode(self,slots):
        base = super().decode(slots)
        return base*self.column_data[slots.clamp_min(0).long()].unsqueeze(-2)

    def clear(self,slots):
        super().clear(slots)
        self.column_data[slots] = 0

    def copy(self,source,destination):
        super().copy(source,destination)
        self.column_data[destination] = self.column_data[source]
