"""Key-row-aware dual-axis MXFP4/MXFP6/MXFP8 GDN state pool (Gluon backend).

Combines per-block E8M0 row-group scales guided by calibrated row-impact scores
with per-slot FP16 value-column factors fit by impact-weighted least squares.
"""
import torch

from stepquant.formats import DUAL_MX_WIDE_FORMATS, MX_WIDE_FORMATS, experiment_format
from stepquant.mx_wide_reference import normalized_dual_impact
from .format_pool import FormatStatePool
from .pool import PackedStatePool
from .mx_wide_codec import codec_dual


class DualMXWidePool(FormatStatePool):
    def __init__(self, plan, slots, value_dim=128, spec=None):
        if spec is None:
            raise ValueError('DualMXWidePool requires an explicit dual MX format spec')
        base = spec.name.removeprefix('dual_')
        if spec.name not in DUAL_MX_WIDE_FORMATS or (base != 'mxfp4' and base not in MX_WIDE_FORMATS):
            raise ValueError(f'unsupported dual MX format: {spec.name}')
        if (plan.architecture != 'gdn' or plan.bits.shape[1] != 128 or value_dim != 128 or
                not 1 <= plan.bits.shape[0] <= 65535 or slots < 1):
            raise ValueError('Gluon dual MXFP4/MXFP6/MXFP8 requires GDN K=V=128, 1..65535 heads and a reserved slot zero')
        super().__init__(plan, slots, value_dim, experiment_format(base))
        self.spec = experiment_format('dual_' + base)
        self.impact = normalized_dual_impact(plan.impact.to(self.device)).contiguous()
        self.inv_impact = self.impact.double().rsqrt().float().contiguous()
        self.column_data = torch.zeros(slots, self.heads, value_dim,
                                       device=self.device, dtype=torch.float16)
        self.page_bytes += 2 * self.heads * value_dim

    @property
    def nbytes(self):
        return self.data.nbytes + self.column_data.nbytes

    def mx_config(self, batch):
        if self.mx_lanes is not None and self.mx_warps is not None:
            return self.mx_lanes, self.mx_warps, bool(self.mx_split_v)
        if self.spec.bits == 4:
            ctas = batch * self.heads * (self.values // 32)
            if ctas <= 384:
                return 8, 4, False
            if ctas <= 6144:
                return 4, 2, False
            return 2, 1, False
        if batch == 1:
            return 2, 4, True
        if self.spec.bits == 6:
            return (8, 4, False) if batch <= 64 else (2, 4, True)
        return 4, 2, False

    def _micro_codec(self, state, slots, encode):
        if self.mx_lanes is not None and self.mx_warps is not None:
            lanes, warps = self.mx_lanes, self.mx_warps
        else:
            lanes, warps = 8, 4
        codec_dual(self.data, self.column_data, self.impact, self.inv_impact,
                   slots, state, self.mx_dtype, encode, lanes=lanes, warps=warps)

    def clear(self, slots):
        slots = self._mx_slots(slots)
        valid = slots[(slots > 0) & (slots < self.data.shape[0])]
        PackedStatePool.clear(self, valid)
        self.column_data[valid] = 0

    def copy(self, source, destination):
        source, destination = self._mx_slots(source), self._mx_slots(destination)
        source, destination = torch.broadcast_tensors(source, destination)
        valid = ((source > 0) & (source < self.data.shape[0]) &
                 (destination > 0) & (destination < self.data.shape[0]))
        s, d = source[valid], destination[valid]
        PackedStatePool.copy(self, s, d)
        self.column_data[d] = self.column_data[s]
