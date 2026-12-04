# Gluon MXFP6 and MXFP8 on B200

The Blackwell GDN experiments use Gluon for MX by default (`--gdn-backend gluon`; `default` is a compatibility alias). No change to paper-format or serving presets. One CTA owns all 128 keys for one head and one block of 32 contiguous values. The fused step reads a packed page, computes decay, the delta update and the **pre-requantization** readout in FP32, and finishes the packed writeback. It supports grouped Q/K and raw BF16 inputs, normalization and model gates. This is native floating-point conversion and CUDA-core arithmetic, **not** FP6/FP8 tensor-core MMA.

| Format | Element | Bytes per block of 32 incl. scale | Actual bits/value |
|---|---|---:|---:|
| `mxfp6` | E2M3 | 25 | 6.25 |
| `mxfp6_e3m2` | E3M2 | 25 | 6.25 |
| `mxfp8` | E4M3FN | 33 | 8.25 |
| `mxfp8_e5m2` | E5M2 | 33 | 8.25 |
| `dual_mxfp6` / `dual_mxfp6_e3m2` | E2M3 / E3M2 + FP16 col | 25 + 64/K | 6.375 |
| `dual_mxfp8` / `dual_mxfp8_e5m2` | E4M3FN / E5M2 + FP16 col | 33 + 64/K | 8.375 |

**Layout and contract.** Each slot stores the payload followed by one E8M0 byte per `[head, value_group, key]`. Four FP6 elements occupy three little-endian bytes. The fast path uses aligned word accesses, with neighbor shuffles for FP6. For finite input the writer chooses `ceil(log2(peak/max_normal))`, clamped to `[-127,127]` (smallest scale for an all-zero block); native conversion is round-to-nearest-even, saturating finite. On materialization a finite rescaled value above the FP32 range saturates to `FLT_MAX` with its sign. This scale-selection policy is specified here rather than assumed to match another library's quantizer. Inputs are FP16/BF16/FP32, CUDA, K=V=128. Active destination slots **must be distinct**; invalid slot indices (including reserved zero) give zero readout and no write. The caller manages slot ownership; no data-dependent host validation on the decode path. Warm each specialization before graph capture.

**Key-row-aware dual-axis MX (`dual_mxfp6*`, `dual_mxfp8*`).** Following [STEPQuant Sec. 4.1–4.3 & App. C](https://arxiv.org/html/2609.38169), uniform E8M0 block scales stall slow recurrent decay (zero scale mantissa bits) and ignore both two-axis magnitude contrast and key-row readout sensitivity $\omega_i$. Unlike Paper Eq. (13) (full-row FP16 $r_i = m_i^{1/2} w_i^{-1/2}$ for mixed-precision integers with FP16 pivots), the Gluon MX dual-axis formats adapt the rule to uniform floating-point blocks: a per-32-value E8M0 block scale $r_{i,g} = \mathrm{E8M0}(\mathrm{mean}_{j\in g}|X_{ij}|\cdot w_i^{-1/2})$ (using geometric-mean normalized calibrated $w_i \propto \omega_i^{1/8}$, validated in normal FP32 range) paired with a per-slot FP16 column factor $c_j$ (`+0.125` bits/value) fit online by impact-weighted least squares $\min_{c_j}\sum_i w_i^2(X_{ij}-r_{i,g}c_j z_{ij})^2$ inside the same single-CTA fused kernel. Power-of-two $r_{i,g}$ avoids per-step mantissa jitter while continuous FP16 $c_j$ tracks smooth decay; a floored relative-exponent shift on $w_i r_{i,g}$ (floor at $2^{-60}$ relative to CTA max) keeps squared weights in $[0,4)$ without FP32 overflow.

**Results.** `results/gluon-mx/` contains timing samples and drift reports. `b200-dual-sweep.json` sweeps uniform and dual-axis `mxfp6`/`mxfp8` across batches 1/16/64/256, 12 heads, `(lanes, warps, split_v)`, verifying every point against the independent oracle (`stepquant/mx_wide_reference.py`) and CUDA graph replay.

Complete-step median µs at batch 256, 12 heads, B200 (`prepared-dual.json` / `raw-dual.json`, 5 rounds, static per-batch defaults) and held-out Qwen3.8-27B layer-0 accuracy (`qwen-layer0-dual.json`, 48 heads, 16 disjoint 2,048-token WikiText-2 test windows, frozen 32-window train calibration):

| Format | Stored bits/value | Prepared µs | Raw µs | Held-out Qwen L2 | Synthetic drift L2 |
|---|---:|---:|---:|---:|---:|
| BF16 | 16.000 | 56.71 | 55.14 | 0.01223 | 0.00484 |
| MXFP4 | 4.250 | 41.84 | 51.98 | 0.44245 | 0.58904 |
| `mxfp6` (E2M3) | 6.250 | 44.07 | 48.75 | 0.23980 | 0.08272 |
| `mxfp8` (E4M3FN) | 8.250 | 31.61 | 35.92 | 0.23927 | 0.07761 |
| `dual_mxfp6_w1` (unweighted $w=1$) | 6.375 | — | — | 0.12076 | — |
| **`dual_mxfp6` (E2M3, calibrated $w$)** | **6.375** | **99.41** | **107.41** | **0.10535** | **0.07354** |
| **`dual_mxfp6_e3m2`** | **6.375** | **99.44** | **107.44** | **0.18097** | **0.13247** |
| `dual_mxfp8_w1` (unweighted $w=1$) | 8.375 | — | — | 0.13147 | — |
| **`dual_mxfp8` (E4M3FN, calibrated $w$)** | **8.375** | **73.46** | **81.96** | **0.11119** | **0.07058** |
| **`dual_mxfp8_e5m2`** | **8.375** | **73.44** | **81.92** | **0.18295** | **0.13251** |

- With 4-tuple reductions, aligned-path specialization, and SM100 `fma.rn.f32x2`, uniform `mxfp6` and `mxfp8` beat BF16 on **both** prepared and raw inputs (`mxfp8`: 31.61 / 35.92 µs vs BF16 56.71 / 55.14 µs).
- On held-out Qwen layer-0 windows, unweighted dual-axis fitting (`w=1`) cut L2 by 49.6% for MXFP6 (`0.23980 → 0.12076`) and 45.1% for MXFP8 (`0.23927 → 0.13147`); adding calibrated row-impact scores $w_i$ cut L2 by a further 12.8% / 15.4% to **0.10535** (−56.1% total) and **0.11119** (−53.5% total) for `+0.125` bits/value. These are uniform-bitwidth codecs (no FP16 pivots) and layer-0 readouts, not full-model perplexity.

Reproduce from the repo root after activating the [locked environment](README.md) (add the `traces` extra only for the Qwen run):

```bash
python -m pytest -q tests/test_{gluon_mx_wide,mx_wide_reference}.py
python benchmarks/bench_formats.py --formats bf16 mxfp4 mxfp6 mxfp8 dual_mxfp6 dual_mxfp8 dual_mxfp6_e3m2 dual_mxfp8_e5m2 --rep 10 --rounds 5 --output /tmp/prepared-dual.json
# Repeat with --raw-inputs for normalization and gate transforms in the timed step.
python benchmarks/tune_gluon_mx.py --formats mxfp6 mxfp8 dual_mxfp6 dual_mxfp8 --lanes 2 4 8 --warps 2 4 --split-v --output /tmp/sweep-dual.json
python benchmarks/bench_state_drift.py --formats bf16 mxfp4 nvfp4 mxfp6 mxfp8 dual_mxfp6 dual_mxfp6_e3m2 dual_mxfp8 dual_mxfp8_e5m2 --output /tmp/drift-dual.json
python benchmarks/bench_qwen_trace.py --model "$QWEN_SNAPSHOT" --wikitext "$WIKITEXT_PARQUET_DIR" --timings --mx-formats mxfp6 mxfp6_e3m2 mxfp8 mxfp8_e5m2 --dual-mx-formats dual_mxfp6 dual_mxfp6_e3m2 dual_mxfp8 dual_mxfp8_e5m2 --output /tmp/qwen-dual.json
```
