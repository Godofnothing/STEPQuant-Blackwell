# Single-token GDN in TileLang and CuTe DSL (B200)

**Recommendation:** For the measured 12-head, prepared-input GDN at batches 16–256, use `cutedsl_x2` MXFP4 if its numerical trade-off is acceptable. At batch 1, keep the existing Gluon MXFP4 kernel. At batch 256 the tuned `cutedsl_x2` took **33.30 µs** per complete step, versus **41.81 µs** for Gluon MXFP4 and **56.52 µs** for BF16. No serving or paper-format defaults changed.

## What is implemented

| Backend | Persistent state | Kernel |
|---|---|---|
| `tilelang` | MXFP4, NVFP4, or NVFP4 + dynamic weighted columns | [TileLang](../../stepquant/kernels/tilelang_gdn.py) CTA kernel. Native E2M1 pair conversion, shuffle reductions within each warp, per-warp column sums in shared memory. |
| `cutedsl` | Same three formats | [CuTe DSL](../../stepquant/kernels/cutedsl_gdn.py) with tiled register storage, warp teams and shared-memory reductions. |
| `cutedsl_x2` | Uniform MXFP4 or NVFP4 | Same CuTe kernel specialized to perform scaling/decay, projections and the rank-one update on **two FP32 lanes** at once. Inspection of SM100a PTX and SASS confirmed `fma.rn.f32x2` / `mul.rn.f32x2` and `FFMA2` / `FMUL2`. Does not use reduced-precision accumulators. |
| `tilelang_mma` | MXFP4 | [TileLang tensor-memory experiment](../../stepquant/kernels/tilelang_mma_gdn.py): `T.tcgen05_gemm`, completion barrier and TMEM load; emitted eight `tcgen05.mma.cta_group::1.kind::f16` instructions for K=128. Both q/k projections use BF16 operands and FP32 accumulation. This is **not** a native block-scaled FP4 MMA: page scales run along V, not the contracted K axis. Only two product rows are useful. |

Each kernel reads the existing packed pages, performs the GDN update and readout, and writes the next packed state in **one launch**. There is no global dense state shadow. For dynamic weighted columns the same CTA also reduces the impact-weighted numerator/denominator, rounds the fitted columns to their stored FP16 values, and uses those values for the final FP4 writeback. This preserves the calibrated `DualNVFP4Pool` ABI. Initial encoding, page copy/clear, and decode for inspection reuse the repo codecs; those operations are **not** timed as the recurrent step.

Scope: SM100, GDN `K=V=128`, contiguous prepared FP32 q/k/v `[B,H,128]`, decay and beta `[B,H]`, contiguous int32 slot IDs. Nonpositive slots give zero output and leave both state buffers untouched. Active slots must be distinct and in bounds. Inputs are already normalized/scaled/gated as needed; the DSL API rejects raw gates, KDA, and grouped-head inputs rather than timing a fallback. Warm up each shape/configuration on its device before graph capture. Integer STEPQuant heads and FP16 pivots in a mixed model still use the existing packed integer/pivot implementation.

## Tuning and measurements

One B200, 12 heads, fixed inputs, recurrent feedback, warm pages, clocks unlocked. The tuner randomizes configuration order per batch, checks output and stored state against a PyTorch oracle at up to three slots of *each specialization*, verifies captured vs eager execution **exactly over all outputs and pages**, then times five CUDA-graph samples of 32 consecutive steps. Search space: 64/128/256 threads per CTA × 1/2 adjacent value groups per CTA, separately for both DSLs, state formats, and scalar vs packed FP32 math where supported. The MMA candidate uses its one legal tested configuration (128 threads, 1 group). The [complete sweep](results/dsl/b200-sweep.json) contains 212 measurements including controls, source hashes and device snapshots.

Median µs/step for **MXFP4**, including output and writeback. Each DSL column reports its best measured configuration at that batch, not a single universal configuration:

| Batch | BF16 | Gluon MXFP4 | TileLang | CuTe DSL | CuTe DSL `x2` | TileLang TCGen05 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.57 | **2.34** | 3.45 | 2.92 | 2.93 | 6.23 |
| 16 | 5.05 | 4.56 | 5.94 | 4.28 | **4.16** | 30.95 |
| 64 | 13.79 | 12.13 | 15.76 | 10.56 | **10.07** | 110.11 |
| 256 | 56.52 | 41.81 | 53.75 | 35.35 | **33.30** | 428.26 |

The `x2` winner at batches 64/256 was **64 threads, one 32-value group**; at batch 16 the measured minimum was 128 threads, two groups, with 64/1 close. A separate [run of the repository's `bench_formats.py`](results/dsl/bench-formats-x2.json) applied the saved knobs and measured **33.16 µs MXFP4 vs 56.76 µs BF16** at batch 256. The much slower MMA path is an explicit experiment, not an automatic dispatch choice.

This speedup is format-specific. At batch 256, uniform NVFP4 was 64.66 µs (`cutedsl_x2`), 66.19 µs (`cutedsl`), and 69.78 µs (`tilelang`), all slower than BF16. Dynamic weighted NVFP4 was 117.39 µs (`cutedsl`) and 135.16 µs (`tilelang`) versus 122.67 µs for Gluon. None of these microbenchmarks measure end-to-end model throughput or a cold-cache streaming workload.

## Accuracy on actual Qwen traces

Repeated the [WikiText-2 layer-0 experiment](PAPER_DRIFT.md) with the same model, calibration, held-out token IDs and precision maps. Both DSLs were run at 128 threads, one group per CTA. Relative output L2 vs FP32, over 32,768 held-out tokens:

| State | Previous Gluon | [TileLang](results/dsl/qwen-tilelang.json) | [CuTe DSL](results/dsl/qwen-cutedsl.json) |
|---|---:|---:|---:|
| MXFP4 | .44245 | .44245 | .44245 |
| NVFP4 | .23307 | .23301 | .23299 |
| NVFP4 + fitted columns | .20394 | .20401 | .20398 |
| Hybrid capped at uniform NVFP4 page bytes | .13869 | .13868 | .13865 |
| Hybrid @6 | .03092 | .03093 | .03093 |

The backend change **does not fix uniform FP4 drift**. The mixed rows here use DSL uniform NVFP4 for their four-bit heads, not online dual-axis fitting for every head. They include the existing input gathers and output scatter; byte-matched hybrid latency remained about 61 µs at batch 4. This is a layer readout metric, not PPL or downstream task accuracy. A separate [128-token synthetic run](results/dsl/drift-cutedsl-x2.json) checks the packed-FP32 variant.

## Reproduce

From the repo root, on an allocated B200:

```bash
uv sync --locked --extra dsl --project experiments/blackwell
source experiments/blackwell/.venv/bin/activate
export CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH
# Set CUDA_VISIBLE_DEVICES to your allocated GPU before running.
python -m pytest -q tests/test_dsl_gdn.py
python benchmarks/tune_gdn_dsl.py --backends tilelang cutedsl cutedsl_x2 tilelang_mma \
  --formats mxfp4 nvfp4 dual_nvfp4 --batch-sizes 1 16 64 256 --output artifacts/dsl-tune.json
python benchmarks/bench_formats.py --gdn-backend cutedsl_x2 --formats bf16 mxfp4 \
  --tuning-report artifacts/dsl-tune.json --output artifacts/dsl-confirm.json
```

The tuning report must match the requested backend, format, batch, head count and device. You can also set `--threads` and `--groups-per-cta` explicitly without a report. For the real trace benchmark, sync with **both** `--extra traces --extra dsl`, then add `--gdn-backend tilelang` or `--gdn-backend cutedsl` to the [paper-drift command](PAPER_DRIFT.md). Tuning and compilation occur outside the timed step; no online parameter search is added to the runtime.

References: [TileLang](https://tilelang.com/), [NVIDIA CuTe DSL quick start](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/quick_start.html), [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/).
