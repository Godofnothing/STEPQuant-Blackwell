# B200 recurrent-state experiments

For the default **Gluon MXFP6/MXFP8** GDN backend, supported element encodings, packed layout, B200 speed and held-out recurrent drift, see [Gluon wide MX](GLUON_MX.md).

For fused **TileLang and CuTe DSL** GDN, measured CTA configurations, SM100 packed FP32 and TCGen05 comparisons, see [DSL kernel experiments](DSL_KERNELS.md).

For real-model calibration and error reduction rather than synthetic timing, see [Reducing FP4 drift on Qwen3.8-27B / WikiText-2](PAPER_DRIFT.md).

From the repository root, on Linux x86-64 with a Blackwell-capable CUDA driver:

```bash
uv sync --locked --project experiments/blackwell
source experiments/blackwell/.venv/bin/activate
# Select an idle GPU allocated to you first, e.g. export CUDA_VISIBLE_DEVICES=7
python -c 'import torch,triton; print(torch.__version__,triton.__version__,torch.cuda.get_device_name(),torch.cuda.get_device_capability())'
python -m pytest -q tests/test_blackwell.py tests/test_formats_cuda.py tests/test_benchmark_protocol.py

for mode in prepared raw; do
  args=(); if [[ $mode == raw ]]; then args+=(--raw-inputs); fi
  python benchmarks/bench_formats.py --architectures gdn \
    --formats bf16 mxfp4 nvfp4 mxfp4_mma --batch-sizes 1 16 64 256 \
    "${args[@]}" --output artifacts/b200-$mode.json
done
python benchmarks/bench_state_drift.py --output artifacts/b200-drift.json
```

This separate `uv` project installs the repo editable with `fused,test`, Python 3.12, PyTorch 2.14.0+cu130 and Triton 3.8.0. It doesn't install the mutually incompatible Qwen/Kimi Transformers stacks, SGLang, checkpoints, or modify the A800 presets. The B200 runs used driver 615.71.09. On this host the optional Nsight binaries are in `/usr/local/cuda/bin`.

## Microscaling smoke test on B300

Use the default Gluon backend on B300 (compute capability 10.3). The optional
TileLang and CuTe DSL recurrent kernels require B200 (10.0); installing `dsl`
does not enable them on B300. Run from the repository root, with
`CUDA_VISIBLE_DEVICES` set to an idle GPU allocated to you:

```bash
uv sync --locked --project experiments/blackwell --extra traces
source experiments/blackwell/.venv/bin/activate
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"

python -m pytest -q tests/test_blackwell.py tests/test_gluon_mx_wide.py \
  tests/test_mx_wide_reference.py tests/test_formats_cuda.py tests/test_paper_fp4.py

formats=(bf16 mxfp4 nvfp4 mxfp4_mma mxfp6 mxfp6_e3m2 mxfp8 mxfp8_e5m2
         dual_mxfp6 dual_mxfp6_e3m2 dual_mxfp8 dual_mxfp8_e5m2)
for mode in prepared raw; do
  args=(); if [[ $mode == raw ]]; then args+=(--raw-inputs); fi
  python benchmarks/bench_formats.py --architectures gdn --formats "${formats[@]}" \
    --batch-sizes 1 16 --rep 5 --rounds 1 "${args[@]}" \
    --output "artifacts/blackwell-smoke/$mode.json"
done
python benchmarks/bench_state_drift.py --formats "${formats[@]}" \
  --output artifacts/blackwell-smoke/drift.json
```

For a real-input smoke evaluation, point `MODEL` to a local Qwen3.8-27B snapshot
and `WIKITEXT` to the pinned WikiText-2 parquet directory described in
[PAPER_DRIFT.md](PAPER_DRIFT.md):

```bash
OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false python benchmarks/bench_qwen_trace.py \
  --model "$MODEL" --wikitext "$WIKITEXT" \
  --train-segments 4 --test-segments 2 --test-offset 0 --length 128 --batch 2 \
  --mx-formats mxfp6 mxfp6_e3m2 mxfp8 mxfp8_e5m2 --timings \
  --output artifacts/blackwell-smoke/qwen-trace.json
```

This evaluates first-layer recurrent drift, not end-to-end task accuracy. The
experimental microscaling formats are not accepted by the SGLang serving launcher
or the full-model task evaluation suite.

## What the kernels measure

All paths read persistent state, apply the gated delta update, emit the current-token output and finish writing next-token state in the timed step. BF16 rounds **on storage**, not before the output reduction. FP4 formats store E2M1 pairs (even value in the low nibble), then one byte per scale in `[head, value_group, key]` order. They are experimental alternatives, not calibrated STEPQuant, serving defaults, or drop-in cuBLAS scale layouts.

- **MXFP4:** 32 values per E8M0 scale, rounded up to a power of two. Encoder uses normal scale codes 1–254; finite state inputs are expected.
- **NVFP4:** 16 values per E4M3FN scale, rounded to nearest, clamped to `[2^-9,448]`. Tensor scale is fixed at 1 to avoid a whole-state reduction on every token. Magnitudes above 2688 saturate. Both codecs use the stored scale and native round-to-nearest-even FP4 pair conversion.
- **Packed-pair GDN:** for K=128 on Blackwell, a Gluon CTA owns one value group. It keeps both members of each FP4 pair in registers through the FP32 update, reduction and writeback. No full-size dequantized state or scratch buffer is written to global memory. Other supported dimensions use the generic Triton path. Ampere retains its original formats; requesting native FP4 on Ampere is an error.
- **`mxfp4_mma`:** opt-in experiment using the same MXFP4 page. Pads the two useful q/k vectors to a matrix tile and uses BF16 projection operands, FP32 accumulation and an FP32 rank-one update. PTX inspection confirmed `tcgen05.mma.cta_group::1.kind::f16`; this is **not** a block-scaled FP4 matrix multiply. Compressing along the value axis does not supply the per-key scales required for a native block-scaled q/k projection. On these single-token shapes the explicit packed-pair kernel is faster, so MMA is not the default.

The pool expects distinct in-range active slot IDs, contiguous state-page layout, matching q/k head counts and gates in batch/head order. Raw mode uses the repo's FP32 softplus approximation; extreme gate/log-rate combinations have not been qualified. For such experiments pass precomputed log-decay and beta instead.

## Measured trade-off

One B200, GDN with 12 heads, K=V=128. Median CUDA-graph recurrent-step latency in microseconds, including writeback, **prepared / raw inputs**. Raw mode uses BF16 q/k/v and performs normalization and model gate transforms. Prepared mode uses FP32 inputs. FP32 remains the benchmark's automatic primary baseline.

| Batch | BF16 | MXFP4 | NVFP4 | MXFP4 MMA |
|---:|---:|---:|---:|---:|
| 1 | 2.69 / 2.86 | 2.41 / 2.73 | 2.52 / 2.75 | 3.12 / 3.44 |
| 16 | 5.15 / 5.29 | 4.75 / 5.56 | 6.15 / 7.18 | 7.69 / 8.24 |
| 64 | 13.99 / 14.22 | 12.18 / 14.85 | 18.11 / 22.22 | 23.23 / 24.32 |
| 256 | 57.00 / 55.56 | 41.78 / 51.90 | 66.34 / 82.33 | 84.49 / 88.19 |

At B=256 this is **1.36× BF16 step throughput with prepared inputs, 1.07× with raw inputs** for MXFP4. At B=16 and 64 MXFP4 loses to BF16 with raw inputs. NVFP4 isn't a latency win at those batches or at B=256. Timings use a repeatedly accessed pool, not a cold-cache streaming test or end-to-end model throughput. See [`results/`](results/) for individual timing samples, fitting latencies, byte counts, kernel hashes and drift results.

Independent correctness and profiling agents reviewed each candidate. On the initial generic raw B=256 FP4 kernel, Nsight Compute reported <3% of peak DRAM throughput but 87–92% L1/TEX throughput. That motivated the packed-pair layout rather than more compression. Two packed-pair benchmark sweeps agreed within 1.9% across step medians. A separate NCU capture of the final prepared MXFP4 B=256 decode confirmed a single fused launch; profiler times were not used for speedups.

| Format | KiB/slot (incl. scales) | Output relative L2 over 128 tokens | Final state relative L2 |
|---|---:|---:|---:|
| BF16 | 384 | 0.0048 | 0.0053 |
| MXFP4 | 102 | 0.589 | 0.758 |
| NVFP4 | 108 | 0.260 | 0.287 |
| MXFP4 MMA | 102 | 0.590 | 0.759 |

**Do not infer model quality from kernel speed.** These errors compare independent recurrent trajectories to FP32 on seeded synthetic inputs (batch 4, 12 heads). FP4 errors compound; MXFP4 in particular is not a numerically equivalent substitute for BF16. Evaluate real checkpoints and sequence lengths before enabling a quantized state format for inference.
