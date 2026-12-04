# Reducing FP4 recurrent drift on real Qwen traces

**Result:** On held-out WikiText-2 inputs to the first Qwen3.8-27B GDN layer, protecting high-risk heads mattered more than refitting every FP4 block. At the same per-request state-byte cap as uniform NVFP4, the hybrid reduced relative output L2 by **40.5%**, from **0.2331 to 0.1387**. It beat uniform NVFP4 on all 16 paired windows. The current two-pool implementation buys accuracy, not latency.

## Setup

[STEPQuant, Appendix C](https://arxiv.org/abs/2609.38169) uses mixed integer precisions, calibrated row impact, gate lifetime and FP16 pivots. It does **not** report this hybrid FP4 algorithm. We used the paper's training set and segment recipe: 32 independently zero-started WikiText-2 train windows × 2,048 tokens, seed 0. We sampled 64 FP32 training states from every-eighth-token positions, used horizon 2048, and froze allocation and impact factors before evaluation. Actual BF16 embedding, input RMSNorm, convolution, projections, and gate transforms came from checkpoint revision `8c0b3d30f3ae96f5c7f774de704bf0ada83e422a` via the pinned HF Qwen module.

**Difference from the paper:** this experiment isolates the first recurrent layer (48 heads), with one local pivot (rounded from 32/2304). The paper allocates globally over 48 recurrent layers. We tested on 16 disjoint, previously unused 2,048-token WikiText-2 **test** windows, excluding the 16 windows used to explore designs. Every pool starts at zero and consumes its own quantized state each token. All candidates see identical teacher-forced inputs. As in the repo's reference adapter, post-convolution q/k are normalized in FP32 before the recurrence. The reference is not the HF fallback's bit-exact BF16 output. Output error is `sqrt(sum ||y_method−y_FP32||² / sum ||y_FP32||²)` over all 32,768 held-out tokens. This neither measures final logits/PPL nor feeds errors through later model layers. Do not compare this absolute error directly to the synthetic drift test.

## B200 results

| State format | Actual bits/value | Output rel. L2 | Final state rel. L2 | Step µs |
|---|---:|---:|---:|---:|
| BF16 | 16.000 | .0122 | .0366 | 5.21 |
| MXFP4 | 4.250 | .4424 | .9090 | 4.73 |
| NVFP4 | 4.500 | .2331 | .5521 | 6.38 |
| NVFP4 + dynamic weighted columns | 4.625 | .2039 | .5084 | 10.17 |
| STEPQuant @4 | 4.568 | .1937 | .5755 | 23.88 |
| Same @4 map/pivot, substitute NVFP4 only for INT4 | 4.615 | .1792 | .5044 | 75.22 |
| Recalibrated hybrid @4 | 4.638 | .1197 | .4291 | 85.33 |
| **Hybrid capped at uniform NVFP4 page bytes** | **4.492** | **.1387** | **.4603** | **60.24** |
| STEPQuant @6 | 6.411 | .0370 | .1852 | 23.32 |
| Recalibrated hybrid @6 | 6.531 | .0309 | .1469 | 57.07 |

- **Dynamic weighted columns:** starts from ordinary E2M1 pairs and E4M3 absmax block scales. Per value column, fit an FP16 multiplier by least squares over key rows weighted by calibrated row impact squared, then reselect E2M1 levels. Persistent cost: one extra FP16 value per column/head. The B200 step reads, updates, fits, and writes back in one kernel. The FP16-column view is a custom state format, not a standardized NVFP4 GEMM operand. A prior prototype using the integer codec's square-root row initialization performed worse than native NVFP4 on exploratory windows. Frozen column preconditioning alone did not improve NVFP4: all 48 heads chose the identity on the training set.
- **Mixed heads:** evaluate the NVFP4 candidate's impact-weighted distortion on training states, substitute its cost **before** lifetime weighting, rank pivots, then run head-level DP. Retain the repo's signed INT2, fitted INT6/8 and FP16 pivot encodings for the other heads. This is not a uniform 4-bit codec. The byte-matched control keeps the hybrid pivot but reruns the residual allocation with actual row/column/pivot page charges. It selects 19 INT2, 19 NVFP4, 5 INT6, 4 INT8 and 1 FP16 head. Total **441,600 vs 442,368 bytes/slot**, including per-slot scales. Frozen plan tables, control indices and workspace are not per-slot state. The extra-cost nominal @4/@6 points should not be read as equal-byte comparisons.
- **Timing:** median of three CUDA-graph measurements for a warm batch-4, 48-head recurrent step with the checkpoint's prepared inputs. Includes hybrid head gathers, both pool updates, scatter and writeback. It excludes text/model preprocessing. Mixed formats are an accuracy prototype, not a fused mixed-head serving kernel. No speedup over BF16 is claimed here.

## Reproduce

From the repository root, set `MODEL` to the Qwen3.8-27B checkpoint snapshot and `WIKITEXT` to the `wikitext-2-raw-v1` parquet directory at dataset revision `b08601e04326c79dfdd32d625aee71d232d685c3`. Select an idle B200.

```bash
uv sync --locked --extra traces --project experiments/blackwell
source experiments/blackwell/.venv/bin/activate
OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false python benchmarks/bench_qwen_trace.py \
  --model "$MODEL" --wikitext "$WIKITEXT" \
  --train-segments 32 --test-segments 16 --test-offset 16 --length 2048 --batch 4 \
  --timings --output artifacts/qwen38-layer0-wikitext.json
python -m pytest -q tests/test_paper_fp4.py tests/test_blackwell.py tests/test_core.py
```

[Full measurements](results/qwen38-layer0-wikitext.json) include head assignments, training/test window starts, dataset and token hashes, individual window errors, actual byte counts and timing samples. To determine whether the accuracy gain survives propagation across layers, the next test is a checkpoint-wide frozen allocation and held-out WikiText perplexity, before task benchmarking or serving integration.
