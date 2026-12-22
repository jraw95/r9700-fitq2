# Qwen4-35B-A3B-FITQ2-4bpw End-to-End R9700 Benchmarks

Date: 2026-12-22
Hardware: AMD Radeon AI PRO R9700 (`gfx1201`, 29.86 GiB VRAM), `mint-k12` (30.1 GiB RAM, no swap)
Measured R9700 hardware roofs: **551 GB/s** VRAM read, **335 Int8 TOPS** (`v_wmma_i32_16x16x16_iu8`)
Checkpoint: `wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-4bpw` (41.49 GB across 11 shards; 20.48 GB PLE n-gram tables streamed from NVMe)
Runtime: `jraw95/exllamav3` branch `fitq2/stage-c-qwen4`, `EXL3_EXPANDABLE_SEGMENTS=0`, `EXL3_GRAPHS=0`, `EXL3_FITQ2_STRICT_INT8=1`

## Decision & Roofline Framing

This Stage C qualification measures whether our native FitQ 2.0 loader and `gfx1201` Int8 WMMA kernels load, run, and preserve model quality end-to-end on a real 35B MoE checkpoint (`30,981` FitQ 2.0 matrices across `fq6`, `fq4p5`, and `fq3p5`), and quantifies the exact runtime limiter for Stage D.

- **Quality & strict Int8 gate:** Passed. Zero `a16` fallbacks across 128,234 dispatches during generation; coherent output; decode median KL `0.00453` (`A16_MIN_BITS=5`) / `0.00476` (`A16_MIN_BITS=4`, mean KL `0.00894`, `90.62%` top-1 agreement) and 128-token prefill median KL `0.00799` (`92.19%` top-1 agreement) against the exact `A16` FP16 FitQ 2.0 reference.
- **Current limiter:** Host launch & synchronization overhead inside `BlockSparseMLP` (`18.65 ms/tok`, 61% of decode latency) — specifically 40 per-layer `.tolist()` GPU-to-CPU routing syncs and 320 single-matrix Python-dispatched `down_proj` launches per token (and ~10,240 per-expert Python loops during 2,048-token prefill). Meanwhile, the single large dense projection (`lm_head`, `248320x2048 fq6`, 381.4 MB) runs in `0.736 ms` = **518 GB/s (94.0% of the 551 GB/s R9700 VRAM roof)**.

## Model Footprint & Weight Census

| Metric | Value |
|---|---:|
| Cold/warm load time | 15.12 s |
| VRAM allocated / reserved / free | 18.52 / 18.78 / 10.49 GiB |
| Host RAM available after load | 16.24 GiB |
| FitQ 2.0 `fq6` (core + `lm_head`) | 261 tensors (1.449 GB) |
| FitQ 2.0 `fq3p5` (routed experts) | 15,360 tensors (7.091 GB) |
| FitQ 2.0 `fq4p5` (routed experts) | 15,360 tensors (9.145 GB) |
| Exact BF16/FP16 tensors on GPU | 142 tensors (0.092 GB) |
| PLE n-gram tables (FP8 E4M3 + `weight_scale=0.0051`) | 20.48 GB streamed from NVMe |
| Active weight bytes per token | 2.048 GB |
| Active FLOPs per token | 5.959 GFLOPs |

## End-to-End Throughput (Strict Int8 WMMA)

| Workload | Before scratch reuse | With persistent decode scratch | Effective rate | % of R9700 roof |
|---|---:|---:|---:|---:|
| Decode `bsz=1`, `A16_MIN_BITS=5` | 29.40 tok/s (34.01 ms) | **32.02 tok/s** (31.23 ms, p95 33.60 ms) | 65.6 GB/s | 11.9% of 551 GB/s |
| Decode `bsz=1`, `A16_MIN_BITS=4` | 29.65 tok/s (33.73 ms) | **32.62 tok/s** (30.65 ms, p95 31.08 ms) | 66.8 GB/s | 12.1% of 551 GB/s |
| Prefill `512` tokens | 609.8 tok/s (839.6 ms) | **697.9 tok/s** (733.7 ms) | 4.16 TOPS | 1.2% of 335 TOPS |
| Prefill `2048` tokens | 1,833.5 tok/s (1117.0 ms) | **2,013.0 tok/s** (1017.4 ms) | 11.99 TOPS | 3.6% of 335 TOPS |
| Single projection `lm_head` (`fq6`, 381.4 MB) | 0.748 ms | **0.736 ms** | **518.2 GB/s** | **94.0% of 551 GB/s** |

## End-to-End Logit KL vs Exact `A16` FitQ 2.0 Reference

| Path & setting | Tokens | Median KL | Mean KL | Max KL | Top-1 match | Top-5 overlap | Logit rel err |
|---|---:|---:|---:|---:|---:|---:|---:|
| Decode (`A16_MIN_BITS=5`, `fq6` 16-bit) | 32 | 0.00453 | 0.01571 | 0.1348 | 87.50% | 93.75% | −20.89 dB |
| Decode (`A16_MIN_BITS=4`, `fq6`+`fq4p5` 16-bit) | 32 | 0.00476 | **0.00894** | **0.0717** | **90.62%** | 91.88% | **−21.94 dB** |
| Prefill (`128` tok, `fitq2_igemm_tiled`) | 128 | 0.00799 | 0.01722 | 0.1121 | **92.19%** | 92.97% | −20.60 dB |

## Per-Token Decode Component Breakdown (16-step GPU Events)

| Component | GPU ms/tok | Share |
|---|---:|---:|
| `BlockSparseMLP` (40 layers, 8 active experts/layer) | 18.651 | 63.9% |
| `GatedDeltaNet` (30 layers) | 4.736 | 16.2% |
| `Attention` (10 QSA layers) | 4.581 | 15.7% |
| `lm_head` (`248320x2048 fq6`) | 0.736 | 2.5% |
| `PLELayer` (NVMe-streamed FP8 n-gram lookup) | 0.444 | 1.5% |
| `GatedResidual` (hyper-connections) | 0.044 | 0.15% |
| `ExpandStreams` + `Embedding` | 0.022 | 0.08% |

## Key Bug Found & Fixed During Qualification

- **Qwen4 FP8 PLE `weight_scale` bug in `NGramEmbedding`:** Official Qwen4-35B-A3B stores its 128 PLE shards in `F8_E4M3` accompanied by scalar `ngram_embedding.weight_scale = 0.0051` (`BF16 [1]`). Upstream `NGramEmbedding` only looked for per-row `*.scale` tables and ignored scalar `weight_scale`, inflating `PLELayer` outputs by `196x` (`max = 158.3`) and corrupting generation on both `a16` and `int8`. Wiring `weight_scale` into `NGramEmbedding` restored full coherence and dropped decode KL from `0.244` to `0.00453`.

## Next Optimization Target (Stage D)

1. **Zero-sync C++ routed MoE decode kernel (`fitq2_moe_decode`):** accept device `selected_experts` + `routing_weights` directly without `.tolist()` host syncs, fusing `gate+up -> silu_mul -> rot_quant -> routed down -> weighted sum` in 2–3 GPU launches per layer (targeting `BlockSparseMLP` from `18.65 ms` down to `~3–4 ms`, lifting decode from `32.6 tok/s` toward `100+ tok/s`).
2. **Batched/grouped MoE prefill kernel (`fitq2_moe_prefill`):** eliminate 10,240 per-expert Python loops at `2048` tokens (lifting prefill from `2,013 tok/s` toward `8,000–15,000+ tok/s`).
3. **Set `A16_MIN_BITS=4.5` (or `4.0`) as recommended Qwen4 decode setting:** cuts mean decode KL nearly in half (`0.0157 -> 0.00894`) at zero latency cost (`32.62` vs `32.02 tok/s`).
