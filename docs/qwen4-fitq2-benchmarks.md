# Qwen4-35B-A3B-FITQ2-4bpw End-to-End R9700 Benchmarks

Date: 2026-12-23
Hardware: AMD Radeon AI PRO R9700 (`gfx1201`, 29.86 GiB VRAM), `mint-k12` (30.1 GiB RAM, no swap)
Measured R9700 hardware roofs: **551 GB/s** VRAM read, **335 Int8 TOPS** (`v_wmma_i32_16x16x16_iu8`), **3.2 us** min dependent launch
Checkpoint: `wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-4bpw` (41.49 GB across 11 shards; 20.48 GB PLE n-gram tables streamed from NVMe)
Runtime: `jraw95/exllamav3` branch `fitq2/stage-e-dflash2` (PR #5 stacked on merged `fitq2/stage-c-qwen4` / Stage D), `EXL3_EXPANDABLE_SEGMENTS=0`, `EXL3_GRAPHS=0`, `EXL3_FITQ2_STRICT_INT8=1`
Draft model (Stage E): `incoai/Qwen4-35B-A3B-DFlash2` (`num_draft_tokens=7`, `hybrid_draft_tokens=15`, `sparse_draft_head=8192`)

## Decision & Roofline Framing

Stage C proved bit-exact loading and strict Int8 WMMA execution on a real 35B MoE checkpoint (`30,981` FitQ 2.0 matrices across `fq6`, `fq4p5`, and `fq3p5`), but host syncs and Python per-expert dispatch capped decode at `32.6 tok/s` and 2,048-token prefill at `2,013 tok/s`.

Stage D replaces those bottlenecks with zero-host-sync device-routed MoE kernels (`fitq2_moe_decode` with fused shared-expert dual-rotation + sigmoid gate, and `fitq2_moe_prefill` with 64-row grouped WMMA tiles and an 8-bit `AllowSplit=false` specialization), pre-compiled `Fitq2GemvPlan` dense decode plans targeting all 64 CUs, fused GDN `gdn_ba_gemv`, and 4-way fused attention/QSA projection with single-launch `_qsa_prep_kernel`.

- **Quality & strict Int8 gate:** Passed across all 327 GPU+CPU tests and 56 CPU-only tests. All 14 compiled FitQ 2.0 matrix kernels pass `check_int8_wmma.py --pattern "fitq2_.*(gemv|igemm|wmma)" --require-wmma-iu8 --forbid-spills` with zero `wmma_f16` fallbacks and zero VGPR spills. Zero `a16` dispatches across 161,465 runtime dispatches during generation. Decode median KL vs exact `A16` is `0.00424` (`90.62%` top-1 at `A16_MIN_BITS=5`) and `0.00567` (`93.75%` top-1, max KL `0.0378` at `A16_MIN_BITS=4`); 128-token prefill median KL is `0.00903` (`92.97%` top-1).
- **Remaining decode limiter (exact GPU budget at 12.01-12.29 ms/tok):**
  - Upstream non-FitQ2 Qwen4 kernels (`ext.gr_mix` 81 sites ~2.2 ms, `ext.routing_std` 40 layers ~0.85 ms, GDN conv/delta/norm/ba ~1.47 ms, Attention QSA/flash/rope ~0.78 ms, `PLELayer` 0.35 ms, norms ~0.35 ms) account for **~6.0 ms/tok** (50% of wall time).
  - All `30,981` FitQ 2.0 projections (`2.048 GB` active weights/tok, theoretical VRAM floor `3.72 ms`) execute in **~6.0 ms/tok** = **342 GB/s (62% of the 551 GB/s R9700 VRAM roof)**, with `lm_head` (`248320x2048 fq6`, `381.4 MB`) reaching **522 GB/s (94.7% of roof)**.
  - A whole-body HIP `CUDAGraph` test across Qwen4's 41 pure-GPU modules (`layers.1..39`, `hyper_connection_mixer`, `lm_head`) measured `11.49 ms/tok` (`87.02 tok/s`) vs `12.01 ms/tok` (`83.24 tok/s`) eager, proving host Python dispatch is only `0.52 ms/tok` (4.3%) and eager execution is already 95.7% GPU-bound.
- **Remaining prefill limiter (2,048 tokens):** At 2,048 tokens across 256 experts (`top_k=8`), average load is 64 rows/expert (`256 FLOPs/byte` vs the R9700's `608 FLOPs/byte` Int8 ridge point), so almost all 17.68 GB of model weights stream from VRAM (`32.1 ms` bandwidth floor).

## Model Footprint & Weight Census

| Metric | Value |
|---|---:|
| Cold/warm load time | 15.51 s |
| VRAM allocated / reserved / free | 18.68 / 18.92 / 10.36 GiB |
| Host RAM available after load | 16.30 GiB |
| FitQ 2.0 `fq6` (core + `lm_head`) | 261 tensors (1.449 GB) |
| FitQ 2.0 `fq3p5` (routed experts) | 15,360 tensors (7.091 GB) |
| FitQ 2.0 `fq4p5` (routed experts) | 15,360 tensors (9.145 GB) |
| Exact BF16/FP16 tensors on GPU | 142 tensors (0.092 GB) |
| PLE n-gram tables (FP8 E4M3 + `weight_scale=0.0051`) | 20.48 GB streamed from NVMe |
| Active weight bytes per token | 2.048 GB |
| Active FLOPs per token | 5.959 GFLOPs |

## Stage C -> Stage D Progression (Strict Int8 WMMA, Eager `EXL3_GRAPHS=0`)

| Workload | Stage C | Stage D v1 (MoE kernels) | Stage D v2 (+GemvPlan/GDN/QSA) | Stage D v3 (+Fused Shared+MoE) | Speedup vs C | % of R9700 roof |
|---|---:|---:|---:|---:|---:|---:|
| Decode `bsz=1`, `A16_MIN_BITS=5` | 32.02 tok/s (31.23 ms) | 65.21 tok/s (15.34 ms) | 77.74 tok/s (12.86 ms) | **81.37 tok/s** (12.29 ms, p95 12.63 ms) | **2.54x** | **30.2%** of 551 GB/s (e2e) / ~62% FitQ2-only |
| Decode `bsz=1`, `A16_MIN_BITS=4` | 32.62 tok/s (30.65 ms) | 66.88 tok/s (14.95 ms) | 78.60 tok/s (12.72 ms) | **80.08 tok/s** (12.49 ms, p95 14.65 ms) | **2.45x** | **29.8%** of 551 GB/s (e2e) |
| Batched decode `bsz=4` (`A16=4`) | — | — | 177.6 agg tok/s | **233.3 agg tok/s** (17.15 ms, 58.3/user) | — | — |
| Batched decode `bsz=8` (`A16=4`) | — | — | 185.3 agg tok/s | **341.8 agg tok/s** (23.41 ms, 42.7/user) | — | — |
| Batched decode `bsz=16` (`A16=4`) | — | — | 336.5 agg tok/s | **371.2 agg tok/s** (43.10 ms, 23.2/user) | — | — |
| Prefill `512` tokens | 697.9 tok/s (733.7 ms) | 4,796.0 tok/s (106.8 ms) | 4,775.9 tok/s (107.2 ms) | **4,817.1 tok/s** (106.3 ms) | **6.90x** | **8.6%** of 335 TOPS (28.70 TOPS) |
| Prefill `2048` tokens | 2,013.0 tok/s (1017.4 ms) | 7,065.5 tok/s (289.9 ms) | 7,027.1 tok/s (291.4 ms) | **7,081.0 tok/s** (289.2 ms) | **3.52x** | **12.6%** of 335 TOPS (42.19 TOPS) |
| Single `lm_head` (`fq6`, 381.4 MB) | 0.736 ms (518.2 GB/s) | 0.733 ms (520.3 GB/s) | 0.731 ms (521.8 GB/s) | **0.731 ms** (**521.8 GB/s**) | 1.01x | **94.7%** of 551 GB/s |

## End-to-End Logit KL vs Exact `A16` FitQ 2.0 Reference (Stage D v3)

| Path & setting | Tokens | Median KL | Mean KL | Max KL | Top-1 match | Top-5 overlap | Logit rel err |
|---|---:|---:|---:|---:|---:|---:|---:|
| Decode (`A16_MIN_BITS=5`, `fq6` 16-bit) | 32 | **0.00424** | 0.01269 | 0.0441 | 90.62% | 91.88% | **-20.40 dB** |
| Decode (`A16_MIN_BITS=4`, `fq6`+`fq4p5` 16-bit) | 32 | 0.00567 | **0.01096** | **0.0378** | **93.75%** | **94.38%** | -19.84 dB |
| Prefill (`128` tok, `fitq2_igemm_tiled` + `fitq2_moe_prefill`) | 128 | 0.00903 | 0.01664 | 0.0828 | **92.97%** | 92.97% | -20.42 dB |

## Per-Token Decode Component Breakdown (Stage C -> Stage D v3, GPU Events)

| Component | Stage C (ms/tok) | Stage D v1 (ms/tok) | Stage D v2 (ms/tok) | Stage D v3 (ms/tok) | Speedup vs C |
|---|---:|---:|---:|---:|---:|
| `BlockSparseMLP` (40 layers, routed + shared) | 18.651 | 4.661 | 4.644 | **3.991** | **4.67x** |
| `GatedDeltaNet` (30 layers) | 4.736 | 4.396 | 3.535 | **3.566** | **1.33x** |
| `Attention` (10 QSA layers) | 4.581 | 3.695 | 1.361 | **1.431** | **3.20x** |
| `lm_head` (`248320x2048 fq6`) | 0.736 | 0.733 | 0.731 | **0.731** | 1.01x |
| `PLELayer` (NVMe-streamed FP8 n-gram lookup) | 0.444 | 0.351 | 0.340 | **0.347** | 1.28x |
| `GatedResidual` (final mixer) + `ExpandStreams` + `Embedding` | 0.066 | 0.063 | 0.061 | **0.060** | 1.10x |

Note: the remaining ~2.2 ms between the module-event sum (`10.13 ms`) and total wall clock (`12.29 ms`) is the 80 per-site `TransformerBlock.attn_hc` / `mlp_hc` `ext.gr_mix` calls (measured separately in the per-op profiler).

## Structural ISA Gate (Stage D v3, `gfx1201`)

All 14 compiled FitQ 2.0 matrix kernels pass `python3 scripts/check_int8_wmma.py exllamav3_ext.*.so --pattern "fitq2_.*(gemv|igemm|wmma)" --require-wmma-iu8 --forbid-spills`:
- `fitq2_igemm_kernel`: 32 `wmma_iu8`, 0 `wmma_f16`, 0 spills
- `fitq2_gemv_kernel<1..4>`: 256 / 32 / 48 / 64 `wmma_iu8`, 0 `wmma_f16`, 0 spills
- `fitq2_moe_decode_wmma_kernel<DualProj, OutHalf>` (3 variants): 16 `wmma_iu8` each, 0 `wmma_f16`, 0 spills
- `fitq2_moe_grouped_wmma_kernel<DualProj, IndirectIn, OutHalf, AllowSplit>` (6 variants): 64 (`AllowSplit=true`) / 32 (`AllowSplit=false`) `wmma_iu8`, 0 `wmma_f16`, 0 spills

## Stage E: DFlash2 Speculative Verify & Batched Decode (`fitq2/stage-e-dflash2`, PR #5)

Stage E targeted the two remaining gaps keeping Qwen4-35B-A3B below `300+ tok/s` single-stream and limiting batched scaling: ungrouped token-major MoE verify loops across 256 experts (`M=2..16`), missing `LinearFITQ2.reconstruct_columns` for `SparseHead`, and slow non-FitQ2 Qwen4 verify ops (`GatedResidual`, skinny-M FP16/FP32 draft and `PLELayer` GEMMs, `GatedDeltaNet` conv/view copies, and `PLELayer` history replay).

- **Structural ISA gate (`check_int8_wmma.py`):** `17/17` compiled FitQ 2.0 matrix kernels emit native `v_wmma_i32_16x16x16_iu8`, `0` `wmma_f16`, `0` VGPR spills (`fitq2_moe_verify_wmma_kernel`: `72` `wmma_iu8`, `0` spills); `6/6` new `gr_*wmma_rocm` and `hgemm_skinny_wmma` kernels emit native `wmma_f16`, `0` spills.
- **Test & accuracy gate:** `365/365` tests passed (`54/54` CPU `nogpu`, `27/27` GPU `test_fitq2_decode.py`, `284/284` GPU `test_fitq2_wmma.py`). Zero `a16` fallbacks across `10,326,200` runtime dispatches (`EXL3_FITQ2_STRICT_INT8=1`). Verify (`seqlen=8`, 32 tok) KL vs exact `A16` is **`0.00014` median** (`0.00063` mean, `0.00608` max) with **`100.00%` top-1 agreement**.
- **Hardware floor analysis (`seqlen=8` verify on ECC-on R9700, `551 GB/s` roof):** Active streamed bytes per verify step total `4.342 GB` (`2.224 GB` MoE across ~34.4 unique routed + 1 shared expert/layer, `0.653 GB` GatedResidual, `0.822 GB` GDN, `0.220 GB` Attention, `0.381 GB` `lm_head`, `0.042 GB` PLE + `0.32 ms` NVMe) = `7.88 ms` VRAM floor + `~2.24 ms` dependent launch floor (~700 launches) + `~1.5 ms` GDN scan/FlashAttn/PLE/Python = `~12.1 ms` verify floor + `~1.9 ms` DFlash2 draft floor = `~14.0 ms/rd` hard floor. Stage E achieves `19.48 ms/rd` (`~72%` of hard full-stack floor, `223 GB/s` end-to-end effective bandwidth across `verify8`, `40.5%` of raw `551 GB/s` VRAM roof).

### Stage E DFlash2 Single-Stream Results (`19.48 GiB` VRAM, `10.00 GiB` free, 512 gen tok)

| Prompt suite | Static `7/15` decode tok/s (wall) | Static tok/rd | Static ms/rd | Static accept | Dynamic draft tok/s (ms/rd) |
|---|---:|---:|---:|---:|---:|
| `copy_edit_nothink` | **353.18 tok/s** (329.14) | 7.42 | 20.97 | 72.5% | **358.59 tok/s** (20.65) |
| `code_nothink` | **240.64 tok/s** (230.36) | 4.70 | 19.48 | 52.8% | 151.92 tok/s (30.03) |
| `code_think` (`<think>\n`) | **183.08 tok/s** (177.18) | 3.66 | 19.94 | 38.0% | **195.81 tok/s** (19.05) |
| `reasoning_think` (`<think>\n`) | **150.57 tok/s** (146.97) | 3.03 | 20.08 | 29.0% | 140.50 tok/s (21.15) |
| Base decode (no draft, 128 tok) | **82.10-83.32 tok/s** | 1.00 | 12.00-12.18 | — | — |

Static `num_draft_tokens=7, hybrid_draft_tokens=15` is recommended over `--dynamic-draft` because dynamic drafting adds per-round host syncs and variable `seqlen` stalls that regress `code_nothink` (`151.92` vs `240.64 tok/s`) and `reasoning_think` (`140.50` vs `150.57 tok/s`).

### Stage D -> Stage E Batched Decode Scaling (`EXL3_FITQ2_A16_MIN_BITS=5`)

| Batch size | Stage D agg tok/s | Stage E (static run) | Stage E (dynamic run) | Speedup vs Stage D |
|---|---:|---:|---:|---:|
| `bsz=4` | 233.3 tok/s (58.3/user) | **296.0 tok/s** (13.52 ms, 73.99/user) | **307.4 tok/s** (13.01 ms, 76.85/user) | **1.27-1.32x** |
| `bsz=8` | 341.8 tok/s (42.7/user) | **519.9 tok/s** (15.39 ms, 64.99/user) | **535.8 tok/s** (14.93 ms, 66.98/user) | **1.52-1.57x** |
| `bsz=16` | 371.2 tok/s (23.2/user) | **919.9 tok/s** (17.39 ms, 57.50/user) | **934.8 tok/s** (17.12 ms, 58.42/user) | **2.48-2.52x** |

### Cross-Engine R9700 Qwen4-35B-A3B Leaderboard (ECC-on, 551 GB/s roof)

| Engine & quantization | VRAM | `copy_edit` | `code_nothink` | `code_think` | `reasoning` | `prefill 2048` | `bsz=16` batched |
|---|---:|---:|---:|---:|---:|---:|---:|
| **FitQ 2.0 4bpw + DFlash2 (ours, Stage E)** | **19.48 GiB** | **353.2 tok/s** | **240.6 tok/s** | **183.1 tok/s** | **150.6 tok/s** | **7,081 tok/s** | **919.9 tok/s** |
| RedShift 6bpw Turbo + DFlash2 | 28.2 GiB | — | 224.2 tok/s | 173.0 tok/s | 140.9 tok/s | 4,053 tok/s | — |
| Patched `llama.cpp` Vulkan `UD-Q3_K_XL` + DFlash2 | 19.0-24.3 GiB | — | 197.0 tok/s | 145.2 tok/s | — | 2,726-2,972 tok/s | — |
| `EXL3-HIP` 3bpw C++20 + MTP | 14.8 GiB | — | 175.9 tok/s | 164.1 tok/s | 139.3 tok/s | — | — |

## Stage F: ECC-Off (`628.7 GB/s`), Single-Launch `GatedResidual`, Fused `GatedDeltaNet`, & Safe Draft HIP Graph (`fitq2/stage-f-perf`, PR #6)

After disabling ECC (`amdgpu.ras_enable=0`), the R9700 exposed **`31.86 GiB`** usable VRAM (+2.00 GiB, `12.00 GiB` free with Qwen4 + DFlash2) and measured **`628.7 GB/s`** pure streaming VRAM read (`1 GiB` float32 reduction, **98.2%** of the 640 GB/s paper spec, +14.1% over ECC-on `551 GB/s`). Single `lm_head` (`248320x2048 fq6`, `381.4 MB`) reached **`0.645–0.649 ms` = `588–591 GB/s`** (**93.5–94.0%** of the ECC-off roof).

Stage F combines the Opus 5.6-audited Step 2 generator/draft/PLE wins with Step 3 kernel fusion:
- **Single-launch fused `GatedResidual`** (`gr_wmma_rdna.cuh`, `hc_mix.cu`): `243 -> 81` launches/step (`gr_mix` `3.21 -> 2.29 ms` at `seqlen=1`, `-28.4%`; `3.06 -> 2.72 ms` at `seqlen=8`, `-11.0%`), 0 spills.
- **Two-kernel fused `GatedDeltaNet`** (`gdn.cu`, `gated_delta_net.py`): `270 -> 180` launches/step supporting both `silu` and Qwen4's `sigmoid` gate (`GDN` `3.13 -> 2.76 ms` at `seqlen=1`, `-11.5%`; `3.63 -> 3.30 ms` at `seqlen=8`, `-8.7%`), 0 spills.
- **Safe 5-layer DFlash2 draft HIP graph (`hip_graph.py`, `EXL3_ROCM_DRAFT_GRAPH=1`) + batched greedy readback + event-overlapped tap projection (`generator.py`) + `MoeScratch` epoch (`fitq2_wmma_rocm.cu`) + batched `PLELayer` + `EXL3_HOST_MEM_RESERVE_MB=4096` (`row_table.py`):** Shaves another `~0.46 ms/rd` on every DFlash2 suite, passing `128/128` bit-exact greedy parity (`exact_match=True`, `first_diff=None`) and `96/96` exact parity at `2,990` tokens (`>2,051` QSA threshold, `1 capture, 23 hits, 0 declines, 0 fallbacks`).
- **Verification gates:** `628/628` unit + GPU parity tests passed in `13.24s`; `17/17` FitQ2 Int8 WMMA kernels + `4/4` fused `GatedResidual` kernels + all fused `GatedDeltaNet` kernels pass zero-spill ISA gates; `0` A16 fallbacks across `10,299,857` runtime dispatches; decode KL vs exact `A16` is `0.00673` median (`A16_MIN_BITS=5`) / `0.00653` median (`93.75%` top-1, max KL `0.0470` at `A16_MIN_BITS=4`).

| Workload (Qwen4-35B-A3B-FITQ2-4bpw) | Stage E (ECC-on `551 GB/s`) | Stage E (ECC-off `628.7 GB/s`) | Stage F (ECC-off + Fusion + Draft Graph) |
|---|---:|---:|---:|
| Base decode `A16_MIN_BITS=5` (no draft) | 81.37 tok/s (12.29 ms) | 86.45 tok/s (11.57 ms) | **98.41 tok/s** (10.16 ms) |
| Base decode `A16_MIN_BITS=4` (no draft) | 80.08 tok/s (12.49 ms) | 88.02 tok/s (11.36 ms) | **101.25 tok/s** (9.88 ms) |
| DFlash2 `copy_edit_nothink` (`7/15`) | 353.18 tok/s (20.97 ms/rd) | 356.66 tok/s (20.76 ms/rd) | **396.37 tok/s** (19.24 ms/rd) |
| DFlash2 `code_nothink` (`7/15`) | 240.64 tok/s (19.48 ms/rd) | 254.30 tok/s (18.61 ms/rd) | **261.74 tok/s** (17.75 ms/rd) |
| DFlash2 `code_think` (`<think>\n`, `7/15`) | 183.08 tok/s (19.94 ms/rd) | 225.51 tok/s (18.73 ms/rd) | **211.60 tok/s** (**17.76 ms/rd**) |
| DFlash2 `reasoning_think` (`<think>\n`, `7/15`) | 150.57 tok/s (20.08 ms/rd) | 172.51 tok/s (18.63 ms/rd) | **162.23 tok/s** (**18.00 ms/rd**) |
| Batched decode `bsz=4` | 296.0 tok/s (74.0/user) | 322.7 tok/s (80.7/user) | **348.3 tok/s** (87.1/user) |
| Batched decode `bsz=8` | 519.9 tok/s (65.0/user) | 570.0 tok/s (71.3/user) | **625.6 tok/s** (78.2/user) |
| Batched decode `bsz=16` | 919.9 tok/s (57.5/user) | 1,017.9 tok/s (63.6/user) | **1,104.2 tok/s** (69.0/user) |
| Prefill `2048` tokens | 7,081.0 tok/s (289.2 ms) | 7,847.5 tok/s (261.0 ms) | **7,829.9 tok/s** (261.6 ms) |
| Single `lm_head` (`381.4 MB fq6`) | 0.731 ms (521.8 GB/s) | 0.649 ms (587.7 GB/s) | **0.645–0.649 ms** (**588–591 GB/s**) |

### Verified LocalMaxxing Suite (`lmx v0.1.69`, 1,536 Output Tokens, `temp=0`, 32K Context)

Measured via [`scripts/lmx_exl3_server.py`](../scripts/lmx_exl3_server.py) and [`scripts/run_localmaxxing_stage_f.py`](../scripts/run_localmaxxing_stage_f.py) (`batchSize=1`, `concurrency=1`, `warmup=1`, `iterations=3`, `num_draft_tokens=7`, `sparse_draft_head=8192`, `EXL3_FITQ2_STRICT_INT8=1`, `EXL3_FITQ2_A16_MIN_BITS=5`, `EXL3_ROCM_DRAFT_GRAPH=1`). Zero A16 fallbacks across `46,151,606` Int8 dispatches and `4,916` `DraftHipGraphCache` hits (`1` capture, `0` declines/fallbacks/invalidations).

| Canonical Prompt | Thinking | Output tok/s (p50) | Prefill tok/s | TTFT (ms) | Accept Rate | Tok/Round | Peak VRAM | Verified Submission ID |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `code-v1` | on | **213.7** | 2,255.1 | 104.4 | 42.5% (1,149/2,707) | 3.969 | 22.72 GB | `cmy0rwbx200d9mj01p18klz72` |
| `reasoning-v1` | on | **183.9** | 1,796.1 | 168.7 | 35.8% (1,098/3,064) | 3.507 | 22.72 GB | `cmy0rwc7100dcmj01gqrvkmor` |
| `code-v1` | off | **225.5** | 2,316.7 | 104.9 | 46.5% (1,175/2,529) | 4.255 | 22.72 GB | `cmy0rwcgx00dfmj01n8pw2hrt` |

## Key Bug Found & Fixed During Stage C Qualification

- **Qwen4 FP8 PLE `weight_scale` bug in `NGramEmbedding`:** Official Qwen4-35B-A3B stores its 128 PLE shards in `F8_E4M3` accompanied by scalar `ngram_embedding.weight_scale = 0.0051` (`BF16 [1]`). Upstream `NGramEmbedding` only looked for per-row `*.scale` tables and ignored scalar `weight_scale`, inflating `PLELayer` outputs by `196x` (`max = 158.3`) and corrupting generation on both `a16` and `int8`. Wiring `weight_scale` into `NGramEmbedding` restored full coherence and dropped decode KL from `0.244` to `0.00424`.
