# R9700 FitQ 2.0 Handover

Updated: 2026-12-23 00:57 CET

## Completed Stages
- **Stage A (decoder + manifest + golden vectors):** merged into `jraw95/exllamav3` `dev` (`dda7d524`).
- **Stage B (gfx1201 Int8 WMMA kernels + `LinearFITQ2`):** merged into `jraw95/exllamav3` `fitq2/stage-a-decoder` (`04eeb410`).
- **Stage C (ExLlamaV3 end-to-end FitQ 2.0 loader, Qwen4 FP8 PLE `weight_scale` fix, qualification):** open PR #3 (`jraw95/exllamav3`, branch `fitq2/stage-c-qwen4`, head `e0350912`).
- **Stage D (R9700 MoE + dense/GDN/QSA decode & prefill optimization):** complete on `jraw95/exllamav3` branch `fitq2/stage-d-perf` (PR #4 stacked on `fitq2/stage-c-qwen4`).
  - **14/14 FitQ 2.0 matrix kernels** pass `check_int8_wmma.py --pattern "fitq2_.*(gemv|igemm|wmma)" --require-wmma-iu8 --forbid-spills` (0 `wmma_f16`, 0 VGPR spills); **327/327 GPU+CPU tests** and **56/56 CPU-only tests** pass.
  - **Real R9700 results (`wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-4bpw`, strict Int8 WMMA, 0 A16 fallbacks, `EXL3_GRAPHS=0`):**
    - Decode `bsz=1`: **81.37 tok/s** (`12.29 ms/tok`, `A16_MIN_BITS=5`, 2.54x over Stage C's 32.02 tok/s; 30.2% of 551 GB/s e2e / ~62% across FitQ2 projections alone; `lm_head` at 521.8 GB/s = 94.7% of roof). `A16_MIN_BITS=4` reaches **80.08 tok/s** (`12.49 ms/tok`) with **93.75% top-1 agreement** vs exact `A16`.
    - Batched decode (`A16_MIN_BITS=4`): **233.3 agg tok/s** (`bsz=4`), **341.8 agg tok/s** (`bsz=8`), **371.2 agg tok/s** (`bsz=16`).
    - Prefill: **4,817.1 tok/s** (`512` tok, 6.90x over Stage C), **7,081.0 tok/s** (`2048` tok, 3.52x over Stage C, 42.19 TOPS = 12.6% of 335 TOPS roof).
    - End-to-end KL vs exact `A16`: decode median `0.00424` (`90.62%` top-1 at `A16_MIN_BITS=5`) / `0.00567` (`93.75%` top-1, max KL `0.0378` at `A16_MIN_BITS=4`); prefill median `0.00903` (`92.97%` top-1).
    - HIP `CUDAGraph` probe across 41 pure-GPU modules hit `87.02 tok/s` (`11.49 ms/tok`) vs `83.24 tok/s` eager (`12.01 ms/tok`), proving eager host dispatch is only 0.52 ms/tok (4.3%) and remaining wall time is split 50/50 between upstream Qwen4 non-FitQ2 ops (~6.0 ms: `gr_mix`, `routing_std`, GDN conv/delta/norm, QSA/flash, `PLELayer`) and FitQ 2.0 projections (~6.0 ms).
  - Full report: `/home/jrmint/.t3/projects/r9700-fitq2/docs/qwen4-fitq2-benchmarks.md`.

## Next Optional Stage
- Wave32 ROCm port of the FitQ 2.0 encoder for quantizing NemoChonk-Nano-95B directly on the R9700, or testing `Muse-Glimmer-1.5-30B-FITQ2-K6` dense checkpoint.
