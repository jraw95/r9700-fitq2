# R9700 FitQ 2.0 Handover

Updated: 2026-12-23 23:05 CET

## Completed Stages
- **Stage A–E:** Merged into `jraw95/exllamav3` (`fitq2/stage-c-qwen4` `59e1b7a0`, PRs #1–#5) and `jraw95/r9700-fitq2` (`main` `6de9d54`, PRs #1–#3).
- **Stage F (ECC-off `628.7 GB/s`, single-launch fused `GatedResidual`, two-kernel fused `GatedDeltaNet` with `silu`+`sigmoid`, safe 5-layer `DraftHipGraphCache`, batched greedy readback, overlapped DFlash2 tap projection, `MoeScratch` epoch, batched `PLELayer`):** Open unmerged PR #6 (`https://github.com/jraw95/exllamav3/pull/6`, branch `fitq2/stage-f-perf`, base `fitq2/stage-c-qwen4`, head `3bd216cc`).
  - **Verification:** `628/628` unit + GPU parity tests pass (`13.24s`); `17/17` FitQ2 Int8 WMMA + `4/4` fused `GatedResidual` + all fused `GatedDeltaNet` kernels emit zero spills; `0` A16 fallbacks across `10,299,857` dispatches; `128/128` bit-exact greedy parity (`exact_match=True`); `96/96` exact parity at `2,990` tokens (`>2,051` QSA threshold, `1 capture, 23 hits, 0 declines, 0 fallbacks`).
  - **ECC-off R9700 hardware (`amdgpu.ras_enable=0`):** `31.86 GiB` VRAM (`12.00 GiB` free w/ Qwen4 + DFlash2), **`628.7 GB/s`** measured pure read (`98.2%` of 640 GB/s paper spec), `lm_head` at **`588–591 GB/s`** (`93.5–94.0%` of roof).
  - **Stage F R9700 Results (`Qwen4-35B-A3B-FITQ2-4bpw` + `incoai/Qwen4-35B-A3B-DFlash2`, `num_draft=7, hybrid=15, sparse_head=8192`, `EXL3_ROCM_DRAFT_GRAPH=1`):**
    - Base decode (no draft): **`101.25 tok/s`** (`A16_MIN_BITS=4`, `9.88 ms/tok`) / **`98.41 tok/s`** (`A16_MIN_BITS=5`, `10.16 ms/tok`).
    - DFlash2: **`396.37 tok/s`** `copy_edit` (`19.24 ms/rd`), **`261.74 tok/s`** `code_nothink` (`17.75 ms/rd`), **`211.60 tok/s`** `code_think` (`17.76 ms/rd`), **`162.23 tok/s`** `reasoning_think` (`18.00 ms/rd`).
    - Batched decode: **`348.3`** (`bsz=4`), **`625.6`** (`bsz=8`), **`1,104.2 agg tok/s`** (`bsz=16`, `69.0/user`, `2.97x` Stage D).
    - Prefill (`2048` tok): **`7,829.9 tok/s`** (`46.66 TOPS`).
  - Docs PR #4 on `jraw95/r9700-fitq2` (`docs/stage-f-ecc-off-benchmarks`) updates `docs/qwen4-fitq2-benchmarks.md`, `README.md`, `HANDOVER.md`, and adds `docs/step2-hip-graph-and-ple-plan.md`.

## Next Optional Steps
- Quantize the 5-layer FP16 DFlash2 drafter (790 MB -> ~200–400 MB) to cut draft pass time from `~1.7 ms` to `~0.8 ms`.
- Consolidate the `fitq2/stage-*` PR stack onto `jraw95/exllamav3` `dev`.
- Expand benchmarks to dense `Muse-Glimmer-1.5-30B-FITQ2-K6` and lower-bitrate Qwen4 (`3bpw`, `K3.5`), or port the FitQ 2.0 encoder to ROCm Wave32.
