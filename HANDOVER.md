# R9700 FitQ 2.0 Handover

Updated: 2026-12-23 01:48 CET

## Completed Stages
- **Stage A (decoder + manifest + golden vectors):** merged into `jraw95/exllamav3` `dev` (`dda7d524`, PR #1).
- **Stage B (gfx1201 Int8 WMMA kernels + `LinearFITQ2`):** merged into `jraw95/exllamav3` `fitq2/stage-a-decoder` (`04eeb410`, PR #2).
- **Stage C (ExLlamaV3 end-to-end FitQ 2.0 loader, Qwen4 FP8 PLE `weight_scale` fix, qualification):** merged into `jraw95/exllamav3` `fitq2/stage-a-decoder` (`d4e93111`, PR #3).
- **Stage D (R9700 MoE + dense/GDN/QSA decode & prefill optimization):** merged into `jraw95/exllamav3` `fitq2/stage-c-qwen4` (`f0ea4e8b`, PR #4).
- **Stage E (DFlash2 speculative verify, expert-grouped verify WMMA, `gfx12` GatedResidual/skinny-M WMMA, zero-copy GDN verify, `PLELayer` `save_history` fast path):** open unmerged PR #5 (`https://github.com/jraw95/exllamav3/pull/5`, branch `fitq2/stage-e-dflash2`, base `fitq2/stage-c-qwen4`, head `a4de11f0`).
  - **17/17 FitQ 2.0 matrix kernels** pass `check_int8_wmma.py --pattern "fitq2_.*(gemv|igemm|wmma)" --require-wmma-iu8 --forbid-spills` (0 `wmma_f16`, 0 VGPR spills; `fitq2_moe_verify_wmma_kernel`: 72 `wmma_iu8`, 0 spills); **6/6 new `gr_*wmma_rocm` & `hgemm_skinny_wmma` kernels** emit native `wmma_f16`, 0 spills.
  - **365/365 tests passed** (`54/54` CPU `nogpu`, `27/27` GPU `test_fitq2_decode.py`, `284/284` GPU `test_fitq2_wmma.py`).
  - **Verify KL vs exact `A16` (`seqlen=8`, 32 tok):** median `0.00014`, mean `0.00063`, max `0.00608`, **`100.00%` top-1 agreement** (`0` A16 fallbacks across `10,326,200` runtime dispatches under `EXL3_FITQ2_STRICT_INT8=1`).
  - **Real R9700 results (`wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-4bpw` + `incoai/Qwen4-35B-A3B-DFlash2`, `19.48 GiB` VRAM, `10.00 GiB` free, ECC-on `551 GB/s` roof, static `num_draft=7, hybrid=15, sparse_head=8192`):**
    - `copy_edit_nothink`: **353.18 tok/s** (`7.42 tok/rd`, `20.97 ms/rd`, `72.5%` accept; `358.59 tok/s` with `--dynamic-draft`).
    - `code_nothink`: **240.64 tok/s** (`4.70 tok/rd`, `19.48 ms/rd`, `52.8%` accept — beats RedShift 6bpw `224.2`, Vulkan GGUF `197.0`, EXL3-HIP 3bpw `175.9`).
    - `code_think` (`<think>\n`): **183.08 tok/s** (`3.66 tok/rd`, `19.94 ms/rd`, `38.0%` accept; `195.81 tok/s` with `--dynamic-draft` — beats RedShift `173.0`, EXL3-HIP `164.1`, Vulkan `145.2`).
    - `reasoning_think` (`<think>\n`): **150.57 tok/s** (`3.03 tok/rd`, `20.08 ms/rd`, `29.0%` accept — beats RedShift `140.9`, EXL3-HIP `139.3`).
    - Base decode (no draft, 128 tok): **82.10–83.32 tok/s**.
    - Batched decode (`bsz=4 / 8 / 16`): **296.0–307.4** (`74.0–76.9/user`), **519.9–535.8** (`65.0–67.0/user`), and **919.9–934.8 agg tok/s** (`57.5–58.4/user`, `2.48–2.52x` over Stage D).
    - Prefill (`2048` tok): **7,081.0 tok/s** (`1.75x` RedShift `4,053`, `2.38–2.60x` Vulkan `2,726–2,972`).
  - Full report: `/home/jrmint/.t3/projects/r9700-fitq2/docs/qwen4-fitq2-benchmarks.md` (PR #2 on `jraw95/r9700-fitq2`, branch `docs/stage-e-dflash2-benchmarks`).

## Next Optional Steps
- Cold dock power cycle with `amdgpu.ras_enable=0` (~10% extra VRAM bandwidth: ~`610 GB/s` vs `551 GB/s`, lifting `copy_edit` to ~`385+ tok/s` and `code_nothink` to ~`265+ tok/s`).
- Wave32 ROCm port of the FitQ 2.0 encoder for quantizing NemoChonk-Nano-95B directly on the R9700, or testing `Muse-Glimmer-1.5-30B-FITQ2-K6` dense checkpoint.
