# R9700 FitQ 2.0 Implementation

Implement native **FitQ 2.0 (`FITQ2`)** inference (and optional ROCm Wave32 encoding) on AMD Radeon AI PRO R9700 (`gfx1201`, PCI `1002:7551` / `0000:03:00.0`, 29.86 GiB VRAM, 383 Int8 TOPS vs 191 FP16 TFLOPS) on `mint-k12` (30.1 GiB RAM, no swap).

## Hardware, locks & safety
- **GPU serialization:** Always acquire `/tmp/r9700-gpu-serial.lock` before using the R9700; require `<1 GiB` used VRAM before starting a GPU job and never kill another agent's running GPU job without asking.
- **Memory & cgroups:** `earlyoom` kills at `<=8%` (~2.4 GiB) free RAM. Run heavy GPU jobs under `MemoryMax=24G MemorySwapMax=0 TasksMax=512 CPUQuota=1600% OOMScoreAdjust=600` (builds `20G`/`1200%`); abort `<4 GiB` RAM or `<2 GiB` VRAM free.
- **HIP VMM trap on Linux 7.0:** Always set `EXL3_EXPANDABLE_SEGMENTS=0` (and `-DGGML_HIP_NO_VMM=ON` if building HIP/GGML) — `expandable_segments:True` crashes with an illegal instruction on this kernel. Keep `EXL3_GRAPHS=0` unless proven faster and stable.
- **Keep external clones/builds clean:** Put large repo clones/builds in `~/.local/src` or isolated opt prefixes under `/home/jrmint/.local/opt/`; do not overwrite `/home/jrmint/.local/opt/exllamav3-nemochonk` or `exllamav3-glimmer`.

## Key upstream references
- **FitQ 2.0 spec & reference encoder/decoder (`2.0-dev`):** `tpurtell/GPTQModel` (`docs/exl3-fitq-layout.md`, `gptqmodel/exllamav3/modules/quant/exl3_lib/fitq2.py`, `fitq.py`, `codebooks/fitq.py`, `tests/data/fitq/*.json` golden vectors).
- **FitQ 1.0 spec & ROCm Wave32 converter:** `Morrowmake/fitq` (`FORMAT.md`, `v1.0.4+` RDNA4 converter).
- **Primary target runtime (fastest path to NemoChonk + general models):** `Scorpoon/exllamav3` (`rocm-own` branch, forked to `jraw95/exllamav3`; local read-only reference in `/home/jrmint/.local/opt/exllamav3-nemochonk` — dev clone in `/home/jrmint/.local/src/exllamav3-fitq2`).
- **Secondary target / RDNA4 Int8 WMMA kernel reference:** `GGZ14/saber-engine` (`crates/saber-kernels/hip/`, `crates/saber-mem/src/fitq.rs`, `docs/FITQ-PROFILE.md`).
- **Test FitQ 2.0 checkpoints on Hugging Face:** `wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-{4bpw,3bpw,K3.5,1.5bpw,K1.25,0.75bpw,K0.5}`, `wrldsuksgo2mars/Muse-Glimmer-1.5-30B-FITQ2-K6`.

## R9700 Int8 WMMA Optimization Contract
- **Compute vs bandwidth roofline:** R9700 (`gfx1201`) executes `v_wmma_i32_16x16x16_iu8` at **383 Int8 TOPS** (2x FP16 WMMA's 191 TFLOPS) and halves staged operand traffic (1 B vs 2 B). Use `v_wmma_i32_16x16x16_iu8(a_signed=false, W_u8, b_signed=true, X_i8, acc, false)` for all FitQ 2.0 compute/LDS-bound paths (prefill, batched verify, D-Flash 2 verify, MoE prefill) with exact integer centre subtraction (`2*acc - c2*sa`) in the epilogue; for `M=1` bandwidth-bound decode, unpack straight from packed trellis streams into registers without materializing intermediate FP16 weights in global VRAM.
- **Structural ISA gate:** After compiling any `gfx1201` FitQ 2.0 GEMM/GEMV/MoE kernel, run `python3 scripts/check_int8_wmma.py <binary.so> --pattern fitq2 --require-wmma-iu8 --forbid-spills` to verify `v_wmma_i32_16x16x16_iu8` (or `v_dot4_i32_i8`) emission and zero VGPR scratch spills.
- **No silent FP16 fallback:** Keep exact `A16` (FP16 reconstruct) strictly as an explicit verification/KL reference path; run benchmarks and CI with `EXL3_FITQ2_STRICT_INT8=1` (once Stage B lands) and report achieved % of compute roof (383 Int8 TOPS) or weight bandwidth roof (~640 GB/s) alongside KL vs `A16`.
