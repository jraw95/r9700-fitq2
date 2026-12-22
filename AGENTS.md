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
- **Primary target runtime (fastest path to NemoChonk + general models):** `turboderp-org/exllamav3` (`dev` branch, forked to `jraw95/exllamav3`; dev clone in `/home/jrmint/.local/src/exllamav3-fitq2`).
- **Secondary target / RDNA4 Int8 WMMA kernel reference:** `GGZ14/saber-engine` (`crates/saber-kernels/hip/`, `crates/saber-mem/src/fitq.rs`, `docs/FITQ-PROFILE.md`).
- **Test FitQ 2.0 checkpoints on Hugging Face:** `wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-{4bpw,3bpw,K3.5,1.5bpw,K1.25,0.75bpw,K0.5}`, `wrldsuksgo2mars/Muse-Glimmer-1.5-30B-FITQ2-K6`.

## R9700 Int8 WMMA Optimization Contract
- **Compute vs bandwidth roofline (measured on this R9700):** Real card roofs are **551 GB/s** VRAM read (paper 640 GB/s), **1,760 GB/s** 64 MB LLC read, **335 Int8 TOPS** (`v_wmma_i32_16x16x16_iu8`, paper 383 TOPS), **180 FP16 TFLOPS** (paper 191 TFLOPS), 3.2 µs minimum dependent launch, and quarter-rate `v_mul_lo_u32`. Always report achieved % against these real roofs (551 GB/s / 335 Int8 TOPS).
- **Direct packed WMMA & activation precision:** Use `v_wmma_i32_16x16x16_iu8(a_signed=false, W_u8, b_signed=true, X_i8, acc, false)` for all FitQ 2.0 compute/LDS-bound paths (prefill, batched verify, D-Flash 2 verify, MoE prefill) and register-direct `Lane<I>` decode -> WMMA for decode (`1..64` rows, zero global FP16 materialization). Use split-byte 16-bit activations (`wmma_iu8` signed hi + unsigned lo) for `fq5`/`fq5p5`/`fq6`/`plain8` decode (`-86..-91 dB` at `+0.4–1.8%` time on `fq6`), per-128-block 8-bit activations for `fq3p5` and below, byte-capped `<= 32 MB` prefill slabs (to stay inside the 64 MB LLC), and 2048/4096/6144-wave launch padding.
- **Structural ISA gate:** After compiling any `gfx1201` FitQ 2.0 GEMM/GEMV/MoE kernel, run `python3 scripts/check_int8_wmma.py <binary.so> --pattern "fitq2_.*(gemv|igemm|wmma)" --require-wmma-iu8 --forbid-spills` to verify `v_wmma_i32_16x16x16_iu8` (or `v_dot4_i32_i8`) emission and zero VGPR scratch spills.
- **No silent FP16 fallback:** Keep exact `A16` (FP16 reconstruct) strictly as an explicit verification/KL reference path; never inherit EXL3's `K<=5`/`mul1` prefill gate; run benchmarks and CI with `EXL3_FITQ2_STRICT_INT8=1` and report achieved % of measured roofs (335 Int8 TOPS / 551 GB/s) alongside KL vs `A16`.
