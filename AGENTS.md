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
- **Primary target runtime (fastest path to NemoChonk + general models):** `Scorpoon/exllamav3` (`rocm-own` branch, already built cleanly on this host's ROCm SDK in `/home/jrmint/.local/opt/exllamav3-nemochonk` as a reference — clone a separate fork/workspace for FitQ 2.0 development).
- **Secondary target / RDNA4 Int8 WMMA kernel reference:** `GGZ14/saber-engine` (`crates/saber-kernels/hip/`, `crates/saber-mem/src/fitq.rs`, `docs/FITQ-PROFILE.md`).
- **Test FitQ 2.0 checkpoints on Hugging Face:** `wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-{4bpw,3bpw,K3.5,1.5bpw,K1.25,0.75bpw,K0.5}`, `wrldsuksgo2mars/Muse-Glimmer-1.5-30B-FITQ2-K6`.
