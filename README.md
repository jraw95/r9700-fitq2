# R9700 FitQ2

Native **FitQ 2.0 (`FITQ2`)** inference and kernel engineering for AMD RDNA 4 (`gfx1201`, Radeon AI PRO R9700 32 GB).

## Goals
1. Implement bit-exact FitQ 2.0 decoding (`safetensors` + `fitq_manifest.json`, row-major tiles `p = 16*n + k`, planar coarse/fine streams for `fq0p5`..`fq6` + `plain8`, Sylvester Hadamard input/output rotations `>=128`) verified against `tpurtell/GPTQModel`'s golden test vectors.
2. Build fast `gfx1201` HIP/ROCm unpack + **direct packed Int8 WMMA** (`383` Int8 TOPS vs `191` FP16 TFLOPS) kernels with the Hadamard-rotated `A8` activation path (and exact `A16` fallback for verification).
3. Integrate into an R9700 runtime — starting with either `ExLlamaV3` (`turboderp-org/exllamav3` `dev`, which already supports NemoChonk-Nano-95B, Qwen4, Muse Glimmer, D-Flash 2, and MTP on ROCm) or `GGZ14/saber-engine` (which already has native `gfx1201` FitQ 1.0 + Int8 WMMA kernels for Qwen4 / Inkling 2).
4. Optionally port `tpurtell/GPTQModel`'s FitQ 2.0 CUDA encoders (`fitq2_v4/v8/v16/lowbit.cu`) to ROCm Wave32 so we can quantize models (including NemoChonk-Nano-95B-A7B) directly on the R9700.
