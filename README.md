# R9700 FitQ2

We're adding native **FitQ 2.0** inference to ExLlamaV3 for the AMD Radeon AI PRO R9700. The goal is to run compressed language models efficiently by multiplying directly from packed weights with the GPU's Int8 matrix instructions.

The decoder has passed reference tests on CPU and the R9700. We're integrating the fast GPU kernels and will measure end-to-end speed and output quality on Qwen4 and Muse-Glimmer. See the [decoder pull request](https://github.com/jraw95/exllamav3/pull/1) and the [implementation plan](docs/phase1-audit-and-plan.md) for details.

## Goals
1. Implement bit-exact FitQ 2.0 decoding (`safetensors` + `fitq_manifest.json`, row-major tiles `p = 16*n + k`, planar coarse/fine streams for `fq0p5`..`fq6` + `plain8`, Sylvester Hadamard input/output rotations `>=128`) verified against `tpurtell/GPTQModel`'s golden test vectors.
2. Build fast `gfx1201` HIP/ROCm unpack + **direct packed Int8 WMMA** (`383` Int8 TOPS vs `191` FP16 TFLOPS) kernels with the Hadamard-rotated `A8` activation path (and exact `A16` fallback for verification).
3. Integrate into the official [ExLlamaV3 development branch](https://github.com/turboderp-org/exllamav3/tree/dev) and benchmark real FitQ 2.0 checkpoints on the R9700.
4. Optionally port `tpurtell/GPTQModel`'s FitQ 2.0 CUDA encoders (`fitq2_v4/v8/v16/lowbit.cu`) to ROCm Wave32 so we can quantize models (including NemoChonk-Nano-95B-A7B) directly on the R9700.
