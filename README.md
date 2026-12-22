# R9700 FitQ2

We're adding native **FitQ 2.0** inference to ExLlamaV3 for the AMD Radeon AI PRO R9700. The goal is to run compressed language models efficiently by multiplying directly from packed weights with the GPU's Int8 matrix instructions.

The decoder has passed reference tests on CPU and the R9700. We're integrating the fast GPU kernels and will measure end-to-end speed and output quality on Qwen4 and Muse-Glimmer. See the [decoder pull request](https://github.com/jraw95/exllamav3/pull/1) and the [implementation plan](docs/phase1-audit-and-plan.md) for details.

## To-do list

- [x] ~~Audit the FitQ 2.0 format and map integration into ExLlamaV3.~~
- [x] ~~Implement the bit-exact decoder and manifest reader.~~ All 81 CPU and R9700 tests passed in [ExLlamaV3 PR #1](https://github.com/jraw95/exllamav3/pull/1).
- [x] ~~Measure the R9700's memory bandwidth and Int8 throughput, and build a check for native Int8 instructions and register spills.~~ [Measurements and tooling](https://github.com/jraw95/r9700-fitq2/pull/1).
- [x] ~~Run the initial packed Int8 kernel tests and benchmarks on the R9700.~~ All five compiled kernels passed the instruction and spill checks.
- [ ] Finish integrating the packed Int8 decode and prefill kernels into ExLlamaV3 and independently verify the final build.
- [ ] Load Qwen4 and Muse-Glimmer FitQ 2.0 checkpoints and measure end-to-end speed and output quality against the FP16 reference.
- [ ] Optionally port the encoder to ROCm Wave32 so the R9700 can quantize models such as NemoChonk.
