# R9700 FitQ 2.0 Handover

Updated: 2026-12-22 23:57 CET

## Completed Stages
- **Stage A (decoder + manifest + golden vectors):** merged into `jraw95/exllamav3` `dev` (`dda7d524`).
- **Stage B (gfx1201 Int8 WMMA kernels + `LinearFITQ2`):** merged into `jraw95/exllamav3` `fitq2/stage-a-decoder` (`04eeb410`). 5/5 matrix kernels emit native `v_wmma_i32_16x16x16_iu8`, 0 VGPR spills.
- **Stage C (ExLlamaV3 end-to-end FitQ 2.0 loader, fused MoE/mixer dispatch, Qwen4-35B-A3B-FITQ2-4bpw qualification):** complete on `fitq2/stage-c-qwen4`.
  - Real R9700 results (`wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-4bpw`, 18.52 GiB VRAM allocated, 10.49 GiB free, 100% strict Int8 WMMA with 0 A16 fallbacks):
    - Decode `bsz=1`: **32.62 tok/s** (`30.65 ms/tok`, `A16_MIN_BITS=4`, 66.8 GB/s = 12.1% of 551 GB/s roof); `lm_head` alone runs at **518.2 GB/s (94.0% of 551 GB/s roof)**.
    - Prefill: **697.9 tok/s** (`512` tok), **2,013.0 tok/s** (`2048` tok, 11.99 TOPS = 3.6% of 335 TOPS roof).
    - End-to-end KL vs exact `A16`: decode median `0.00476` / mean `0.00894` (`90.62%` top-1 match at `A16_MIN_BITS=4`), prefill median `0.00799` (`92.19%` top-1 match).
  - Full report: `/home/jrmint/.t3/projects/r9700-fitq2/docs/qwen4-fitq2-benchmarks.md`.

## Next Stage (Stage D — Performance)
- Implement zero-sync C++ routed FitQ 2.0 MoE decode (`selected_experts` indexed on GPU, fusing `gate+up -> silu_mul -> rot_quant -> routed down -> weighted sum`) and batched MoE prefill to remove `BlockSparseMLP`'s `18.65 ms/tok` Python/sync bottleneck (target `100+ tok/s` decode and `10k+ tok/s` prefill on Qwen4-35B-A3B).
- Optional: Wave32 FitQ 2.0 encoder port for NemoChonk-Nano-95B.
