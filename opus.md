# FitQ 2.0 on the R9700: bottlenecks and fixes

Date: 2026-12-22. Reviewed: `exllamav3-fitq2` branch `fitq2/stage-a-decoder` (`558f0492`), the Phase 1 plan, the ExLlamaV3 ROCm kernels FitQ2 will plug into, and the manifests and tensor headers of five published FitQ2 checkpoints.

The committed code is a bit-exact decoder and a manifest reader. Nothing multiplies with FitQ2 weights yet, so this covers three things: the decoder as committed, the runtime paths it will feed, and the parts of the plan that would be slow if built as written.

I prototyped the main fixes as standalone HIP kernels and timed them on this card. Every number is **measured** unless marked *estimate*. No full model has been run, so there are no end-to-end tok/s results here. Whole-step times cover the matrix work only: real shapes and codes, synthetic weights, and no attention, norms, recurrent state, routing or sampling.

## Summary, highest impact first

| # | Bottleneck | Before | Prototype | Output change |
|---|---|---|---|---|
| 1 | Qwen4 spends its time between launches, not on weights | 14.8 ms per step (`K1.25`), 15.7 ms (`4bpw`) | **4.1 ms** and **4.6 ms** in one launch | none (bit-identical to separate launches) |
| 2 | Qwen4 hyper-connections are uncompressed BF16 | 2.92 ms per token, 25–30% of bytes read | **0.76 ms** as rotated 8-bit | −39 to −43 dB weight noise, less than `fq6` |
| 3 | No way to multiply from packed weights | 3.13 ms just to unpack one 19968×6656 `fq6` matrix to FP16 | **0.19 ms** for the whole multiply, 95% of real bandwidth | none (1.7e-7 vs float64) |
| 4 | Decoder is one thread per weight | 70 Gweights/s, adds 60–74% to every prefill GEMM | **700+ Gweights/s**, adds 6–8% | none, byte-exact |
| 5 | Work is split by output block and matrix, not by bytes | 196 µs per MoE layer, 121 µs for 8320×8192 | **28 µs** and **102 µs** | none |
| 6 | Verify and batch passes are capped at 8 rows | 8 rows | **64 rows cost 15% more than 1** (`fq6`) | none |
| 7 | Launches that exactly fill the GPU stall for about 20 µs | 38.9 µs (8192×2048) | **27.0 µs** with one dummy group | none |
| 8 | Int8 prefill GEMM runs at 50–63% of peak | 159–196 TOPS | **192–249 TOPS** | see #9 |
| 9 | 8-bit activations are not near-lossless at `fq6` | −36 to −44 dB noise with one scale per row | **−86 to −91 dB** in decode for +0.4–4% time | large improvement |
| 10 | Muse-Glimmer `lm_head` is uncompressed BF16 | 2.69 GB, 12% of bytes per token | *estimate:* 1.0–1.35 GB | small, can be made exact |

"Before" in #1 is one tuned packed launch per matrix (11.8 and 12.8 ms) plus the existing BF16 hyper-connection kernel (2.9 ms). That kernel also does the norm and gating, so the comparison is slightly in my favour.

For Muse-Glimmer start with 3, 4 and 6. For Qwen4, 1 and 2 matter most. Number 7 is a few lines and also applies to existing kernels.

## Where the bytes go

Read per decoded token, from the published tensor headers. Experts count 8 of 256.

| | Muse-Glimmer `K6` | Qwen4 `4bpw` | Qwen4 `K1.25` | Qwen4 `K0.5` |
|---|---|---|---|---|
| Experts | | 507 MB | 161 MB | 67 MB |
| Linear attention, attention, shared expert | 3,326 MB | 1,076 MB | 1,076 MB | 1,076 MB |
| Hyper-connections (BF16) | | **686 MB** | **686 MB** | **686 MB** |
| MLP | 15,560 MB | | | |
| `lm_head` | 2,690 MB (BF16) | 382 MB (`fq6`) | 382 MB (`fq6`) | 382 MB (`fq6`) |
| Other | 3 MB | 84 MB | 84 MB | 84 MB |
| **Total** | **21.6 GB** | **2.74 GB** | **2.39 GB** | **2.30 GB** |
| Floor at 551 GB/s | 39.2 ms | 5.0 ms | 4.3 ms | 4.2 ms |

**Low-bit experts barely speed up single-stream decode.** Everything except the experts is `fq6` or BF16 in every Qwen4 checkpoint. In my single-launch step, `4bpw` takes 4.6 ms and `K1.25` 4.1 ms. Use `4bpw` for one stream if it fits: the text model is 20.0 GB without the 20.5 GB n-gram table, which has to live outside VRAM.

That changes with many rows, because each row picks its own experts. *Estimate* with independent routing, which is the worst case, and 8-bit hyper-connections:

| Rows per pass | Experts touched per layer | `4bpw` | `K1.25` |
|---|---|---|---|
| 1 | 8 | 4.3 ms | 3.7 ms |
| 8 | 57 | 10.0 ms | 5.5 ms |
| 16 | 102 | 15.2 ms | 7.2 ms |

## What the card really does

| Limit | Paper | Measured |
|---|---|---|
| VRAM read | 640 GB/s | **551 GB/s** |
| Last-level cache (64 MB) read | | 1,760 GB/s |
| Int8 WMMA | 383 TOPS | **335 TOPS** |
| FP16 WMMA | 191 TFLOPS | 180 TFLOPS |
| Smallest dependent launch | | 3.2 µs |
| `v_mul_lo_u32` | | quarter rate (0.10 vs 0.40 T wave-instr/s) |

Use 551 GB/s and 335 TOPS as the roofs in `AGENTS.md`. Against the paper numbers, a perfect kernel would look 13–14% slow.

At 551 GB/s, a 16×16 tile has a fixed budget of instruction slots before arithmetic becomes the limit. A slot is one full-rate instruction on one SIMD.

| Code | Slots available | Slots used (8-row prototype) | Limited by |
|---|---|---|---|
| `fq6` | 139 | ~60 | memory |
| `fq3p5` | 81 | ~50 | mostly memory |
| `fq1p25` | 29 | ~37 | **arithmetic** |

## 1. Run dependent stages in one launch

**Problem.** Every dependent launch costs 3.1 µs of idle GPU, plus time to read its tables and fill the memory pipeline. A Qwen4 step needs 1,381 launches at one per matrix, and still 321 after fusing everything that can be fused. I tried moving kernel arguments and the launch queue into VRAM (`HIP_FORCE_DEV_KERNARG`, `DEBUG_CLR_AQL_DEV_QUEUE`), and neither helped.

**Fix.** One launch walks the whole stage list. Between stages, groups meet on a counter in VRAM. Each group starts loading its next weights *before* it waits, so the memory bus stays busy across the boundary.

| Matrix work per step, one row | One launch per matrix | Fused launches | One launch | Memory floor |
|---|---|---|---|---|
| Qwen4 `K1.25` + 8-bit hyper-connections | | 5.52 ms | **3.98 ms** | 3.52 ms |
| Same, with input rotation and 16-bit quantisation | | | **4.14 ms** | 3.52 ms |
| Qwen4 `4bpw`, same | | | **4.64 ms** | 4.11 ms |
| Qwen4 `K1.25`, packed matrices only | 11.84 ms | 4.05 ms | | 2.91 ms |
| Muse-Glimmer `K6` with an `fq6` head | 40.3 ms | 38.4 ms | **36.7 ms** | 36.08 ms |

The Muse-Glimmer single-launch time includes rotation and quantisation; its other two do not. It gains little because its launches are already long.

I checked this with real data dependencies through eight stages, including rotation and quantisation. 200 runs were identical to each other and to separate launches, for 1 and 8 rows.

**Rules that keep it safe:**
- **Every group must fit on the GPU at once, or it deadlocks.** I hit this: one variant used 198 registers per wave, so not all of its 128 groups could be resident, and it hung until I killed it. Compute the limit from the compiled register count (`max_groups` in the appendix).
- **Give the wait a timeout.** On timeout the prototype sets an abort flag and every group returns. A forced overload came back in 10 ms with the flag set. Set the limit well above a full step (I use about 0.5 s), because groups that only work in the last stage wait for all the others.
- **Do not cap registers to fit more groups.** 96 groups without a cap beat 128 with one, by 3% on `K1.25` and 6% on `4bpw`.

**What is left to build.** Norms, attention, the recurrent state, activations and routing must become stages too, or the chain has to stop around them. MoE routing must write the group table on the GPU. A good first step is to chain only stages that already sit next to each other: the two hyper-connection multiplies, and expert gate/up into down.

## 2. Compress the Qwen4 hyper-connections

**Problem.** Each layer has two hyper-connection sites with a 256×8192 and an 8192×256 matrix in BF16. That is 686 MB per token, more than all experts in any of these checkpoints. The plan does not mention it. Loading quantised versions does not help today: `_load_proj_weight` (`modules/hyperconnections.py`) expands them back to FP16.

**Fix.** Store both matrices as `plain8`: 128-point rotation on both sides, one scale per row, 8 bits.

| 80 sites per token | 1 row | 8 rows |
|---|---|---|
| Existing `gr_mix` kernel, BF16 | 2.92 ms | 3.64 ms |
| 8-bit, two launches per site | 1.48 ms | |
| **8-bit, one launch** | **0.76 ms** | |

The 8-bit times leave out rotation, norm and gating, which `gr_mix` includes.

**Loss.** On 16 real matrices from layers 1, 14, 27 and 38, weight noise was −39.3 to −43.2 dB. No 6-bit code can beat −36.1 dB, and `fq6` is what these checkpoints use for attention right next to them. Without rotation, noise rises to −30 dB on some matrices, so keep it. The output drives gates on every stream, so confirm with KL on the real model before shipping.

## 3. Multiply straight from the packed stream

**Problem.** The only outputs today are `u8` tiles or rotated FP32/FP16 weights. At decode that means unpacking the full matrix for every token. Keeping Muse-Glimmer unpacked in FP16 would need about 50 GB.

**Fix.** The FitQ2 tile order already matches the RDNA4 WMMA operand. Lane `(n = lane & 15, h = lane >> 4)` needs row `n`, inputs `8h..8h+7`. For the `V=4` codes that is exactly two trellis steps, and for `V=8` it is one. Each lane therefore loads 2–6 words, decodes its own 8 bytes in registers and feeds them straight to `v_wmma_i32_16x16x16_iu8` or `v_dot4_i32_iu8`. No shuffle, no LDS and no weight written to memory.

| `fq6` shape (N×K) | Rows | Time | Share of 551 GB/s |
|---|---|---|---|
| 19968×6656 | 1 | 190.3 µs | 95% |
| 6656×19968 | 1 | 195.5 µs | 93% |
| 4096×6656 | 1 | 40.7 µs | 91% |
| 19968×6656 | 8 | 192.2 µs | 94% |
| 19968×6656 | 16 | 193.0 µs | 94% |

These times include activation block scales, `s_row`, the 128-point output Hadamard and output signs. The input rotation is separate.

**Drop the per-block centre correction.** The plan computes `2*acc - c2*sa` for every output and every 128-block. The centre term does not depend on the output row, so one number per activation row is enough: `y = unit * s_row[n] * (sum_b sx_b * acc_b - centre * sum_b sx_b * sa_b)`. Use the quantised `sa`, not the exact sum, or the error becomes a bias.

## 4. Rewrite the decoder and keep the slab in cache

**Problem**, in `quant/fitq2_decode.cu`:
- Each thread produces one weight, so four threads repeat the same two loads and the same multiply (lines 35–57).
- Every thread does 64-bit divide and modulo to find its tile (lines 102–103).
- The code descriptor is a runtime argument, so every branch and shift stays in the kernel (lines 113–117).

**Fix.** Template on the code and use the lane plan from #3.

| Prefill at 2048 rows, `fq6` | Existing GEMM | Committed decode | New decode |
|---|---|---|---|
| 4096×6656 | 545 µs | 381 µs (70%) | 39 µs (7%) |
| 6656×4096 | 636 µs | 386 µs (61%) | 38 µs (6%) |
| 4992×6656 | 733 µs | 461 µs (63%) | 44 µs (6%) |
| 19968×6656, unsliced | 2589 µs | 1889 µs (73%) | 483 µs (19%) |

**The last row is a second bottleneck.** `EXL3_INT8_SLICE_N` defaults to 32768 columns (`modules/quant/exl3.py:13`), so this slab is 133 MB and misses the 64 MB cache. Slice by bytes and stay at or below about 32 MB. The same decode then runs at 750 instead of 275 Gweights/s.

**Avoid row-major output.** At K=16384, `u8 [N,K]` fell to 126 Gweights/s against 322 for tile order, and the committed FP16 `[N,K]` path fell to 12. Power-of-two row strides are the likely cause.

## 5. Split work by bytes, and fuse everything that can run together

**Problem.** Giving each group one 128-output block of one matrix goes wrong in three ways:
- **Small matrices.** One `fq3p5` expert matrix is 459 KB, less than 1 µs of bandwidth, but costs 5–10 µs as its own launch.
- **Leftovers.** Going from 8192 to 8320 outputs made 65 groups instead of 64 and took 24% longer for 1.6% more work.
- **Few outputs.** The 256×6656 `k` and `v` matrices create two groups and take 24 µs each, about ten times their bandwidth cost.

**Fix.** Cut the total work into equal byte shares, one per group, across any list of matrices. A block that is cut in two is finished by whichever group arrives last, always summing in the same order, so results do not vary between runs. Each group gets one 128-byte descriptor with its matrix, code and range.

| One row | One group per block, inputs split 4 ways | Byte split |
|---|---|---|
| `fq6` 8320×8192 | 120.9 µs | **102.1 µs** |
| `fq3p5` 8320×8192 | 86.2 µs | **62.3 µs** |
| `fq1p25` 8320×8192 | 50.1 µs | **39.2 µs** |
| `fq6` 8704×6656 (size of a Muse-Glimmer attention input stack) | 100.2 µs | **88.3 µs** |
| `fq6` 256×6656 | 24.4 µs | **16.9 µs** |

**What to fuse:**
- **MoE:** all gate and up matrices, then all down matrices. With 8 active experts at `fq3p5`, a layer drops from 195.9 to 27.8 µs. 8 active experts is confirmed by the model's config.
- **Shared inputs:** `q`, `k`, `v` and the attention gate read the same rotated input, and so do MLP `gate` and `up`. Rotate it once. Share only when the input tensor is the same: attention and MLP use the same sign record but different hidden states.
- **Mixed codes:** one launch can hold several codes, as long as the switch happens once per group and not inside the decode loop. I verified three trellis codes in one launch.

**Two details that cost me time:**
- Do not let a group walk a table of matrices. Each step restarts the load chain, and MoE gate/up took 22.6 µs against a 7.6 µs floor. One descriptor per group brought it to 16.2 µs.
- Sum partial results in parallel. With only two output blocks, one group was adding 62 partials one by one, which added about 9 µs.

## 6. Allow up to 64 rows per pass

**Problem.** ROCm stops at 8 rows in `util/backend.py:72` (`DECODE_MAX_BSZ`) and `exl3_gemv_multirow_rdna.cu:74` (`EXL3_GEMV_MAX_M`).

**Fix.** One WMMA always computes 16 rows, and `fq6` leaves enough arithmetic free for several WMMAs per decoded tile.

| `fq6` 19968×6656 | 1 row | 16 | 32 | 48 | 64 |
|---|---|---|---|---|---|
| 8-bit activations | 192.0 µs | 203.9 µs | 206.3 µs | 209.6 µs | **220.6 µs** |
| 16-bit activations | 193.1 µs | 205.4 µs | 227.4 µs | | 428.2 µs |

| Whole step, matrix work only | 1 row | 8 | 16 | 64 |
|---|---|---|---|---|
| Muse-Glimmer, 16-bit | 36.7 ms | | 39.5 ms | |
| Muse-Glimmer, 8-bit | | | | 49.5 ms |
| Qwen4 without experts, 16-bit | 3.27 ms | 3.64 ms | 4.12 ms | |

Use it for concurrent streams and for wide speculative trees. Raise both limits, then re-tune draft length and tree width. Attention, the KV cache and the draft model still cost more with extra rows, so the best setting needs a real run. For Qwen4, extra rows also touch more experts (see "Where the bytes go").

Use 16-bit activations up to 16 rows. At 64 rows they no longer fit in the free arithmetic; 8-bit with a scale per 128 inputs is the fallback.

## 7. Avoid launches that exactly fill the GPU

**Problem.** When a launch's waves almost exactly fill all 2048 wave slots, the *next* launch starts about 16 µs late. Device timestamps show a 19.5 µs gap instead of 3.2 µs. One extra group removes it.

| Trivial kernel, 256 threads per group | Time per launch |
|---|---|
| 252 groups (2016 waves) | 3.4 µs |
| **256 groups (2048 waves)** | **23.3 µs** |
| 260 groups (2080 waves) | 3.6 µs |

With 1024-thread groups it triggers at 62, 63 and 64 groups. Some kernels also stall at 4096 and 6144 waves.

| `fq6` GEMV | As launched | With dummy groups |
|---|---|---|
| 8192×2048 (Qwen4 `in_proj_qkv`) | 38.9 µs | 27.0 µs (+1) |
| 8064×2048 | 40.9 µs | 26.8 µs (+2) |
| 8192×4096 | 59.9 µs | 49.9 µs (+1) |

**Fix.** Add a helper that computes total waves and adds groups that return immediately when the count lands in the bad window. Use it for every kernel: `igemm_had_rocm.cu:704` launches exactly 2048 waves at M=2048, N=2048.

Pad only inside the window. Adding 3 groups everywhere slowed some GEMMs by up to 6%. I don't know the root cause (hardware, firmware or driver), so re-test after ROCm or kernel updates.

## 8. Faster Int8 prefill GEMM

**Problem.** `igemm_had_rdna_kernel` stages both operands through LDS with a barrier every 64 inputs.

**Fix.** Store both operands in tile order, 256 contiguous bytes per 16×16 tile. Each lane then loads its 8 bytes straight into registers, with no LDS or barriers in the main loop. Each wave holds 4×4 accumulator tiles.

| 2048 rows, both with full epilogue | Existing | Prototype | Speedup |
|---|---|---|---|
| 6656×4096 | 164 TOPS | 229 TOPS | 1.39x |
| 2048×4096 | 159 TOPS | 208 TOPS | 1.31x |
| 4096×6656 | 196 TOPS | 249 TOPS | 1.27x |
| 4992×6656 | 181 TOPS | 230 TOPS | 1.27x |
| 4096×2048 | 168 TOPS | 202 TOPS | 1.20x |
| 1664×19968 | 182 TOPS | 192 TOPS | 1.05x |

The last shape creates only 832 waves for 128 SIMDs, so the load is uneven. Pick slice widths that give a multiple of 1024 waves.

The input rotation must write tile order too. I have not built that part.

*Estimate for Muse-Glimmer prefill, large dense matrices only:* #4 and #8 together take a 2048-token chunk from about 850 to 500 ms with one scale per row, or about 560 ms with the safer scales from #9 on `o_proj` and `down_proj`.

## 9. Keep activations near-lossless

I measured activation noise on real hidden states from Qwen3-Embedding-0.6B (1,024 tokens, 9 layers). Lower is better. For scale, no 6-bit code can beat −36.1 dB on Gaussian weights, and no 3.5-bit code can beat −21.1 dB.

| Mean output noise, dB | q/k/v input | o input | gate/up input | down input |
|---|---|---|---|---|
| 8-bit, one scale per row (existing kernels) | −38.1 | −37.4 | −43.8 | −36.2 |
| 8-bit, one scale per 128 (plan) | −46.0 | −44.1 | −49.0 | −45.3 |
| 8-bit per row + 2 high blocks | −47.0 | −38.9 | −49.5 | −40.9 |
| FP16 input | −75.2 | −73.8 | −78.0 | −74.4 |
| 15-bit, one scale per 128 | −88.2 | −86.3 | −91.2 | −87.5 |

**At `fq6`, one scale per row can add about as much noise as an ideal 6-bit code has in total.** At `fq3p5` it adds at most about 3%.

**Decode: use 16-bit activations.** Split each value into a signed high byte and an unsigned low byte and run two WMMAs on the same decoded weights. Memory is the limit, so the second one is nearly free:

| Code and shape | Rows | Extra time |
|---|---|---|
| `fq6`, 19968×6656 | 1 | +0.4% |
| `fq6`, 19968×6656 | 8–16 | +1.7–1.8% |
| `fq6`, 8704×6656 | 8 | +4.0% |
| `fq4`, 8320×8192 | 8 | +10.9% |
| `fq3p5`, 8320×8192 | 8 | +12.7% |
| `fq1p25`, 8320×8192 | 8 | +22% |

So use 16-bit for `fq5` and above, where activation noise matters. Keep 8-bit with per-128 scales at `fq3p5` and below, where weight noise dominates. `fq4` is a judgement call for the KL test.

**Prefill: the plan's per-128 scales are expensive.** They need a second set of accumulators, and my GEMM dropped from 269 to 159 TOPS on 4096×6656 (neither figure includes the epilogue). For `q/k/v` and `gate/up` there is a cheaper option:
1. Outliers sit in a few fixed 128-blocks per layer. Give those a second, high activation plane.
2. Multiply the high plane for those blocks first, shift the accumulators left by 7 once, then add the low plane for all blocks.
3. This matches per-128 quality for these two inputs and runs at 187–219 TOPS, still 1.04–1.29x the existing kernel.

It does not work for `o_proj` and `down_proj`, where outliers move from token to token. Keep per-128 scales there. Confirm both choices with KL on a real FitQ2 checkpoint, because this model is small and different.

## 10. Compress the Muse-Glimmer output head

**Problem.** `lm_head` is 202048×6656 in BF16. At 551 GB/s it takes about 4.9 ms per step, next to roughly 36 ms for all packed weights.

**Fix.** Encode it as `plain8` (1.35 GB) or `fq6` (1.01 GB), which saves about 2.4–3.0 ms per step (*estimate*). To keep greedy output exact, use the compressed head to pick a few hundred candidates and rescore only those rows in BF16. Fall back to the full head if the margin is too small.

## Traps when wiring this up

- **Wrong sign mode.** `igemm_had_rocm.cu:57` treats weights as signed. FitQ2 values reach 240, so anything above 127 would wrap and give wrong output without an error. Pass `false` for the weight operand.
- **Silent FP16 fallback.** `_int8_prefill_eligible` (`exl3.py:178`) needs `mul1` and at most 5 bits. If `LinearFITQ2` inherits it, `fq6` drops to FP16.
- **Wrong orientation.** The FP16 decoder writes `[N, K]`, while `hgemm_recon` expects `[K, N]`.
- **Layout and slicing.** `fitq2_decode_tiles` writes tiles, while `igemm_had_dequant` reads `[N, K]`. The decoder also has no column offset, which slicing needs.
- **Compiler rounding.** hipcc merges the last multiply and FP16 conversion into `v_fma_mixlo_f16`, which skips a rounding step. My first FP16 version differed from the spec in up to 0.06% of weights. The committed decoder is correct here. Use `#pragma clang fp contract(off)` in any rewrite.

## Tried, not worth it

- Replacing the previous-word load with a DPP rotate: same speed.
- `v_dot2_u32_u16` as a faster multiply: not available on `gfx1201`.
- 4×4 accumulator tiles with a scale per 512 inputs: spills registers and is slower than today's kernel.
- 8×2 accumulator tiles: 7–13% slower than 4×4.
- Splitting the 24-bit codes' multiply into full-rate `v_mul_u32_u24` products: between 5% slower and 1% faster.

## Suggested order

1. Launch padding (#7) and the templated decoder with byte-based slicing (#4).
2. The byte-split packed GEMV with 16-bit activations (#3, #5, #9), for 1 to 64 rows (#6). This is enough for a first Muse-Glimmer decode run.
3. 8-bit hyper-connections (#2), then a KL check. Qwen4 needs this most.
4. Chain neighbouring stages (#1), then grow the chain as more operations become stages.
5. Tile-order GEMM and tile-order input rotation (#8), with the scale choice from #9 settled by KL.
6. Output head (#10).

## How this was measured

- Kernels were built with the extension's own flags for `gfx1201` and started only when the card was idle. Times are the best or median of 3–8 repeats and include launch overhead. Clocks were not pinned, so expect differences of about 5% between runs.
- Timing runs cycle through separate copies of the weights, so they read VRAM and not the 64 MB cache.
- Decoder output was compared byte for byte with the committed decoder for all 15 trellis codes. `plain8` is read as raw bytes, so there was nothing to decode.
- The GEMV kernels were compared with float64 on the host, for 1 to 64 rows and up to five matrices per launch, using `fq6`, `fq5p5`, `fq5`, `fq4p5`, `fq4`, `fq3p5`, `fq2`, `fq1p25` and `plain8`. Not every combination was run. All agree to 1.4e-7 to 5.7e-7. The GEMM agrees to 2.1e-4, which is its FP16 output rounding.
- Through the full chain, including activation quantisation, error was −90 to −92 dB with 16-bit activations and −42 to −45 dB with 8-bit on `fq1p25`.
- The GEMV, GEMM and chained prototypes pass `scripts/check_int8_wmma.py --require-wmma-iu8 --forbid-spills`.
- Timing runs used synthetic weights and activations. Only #9 used real activations, and only #2 used real weights.

## Appendix: prototype code

These are benchmark kernels, not production code: no argument checks and no graph support. `base::FITQ2_CODE_TABLE` is the table from `fitq2_decode.cuh`.

### Register decoder for all 15 trellis codes (#3, #4)

```cpp
typedef uint32_t u32;
typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v8i __attribute__((ext_vector_type(8)));
#define FI __device__ __forceinline__
#define PIN(x) asm volatile("" : "+v"(x))

FI u32 phase_k0(int i) { return i == 0 ? 0xA4B0A0D3u : i == 1 ? 0x56A38BFBu : i == 2 ? 0x67BC822Du : 0xED744423u; }
FI u32 phase_k1(int i) { return i == 0 ? 0xCA260199u : i == 1 ? 0xE0A3BAE7u : i == 2 ? 0x30541CA5u : 0x6764AA37u; }

// Lane (n = lane & 15, h = lane >> 4) decodes row n, inputs 8h .. 8h + 7 of a tile: exactly the 8 bytes that
// v_wmma_i32_16x16x16_iu8 wants from that lane. All plan entries are per-lane constants held in VGPRs.
template <int I, bool DPP> struct Lane
{
    static constexpr base::Fitq2CodeDesc c = base::FITQ2_CODE_TABLE[I];
    static constexpr int WC = c.coarse_words(), W = c.words(), J = c.V == 4 ? 2 : 1, F = c.fine_bits;
    static constexpr bool ONEW = c.kS == 8 && c.V == 4;     // both windows end in the same word
    static constexpr bool B1 = c.V == 4 ? c.family != base::Family::q2 : c.family == base::Family::q2;
    static constexpr u32 MASK = 0xffffffffu >> (32 - c.L);
    static constexpr int NW = 3 + (F == 3 ? 3 : F ? 1 : 0);
    u32 oa, ob, oc, sh[2], ka[2], kb[2], fo[3], fsa[2], fma[2], fsb[2], fmb[2], half; bool same;

    FI explicit Lane(int lane)
    {
        const int n = lane & 15, h = lane >> 4;
        const int t0 = c.V == 4 ? 4 * n + 2 * h : c.V == 8 ? 2 * n + h : n;
        half = h; same = true;
        for (int j = 0; j < J; ++j)
        {
            const int t = t0 + j, end = c.kS * (t + 1), w = (end - 1) / 32;
            if (j == 0) { ob = 4u * w; oa = 4u * (w ? w - 1 : WC - 1); oc = ob; }
            else { oc = 4u * w; same = oc == ob; }
            sh[j] = 32 * (w + 1) - end;
            ka[j] = phase_k0(t & 3); kb[j] = phase_k1(t & 3);
            PIN(sh[j]); PIN(ka[j]); PIN(kb[j]);
            if constexpr (F == 1) { fo[0] = 4u * (WC + n / 2); fsa[j] = t & 7; PIN(fsa[j]); }
            if constexpr (F == 2) { fo[0] = 4u * (WC + n); fsa[j] = 2 * (t & 3); PIN(fsa[j]); }
            if constexpr (F == 4) { fo[0] = 4u * (WC + 2 * n + h); }
            if constexpr (F == 3)
            {
                const int i0 = 4 * (n & 1) + 2 * h, g = 4 * (WC + n / 2 * 3);
                const bool s = i0 == 6;
                fo[0] = g + (s ? 0 : 2 * i0); fo[1] = g + (s ? 4 : 2 * i0); fo[2] = g + (s ? 8 : 2 * i0);
                fsa[j] = s ? (j ? 7 : 6) : 3 * j;            fma[j] = s ? (j ? 0x01010101u : 0x03030303u) : 0x07070707u;
                fsb[j] = s ? (j ? 5 : 4) : 0;                fmb[j] = s ? (j ? 0x06060606u : 0x04040404u) : 0u;
                PIN(fsa[j]); PIN(fma[j]); PIN(fsb[j]); PIN(fmb[j]);
            }
        }
        PIN(oa); PIN(ob); PIN(oc); PIN(half);
        for (int i = 0; i < (F == 3 ? 3 : F ? 1 : 0); ++i) PIN(fo[i]);
    }
    struct Raw { u32 a, b, c, f[3]; };
    FI void load(const uint8_t* tile, Raw& r) const
    {
        if constexpr (!(DPP && ONEW)) r.a = *(const u32*)(tile + oa);
        r.b = *(const u32*)(tile + ob);
        if constexpr (J == 2 && !ONEW) r.c = *(const u32*)(tile + oc);
        if constexpr (F) r.f[0] = *(const u32*)(tile + fo[0]);
        if constexpr (F == 3) { r.f[1] = *(const u32*)(tile + fo[1]); r.f[2] = *(const u32*)(tile + fo[2]); }
    }
    FI static u32 nib(u32 x) { return x & 0x0F0F0F0Fu; }
    FI v2i decode(const Raw& r) const
    {
        v2i out;
        u32 prev;
        if constexpr (DPP && ONEW) prev = __builtin_amdgcn_mov_dpp((int)r.b, 0x121, 15, 15, true);   // row_ror:1 = the ring
        else prev = r.a;
        for (int j = 0; j < J; ++j)
        {
            const u32 hi = (j == 0 || ONEW) ? prev : (same ? r.a : r.b);
            const u32 lo = (j == 0 || ONEW) ? r.b : r.c;
            u32 x = __builtin_amdgcn_alignbit(hi, lo, sh[j]);
            if constexpr (c.L != 32) x &= MASK;
            u32 a = x * ka[j];
            if constexpr (c.V == 16)
            {
                if constexpr (c.family == base::Family::v16_tern) a -= (a >> 1) & 0x55555555u;
                out[0] = (a >> (4 * half)) & 0x03030303u;
                out[1] = (a >> (4 * half + 2)) & 0x03030303u;
            }
            else if constexpr (c.family == base::Family::u4_v8) { out[0] = nib(a); out[1] = nib(a >> 4); }
            else if constexpr (c.V == 8)
            {
                const u32 b = x * kb[j];
                out[0] = nib(a) + nib(a >> 4); out[1] = nib(b) + nib(b >> 4);
            }
            else
            {
                u32 q = nib(a) + nib(a >> 4);
                if constexpr (B1)
                {
                    const u32 b = x * kb[j];
                    q += nib(b);
                    if constexpr (c.family == base::Family::q4) q += nib(b >> 4);
                }
                if constexpr (c.sc == 4) q <<= 2;
                if constexpr (c.sc == 3) q += q << 1;
                if constexpr (F == 1) q += ((r.f[0] >> fsa[j]) & 0x01010101u) << 3;
                if constexpr (F == 2) q += ((r.f[0] >> fsa[j]) & 0x03030303u) << 2;
                if constexpr (F == 4) q += (j ? (r.f[0] >> 2) & 0x3C3C3C3Cu : (r.f[0] << 2) & 0x3C3C3C3Cu);
                if constexpr (F == 3)
                {
                    const u32 f = ((r.f[j ? 1 : 0] >> fsa[j]) & fma[j]) | ((r.f[j ? 2 : 1] >> fsb[j]) & fmb[j]);
                    q += (f << 3) - f;
                }
                out[j] = q;
            }
        }
        return out;
    }
};
```

### Rotation helpers and `plain8` lane (#2, #3)

```cpp
// 1-instruction-per-value butterfly: u = v + s*dpp(v); the pending sign s commutes with later stages and is folded
// into the final scale. row_xmask covers lane ^ 1,2,4,8, permlanex16 covers lane ^ 16.
FI float xrow(float v, int stage) {
    int i = __float_as_int(v);
    switch (stage) { case 1: i = __builtin_amdgcn_mov_dpp(i, 0x161, 15, 15, true); break; case 2: i = __builtin_amdgcn_mov_dpp(i, 0x162, 15, 15, true); break;
        case 4: i = __builtin_amdgcn_mov_dpp(i, 0x164, 15, 15, true); break; case 8: i = __builtin_amdgcn_mov_dpp(i, 0x168, 15, 15, true); break;
        default: i = __builtin_amdgcn_permlanex16(i, i, 0x76543210, 0xfedcba98, false, false); }
    return __int_as_float(i); }
FI void had128(float (&v)[4], const float (&sg)[5]) {
    float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c; v[1] = b + d; v[2] = a - c; v[3] = b - d;
#pragma unroll
    for (int s = 0; s < 5; ++s)
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = __builtin_fmaf(xrow(v[i], 1 << s), sg[s], v[i]); }

typedef unsigned long long u64;
FI u32 mn(u32 a, u32 b) { return a < b ? a : b; }
struct Plain8Lane { static constexpr int W = 64; struct Raw { v2i a; }; u32 o; FI explicit Plain8Lane(int lane) : o((lane & 15) * 16 + (lane >> 4) * 8) {} FI void load(const uint8_t* t, Raw& r) const { r.a = *(const v2i*)(t + o); } FI v2i decode(const Raw& r) const { return r.a; } };
template <int I> struct LaneFor { typedef Lane<I, true> T; }; template <> struct LaneFor<15> { typedef Plain8Lane T; };
```

### Byte-split GEMV, input stage and single-launch chain (#1, #3, #5, #6, #9)

`pgemv` runs one fused stage. `chain` runs a list of dependent stages. `XP` is the byte offset from the high to the low activation plane; the rounded 8-bit plane sits at `2 * XP`.

```cpp
// One 128-byte descriptor per GROUP. A group works on exactly one matrix (contiguous units), so there is one table
// hop, no matrix-to-matrix restart, and most groups own whole blocks and skip the merge.
struct alignas(16) Grp { const uint8_t* src; const int8_t* xq; const float* sx; const float* cs; const float* s_row; const u32* sgn; float* y; u32 tn, tk, code, gi, ng, pid; float unit; u32 u0, u1; const float* cb; float centre; u32 pad[2]; };
static_assert(sizeof(Grp) == 128, "desc");
constexpr bool a16_for(int I) { return I >= 12; }        // fq5, fq5p5, fq6, plain8: 16-bit activations; below, weight noise dominates
FI u32 ustart(u32 U, u32 ng, u32 i) { return (u32)((u64)U * i / ng); }
FI u32 uowner(u32 U, u32 ng, u32 u) { return (u32)((((u64)u + 1) * ng - 1) / U); }

template <int I, int M, bool CB = false, typename W> FI void run_grp(const Grp& t, float* parts, int* cnt, float (*part)[128], W&& wait)
{
    constexpr bool A16 = a16_for(I); using L = typename LaneFor<I>::T; constexpr int TB = 4 * L::W, P = (M + 15) / 16; constexpr size_t XP = 16u << 20, X8 = CB && !A16 ? 2 * XP : 0;
    const u32 nb = t.tk / 8, U = t.tn / 8 * nb, u0 = t.u0, u1 = t.u1;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, n = lane & 15, h = lane >> 4, nt = wave;
    const L Pl(lane); const size_t step = (size_t)t.tn * TB;
    u32 blk = u0 / nb, b = u0 % nb;
    typename L::Raw cur[8];
    auto ld = [&](u32 bk, u32 bb, typename L::Raw (&q)[8]) { const uint8_t* p = t.src + (size_t)(bk * 8 + nt) * TB + bb * 8 * step;
#pragma unroll
        for (int i = 0; i < 8; ++i) Pl.load(p + i * step, q[i]); };
    ld(blk, b, cur);
    wait();          // chained mode: weights are already in flight while the previous stage finishes
    float f[P][8] = {};
    const int mr = mn((u32)n, (u32)((M - 1) % 16));
    for (u32 u = u0; u < u1; ++u)
    {
        u32 b2 = b + 1, k2 = blk; if (b2 == nb) { b2 = 0; ++k2; } if (u + 1 == u1) { b2 = b; k2 = blk; }
        typename L::Raw nx[8]; ld(k2, b2, nx);
        v2i x[P][8], z[A16 ? P : 1][8]; float s[P], cc[P]; v8i acc[P], al[A16 ? P : 1];
#pragma unroll
        for (int p = 0; p < P; ++p) { const u32 row = p * 16 + (p == P - 1 ? mr : n); const v2i* xp = (const v2i*)(t.xq + X8 + (size_t)row * t.tk * 16 + b * 128) + h;
#pragma unroll
            for (int i = 0; i < 8; ++i) { x[p][i] = xp[2 * i]; if constexpr (A16) z[p][i] = ((const v2i*)((const char*)xp + XP))[2 * i]; }
            s[p] = t.sx[row * nb + b] * (CB && !A16 ? 256.f : 1.f); if constexpr (CB) cc[p] = t.cb[(A16 ? 0 : 16384) + row * nb + b] * t.centre; acc[p] = 0; if constexpr (A16) al[p] = 0; }
#pragma unroll
        for (int i = 0; i < 8; ++i) { const v2i w = Pl.decode(cur[i]);
#pragma unroll
            for (int p = 0; p < P; ++p) { acc[p] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, w, true, x[p][i], acc[p], false);
                if constexpr (A16) al[p] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, w, false, z[p][i], al[p], false); } }
#pragma unroll
        for (int p = 0; p < P; ++p) { if constexpr (A16) acc[p] = (acc[p] << 8) + al[p];
#pragma unroll
            for (int i = 0; i < 8; ++i) { f[p][i] += float(acc[p][i]) * s[p]; if constexpr (CB) f[p][i] -= cc[p]; } }
#pragma unroll
        for (int i = 0; i < 8; ++i) cur[i] = nx[i];
        if (b == nb - 1 || u + 1 == u1)
        {
#pragma unroll
            for (int p = 0; p < P; ++p) if (p * 16 + n < M)
#pragma unroll
                for (int i = 0; i < 8; ++i) part[p * 16 + n][nt * 16 + 8 * h + i] = f[p][i];
#pragma unroll
            for (int p = 0; p < P; ++p)
#pragma unroll
                for (int i = 0; i < 8; ++i) f[p][i] = 0;
            __syncthreads();
            const u32 gf = uowner(U, t.ng, blk * nb), gl = uowner(U, t.ng, blk * nb + nb - 1), id = t.pid + blk; bool fin = true;
            if (gf != gl)
            {
                float* o = parts + (size_t)(id + t.gi) * M * 128;
                for (int m = wave; m < M; m += 8) *(float4*)(o + m * 128 + lane * 4) = *(float4*)(part[m] + lane * 4);
                __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                __syncthreads(); int* flag = (int*)part;
                if (threadIdx.x == 0) { const int c = __scoped_atomic_fetch_add(cnt + id, 1, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE); *flag = c == int(gl - gf); if (c == int(gl - gf)) cnt[id] = 0; }
                __syncthreads(); fin = *flag;
                if (fin)
                {
                    // parallel merge: 8 waves share the contributors, 8 loads in flight each; order is fixed, so it is deterministic
                    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE); __syncthreads();
                    constexpr int SL = M >= 8 ? 1 : 8 / M; const int sl = M >= 8 ? 0 : wave / M; const u32 nc = gl - gf + 1;
                    if (sl < SL) for (int m = M >= 8 ? wave : wave % M; m < M; m += 8)
                    {
                        float4 a = {0, 0, 0, 0}; const u32 q0 = gf + nc * sl / SL, q1 = gf + nc * (sl + 1) / SL;
                        for (u32 q = q0; q < q1; q += 8) { float4 e[8];
#pragma unroll
                            for (int j = 0; j < 8; ++j) e[j] = *(const float4*)(parts + (size_t)(id + mn(q + j, q1 - 1)) * M * 128 + m * 128 + lane * 4);
#pragma unroll
                            for (int j = 0; j < 8; ++j) if (q + j < q1) { a.x += e[j].x; a.y += e[j].y; a.z += e[j].z; a.w += e[j].w; } }
                        if constexpr (SL == 1) *(float4*)(part[m] + lane * 4) = a; else ((float4*)part)[(M + m * SL + sl) * 32 + lane] = a;
                    }
                    __syncthreads();
                    if constexpr (SL > 1) { if (wave < M) { float4 a = {0, 0, 0, 0};
#pragma unroll
                        for (int j = 0; j < SL; ++j) { const float4 e = ((float4*)part)[(M + wave * SL + j) * 32 + lane]; a.x += e.x; a.y += e.y; a.z += e.z; a.w += e.w; } *(float4*)(part[wave] + lane * 4) = a; } __syncthreads(); }
                }
            }
            if (fin)
            {
                const u32 n0 = blk * 128; float sg[5];
#pragma unroll
                for (int q = 0; q < 5; ++q) sg[q] = (lane >> q & 1) ? -1.f : 1.f;
                const float fs = (__popc(lane) & 1) ? -0.08838834764831845f : 0.08838834764831845f; const u32 sb = t.sgn[(n0 + lane * 4) / 32] >> (lane * 4 & 31);
                const float4 sr = *(const float4*)(t.s_row + n0 + lane * 4);
                for (int m = wave; m < M; m += 8)
                {
                    const float4 a = *(float4*)(part[m] + lane * 4);
                    const float c = CB ? 0.f : t.cs[m]; float v[4] = {(a.x - c) * (t.unit * sr.x), (a.y - c) * (t.unit * sr.y), (a.z - c) * (t.unit * sr.z), (a.w - c) * (t.unit * sr.w)};
                    had128(v, sg);
#pragma unroll
                    for (int i = 0; i < 4; ++i) v[i] *= __int_as_float(__float_as_int(fs) ^ ((sb >> i & 1) << 31));
                    *(float4*)(t.y + (size_t)m * t.tn * 16 + n0 + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);
                }
            }
            __syncthreads();
        }
        b = b + 1; if (b == nb) { b = 0; ++blk; }
    }
}
template <int M, int... Is>
__global__ __launch_bounds__(256) void pgemv(const Grp* grps, float* parts, int* cnt)
{
    __shared__ float part[M + (M >= 8 ? 0 : 8)][128];
    const Grp t = grps[blockIdx.x];
    ((t.code == (u32)Is ? run_grp<Is, M>(t, parts, cnt, part, [] {}) : void()), ...);
}


FI int lred(int v, bool mx) {     // wave-wide sum / max
#pragma unroll
    for (int st = 1; st < 32; st *= 2) { const int o = __float_as_int(xrow(__int_as_float(v), st)); v = mx ? (o > v ? o : v) : v + o; } return v; }
// input stage: signs, 128-point rotation, per-block scale, 16-bit (hi signed / lo unsigned) plus rounded 8-bit planes, block sums
template <int M> FI void run_rot(const Grp& t, int g, int c)
{
    constexpr size_t XP = 16u << 20; const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5; const u32 nb = t.tk / 8, K = t.tk * 16; float sg[5];
#pragma unroll
    for (int q = 0; q < 5; ++q) sg[q] = (lane >> q & 1) ? -1.f : 1.f;
    const float fs = (__popc(lane) & 1) ? -0.08838834764831845f : 0.08838834764831845f;
    for (u32 it = g * 8 + wave; it < M * nb; it += c * 8)
    {
        const u32 m = it / nb, b = it % nb; const float4 a = *(const float4*)((const float*)t.src + (size_t)m * K + b * 128 + lane * 4); const u32 sb = t.sgn[(b * 128 + lane * 4) / 32] >> (lane * 4 & 31);
        float v[4] = {a.x, a.y, a.z, a.w}; int mx = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = __int_as_float(__float_as_int(v[i]) ^ ((sb >> i & 1) << 31));
        had128(v, sg);
#pragma unroll
        for (int i = 0; i < 4; ++i) { v[i] *= fs; const int e = __float_as_int(v[i]) & 0x7fffffff; mx = e > mx ? e : mx; }
        const float hi = __int_as_float(lred(mx, true)), s = hi > 0 ? hi / 32512.f : 1.f, is = 1.f / s; int sa = 0, s8 = 0; u32 ph = 0, pl = 0, p8 = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) { int q = (int)rintf(v[i] * is); q = q > 32512 ? 32512 : q < -32512 ? -32512 : q; const int e = (q + 128) >> 8; sa += q; s8 += e; ph |= (u32)(q >> 8 & 255) << (8 * i); pl |= (u32)(q & 255) << (8 * i); p8 |= (u32)(e & 255) << (8 * i); }
        sa = lred(sa, false); s8 = lred(s8, false); int8_t* d = const_cast<int8_t*>(t.xq) + (size_t)m * K + b * 128 + lane * 4;
        *(u32*)d = ph; *(u32*)(d + XP) = pl; *(u32*)(d + 2 * XP) = p8;
        if (lane == 0) { const_cast<float*>(t.sx)[m * nb + b] = s; const_cast<float*>(t.cb)[m * nb + b] = s * sa; const_cast<float*>(t.cb)[16384 + m * nb + b] = s * 256.f * s8; }
    }
}
constexpr u32 ROT = 100, ABORT = 0x80000000u;
// A whole list of dependent stages in ONE launch. Between stages, groups meet on a counter in VRAM. Every group must be
// resident at once (max_groups() on the host). If that is ever violated the wait times out, sets ABORT and everything returns.
template <int M, bool CB, int... Is>
__global__ __launch_bounds__(256) void chain(const Grp* grps, const u32* off, u32 ns, float* parts, int* cnt, u32* ctr, u32 limit)
{
    __shared__ float part[M + (M >= 8 ? 0 : 8)][128]; __shared__ int dead;
    const u32 g = blockIdx.x; u32 need = 0, o0 = off[0], ps = 0; bool waited = true, stop = false; if (threadIdx.x == 0) dead = 0;
    auto wait = [&] {
        if (threadIdx.x == 0 && !waited) { u32 k = 0; while (__scoped_atomic_load_n(ctr + ps * 16, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < need) { __builtin_amdgcn_s_sleep(1); if ((++k & 63) == 0 && __scoped_atomic_load_n(ctr + 65536, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE)) { dead = 1; break; } if (k > limit) { __scoped_atomic_store_n(ctr + 65536, ABORT, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE); dead = 1; break; } } }
        __syncthreads(); stop = dead; __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE); };
    for (u32 s = 0; s < ns && !stop; ++s)
    {
        const u32 o1 = off[s + 1], c = o1 - o0;
        if (g < c)
        {
            const Grp t = grps[o0 + g];
            if (t.code == ROT) { wait(); if (!stop) run_rot<M>(t, g, c); }
            else ((t.code == (u32)Is ? run_grp<Is, M, CB>(t, parts, cnt, part, wait) : void()), ...);
            __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE); __syncthreads();
            if (threadIdx.x == 0) { const u32 v = __scoped_atomic_fetch_add(ctr + s * 16, 1, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE); (void)v; }
        }
        need = c; waited = false; ps = s; o0 = o1;
    }
}
```

### Host side: work split and group limit (#1, #5)

`Sh` is `{outputs, inputs, code index}` and `Mat` holds one matrix's pointers.

```cpp
// Group counts per matrix: proportional to bytes, snapped to whole blocks when that costs < 30% balance.
inline double bytes_u(int I) { return std::max(wordsof(I), 14) * 256.0; }
inline std::vector<Grp> plan(const std::vector<Sh>& s, const std::vector<Mat>& v, u32 target)
{
    double T = 0; for (auto& q : s) T += q.N / 128 * (q.K / 128) * bytes_u(q.I); const double per = T / target; std::vector<Grp> g; u32 pid = 0;
    for (size_t j = 0; j < s.size(); ++j) { const u32 nblk = s[j].N / 128, nb = s[j].K / 128, U = nblk * nb; const double want = U * bytes_u(s[j].I) / per; u32 ng = std::max(1u, (u32)std::lround(want));
        if (want * 2 < nblk) {} /* two or more blocks per group: a rare merge is cheap, idle groups are not */ else if (ng >= nblk) { const u32 r = (u32)std::lround((double)ng / nblk) * nblk; if (std::fabs(r / want - 1) < 0.3) ng = r; } else for (u32 d = 0; d <= ng * 3 / 10; ++d) { if (nblk % (ng + d) == 0) { ng += d; break; } if (d < ng && nblk % (ng - d) == 0) { ng -= d; break; } }
        ng = std::min(ng, U);
        for (u32 i = 0; i < ng; ++i) { Grp t{}; const Mat& m = v[j]; t.src = m.src; t.xq = m.xq; t.sx = m.sx; t.cs = m.cs; t.s_row = m.s_row; t.sgn = m.sgn; t.y = m.y; t.tn = m.tn; t.tk = m.tk; t.code = m.code; t.unit = m.unit; t.centre = s[j].I == 15 ? 128.f : base::FITQ2_CODE_TABLE[s[j].I].centre; t.gi = i; t.ng = ng; t.pid = pid; t.u0 = (u32)((u64)U * i / ng); t.u1 = (u32)((u64)U * (i + 1) / ng); g.push_back(t); }
        pid += nblk + ng; }
    return g;
}

// groups of 8 waves that can be resident together: 32 WGPs x 4 SIMDs, 1536 VGPRs per SIMD in steps of 24
template <typename K> u32 max_groups(K k) { hipFuncAttributes fa; CK(hipFuncGetAttributes(&fa, (const void*)k)); const int v = fa.numRegs; const u32 w = std::min(16, 1536 / std::max(24, (v + 23) / 24 * 24)); return 32 * (4 * w / 8); }
```

### Barrier-free prefill GEMM with optional high plane (#8, #9)

```cpp
// Full pipeline. nhi K-blocks (list hb) carry a second activation plane: acc = (sum_hi w*hi) << 7, then += sum_all w*lo.
__global__ __launch_bounds__(256) void full(const uint8_t* w, const int8_t* x, const int8_t* xh, const u32* hb, u32 nhi, const float* sx, const float* cs, const float* sr, const u32* sgn, __half* y, u32 tm, u32 tn, u32 tk, float unit)
{
    __shared__ float ep[4][16][128];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, r = lane & 15, h = lane >> 4;
    const u32 gm = (tm + 3) / 4, id = blockIdx.x * 4 + (wave >> 1), bn = id / gm, bm = id % gm; if (blockIdx.x * 4 >= gm * (tn / 8)) return; const bool on = bn * 8 < tn;
    const u32 n0 = bn * 8 + (wave & 1) * 4, m0 = bm * 4, off = r * 16 + h * 8; const size_t ws = (size_t)tn * 256;
    const uint8_t* wp = w + (size_t)n0 * 256; v8i acc[4][4] = {};
    auto pass = [&](const int8_t* xp, u32 kn, auto kidx) {
        v2i a[4], b[4], a2[4], b2[4];
        auto ld = [&](u32 q, v2i (&aa)[4], v2i (&bb)[4]) { const u32 kx = q < kn ? q : 0, kw = kidx(kx);
#pragma unroll
            for (int i = 0; i < 4; ++i) aa[i] = *(const v2i*)(xp + ((size_t)i * tk + kw) * 256 + off);
#pragma unroll
            for (int i = 0; i < 4; ++i) bb[i] = *(const v2i*)(wp + kw * ws + i * 256 + off); };
        ld(0, a, b); ld(1, a2, b2);
        for (u32 q = 0; q < kn; ++q) { v2i an[4], bn2[4]; ld(q + 2, an, bn2);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, b[j], true, a[i], acc[i][j], false);
#pragma unroll
            for (int i = 0; i < 4; ++i) { a[i] = a2[i]; a2[i] = an[i]; b[i] = b2[i]; b2[i] = bn2[i]; } } };
    if (on) {
        if (nhi) { pass(xh + (size_t)m0 * tk * 256, nhi * 8, [&](u32 q) { return hb[q >> 3] * 8 + (q & 7); });
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] <<= 7; }
        pass(x + (size_t)m0 * tk * 256, tk, [&](u32 q) { return q; }); }
    float sg[5];
#pragma unroll
    for (int s = 0; s < 5; ++s) sg[s] = (lane >> s & 1) ? -1.f : 1.f;
    const u32 c0 = bn * 128 + lane * 4; const float fs = (__popc(lane) & 1) ? -0.08838834764831845f : 0.08838834764831845f; const u32 sb = on ? sgn[c0 / 32] >> (c0 & 31) : 0; const float* srp = sr + bn * 128 + (wave & 1) * 64 + 8 * h;
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        if (on) { const u32 m = (m0 + i) * 16 + r; const float c = cs[m], s1 = sx[m] * unit;
#pragma unroll
            for (int j = 0; j < 4; ++j) { float* d = &ep[wave >> 1][r][(wave & 1) * 64 + j * 16 + 8 * h]; float o[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) o[e] = (float(acc[i][j][e]) - c) * (s1 * srp[j * 16 + e]);
                ((float4*)d)[0] = make_float4(o[0], o[1], o[2], o[3]); ((float4*)d)[1] = make_float4(o[4], o[5], o[6], o[7]); } }
        __syncthreads();
        if (on)
#pragma unroll
            for (int q = 0; q < 8; ++q) { const int row = q * 2 + (wave & 1); float4 t = ((float4*)ep[wave >> 1][row])[lane]; float v[4] = {t.x, t.y, t.z, t.w}; had128(v, sg);
#pragma unroll
                for (int e = 0; e < 4; ++e) v[e] *= __int_as_float(__float_as_int(fs) ^ ((sb >> e & 1) << 31));
                __half2 hv[2] = {__floats2half2_rn(v[0], v[1]), __floats2half2_rn(v[2], v[3])}; *(uint2*)(y + (size_t)((m0 + i) * 16 + row) * tn * 16 + c0) = *(uint2*)hv; }
        __syncthreads();
    }
}
```
