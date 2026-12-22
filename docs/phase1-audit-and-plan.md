# Phase 1 Audit & Staged Implementation Plan — Native FitQ 2.0 (`FITQ2`) on R9700 (`gfx1201`)

Date: 2026-12-22  
Workspace: `/home/jrmint/.t3/projects/r9700-fitq2`  
Upstream refs cloned (read-only): `/home/jrmint/.local/src/fitq2-refs/{GPTQModel,fitq,saber-engine}`  
GitHub fork target: `https://github.com/jraw95/exllamav3` (forked from official `turboderp-org/exllamav3`, `dev` branch)  
GPU usage during Phase 1: **None** (CPU/code audit only; `/tmp/r9700-gpu-serial.lock` untouched).

---

## 1. Audited FitQ 2.0 (`2.0-dev`) Specification vs FitQ 1.0

Sources verified:
- `tpurtell/GPTQModel` (`bc98212`): `docs/exl3-fitq-layout.md`, `gptqmodel/exllamav3/modules/quant/exl3_lib/{fitq2.py,fitq.py,fitq_q.py,fitq_stream.py,codebooks/fitq.py}`, `tests/test_exl3_fitq2.py`, `tests/data/fitq/*.json`.
- `Morrowmake/fitq` (`231bc88`): `FORMAT.md` (1.0 spec + C99 reference decoder + ROCm Wave32 converter tests).
- Live Hugging Face checkpoints inspected: `wrldsuksgo2mars/Muse-Glimmer-1.5-30B-FITQ2-K6`, `wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-{4bpw,3bpw,K3.5,1.5bpw}`.

### 1.1 Key Format Differences (FitQ 1.0 vs FitQ 2.0)

| Aspect | FitQ 1.0 (`Morrowmake/fitq`, `FORMAT.md 1.0`) | FitQ 2.0 (`2.0-dev`, `GPTQModel` & HF `FITQ2` checkpoints) |
|---|---|---|
| Container | Monolithic `*.fitq` binary (`version: 1`, 64 B part alignment) | Sharded `safetensors` (256 B tensor / 16 KiB shard align) + `fitq_manifest.json` (`version: 2`, `tile_order: "input_major"`) + `config.json` `quantization_config` |
| Tile outer order | Output-row-major `[N/16, K/16, W]` | **Input-major `[K/16, N/16, W]`** (`uint32` words; matches ExLlamaV3 `int16 [in/16, out/16, 16*K]` with zero transpose) |
| In-tile order | Row-major `p = 16*n + k` | Row-major `p = 16*n + k` (4 consecutive `K` weights per `V=4` step on one output row `n`) |
| `s_row` dtype | `fp16 [N]` | **`fp32 [N]`** (finite normal `>= 2^-126`), applied in rotated basis *before* output Hadamard |
| Sign records | 1-bit LSB-first `uint32` (`signs` / `out_signs`), pure `±1` | 1-bit LSB-first `uint32` (`L<l>.in.<stack>.k<K>.signs` / `*.out_signs`) in `safetensors`, pure `±1`; `rot_in = rot_out = 128` in all published HF checkpoints (general power-of-2 `R >= 128` in `fitq.py`) |
| Codes | 7 codes (`t2..t6` + `plain8`; `t2..t3` use `SyAv`, `t6` uses `Q3` `4c+3f`) | **16 codes** (`fq0p5..fq6` + `plain8`; **no `SyAv`**; `fq2..fq6` all use `Q2/Q3/Q4` split-trellis; `fq6` uses `Q4` `3c+4f`; sub-2-bit adds `V=16`/`V=8` `v16_lin`, `v16_tern`, `u4_v8`, `q2_v8`) |
| Activation route | `a8` (`rot_in` 128..2048) | `a8_block_size: 128`, `rot_in = rot_out = 128` |

### 1.2 Complete 16-Code FitQ 2.0 Table

All trellis streams are planar: `W_c` coarse `u32` words (MSB-first circular ring of `steps * kS` bits) followed by `W_f` planar fine `u32` words (byte lane `v` = weight `v` of step). Coarse multipliers: `K0 = {0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423}`, `K1 = {0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37}`.

| FitQ 2.0 name | Internal name | Code id | Bits | `V` | `L` | `kS` | `f_bits` | Coarse fam | `W` (`W_c+W_f`) | `q` formula | `centre` | `unit` (FP32 hex) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `fq0p5` | `fitq_fq0p5` | 20050 | 0.5 | 16 | 32 | 8 | 0 | `v16_lin` | 4 (4+0) | `c` (0..3) | 1.5 | `0x3F40BFF2` |
| `fq0p75` | `fitq_fq0p75` | 20075 | 0.75 | 16 | 32 | 12 | 0 | `v16_tern` | 6 (6+0) | `c` (0..2) | 1.0 | `0x3FA43882` |
| `fq1` | `fitq_fq1` | 20100 | 1.0 | 8 | 32 | 8 | 0 | `u4_v8` | 8 (8+0) | `c` (0..15) | 7.5 | `0x3E56958A` |
| `fq1p25` | `fitq_fq1p25` | 20125 | 1.25 | 8 | 32 | 10 | 0 | `q2` (`V=8`) | 10 (10+0) | `c` (0..30) | 15.0 | `0x3E18AD25` |
| `fq1p5` | `fitq_fq1p5` | 20150 | 1.5 | 8 | 32 | 12 | 0 | `q2` (`V=8`) | 12 (12+0) | `c` (0..30) | 15.0 | `0x3E19EED5` |
| `fq1p75` | `fitq_fq1p75` | 20175 | 1.75 | 4 | 32 | 7 | 0 | `q2` | 14 (14+0) | `c` (0..30) | 15.0 | `0x3E24ED9B` |
| `fq2` | `fitq_fq2` | 2020 | 2.0 | 4 | 32 | 8 | 0 | `q3` | 16 (16+0) | `c` (0..45) | 22.5 | `0x3E004030` |
| `fq2p5` | `fitq_q3k2p5` | 10325 | 2.5 | 4 | 32 | 10 | 0 | `q3` | 20 (20+0) | `c` (0..45) | 22.5 | `0x3E05617A` |
| `fq3` | `fitq_fq3` | 2030 | 3.0 | 4 | 32 | 8 | 1 | `q2` | 24 (16+8) | `c + 8f` (0..38) | 19.0 | `0x3E18A01C` |
| `fq3p5` | `fitq_q2k3p5` | 10235 | 3.5 | 4 | 24 | 6 | 2 | `q2` | 28 (12+16) | `c + 4f` (0..42) | 21.0 | `0x3E14F4B8` |
| `fq4` | `fitq_t4` | 4 | 4.0 | 4 | 32 | 8 | 2 | `q3` | 32 (16+16) | `c + 4f` (0..57) | 28.5 | `0x3DF62ACF` |
| `fq4p5` | `fitq_q3k4p5` | 10345 | 4.5 | 4 | 32 | 10 | 2 | `q3` | 36 (20+16) | `c + 4f` (0..57) | 28.5 | `0x3DFCE181` |
| `fq5` | `fitq_q3k5` | 1035 | 5.0 | 4 | 32 | 8 | 3 | `q3` | 40 (16+24) | `4c + 7f` (0..229) | 114.5 | `0x3D073D59` |
| `fq5p5` | `fitq_q3k5p5` | 10355 | 5.5 | 4 | 24 | 6 | 4 | `q3` | 44 (12+32) | `3c + 4f` (0..195) | 97.5 | `0x3D1DDC2B` |
| `fq6` | `fitq_q4k6` | 1046 | 6.0 | 4 | 32 | 8 | 4 | `q4` | 48 (16+32) | `3c + 4f` (0..240) | 120.0 | `0x3D116618` |
| `plain8` | `fitq_plain8` | 8 | 8.0 | — | — | — | — | raw `u8 [N,K]` | — | `u - 128` (-128..127) | 128.0 | none |

Value arithmetic (left-to-right FP32): `W~[n, k] = fl32(fl32(fl32(fl32(q) - centre) * unit) * s_row[n])`.  
Unrotation: `W = diag(s_out) H_{rot_out} W~ H_{rot_in} diag(s_in)`.

### 1.3 Published HF Checkpoints Audited
- `wrldsuksgo2mars/Muse-Glimmer-1.5-30B-FITQ2-K6`: 416 `fq6` packed matrices (`rot_in=rot_out=128`), 156 `signs`, 1,020 `exact` (including BF16 `lm_head.weight`). **Ideal first dense smoke/quality target** (uniform `fq6`, 7 shards, already supported by `exllamav3/architecture/muse_glimmer.py`).
- `wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-K3.5`: 31,749 packed (`261` `fq6` trunk + head, `31,488` `fq3p5` routed experts, all `rot_in=rot_out=128`).
- `wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-1.5bpw`: mixed per-expert bitwidths (`19,207` `fq1p25` + `6,926` `fq2` + `5,355` `fq1p75` + `261` `fq6`), proving our MoE loader/dispatcher must support **heterogeneous code types per layer** (and sub-2-bit `V=8`/`V=4` codes).

---

## 2. Runtime Integration Surface Audit

| Criterion | `turboderp-org/exllamav3` (`dev` -> `jraw95/exllamav3`) *(recommended)* | `GGZ14/saber-engine` |
|---|---|---|
| Target models | **NemoChonk-Nano-95B + MTP, Muse Glimmer 1.5, Qwen4, D-Flash 2**, + 50+ archs | Only `qwen4_moe`, `qwen3_5` 27B, `inkling2_loop` (no NemoChonk, no Muse Glimmer) |
| Single-R9700 fit | Native TP=1 ROCm/HIP build already proven on this host's ROCm SDK (`gfx1201`) | Qwen4 MoE native FitQ path is TP=2-first (`docs/FITQ-GUIDE.md`) |
| Existing `gfx1201` Int8 WMMA | **`exllamav3_ext/rocm/igemm_had_rocm.cu`** already has `v_wmma_i32_16x16x16_iu8_w32_gfx12` + fused 128-pt output Hadamard + `svh` epilogue; `exl3_gemv_int8_kernel_hip.cuh` + `exl3_moe_coop_dp4a.cu` have cooperative Int8 decode | **`crates/saber-kernels/hip/tqdmix.hip`** + `flashnext_trunk8i_s128.hip` have production `gfx1201` FitQ 1.0 fused unpack + unsigned×signed `wmma_i32_16x16x16_iu8` + exact `256*acc - c256*sa` epilogue |
| Container & tile alignment | `SafetensorsCollection` already reads sharded `safetensors`; FitQ 2.0 `input_major` `[K/16, N/16, W]` matches EXL3 tile order with zero transpose | Reads monolithic FitQ 1.0 `.fitq` (`[N/16, K/16, W]`, `fp16` `s_row`, `t2..t6`); would need new manifest/safetensors reader + tile-order rewrite |
| Trade-off | Requires writing FitQ 2.0 loader + HIP decode/WMMA kernels in C++/HIP + Python (`LinearFITQ2` + MoE path) | Fastest reference for Qwen4 FitQ 1.0, but cannot run NemoChonk or Muse Glimmer without porting entire model architectures to Rust |

**Recommendation:** Build **first on `jraw95/exllamav3`** (branched off official `turboderp-org/exllamav3` `dev` in `~/.local/src/exllamav3-fitq2`), directly adapting `saber-engine`'s proven `gfx1201` RDNA4 ISA idioms (`__builtin_amdgcn_raw_buffer_load_b32`, `__builtin_amdgcn_alignbit`, analytic lane plans, and unsigned×signed `v_wmma_i32_16x16x16_iu8_w32_gfx12`) into `exllamav3_ext/rocm/`.

### Verified Integration Seams in `exllamav3`
- `loader/safetensors.py`: extend `SafetensorsCollection` (or add `Fitq2ManifestAdapter`) to detect `fitq_manifest.json` (`format=="FITQ"`, `version==2`), verify `meta.signature`/`weights_sha256`, resolve shared `sign_in` (`L<l>.in.<stack>.k<K>.signs`) -> unpacked `fp16` `±1` vectors (or keep packed `u32` bits for register-level sign flips), and expose per-tensor FitQ 2.0 records (`streams`/`u8`, `s_row`, `out_signs`, `code`, `unit`, `rot_in`, `rot_out`).
- `modules/linear.py`: add `is_fitq2_storage()` and `load_fitq2()` alongside `load_exl3()` -> instantiates `LinearFITQ2` (in new `modules/quant/fitq2.py`).
- `modules/block_sparse_mlp.py`: support `LinearFITQ2` experts (initially via per-expert / code-grouped batched dispatch, then fused `tqdmix`-style MoE HIP kernel handling heterogeneous per-expert FitQ 2.0 codes).
- `exllamav3_ext/rocm/`: add `fitq2_decode_rocm.hip`, `fitq2_gemv_wmma_rocm.hip`, `fitq2_igemm_rocm.hip`, and `fitq2_moe_rocm.hip`, bound via `bindings_hip.cpp` and `ext.py`.

---

## 3. Staged Implementation Plan

### Stage A — Bit-Exact CPU & HIP FitQ 2.0 Decoder + Golden Vector Suite (Zero-GPU Prep First)
1. Clone `https://github.com/jraw95/exllamav3` (forked from `turboderp-org/exllamav3`) into `/home/jrmint/.local/src/exllamav3-fitq2`, branch `fitq2/stage-a-decoder` off `dev`.
2. Implement standalone C++17 / HIP header `fitq2_decode.cuh` covering **all 16 codes** (`fq0p5..fq6` + `plain8`), planar coarse/fine bit extraction, and exact left-to-right FP32 value arithmetic (`((float(q) - centre) * unit) * s_row[n]`).
3. Write a CPU + PyTorch test harness in `r9700-fitq2/tests/` (and in the fork) verifying **bit-exact parity (0 ULP on `q`, 0 ULP on rotated FP32 `W~`)** against:
   - All 9 JSON golden files in `GPTQModel/tests/data/fitq/*.json` (`fq2..fq6`, `plain8`).
   - The independent bit-by-bit scalar oracle from `test_exl3_fitq2.py` across all 16 codes (including `fq0p5..fq1p75`).
   - Exact FP64 Sylvester Hadamard unrotation (`R >= 128`) and `fitq_manifest.json` `weights_sha256` / `signature` verification.
4. Once `/tmp/r9700-gpu-serial.lock` is free (`<1 GiB` VRAM used), run the identical golden suite on the HIP GPU decoder (`reconstruct_rotated` + `reconstruct_u8`) and confirm 0-bit mismatch vs CPU.

### Stage B — `gfx1201` HIP Unpack + Hadamard-Rotated Int8 WMMA GEMM/GEMV + Exact FP16/BF16 Reference Path
1. **Exact A16 (FP16/BF16) reference path:** Implement `fitq2_reconstruct_fp16` (unpacks tiles to rotated FP16 `[K, N]` or `[N, K]` with `s_row` applied) + existing `had_r_128` + `hgemm_recon` + output `had_r_128` + `svh`. This gives an immediate bit-verified correctness and KL baseline for every linear and MoE layer before tuning Int8.
2. **Direct Int8 WMMA GEMM (prefill, `M > 16`) — `fitq2_igemm_had_rocm.hip`:**
   - Quantize rotated activations per-128-K-block (`a8_block_size = 128`) into signed `i8` `xq` + FP32 block scale `sx[m, blk]` + exact integer block sum `sa[m, blk] = sum_{k in blk} xq[m, k]` (fused with input sign flip + 128-pt FWHT, following `saber-engine`'s `flashnext_trunk8i_s128.hip`).
   - Unpack FitQ 2.0 tiles into `uint8` `q` (either on-the-fly into WMMA fragments for memory-bound regimes or into an L2/LDS `u8` slab for large `M`, analogous to `igemm_had_rocm.cu`).
   - Execute RDNA4 unsigned×signed WMMA: `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, w_u8, true, x_i8, acc, false)` at full **383 Int8 TOPS** (2048 ops/clk/CU) — **zero centre subtraction inside the K-loop**!
   - Accumulate per-128-block in FP32: `acc_f32 += (float)(2 * acc_i32 - c2 * sa[m, blk]) * (0.5f * sx[m, blk])` (using exact integer `c2 = round(2 * centre)` since every FitQ 2.0 `centre` is an exact integer or half-integer!), then multiply by `unit * s_row[n]` and run the fused 128-pt output Hadamard + `svh` epilogue from `igemm_had_rocm.cu`.
   - For `plain8`: use `q_i8 = u ^ 0x80` (`signed × signed` WMMA, `centre = 0`, `unit = 1.0`), zero centre correction needed.
3. **Fused decode GEMV / small-batch WMMA (`M = 1..16`) — `fitq2_gemv_wmma_rocm.hip`:**
   - Adapt `saber-engine`'s Wave32 `Plan4`/`PlanM` analytic lane plans (`__builtin_amdgcn_raw_buffer_load_b32` + `__builtin_amdgcn_alignbit`) to FitQ 2.0's `input_major` tile order `[K/16, N/16, W]` and all 16 codes (specialized fast paths for `fq4`, `fq3p5`, `fq6`, `fq3`, `fq2`, `fq1p25`/`fq1p5`/`fq1p75`, `plain8`).
   - Split-K across waves per workgroup with LDS reduction + per-row `s_row[n]` + fused 128-pt output Hadamard + `svh`.
4. **Fused MoE kernel (`fitq2_moe_rocm.hip`):**
   - Grouped by code type (or runtime-switched `tqdmix`-style dispatch for heterogeneous experts like `Qwen4-35B-A3B-FITQ2-1.5bpw`), supporting both `M=1..16` decode and LDS-slab prefill.
5. **Verification gate:** Measure max abs error, cosine similarity, and logit KL divergence of the Int8 WMMA A8 path vs the exact A16 reference path across every code (`fq0p5..fq6`, `plain8`).

### Stage C — End-to-End Checkpoint Loading & R9700 Benchmarking
1. **Milestone C1 (Dense uniform `fq6`):** Load `wrldsuksgo2mars/Muse-Glimmer-1.5-30B-FITQ2-K6` in `jraw95/exllamav3`, verify exact A16 vs A8 WMMA KL divergence and token parity against `exllamav3-glimmer`, and benchmark decode (`b=1`) + prefill (`2k/8k`) tok/s under the R9700 cgroup/lock policy (`EXL3_EXPANDABLE_SEGMENTS=0`, `EXL3_GRAPHS=0`).
2. **Milestone C2 (MoE + mixed bitwidths + sub-2-bit):** Load `wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-K3.5` (and `1.5bpw` to exercise `fq1p25`/`fq1p75`/`fq2` + heterogeneous experts), verify KL and benchmark decode/prefill throughput against existing Qwen4 EXL3/GGUF baselines.
3. Publish reproducible benchmark results, KL tables, and kernel notes on `jraw95/exllamav3` (and our project docs).

### Stage D — Optional ROCm Wave32 Port of FitQ 2.0 Encoders (for Quantizing NemoChonk-Nano-95B on R9700)
1. Port the core FitQ 2.0 CUDA encoders from `tpurtell/GPTQModel` (`fitq_fwht.cu`, `fitq_plain8.cu`, `fitq_beam.cu`, `fitq_split_beam.cu`, `fitq_q2_l24.cu`, `fitq_v4.cu`, and optionally `fitq2_v4/v8/v16.cu`) to ROCm Wave32 HIP (`__shfl_xor` / Wave32 ballot masks, reusing the Wave32 conversion idioms proven in `Morrowmake/fitq` `v1.0.4+`).
2. Verify **bit-exact tile parity** against `GPTQModel`'s PyTorch reference search (`encode_tiles_ref`) and `tests/data/fitq/*.json` encode golden vectors.
3. Quantize NemoChonk-Nano-95B-A7B directly on `mint-k12` (streaming layer-by-layer within the 24 GiB RAM cgroup cap) and benchmark FitQ 2.0 vs EXL3 on the R9700.
