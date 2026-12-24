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

## 2. Shipped Implementation Mapping

All planned Stages A through F are implemented and merged on [`jraw95/exllamav3`](https://github.com/jraw95/exllamav3) branch [`fitq2/stage-c-qwen4`](https://github.com/jraw95/exllamav3/tree/fitq2/stage-c-qwen4):
- **Format, manifest, & CPU/GPU decoder:** `exllamav3/modules/quant/fitq2_spec.py`, `exllamav3/loader/fitq2_manifest.py`, `exllamav3/exllamav3_ext/quant/fitq2_decode.{cu,cuh}`
- **Direct packed `gfx1201` Int8 WMMA GEMV / IGEMM / MoE / Verify:** `exllamav3/exllamav3_ext/rocm/fitq2_lane_rocm.cuh`, `fitq2_wmma_rocm.{cu,cuh}`, `exllamav3/modules/quant/fitq2.py`, `exllamav3/modules/block_sparse_mlp.py`
- **Qwen4 fusion & DFlash2 draft acceleration:** `exllamav3/exllamav3_ext/rocm/gr_wmma_rdna.cuh`, `hgemm_skinny_rdna.cuh`, `exllamav3/exllamav3_ext/gdn.cu`, `exllamav3/model/hip_graph.py`
- **End-to-end R9700 benchmarks & LocalMaxxing verified runs:** [docs/qwen4-fitq2-benchmarks.md](qwen4-fitq2-benchmarks.md)
