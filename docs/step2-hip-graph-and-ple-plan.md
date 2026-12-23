# Revised Step 2 & Step 3 Plan (Post-Opus 5.6 Deep Dive)

Date: 2026-12-23
Reviewed by: Claude Opus 5.6 (`xhigh` read-only audit against `jraw95/exllamav3` `a4de11f0`)
Hardware: AMD Radeon AI PRO R9700 (`gfx1201`, ECC-off `31.86 GiB` VRAM, `628.7 GB/s` read roof, `335 Int8 TOPS`, `3.2 us` GPU-side launch floor; `mint-k12` 30.1 GiB zero-swap RAM)

## 1. Key Revisions from Opus 5.6 Audit

Whole-body HIP Graph capture (`modules[4..44]`) as originally proposed is **rejected** due to six blocker correctness traps and ROCm's launch ceiling:

1. **Sparse attention (QSA, >2,051 tokens) is uncapturable** (`attn.py:1301`, `qsa_indexer.py:786-816`, `qsa_triton.py:949`): `pos0`, block counts, and launch grids are host scalars that change every round.
2. **Dense paged attention silently drops keys past captured `split_len`** (`triton_paged.py:1766-1781`, `:1192`): the Stage D `test_hip_graph.py` probe stopped at step 96, one token before key 97 would have been dropped silently, and seeded `dev_cache` with string keys instead of `(id(v), device)` (`tensor.py:141`).
3. **`MoeScratch` and `get_scratch` can dangle under a live graph** (`fitq2_wmma_rocm.cu:1709-1914`, `tensor.py:247-267`, `qsa_indexer.py:568`): any larger prefill reallocates the static pool and frees pointers baked into a captured graph.
4. **Graph replay skips required host side effects** (`gated_delta_net.py:399-412` `spec_shape`, `hyperconnections.py:907-912` tap append, `sliding_attn.py:1130-1165` drafter ring shift, `block_sparse_mlp.py:1731` `dispatch_counts`).
5. **Process-wide shared slot tensors** (`recurrent_util.py:7-15`): parity flips on rewind; graphs must copy into private staging tensors kept away from `PLELayer`'s CPU reads (`ple.py:696,731`).
6. **ROCm HIP Graph ceiling (`graph.cu:15-20`)**: HIP graph replay does **not** reduce the `3.2 us` GPU-side kernel launch floor (~2.2 ms across ~700 launches). Realistic Step 2 gains are **`~1.0–2.0 ms/rd`** (`18.6 -> 16.5–17.6 ms/rd`, `code_nothink` `254 -> ~269–287 tok/s`), not `15 ms/rd`. **Kernel fusion (Step 3)** — deleting launches in `GatedResidual` (`3.08 ms`, 81 pairs) and `GatedDeltaNet` (`3.62 ms`, 30 layers) plus quantizing the 5-layer FP16 drafter (`2.13 ms`) — is the bigger lever for breaking `300+ tok/s` on `code_nothink`.

### PLE Corrections
- **Drop Linux `prefetch_decode` work:** Linux already runs the async C++ gather (`model.py:501`, `ple.py:764-790`); the `_WINDOWS` branch (`row_table.py:504`) is a Windows fallback.
- **Skip VRAM hot cache & keep RAM cache opt-in (64–256 MiB):** Warm rows already hit the Linux page cache (measured `0.45 ms` GPU / `0.56 ms` CPU is not NVMe latency).
- **Fix `EXL3_HOST_MEM_RESERVE_MB` default** (`row_table.py:144`): raise from `2048` to `>= 4096` MB so caching stays safely above `earlyoom`'s `~2.4 GiB` kill threshold.
- **Add batched `PLELayer` fast path (`ple.py:829`):** Currently gated on `bsz == 1`, forcing `bsz=4/8/16` onto the slow stacked path.

## 2. Revised High-ROI Execution Sequence

### Track A — Revised Step 2 (Generator, Draft Graph, Safe GDN+MoE Segments, PLE Fix)
Expected gain: **~1.0–2.0 ms/rd** (`code_nothink` `254 -> ~270–287 tok/s`, `copy_edit` `357 -> ~390–405 tok/s`), plus batched `PLELayer` boost.

1. **Commit 1 — Uninstrumented timeline & parity diagnostics:** Measure uninstrumented per-phase GPU idle gaps, test `DEBUG_HIP_GRAPH_*` flags in `libamdhip64`, and verify exact logit parity harness (`max_abs_diff` at same width, draft IDs, and accept counts per round, not just greedy text).
2. **Commit 2 — Generator fast paths (`generator.py`):**
   - **Batched greedy readback** (`generator.py:2209-2215`): 1 argmax + 1 pinned copy for plain greedy jobs (preserving per-position RNG draws and first-token finite check) -> est. `0.1–0.4 ms/rd`.
   - **Overlapped `update_kv_from_target`** (`generator.py:2218`, `:2435-2453`): launch fixed-width tap projection before the host sync, commit accepted rows after -> est. `0.3–0.5 ms/rd`.
3. **Commit 3 — `MoeScratch` fixed reservation + epoch (`fitq2_wmma_rocm.cu`):** Pre-reserve `MoeScratch` at fixed capacity, expose a monotonic scratch epoch, and refuse graph replay on mismatch.
4. **Commit 4 — `HipGraphCache` core + 5-layer DFlash2 draft graph:** Private staging buffers, separate graph pool, explicit `_decode_state_prep` eager before replay (keeps `sliding_attn.py` ring shift safe), `EXL3_GRAPHS=0` asserted, `capture_error_mode="thread_local"`, default off -> est. `0.4–0.8 ms/rd`. Keep `SparseHead`, `gdn_rewind`, and variable-length KV commit eager.
5. **Commit 5 — Position-independent target GDN+MoE segments (keep only if >=0.3 ms/rd gain):** Capture only the 10 runs between attention blocks (layers `1–2, 4–6, 8–10, ..., 36–38` = 29 blocks) at widths `1, 8, 16`, leaving all 10 `Attention` blocks, final mixer, and `lm_head` eager so contexts >2,051 work cleanly. Flush/stage `hc_pending` at segment boundaries and restore `spec_shape` + `dispatch_counts` after replay. **Drop Commit 5 if uninstrumented saving is `< 0.3 ms/rd`.**
6. **Commit 6 — PLE reserve safety & batched fast path:** Raise `EXL3_HOST_MEM_RESERVE_MB` default to `4096` (`row_table.py:144`), extend `ple_forward_streams_decode` fast path (`ple.py:829`) to `bsz > 1`.

### Track B — Step 3 (The Bigger Lever for `300+` `code_nothink` & `1,150+` `bsz=16`)
Because ROCm HIP Graph replay keeps the `3.2 us` GPU-side launch cost, deleting launches and memory round-trips is where the next big jump lives:
1. **Single-launch fused `GatedResidual` (`gr_dots + gr_finalize` -> 1 kernel, `gr_wmma_rdna.cuh`):** Cuts 81× two-kernel sync pairs (`3.08 ms` -> target `~1.5–1.8 ms`, saving `~1.3–1.5 ms/rd` on BOTH base decode and verify!).
2. **Fused `GatedDeltaNet` (`conv1d + silu + qkv_norm + delta_rule + gated_norm`, `gdn.cu`):** Cuts 30× multi-launch recurrent chains (`3.62 ms` -> target `~2.0–2.4 ms`, saving `~1.2–1.6 ms/rd`!).
3. **Quantized / Int8-WMMA DFlash2 5-layer drafter (`2.13 ms` FP16 -> `~0.9–1.2 ms`):** Halves the 790 MB FP16 drafter memory traffic.

## 3. Mandatory Stress Tests for Any Graph Commits (Commits 4–5)
Verify `max_abs_diff` on logits (not just top-1) plus per-round draft IDs & accept counts across:
- Long context crossing `2,051` tokens (dense -> QSA sparse transition)
- Width switches `8 -> 16 -> 8` with partial accepts & rewinds
- Large prefill between replays with freed VRAM poisoned (`MoeScratch` dangling-pointer check)
- Multi-job slot & parity rotation
- Job cancellation and banned-string rewind
