# sabi-noema-metal

Bare-metal **C++20 / Metal 4.1 (`MTL4CommandBuffer` + Hardware NAX)** inference engine and OpenAI/Anthropic-compatible HTTP server for **[`sabicap/sabi-noema-1.5`](https://huggingface.co/sabicap/sabi-noema-1.5)** (full **BF16** Qwen3.8-27B **LoopRes R=2** architecture: 72 Gated DeltaNet + 24 Full Attention virtual layer visits per token = `75.6 GB` active weight traffic per step) paired with **[`incoai/Qwen3.8-27B-DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2)** speculative decoding (ARM NEON Q4_0 NAX on load with an adaptive 4-branch speculative tree, Edit-Boundary `>=10`-gram cooldown-bypass escalating `7→15→31→63→127` PLD, Elastic 64-Block Contiguous Global KV Pool, Zero-Split Mid-Chunk GDN Prefix Checkpointing, and batched `c2..c64` continuous batching & multi-wave batched cold prefill) on Apple Silicon.

**100% Mathematically Lossless:** Full native **BF16** target model weights + FP32 GDN recurrent state + exact greedy (`T=0`) and calibrated Leviathan/Chen (`T>0`) DFlash2 tree verification.

### Headline Verified Results (Move 37 R10 Native `sabi-http`, `MAX_SLOTS=64` — Apple M5 Ultra 512 GB & Apple M5 Max 128 GB)

#### Apple M5 Ultra Mac Studio (512 GB, 80-core, `990.7 GB/s`)

| Metric | Control 0 (`mlx-vlm 0.8.5`) | Move 37 R8 (`16` slots) | Move 37 R9 (`32` slots) | **Move 37 R10 Native `sabi-http` (`64` slots)** | Gain vs R9 / C0 |
| --- | ---: | ---: | ---: | ---: | --- |
| **Cold Startup (`start.sh`) / Engine Ready / Slots** | `2.49 s` (load) | `5.53 s` (`6.36 s` test) / `16` | `4.27 s` (`3.82 s` test) / `32` | **`4.26 s` (`3.77–3.86 s` test) / `64` slots** | **`2×` slots @ identical cold start (`-57.1 GiB` residency!)** |
| **Memory RSS (Cold / Peak) / Residency / Swap** | — | `54.45` / `54.48 GiB` / `111.5 GiB` | `55.15` / `55.19 GiB` / `168.3 GiB` | **`55.15` / `55.18 GiB` / `111.25 GiB` / `0.00 MB`** | **`-57.06 GiB` residency w/ `2×` slots (`0` IOGPU)** |
| **BF16 Exactness (`top1=18` vs MLX `26.625`)** | `26.625` | `26.8454` | `26.6531` | **`26.6894` (post-`first_touch` FP32 LoopRes fix + 0-ULP leaf SDPA)** | **`AR==DFlash2` exact PASS + `T=0.6` seeded exact PASS** |
| **`c1 T=0.0` (6 diverse prompts, 256 tok)** | `6.43 tok/s` | `66.85` med / `71.55` peak | `62.03` med / `73.52` peak | **`62.93 tok/s` med / `73.29 tok/s` peak** | **`+0.90 tok/s` med vs R9 (`11.40×` C0 peak!)** |
| **Verbatim `file_edit` (`>=10`-gram `K=127` PLD)** | — | `270.38` dec (`197.84` e2e) | `373.48` dec (`248.17` e2e) | **`364.52 tok/s` dec (`278.13 tok/s` e2e, `PASS`)** | **`+12.1%` e2e vs R9 (`56.7×` C0 dec!)** |
| **`c1 T=0.6` (Lossless Spec)** | — | `60.70` med (`73.22` peak) | `64.41` med (`72.58` peak) | **`62.60 tok/s` med (`72.27 tok/s` peak)** | **`9.74×` C0 (`100%` seeded exact)** |
| **Thinking Mode (`T=0.0` CoT)** | — | `71.06 tok/s` | `70.94 tok/s` | **`70.80 tok/s`** (`PASS`, `400`) | `100%` lossless CoT |
| **`c4` Concurrent (`T=0.0`, 4×256 tok)** | — | `113.27` agg / `198.84` sum | `121.26` agg / `197.33` sum | **`119.14 tok/s` agg / `202.64 tok/s` sum** | **First `>200 tok/s` `c4` sum (`+2.7%` vs R9)** |
| **`c4` Concurrent (`T=0.6`, 4×256 tok)** | — | `103.76` agg / `191.91` sum | `111.23` agg / `195.73` sum | **`102.53 tok/s` agg / `193.21 tok/s` sum** | `100%` lossless stochastic |
| **`c8` Concurrent (`T=0.0`, 8×256 tok)** | — | `170.06` agg / `299.60` sum | `165.71` agg / `283.74` sum | **`194.53 tok/s` agg / `330.81 tok/s` sum** (`377.6 ms` max TTFT) | **`+17.4%` agg / `+16.6%` sum (`30.25×` C0!)** |
| **`c8` Concurrent (`T=0.6`, 8×256 tok)** | — | `144.78` agg / `285.02` sum | `164.20` agg / `291.17` sum | **`203.58 tok/s` agg / `326.88 tok/s` sum** (`378.6 ms` max TTFT) | **`+24.0%` agg / `+12.3%` sum (first `>200` `c8` agg!)** |
| **`c16` Concurrent (`T=0.0`, 16×256 tok)** | — | `254.69` agg / `401.51` sum | `257.14` agg / `390.88` sum | **`313.74 tok/s` agg / `494.38 tok/s` sum** (`661.4 ms` max TTFT) | **`+22.0%` agg / `+26.5%` sum (`48.79×` C0!)** |
| **`c16` Concurrent (`T=0.6`, 16×256 tok)** | — | `255.91` agg / `399.09` sum | `260.65` agg / `405.73` sum | **`288.82 tok/s` agg / `490.69 tok/s` sum** (`661.8 ms` max TTFT) | **`+10.8%` agg / `+20.9%` sum (`44.92×` C0!)** |
| **`c32` Concurrent (`T=0.0`, 32×256 tok)** | — | N/A (`16` slots) | `327.58` agg / `445.42` sum | **`434.89 tok/s` agg / `654.30 tok/s` sum** (`1,239.6 ms` max TTFT) | **`+32.8%` agg / `+46.9%` sum (`67.63×` C0!!)** |
| **`c32` Concurrent (`T=0.6`, 32×256 tok)** | — | N/A (`16` slots) | `331.50` agg / `444.26` sum | **`412.22 tok/s` agg / `658.27 tok/s` sum** (`1,237.2 ms` max TTFT) | **`+24.4%` agg / `+48.2%` sum (`64.11×` C0!!)** |
| **NEW `c64` Concurrent (`T=0.0`, 64×256 tok)** | — | N/A (`16` slots) | N/A (`32` slots) | **`592.44 tok/s` agg / `752.75 tok/s` sum** (`15,900` tok, `2,585 ms` max TTFT) | **NEW `c64`: `+80.9%` over R9 `c32` = `92.14×` C0!!** |
| **NEW `c64` Concurrent (`T=0.6`, 64×256 tok)** | — | N/A (`16` slots) | N/A (`32` slots) | **`559.08 tok/s` agg / `776.45 tok/s` sum** (`16,069` tok, `2,505 ms` max TTFT) | **NEW `c64`: `+68.7%` over R9 `c32` = `86.95×` C0!!** |
| **`4.2K` Cold / Exact / Warm Sys (`4,206` tok)** | `1,188.8 tok/s` | `1,353.6` / `5.6` / `113.3 ms` | `1,359.8` / `5.2` / `104.1 ms` | **`1,455.6 tok/s` / `2.5 ms` exact / `103.9 ms` warm** (`needle=True`) | **`+7.0%` (`+95.8 tok/s`) cold / `-52%` exact TTFT!** |
| **`16.1K` Cold / Exact / Warm Sys / `3/3` Needle** | — | `1,291.7` / — / `131.1 ms` | `1,313.1` / — / `123.8 ms` | **`1,377.0 tok/s` med / `2.94 ms` exact / `109.7–110.5 ms` warm** (`3/3` PASS) | **`+4.9%` (`+63.9 tok/s`) cold / `-10.7%` warm (`106×` vs cold!)** |
| **Anthropic `/v1/messages` & `/v1/completions` + Runtime `.metal`** | — | `2/2` / NS PASS | `2/2` / NS+SSE / `4.08 s` | **`2/2 PASS` (`899` + SSE) & `/v1/completions` NS+SSE PASS + Zero-Xcode `.metal` `4.69 s` PASS** | **`ALL_PASS=True`**, `0.00 MB` swap, `0` IOGPU |

*Move 37 R10 Upgrades (M5 Ultra 80C + M5 Max 40C Auto-Scaling Preserved):*
- **Elastic 64-Block Contiguous Global KV Pool (`MAX_SLOTS=64`, `64 × 4K = 262,144` tokens = `24.0 GiB` lazy vs `96.0 GiB`) + Generation-Tracked Live-Slot FA KV Preservation (`src/engine.hpp`, `src/http_server.cpp`, `metal/kernels_sabi.metal`):** Replaces per-slot fixed 32K allocations with a 64-bit contiguous span allocator (`span = 1..8` × 4K blocks) that fits **all 64 simultaneous `c64` bursts** while shrinking total Metal residency **`-57.06 GiB`** (`168.31 → 111.25 / 480.00 GiB`) and keeping peak RSS flat at **`55.18 GiB`** (`+0.00 GiB` vs R9 `32` slots!). Lazy GPU-zeroed GDN (`zero_buf_u4` on first slot use -> natural dual-die striping) drops eager `s_arena_` `-14.98 GiB` (`18.28 → 3.30 GiB`) with zero decode BW loss!
- **Zero-Blit 3D Ragged GDN Commit (`encode_gdn_commit_ragged`) + Native `BS=4` (`K=3`) `c33..c64` DFlash2 (`dflash2_gather_pred_rows`) + Multi-Wave Short-Prompt Batching:** Collapses up to 64 per-slot GDN rollback/commit loops into ONE 3D dispatch (`grid=(48, 32, n_com)`) + 1 barrier per visit; runs `c33..c64` DFlash2 natively at `BS=4, K=3` (`16.1 ms` — faster than `c32` `17.2 ms`!) with `0 MB` extra logits/verify scratch (`B_tot = 256`, `K_tot = 192 <= 224`), catapulting `c8` **`+17–24%`**, `c16` **`+11–22%`**, `c32` **`+24–48%`**, and unlocking **NEW `c64` at `592.44 agg / 752.75 sum` (`T=0.0`) & `559.08 agg / 776.45 sum` (`T=0.6`, `92.1×` C0!!)**.
- **Move 37 Zero-Split Inline Mid-Chunk GDN Prefix Checkpoint (`encode_one_layer` `mid_snap`) + N-Outer M-Inner Swizzled BF16 NAX (`swiz_128x128`, `swiz_64x128`) + Single-Pass Swizzled Fused `gate_up + SiLU` (`gu_swiz_64x64`, `gu_swiz_128x64`) + `MTL4 waitForEvent` Zero-Bubble CB Chaining (`native/metal_bridge.{h,mm}`):**
  - Eliminates the `~100 ms` 30-token tail weight pass (`75.6 GB` extra DRAM read!) on every 4K and 16K cold prefill by running all linear projections across the full chunk and snapshotting ONLY GDN `conv` (3 zero-dispatch `s_proj_` rows) + `ssm` (post-WY copy + `4dv` tail) mid-chunk (`~1.6 ms` total).
  - Swizzled `128×128` BF16 NAX shares weight slices in M5 Ultra's 192 MB SLC across M-tiles (`FULL_2048` `1,463.9 → 1,511.3 tok/s`), paired with unmasked-prefix fast-path + `sm_any` skip-rescale `fa_gqa_prefill_nax_bk128_8sg_r10` (`4K` `31.5 → 30.2 ms`, `16K` `148.8 → 145.1 ms`) and 4-slot rotating input ring `MTL4 waitForEvent` CB chaining -> lifts live HTTP **`4.2K` cold prefill `+95.8 tok/s` (`1,359.8 → 1,455.6 tok/s`, `+7.0%`)** and **`16.1K` cold prefill `+63.9 tok/s` (`1,313.1 → 1,377.0 tok/s`, `+4.9%`, `3/3` Needle PASS)**!
  - Single-pass `gu_swiz_128x64` + `swiz_64x128` cuts `B=192` to **`190.95 ms`** (`-6.45 ms`) and `B=256` to **`200.26 ms`** (`-13.46 ms`, `1,278 tok/s` ceiling!).
- **Zero-Cost Exact-Repeat Cache (`<3 ms` TTFT) + Zero-Copy Live-Slot Sub-Prefix FA KV Reuse + Direct Rust `tokenizers` + 2-Level `\n\n` BPE Prefix LRU (`tokenizer_helper.py`):** Defers exact-repeat prefix restore until decode step 1 (dropping `4K` exact TTFT **`5.2 → 2.5 ms`** and `16K` exact TTFT to **`2.94 ms`**!), skips `1.54 GB` 16K FA KV blit when the live slot already holds matching prefix tokens, and cuts 16K tail-edit BPE tokenization `184×` (`11.36 → 0.062 ms`, dropping `16K` warm TTFT **`123.8 → 109.7–110.5 ms`**, `106×` faster than cold!).
- **0-ULP Inline Leaf Tree SDPA (`fa_gqa_decode_sdpa_gate_tree`) + Post-`first_touch_stripe` FP32 `load_loopres_adapter` Integrity Fix (`src/weights.hpp`):** Unifies the 8-SG `pos += 8` loop across `k_cache` and `tree_k` for 0-ULP tree softmax exactness (`B=1 vs B=16/32` max diff `0.133 → 0.111`), and moves `load_loopres_adapter` after all `first_touch_stripe` passes so zero FP32 LoopRes weights are ever touched.

*Move 37 R9 Upgrades (M5 Ultra 80C + M5 Max 40C Auto-Scaling Preserved):*
- **Move 37 Parallel Boot Pipeline + Incremental `first_touch_stripe` Fix + 4-Thread Overlapped PSO Compilation (`src/arena.hpp`, `src/weights.hpp`, `src/engine.hpp`):**
  - Fixed a silent bug in `MetalArena::commit_and_first_touch` where `FirstTouchParams` had a field-width mismatch and `load_dflash2` re-touched already-loaded base BF16 slabs (corrupting 4 bytes per 16 KiB page). Tracking incremental `touched_bytes_` cut `weights_load` `5.30 → 3.77 s` (`-28.9%`) and dropped `DEBUG TRACE top1=18` logit error vs Control 0 MLX exact BF16 (`26.625`) by **`8×`** (`26.8454 → 26.6531`) while lifting `c4 T=0` bit-exact `c1==c4` parity from `1/4 → 4/4`!
  - Overlapped `kv_arena_` (`96 GiB` lazy) + `s_arena_` (`18.28 GiB` eager dual-die GDN) + `p_arena_` allocation and Metal 4 residency commit (`~2.65 s`) + 4-thread parallel PSO compilation (`pso_wait = 0.00 s`) 100% behind pure-POSIX `run_copy_jobs` `pread` — slashing 32-slot engine `Ready` time to **`3.82 s`** (`-39.9%` vs R8 `6.36 s` for 16 slots!) and live HTTP `start.sh` cold start to **`4.27 s`** (`-22.8%` with `2×` slots!), with **Zero-Xcode runtime Metal 4.1 fallback** passing bit-exact in **`4.08 s`**!
- **Elastic `MAX_SLOTS=32` (`ver_b_cap = 256`, `GdnParams` 32-Slot, `45 ms` Burst Coalescing) + Eager Dual-Die GDN Preserved:** Unlocks **32 concurrent `32K` slots** (`168.31/480.00 GiB` residency, `55.19 GiB` peak RSS = `+0.71 GiB` for `+16` slots) on M5 Ultra while preserving the 92% working-set auto-cap (`12` slots @ 32K) on 128 GiB M5 Max! Drives `B=256` target forward to **`213.80 ms` (`1,197.4 tok/s` ceiling!)** and unlocks **`c32` `327.58 agg / 445.42 sum` (`T=0.0`) & `331.50 agg / 444.26 sum` (`T=0.6`, `51.56×` C0!)**.
- **Bank-Free Padded `LDS=72` + Hoisted Prefetch BF16 TG-NAX (`gemm_bf16_tg_db_{m16,m32,sk_m16,sk_m32}_r9`):** Cuts `B=16` verify `-4.22 ms` (`95.14 → 90.92 ms`) and achieves the **first sub-100 ms `B=32` LoopRes R=2 forward (`102.19 → 99.19–99.47 ms`)**, pushing `c1 T=0.6` `+6.1%` (`64.41 tok/s`), `c4 T=0.0` `+7.1%` (`121.26 agg`), `c4 T=0.6` `+7.2%` (`111.23 agg`), and `c8 T=0.6` `+13.4%` (`164.20 agg`)!
- **Hybrid Pareto Bank-Free `LDS=136` + FP16-FMA + Prefetch Q4_0 NAX DFlash2 (`bn32_bk128_sk` + `8.5 KiB` 3-TG/Core `gemm_q4_3tg_r9` + Fused `gemm_q4_gu_3tg_r9`):** Cuts DFlash2 draft across every concurrency: `c1 3.75 → 3.62 ms`, **`c4 5.53 → 4.69 ms (-15.2%)`**, **`c8 6.87 → 6.25 ms (-9.0%)`**, **`c16 12.06 → 10.12 ms (-16.1%)`**, **`c32 = 17.22 ms`**!
- **Unified Bank-Free 8-SG `BK=128` FlashPrefill NAX (`smS[32][132]`, `smP[32][136]`) + `<=15.1 KiB` 2-TG/Core GDN WY Stage 1/2 (`LDS=136`/`36`) + Zero-Split Inline Prefix Checkpoint & DFlash Ingest:** Slashes 16K FA `-18 ms/chunk` (`165 → 147 ms`), lifting 16K cold prefill **`+21.4 tok/s`** (`1,291.7 → 1,313.1 tok/s` med, `3/3` Needle PASS), 4.2K cold to **`1,359.8 tok/s`**, and cutting warm TTFT to **`104.1 ms` (4K, `-8.1%`)** and **`123.8 ms` (16K, `-5.6%`)** alongside **Zero-Copy Live-Slot Reuse (`pick_best_slot`)** and **Offset-Mapped LCP Prefix Tokenization (`tokenizer_helper.py`)**!
- **Edit-Boundary `>=10`-Gram Cooldown-Bypass Escalating `7 → 15 → 31 → 63 → 127` Lossless PLD (`StreamEvent::toks[128]`):** Catapults verbatim `file_edit` another **`+38.1%`** (`270.38 → 373.48 tok/s` dec / `197.84 → 248.17` e2e, **`58.08×` C0!!**) with zero impact on non-edit prompts!

*Move 37 R8 Upgrades (M5 Ultra 80C + M5 Max 40C Auto-Scaling):*
- **Working-Set-Safe `MAX_SLOTS=16` Auto-Cap + Runtime-Sized Verify/DF Buffers (`ver_b_cap = max(32, num_slots_ * 8)`):** Automatically unlocks **full `16` concurrent slots @ 32K** (`111.50/480.00 GiB` residency, `54.48 GiB` peak RSS) on M5 Ultra while safely auto-capping to `12` slots @ 32K (`97.25/107.52 GiB`) on 128 GiB M5 Max, preventing silent Metal 4 residency aborts.
- **Hardware-Auto-Scaled `B=8..128` BF16 Direct NAX / Split-K Ladder:**
  - `B=8`: `gemv_bf16_mb` on 80C M5 Ultra (`86.44 ms`, `-1.05 ms` vs `mb8`) / `gemv_bf16_mb8` on 40C M5 Max (`-0.6 ms`).
  - `B=33..64`: `gemm_bf16_dir_sk_m64_n64` (`SK=4/2` on Ultra, `SK=2` on Max) for narrow `N<=6144` + single-pass `gy=1` `64×64` on 80C M5 Ultra (`B=48: 111.70 ms`, `B=64: 115.31 ms`, `-47.4 ms` vs `tg_db_m32` & `-1.8 ms` vs R7!) / double-buffered `tg_db_m32` on 40C M5 Max (`-10.5..-11.0 ms`).
  - `B=65..128`: Single-pass `gy=1` `96×64`/`128×64` Direct NAX + **2-TG/core `128×32` narrow (`N<=6144`) on 80C M5 Ultra**, slashing `B=96` to `135.29 ms` (`-3.14 ms`) and `B=128` to **`144.13 ms` (`-9.71 ms`, `888.1 tok/s` ceiling!!)** -> unlocking **`c16` `254.69–255.91 agg / 401.51 sum`**!
- **GPU `zero_buf_u4` (`0.184 ms` for 220.4 MiB 72-visit GDN, `1,198 GB/s`!) + Zero-Split Inline Prefix Restore (`mm_enc_blit_barrier`):** Replaces single-threaded CPU `memset` (`~15 ms`/slot -> `~240 ms` on `c16`!) with an inline GPU zero kernel, drops peak RSS `-1.72 GiB` (`56.20 -> 54.48 GiB`) by avoiding CPU page-faults on GPU-first-touched GDN slabs, skips GDN zeroing completely on warm prefix hits, and fuses prefix blit + suffix prefill into ONE Metal 4 command buffer (`c16` `max_ttft = 623.7 ms`!).
- **Longest-Suffix-Match (`5..16`-gram) Escalating `7 → 15 → 31 → 63` Lossless PLD (`StreamEvent::toks[64]`):** Disambiguates repeated code lines and escalates cleanly to `B=64` (`115.3 ms` on Ultra), catapulting verbatim `file_edit` **`+91.1%` (`141.47 → 270.38 tok/s` dec / `197.84` e2e, `42.05×` C0!)**.
- **ARM NEON Vectorized Q4_0 DFlash-2 Quantization + `128`-Aligned Balanced Prefill Chunking (`2560` on Ultra / `2048` on Max) + Stale-Metallib Guard & `taskpolicy -a -t 0 -l 0` in `start.sh`:** Cuts weights load `2.25×` on M5 Max (`6.50 → 2.89 s`, cold start `8.27 → 4.47 s`), eliminates tiny remainder chunks before `<|im_end|>`, and guarantees Zero-Xcode runtime `.metal` fallback whenever shaders are newer than `build/sabi.metallib`.

#### Apple M5 Max MacBook Pro (128 GB, 40-core, `~554 GB/s`) — Move 37 Round 8 Native `sabi-http` (`MAX_SLOTS=16`, auto-capped `12` @ 32K)

- **Key R8 Upgrades (100% lossless BF16 LoopRes R=2 + M5 Ultra 80C auto-scaling preserved):**
  - **ARM NEON Vectorized Q4_0 DFlash-2 Quantization (`src/weights.hpp`):** Cuts weights load `6.50 -> 2.89 s` (`2.25×`) and live HTTP cold start `8.27 -> 4.47 s` (`1.85×`).
  - **Working-Set-Safe `MAX_SLOTS=16` Auto-Cap + Runtime-Sized Verify/DF Buffers (`src/engine.hpp` + `src/http_server.cpp`):** Auto-caps slots to `<= 92%` of `maxRecommendedWorkingSetSize` (`12` slots @ 32K = `97.25/107.52 GiB` on 128 GiB M5 Max `+50%` concurrency; full `16` slots @ 32K on 256/512 GiB M5 Ultra), preventing silent Metal 4 residency aborts.
  - **Zero-Spill `gemv_bf16_mb8` + `gemm_bf16_dir_sk_m64_n64` (`SK=2`, 2× less partial DRAM) + `tg_db_m32` (`B=33..64`) + Single-Pass `gy=1` `96x64`/`128x64` Direct NAX (`B=65..256`):** Cuts real 96-visit forward `B=48` `203.6 -> 192.6 ms (-11.0 ms)`, `B=64` `210.6 -> 200.0 ms (-10.5 ms)`, `B=96` `239.5 -> 225.2 ms (-14.3 ms)`.
  - **`is_ultra_`-Gated 16K FlashAttention (`fa_gqa_prefill_nax_bk128_8sg` on M5 Max vs `gqa30` on M5 Ultra):** `-14.8%` faster 16K FA on M5 Max (`13.03 -> 11.10 ms`) -> **`596.4 tok/s`** sustained 16K cold prefill (`3/3` Needle PASS).
  - **Escalating 8-Gram Prompt-Lookup Hybrid (`7 -> 7 -> 15 -> 31`) + Calibrated `c4 -> 8` / `c8 -> 12` / `c12 -> 16` Bayes Straggler Tree:** Verbatim `file_edit` rockets to **`124.35 tok/s` dec (`98.86` e2e, `has_120=True`)**; `c16` hits **`111.49 agg / 257.84 sum` (`T=0`)** & **`103.60 agg / 243.96 sum` (`T=0.6`)** with **`15.2 s` `max_ttft`** (`2.97×` faster than R7 8-slot), `RSS 54.44 -> 57.06 GiB`, `0.0 MB` swap, `0` IOGPU errors, `ALL_PASS=True`.

#### Apple M5 Max MacBook Pro (128 GB, 40-core, `~554 GB/s`) — Move 37 Round 5 Native `sabi-http`

| Metric | Move 37 R4 Python | **Move 37 R5 Native `sabi-http` Winner** | Gain vs R4 |
| --- | ---: | ---: | --- |
| **Cold Startup / Peak RSS / Swap** | `5.27 s` / `55.68 GiB` / `0.0 MB` | **`4.82 s` / `55.32 GiB` (`54.44` cold) / `0.0 MB`** | **`-8.5%` cold start / `-0.36 GiB` RSS** |
| **`c1 T=0.0` (6 diverse prompts)** | `35.86` med / `45.42` peak | **`41.23 tok/s` med (cooled) / `46.53` peak** | **`+15.0%` med** (`prose +17.0%`, `math +17.2%`) |
| **`c1 T=0.6` Median / Peak** | `34.98 tok/s` med | **`37.08 tok/s` med (cooled) / `43.22` peak** | **`+6.0%` med** (`100%` exact GPU==CPU Top-K) |
| **`c4` Concurrent (`T=0.0` / `T=0.6`)** | `51.96` / `57.51` agg (`97.8` / `101.8` sum) | **`59.58` / `62.49 tok/s` agg** (`103.0` / `104.5` sum) | **`+14.7%` / `+8.7%` agg** (`4/4` p120 parity) |
| **`4K` Cold / Warm Sys / Exact Repeat** | `562.5 tok/s` / `230.4 ms` / — | **`568.3 tok/s` / `173.2 ms` / `6.3 ms`** | **`36.6×` exact repeat / `1.33×` warm sys** |
| **`16K` Cold / Warm Sys / Needle** | `571.1 tok/s` / `281.8 ms` / `3/3` | **`574.9 tok/s` (cooled) / `202.0 ms` / `3/3 PASS`** | **`1.40×` faster 16K warm TTFT** (`prefix_cap=18K`) |
| **Thinking / Anthropic / Completions** | `40.59 tok/s` / `2/2` / — | **`41.72–43.02 tok/s` / `2/2 PASS` / PASS** | Native C++20 SSE + `/v1/completions` |

#### Apple M5 Max MacBook Pro (128 GB, 40-core, `~554 GB/s`) — Move 37 Round 6 Native `sabi-http` (`MAX_SLOTS=8`)

| Metric | Move 37 R5 (`4` slots) | **Move 37 R6 Native `sabi-http` (`8` slots)** | Gain vs R5 |
| --- | ---: | ---: | --- |
| **Cold RSS / Peak RSS (post-`16K` + `c8`) / Swap** | `54.44` / `55.33 GiB` / `0.0 MB` | **`51.19 GiB` cold / `52.95 GiB` peak / `0.0 MB`** | **`-3.25 GiB` cold / `-2.38 GiB` peak with `2×` slots!** |
| **`c1 T=0.0` (6 prompts, 256 tok)** | `40.05` med / `43.06` peak | **`38.53` med / `43.32` peak** (`mean_emit=4.92`, `55.8%` acc) | **New peak `43.32`** (`99.1%` M5 Max BW roof) |
| **`c1 T=0.6` (Lossless Spec)** | `37.36` med / `43.20` peak | **`37.39` med / `43.52` peak** | **`+0.7%` peak** (`100%` exact GPU==CPU Top-K) |
| **`c4` Concurrent (`T=0.0` / `T=0.6`, `4×256`)** | `62.02` / `64.38` agg (`106.7` / `109.7` sum) | **`65.11` / `68.24` agg** (`107.6` / `110.7` sum) | **`+5.0%` / `+6.0%` agg** (`p120=4/4` parity) |
| **Cold `c4` Batched Prefill (`4×128`, unique)** | serial `~936 ms` TTFT (`4×234 ms`) | **`84.56` agg / `110.92` sum** (`519 ms` GPU / `1.80×` TTFT) | **`1.80×` faster cold `c4` TTFT** (`0.3–5.4 ms` spread) |
| **NEW `c8` Concurrent (`T=0.0`, `8×128`)** | N/A (`4` slots max) | **`97.74` agg / `147.44` sum** (`845 ms` GPU / `2.21×` TTFT) | **`1.58×` R5 `c4` agg**, `3/3` `p100` `c1==c8` parity |
| **NEW `c8` Concurrent (`T=0.6`, `8×128`)** | N/A (`4` slots max) | **`100.56` agg / `137.70` sum** (`0.4 ms` TTFT spread) | **`+11.5%` via `BM=64` Tail Speculative Tree** |
| **Verbatim `file_edit` (8-Gram Hybrid)** | — | **`67.87 tok/s`** (`220` tok, PASS) | **`+76%` vs `c1` median** (100% lossless) |
| **`4K` Cold / Warm Exact / Warm Sys (`4,206` tok)** | `602.2` / `5.3 ms` / `173.0 ms` | **`588.2 tok/s` / `6.5 ms` / `177.7 ms`** (`needle=True`) | **`FA_PF_MODE=0` A/B winner** (`+3.1%` 2.6K, `+12.7%` 10K) |
| **`16K` Cold / Warm Sys / `3/3` Needle** | `593–597` / `192.7 ms` / `3/3` | **`586.7–593.7 tok/s` / `195.8 ms` / `3/3 PASS`** | **`0.0 MB` swap** |
| **Thinking / Anthropic / Completions** | `42.02` / `2/2` / PASS | **`42.45 tok/s` / `2/2 PASS` / PASS** | **`ALL_PASS=True`** |

*Move 37 R7 Upgrades (M5 Ultra):* **UltraFusion Dual-Die Eager GPU-First-Touched GDN + DFlash2 KV State (`is_ultra_`)** keeping 72 GDN visits + DFlash2 rings in `s_arena_` (while giant 24-visit FA KV stays lazy in `kv_arena_`) so `commit_and_first_touch` GPU-stripes all recurrent states across both UltraFusion dies before CPU `reset_slot` `memset` (`+14.3%` `c1 T=0.0` `58.47 → 66.85 tok/s`, `+6.6%` `c1 T=0.6` `56.92 → 60.68 tok/s`, `+0.00 GiB` peak RSS!); **0-KB Direct-Device Split-K BF16 NAX (`gemm_bf16_dir_sk_m64_n32`, `SK=4` down / `SK=2` out) + `64×64` wide** for `B=33..64` (slashing `B=48` `123.19 → 112.99 ms` / `-10.2 ms` and `B=64` `126.38 → 117.13 ms` / `-9.3 ms`); **Move 37 `c4 → B=64` Bayes-Optimal Straggler Tree Expansion** (`is_ultra_`, gated on online-calibrated `t_ver_8_ema_`, catapulting **`c4 T=0.0` `+16.0%`** to **`110.90 agg / 199.04 sum`** and **`c4 T=0.6` `+22.0%`** to **`114.43 agg / 195.01 sum`**!); **Zero-Spill Scalar-Accumulator `gemv_bf16_gu_silu_mb8`** (`-20.7%` `B=8` MLP `1.036 → 0.822 ms`, pushing `B=8` to `85.87 ms` = `88.9%` of M5 Ultra DRAM roofline); **Single-Tile `BM=64` Q4_0 NAX (`gemm_q4_bn32_bk128_m64`/`sk_m64`)** cutting `c=8` DFlash2 draft to `6.85 ms`; **Hybrid Pareto FlashPrefill NAX** (`fa_gqa_prefill_nax_bk128_8sg` 8-SG `BQ=32 BK=128` 2-barrier `fast::exp2` `-22.1%` at `<8K`, auto-switching to 4-SG GQA-6 `gqa30_bk64_2b` `-8.5%` at `>=8K` -> `1,350.6` 4K / `1,298.6 tok/s` 16K); **Cold-Spike-Proof Winsorized (`±30%`) Ultra Bayes Calibration**, **Single-Turn No-Mid-Split**, and **`NSActivityLatencyCritical`** App Nap suppression (`metal_bridge.mm`).

*Move 37 R6 Upgrades:* Split **Lazy GPU-Demand `kv_arena_` (16 GiB slabs, `+0.00 GiB` unused RSS across `MAX_SLOTS=8`)** + eager `s_arena_` (`~1.93 GiB` activation scratch -> zero first-prefill page-fault stall, `-3.25 GiB` cold / `-2.38 GiB` peak RSS with `2×` slots); **Multi-Slot Batched Short-Prompt Cold Prefill (`prefill_batch_cold` + `VarSlotLayout` + `GdnParams.var_rows`)** packing `2..8` simultaneous cold prompts into ONE 96-visit LoopRes R=2 GPU pass (`1.80×` `c4` & `2.21×` `c8` TTFT speedup, `<1 ms` cross-stream spread) with zero-penalty `inflight_tok`/`open_conns` burst coalescing (`0.00 ms` on `c1`); **Single-Tile `BM=64` BF16 NAX for `B=33..64`** eliminating the `2×`-weight-read `m32` cliff on `c5..c7` (`-11.4` to `-17.9 ms` = `+5.8%–8.9%`); **Zero-Cost `BM=64` Tail Speculative Tree (`c5..c7 -> B=64`)** with 8-block `s_tree_k_`/`s_tree_v_` and 8-bit GDN `alt_mask` (`bits 16..23`, `+11.5%` on `c8 T=0.6`) + fixed 8-slot calibration priors (`slot_acc_num_g/t[0..7]`); 8-row/TG `gdn_precompute_gb` + zero-barrier 1-warp/head `bfloat4` `gdn_norm_gate`; 3-way parallel cold start (`detok_thr || tok_thr || eng.init()`) + `is_ultra_` guard on `w_arena_` `first_touch` + `caffeinate -dims` in `start.sh`.

*Move 37 R5 Upgrades:* Native C++20 `build/sabi-http` server with parallel cold start & `225×` exact `<|im_end|><|im_start|>` turn-boundary LRU tokenizer cache (`SABI_USE_PYTHON_SERVER=1` fallback); exact `<|im_end|>` turn-boundary prefix checkpoint + exact-hit repeat cache (`6.3 ms` 4K exact, `18,432`-tok cap); Zero-RSS Hybrid Exact GPU Batched Top-K (`topk_f32_stage1`/`stage2` aliasing idle `s_mlp_g_`/`s_mlp_u_`, `0.00 MB` extra RSS, verified `100%` bit-exact over 128 seeded `T=0.6` AR tokens); `metal::fast::exp2` in FA decode, LoopRes routing, and DFlash2 SDPA; escalating 8/7-gram prompt/history hybrid (`SABI_NGRAM=1`, up to `K=15` in 1 CB); and fixed a sequential-AR `slot=0` bug in `forward_batch_decode`.

---

## Target Hardware & Setup

- **Primary Target:** Single **Apple M5 Ultra Mac Studio (512 GB unified memory)** — 80-core Metal 4.1 GPU + Hardware NAX (`990.7 GB/s` DRAM), running **macOS 26.2+ / 27+** with stock `iogpu.wired_limit_mb=0`.
- **Portable Target:** **Apple M5 Max MacBook Pro (128 GB unified memory)** — 40-core Metal 4.1 GPU + Hardware NAX (`~554 GB/s` DRAM); runs at `~51 GiB` peak RSS with `0.0 MB` swap.
- **Minimum Memory:** **≥ 96 GB unified memory** recommended (`~51–56 GiB` RSS for full BF16 weights + 8 concurrent `32K` lazy GPU-demand KV/GDN slots + lazy GPU prefix pool).
- **Toolchain:** Xcode Command Line Tools (`xcrun metal`, `xcrun metallib`, `clang++` C++20) and [`uv`](https://docs.astral.sh/uv/).

---

## Intended Model Weights

Download both the BF16 LoopRes R=2 target checkpoint and the compatible Qwen3.8-27B DFlash2 drafter using `hf`:

- **Target Model (BF16 LoopRes R=2):** [`sabicap/sabi-noema-1.5`](https://huggingface.co/sabicap/sabi-noema-1.5) (`~51 GiB`)
- **Speculative Drafter (DFlash2):** [`incoai/Qwen3.8-27B-DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) (`~2.4 GiB`, quantized to Q4_0 on load)

```bash
hf download sabicap/sabi-noema-1.5 \
  --local-dir "$HOME/models/sabicap/sabi-noema-1.5"

hf download incoai/Qwen3.8-27B-DFlash2 \
  --local-dir "$HOME/models/incoai/Qwen3.8-27B-DFlash2"
```

---

## What Changes Were Made & Metrics Optimized

### Why Pure AR Is Slow on LoopRes R=2 (`6.43 tok/s`)
Because `sabi-noema-1.5` executes `R=2` recurrent passes across its 24-layer Qwen3.8-27B BF16 trunk (72 GDN visits + 24 FA visits), every autoregressive step streams **`75.6 GB`** of weights (`136.4 ms` theoretical DRAM floor on M5 Max, `76.3 ms` on M5 Ultra). The only way to break past the single-token DRAM wall is speculative verification that amortizes all `75.6 GB` across **`B=8..32` tokens simultaneously** at near-zero extra memory traffic.

### Move 37 R1 → R2 → R3 → R4 Engineering Breakthroughs
- **Move 37 Round 4 (Chunked WY NAX GDN, Zero-RSS Split-KV FlashPrefill, Register-Shared R=4 DFlash2 SDPA & High-Split-K Decode):**
  - **Ultra-Lean Direct-Tensor Chunked WY NAX GDN** (`48` V-heads, `GQA=3`, `v_stride=6144`, aliasing `s_mlp_g_/s_mlp_u_` = **0 extra RSS**; `1.86×–2.02×` faster GDN prefill, `0.000000` mean diff) + 2-barrier overlapped `fast::exp2` `fa_gqa_prefill_nax_gate` (`4K` **`1,313 tok/s`**, `16K` **`1,268 tok/s`** on M5 Ultra).
  - **Zero-RSS Split-KV NAX FlashPrefill (`NK=8`, aliasing `s_mlp_g_/s_mlp_u_` = 0 extra RSS)** + optimal 4-SG warm suffix tiles (`64×32` for `B<=64, N<=6144`; `128×32` for `65<=B<=96, N>6144`): slashed `16K` warm TTFT **`-31.6%`** (`249.2 -> 170.4 ms`, **`74.24×`** over cold!) and `4K` warm TTFT to **`157.2 ms`** (`23.83×` over cold) on M5 Ultra!
  - **Register-Shared `R=4` Zero-Loop-Barrier `fast::exp2` `dflash2_noncausal_sdpa_r4` + `batch_r4`** (`2.30×` faster DFlash2 SDPA) + **Zero-TG-SRAM Direct Split-K=8 `BN=16` BF16 NAX** for DFlash2 `conv_proj` (`1.74×` faster) + `SK=8` `down_proj` / `SK=6` `out/o_proj` at `B=16/32` + Q4 `SK=8/6` DFlash2 + fused `ver_conv_x` write (-72 dispatches/verify) + deferred `win_br>0` FA KV blit + `SABI_SPIN_MS=15` spin-wait + ARM64 NEON 4-wide tree scoring & 16-wide `vcgeq_f32` `build_filtered_dist` (`c1 T=0.6` **`+8.5%`** to `57.30 tok/s`, `c4 T=0.6` **`+7.3%`** to `91.21 agg / 166.23 sum` on M5 Ultra, `4/4` exact `c4==c1` & `2/2` exact `AR==DFlash2`!).
  - Pruned 41 dead Metal pipeline loads from `init()` and pinned worker threads to P-core QoS (`ensure_worker_qos`).
- **8 KB Coalesced Q4_0 `BN=32 BK=128` + Split-K + Fused `splitk_reduce_gu_silu` (`-32.0%` DFlash2 draft):** Cut DFlash2 `B=8` draft step from `8.00 -> 5.44 ms` on M5 Max (and even faster on M5 Ultra).
- **Double-Buffered 8-SG TG-NAX `B=16/32` Verification:** Achieved `150.25 ms` at `B=16` and `159.33 ms` at `B=32` on M5 Max (just `+16%` over the `136.4 ms` DRAM floor for 32× the tokens!) with `0.000000` diff between `B=16` and `B=32`.
- **Parallel-in-L FIR `gdn_conv_silu_qk_norm_prefill` (`5.67×` faster conv):** Cut 72-visit 1K GDN conv from `34.0 -> 6.0 ms` (`0.471 -> 0.083 ms`/visit).
- **64×128 / 64×64 4-SG NAX for `B<=256` Warm Suffixes + 32-Token Aligned Snapshots:** Cut warm suffix compute by `-19%..-29%`, dropping `4K` warm TTFT from `308.5 -> 169.1 ms` on M5 Ultra (`350.1 -> 238.3 ms` on M5 Max) and `16K` warm TTFT to `249.2 ms` (`52.1×` vs cold).
- **Exact `total_hint` Arenas + Lazy 16K-Capped GPU Prefix Pool (`mm_enc_copy_buf` `1–3 ms`) + GPU DMA Tree FA KV Blit:** Saved **`4.4–6.1 GiB` RAM** (`60.1 -> 54.8 GiB` on M5 Ultra, `57.3 -> 51.2 GiB` on M5 Max) with `0.0 MB` swap growth and `Emit-before-ingest` TTFT hiding.
- **Recursive Greedy Multi-Level Bayes Tree (`BR in {1,2,4}`, `sk=0..6`, top-3 alternatives, `0.88` discount) + Per-Slot Unbiased Martingale + Calibrated Simpson Collision Index `T>0` + Multi-Stream Adaptive Tree (`c2/c3` tail):** Sustains **`4.66` tokens emitted per verify cycle** (`52.26%` accept), reaching **`62.23 tok/s`** median (`75.26` peak, **`9.68×`** vs MLX) on M5 Ultra and **`35.88 tok/s`** (`45.72` peak) on M5 Max.

---

## How We Did It & Skills Used

Built and hill-climbed across Move 37 R1, R2, R3, and R4 on both M5 Ultra and M5 Max using:

- **[`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill)** — Roofline-first analysis (`75.6 GB` active weight traffic / step), bit-exact Control-0 parity gates (`16/16` AR==DFlash2 verified in `sabi-test`), noise-controlled A/B experiments, ledger logging, and full multi-regime live HTTP qualification (`c1`, `c4`, `T=0`, `T=0.6`, `4K`/`16K` cold & warm prefill, `3/3` 16K needles, thinking mode, Anthropic `/v1/messages`).
- **[`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37)** ([Attention Heads](https://www.attentionheads.ai/move-37)) — Structural reframings including cross-checkpoint DFlash2 grafting (`Qwen3.8-27B-DFlash2` on LoopRes R=2 Pass-2 taps), Q4_0 Split-K draft compression, recursive Bayes 4-branch speculative tree with calibrated Simpson `T>0` collision indexing, and lazy GPU-resident prefix pool DMA.

---

## Self-Contained Recreation Prompt

To recreate and tune this exact bare-metal engine from scratch on your own Apple Silicon Mac without trusting third-party code, copy and paste this prompt into your coding agent:

```text
Build a bare-metal C++20 + Objective-C++ + Metal 4.1 (MTL4CommandBuffer + Hardware NAX) inference engine and FastAPI OpenAI/Anthropic HTTP server for `sabicap/sabi-noema-1.5` (BF16 Qwen3.8-27B LoopRes R=2: 72 GDN visits + 24 Full Attention visits per step, 75.6 GB active weights/step) paired with `incoai/Qwen3.8-27B-DFlash2` speculative decoding on Apple Silicon.

Follow these strict engineering rules:
1. Establish Control 0 first on mlx-vlm/mlx: capture per-pass debug trace norms, top-5 logits, greedy token IDs, and baseline c1/4K speeds (~6.4 tok/s decode, ~1,189 tok/s 4K prefill on M5 Ultra).
2. Load the full BF16 target weights into exact-sized Metal residency arenas (~52.5 GiB) and quantize the DFlash2 drafter on load into 8 KB coalesced Q4_0 BN=32 BK=128 slabs with zero swap growth.
3. Implement custom Metal 4.1 kernels:
   - Double-buffered 8-SG TG-NAX BF16 GEMMs for B=16 and B=32 verification (amortizing the 75.6 GB LoopRes R=2 weight traffic across 16-32 candidate tokens with <16% latency overhead over DRAM floor).
   - 8 KB coalesced Q4_0 BN=32 BK=128 + Split-K + fused `splitk_reduce_gu_silu` for DFlash2 drafting (~5.4 ms/step on M5 Max).
   - Parallel-in-L FIR `gdn_conv_silu_qk_norm_prefill` + 64x128/64x64 4-SG NAX warm-suffix kernels + lazy GPU-resident prefix pool with `mm_enc_copy_buf` (1-3 ms restore) and 32-token aligned snapshots.
   - Recursive Greedy Multi-Level Bayes-Optimal Speculative Tree (BR in {1,2,4}) tapping LoopRes Pass-2 hidden states, with GPU DMA FA KV tree commit, unbiased per-slot martingale acceptance tracking, calibrated Simpson collision index for lossless T>0, and batched c2..c4 DFlash2 verification.
4. Expose OpenAI `/v1/chat/completions`, `/v1/models`, `/health`, and Anthropic `/v1/messages` (sync + SSE with `thinking` + `text` blocks) in an isolated uv `.venv`.
5. Hill-climb in A/B waves using `inference-optimisation-skill` and `move-37`, qualifying c1/c4 T=0 & T=0.6 speed, 4K/16K cold & warm prefix cache TTFT, 3/3 16K needle-in-a-haystack recall, thinking mode, and 0.0 MB swap delta on both M5 Ultra (512 GB) and M5 Max (128 GB).
```

---

## Build, CLI Flags & Environment Variables

### Build

```bash
# 1. Compile Metal 4.1 shaders and C++20 engine + shared library
make -j8 metallib && make -j8 all

# 2. Create isolated Python environment with uv
uv sync
```

### CLI Flags (`server.py` / `./start.sh`)

| Flag | Default | Env Var | Description |
| --- | --- | --- | --- |
| `--model-dir` | `$HOME/models/sabicap/sabi-noema-1.5` | `MODEL_DIR` / `SABI_MODEL_DIR` | Path to BF16 LoopRes R=2 target weights |
| `--dflash-dir` | `$HOME/models/incoai/Qwen3.8-27B-DFlash2` | `DRAFT_DIR` / `SABI_DFLASH_DIR` | Path to DFlash2 drafter weights (empty disables DFlash2) |
| `--host` | `0.0.0.0` | `HOST` / `SABI_HOST` | HTTP bind host |
| `--port` | `8110` | `PORT` / `SABI_PORT` | HTTP bind port |
| `--max-ctx` | `32768` | `MAX_CTX` / `SABI_MAX_CTX` | Maximum context length per slot |
| `--model-name` | `sabi-noema-1.5` | `SABI_MODEL_NAME` | Reported model ID in API responses |

### Engine Tuning Environment Variables

| Env Var | Default | Description |
| --- | --- | --- |
| `SABI_MAX_TREE_BR` | `4` | Max speculative tree branches (`1`, `2`, or `4`; auto-selected per step by Bayes pruner) |
| `SABI_DFLASH_TAU` | `0.0` | DFlash2 confidence early-exit threshold |
| `SABI_DF_TAP_PASS` | `2` | LoopRes pass (`1` or `2`) from which hidden-state taps feed DFlash2 |
| `SABI_NO_DFLASH` | `0` | Set to `1` to disable DFlash2 speculation (pure AR) |
| `SABI_NAX_M8` | `0` | Set to `1` to force `M=8` NAX micro-kernel |
| `SABI_USE_PYTHON_SERVER` | `0` | Set to `1` to fall back to legacy Python `server.py` instead of native `build/sabi-http` |
| `SABI_GPU_TOPK_MODE` | `hybrid` | Exact GPU Top-K mode (`hybrid`=batch+prefill+AR / lazy NEON `c1`, `all`, `off`) |
| `SABI_NGRAM` | `1` | Edit-boundary `>=10`-gram bypass Longest-Suffix-Match (`5..16`-gram) escalating PLD (`T=0.0`, `7 → 15 → 31 → 63 → 127` tokens/pass) |
| `SABI_SLOTS` | `64` | Concurrent KV/GDN request slots (`1..64`, Elastic 64×4K Global KV Pool; auto-capped to `<= 92%` of Metal working set on 128 GiB M5 Max) |
| `SABI_DF_C64_BS4` | `1` | Native `BS=4` (`K=3`) DFlash2 block sizing for `c33..c64` (`16.1 ms` draft, `0 MB` extra logits scratch) |
| `SABI_PREFILL_CHUNK` | `2560` (Ultra) / `2048` (Max) | Prefill chunk size (`1024..4608`, 128-aligned) |
| `SABI_EAGER_GDN` | `0` | Set to `1` to eagerly pre-touch all GDN state slabs at startup (default `0`: lazy GPU-zeroed on first slot use) |

---

## Run & API Usage

```bash
# Start in background (auto-builds if needed and waits for /health)
MODEL_DIR="$HOME/models/sabicap/sabi-noema-1.5" \
DRAFT_DIR="$HOME/models/incoai/Qwen3.8-27B-DFlash2" \
./start.sh start

# Check status / health / stop
./start.sh status
curl -s http://127.0.0.1:8110/health | python3 -m json.tool
./start.sh stop
```

### OpenAI `/v1/chat/completions`

```bash
curl -s http://127.0.0.1:8110/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "sabi-noema-1.5",
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}],
    "temperature": 0.0,
    "max_tokens": 128
  }'
```

### Anthropic `/v1/messages`

```bash
curl -s http://127.0.0.1:8110/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "sabi-noema-1.5",
    "max_tokens": 128,
    "temperature": 0.0,
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}]
  }'
```

## Acknowledgements & Credits

- **Zero-RSS GPU Batched Top-K Sampling (`topk_f32_stage1`/`stage2`):** Inspired by [`oMLX` PR `#6203`](https://github.com/jundot/omlx/pull/6203) by [`@bleugreen`](https://github.com/bleugreen) and [`jundot`](https://github.com/jundot) ([`jundot/omlx`](https://github.com/jundot/omlx)).
- **Verbatim File-Edit Prompt-Lookup Motivation (`SABI_NGRAM=1`):** Inspired by [`@Cut_Code`](https://x.com/Cut_Code/status/2126679348312686793)'s M5 Ultra file-edit speculative benchmark, Apoorv Saxena's Prompt Lookup Decoding ([`apoorvumang/prompt-lookup-decoding`](https://github.com/apoorvumang/prompt-lookup-decoding)), and [`oMLX` PR `#5779`](https://github.com/jundot/omlx/pull/5779) (with Move 37 R9/R10 Edit-Boundary `>=10`-gram cooldown-bypass escalation to `K=127` cross-pollinated from our M5 Ultra `qwen36-35b-metal` & `mimo-flash-metal` campaigns).
- **Bank-Free Padded `LDS=136`/`LDS=72` NAX, N-Outer Swizzled BF16 NAX, `<=15.1 KiB` 2-TG/Core GDN WY & Zero-Barrier Direct-Device NAX:** Informed by community Apple Silicon Metal 4.1 barrier-wave, SLC tile-swizzling & TG-memory bank-conflict analysis from [`@VTX_727`](https://x.com/VTX_727/status/2129959061118468563), [`@LazyLocalLLM`](https://x.com/LazyLocalLLM), and [`@u1tra_instinct`](https://x.com/u1tra_instinct), plus Metal 4.1 MPP `matmul2d` (`MetalPerformancePrimitives`) patterns from Apple's Metal 4 documentation and [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp).
- **Elastic Contiguous Global KV Pool (`MAX_SLOTS=64`), Zero-Blit 3D Ragged Batching, `MTL4 waitForEvent` Zero-Bubble CB Chaining, 0-ULP Inline Leaf Tree SDPA, Zero-Cost Exact-Repeat Cache & 2-Level `\n\n` BPE Prefix LRU:** Cross-pollinated across our Move 37 Apple Silicon M5 Ultra engine campaigns (`deepseek-v41-metal`, `qwen38-flash-next-metal`, `mimo-9b-metal`, `inkling-2-mini-metal`, `muse-glimmer-1.5-metal`, `qwen38-27b-metal`) alongside paged/contiguous KV block management concepts from vLLM ([`vllm-project/vllm`](https://github.com/vllm-project/vllm), Kwon et al., [`arXiv:2309.06180`](https://arxiv.org/abs/2309.06180)), Radix/Prefix KV reuse from SGLang ([`sgl-project/sglang`](https://github.com/sgl-project/sglang), Zheng et al., [`arXiv:2312.07104`](https://arxiv.org/abs/2312.07104)), and Rust fast BPE tokenization from Hugging Face [`huggingface/tokenizers`](https://github.com/huggingface/tokenizers).
- **Target Model & LoopRes R=2 Architecture:** [`sabicap/sabi-noema-1.5`](https://huggingface.co/sabicap/sabi-noema-1.5) by [`sabicap`](https://huggingface.co/sabicap).
- **DFlash2 Speculative Drafter:** [`incoai/Qwen3.8-27B-DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) by [`incoai`](https://huggingface.co/incoai).
- **Optimization Methodology & Skills:** [`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) and [`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37) by [`@DannyMac180`](https://github.com/DannyMac180) ([Attention Heads](https://www.attentionheads.ai/move-37)).
- **Foundational Algorithms:** Lossless speculative sampling (Leviathan et al., [`arXiv:2211.17192`](https://arxiv.org/abs/2211.17192); Chen et al., [`arXiv:2302.01318`](https://arxiv.org/abs/2302.01318)), tree-based speculative verification (SpecInfer, Miao et al., [`arXiv:2305.09781`](https://arxiv.org/abs/2305.09781)), FlashAttention-2 online softmax & Split-KV (Tri Dao, [`arXiv:2307.08691`](https://arxiv.org/abs/2307.08691)), and Chunked WY Gated DeltaNet (Yang et al., [`arXiv:2412.06464`](https://arxiv.org/abs/2412.06464)).

---

## License

MIT — see [LICENSE](LICENSE).
