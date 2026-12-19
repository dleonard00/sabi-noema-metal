# sabi-noema-metal

Bare-metal **C++20 / Metal 4.1 (`MTL4CommandBuffer` + Hardware NAX)** inference engine and OpenAI/Anthropic-compatible HTTP server for **[`sabicap/sabi-noema-1.5`](https://huggingface.co/sabicap/sabi-noema-1.5)** (full **BF16** Qwen3.8-27B **LoopRes R=2** architecture: 72 Gated DeltaNet + 24 Full Attention virtual layer visits per token = `75.6 GB` active weight traffic per step) paired with **[`incoai/Qwen3.8-27B-DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2)** speculative decoding (quantized on load to Q4_0 NAX with an adaptive 4-branch speculative tree and batched `c2..c8` continuous batching & multi-slot batched cold prefill) on Apple Silicon.

**100% Mathematically Lossless:** Full native **BF16** target model weights + FP32 GDN recurrent state + exact greedy (`T=0`) and calibrated Leviathan/Chen (`T>0`) DFlash2 tree verification (`4.66` tokens emitted per verify cycle).

### Headline Verified Results (Move 37 R7 Native `sabi-http`, `MAX_SLOTS=8` — Apple M5 Ultra 512 GB & Apple M5 Max 128 GB)

#### Apple M5 Ultra Mac Studio (512 GB, 80-core, `990.7 GB/s`)

| Metric | Control 0 (`mlx-vlm 0.8.5`) | Move 37 R5 (`4` slots) | Move 37 R6 (`8` slots) | **Move 37 R7 Native `sabi-http` (`8` slots)** | Gain vs R6 / C0 |
| --- | ---: | ---: | ---: | ---: | --- |
| **Cold Startup (`start.sh`)** | `2.49 s` (load) | `5.53 s` | `6.15 s` | **`5.13 s`** (3-way parallel, 8 slots) | **`-16.6%` vs R6** |
| **Memory RSS (Cold / Peak) / Swap** | — | `54.44` / `55.34 GiB` | `54.44` / `56.20 GiB` | **`54.45 GiB` cold / `56.20 GiB` peak / `0.0 MB`** | **`+0.00 GiB` peak RSS**, `0` IOGPU errs |
| **`c1 T=0.0` (6 diverse prompts, 256 tok)** | `6.43 tok/s` | `59.58` med / `74.98` peak | `58.47` med / `71.96` peak | **`66.85 tok/s` med / `71.94 tok/s` peak** | **`+14.3%` vs R6 (`10.40×` vs C0!!)** |
| **Verbatim `file_edit` (8-Gram Hybrid, 384 tok)** | — | — | `129.38` dec (`107.21` e2e) | **`141.47 tok/s` dec** (`118.46` e2e, `PASS`) | **`+9.3%` vs R6 (`22.0×` vs C0!!)** |
| **`c1 T=0.6` (Lossless Spec)** | — | `60.64` med (`73.27` peak) | `56.92` med (`70.61` peak) | **`60.68 tok/s` med (`73.12` peak)** | **`+6.6%` med / `+3.6%` peak vs R6** |
| **Thinking Mode (`T=0.0` CoT)** | — | `66.10 tok/s` | `73.12 tok/s` | **`68.93 tok/s`** (`PASS`, `400`) | `100%` lossless CoT |
| **`c4` Concurrent (`T=0.0`, 4×256 tok)** | — | `92.92` agg / `166.15` sum | `95.60` agg / `169.87` sum | **`110.90 tok/s` agg / `199.04 tok/s` sum** (`p120=4/4`) | **`+16.0%` agg / `+17.2%` sum vs R6!!** |
| **`c4` Concurrent (`T=0.6`, 4×256 tok)** | — | `95.08` agg / `170.21` sum | `93.76` agg / `164.19` sum | **`114.43 tok/s` agg / `195.01 tok/s` sum** | **`+22.0%` agg / `+18.8%` sum vs R6!!** |
| **`c8` Concurrent (`T=0.0`, 8×256 tok)** | — | N/A (`4` slots) | `162.75` agg / `289.61` sum | **`164.43 tok/s` agg / `291.86 tok/s` sum** (`p120=6/6`) | **`+1.0%` agg (`25.57×` vs C0 c1!!)** |
| **`c8` Concurrent (`T=0.6`, 8×256 tok)** | — | N/A (`4` slots) | `158.64` agg / `282.47` sum | **`155.43 tok/s` agg / `281.45 tok/s` sum** (w/ extra prose) | `BM=64` Q4 draft `6.85 ms` + `dir_sk_m64` |
| **`4.2K` Cold / Exact / Warm Sys (`4,206` tok)** | `1,188.8 tok/s` | `1,275.1` / `175.4 ms` | `1,348.4` / `113.4 ms` | **`1,350.6 tok/s` / `5.9 ms` exact / `112.0 ms` warm** | **`+13.6%` vs C0**, `4,176/4,202` cached |
| **`16.1K` Cold / Warm Sys / `3/3` Needle** | — | `1,280.9` / `193.8 ms` | `1,281.2` / `129.8 ms` | **`1,298.6 tok/s` med / `128.9 ms`** (`3/3` PASS) | **`+1.4%` cold (`96×` warm TTFT speedup!)** |
| **Anthropic `/v1/messages` & `/v1/completions`** | — | `2/2 PASS` / PASS | `2/2 PASS` / PASS | **`2/2 PASS` (`899` + SSE) & `/v1/completions` PASS** | **`ALL_PASS=True`**, `0.0 MB` swap |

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
| `SABI_NGRAM` | `1` | Escalating 8/7-gram prompt/history lookup hybrid (`T=0.0`, up to `K=15` tokens per pass) |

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
- **Verbatim File-Edit Prompt-Lookup Motivation (`SABI_NGRAM=1`):** Inspired by [`@Cut_Code`](https://x.com/Cut_Code/status/2126679348312686793)'s M5 Ultra file-edit speculative benchmark and [`oMLX` PR `#5779`](https://github.com/jundot/omlx/pull/5779).
- **Target Model & LoopRes R=2 Architecture:** [`sabicap/sabi-noema-1.5`](https://huggingface.co/sabicap/sabi-noema-1.5) by `sabicap`.
- **DFlash2 Speculative Drafter:** [`incoai/Qwen3.8-27B-DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) by `incoai`.
- **Optimization Methodology & Skills:** [`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) and [`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37) ([Attention Heads](https://www.attentionheads.ai/move-37)).
- **Foundational Algorithms:** Lossless speculative sampling (Leviathan et al., 2023; Chen et al., 2023), tree-based speculative verification (SpecInfer, Miao et al., 2024), FlashAttention-2 online softmax & Split-KV (Tri Dao, [`arXiv:2307.08691`](https://arxiv.org/abs/2307.08691)), and Chunked WY Gated DeltaNet (Yang et al., 2024).

---

## License

MIT — see [LICENSE](LICENSE).
