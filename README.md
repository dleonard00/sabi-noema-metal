# sabi-noema-metal

Bare-metal **C++20 / Metal 4.1 (`MTL4CommandBuffer` + Hardware NAX)** inference engine and OpenAI/Anthropic-compatible HTTP server for **[`sabicap/sabi-noema-1.5`](https://huggingface.co/sabicap/sabi-noema-1.5)** (full **BF16** Qwen3.8-27B **LoopRes R=2** architecture: 72 Gated DeltaNet + 24 Full Attention virtual layer visits per token = `75.6 GB` active weight traffic per step) paired with **[`incoai/Qwen3.8-27B-DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2)** speculative decoding (quantized on load to Q4_0 NAX with an adaptive 4-branch speculative tree and batched `c2..c4` verification) on Apple Silicon.

**100% Mathematically Lossless:** Full native **BF16** target model weights + FP32 GDN recurrent state + exact greedy (`T=0`) and calibrated Leviathan/Chen (`T>0`) DFlash2 tree verification (`4.66` tokens emitted per verify cycle).

### Headline Verified Results (Move 37 R4 — Apple M5 Ultra 512 GB & Apple M5 Max 128 GB)

#### Apple M5 Ultra Mac Studio (512 GB, 80-core, `990.7 GB/s`)

| Metric | Control 0 (`mlx-vlm 0.8.5`) | Move 37 R2 | Move 37 R3 | **Move 37 R4 Winner** | Gain vs C0 / R3 |
| --- | ---: | ---: | ---: | ---: | --- |
| **Cold Startup (`start.sh`)** | `2.49 s` (load) | `5.24 s` | `5.28 s` | **`7.77 s`** (full HTTP) | Full BF16 + Q4_0 DFlash2 |
| **Memory RSS / Swap Delta** | — | `58.38 GiB` / `0 MB` | `55.70 GiB` / `0.0 MB` | **`54.79 GiB` cold (`55.71 GiB` post-20K) / `0.0 MB`** | **`-4.37 GiB` vs R1** |
| **`c1 T=0.0` (6 diverse prompts, 256 tok)** | `6.43 tok/s` | `60.42` med / `67.47` peak | `62.23` med / `75.26` peak | **`60.85 tok/s` med / `74.87 tok/s` peak** | **`9.46×` vs C0** (`2/2` exact AR==DF2, `prose +6.8%`) |
| **`c1 T=0.6` (Lossless Spec)** | — | `44.55 tok/s` mean | `52.82` med (`51.75` mean) | **`57.30 tok/s` med (`53.09` mean, `72.7` peak)** | **`+8.5%` med vs R3** (`8.9×` vs C0) |
| **Thinking Mode (`T=0.0` / `T=0.6`)** | — | `66.08` / `69.73 tok/s` | `66.18` / `67.32 tok/s` | **`65.70` / `66.56 tok/s`** | Exact reasoning blocks |
| **`c4` Concurrent (`T=0.0`, 4 streams)** | — | `89.86` e2e / `165.00` sum | `96.77` e2e / `173.70` sum | **`92.29 tok/s` agg e2e / `164.90 tok/s` sum** | **`4/4` exact `c4==c1` parity!** |
| **`c4` Concurrent (`T=0.6`, 4 streams)** | — | — | `84.99` e2e / `155.31` sum | **`91.21 tok/s` agg e2e / `166.23 tok/s` sum** | **`+7.3%` agg / `+7.0%` sum vs R3** |
| **`4K` Cold Prefill (`4,919` tok)** | `1,188.8 tok/s` | `1,251.2 tok/s` | `1,285.3 tok/s` | **`1,312.8 tok/s`** (`3.75 s` TTFT, needle PASS) | **`+10.4%` vs C0 / `+2.1%` vs R3** |
| **`4K` Warm Prefix Cache TTFT** | — | `280.8 ms` | `169.1 ms` | **`157.2 ms`** (`4,832` cached, **`23.83×`** cold) | **`-7.0%` vs R3 (`-49.0%` vs R1)** |
| **`16K` Cold Prefill (`16.0K` / `20.3K` tok)** | — | `1,216.5 tok/s` | `1,249.2` / `1,231.1 tok/s` | **`1,267.9` / `1,242.5 tok/s`** | **`3/3` Needle PASS** (+32K Needle PASS!) |
| **`16K` Warm Prefix Cache TTFT** | — | `301.1 ms` | `249.2 ms` | **`170.4 ms`** (`15,968` cached, **`74.24×`** cold!) | **`-31.6%` TTFT (`1.46×` faster vs R3!)** |
| **Anthropic `/v1/messages` (Sync & SSE)** | — | `2/2 PASS` | `2/2 PASS` | **`2/2 PASS`** (`391` / `391`) | Full `thinking` + `text` |

#### Apple M5 Max MacBook Pro (128 GB, 40-core, `~554 GB/s`)

| Metric | Move 37 R3 Baseline | **Move 37 R4 Winner** | Gain |
| --- | ---: | ---: | --- |
| **Cold Startup / Peak RSS / Swap** | `5.78 s` / `55.68 GiB` / `0.0 MB` | **`5.27 s` / `55.68 GiB` (`54.77` cold) / `0.0 MB`** | **`-8.8%` cold start** |
| **`c1 T=0.0` (6 diverse prompts)** | `34.89` med / `44.95` peak | **`35.86 tok/s` med / `45.42 tok/s` peak** | **`+2.8%` med (`2/2` exact AR==DF2)** |
| **`c1 T=0.6` Median / Peak** | `36.50 tok/s` med | **`34.98 tok/s` med / `48.06 tok/s` peak** | Full lossless spec |
| **`c4` Concurrent (`T=0.0` / `T=0.6`)** | `54.26` / `56.95` e2e | **`51.96` / `57.51 tok/s` agg e2e** (`97.8` / `101.8` sum) | **`+1.0%` `c4 T=0.6`** |
| **`4K` Cold / Warm Prefix Cache TTFT** | `549.8 tok/s` / `242.2 ms` | **`562.5 tok/s` (`721.4` burst) / `230.4 ms`** | **`+2.3%` cold / `-4.9%` warm TTFT** |
| **`16K` Cold / Warm Prefix Cache TTFT** | `544.5 tok/s` / `310.9 ms` | **`571.1 tok/s` (`582.8` peak) / `281.8 ms`** (`3/3` Needle) | **`+4.9%` cold / `-9.4%` warm TTFT** |
| **Thinking / Anthropic `/v1/messages`** | `38.98 tok/s` / PASS | **`40.59 tok/s` (+4.1%) / `2/2 PASS`** | 100% verified |

---

## Target Hardware & Setup

- **Primary Target:** Single **Apple M5 Ultra Mac Studio (512 GB unified memory)** — 80-core Metal 4.1 GPU + Hardware NAX (`990.7 GB/s` DRAM), running **macOS 26.2+ / 27+** with stock `iogpu.wired_limit_mb=0`.
- **Portable Target:** **Apple M5 Max MacBook Pro (128 GB unified memory)** — 40-core Metal 4.1 GPU + Hardware NAX (`~554 GB/s` DRAM); runs at `~51 GiB` peak RSS with `0.0 MB` swap.
- **Minimum Memory:** **≥ 96 GB unified memory** recommended (`~51–56 GiB` RSS for full BF16 weights + 4 concurrent `32K` KV/GDN slots + lazy GPU prefix pool).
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

## License

MIT — see [LICENSE](LICENSE).
