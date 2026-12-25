# sabi-noema-metal

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A custom C++20 and Apple Metal 4.1 inference engine and OpenAI/Anthropic-compatible HTTP server for **[`sabicap/sabi-noema-1.5`](https://huggingface.co/sabicap/sabi-noema-1.5)** with full native **262,144-token (256K)** context, built and optimized specifically for a **single Apple M5 Ultra Mac Studio (512 GB unified memory)**.

Because `sabi-noema-1.5` uses a recurrent **LoopRes** design—passing each token twice through its core layers in full 16-bit brain-floating-point precision (**BF16**)—standard frameworks read 75.6 GB of weights for every single generated word and crawl along at 6.4–10.3 tokens per second. This engine pairs the untouched full-precision model with **[`incoai/Qwen3.8-27B-DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2)** (**DFlash2**, a lightweight companion draft model that proposes several upcoming tokens at once for the main model to verify in parallel) and custom Apple M5 matrix-acceleration shaders to achieve **6.1x faster** single-user generation than current `mlx-vlm` (**9.8x** vs earlier `mlx-vlm`), **64 simultaneous users**, and **100% lossless 256K long-context retrieval** with zero disk swap and zero GPU errors.

## Performance at a Glance

![sabi-noema-metal Performance Comparison](docs/performance.svg)

All measurements were verified on a single Apple M5 Ultra Mac Studio (512 GB unified memory, 80-core GPU) with **0.00 MB** disk swap and **0 GPU errors**. Stock baselines below reflect current `mlx-vlm` (with earlier `mlx-vlm` figures noted where updated):

| Benchmark | Stock Baseline (`mlx-vlm`) | `sabi-noema-metal` (256K) | Improvement / Notes |
| --- | ---: | ---: | --- |
| **Single-User Speed (deterministic)** | 10.3 tokens/s *(6.4 earlier `mlx-vlm`)* | **62.9 tokens/s** median (**73.3** peak) | **6.1x faster** (**7.1x** peak; **100.0%** parity vs 32K engine) |
| **Single-User Speed (creative, temp 0.6)** | 10.31 tokens/s | **62.6 tokens/s** median (**72.3** peak) | **6.1x faster** (**109.4%** median parity vs 32K engine) |
| **Thinking Mode (step-by-step reasoning)** | 10.20 tokens/s | **70.8 tokens/s** | **6.9x faster** (toggleable via `enable_thinking`) |
| **Code & File Editing (verbatim edits)** | 10.27 decode / 9.97 e2e | **364.5 tokens/s** decode (**278.1** end-to-end) | **35.5x faster** decode (**27.9x** end-to-end) |
| **32 Simultaneous Users** | 157.6 e2e / 356.1 combined | **434.9–633.9 tokens/s** agg (**654.3–763.7** sum) | **2.8x+ faster** e2e (**101.9%** parity vs 32K engine) |
| **64 Simultaneous Users** | 209.9 e2e / 652.2 combined | **592.4–740.6 tokens/s** agg (**752.8–907.3** sum) | **2.8x+ faster** e2e (**101.0–103.5%** parity vs 32K engine) |
| **4K Prompt Reading (cold / exact repeat)** | 1,943 tok/s / 2,245 ms *(no cache)* | **1,472 tokens/s** / **1.5 ms** repeat | **1,497x faster** repeat (**99.9%** parity vs 32K) |
| **16K Prompt Reading (cold / shared prefix)** | 1,984 tok/s / 8,959 ms *(no cache)* | **1,361 tokens/s** / **2.9 ms** repeat | **101.0%** parity vs 32K, **0 AGX errors** |
| **Full Native 256K Context (4K → 257,829)** | — | **8/8 NIAH PASS** (**486 tok/s** pf, **10.4 tok/s** dec @ 258K) | **171 ms** 64K Turn-2 live-slot reuse (**376x** faster) |
| **Cold Startup / Peak Memory (256K)** | 2.49 s load | **3.84 s** / **55.2 GiB** RSS (**145.3 GiB** `phys_footprint`) | **0.00 MB** swap, 100% lossless |

### Verified Native 262,144-Token Needle-in-a-Haystack Ladder

| Prompt Length | Needle Depth | Prefill Speed (TTFT) | Decode Speed | Live Memory (`RSS` / `phys_footprint`) | Result |
| ---: | ---: | ---: | ---: | ---: | --- |
| **4,038** | 50% | 1,472 tok/s (`2.74 s`, `1.5 ms` warm) | — | 55.2 / 145.3 GiB | **PASS** |
| **16,362** | 50% | 1,361 tok/s (`12.02 s`, `2.9 ms` warm) | — | 55.2 / 145.3 GiB | **PASS** |
| **65,480** | 50% | 1,017 tok/s (`64.36 s`; **`171 ms` Turn-2 reuse**) | 18.4 tok/s | 55.2 / 145.3 GiB | **PASS** |
| **131,022** | 15% | 745 tok/s (`175.90 s`) | 15.0 tok/s | 55.2 / 145.3 GiB | **PASS** |
| **199,901** | 50% | 570 tok/s (`350.50 s`) | 14.0 tok/s | 55.2 / 145.3 GiB | **PASS** |
| **249,849** | 10% | 496 tok/s (`503.25 s`) | 12.3 tok/s | 55.2 / 145.3 GiB | **PASS** |
| **257,829** | 85% | 486 tok/s (`530.36 s`) | 10.4 tok/s | 55.2 / 145.3 GiB | **PASS** |

## Quality & Capability Parity

- **gBench Evaluation:** Tier 1 Golden Set **14/14 PASS** (100%); Tier 2 Evals (`--eval-limit 10`, 8/8 text suites) **62.2%** (`gsm8k` **100.0%**, `seal_tools` **95.2%**, `amc_aime` **80.0%**, `mmlu_redux` **70.0%**).
- **Full API Parity:** Verified OpenAI `/v1/chat/completions` (streaming & non-streaming structured `tool_calls`, reasoning toggle via `chat_template_kwargs.enable_thinking`), OpenAI `/v1/completions` (NS + SSE), Anthropic `/v1/messages` (NS + SSE with thinking blocks), 10-second SSE `: keepalive` heartbeats during long prefills, and clean HTTP `400` (`context_length_exceeded`) rejection above `262,144` tokens.
- **Zero Short-Context Regression:** Paired A/B verification confirms `100.0%` c1 T=0 median (`100.6%` mean), `109.4%` c1 T=0.6 median, `98.1–101.9%` c4–c64 aggregate decode (`740.6 agg / 907.3 sum tok/s` at c64), and `99.9–101.0%` 4K/16K prefill retention relative to the 32K engine.

## How It Works

- **Full Native 256K Elastic KV Pool & Q0.64 RoPE:** Because 72 of the 96 virtual LoopRes layers use fixed-size Gated DeltaNet recurrent state, only the 24 full-attention visits grow with sequence length (`96 KiB/token`, `24 GiB` at 256K). A lazy-faulted **524,288-token** (512K) global pool of 4K-token contiguous blocks supports a full 256K request alongside 63 concurrent short slots—or two simultaneous 256K requests—inside a flat `55.2 GiB` RSS / `145.3 GiB` `phys_footprint` with `0.00 MB` swap, in-place trailing growth, and GPU-DMA relocation. All rotary embeddings use an FP64-derived Q0.64 modular-turns table (`< 5.4e-7` rad error up to 256K+, immune to `-ffast-math`).
- **Watchdog-Safe 2-Deep Adaptive Prefill:** Long Metal 4 command queues on M5 Ultra can hit macOS's AGX hardware event-wait watchdog (`AGX: Channel error 2`) when 4 heavy chunks sit queued behind each other. Switching to **2-deep double-buffered** command pipelining with **`pos`-aware 128-aligned chunk sizing** (`2560 → 1792 → 1280 → 768 → 512 → 384`) keeps every command buffer in the `1.0–1.45 s` sweet spot with **0.00 ms GPU bubbles** and **0 GPU errors** all the way from `4K` to `258K`.
- **Long-Context Split-KV Decode & Custom M5 Matrix Kernels:** Short contexts (`< 16K`) keep the exact baseline low-latency dispatch; at `>= 16K`, decode (`B <= 4`) switches to a zero-extra-RSS 16-way Split-KV attention kernel (`fa_gqa_decode_splitkv`) and single-slot DFlash2 verification routes to NAX Split-KV to keep all 80 M5 Ultra GPU cores saturated.
- **Adaptive Speculative Tree & Prompt-Lookup Decoding:** Compresses DFlash2 to 4-bit weights at boot for millisecond drafting with an online 1/2/4-branch statistical pruner and exact lossless verification, paired with escalating prompt-lookup decoding (up to 127 tokens per pass) for 360+ tok/s code edits.
- **Inline Prefix Checkpointing, Live-Slot Reuse & Fast Boot:** Captures reusable conversation snapshots inline without extra weight passes (`1.5–2.9 ms` exact repeat), reuses live slot state across multi-turn conversations (`171 ms` 64K Turn-2 TTFT = **376x speedup**), bounds tokenizer LRU cache memory for repeated 256K prompts, and boots in **3.84 s** with zero-Xcode Metal 4.1 support.

## Getting Started

### Requirements

- **Hardware:** Apple M5 Ultra Mac Studio (512 GB unified memory recommended for full 64-slot 512K KV pool; automatically scales KV pool & slots on smaller Macs).
- **Software:** **macOS 26.2+ / 27+**, Xcode Command Line Tools (`clang++` with C++20 and Metal 4.1 support), [`uv`](https://docs.astral.sh/uv/), and the Hugging Face CLI (`hf`).

### 1. Download Model Weights

```bash
hf download sabicap/sabi-noema-1.5 \
  --local-dir "$HOME/models/sabicap/sabi-noema-1.5"

hf download incoai/Qwen3.8-27B-DFlash2 \
  --local-dir "$HOME/models/incoai/Qwen3.8-27B-DFlash2"
```

### 2. Build & Start the Server

```bash
# Compile Metal 4.1 shaders and the C++20 engine + HTTP server
make -j8 metallib && make -j8 all

# Set up the isolated Python environment used by the tokenizer helper
uv sync

# Start the server with default native 262,144 context (waits until /health is ready)
MODEL_DIR="$HOME/models/sabicap/sabi-noema-1.5" \
DRAFT_DIR="$HOME/models/incoai/Qwen3.8-27B-DFlash2" \
./start.sh start

# Check status, health, or stop the server
./start.sh status
curl -s http://127.0.0.1:8110/health | python3 -m json.tool
./start.sh stop
```

Optional tuning environment variables: `MAX_CTX` (default `262144`), `SABI_KV_POOL_TOK` (default `524288` on >=192 GB Macs), `SABI_PREFIX_CAP` (default `32768`), `SABI_DFLASH_MAX_CTX` (default `262144`), `SABI_SLOTS` (default `64`).

### 3. Quick API Test

```bash
# OpenAI-compatible Chat Completions
curl -s http://127.0.0.1:8110/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "sabi-noema-1.5",
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}],
    "temperature": 0.0,
    "max_tokens": 128
  }'

# Anthropic-compatible Messages API
curl -s http://127.0.0.1:8110/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "sabi-noema-1.5",
    "max_tokens": 128,
    "temperature": 0.0,
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}]
  }'
```

## Credits & Acknowledgements

- **Target Model & Speculative Drafter:** [`sabicap`](https://huggingface.co/sabicap) for [`sabicap/sabi-noema-1.5`](https://huggingface.co/sabicap/sabi-noema-1.5) and [`incoai`](https://huggingface.co/incoai) for [`incoai/Qwen3.8-27B-DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2).
- **GPU Batched Top-K & Prompt-Lookup Inspiration:** [`@bleugreen`](https://github.com/bleugreen) and [`jundot`](https://github.com/jundot) ([`jundot/omlx`](https://github.com/jundot/omlx)) for [`oMLX` PR `#6203`](https://github.com/jundot/omlx/pull/6203) and [`oMLX` PR `#5779`](https://github.com/jundot/omlx/pull/5779); [`@Cut_Code`](https://x.com/Cut_Code/status/2126679348312686793) for Apple Silicon file-edit benchmarks; and Apoorv Saxena for Prompt Lookup Decoding ([`apoorvumang/prompt-lookup-decoding`](https://github.com/apoorvumang/prompt-lookup-decoding)).
- **Apple Silicon Metal 4.1 Community:** [`@VTX_727`](https://x.com/VTX_727/status/2129959061118468563), [`@LazyLocalLLM`](https://x.com/LazyLocalLLM), and [`@u1tra_instinct`](https://x.com/u1tra_instinct) for Apple M5 Metal 4.1 cache-swizzling, barrier-wave, and memory-bank analysis, alongside Apple's Metal 4 documentation and [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp).
- **Serving & Tokenization Systems:** Paged and contiguous memory-pool ideas from vLLM ([`vllm-project/vllm`](https://github.com/vllm-project/vllm), Kwon et al., [`arXiv:2309.06180`](https://arxiv.org/abs/2309.06180)), prefix-cache reuse from SGLang ([`sgl-project/sglang`](https://github.com/sgl-project/sglang), Zheng et al., [`arXiv:2312.07104`](https://arxiv.org/abs/2312.07104)), and fast Rust tokenization from Hugging Face [`huggingface/tokenizers`](https://github.com/huggingface/tokenizers).
- **Foundational Research:** Lossless speculative sampling (Leviathan et al., [`arXiv:2211.17192`](https://arxiv.org/abs/2211.17192); Chen et al., [`arXiv:2302.01318`](https://arxiv.org/abs/2302.01318)), tree verification (SpecInfer, Miao et al., [`arXiv:2305.09781`](https://arxiv.org/abs/2305.09781)), FlashAttention-2 (Tri Dao, [`arXiv:2307.08691`](https://arxiv.org/abs/2307.08691)), and chunked Gated DeltaNet linear attention (Yang et al., [`arXiv:2412.06464`](https://arxiv.org/abs/2412.06464)).
- **Optimization Methodology:** [`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) and [`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37) by [`@DannyMac180`](https://github.com/DannyMac180) ([Attention Heads](https://www.attentionheads.ai/move-37)).

## License

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) ([the-shop/mitnc](https://github.com/the-shop/mitnc)). Model weights remain subject to their respective upstream licenses.
