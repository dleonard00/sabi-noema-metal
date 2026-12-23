# sabi-noema-metal

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A custom C++20 and Apple Metal 4.1 inference engine and OpenAI/Anthropic-compatible HTTP server for **[`sabicap/sabi-noema-1.5`](https://huggingface.co/sabicap/sabi-noema-1.5)**, built and optimized specifically for a **single Apple M5 Ultra Mac Studio (512 GB unified memory)**.

Because `sabi-noema-1.5` uses a recurrent **LoopRes** design—passing each token twice through its 24 core layers in full 16-bit brain-floating-point precision (**BF16**)—standard frameworks read 75.6 GB of weights for every single generated word and crawl along at 6.4–10.3 tokens per second. This engine pairs the untouched full-precision model with **[`incoai/Qwen3.8-27B-DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2)** (**DFlash2**, a lightweight companion draft model that guesses several upcoming tokens at once for the main model to verify in parallel) and custom Apple M5 matrix-acceleration shaders to achieve **6.1x faster** single-user generation than current `mlx-vlm` (**9.8x** vs earlier `mlx-vlm`) and **64 simultaneous users** at **2.8x** stock end-to-end throughput with 100% mathematically lossless output.

## Performance at a Glance

![sabi-noema-metal Performance Comparison](docs/performance.svg)

All measurements were verified on a single Apple M5 Ultra Mac Studio (512 GB unified memory, 80-core GPU) with zero disk swap and zero GPU errors. Stock baselines below reflect current `mlx-vlm` (with earlier `mlx-vlm` figures noted where updated):

| Benchmark | Stock Baseline (`mlx-vlm`) | `sabi-noema-metal` | Improvement |
| --- | ---: | ---: | --- |
| **Single-User Speed (deterministic)** | 10.3 tokens/s *(6.4 earlier `mlx-vlm`)* | **62.9 tokens/s** median (**73.3** peak) | **6.1x faster** (**7.1x** peak; **9.8x** vs earlier) |
| **Single-User Speed (creative, temp 0.6)** | 10.31 tokens/s | **62.6 tokens/s** median (**72.3** peak) | **6.1x faster** (**7.0x** peak) |
| **Thinking Mode (step-by-step reasoning)** | 10.20 tokens/s | **70.8 tokens/s** | **6.9x faster** (100% lossless reasoning) |
| **Code & File Editing (verbatim edits)** | 10.27 decode / 9.97 e2e | **364.5 tokens/s** decode (**278.1** end-to-end) | **35.5x faster** decode (**27.9x** end-to-end) |
| **32 Simultaneous Users** | 157.6 e2e / 356.1 combined | **434.9 tokens/s** end-to-end (**654.3** combined) | **2.8x faster** e2e (**1.8x** combined) |
| **64 Simultaneous Users** | 209.9 e2e / 652.2 combined | **592.4 tokens/s** end-to-end (**752.8** combined) | **2.8x faster** e2e (**+15%** combined) |
| **4K Prompt Reading (cold / exact repeat)** | 1,943 tok/s / 2,245 ms *(no cache; 1,189 earlier)* | **1,455.6 tokens/s** / **2.5 ms** repeat | **898x faster** repeat (+22% cold vs earlier) |
| **16K Prompt Reading (cold / shared prefix)** | 1,984 tok/s / 8,959 ms *(no cache)* | **1,377.0 tokens/s** / **109.7 ms** warm | **81.7x faster** warm prefix, 3/3 needle pass |
| **Cold Startup / Peak Memory** | 2.49 s load | **4.26 s** (64 slots) / **~55.2 GB** RAM | **0 MB** swap, 100% lossless |

## Quality & Accuracy (gBench)

Evaluated live over HTTP on the local `gBench` suite (Dec 2026):

- **Tier 1 Golden Set:** **PASS 14/14** (100%)
- **Tier 2 Evals (`--eval-limit 10`, 8/8 text suites):** **62.2%** raw overall | **62.2%** nuanced adjusted (+0.0)
- **Standout Suites:** `gsm8k` **100.0%**, `seal_tools` **95.2%**, `amc_aime` **80.0%**, `mmlu_redux` **70.0%**
- **API & Tool Calling:** Verified structured OpenAI `tool_calls` (streaming & non-streaming) and `role: "tool"` / chat-template round-trip handling.

## What This Engine Accomplishes

- **Breaks the recurrent memory-bandwidth bottleneck:** Amortizes the 75.6 GB per-step weight read across up to 32 candidate tokens at once, lifting single-user speed from 10.3 tokens/s (6.4 on earlier `mlx-vlm`) to 62.9–73.3 tokens/s without altering a single weight in the full-precision model.
- **Scales cleanly to 64 simultaneous users:** Serves 64 concurrent requests at **592.4 tokens/s** end-to-end (**559.1 tokens/s** under creative sampling) inside a flat **~55.2 GB** memory footprint.
- **Instant repeat prompts and blazing code edits:** Replays repeated 4K and 16K prompts in under 3 ms, and accelerates verbatim code edits to **364.5 tokens/s** with zero quality loss.
- **Native OpenAI and Anthropic server:** Runs a standalone C++20 HTTP server with streaming and non-streaming support for OpenAI `/v1/chat/completions`, `/v1/completions`, and Anthropic `/v1/messages` (including thinking blocks).

## How We Achieved These Improvements

- **Custom Apple M5 Matrix-Acceleration Kernels:** Every linear projection and attention pass runs directly in hand-tuned **Metal 4.1** (Apple's latest GPU programming framework) shaders designed for the M5 Ultra's 80-core GPU and unified memory hierarchy. Weight tiles are swizzled to stay hot in Apple's large system cache across parallel token batches, keeping verification latency close to the raw memory-bandwidth floor.
- **Adaptive Multi-Branch Speculative Decoding:** At startup, the companion DFlash2 drafter is compressed to compact 4-bit weights so it runs in a few milliseconds. During generation, an online statistical pruner dynamically chooses between 1, 2, and 4 speculative tree branches, while mathematically exact verification guarantees identical output distributions for both deterministic and creative sampling.
- **Escalating Prompt-Lookup Decoding for Code Edits:** For refactoring and file-editing tasks, the engine scans the prompt for matching phrases and verifies up to 127 copied tokens in a single GPU pass. After an edit boundary, long phrase matches immediately re-engage full-speed verification, pushing verbatim edits past 360 tokens/s.
- **Elastic Global Conversation Memory Pool:** Instead of reserving fixed 32K-token buffers per slot, the engine allocates an elastic pool of 4K-token contiguous blocks shared across all 64 slots. Idle memory stays unallocated until needed, shrinking GPU memory residency by over 57 GB while doubling slot capacity.
- **Zero-Split Prefix Checkpointing and Instant Repeat Cache:** Long prompts capture reusable conversation-memory snapshots inline during normal reading without extra weight passes. Repeated prompts skip recomputation entirely for under-3 ms time to first token, and a fast two-level tokenizer cache speeds up shared-prefix edits by over 180x.
- **Parallel Startup and Zero-Xcode Compilation:** Model weight loading, GPU memory setup, and multi-threaded shader compilation run concurrently so the full 64-slot server is ready in 4.26 seconds, with automatic runtime shader compilation even without a full Xcode install.

## Development Methodology

This engine was built and tuned with an AI coding assistant guided by **agent skills**—reusable Markdown playbooks that structure an AI assistant's workflow around disciplined measurement, verification, and problem-solving rather than trial-and-error edits:

- **[Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill):** Drives roofline-first performance modeling (calculating the hardware's theoretical memory and compute ceilings before writing code), capturing a strict stock baseline, running noise-controlled A/B experiments, and verifying mathematical accuracy and memory stability on every change.
- **[Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37)** *(inspired by [Attention Heads](https://www.attentionheads.ai/move-37))*: Used whenever incremental kernel tuning hits a ceiling—stepping back to question baked-in assumptions and invent structural breakthroughs such as grafting a companion DFlash2 drafter onto LoopRes's second-pass hidden states, building an elastic 64-slot conversation memory pool, and fusing inline mid-chunk prefix checkpoints.

## Getting Started

### Hardware & Software Requirements

- **Mac:** Single **Apple M5 Ultra Mac Studio (512 GB unified memory)** with default macOS memory settings (no system tweaks required).
- **OS & Tools:** **macOS 26.2+ / 27+**, Xcode Command Line Tools (`clang++` with C++20 and Metal 4.1 support), [`uv`](https://docs.astral.sh/uv/), and the Hugging Face CLI (`hf`).

### 1. Download Model Weights

Download the full-precision target model (~51 GB) and the companion DFlash2 speculative drafter (~2.4 GB):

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

# Start the server in the background (waits until /health is ready)
MODEL_DIR="$HOME/models/sabicap/sabi-noema-1.5" \
DRAFT_DIR="$HOME/models/incoai/Qwen3.8-27B-DFlash2" \
./start.sh start

# Check status, health, or stop the server
./start.sh status
curl -s http://127.0.0.1:8110/health | python3 -m json.tool
./start.sh stop
```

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
