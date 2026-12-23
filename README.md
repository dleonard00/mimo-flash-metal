# mimo-flash-metal

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A bare-metal C++20 and Apple Metal 4.1 inference engine and local HTTP server for **[Xiaomi MiMo-V2.6-Flash-MOPD](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD)**, specifically optimized for a **single Apple M5 Ultra Mac Studio (512 GB unified memory)**. It runs the model's native 4-bit microscaling (`MXFP4`) Mixture-of-Experts weights, 8-bit floating-point (`FP8`) dense layers, and bundled 5-layer parallel speculative draft model (`DFlash`) — achieving **2.8× faster** single-user generation, **1.85× faster** long-prompt reading, and **1,188 tokens/s** across 64 simultaneous users with 100% mathematically identical output.

## Performance at a Glance

![MiMo-V2.6-Flash Performance Comparison](docs/performance.svg)

All numbers below were measured live over HTTP on a single Apple M5 Ultra Mac Studio (512 GB unified memory) against the stock `mlx-vlm` baseline server (running on Apple's MLX machine learning framework):

| Benchmark | Stock `mlx-vlm` | `mimo-flash-metal` | Improvement |
| :--- | ---: | ---: | :--- |
| **Single-User Speed (6-prompt median)** | 42.6 tokens/s | **119.1 tokens/s** (142.1 peak) | **2.8× faster** (3.3× at peak) |
| **Single-User Creative (temperature 0.6)** | 42.0 tokens/s | **113.7 tokens/s** mean | **2.7× faster**, exact lossless speculative sampling |
| **Thinking Mode** | 42.1 tokens/s | **171.9 tokens/s** | **4.1× faster** (full reasoning & text blocks) |
| **Code & File Editing (prompt-lookup)** | 42.5 tokens/s *(37.9 e2e)* | **320.1 tokens/s** | **7.5× faster**, 100% identical |
| **4 Simultaneous Users (combined decode)** | 108.7 tokens/s | **200.5 tokens/s** (160.5 end-to-end) | **1.85× faster** (168.2 ms time to first token) |
| **64 Simultaneous Users (deterministic)** | 452.9 comb / 240.9 e2e | **1,187.7 tokens/s** combined (977.8 end-to-end) | **2.6× comb / 4.1× e2e** (**1,206.9** direct) |
| **64 Simultaneous Users (temperature 0.6)** | 455.9 comb / 242.6 e2e | **765.3 tokens/s** combined (650.4 end-to-end) | **1.7× comb / 2.7× e2e** (exact stochastic) |
| **4K / 16K Cold Prompt Reading** | 1,755 / 1,626 tokens/s | **3,196 / 3,001 tokens/s** (3,301 peak) | **1.82× / 1.85× faster** (3/3 16K needle recall) |
| **4K / 16K Repeat Prompt Latency** | 2,483 / 10,882 ms exact *(2,500 / 10,888 ms tail)* | **1.0 ms / 13.2 ms** exact (**65.1 / 80.6 ms** suffix) | **2,483× / 824×** exact (**38× / 135×** suffix) |
| **Cold Start / Peak Memory / Swap** | 16.7 s / ~162 GB | **19.3 s / 159.5 GB / 0 MB swap** | **64 lazy slots**, lower memory than stock |

## What This Engine Accomplishes

- **100% Mathematically Lossless Native Execution:** Runs untouched native 4-bit (`MXFP4`) experts and 8-bit (`FP8`) dense weights with verified bit-exact parity across single-user and multi-user speculative decoding, zero logit drift on 4K and 16K prompts, and 3/3 recall on 16K needle-in-a-haystack tests.
- **64 Simultaneous Users at Zero Extra Peak Memory:** Uses buffer aliasing and lazy memory allocation to serve 64 simultaneous streaming users at **1,188 tokens/s** combined throughput while keeping peak memory at **159.5 GB** with zero swap growth.
- **Instant Exact-Repeat & Fast Suffix Caching:** Caches exact repeated 4K prompts down to **1.0 ms** (and 16K prompts down to **13.2 ms**), while follow-up questions on a cached 16K document start answering in **80.6 ms**.
- **Full OpenAI & Anthropic API Support:** Exposes OpenAI `/v1/chat/completions` (including structured `tool_calls`), `/v1/completions`, and Anthropic `/v1/messages` (streaming and non-streaming), plus automatic runtime Metal 4.1 shader compilation when full Xcode is not installed.

## How We Achieved These Improvements

- **Zero-Memory-Overhead 64-Slot Buffer Aliasing:** Reuses temporally non-overlapping scratch buffers (aliasing draft-model workspace onto idle prefill scratch and output-logit storage), actually shrinking eager scratch memory while doubling concurrent user capacity to 64 lazy slots.
- **Shared-Memory Grouped Attention & Parallel Expert Bucketing:** Added a grouped-query attention kernel for large multi-user batches where 8 GPU subgroups cooperatively share a single loaded key-value tile — cutting attention memory traffic by **8×** on sliding-window layers and **16×** on full-attention layers. Replaced serial expert routing scans with a parallel two-level prefix-sum bucket builder.
- **3-Way Concurrent Wave Mixture-of-Experts & Fast `DFlash` Drafting:** Routes active experts concurrently in one GPU wave according to token count per expert, while running the bundled 5-layer parallel `DFlash` draft model in bank-conflict-free 4-bit tiles and reading draft context weights once across all active users. An adaptive Bayesian pruner chooses optimal draft depths per user.
- **Direct-Device Sliding-Window Attention & Escalating Prompt-Lookup Editing:** Uses 2-barrier Flash Attention for full-attention layers and direct-device kernels for sliding-window layers to double cold prompt reading speed. For deterministic code editing, escalating prompt-lookup matching proposes up to 127 verbatim tokens per pass, reaching **320.1 tokens/s**.
- **Native C++20 HTTP Server & Zero-Cost Exact-Repeat Cache:** Keeps Python completely off the token-generation hot path with a native C++20 server, fast cached prompt tokenization, micro-burst request coalescing, and deterministic exact-repeat prefix caching.

## Quality & Accuracy (gBench)

Evaluated end-to-end over the live HTTP server with `gBench` (`--eval-limit 10`):

- **Golden Set Gate:** **13/14** (100% pass on `tool_use` 2/2, `chat_template` 4/4, `math`, `safety`, `structured_output`, `translation`, and `exact_knowledge`; 1 model-verdict `code_canonical` trailing-markdown/syntax formatting item).
- **Tier 2 Benchmark Suite (`8/8` text suites):** **60.9%** raw overall → **60.9%** nuanced adjusted overall (**+0.0 pts**).
- **Standout Suites:** `GSM8K` **100.0%**, `SEAL-Tools` **92.5%**, `MMLU-Redux` **90.0%** (`AMC/AIME` 50.0%, `NexusRaven` 50.0%).
- **Tool Calling & Chat Templates:** Structured OpenAI `tool_calls` (streaming and non-streaming) and `role: "tool"` / chat-template handling are verified live over HTTP.

## Development Methodology

This engine was built and tuned using AI coding-agent **skills** — reusable Markdown playbooks that guide an AI coding assistant through a disciplined engineering workflow:

- **[Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill):** Begins with hardware roofline modeling on Apple M5 Ultra, sets an honest stock baseline, tracks every A/B experiment in a structured ledger, and gates every change on live HTTP parity and stability tests.
- **[Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37)** *(inspired by [Attention Heads](https://www.attentionheads.ai/move-37))*: Steps back when incremental optimizations flatten out to design structural breakthroughs — such as zero-extra-RAM buffer aliasing for 64 slots, 8×/16× shared-tile grouped attention, and 3-way concurrent Mixture-of-Experts waves.

## Getting Started

### Hardware & Software Requirements

- **Mac:** Single **Apple M5 Ultra Mac Studio (512 GB unified memory)** with stock macOS memory settings (no system memory tweaks required).
- **Software:** macOS 26.2 or newer, Xcode or Xcode Command Line Tools (automatically compiles all 7 Metal 4.1 shader libraries at runtime if precompiled shaders are absent), and [`uv`](https://docs.astral.sh/uv/) for isolated Python dependencies.

### Download Weights

The checkpoint includes both the main model and the bundled 5-layer `DFlash` draft model:

```bash
hf download XiaomiMiMo/MiMo-V2.6-Flash-MOPD \
  --local-dir "$HOME/models/XiaomiMiMo/MiMo-V2.6-Flash-MOPD"
```

### Build & Run

```bash
# 1. Build Metal 4.1 shaders, native C++20 HTTP server, shared library, and test binary
make -j4

# 2. Set up the isolated Python environment (prompt tokenizer helper)
uv sync

# 3. Start the server on port 8099 (background daemon with health check)
MODEL_DIR="$HOME/models/XiaomiMiMo/MiMo-V2.6-Flash-MOPD" ./start.sh start

# Check status, restart, or stop cleanly
./start.sh status
./start.sh restart
./start.sh stop
```

### Quick API Test

```bash
# OpenAI Chat Completions API
curl -s http://127.0.0.1:8099/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mimo-v2.6-flash",
    "messages": [{"role": "user", "content": "Explain Apple Silicon unified memory bandwidth in two paragraphs."}],
    "temperature": 0.6,
    "max_tokens": 512,
    "chat_template_kwargs": {"enable_thinking": true}
  }'

# Anthropic Messages API
curl -s http://127.0.0.1:8099/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mimo-v2.6-flash",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}]
  }'
```

## Credits & Acknowledgements

- **[@LazyLocalLLM](https://github.com/LazyLocalLLM/glm53-m5-ultra)** — for direct-gather bank-conflict-free 8-subgroup and compact 3-workgroup-per-core Apple Metal 4.1 matrix kernels.
- **[@u1tra_instinct](https://x.com/u1tra_instinct)** ([`drowzeys`](https://github.com/drowzeys)) and **[@ashxhart](https://x.com/ashxhart)** ([`TensorFold`](https://github.com/TensorFold)) — for Metal 4.1 cooperative-tensor matrix multiplication insights and bare-metal Apple Silicon runtime design.
- **[@VTX_727](https://x.com/VTX_727)** ([barrier-wave analysis](https://x.com/VTX_727/status/2129959061118468563)) — for Metal barrier-wave reduction insights motivating our 2-barrier attention kernels, 3-way concurrent Mixture-of-Experts waves, and fused routing.
- **[@jundot](https://github.com/jundot) & [@bleugreen](https://github.com/bleugreen)** ([`oMLX` PR #6203](https://github.com/jundot/omlx/pull/6203)) — for GPU batched top-k candidate filtering ideas used in lossless creative speculative sampling.
- **Apoorv Saxena** — [*Prompt Lookup Decoding*](https://github.com/apoorvumang/prompt-lookup-decoding) for lossless prompt n-gram drafting.
- **Yaniv Leviathan et al. & Charlie Chen et al.** — for mathematically lossless stochastic speculative rejection sampling.
- **Tri Dao** — [*FlashAttention*](https://github.com/Dao-AILab/flash-attention) for online-softmax tiled attention algorithms.
- **Xiaomi MiMo** — for releasing [`XiaomiMiMo/MiMo-V2.6-Flash-MOPD`](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD) with native 4-bit/8-bit weights and the bundled 5-layer `DFlash` draft model.
- **Agentic Optimization Playbooks:** [Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill) and [Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37) ([Attention Heads](https://www.attentionheads.ai/move-37)).

## License

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) ([the-shop/mitnc](https://github.com/the-shop/mitnc)). Model weights remain subject to their respective upstream licenses.
