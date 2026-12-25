# mimo-flash-metal

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A bare-metal C++20 and Apple Metal 4.1 inference engine and local HTTP server for **[Xiaomi MiMo-V2.6-Flash-MOPD](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD)**, specifically optimized for a **single Apple M5 Ultra Mac Studio (512 GB unified memory)**. It runs the model's native 4-bit microscaling (`MXFP4`) Mixture-of-Experts weights, 8-bit floating-point (`FP8`) dense layers, and bundled 5-layer parallel speculative draft model (`DFlash`) — with **524,288-token (512K) verified elastic context (1M-ready)**, **full omni multimodal input (image, audio, and video)**, **2.8× faster** single-user generation, **1.85× faster** prompt reading, and **1,188 tokens/s** across 64 simultaneous users with 100% mathematically lossless output.

## Performance at a Glance

![MiMo-V2.6-Flash Performance Comparison](docs/performance.svg)

All numbers below were measured live over HTTP on a single Apple M5 Ultra Mac Studio (512 GB unified memory) against the stock `mlx-vlm` baseline server (running on Apple's MLX framework):

| Benchmark | Stock `mlx-vlm` | `mimo-flash-metal` | Improvement |
| :--- | ---: | ---: | :--- |
| **Single-User Speed (6-prompt median)** | 42.6 tokens/s | **119.1 tokens/s** (142.1 peak) | **2.8× faster** (3.3× at peak) |
| **Single-User Creative (temperature 0.6)** | 42.0 tokens/s | **113.7 tokens/s** mean | **2.7× faster**, exact lossless speculative sampling |
| **Thinking Mode** | 42.1 tokens/s | **171.9 tokens/s** | **4.1× faster** (full reasoning & text blocks) |
| **Code & File Editing (prompt-lookup)** | 42.5 tokens/s *(37.9 e2e)* | **320.1 tokens/s** | **7.5× faster**, 100% identical |
| **4 Simultaneous Users (combined decode)** | 108.7 tokens/s | **200.5 tokens/s** (160.5 end-to-end) | **1.85× faster** (168.2 ms time to first token) |
| **64 Simultaneous Users (deterministic)** | 452.9 comb / 240.9 e2e | **1,187.7 tokens/s** combined (977.8 end-to-end) | **2.6× comb / 4.1× e2e** (**1,206.9** direct) |
| **64 Simultaneous Users (temperature 0.6)** | 455.9 comb / 242.6 e2e | **765.3 tokens/s** combined (650.4 end-to-end) | **1.7× comb / 2.7× e2e** (exact stochastic) |
| **4K / 16K Cold Prompt Reading** | 1,755 / 1,626 tokens/s | **3,231 / 3,038 tokens/s** | **1.84× / 1.87× faster** |
| **4K / 16K Repeat Prompt Latency** | 2,483 / 10,882 ms exact | **1.0 ms / 13.2 ms** exact (**48.9 / 51.3 ms** warm) | **2,483× / 824×** exact (**51× / 212×** warm) |
| **Long-Context Needle Recall (65K / 262K / 524K)** | 262K max | **3/3 PASS up to 524,109 tokens** (1M-ready) | **2× baseline context**, **0.00 MB swap** |
| **Cold Start / Memory / Swap** | 16.7 s / ~162 GB | **17.4 s / 159.6 GiB RSS** (`267→292 GiB` phys) | **−47.3 GiB cold footprint**, **0.00 MB swap** |

Back-to-back A/B verification against the prior 32K text-only Metal baseline confirmed **zero short-context regression**: **100.8%** single-user deterministic decode, **104.6%** creative decode (`T=0.6`), **97.2–101.6%** c4–c64 concurrent throughput, and **99.8–100.0%** 4K/16K prompt reading.

## Long-Context & Omni Multimodal Capabilities

- **524,288-Token (512K) Verified Elastic Context (1M-Ready):** Replaces fixed global KV arrays with per-slot elastic Full-KV arenas (`4K → 16K → 32K → 64K → 128K → 256K → 512K → 1M`) indexed through a compact GPU pointer table, paired with FP64-derived split-precision RoPE tables (`< 5×10⁻⁷` cos/sin error past 1M positions). Empirically verified **3/3 needle-in-a-haystack PASS** at **65,356** (`2,183` tok/s prefill / `67.8` tok/s decode), **261,973** (`1,253` tok/s prefill / `19.2` tok/s decode), and **524,109** tokens (`755` tok/s prefill / `10.4` tok/s decode) while dropping cold `phys_footprint` by **47.3 GiB** (`314.5 → 267.2 GiB`, peaking at `292.0 GiB` with **0.00 MB swap**). Full 1M (`1,048,576`) context is available via `MIMO_FLASH_MAX_CTX=1048576`.
- **Full Omni Multimodal Input (Image, Audio & Video):** Ships with a standalone, lazy persistent MLX multimodal sidecar (`mm_sidecar/` + `include/mm_sidecar_client.hpp`) supporting OpenAI `image_url` (single images and 10+ multi-image batches), Anthropic base64 `image` blocks, `input_audio` (WAV/M4A/MP3), and `video_url` (raw MP4 uploads up to the 256 MiB HTTP body limit as well as pre-extracted `frames` lists). Text-only requests bypass the sidecar completely — adding **0 ms cold start**, **0 GiB cold RSS**, and leaving the Metal decode loop 100% untouched. Multimodal KV slots are strictly isolated from the text prefix cache.
- **Full OpenAI & Anthropic API + Tool-Calling Parity:** Exposes OpenAI `/v1/chat/completions`, `/v1/completions`, and Anthropic `/v1/messages` with verified **4/4** non-streaming and streaming XML tool calling (`tool_calls` / `tool_use`), `reasoning_content` / `thinking` toggling, HTTP 400 context-overflow guards, and 15-second SSE keepalives for long prompts.

## How We Achieved These Improvements

- **Elastic Per-Slot Full-KV & Zero-Overhead Buffer Aliasing:** Allocates Full-attention KV lazily per slot across power-of-two tiers with automatic idle-slot reclamation and tight prefix-cache snapshots, while aliasing temporally disjoint prefill, draft, and logit scratch buffers — serving 64 concurrent slots up to 512K/1M context at lower physical footprint than a fixed 32K pool.
- **Shared-Memory Grouped Attention & Parallel Expert Bucketing:** Grouped-query attention kernels share a single loaded KV tile across 8 GPU subgroups — cutting attention memory traffic by **8×** on sliding-window layers and **16×** on full-attention layers — paired with a parallel two-level SIMD prefix-sum expert bucket builder.
- **3-Way Concurrent Wave Mixture-of-Experts & Fast `DFlash` Drafting:** Routes experts concurrently in one GPU wave according to per-expert token count, runs the bundled 5-layer `DFlash` drafter in bank-conflict-free 4-bit tiles with batched context ingestion, and uses a lossless Bayesian pruner to choose optimal per-user draft depths.
- **2-Barrier Flash Attention & Escalating Prompt-Lookup Editing:** Uses 2-barrier Flash Attention for full-attention layers and direct-device kernels for sliding-window layers. For deterministic code editing, escalating prompt-lookup matching proposes up to 127 verbatim tokens per pass (**320.1 tokens/s**).
- **Native C++20 HTTP Server & Zero-Cost Exact-Repeat Cache:** Keeps Python completely off the token-generation hot path with a native C++20 server, offset-mapped prefix tokenization caching, micro-burst request coalescing, and deterministic exact-repeat prefix caching.

## Quality & Accuracy (gBench)

Evaluated end-to-end over the live HTTP server with `gBench` (`--eval-limit 10`):

- **Golden Set Gate:** **13/14** (100% pass on `tool_use` 2/2, `chat_template` 4/4, `math`, `safety`, `structured_output`, `translation`, and `exact_knowledge`; 1 model-verdict `code_canonical` trailing-markdown formatting item).
- **Tier 2 Benchmark Suite (`8/8` text suites):** **60.9%** raw / nuanced adjusted overall (**+0.0 pts**).
- **Standout Suites:** `GSM8K` **100.0%**, `SEAL-Tools` **92.5%**, `MMLU-Redux` **90.0%** (`AMC/AIME` 50.0%, `NexusRaven` 50.0%).
- **Multimodal, Tools & Long Context:** Verified live across single/10-image, M4A audio, raw MP4 & frame-list video, OpenAI + Anthropic streaming/non-streaming tool calling, reasoning toggle, HTTP 400 overflow guards, and 65K/262K/524K needle recall.

## Development Methodology

This engine was built and tuned using AI coding-agent **skills** — reusable Markdown playbooks that guide an AI coding assistant through a disciplined engineering workflow:

- **[Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill):** Begins with hardware roofline modeling on Apple M5 Ultra, sets an honest stock baseline, tracks every A/B experiment in a structured ledger, and gates every change on live HTTP parity and stability tests.
- **[Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37)** *(inspired by [Attention Heads](https://www.attentionheads.ai/move-37))*: Steps back when incremental optimizations flatten out to design structural breakthroughs — such as elastic per-slot Full-KV tables, zero-extra-RAM buffer aliasing for 64 slots, 8×/16× shared-tile grouped attention, and 3-way concurrent Mixture-of-Experts waves.

## Getting Started

### Hardware & Software Requirements

- **Mac:** Single **Apple M5 Ultra Mac Studio (512 GB unified memory)** with stock macOS memory settings (no system memory tweaks required).
- **Software:** macOS 26.2 or newer, Xcode or Xcode Command Line Tools (automatically compiles all 7 Metal 4.1 shader libraries at runtime if precompiled shaders are absent), and [`uv`](https://docs.astral.sh/uv/) for isolated Python environments.

### Download Weights

The checkpoint includes the main model, vision/audio encoders, and bundled 5-layer `DFlash` draft model:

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

# 3. (Optional) Set up the omni multimodal sidecar environment for image, audio, and video inputs
(cd mm_sidecar && uv sync)

# 4. Start the server on port 8099 (default 524,288 context; set MIMO_FLASH_MAX_CTX=1048576 for 1M)
MODEL_DIR="$HOME/models/XiaomiMiMo/MiMo-V2.6-Flash-MOPD" ./start.sh start

# Check status, restart, or stop cleanly
./start.sh status
./start.sh restart
./start.sh stop
```

### Quick API Test

```bash
# OpenAI Chat Completions API (text, reasoning, tools, or image_url / input_audio / video_url)
curl -s http://127.0.0.1:8099/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mimo-v2.6-flash",
    "messages": [{"role": "user", "content": "Explain Apple Silicon unified memory bandwidth in two paragraphs."}],
    "temperature": 0.6,
    "max_tokens": 512,
    "chat_template_kwargs": {"enable_thinking": true}
  }'

# Anthropic Messages API (text, base64 image blocks, thinking, and tool_use)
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
- **Xiaomi MiMo** — for releasing [`XiaomiMiMo/MiMo-V2.6-Flash-MOPD`](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD) with native 4-bit/8-bit weights, omni multimodal encoders, and the bundled 5-layer `DFlash` draft model.
- **Agentic Optimization Playbooks:** [Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill) and [Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37) ([Attention Heads](https://www.attentionheads.ai/move-37)).

## License

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) ([the-shop/mitnc](https://github.com/the-shop/mitnc)). Model weights remain subject to their respective upstream licenses.
