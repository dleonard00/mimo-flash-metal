# mimo-flash-metal

Bare-metal **C++20 / Objective-C++ / Metal 4.1 + NAX** single-Mac inference engine and native C++20 HTTP/1.1 + SSE server (`build/mimo-flash-http`) for **[`XiaomiMiMo/MiMo-V2.6-Flash-MOPD`](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD)** (native MXFP4 MoE + FP8 dense weights + bundled 5-layer block-8 DFlash parallel speculative drafter, `159.4 GiB` RSS).

Built and hill-climbed through **Move 37 Rounds 1–4** specifically for a **single 512 GB Apple M5 Ultra Mac Studio** on stock `iogpu.wired_limit_mb=0` with **`0.00 MB` swap growth** and **100% mathematically lossless** execution (`4/4` bit-exact `c1` `AR == DFlash`, `4/4` bit-exact `c4` `AR == Batched DFlash`, exact `B=130` NAX prefill parity, and unbiased Leviathan/Chen `T > 0` speculative sampling).

### Headline Verified Numbers (Single Apple M5 Ultra 512 GB — Move 37 Round 4)

- **`118.34 tok/s` median / `120.46 tok/s` mean / `148.07 tok/s` peak** (`c1 T=0.0` HTTP SSE across 6 diverse prompts) — **`2.78×–3.45×` faster than `mlx-vlm`** (`42.53 tok/s`).
- **`112.54 tok/s` (`c1 T=0.6` mean, `144.22 tok/s` peak)** and **`177.89 tok/s` (`thinking` mode = `+7.4%` vs R3, `+61.5%` vs R1)** via zero-extra-pass GPU batched `T>0` candidate extraction and fused parallel-SG router+buckets.
- **`157.96 tok/s` agg-e2e / `199.17 tok/s` sum-dec (`c4 T=0`, `+12.2%` sum-dec vs R3)**, **`195.30 tok/s` sum-dec (`c4 T=0.6`, `+6.2%` vs R3)**, and **`192.04 tok/s` agg-e2e / `229.43 tok/s` sum-dec (`c8 T=0`)** across **8 concurrent HTTP SSE streams** in native C++20 `mimo-flash-http`.
- **`3,011.8 tok/s` (4K, `+32.2%` vs R3) / `2,798.6 tok/s` (16K, `+28.6%` vs R3)** cold HTTP prefill, **`72.0 ms` (4K, `-24.1%` vs R3) / `85.9 ms` (16K, `-6.0%` vs R3)** warm prefix cache TTFT (`18.9×–68.2×` faster than cold), **`3/3` 16K Needle-in-a-Haystack PASS**.
- **`16.83 s` cold start** (parallel weight load + tokenizer sidecar), **`159.44 GiB` peak RSS** (even with 8 slots!), **`0.00 MB` swap delta**, **Anthropic `/v1/messages` NS+SSE PASS**.

---

## Target Hardware & Setup

| Component | Specification |
| :--- | :--- |
| **Machine** | Single **Apple M5 Ultra Mac Studio (512 GB unified memory)** *(also fits comfortably on 256 GB M3/M5 Ultra)* |
| **GPU** | 80-core Apple Silicon GPU with **Metal 4.1 + NAX** (`120.8 TFLOPS` BF16/FP16 NAX) |
| **Memory Bandwidth** | `990.7 GB/s` unified memory bandwidth |
| **OS & Toolchain** | **macOS 26.2+ / 27+** with full **Xcode** (`xcrun metal -std=metal4.1`), **uv** for isolated Python `.venv` |
| **Kernel Memory Settings** | **Stock `iogpu.wired_limit_mb=0`** — no `sudo sysctl` tweaks required (`0.00 MB` swap growth) |

> **Optional Multi-Mac Clusters:** This engine runs entirely on a **single** Mac Studio (`159.4 GiB` RSS). If you deploy larger models across dual Mac Studios, configure native macOS Thunderbolt 5 RDMA (`rdma_ctl enable` in Recovery, static Thunderbolt Bridge IPv4, passwordless SSH, and up to 4× TB5 cables for ~37 GB/s RAM-to-RAM).

---

## Intended Model Weights

- **Hugging Face Repo:** [`XiaomiMiMo/MiMo-V2.6-Flash-MOPD`](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD) (native MXFP4 MoE + FP8 dense + bundled `dflash/` 5-layer parallel drafter)

```bash
hf download XiaomiMiMo/MiMo-V2.6-Flash-MOPD --local-dir "$HOME/models/XiaomiMiMo/MiMo-V2.6-Flash-MOPD"
```

---

## What Changes Were Made & Metrics Optimized

### Key Architecture & Move 37 Rounds 1 → 4 Breakthroughs

1. **Move 37 R4 — Native C++20 HTTP/1.1 Keep-Alive + Chunked SSE Server (`build/mimo-flash-http`):** Replaces the Python FastAPI/uvicorn hot loop with a zero-Python, zero-GIL, zero-ctypes C++20 server featuring an `O(1)` native ByteLevel BPE detokenizer (`src/bpe_detok.hpp`), prompt-only `tokenizer_helper.py` sidecar booted in parallel with weight loading, emit-before-save TTFT, dedicated `QOS_CLASS_USER_INTERACTIVE` P-core GPU worker thread, configurable spin-wait (`MIMO_SPIN_WAIT_MS`), and **`c1..c8` 8-slot continuous batching** (`192.04 agg / 229.43 sum-dec` at `c8`).
2. **Move 37 R4 — 8-SG Direct-Gather `BM=128 BK=128` Padded `Ws[64×136]` MXFP4 MoE + FP8 Dense NAX + Zero-RSS `PREFILL_CHUNK = 4096`:** Eliminates `moe_pf_gather_x` (`-47` dispatches, `-12 GB` DRAM) and `silu_pair_bf16` (`-47` dispatches) via direct-gather `BM=128` MoE (`moe_mxfp4_up_seg128_r4`, `moe_mxfp4_dn_seg128_r4`) and L0-LUT FP8 dense NAX (`gemm_fp8_seg128_r4`, supporting both `scale_shift=6` Full QKV and `scale_shift=7` SWA QKV/Dense MLP) for `B >= 128`, paired with lifetime-disjoint **Pool A aliasing (`384 MiB`)** and `DFLASH_RING`-sliced capture (`-140 MiB` runtime RAM at `2×` chunk size!). Pushes live HTTP prefill from `2,277.5 -> 3,011.8 tok/s` (4K, **`+32.2%`**) and `2,176.1 -> 2,798.6 tok/s` (16K, **`+28.6%`**).
3. **Move 37 R4 — 8 KB Narrow `BN=32` Double-Buffered Split-K FP8 + Split-K BF16 `o_proj` + NAX Batched DFlash (`B = 9..32`):** Cuts target verify latency by `-3.3 to -3.9 ms` across `B = 12..24` (`B=12: 44.00 -> 40.71 ms`, `B=16: 46.61 -> 43.19 ms`, `B=24: 51.80 -> 48.02 ms`) and routes `B > 8` batched DFlash through double-buffered `BM=16` Q4_0 NAX (`3–4×` faster batched drafting), boosting `c4 T=0` to **`157.96 agg / 199.17 sum-dec` (`+12.2%`)** and unlocking **`c8`**.
4. **Move 37 R4 — Zero-Extra-Pass GPU Batched `T>0` Candidate Extractor (`oMLX` PR `#6203` inspired) + Fused Parallel-SG Router+Buckets:** Reuses `argmax_f32_stage1`'s `part_val` (`149` floats/row) with chunk-local threadgroup aggregation (`98%` of chunks do zero global atomics, exact NEON overflow fallback), raising `c1 T=0.6` to **`112.54 tok/s`**, `c4 T=0.6` sum-dec to **`195.30 tok/s`**, and `Thinking` to **`177.89 tok/s` (`+7.4%` vs R3)**.
5. **Move 37 R2–R3 Foundations Preserved:** Zero-LUT split-nibble `half4` Q4_0 2-row DFlash (`2.48 ms`), Exact Softmax Unbiased Martingale/Wald Bayes `c1` Pruner + 2-Branch Speculative Tree, Multi-Stream Marginal-Cost `R*` Pruner (`M_max=24`), Split-KV NAX Full Attention warm tails (`72.0 ms` 4K / `85.9 ms` 16K warm TTFT), and lazy GPU-resident Exact Prefix Cache (`Full KV + 256-token SWA + 1024-token DFlash KV`).

### Full Before / After Verified Benchmark Table

| Metric | Control 0 (`mlx-vlm 0.8.5`) | Move 37 R1 | Move 37 R2 | Move 37 R3 | **Move 37 R4 (`mimo-flash-http`)** | **R4 Gain vs C0 / R3** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cold Start (HTTP Ready)** | `16.66 s` | `8.82 s` (Q8) | `16.15 s` | `17.00 s` | **`16.83 s`** (8 slots) | Parallel tok boot |
| **RSS / Swap Growth** | ~162 GiB | `162.2 GiB` / `0` | `161.9 GiB` / `0` | `159.61 GiB` / `0` | **`159.44 GiB` / `0.00 MB`** | **`-0.17 GiB` w/ 8 slots** |
| **Exact Parity (`c1` / `c4`)** | Reference | `128/128` `c1` | `c1`+`c4` exact | `4/4` `c1`, `4/4` `c4` | **`4/4` `c1`, `4/4` `c4`, `B=130` exact** | **100% Lossless** |
| **`c1 T=0.0` (6 prompts, HTTP SSE)** | `42.53 / 42.88` | `98.98 / 138.35` | `118.41 / 141.68` | `119.01 / 148.01` | **`118.34 med / 120.46 mean / 148.07 peak`** | **`2.78×–3.45×` vs C0** |
| **`c1 T=0.6` (Lossless Stochastic)** | `42.20 tok/s` | `84.02` (ctrl) | `108.92 tok/s` | `110.44 tok/s` | **`112.54 tok/s`** (`144.22` peak) | **`2.67×` vs C0 / `+1.9%` vs R3** |
| **`c1` Thinking Mode** | — | `110.15 tok/s` | `160.42 tok/s` | `165.58 tok/s` | **`177.89 tok/s`** | **`+7.4%` vs R3 / `+61.5%` vs R1** |
| **`c4 T=0.0` (agg-e2e / sum-dec)** | `103.22 / 108.66` | `137.08 / 143.57` | `149.40 / 179.67` | `146.66 / 177.56` | **`157.96 / 199.17 tok/s`** | **`1.83×` vs C0 / `+12.2%` vs R3** |
| **`c4 T=0.6` (agg-e2e / sum-dec)** | — | — | — | `148.03 / 183.98` | **`144.89 / 195.30 tok/s`** | **`+6.2%` sum-dec vs R3** |
| **`c8 T=0.0` (agg-e2e / sum-dec)** | — | — | — | — | **`192.04 / 229.43 tok/s`** | **8-slot concurrency unlocked!** |
| **`4K` Cold Prefill (HTTP)** | `1,668.6` (6K) | `2,003.4` (6K) | `2,028.9 tok/s` | `2,277.5 tok/s` | **`3,011.8 tok/s`** (`1.36 s`) | **`1.80×` vs C0 / `+32.2%` vs R3** |
| **`4K` Warm Prefix Cache TTFT** | `3,364 ms` (6K) | `111.5 ms` (6K) | `97.0 ms` | `94.9 ms` | **`72.0 ms`** (`4,079` cached) | **`46.7×` vs C0 / `-24.1%` vs R3** |
| **`16K` Cold Prefill (HTTP)** | `1,524.8` (24K) | `1,807.3` (24K) | `1,944.9 tok/s` | `2,176.1 tok/s` | **`2,798.6 tok/s`** (`5.86 s`) | **`1.84×` vs C0 / `+28.6%` vs R3** |
| **`16K` Warm Prefix Cache TTFT** | — | — | `142.7 ms` | `91.4 ms` | **`85.9 ms`** (`16,364` cached) | **`68.2×` vs cold / `-6.0%` vs R3** |
| **`16K` Needle / Anthropic NS+SSE** | — | PASS | `3/3` / PASS | `3/3` / PASS | **`3/3` PASS / PASS (`391`/`391`)** | **100% Verified** |

---

## Build & Run

### 1. Prerequisites & Build

```bash
# Build compiled Metal 4.1 library, native C++20 HTTP server, shared dylib, and test binary
make -j4

# Create isolated Python virtual environment with uv (used only by prompt-only tokenizer_helper.py)
uv sync
```

### 2. Start the Server

```bash
# Start native C++20 build/mimo-flash-http via start.sh (background daemon with health check)
MODEL_DIR="$HOME/models/XiaomiMiMo/MiMo-V2.6-Flash-MOPD" ./start.sh start
./start.sh status
./start.sh restart
./start.sh stop

# Or pass CLI flags directly
./start.sh start --model "$HOME/models/XiaomiMiMo/MiMo-V2.6-Flash-MOPD" --port 8099 --max-ctx 32768 --slots 8
./build/mimo-flash-http --model "$HOME/models/XiaomiMiMo/MiMo-V2.6-Flash-MOPD" --host 0.0.0.0 --port 8099 --slots 8
```

### 3. CLI Flags & Environment Variables

| CLI Flag (`mimo-flash-http` / `start.sh`) | Environment Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `--model` / `--model-dir` | `MODEL_DIR` / `MIMO_FLASH_MODEL_DIR` | `$HOME/models/XiaomiMiMo/MiMo-V2.6-Flash-MOPD` | Path to MiMo-V2.6-Flash-MOPD directory |
| `--model-name` | `MODEL_NAME` / `MIMO_FLASH_MODEL_NAME` | `mimo-v2.6-flash` | Model ID advertised by `/v1/models` |
| `--host` | `HOST` / `MIMO_FLASH_HOST` | `0.0.0.0` | HTTP bind host |
| `--port` | `PORT` / `MIMO_FLASH_PORT` | `8099` | HTTP listen port |
| `--max-ctx` | `MAX_CTX` / `MIMO_FLASH_MAX_CTX` | `32768` | Maximum KV cache length |
| `--slots` | `SLOTS` / `MIMO_FLASH_SLOTS` | `8` | Max concurrent continuous-batching slots (`1..8`) |
| `--no-dflash` | `MIMO_NO_DFLASH` | `0` (`false`) | Disable DFlash speculative decoding (pure AR) |
| `--dflash-quant` | `MIMO_DFLASH_QUANT` | `q4` | DFlash weight format (`q4`, `q4_body`, `q8`, `bf16`) |
| `--dflash-pruner` | `MIMO_DFLASH_PRUNER` | `bayes` | `c1` pruner mode (`bayes`, `tau`, `fixed`) |
| `--dflash-tau` | `MIMO_DFLASH_TAU` | `0.65` | Static tau threshold when `pruner=tau` |
| `--batch-k` | `MIMO_BATCH_K` | `0` | `c2..c8` batch `K` (`0` = Multi-Stream Bayes `R*`) |
| `--batch-max-m` | `MIMO_BATCH_MAX_M` | `24` | Maximum verify batch rows in `c2..c8` (`4..32`) |
| — | `MIMO_SPIN_WAIT_MS` | `5` | `MTLSharedEvent` spin-wait budget in ms (`0..100`) |
| — | `MIMO_PLD` | `0` | Opt-in 6-gram prompt-lookup hybrid for verbatim copy (`0`/`1`) |
| — | `MIMO_USE_PYTHON_SERVER` | `0` | Fallback to legacy Python FastAPI `server.py` (`1`) |

---

## API Usage Examples

### OpenAI `/v1/chat/completions`

```bash
curl http://127.0.0.1:8099/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mimo-v2.6-flash",
    "messages": [{"role": "user", "content": "Explain Apple Silicon unified memory bandwidth in two paragraphs."}],
    "temperature": 0.6,
    "max_tokens": 512,
    "chat_template_kwargs": {"enable_thinking": true}
  }'
```

### Anthropic `/v1/messages`

```bash
curl http://127.0.0.1:8099/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mimo-v2.6-flash",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}]
  }'
```

### Native C++ Parity & Speed Suite

```bash
./build/mimo-test --model "$HOME/models/XiaomiMiMo/MiMo-V2.6-Flash-MOPD" --profile
./build/mimo-test --model "$HOME/models/XiaomiMiMo/MiMo-V2.6-Flash-MOPD" --ab-r3 --max-new 96
```

---

## Acknowledgements & Credits

This project builds on breakthroughs and open-source engineering from the Apple Silicon LLM inference community:

- **Direct-Gather `BM=128 BK=128` Padded `Ws[64×136]` 8-SG Metal 4.1 NAX MoE & Dense Super-Kernels:** Adapted from **[@LazyLocalLLM](https://github.com/LazyLocalLLM/glm53-m5-ultra)** (`opt-v8b`), building on Metal 4.1 NAX cooperative-tensor insights from **[@u1tra_instinct](https://github.com/u1tra_instinct)** (`drowzeys`) and **[@ashxhart](https://github.com/ashxhart)** (`TensorFold`).
- **GPU Batched Top-K / Candidate Filtering for `T > 0` Speculative Sampling:** Inspired by **[oMLX PR #6203](https://github.com/jundot/omlx/pull/6203)** (batched GPU top-K candidate extraction avoiding full-vocabulary host scans during stochastic verification).
- **Model & Drafter Weights:** **[Xiaomi MiMo](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD)** for releasing `MiMo-V2.6-Flash-MOPD` with native MXFP4/FP8 weights and the bundled 5-layer DFlash parallel drafter.
- **Optimization Methodology & Agent Skills:** **[`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill)** (roofline modeling, noise-controlled A/B hill-climbing, JSONL ledgers, live HTTP qualification gates) and **[`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37)** ([Attention Heads](https://www.attentionheads.ai/move-37)).

---

## License

MIT — see [LICENSE](LICENSE).
