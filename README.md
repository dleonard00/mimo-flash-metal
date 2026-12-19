# mimo-flash-metal

Bare-metal **C++20 / Objective-C++ / Metal 4.1 + NAX** single-Mac inference engine and native C++20 HTTP/1.1 + SSE server (`build/mimo-flash-http`) for **[`XiaomiMiMo/MiMo-V2.6-Flash-MOPD`](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD)** (native MXFP4 MoE + FP8 dense weights + bundled 5-layer block-8 DFlash parallel speculative drafter, `159.4 GiB` RSS).

Built and hill-climbed through **Move 37 Rounds 1–5** specifically for a **single 512 GB Apple M5 Ultra Mac Studio** on stock `iogpu.wired_limit_mb=0` with **`0.00 MB` swap growth** and **100% mathematically lossless** execution (`4/4` bit-exact `c1` `AR == DFlash`, `4/4` bit-exact `c4` `AR == Batched DFlash`, `0/1,064,960` bad elements on L0 Full & L1 SWA attention diffs, and unbiased Leviathan/Chen `T > 0` speculative sampling).

### Headline Verified Numbers (Single Apple M5 Ultra 512 GB — Move 37 Round 5)

- **`295.33 tok/s` agg-e2e / `313.33 tok/s` sum-dec (`c16 T=0`, `353.60 agg` raw, `med TTFT 356.1 ms`)** across **16 concurrent HTTP SSE streams** (`+53.8%` peak throughput vs R4's max `c8` `192.04`) at **`159.41 → 159.43 GiB` RSS (`+0.02 GiB` peak delta for 2× slots!)** via **Split Lazy `kv_arena_`**, **Multi-Slot `prefill_batch_cold`**, **Zero-Penalty `TokGuard`**, and **Move 37 Concurrent MoE Speculation Crossover** (`B_streams ≥ 12` auto-bypasses DFlash to pure batched AR on the 256-expert coupon-collector curve).
- **`209.97–217.50 tok/s` agg-e2e / `245.67–250.64 tok/s` sum-dec (`c8 T=0`, `+9.3%–13.3%` agg / `+7.1%–9.2%` sum vs R4, `242.50 agg` raw)** and **`163.13 tok/s` agg-e2e (`c4 T=0`, `+3.3%` vs R4, `med TTFT 193.2 ms`)** / **`149.38 tok/s` agg-e2e (`c4 T=0.6`, `+3.1%` vs R4)** via widened `moe_nax_b = 32` fused router+buckets (`-188` barriers/step across `B = 9..31`).
- **`3,114.7 tok/s` (4K, `1.317 s`, `+3.4%` vs R4, `3,272 tok/s` raw) / `2,989.2 tok/s` (16K, `5.482 s`, `+6.8%` / `-378 ms` vs R4, `3,050 tok/s` raw)** cold HTTP prefill, **`69.6 ms` (4K, `-3.3%`) / `80.5 ms` (16K, `-6.3%`)** warm prefix cache TTFT (`68.1×` faster than cold), **`3/3` 16K Needle-in-a-Haystack PASS** via **2-Barrier `BK=128` Full/Split-KV NAX** (`-35.5%` @ 12K) and **Direct-Device Head-Major SWA-128 NAX** (`2.11×` faster).
- **`115.72 tok/s` median / `141.57 tok/s` peak (`c1 T=0`, `AR` raw `+6.0%` at `53.35 tok/s`)**, **`177.72 tok/s` (`thinking` mode)**, and **`163.87 tok/s` (`file_edit` Prompt-8Gram PLD, cooldown-guarded & greedy-only)**.
- **`17.18 s` cold start**, **`159.43 GiB` peak RSS (`c16`!)**, **`0.00 MB` swap delta**, **Anthropic `/v1/messages` NS+SSE PASS**, **OpenAI `/v1/completions` NS+SSE PASS**, and **clean OpenAI `tool_calls` XML parsing PASS**.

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

### Key Architecture & Move 37 Rounds 1 → 5 Breakthroughs

1. **Move 37 R5 — 2-Barrier `BK=128` Full/Split-KV Attention + Direct-Device Head-Major SWA-128 NAX (`metal/kernels_r5.metal`):** Doubles key tile width to `BK=128` (`-35.5%` Full Attention @ 12K, `-116 ms/4K chunk`) and switches SWA KV cache to head-major `[slot, kvh, cpos, dim]` for a zero-`smQ/smK/smV` Direct-Device SWA-128 NAX kernel (`2.11×` faster, `-27 ms/4K chunk`, `12.4 KB` TG memory). Pushes live HTTP cold prefill to **`3,114.7 tok/s` (4K)** and **`2,989.2 tok/s` (16K, `+6.8%` / `-378 ms` vs R4)**, and warm prefix TTFT down to **`69.6 ms` (4K)** and **`80.5 ms` (16K, `-6.3%`)**.
2. **Move 37 R5 — `MAX_SLOTS=16` Split Lazy `kv_arena_` + Multi-Slot `prefill_batch_cold` + Zero-Penalty `TokGuard` + Concurrent MoE Speculation Crossover:** Splits the `23.75 GiB` 16-slot KV cache into a zero-first-touch lazy `kv_arena_` (`+0.02 GiB` peak RSS at `c16` vs R4's 8 slots!), batches simultaneous cold prompts into ONE 48-layer weight pass via `prefill_batch_cold` + `gather_rows_bf16` (cutting `c4` cold prefill `-47.5%` from `224.5 → 117.8 ms` and `c16` cold prefill to `155 ms`), widens `mimo_router_topk_and_buckets` + `moe_nax_b = 32` (`-188` barriers/step across `B = 9..31`), and automatically bypasses DFlash to pure batched AR at `B_streams ≥ 12` where the 256-expert top-8 coupon-collector curve crosses below AR — delivering **`217.5 agg / 250.6 sum` at `c8`** and **`295.3 agg / 313.3 sum` (`353.6` raw) at `c16`**!
3. **Move 37 R5 — Prompt-Only 8-Gram PLD + Cold-Spike-Proof Bayes Calibration + `NSActivityLatencyCritical` + Full OpenAI/Anthropic API Surface:** Adds prompt-only 8-gram lookup (`MIMO_PLD=1`, `prompt_len ≥ 128`, `acc < 4 → cooldown=6`) achieving **`163.87 tok/s`** on `file_edit`, guards EMA latency updates against `>1.85×` OS/thermal spikes, locks P-core QoS with `NSActivityLatencyCritical` + `caffeinate -dims` (`c1` raw AR `+6.0%` to `53.35 tok/s`), and adds native **`/v1/completions` (NS+SSE)** + clean OpenAI **`tool_calls`** XML parsing.
4. **Move 37 R4 — Native C++20 `mimo-flash-http` + 8-SG Direct-Gather `BM=128 BK=128` Padded `Ws[64×136]` MXFP4 MoE & FP8 Dense NAX + Split-K Verify + GPU `T>0` Candidate Extractor:** Zero-Python hot loop with `O(1)` native BPE detokenizer (`src/bpe_detok.hpp`), lifetime-disjoint **Pool A aliasing (`384 MiB`)**, narrow `BN=32` Split-K FP8/BF16 verify (`B = 9..32`), and chunk-local GPU top-K candidate extraction (`oMLX PR #6203` inspired).
5. **Move 37 R2–R3 Foundations Preserved:** Zero-LUT split-nibble `half4` Q4_0 2-row DFlash (`2.45 ms`), Exact Softmax Unbiased Martingale/Wald Bayes `c1` Pruner + 2-Branch Speculative Tree, Multi-Stream Marginal-Cost `R*` Pruner, and lazy GPU-resident Exact Prefix Cache (`Full KV + 256-token SWA + 1024-token DFlash KV`).

### Full Before / After Verified Benchmark Table

| Metric | Control 0 (`mlx-vlm 0.8.5`) | Move 37 R3 | Move 37 R4 (`8` slots) | **Move 37 R5 (`16` slots)** | **R5 Gain vs R4 / C0** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Cold Start (HTTP Ready)** | `16.66 s` | `17.00 s` | `16.83 s` | **`17.18 s`** (`16` slots) | Parallel tok boot |
| **RSS (Cold → Peak) / Swap** | ~162 GiB | `159.61 GiB` / `0` | `159.44 GiB` / `0` | **`159.41 → 159.43 GiB` / `0.00 MB`** | **`2×` slots, `+0.02 GiB` peak!** |
| **Exact Parity (`c1` / `c4`)** | Reference | `4/4` `c1`, `4/4` `c4` | `4/4` `c1`, `4/4` `c4` | **`4/4` `c1`, `4/4` `c4` (`M=8`)** | **100% Lossless** |
| **`c1 T=0.0` (6 prompts, HTTP SSE)** | `42.53 / 42.88` | `119.01 / 148.01` | `118.34 / 148.07` | **`115.72 med / 141.57 peak`** (`AR +6.0%`) | **`2.72×–3.30×` vs C0** |
| **`c1` Thinking / `file_edit` PLD** | — | `165.58` / — | `177.89` / — | **`177.72` / `163.87 tok/s`** | **NEW Prompt-8Gram PLD!** |
| **`c4 T=0.0` (agg-e2e / sum-dec)** | `103.22 / 108.66` | `146.66 / 177.56` | `157.96 / 199.17` | **`163.13 / 195.65`** (`TTFT 193.2 ms`) | **`+3.3%` agg vs R4 / `1.58×` C0** |
| **`c4 T=0.6` (agg-e2e / sum-dec)** | — | `148.03 / 183.98` | `144.89 / 195.30` | **`149.38–150.96 / 186.95–189.73`** | **`+3.1%–4.2%` agg vs R4** |
| **`c8 T=0.0` (agg-e2e / sum-dec)** | — | — | `192.04 / 229.43` | **`209.97–217.50 / 245.67–250.64`** (`242.5` raw) | **`+9.3%–13.3%` agg / `+9.2%` sum!** |
| **`c16 T=0.0` (agg-e2e / sum-dec)** | — | — | N/A (`8` slots max) | **`295.33 / 313.33`** (`353.6` raw, `TTFT 356 ms`) | **`+53.8%` peak vs R4 max `c8`!** |
| **`4K` Cold Prefill (HTTP)** | `1,668.6` (6K) | `2,277.5 tok/s` | `3,011.8 tok/s` (`1.36 s`) | **`3,114.7 tok/s`** (`1.317 s`, `3,272` raw) | **`+3.4%` vs R4 / `1.87×` C0** |
| **`4K` Warm Prefix Cache TTFT** | `3,364 ms` (6K) | `94.9 ms` | `72.0 ms` | **`69.6 ms`** (`4,079/4,094` cached) | **`-3.3%` vs R4 / `48.3×` C0** |
| **`16K` Cold Prefill (HTTP)** | `1,524.8` (24K) | `2,176.1 tok/s` | `2,798.6 tok/s` (`5.86 s`) | **`2,989.2 tok/s`** (`5.482 s`, `3,050` raw) | **`+6.8%` (`-378 ms`) vs R4 / `1.96×` C0** |
| **`16K` Warm Prefix Cache TTFT** | — | `91.4 ms` | `85.9 ms` | **`80.5 ms`** (`16,364/16,380` cached) | **`-6.3%` vs R4 / `68.1×` vs cold** |
| **`16K` Needle / API Protocol Gates** | — | `3/3` / Anth | `3/3` / Anth | **`3/3` Needle · Anth · `/v1/completions` · `tool_calls`** | **100% Verified (`ALL_PASS`)** |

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
./start.sh start --model "$HOME/models/XiaomiMiMo/MiMo-V2.6-Flash-MOPD" --port 8099 --max-ctx 32768 --slots 16
./build/mimo-flash-http --model "$HOME/models/XiaomiMiMo/MiMo-V2.6-Flash-MOPD" --host 0.0.0.0 --port 8099 --slots 16
```

### 3. CLI Flags & Environment Variables

| CLI Flag (`mimo-flash-http` / `start.sh`) | Environment Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `--model` / `--model-dir` | `MODEL_DIR` / `MIMO_FLASH_MODEL_DIR` | `$HOME/models/XiaomiMiMo/MiMo-V2.6-Flash-MOPD` | Path to MiMo-V2.6-Flash-MOPD directory |
| `--model-name` | `MODEL_NAME` / `MIMO_FLASH_MODEL_NAME` | `mimo-v2.6-flash` | Model ID advertised by `/v1/models` |
| `--host` | `HOST` / `MIMO_FLASH_HOST` | `0.0.0.0` | HTTP bind host |
| `--port` | `PORT` / `MIMO_FLASH_PORT` | `8099` | HTTP listen port |
| `--max-ctx` | `MAX_CTX` / `MIMO_FLASH_MAX_CTX` | `32768` | Maximum KV cache length |
| `--slots` | `SLOTS` / `MIMO_FLASH_SLOTS` | `16` | Max concurrent continuous-batching slots (`1..16`, lazy `kv_arena_`) |
| `--no-dflash` | `MIMO_NO_DFLASH` | `0` (`false`) | Disable DFlash speculative decoding (pure AR) |
| `--dflash-quant` | `MIMO_DFLASH_QUANT` | `q4` | DFlash weight format (`q4`, `q4_body`, `q8`, `bf16`) |
| `--dflash-pruner` | `MIMO_DFLASH_PRUNER` | `bayes` | `c1` pruner mode (`bayes`, `tau`, `fixed`) |
| `--dflash-tau` | `MIMO_DFLASH_TAU` | `0.65` | Static tau threshold when `pruner=tau` |
| `--batch-k` | `MIMO_BATCH_K` | `0` | `c2..c11` batch `K` (`0` = Multi-Stream Bayes `R*`; `c12..c16` auto-AR crossover) |
| `--batch-max-m` | `MIMO_BATCH_MAX_M` | auto | Dynamic verify cap (`24` for `c2..c7`, `31` for `c8..c11`; override `4..64`) |
| — | `MIMO_SPIN_WAIT_MS` | `5` | `MTLSharedEvent` spin-wait budget in ms (`0..100`) |
| — | `MIMO_PLD` | `1` | Prompt-only 8-gram lookup hybrid (`prompt_len >= 128`, cooldown-guarded, greedy-only) |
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
./build/mimo-test --model "$HOME/models/XiaomiMiMo/MiMo-V2.6-Flash-MOPD" --sweep-r5 --max-new 128
```

---

## Acknowledgements & Credits

This project builds on breakthroughs and open-source engineering from the Apple Silicon LLM inference community:

- **Direct-Gather `BM=128 BK=128` Padded `Ws[64×136]` 8-SG Metal 4.1 NAX MoE & Dense Super-Kernels:** Adapted from **[@LazyLocalLLM](https://github.com/LazyLocalLLM/glm53-m5-ultra)** (`opt-v8b`), building on Metal 4.1 NAX cooperative-tensor insights from **[@u1tra_instinct](https://x.com/u1tra_instinct)** ([`drowzeys`](https://github.com/drowzeys)) and **[@ashxhart](https://x.com/ashxhart)** ([`TensorFold`](https://github.com/TensorFold)).
- **Metal Barrier-Wave Elimination:** Informed by **[@VTX_727](https://x.com/VTX_727)** ([barrier-wave analysis](https://x.com/VTX_727/status/2129959061118468563)), motivating our 2-barrier `BK=128` Full/Split-KV attention kernels and widened `moe_nax_b=32` fused parallel-SG router+buckets (`-188` barriers/step across `B = 9..31`).
- **GPU Batched Top-K / Candidate Filtering for `T > 0` Speculative Sampling:** Inspired by **[oMLX PR #6203](https://github.com/jundot/omlx/pull/6203)** (batched GPU top-K candidate extraction avoiding full-vocabulary host scans during stochastic verification).
- **Model & Drafter Weights:** **[Xiaomi MiMo](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD)** for releasing `MiMo-V2.6-Flash-MOPD` with native MXFP4/FP8 weights and the bundled 5-layer DFlash parallel drafter.
- **Optimization Methodology & Agent Skills:** **[`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill)** (roofline modeling, noise-controlled A/B hill-climbing, JSONL ledgers, live HTTP qualification gates) and **[`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37)** ([Attention Heads](https://www.attentionheads.ai/move-37)).

---

## License

MIT — see [LICENSE](LICENSE).
