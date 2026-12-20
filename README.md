# mimo-flash-metal

Bare-metal **C++20 / Objective-C++ / Metal 4.1 + NAX** single-Mac inference engine and native C++20 HTTP/1.1 + SSE server (`build/mimo-flash-http`) for **[`XiaomiMiMo/MiMo-V2.6-Flash-MOPD`](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD)** (native MXFP4 MoE + FP8 dense weights + bundled 5-layer block-8 DFlash parallel speculative drafter, `159.4 GiB` RSS).

Built and hill-climbed through **Move 37 Rounds 1–7** specifically for a **single 512 GB Apple M5 Ultra Mac Studio** on stock `iogpu.wired_limit_mb=0` with **`0.00 MB` swap growth** and **100% mathematically lossless** execution (`4/4` bit-exact `c1` `AR == DFlash`, `4/4` bit-exact `c4` `M=8` `AR == Batched DFlash`, `0/1,064,960` bad elements on L0 Full & L1 SWA attention diffs, and unbiased Leviathan/Chen `T > 0` speculative sampling).

### Headline Verified Numbers (Single Apple M5 Ultra 512 GB — Move 37 Round 7)

- **NEW `603.97 tok/s` agg-e2e / `737.84 tok/s` sum-dec (`c32 T=0`, `729.66 agg` raw DF!) & `458.11 agg / 545.70 sum` (`c32 T=0.6`)** across **32 concurrent HTTP SSE streams** (**`+72.6%` peak agg / `+72.3%` peak sum vs R6's max `c16`!**) at **`159.42 → 159.44 GiB` RSS (`+0.02 GiB` above cold!)** via **Elastic Lazy `MAX_SLOTS=32` (`90%` working-set auto-cap)** + **`DFLASH_CAP=2048` single-pass `c32` `prefill_batch_cold`** + **Move 37 3-Way Concurrent Wave MoE (`c<=1` GEMV + `2<=c<=16` `nax16_db` + `c>16` `nax64_3tg`, `-8.7%` @ `B=128`, `0.00000` diff!)** + **`8.5 KiB` 3-TG/Core Padded `BK=128` Q4_0 NAX DFlash (`-22% to -50%` @ `B=64..96`)**!
- **`285.24 tok/s` (`file_edit` Edit-Boundary `>=10`-Gram Cooldown-Bypass Escalating `K=15→31→63` PLD, `+41.4%` vs R6 `201.70`, `+74.1%` vs R5, `6.71×` C0!)**, **`172.30 tok/s` (`thinking` mode, `+0.8%`)**, **`115.59 med / 117.66 mean / 142.24 peak tok/s` (`c1 T=0`)**, and **`101.18 mean` (`c1 T=0.6`)**.
- **`350.05 agg / 428.47 sum` (`c16 T=0`, `438.09` raw DF, `med TTFT 238.9 ms` = `-50.2%` / `2.01×` faster TTFT vs R6 `479.8 ms`!)**, **`222.38 agg / 268.40 sum` (`c8 T=0`, `+6.1%` agg / `+5.9%` sum vs R6!)**, **`157.71 agg / 196.36 sum` (`c4 T=0.6`, `+4.3%` sum vs R6)**, and **`161.93 agg / 186.94 sum` (`c4 T=0`, `med TTFT 188.8 ms`)**.
- **`3,213.0 tok/s` (4K, `1.277 s`, `+0.7%` vs R6) / `3,011.4 med · 3,309.6 peak tok/s` (16K, `3,907.8` raw, `+0.6%` med / `+10.4%` peak vs R6)** cold HTTP prefill via **Pipelined FP8 `seg128_r4`** + **Bank-Free `smS[32][132]` `fast::exp2` `BK=128` Full FA**, **`67.9 ms` (4K) / `80.6 ms` (16K)** warm prefix cache TTFT via **Zero-Copy Same-Slot Live Sub-Prefix Reuse (`0.00 ms` Full+SWA DMA)** + **Offset-Mapped LCP Newline-Invariant Prefix Tokenization Cache (`36×` faster 16K warm tok)**, and **`3/3` 16K Needle-in-a-Haystack PASS**.
- **`17.81 s` cold start (`32` lazy slots via 4-thread PSO compilation overlapped with `weights_.load()` + ARM NEON Q4_0/Q8_0 quantization)**, **`159.53 GiB` peak RSS**, **`0.00 MB` swap delta**, **Zero-Xcode Runtime Metal 4.1 parallel compilation fallback (6 shader libraries PASS)**, **Anthropic `/v1/messages` NS+SSE PASS**, **OpenAI `/v1/completions` NS+SSE PASS**, and **clean OpenAI `tool_calls` XML parsing PASS**.

---

## Target Hardware & Setup

| Component | Specification |
| :--- | :--- |
| **Machine** | Single **Apple M5 Ultra Mac Studio (512 GB unified memory)** *(also fits comfortably on 256 GB M3/M5 Ultra)* |
| **GPU** | 80-core Apple Silicon GPU with **Metal 4.1 + NAX** (`120.8 TFLOPS` BF16/FP16 NAX) |
| **Memory Bandwidth** | `990.7 GB/s` unified memory bandwidth |
| **OS & Toolchain** | **macOS 26.2+ / 27+** with **Xcode** (`xcrun metal -std=metal4.1`) or **CLT-only Zero-Xcode runtime Metal 4.1 fallback**, **uv** for isolated Python `.venv` |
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

### Key Architecture & Move 37 Rounds 1 → 7 Breakthroughs

1. **Move 37 R7 — Elastic Lazy `MAX_SLOTS=32` + `DFLASH_CAP=2048` Single-Pass `c32` Prefill + 3-Way Concurrent Wave MoE + `8.5 KiB` 3-TG/Core Padded `BK=128` Q4_0 DFlash (`metal/kernels_r7.metal`):** Doubles concurrent capacity to **32 lazy slots (`90%` working-set auto-cap, `159.42 → 159.44 GiB` RSS @ `c32`!)** with `MAX_VERIFY_B=128` and `DFLASH_CAP=2048` single-pass `prefill_batch_cold` (slashing `c16` median TTFT **`-50.2%`** from `479.8 → 238.9 ms` and prefilling all 32 cold prompts in `~208 ms`!). `mimo_router_bkt_3way_r7` partitions active experts in 1 TG across `B=12..128` into three concurrent buckets in ONE GPU wave with `0.00000` diff (`c <= 1` zero-barrier GEMV + `2 <= c <= 16` `nax16_db` + `c > 16` 4-SG `8.5 KiB` 3-TG/Core `BK=128` `mimo_moe_mxfp4_nax64_{gu,dn}_r7`, `-8.7%` @ `B=128`), paired with bank-free padded Q4_0 NAX DFlash (`gemm_q4_{b16_db,3tg}_r7` & `gemm_q4_gu_{b16_db,3tg}_r7`, `-15% to -50%` faster DFlash across `B=8..96`). Unlocks **`603.97 agg / 737.84 sum` (`c32 T=0`, `729.66` raw DF!)**, **`458.11 agg / 545.70 sum` (`c32 T=0.6`)**, and lifts `c8` **`+6.1%` agg (`209.59 → 222.38`) / `+5.9%` sum (`253.33 → 268.40`)**!
2. **Move 37 R7 — Edit-Boundary `>=10`-Gram Cooldown-Bypass Escalating `K=15→31→63` PLD + Zero-Copy Same-Slot Sub-Prefix Reuse + Offset-Mapped LCP Warm Tokenization + Pipelined FP8 / Bank-Free Full FA + Overlapped 4-Thread PSO & ARM NEON Q4 Quant:** Longest-suffix-match (`6..16`-gram) PLD with `>=10`-gram cooldown bypass and escalating `K=7→15→31→63` (`StreamEvent::toks[64]`) rockets `file_edit` **`+41.4%` (`201.70 → 285.24 tok/s`, `6.71×` C0!)**; Zero-Copy Same-Slot Live Sub-Prefix Reuse (`pick_best_slot`) eliminates Full+SWA KV DMA on warm follow-ups while `tokenizer_helper.py`'s offset-mapped newline-invariant LCP cache speeds 16K warm tokenization **`36×`** (`8.93 → 0.25 ms`, `4K/16K` warm `67.9 / 80.6 ms`); hoisted DRAM prefetch in `gemm_fp8_seg128_r4` + bank-free `smS[32][132]` `fast::exp2` Full FA lift `4K` cold to **`3,213.0 tok/s`** and `16K` cold to **`3,011.4 med / 3,309.6 peak`** (`3,907.8` raw); and 4-thread PSO compilation overlapped with `weights_.load()` + ARM NEON `quantize_bf16_to_q4_0_rows` keep `32`-slot cold start at `17.81 s`.
3. **Move 37 R6 — Two-Regime Count-Split Double-Buffered `BM=16` MXFP4 NAX (`nax16_db`) + Batched Multi-Slot DFlash Observe + SLC-Friendly `PREFILL_CHUNK=4224` + Zero-Xcode Runtime Metal 4.1 Fallback (`metal/kernels_r6.metal`):** Preserves pure `ver_r3` GEMV for `B=2..11` (`4/4` exact `c1` and `4/4` exact `c4 M=8` parity), reads `fc` + 5L `K/V` once across all active slots, runs `4K` in 1 chunk / `16K` in 4 balanced chunks, and compiles all 6 `.metal` libraries in parallel at runtime when `.metallib` is absent.
4. **Move 37 R5 — 2-Barrier `BK=128` Full/Split-KV Attention + Direct-Device Head-Major SWA-128 NAX (`metal/kernels_r5.metal`):** `2.11×` faster direct-device SWA-128 NAX (`12.4 KiB` TG SRAM), `TokGuard` zero-penalty burst coalescing, `NSActivityLatencyCritical` + `taskpolicy -a -t 0 -l 0` + `caffeinate -dims`, and full OpenAI (`/v1/chat/completions`, `/v1/completions`, `tool_calls`) + Anthropic (`/v1/messages` NS+SSE) support.
5. **Move 37 R2–R4 Foundations Preserved:** Native C++20 `mimo-flash-http` with `O(1)` BPE detokenizer (`src/bpe_detok.hpp`), 8-SG Direct-Gather `BM=128 BK=128` Padded `Ws[64×136]` MXFP4 MoE & FP8 Dense NAX, Split-K Verify, GPU `T>0` Candidate Extractor (`oMLX PR #6203` inspired), Exact Softmax Unbiased Martingale/Wald Bayes `c1` Pruner + 2-Branch Speculative Tree, and lazy GPU-resident Exact Prefix Cache.

### Full Before / After Verified Benchmark Table

| Metric | Control 0 (`mlx-vlm 0.8.5`) | Move 37 R5 (`16` slots) | Move 37 R6 (`16` slots) | **Move 37 R7 (`32` lazy slots)** | **R7 Gain vs R6 / C0** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Cold Start (HTTP Ready)** | `16.66 s` | `17.18 s` | `17.76 s` (`16` slots) | **`17.81 s`** (`32` slots, overlapped PSO + NEON) | `2×` slots @ `+0.05 s` |
| **RSS (Cold → Peak) / Swap** | ~162 GiB | `159.41 → 159.43 GiB` / `0` | `159.42 → 159.43 GiB` / `0` | **`159.42 → 159.44 (c32) → 159.53 GiB` / `0.00 MB`** | **`+0.01 GiB` @ `c32` / `0` swap!** |
| **Exact Parity (`c1` / `c4`)** | Reference | `4/4` `c1`, `4/4` `c4` (`M=8`) | `4/4` `c1`, `4/4` `c4` (`M=8`) | **`4/4` `c1`, `4/4` `c4` (`M=8`)** | **100% Lossless** |
| **`c1 T=0.0` (6 prompts, HTTP SSE)** | `42.53 / 42.88` | `115.72 / 113.42 / 141.57` | `115.78 / 118.39 / 142.43` | **`115.59 med / 117.66 mean / 142.24 pk`** | **`2.72×–3.32×` C0** |
| **`c1 T=0.6` (mean, HTTP SSE)** | — | `101.40 tok/s` | `102.83 tok/s` | **`101.18 tok/s`** | Exact Leviathan/Chen |
| **`c1` Thinking / `file_edit` PLD** | — | `177.72` / `163.87 tok/s` | `170.94` / `201.70 tok/s` | **`172.30` / `285.24 tok/s`** | **`+41.4%` PLD (`6.71×` C0) / `+0.8%` Think!** |
| **`c4 T=0.0` (agg-e2e / sum-dec)** | `103.22 / 108.66` | `163.13 / 195.65` (`193.2 ms`) | `166.32 / 190.06` (`192.1 ms`) | **`161.93 / 186.94`** (**`TTFT 188.8 ms`**) | **`-3.3 ms` TTFT / `1.57×` C0** |
| **`c4 T=0.6` (agg-e2e / sum-dec)** | — | `149.38 / 186.95` (`194.1 ms`) | `157.70 / 188.33` (`191.8 ms`) | **`157.71 / 196.36`** (**`TTFT 189.6 ms`**) | **`+4.3%` sum vs R6!** |
| **`c8 T=0.0` (agg-e2e / sum-dec)** | — | `209.97 / 245.67` (`330.6 ms`) | `209.59 / 253.33` (`235.4 ms`) | **`222.38 / 268.40`** (`TTFT 236.9 ms`) | **`+6.1%` agg / `+5.9%` sum vs R6!** |
| **`c16 T=0.0` (agg-e2e / sum-dec)** | — | `295.33 / 313.33` (`353.6` raw) | `350.02 / 428.34` (`TTFT 479.8 ms`) | **`350.05 / 428.47`** (**`TTFT 238.9 ms`**, `438.1` raw) | **`-50.2%` (`2.01×` faster) TTFT vs R6!** |
| **`c32 T=0.0` (agg-e2e / sum-dec)** | — | N/A (`16` slots max) | N/A (`16` slots max) | **`603.97 / 737.84`** (**`729.66` raw DF**, `546.6 ms`) | **NEW! `+72.6%` peak agg vs R6 `c16` (`14.2×` C0)!** |
| **`c32 T=0.6` (agg-e2e / sum-dec)** | — | N/A (`16` slots max) | N/A (`16` slots max) | **`458.11 / 545.70`** (`TTFT 587.6 ms`) | **NEW! Exact `T=0.6` @ `c32`!** |
| **`4K` Cold Prefill (HTTP)** | `1,668.6` (6K) | `3,114.7 tok/s` (`1.317 s`) | `3,189.8 tok/s` (`1.286 s`) | **`3,213.0 tok/s`** (`1.277 s`) | **`+0.7%` vs R6 / `1.93×` C0** |
| **`4K` Warm Prefix Cache TTFT** | `3,364 ms` (6K) | `69.6 ms` | `69.3 ms` | **`67.9 ms`** (`4,079/4,094` cached) | **`-2.0%` vs R6 / `49.5×` C0** |
| **`16K` Cold Prefill (HTTP)** | `1,524.8` (24K) | `2,989.2 tok/s` (`5.482 s`) | `2,992.5 med · 2,997.2 pk` | **`3,011.4 med · 3,309.6 pk`** (`3,907.8` raw) | **`+0.6%` med / `+10.4%` pk vs R6 / `1.97×` C0** |
| **`16K` Warm Prefix Cache TTFT** | — | `80.5 ms` | `82.0 ms` | **`80.6 ms`** (`16,364/16,380` cached) | **`-1.7%` vs R6 (`67.5×` vs cold)** |
| **`16K` Needle / API Protocol Gates** | — | `3/3` · Anth · `/v1/completions` · `tools` | `3/3` · Anth · `/v1/completions` · `tools` | **`3/3` Needle · Anth · `/v1/completions` · `tool_calls` · Zero-Xcode RT Metal 4.1** | **100% Verified (`ALL_PASS`)** |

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
./start.sh start --model "$HOME/models/XiaomiMiMo/MiMo-V2.6-Flash-MOPD" --port 8099 --max-ctx 32768 --slots 32
./build/mimo-flash-http --model "$HOME/models/XiaomiMiMo/MiMo-V2.6-Flash-MOPD" --host 0.0.0.0 --port 8099 --slots 32
```

### 3. CLI Flags & Environment Variables

| CLI Flag (`mimo-flash-http` / `start.sh`) | Environment Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `--model` / `--model-dir` | `MODEL_DIR` / `MIMO_FLASH_MODEL_DIR` | `$HOME/models/XiaomiMiMo/MiMo-V2.6-Flash-MOPD` | Path to MiMo-V2.6-Flash-MOPD directory |
| `--model-name` | `MODEL_NAME` / `MIMO_FLASH_MODEL_NAME` | `mimo-v2.6-flash` | Model ID advertised by `/v1/models` |
| `--host` | `HOST` / `MIMO_FLASH_HOST` | `0.0.0.0` | HTTP bind host |
| `--port` | `PORT` / `MIMO_FLASH_PORT` | `8099` | HTTP listen port |
| `--max-ctx` | `MAX_CTX` / `MIMO_FLASH_MAX_CTX` | `32768` | Maximum KV cache length |
| `--slots` | `SLOTS` / `MIMO_FLASH_SLOTS` | `32` | Max concurrent continuous-batching slots (`1..32`, lazy `kv_arena_` with `90%` working-set auto-cap) |
| `--no-dflash` | `MIMO_NO_DFLASH` | `0` (`false`) | Disable DFlash speculative decoding (pure AR) |
| `--dflash-quant` | `MIMO_DFLASH_QUANT` | `q4` | DFlash weight format (`q4`, `q4_body`, `q8`, `bf16`) |
| `--dflash-pruner` | `MIMO_DFLASH_PRUNER` | `bayes` | `c1` pruner mode (`bayes`, `tau`, `fixed`) |
| `--dflash-tau` | `MIMO_DFLASH_TAU` | `0.65` | Static tau threshold when `pruner=tau` |
| `--batch-k` | `MIMO_BATCH_K` | `0` | `c2..c32` batch `K` (`0` = Multi-Stream Bayes `R*`, `k_cap=3` with 3-Way Concurrent Wave MoE) |
| `--batch-max-m` | `MIMO_BATCH_MAX_M` | auto | Dynamic verify cap (`24` for `c2..c7`, `40` for `c8..c11`, `64` for `c12..c23`, `128` for `c24..c32`) |
| — | `MIMO_MOE_SPLIT_THRESH` | `1` | 3-Way Concurrent Wave MoE threshold for `B=12..128` (`c <= th` GEMV, `th < c <= 16` `nax16_db`, `c > 16` `nax64_3tg`) |
| — | `MIMO_BATCH_DF_INGEST` | `1` | Batched multi-slot DFlash observe reading `fc` + 5L `K/V` once per step |
| — | `MIMO_AR_CROSSOVER` | `99` | Stream count to bypass DFlash to pure batched AR (`99` = keep DFlash active through `c32`) |
| — | `MIMO_SPIN_WAIT_MS` | `5` | `MTLSharedEvent` spin-wait budget in ms (`0..100`) |
| — | `MIMO_PLD` | `1` | Edit-boundary `>=10`-gram cooldown-bypass escalating PLD (`K=7→15→31→63`, `prompt_len >= 128`, greedy-only) |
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
./build/mimo-test --model "$HOME/models/XiaomiMiMo/MiMo-V2.6-Flash-MOPD" --sweep-r6 --max-new 128
./build/mimo-test --model "$HOME/models/XiaomiMiMo/MiMo-V2.6-Flash-MOPD" --bench-r7 --max-new 128
```

---

## Acknowledgements & Credits

This project builds on breakthroughs and open-source engineering from the Apple Silicon LLM inference community:

- **Direct-Gather `BM=128 BK=128` Padded `Ws[64×136]` 8-SG & `8.5 KiB` 3-TG/Core `BK=128` Metal 4.1 NAX Super-Kernels:** Adapted from **[@LazyLocalLLM](https://github.com/LazyLocalLLM/glm53-m5-ultra)** (`opt-v8b`), building on Metal 4.1 NAX cooperative-tensor insights from **[@u1tra_instinct](https://x.com/u1tra_instinct)** ([`drowzeys`](https://github.com/drowzeys)) and **[@ashxhart](https://x.com/ashxhart)** ([`TensorFold`](https://github.com/TensorFold)).
- **Metal Barrier-Wave Elimination:** Informed by **[@VTX_727](https://x.com/VTX_727)** ([barrier-wave analysis](https://x.com/VTX_727/status/2129959061118468563)), motivating our 2-barrier `BK=128` Full/Split-KV attention kernels, 3-Way Concurrent Wave MoE, and fused parallel-SG router+buckets.
- **GPU Batched Top-K / Candidate Filtering for `T > 0` Speculative Sampling:** Inspired by **[oMLX PR #6203](https://github.com/jundot/omlx/pull/6203)** (**[@jundot](https://github.com/jundot)** / **[@bleugreen](https://github.com/bleugreen)**).
- **Prompt Lookup Decoding (PLD) & Lossless Speculative Sampling:** Building on **[Apoorv Saxena (`Prompt-Lookup-Decoding`)](https://github.com/apoorvumang/prompt-lookup-decoding)** for lossless prompt n-gram drafting and **Leviathan et al. / Chen et al.** for exact unbiased stochastic rejection sampling.
- **FlashAttention & Online Softmax:** Building on **Tri Dao** ([`Dao-AILab/flash-attention`](https://github.com/Dao-AILab/flash-attention)).
- **Model & Drafter Weights:** **[Xiaomi MiMo](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD)** for releasing `MiMo-V2.6-Flash-MOPD` with native MXFP4/FP8 weights and the bundled 5-layer DFlash parallel drafter.
- **Optimization Methodology & Agent Skills:** **[`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill)** (roofline modeling, noise-controlled A/B hill-climbing, JSONL ledgers, live HTTP qualification gates) and **[`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37)** ([Attention Heads](https://www.attentionheads.ai/move-37)).

---

## License

MIT — see [LICENSE](LICENSE).
