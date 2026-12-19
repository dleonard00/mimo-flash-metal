# mimo-flash-metal

Bare-metal **C++20 / Objective-C++ / Metal 4.1 + NAX** single-Mac inference engine and native C++20 HTTP/1.1 + SSE server (`build/mimo-flash-http`) for **[`XiaomiMiMo/MiMo-V2.6-Flash-MOPD`](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD)** (native MXFP4 MoE + FP8 dense weights + bundled 5-layer block-8 DFlash parallel speculative drafter, `159.4 GiB` RSS).

Built and hill-climbed through **Move 37 Rounds 1–6** specifically for a **single 512 GB Apple M5 Ultra Mac Studio** on stock `iogpu.wired_limit_mb=0` with **`0.00 MB` swap growth** and **100% mathematically lossless** execution (`4/4` bit-exact `c1` `AR == DFlash`, `4/4` bit-exact `c4` `AR == Batched DFlash`, `0/1,064,960` bad elements on L0 Full & L1 SWA attention diffs, and unbiased Leviathan/Chen `T > 0` speculative sampling).

### Headline Verified Numbers (Single Apple M5 Ultra 512 GB — Move 37 Round 6)

- **`350.02 tok/s` agg-e2e / `428.34 tok/s` sum-dec (`c16 T=0`, `422.82 agg` raw)** across **16 concurrent HTTP SSE streams** (**`+18.5%` agg / `+36.7%` sum vs R5**, **`+82.3%` peak throughput vs R4's max `c8`!**) at **`159.42 → 159.43 GiB` RSS (`+0.00 GiB` vs R5!)** via **Move 37 Count-Split Double-Buffered `BM=16` MXFP4 NAX (`nax16_db`)** + **`BM=64` Double-Buffered Q4/Q8 DFlash NAX** + **Batched Multi-Slot DFlash Observe**, reversing the `c16` speculation crossover so batched DFlash crushes pure AR (`422.8` vs `369.3` raw)!
- **`201.70 tok/s` (`file_edit` Escalating 8-Gram PLD `B=8 → B=16`, `+23.1%` vs R5 `163.87`)**, **`115.78 med / 118.39 mean (+4.4%) / 142.43 peak tok/s` (`c1 T=0`, 5/6 prompts faster than R5)**, **`102.83 mean` (`c1 T=0.6`, `+1.4%`)**, and **`170.94 tok/s` (`thinking` mode)**.
- **`166.32 agg / 190.06 sum` (`c4 T=0`, `+2.0%` agg)**, **`157.70 agg / 188.33 sum` (`c4 T=0.6`, `+5.6%` agg)**, and **`209.59 agg / 253.33 sum` (`c8 T=0`, `+3.1%` sum, `med TTFT 235.4 ms` = `-28.8%` faster TTFT vs R5 `330.6 ms`!)**.
- **`3,189.8 tok/s` (4K, `1.286 s`, `+2.4%` / `-31.0 ms` vs R5, `3,274` raw) / `2,992.5 med · 2,997.2 peak tok/s` (16K, `5.468–5.480 s`, `3,068` raw)** cold HTTP prefill, **`69.3 ms` (4K) / `82.0 ms` (16K)** warm prefix cache TTFT via **SLC-Friendly `PREFILL_CHUNK=4224` Balanced Chunking** (4K in 1 single chunk, 16K in 4 balanced chunks) + **Zero-Split Inline Prefix Restore**, **`3/3` 16K Needle-in-a-Haystack PASS**.
- **`17.76 s` cold start**, **`159.43 GiB` peak RSS (`c16`!)**, **`0.00 MB` swap delta**, **Zero-Xcode Runtime Metal 4.1 parallel compilation fallback** (works on CLT-only Macs without `.metallib`), **Anthropic `/v1/messages` NS+SSE PASS**, **OpenAI `/v1/completions` NS+SSE PASS**, and **clean OpenAI `tool_calls` XML parsing PASS**.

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

### Key Architecture & Move 37 Rounds 1 → 6 Breakthroughs

1. **Move 37 R6 — Two-Regime Count-Split Double-Buffered `BM=16` MXFP4 NAX (`nax16_db`) + `BM=64` Q4/Q8 DFlash Head + Batched Multi-Slot DFlash Observe (`metal/kernels_r6.metal`):** For `B = 16..127`, `mimo_router_bkt_split_r6` partitions active experts in 1 TG so `c <= 1` experts run on zero-barrier GEMV while `c >= 2` experts run concurrently in the same GPU wave on double-buffered 2-SG `BM=16 BK=64` MXFP4 NAX (`mimo_moe_mxfp4_nax16_db_{gu,dn}` — zero gather, zero `silu_pair`, writing directly to unsorted `mid`/`exp_out`), while `B = 2..15` stays pure `ver_r3` GEMV (preserving `4/4` bit-exact `c1` and `c4 M=8` parity). Paired with `BM=64` Q4/Q8 NAX reading the 78 MB Q4 `lm_head` & 5L DFlash weights strictly ONCE across `B = 17..64` and `encode_dflash_ingest_batch_r6` reading `fc` + 5L `K/V` once across all active slots, **batched DFlash (`M<=64, k_cap=3`) reverses the `c16` speculation crossover** — jumping from R5's **`295.33 / 313.33` HTTP (`353.6` raw)** to **`350.02 agg / 428.34 sum` HTTP (`+18.5%` agg / `+36.7%` sum, `422.82 agg` raw)** and slashing `c8` median TTFT `-28.8%` (`330.6 → 235.4 ms`)!
2. **Move 37 R6 — Escalating 8-Gram PLD (`B=8 → B=16`) + SLC-Friendly `PREFILL_CHUNK=4224` Balanced Chunking + Zero-Split Inline Prefix Restore + Zero-Xcode Runtime Metal 4.1 Fallback:** Tracks consecutive PLD hits (`pld_streak_`) to escalate verbatim repeat drafts from `7` to `15` tokens (`tot_B = 16`, verified by `nax16_db`), driving `file_edit` **`+23.1%` (`163.87 → 201.70 tok/s`)** and lifting `c1 T=0` mean **`+4.4%` (`113.42 → 118.39 tok/s`)**; sizes `PREFILL_CHUNK=4224` (`Pool A = 400 MiB`, `SWA_RING=8192`) to stay 100% SLC-resident while running `4K` in **1 single chunk (`3,189.8 tok/s`, `-31 ms`)** and `16K` in **4 balanced chunks (`2,992.5–2,997.2 tok/s`)**; folds prefix KV DMA directly into the first `forward_single_slot` command buffer (`mm_enc_blit_barrier`); and adds `dispatch_apply` parallel runtime Metal 4.1 source compilation when `.metallib` is absent.
3. **Move 37 R5 — 2-Barrier `BK=128` Full/Split-KV Attention + Direct-Device Head-Major SWA-128 NAX (`metal/kernels_r5.metal`):** Doubles key tile width to `BK=128` (`-35.5%` Full Attention @ 12K, `-116 ms/4K chunk`) and switches SWA KV cache to head-major `[slot, kvh, cpos, dim]` for a zero-`smQ/smK/smV` Direct-Device SWA-128 NAX kernel (`2.11×` faster, `12.4 KB` TG memory).
4. **Move 37 R5 — `MAX_SLOTS=16` Split Lazy `kv_arena_` + Multi-Slot `prefill_batch_cold` + Zero-Penalty `TokGuard` + Full OpenAI/Anthropic API Surface:** Zero-first-touch lazy `kv_arena_` (`159.43 GiB` peak RSS across 16 active slots), single-pass multi-slot cold prefill (`c4` cold prefill `110.6 ms`, `c16` `154 ms`), cold-spike-proof Bayes calibration, `NSActivityLatencyCritical` + `caffeinate -dims`, and native `/v1/completions` (NS+SSE) + OpenAI `tool_calls` XML parsing.
5. **Move 37 R2–R4 Foundations Preserved:** Native C++20 `mimo-flash-http` with `O(1)` BPE detokenizer (`src/bpe_detok.hpp`), 8-SG Direct-Gather `BM=128 BK=128` Padded `Ws[64×136]` MXFP4 MoE & FP8 Dense NAX, Split-K Verify, GPU `T>0` Candidate Extractor (`oMLX PR #6203` inspired), Exact Softmax Unbiased Martingale/Wald Bayes `c1` Pruner + 2-Branch Speculative Tree, and lazy GPU-resident Exact Prefix Cache.

### Full Before / After Verified Benchmark Table

| Metric | Control 0 (`mlx-vlm 0.8.5`) | Move 37 R4 (`8` slots) | Move 37 R5 (`16` slots) | **Move 37 R6 (`16` slots)** | **R6 Gain vs R5 / C0** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Cold Start (HTTP Ready)** | `16.66 s` | `16.83 s` | `17.18 s` | **`17.76 s`** (`16` slots) | Parallel tok boot |
| **RSS (Cold → Peak) / Swap** | ~162 GiB | `159.44 GiB` / `0` | `159.41 → 159.43 GiB` / `0` | **`159.42 → 159.43 GiB` / `0.00 MB`** | **`+0.00 GiB` peak / `0` swap!** |
| **Exact Parity (`c1` / `c4`)** | Reference | `4/4` `c1`, `4/4` `c4` | `4/4` `c1`, `4/4` `c4` (`M=8`) | **`4/4` `c1`, `4/4` `c4` (`M=8`)** | **100% Lossless** |
| **`c1 T=0.0` (6 prompts, HTTP SSE)** | `42.53 / 42.88` | `118.34 / 148.07` | `115.72 med / 113.42 mean / 141.57 pk` | **`115.78 med / 118.39 mean / 142.43 pk`** | **`+4.4%` mean vs R5 / `2.72×–3.32×` C0** |
| **`c1 T=0.6` (mean, HTTP SSE)** | — | — | `101.40 tok/s` | **`102.83 tok/s`** | **`+1.4%` vs R5** |
| **`c1` Thinking / `file_edit` PLD** | — | `177.89` / — | `177.72` / `163.87 tok/s` | **`170.94` / `201.70 tok/s`** | **`+23.1%` Escalating PLD `B=8→16`!** |
| **`c4 T=0.0` (agg-e2e / sum-dec)** | `103.22 / 108.66` | `157.96 / 199.17` | `163.13 / 195.65` (`TTFT 193.2 ms`) | **`166.32 / 190.06`** (`TTFT 192.1 ms`) | **`+2.0%` agg vs R5 / `1.61×` C0** |
| **`c4 T=0.6` (agg-e2e / sum-dec)** | — | `144.89 / 195.30` | `149.38 / 186.95` (`TTFT 194.1 ms`) | **`157.70 / 188.33`** (`TTFT 191.8 ms`) | **`+5.6%` agg vs R5!** |
| **`c8 T=0.0` (agg-e2e / sum-dec)** | — | `192.04 / 229.43` | `209.97 / 245.67` (`TTFT 330.6 ms`) | **`209.59 / 253.33`** (**`TTFT 235.4 ms`**) | **`+3.1%` sum / `-28.8%` TTFT vs R5!** |
| **`c16 T=0.0` (agg-e2e / sum-dec)** | — | N/A (`8` slots max) | `295.33 / 313.33` (`353.6` raw AR) | **`350.02 / 428.34`** (**`422.82` raw DF!**) | **`+18.5%` agg / `+36.7%` sum vs R5!** |
| **`4K` Cold Prefill (HTTP)** | `1,668.6` (6K) | `3,011.8 tok/s` | `3,114.7 tok/s` (`1.317 s`) | **`3,189.8 tok/s`** (`1.286 s`, `3,274` raw) | **`+2.4%` (`-31 ms`) vs R5 / `1.91×` C0** |
| **`4K` Warm Prefix Cache TTFT** | `3,364 ms` (6K) | `72.0 ms` | `69.6 ms` | **`69.3 ms`** (`4,079/4,094` cached) | **`-0.4%` vs R5 / `48.5×` C0** |
| **`16K` Cold Prefill (HTTP)** | `1,524.8` (24K) | `2,798.6 tok/s` | `2,989.2 tok/s` (`5.482 s`) | **`2,992.5 med · 2,997.2 pk`** (`3,068` raw) | **`+0.3%` (`-32 ms` raw) vs R5 / `1.96×` C0** |
| **`16K` Warm Prefix Cache TTFT** | — | `85.9 ms` | `80.5 ms` | **`82.0 ms`** (`16,364/16,380` cached) | **`66.8×` vs cold (`3/3` Needle PASS)** |
| **`16K` Needle / API Protocol Gates** | — | `3/3` / Anth | `3/3` · Anth · `/v1/completions` · `tools` | **`3/3` Needle · Anth · `/v1/completions` · `tool_calls`** | **100% Verified (`ALL_PASS`)** |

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
| `--batch-k` | `MIMO_BATCH_K` | `0` | `c2..c16` batch `K` (`0` = Two-Regime Multi-Stream Bayes `R*`, `k_cap=3` with `nax16_db`) |
| `--batch-max-m` | `MIMO_BATCH_MAX_M` | auto | Dynamic verify cap (`24` for `c2..c7`, `40` for `c8..c11`, `64` for `c12..c16`; override `4..64`) |
| — | `MIMO_MOE_SPLIT_THRESH` | `1` | Count-Split `nax16_db` threshold for `B=16..127` (`c <= th` GEMV, `c > th` `nax16_db`; `999` = R5 GEMV) |
| — | `MIMO_BATCH_DF_INGEST` | `1` | Batched multi-slot DFlash observe reading `fc` + 5L `K/V` once per step |
| — | `MIMO_AR_CROSSOVER` | `99` | Stream count to bypass DFlash to pure batched AR (`99` = keep DFlash active through `c16`) |
| — | `MIMO_SPIN_WAIT_MS` | `5` | `MTLSharedEvent` spin-wait budget in ms (`0..100`) |
| — | `MIMO_PLD` | `1` | Escalating prompt-only 8-gram lookup hybrid (`B=8 → B=16`, `prompt_len >= 128`, cooldown-guarded, greedy-only) |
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
