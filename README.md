# mimo-flash-metal

Bare-metal **C++20 / Objective-C++ / Metal 4.1 + NAX** single-Mac inference engine and native C++20 HTTP/1.1 + SSE server (`build/mimo-flash-http`) for **[`XiaomiMiMo/MiMo-V2.6-Flash-MOPD`](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD)** (native MXFP4 MoE + FP8 dense weights + bundled 5-layer block-8 DFlash parallel speculative drafter, `159.4 GiB` RSS).

Built and hill-climbed through **Move 37 Rounds 1–8** specifically for a **single 512 GB Apple M5 Ultra Mac Studio** on stock `iogpu.wired_limit_mb=0` with **`0.00 MB` swap growth** and **100% mathematically lossless** execution (`4/4` bit-exact `c1` `AR == DFlash`, `4/4` bit-exact `c4` `M=8` `AR == Batched DFlash`, `0.0000` logit diff on `4K`/`16K` prefill, `0/1,064,960` bad elements on L0 Full & L1 SWA attention diffs, and unbiased Leviathan/Chen `T > 0` speculative sampling).

### Headline Verified Numbers (Single Apple M5 Ultra 512 GB — Move 37 Round 8)

- **NEW `977.82 tok/s` agg-e2e / `1,187.68 tok/s` sum-dec (`c64 T=0`, `1,206.92 agg` raw DF!) & `650.40 agg / 765.31 sum` (`c64 T=0.6`)** across **64 concurrent HTTP SSE streams** (**`+61.9%` peak agg / `+61.0%` peak sum vs R7's max `c32`, `23.0×` C0!**) at **`159.42 → 159.48 GiB` RSS (`159.53 GiB` peak = identical to R7's 32 slots, `-20 MiB` scratch arena!)** via **Zero-RSS Pool-A & `s_df_logits_` Aliasing (`MAX_SLOTS=64`, `MAX_VERIFY_B=256`, `DFLASH_CAP=4096`)** + **Move 37 8×/16× Shared-KV GQA-Grouped Decode/Verify SDPA (`mimo_gqa_decode_grouped_r8`, `5 KiB` TG, `0` merge barrier, `+6.0%..+7.4%` on `c64`!)** + **Parallel 2-Level SIMD-Prefix-Sum Bucket Builders (`mimo_bkt_3way_par_r8` & `moe_bkt128_par_r8`, `0.0000` diff, `+2.9%` on `c64`!)** + **`M=192` `c64` sweet-spot calibration**!
- **`625.89 agg / 778.71 sum` (`c32 T=0`, `+3.6%` agg / `+5.5%` sum vs R7, `766.60` raw DF = `+5.2%`!)**, **`366.69 agg / 446.38 sum` (`c16 T=0`, `+4.8%` agg / `+4.2%` sum vs R7, `428.45` raw DF = `+4.5%`!)**, **`221.33 agg / 269.68 sum` (`c8 T=0`, `TTFT 231.1 ms`)**, and **`160.47 agg / 200.54 sum` (`c4 T=0`, `+7.3%` sum, `TTFT 168.2 ms` = `-10.9%` faster vs R7!)**.
- **`320.13 tok/s` (`file_edit` Escalating `K=15→31→63→127` PLD, `+12.2%` vs R7 `285.24`, `+58.7%` vs R6, `7.53×` C0!)**, **`171.93 tok/s` (`thinking` mode)**, **`119.14 med / 119.92 mean / 142.08 peak tok/s` (`c1 T=0`, `+3.1%` med vs R7!)**, and **`113.70 mean` (`c1 T=0.6`, `+12.4%` vs R7!)**.
- **Zero-Cost Exact-Repeat Warm Prefix Cache: `1.0 ms` (4K, `4,103/4,103` cached, `1,284×` vs cold!) / `13.2 ms` (16K, `16,388/16,388` cached, `414×` vs cold!)** + **Lowered Split-KV `B>=8` Suffix Warm Cache: `65.1 ms` (4K, `-4.1%` vs R7) / `80.6 ms` (16K, `67.8×` vs cold)** + **`3,196.0 tok/s` (4K) / `3,001.0 med · 3,300.6 peak tok/s` (16K, `4,014.9` raw)** cold HTTP prefill + **`3/3` 16K Needle-in-a-Haystack PASS**.
- **`19.34 s` cold start (`64` lazy slots, `18.60 s` C++ init)**, **incremental `touched_bytes_` arena first-touch safety (`src/arena.hpp`)**, **`159.53 GiB` peak RSS**, **`0.00 MB` swap delta**, **`0` IOGPU errors**, **Zero-Xcode Runtime Metal 4.1 parallel compilation fallback (`7` shader libraries PASS)**, **Anthropic `/v1/messages` NS+SSE PASS**, **OpenAI `/v1/completions` NS+SSE PASS**, and **clean OpenAI `tool_calls` XML parsing PASS**.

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

### Key Architecture & Move 37 Rounds 1 → 8 Breakthroughs

1. **Move 37 R8 — Elastic Lazy `MAX_SLOTS=64` Zero-RSS Aliasing + 8×/16× Shared-KV GQA-Grouped SDPA + Parallel 2-Level SIMD-Prefix-Sum Bucket Builders + Zero-Cost Exact-Repeat Cache + `K=127` Escalating PLD (`metal/kernels_r8.metal`):**
   - **Zero-RSS `2×` Capacity Scaling (`64` lazy slots, `MAX_VERIFY_B=256`, `DFLASH_CAP=4096`):** Aliases temporally disjoint `s_df_logits_` onto `s_logits_` (`-156 MB`) and DFlash ingest scratch (`s_df_concat_`, `s_df_ctx_{proj,norm,kv}_`) onto idle `s_pool_a_` (`-242 MB`), actually **shrinking eager scratch (`0.81 → 0.79 GiB`)** while doubling concurrent slots to **`64`** (`159.53 GiB` peak RSS = identical to R7's 32 slots!). Paired with `100 ms` `TokGuard` burst coalescing (`0.00 ms` for `c1`) and `default_m=192` (`K=2`) `c64` sweet-spot calibration -> **`977.82 agg / 1,187.68 sum` (`c64 T=0`, `1,206.92` raw DF!)** and **`650.40 agg / 765.31 sum` (`c64 T=0.6`)**.
   - **Move 37 8×/16× Shared-KV GQA-Grouped Decode/Verify SDPA (`mimo_gqa_decode_grouped_r8`):** For `B >= 32`, dispatches `(kv_heads, B)` TGs (`5.0 KiB` TG SRAM, `0` merge barrier, vectorized `bfloat4`/`bfloat2` loads) where 8 SGs share one cooperatively loaded KV tile (1 Q head/SG on SWA = `8×` KV reduction; 2 Q heads/SG on Full = `16×` KV reduction) -> **`+6.0%..+7.4%` on `c64`**, **`+5.2%` on `c32`**, **`+4.5%` on `c16`** while leaving `B < 32` (`4/4` `c1`, `4/4` `c4 M=8`) 100% bit-identical!
   - **Parallel 2-Level SIMD-Prefix-Sum Bucket Builders (`mimo_bkt_3way_par_r8` & `moe_bkt128_par_r8`):** Replaces the 1-TG serial `tid==0` 256-expert scan and serial `B=32..256` top-k loop with parallel `B`-TG `p_router_topk_` + 2-level `simd_prefix_exclusive_sum` across 256 threads (`0.0000` bit-exact, **`+2.9%` on `c64`**).
   - **Zero-Cost Exact-Repeat Cache + Lowered Split-KV `B>=8` Warm + `K=15→31→63→127` Escalating PLD + Arena Integrity Fix:** Caches deterministic greedy `first_argmax` per slot & `PrefixSnapshot` (`1.0 ms` 4K / `13.2 ms` 16K live HTTP exact warm = `1,284× / 414×` vs cold!), lowers Split-KV warm NAX to `B >= 8` (`65.1 ms` 4K suffix warm, `-4.1%`), widens escalating PLD to `K=127` (`pld_toks[128]`, `StreamEvent::toks[128]` -> **`320.13 tok/s` `file_edit`, `+12.2%` vs R7!**), and hardens `MetalArena::commit_and_first_touch` (`src/arena.hpp`) with incremental per-slab `touched_bytes_` tracking.
2. **Move 37 R7 — 3-Way Concurrent Wave MoE (`metal/kernels_r7.metal`) + `8.5 KiB` 3-TG/Core Padded `BK=128` Q4_0 DFlash + Offset-Mapped LCP Warm Tokenization + Overlapped 4-Thread PSO & ARM NEON Q4 Quant:** Partitions active experts across `B=12..256` into three concurrent buckets in ONE GPU wave (`c <= 1` GEMV + `2 <= c <= 16` `nax16_db` + `c > 16` 4-SG `8.5 KiB` 3-TG/Core `nax64_3tg`), paired with bank-free padded Q4_0 NAX DFlash (`-15% to -50%` across `B=8..192`) and `36×` faster 16K warm tokenization.
3. **Move 37 R6 — Two-Regime Count-Split `nax16_db` + Batched Multi-Slot DFlash Observe + `PREFILL_CHUNK=4224` + Zero-Xcode Runtime Metal 4.1 Fallback (`metal/kernels_r6.metal`):** Preserves pure `ver_r3` GEMV for `B=2..11`, reads `fc` + 5L `K/V` once across all active slots, runs `4K` in 1 chunk / `16K` in 4 chunks, and compiles all 7 `.metal` libraries in parallel at runtime when `.metallib` is absent.
4. **Move 37 R5 — 2-Barrier `BK=128` Full/Split-KV Attention + Direct-Device Head-Major SWA-128 NAX (`metal/kernels_r5.metal`):** `2.11×` faster direct-device SWA-128 NAX (`12.4 KiB` TG SRAM), `NSActivityLatencyCritical` + `taskpolicy -a -t 0 -l 0` + `caffeinate -dims`, and full OpenAI (`/v1/chat/completions`, `/v1/completions`, `tool_calls`) + Anthropic (`/v1/messages` NS+SSE) support.
5. **Move 37 R2–R4 Foundations Preserved:** Native C++20 `mimo-flash-http` with `O(1)` BPE detokenizer (`src/bpe_detok.hpp`), 8-SG Direct-Gather `BM=128 BK=128` Padded `Ws[64×136]` MXFP4 MoE & FP8 Dense NAX, Split-K Verify, GPU `T>0` Candidate Extractor (`oMLX PR #6203` inspired), Exact Softmax Unbiased Martingale/Wald Bayes `c1` Pruner + 2-Branch Speculative Tree, and lazy GPU-resident Exact Prefix Cache.

### Full Before / After Verified Benchmark Table

| Metric | Control 0 (`mlx-vlm 0.8.5`) | Move 37 R6 (`16` slots) | Move 37 R7 (`32` slots) | **Move 37 R8 (`64` lazy slots)** | **R8 Gain vs R7 / C0** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Cold Start (HTTP Ready)** | `16.66 s` | `17.76 s` (`16` slots) | `17.81 s` (`32` slots) | **`19.34 s`** (`64` slots, `18.60 s` C++ RT) | `2×` slots (`64`) |
| **RSS (Cold → Peak) / Swap** | ~162 GiB | `159.42 → 159.43 GiB` / `0` | `159.42 → 159.44 (c32) → 159.53 GiB` / `0` | **`159.42 → 159.43 (c32) → 159.48 (c64) → 159.53 GiB` / `0.00 MB`** | **`+0.00 GiB` peak RSS @ `2×` slots (`-20 MiB` scratch)!** |
| **Exact Parity (`c1` / `c4` / `4K,16K`)** | Reference | `4/4` `c1`, `4/4` `c4` (`M=8`) | `4/4` `c1`, `4/4` `c4` (`M=8`) | **`4/4` `c1`, `4/4` `c4` (`M=8`), `d=0.0000` `4K/16K`** | **100% Lossless** |
| **`c1 T=0.0` (6 prompts, HTTP SSE)** | `42.53 / 42.88` | `115.78 / 118.39 / 142.43` | `115.59 / 117.66 / 142.24` | **`119.14 med / 119.92 mean / 142.08 pk`** | **`+3.1%` med vs R7 / `2.80×–3.31×` C0** |
| **`c1 T=0.6` (mean, HTTP SSE)** | — | `102.83 tok/s` | `101.18 tok/s` | **`113.70 tok/s`** | **`+12.4%` vs R7 (Exact Leviathan/Chen)!** |
| **`c1` Thinking / `file_edit` PLD** | — | `170.94` / `201.70 tok/s` | `172.30` / `285.24 tok/s` | **`171.93` / `320.13 tok/s`** | **`+12.2%` PLD (`K=127`, `7.53×` C0)!** |
| **`c4 T=0.0` (agg-e2e / sum-dec)** | `103.22 / 108.66` | `166.32 / 190.06` (`192.1 ms`) | `161.93 / 186.94` (`188.8 ms`) | **`160.47 / 200.54`** (**`TTFT 168.2 ms`**) | **`+7.3%` sum / `-10.9%` TTFT vs R7!** |
| **`c8 T=0.0` (agg-e2e / sum-dec)** | — | `209.59 / 253.33` (`235.4 ms`) | `222.38 / 268.40` (`236.9 ms`) | **`221.33 / 269.68`** (**`TTFT 231.1 ms`**) | **`+0.5%` sum / `-2.4%` TTFT vs R7** |
| **`c16 T=0.0` (agg-e2e / sum-dec)** | — | `350.02 / 428.34` (`479.8 ms`) | `350.05 / 428.47` (`410.0` raw) | **`366.69 / 446.38`** (**`428.5` raw DF**) | **`+4.8%` agg / `+4.2%` sum (`+4.5%` raw) vs R7!** |
| **`c32 T=0.0` (agg-e2e / sum-dec)** | — | N/A (`16` slots max) | `603.97 / 737.84` (`729.0` raw) | **`625.89 / 778.71`** (**`766.6` raw DF**) | **`+3.6%` agg / `+5.5%` sum (`+5.2%` raw) vs R7!** |
| **`c64 T=0.0` (agg-e2e / sum-dec)** | — | N/A | N/A (`32` slots max) | **`977.82 / 1,187.68`** (**`1,206.9` raw DF**, `870 ms`) | **NEW! `+61.9%` peak agg / `+61.0%` peak sum (`23.0×` C0)!** |
| **`c64 T=0.6` (agg-e2e / sum-dec)** | — | N/A | N/A (`32` slots max) | **`650.40 / 765.31`** (`TTFT 847.6 ms`) | **NEW! Exact `T=0.6` @ `c64` (`+42.0%` vs R7 `c32`)!** |
| **`4K` Cold Prefill (HTTP)** | `1,668.6` (6K) | `3,189.8 tok/s` (`1.286 s`) | `3,213.0 tok/s` (`1.277 s`) | **`3,196.0 tok/s`** (`1.284 s`, `3,284` raw) | **`1.92×` C0 (`d=0.0000`)** |
| **`4K` Warm Prefix Cache (Exact / Suffix)** | `3,364 ms` (6K) | — / `69.3 ms` | — / `67.9 ms` | **`1.0 ms` exact (`4,103/4,103`) / `65.1 ms` suffix** | **NEW `1,284×` exact / `-4.1%` suffix vs R7!** |
| **`16K` Cold Prefill (HTTP)** | `1,524.8` (24K) | `2,992.5 med · 2,997.2 pk` | `3,011.4 med · 3,309.6 pk` | **`3,001.0 med · 3,300.6 pk`** (`4,014.9` raw) | **`1.97×` C0 (`d=0.0000`)** |
| **`16K` Warm Prefix Cache (Exact / Suffix)** | — | — / `82.0 ms` | — / `80.6 ms` | **`13.2 ms` exact (`16,388/16,388`) / `80.6 ms` suffix** | **NEW `414×` exact / `67.8×` suffix vs cold!** |
| **`16K` Needle / API Protocol Gates** | — | `3/3` · Anth · `/v1/completions` · `tools` | `3/3` · Anth · `/v1/completions` · `tools` | **`3/3` Needle · Anth · `/v1/completions` · `tool_calls` · Zero-Xcode RT Metal 4.1 (`7` libs)** | **100% Verified (`ALL_PASS`, `0` IOGPU errs)** |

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
./start.sh start --model "$HOME/models/XiaomiMiMo/MiMo-V2.6-Flash-MOPD" --port 8099 --max-ctx 32768 --slots 64
./build/mimo-flash-http --model "$HOME/models/XiaomiMiMo/MiMo-V2.6-Flash-MOPD" --host 0.0.0.0 --port 8099 --slots 64
```

### 3. CLI Flags & Environment Variables

| CLI Flag (`mimo-flash-http` / `start.sh`) | Environment Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `--model` / `--model-dir` | `MODEL_DIR` / `MIMO_FLASH_MODEL_DIR` | `$HOME/models/XiaomiMiMo/MiMo-V2.6-Flash-MOPD` | Path to MiMo-V2.6-Flash-MOPD directory |
| `--model-name` | `MODEL_NAME` / `MIMO_FLASH_MODEL_NAME` | `mimo-v2.6-flash` | Model ID advertised by `/v1/models` |
| `--host` | `HOST` / `MIMO_FLASH_HOST` | `0.0.0.0` | HTTP bind host |
| `--port` | `PORT` / `MIMO_FLASH_PORT` | `8099` | HTTP listen port |
| `--max-ctx` | `MAX_CTX` / `MIMO_FLASH_MAX_CTX` | `32768` | Maximum KV cache length |
| `--slots` | `SLOTS` / `MIMO_FLASH_SLOTS` | `64` | Max concurrent continuous-batching slots (`1..64`, lazy `kv_arena_` with `90%` working-set auto-cap) |
| `--no-dflash` | `MIMO_NO_DFLASH` | `0` (`false`) | Disable DFlash speculative decoding (pure AR) |
| `--dflash-quant` | `MIMO_DFLASH_QUANT` | `q4` | DFlash weight format (`q4`, `q4_body`, `q8`, `bf16`) |
| `--dflash-pruner` | `MIMO_DFLASH_PRUNER` | `bayes` | `c1` pruner mode (`bayes`, `tau`, `fixed`) |
| `--dflash-tau` | `MIMO_DFLASH_TAU` | `0.65` | Static tau threshold when `pruner=tau` |
| `--batch-k` | `MIMO_BATCH_K` | `0` | `c2..c64` batch `K` (`0` = Multi-Stream Bayes `R*`, `k_cap=3` with 3-Way Concurrent Wave MoE) |
| `--batch-max-m` | `MIMO_BATCH_MAX_M` | auto | Dynamic verify cap (`24` for `c2..c7`, `40` for `c8..c11`, `64` for `c12..c23`, `128` for `c24..c47`, `192` for `c48..c64`) |
| — | `MIMO_MOE_SPLIT_THRESH` | `1` | 3-Way Concurrent Wave MoE threshold for `B=12..256` (`c <= th` GEMV, `th < c <= 16` `nax16_db`, `c > 16` `nax64_3tg`) |
| — | `MIMO_R8_PAR_BKT` | `1` | Parallel 2-level SIMD-prefix-sum bucket builders (`mimo_bkt_3way_par_r8` & `moe_bkt128_par_r8`) |
| — | `MIMO_R8_GQA_GRP` | `1` | 8×/16× Shared-KV GQA-grouped decode/verify SDPA (`mimo_gqa_decode_grouped_r8`, active `B >= 32`) |
| — | `MIMO_BATCH_DF_INGEST` | `1` | Batched multi-slot DFlash observe reading `fc` + 5L `K/V` once per step |
| — | `MIMO_AR_CROSSOVER` | `99` | Stream count to bypass DFlash to pure batched AR (`99` = keep DFlash active through `c64`) |
| — | `MIMO_SPIN_WAIT_MS` | `5` | `MTLSharedEvent` spin-wait budget in ms (`0..100`) |
| — | `MIMO_PLD` | `1` | Edit-boundary `>=10`-gram cooldown-bypass escalating PLD (`K=15→31→63→127`, `prompt_len >= 128`, greedy-only) |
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
./build/mimo-test --model "$HOME/models/XiaomiMiMo/MiMo-V2.6-Flash-MOPD" --ab-r8 --max-new 128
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
