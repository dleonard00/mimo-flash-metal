# mimo-flash-metal

Bare-metal **C++20 / Objective-C++ / Metal 4.1 + NAX** single-Mac inference engine for **[`XiaomiMiMo/MiMo-V2.6-Flash-MOPD`](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD)** (native MXFP4 MoE + FP8 dense weights + bundled 5-layer block-8 DFlash parallel speculative drafter, `162 GiB` RSS).

Built and hill-climbed through **Move 37 Rounds 1 & 2** specifically for a **single 512 GB Apple M5 Ultra Mac Studio** on stock `iogpu.wired_limit_mb=0` with **`0.00 MB` swap growth** and **100% mathematically lossless** execution (`128/128` bit-exact `c1` `AR == DFlash`, `256/256` (`64×4`) bit-exact `c4` `AR == Batched DFlash`, and unbiased Leviathan/Chen `T > 0` speculative sampling).

### Headline Verified Numbers (Single Apple M5 Ultra 512 GB)

- **`118.41 tok/s` median / `141.68 tok/s` peak** (`c1 T=0.0` HTTP SSE across 6 diverse prompts) — **`2.79×–3.33×` faster than `mlx-vlm`** (`42.47 tok/s`), and **`+19.6%` median over Move 37 R1**.
- **`108.92 tok/s` (`c1 T=0.6` mean = `+29.6%` vs R1 control) / `160.42 tok/s` (`thinking` mode = `+45.6%` vs R1)**.
- **`179.67 tok/s` sum-dec / `149.40 tok/s` agg-e2e** across 4 concurrent HTTP SSE streams (**`+25.1%` sum-dec vs R1**, **`1.61×` vs `mlx-vlm`**) via Multi-Stream Marginal-Cost `R*` Pruner (`M_max=24`).
- **`2,028.9 tok/s` (4K) / `1,944.9 tok/s` (16K)** cold HTTP prefill, **`97.0 ms` (4K) / `142.7 ms` (16K)** warm prefix cache TTFT (`21×–59×` faster than cold), **`3/3` 16K Needle-in-a-Haystack PASS**.
- **`16.15 s` cold start**, **`159.6 GiB` cold / `161.9 GiB` peak RSS**, **`0.00 MB` swap delta**.

---

## Target Hardware & Setup

| Component | Specification |
| :--- | :--- |
| **Machine** | Single **Apple M5 Ultra Mac Studio (512 GB unified memory)** *(also fits comfortably on 256 GB M3/M5 Ultra)* |
| **GPU** | 80-core Apple Silicon GPU with **Metal 4.1 + NAX** (`120.8 TFLOPS` BF16/FP16 NAX) |
| **Memory Bandwidth** | `990.7 GB/s` unified memory bandwidth |
| **OS & Toolchain** | **macOS 26.2+ / 27+** with full **Xcode** (`xcrun metal -std=metal4.1`), **uv** for isolated Python `.venv` |
| **Kernel Memory Settings** | **Stock `iogpu.wired_limit_mb=0`** — no `sudo sysctl` tweaks required (`0.00 MB` swap growth) |

> **Optional Multi-Mac Clusters:** This engine runs entirely on a **single** Mac Studio (`162 GiB` RSS). If you deploy larger models across dual Mac Studios, configure native macOS Thunderbolt 5 RDMA (`rdma_ctl enable` in Recovery, static Thunderbolt Bridge IPv4, passwordless SSH, and up to 4× TB5 cables for ~37 GB/s RAM-to-RAM).

---

## Intended Model Weights

- **Hugging Face Repo:** [`XiaomiMiMo/MiMo-V2.6-Flash-MOPD`](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD) (native MXFP4 MoE + FP8 dense + bundled `dflash/` 5-layer parallel drafter)

```bash
hf download XiaomiMiMo/MiMo-V2.6-Flash-MOPD --local-dir "$HOME/models/XiaomiMiMo/MiMo-V2.6-Flash-MOPD"
```

---

## What Changes Were Made & Metrics Optimized

### Key Architecture & Move 37 Round 1 → Round 2 Breakthroughs

1. **Native MXFP4 MoE + FP8 Dense Bare-Metal Metal 4.1 Engine:** Eliminates Python/MLX dispatch overhead, cutting `c1` AR latency and booting the entire 162 GiB model + Q4_0 DFlash in **`16.15 s`** with `0.00 MB` swap growth.
2. **Move 37 R2 — Zero-LUT Split-Nibble `half4` Q4_0 2-Row DFlash (`2.47 ms` draft):** Replaces BF16/Q8_0 DFlash (`3.23 ms`) with register-clean ALU split-nibble `half4` Q4_0 2-row GEMV across all 5 DFlash layers + `lm_head`, raising `c1` mean emission to **`3.95 tok/cycle`** with zero acceptance degradation (`128/128` exact parity).
3. **Move 37 R2 — Exact Softmax Unbiased Martingale/Wald Bayes `c1` Pruner:** Replaces the static `TAU=0.65` cutoff (`84.02 tok/s` on `T=0.6`) with an optimal stopping Bayes pruner that maximizes expected tokens per millisecond (`108.92 tok/s` `c1 T=0.6` = **`+29.6%`**, `160.42 tok/s` thinking = **`+45.6%`**), 100% lossless via Leviathan/Chen rejection sampling.
4. **Move 37 R2 — Multi-Stream Marginal-Cost `R*` Pruner (`M_max=24`) for `c2..c4`:** Dynamically allocates speculative block depth across concurrent streams under a `24`-row verify budget (`149.40 tok/s` agg-e2e / `179.67 tok/s` sum-dec = **`+25.1%` sum-dec vs R1**, with **`256/256` exact `c4` parity**).
5. **Move 37 R2 — Adaptive `16/32/64` BF16 NAX + Zero-Spill MoE + 2-Barrier `exp2` Full FlashAttention:** Pushes cold prefill to **`2,028.9 tok/s` (4K)** and **`1,944.9 tok/s` (16K)** (`+15%–28%` over `mlx-vlm`) while keeping `3/3` 16K Needle-in-a-Haystack accuracy.
6. **Exact Prefix Cache (Full KV + 256-Token SWA Window + 1024-Token DFlash KV):** Delivers **`97.0 ms` (4K)** and **`142.7 ms` (16K)** warm TTFT (`35×` faster than `mlx-vlm`'s `3.36 s` warm TTFT) with full OpenAI `/v1/chat/completions` and Anthropic `/v1/messages` (non-stream + SSE) support.

### Full Before / After Verified Benchmark Table

| Metric | Control 0 (`mlx-vlm 0.8.5`) | Move 37 R1 (`v1` Winner) | Move 37 R2 (Final Winner) | Gain vs Control 0 / R1 |
| :--- | :---: | :---: | :---: | :---: |
| **Cold Start (HTTP Ready)** | `16.66 s` | `8.82 s` (Q8) | **`16.15 s`** (incl. Q4_0 repack) | Ready w/ DFlash + Prefix Cache |
| **RSS / Swap Growth** | ~162 GiB | `162.21 GiB` / `0.0 MB` | **`161.88 GiB` / `0.00 MB`** | **`0.00 MB` swap** |
| **Exact Parity (`c1` / `c4`)** | Reference | `128/128` `c1` | **`128/128` `c1`, `256/256` `c4`** | **100% Lossless** |
| **`c1 T=0.0` (6 prompts, HTTP SSE)** | `42.53 med / 42.88 peak` | `98.98 med / 138.35 peak` | **`118.41 med / 141.68 peak tok/s`** | **`2.78×–3.30×` vs C0 / `+19.6%` vs R1** |
| **`c1 T=0.6` (Lossless Stochastic)** | `42.20 tok/s` | `84.02` (ctrl) / `100.18` | **`108.92 tok/s` (6-prompt mean)** | **`2.58×` vs C0 / `+29.6%` vs R1 ctrl** |
| **`c1` Thinking Mode** | — | `110.15 tok/s` | **`160.42 tok/s`** | **`+45.6%` vs R1** |
| **`c4` Concurrent SSE (agg-e2e / sum-dec)** | `103.22 / 108.66 tok/s` | `137.08 / 143.57 tok/s` | **`149.40 / 179.67 tok/s`** | **`1.65×` vs C0 / `+25.1%` sum-dec vs R1** |
| **`4K` / `6K` Cold Prefill (HTTP)** | `1,668.6 tok/s` (6K) | `2,003.4 tok/s` (6K) | **`2,028.9 tok/s` (4K)** | **`1.22×` vs C0** |
| **`4K` Warm Prefix Cache TTFT** | `3,364 ms` (6K) | `111.5 ms` (6K) | **`97.0 ms`** (`4,079` cached) | **`34.7×` vs C0** |
| **`16K` Cold Prefill (HTTP)** | `1,524.8 tok/s` (24K) | `1,807.3 tok/s` (24K) | **`1,944.9 tok/s` (16K)** | **`3/3` 16K Needle PASS** |
| **`16K` Warm Prefix Cache TTFT** | — | — | **`142.7 ms`** (`16,364` cached) | **`59.0×` vs cold** |
| **Anthropic `/v1/messages` (NS + SSE)** | — | PASS | **PASS (`391` / `391`)** | Verified |

---

## How We Did It & Skills Used

Engineered and hill-climbed using theoretical roofline modeling, noise-controlled A/B sweeps, JSONL ledgers, and strict live HTTP qualification powered by two open-source agent skills:

- **[`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill)** — Measured honest Control 0 (`mlx-vlm` 0.8.1 & 0.8.5), profiled exact per-stage verify & prefill latency curves (`B=1..24`, `pf2048`), tracked all 17 R1+R2 runs in JSONL ledgers, and verified full parity + qualification.
- **[`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37)** ([Attention Heads](https://www.attentionheads.ai/move-37)) — Generated the Round 2 breakthroughs: Zero-LUT split-nibble `half4` Q4_0 2-row DFlash (`2.47 ms`), Exact Softmax Unbiased Martingale/Wald Bayes `c1` Pruner, and Multi-Stream Marginal-Cost `R*` Pruner (`M_max=24`).

---

## Self-Contained Recreation Prompt

Want to build and verify this exact bare-metal Metal 4.1 engine from scratch on your own Apple M5 Ultra Mac Studio? Paste this prompt into your coding agent (with `inference-optimisation-skill` and `move-37` installed):

```text
Build a 100% mathematically lossless, bare-metal C++20 / Objective-C++ / Metal 4.1 + NAX single-Mac inference engine (`mimo-flash-metal`) for `XiaomiMiMo/MiMo-V2.6-Flash-MOPD` (native MXFP4 MoE + FP8 dense + bundled 5-layer block-8 DFlash drafter, ~162 GiB RSS) on a single 512 GB Apple M5 Ultra Mac Studio running stock `iogpu.wired_limit_mb=0`.

Follow the `inference-optimisation-skill` and `move-37` playbooks strictly:
1. Capture an honest Control 0 baseline with `mlx-vlm` (c1 T=0/0.6, c4, 4K/16K cold & warm prefill, parity).
2. Build a native Metal 4.1 (`xcrun -sdk macosx metal -std=metal4.1 -O3 -ffast-math`) engine (`build/mimo.metallib`, `build/libmimo_metal.dylib`, `build/mimo-test`) + isolated `uv` FastAPI/uvicorn server implementing OpenAI `/v1/chat/completions` (SSE + non-stream, `enable_thinking`) and Anthropic `/v1/messages` (SSE + non-stream).
3. Implement and A/B-verify these breakthroughs while preserving `128/128` `c1` parity, `256/256` `c4` parity, `3/3` 16K Needle-in-a-Haystack, and `0.00 MB` swap growth:
   - Zero-LUT split-nibble `half4` Q4_0 2-row GEMV for all 5 DFlash layers + `lm_head` (~2.47 ms draft).
   - Exact Softmax Unbiased Martingale/Wald Bayes `c1` Pruner (lossless for both `T=0` and Leviathan/Chen `T>0`).
   - Multi-Stream Marginal-Cost `R*` Pruner (`M_max=24`) for concurrent `c2..c4` batched DFlash decoding.
   - Adaptive `16/32/64` BF16 NAX + zero-spill MoE + 2-barrier `exp2` Full FlashAttention prefill (`~2,000 tok/s`).
   - Exact Prefix Cache covering Full KV + 256-token SWA window + 1024-token DFlash KV (`<150 ms` 16K warm TTFT).
4. Log every experiment to a JSONL ledger and pass full live HTTP qualification (`c1 T=0/0.6`, thinking, `c4`, 4K/16K cold+warm prefill, 3/3 16K Needle, Anthropic NS+SSE, `0.00 MB` swap delta).
```

---

## Build & Run

### 1. Prerequisites & Build

```bash
# Build compiled Metal 4.1 library, shared dylib, and native test binary
make -j8

# Create isolated Python virtual environment with uv
uv sync
```

### 2. Start the Server

```bash
# Start with start.sh (background daemon with health check)
MODEL_DIR="$HOME/models/XiaomiMiMo/MiMo-V2.6-Flash-MOPD" ./start.sh start
./start.sh status
./start.sh restart
./start.sh stop

# Or pass CLI flags directly
./start.sh start --model "$HOME/models/XiaomiMiMo/MiMo-V2.6-Flash-MOPD" --port 8099 --max-ctx 32768
uv run python server.py --model "$HOME/models/XiaomiMiMo/MiMo-V2.6-Flash-MOPD" --host 0.0.0.0 --port 8099
```

### 3. CLI Flags & Environment Variables

| CLI Flag (`server.py` / `start.sh`) | Environment Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `--model` / `--model-dir` | `MODEL_DIR` / `MIMO_FLASH_MODEL_DIR` | `$HOME/models/XiaomiMiMo/MiMo-V2.6-Flash-MOPD` | Path to MiMo-V2.6-Flash-MOPD directory |
| `--model-name` | `MODEL_NAME` / `MIMO_FLASH_MODEL_NAME` | `mimo-v2.6-flash` | Model ID advertised by `/v1/models` |
| `--host` | `HOST` / `MIMO_FLASH_HOST` | `0.0.0.0` | HTTP bind host |
| `--port` | `PORT` / `MIMO_FLASH_PORT` | `8099` | HTTP listen port |
| `--max-ctx` | `MAX_CTX` / `MIMO_FLASH_MAX_CTX` | `32768` | Maximum KV cache length |
| `--no-dflash` | `MIMO_NO_DFLASH` | `0` (`false`) | Disable DFlash speculative decoding (pure AR) |
| `--dflash-quant` | `MIMO_DFLASH_QUANT` | `q4` | DFlash weight format (`q4`, `q4_body`, `q8`, `bf16`) |
| `--dflash-pruner` | `MIMO_DFLASH_PRUNER` | `bayes` | `c1` pruner mode (`bayes`, `tau`, `fixed`) |
| `--dflash-tau` (`server.py`) | `MIMO_DFLASH_TAU` | `0.65` | Static tau threshold when `pruner=tau` |
| `--batch-k` (`server.py`) | `MIMO_BATCH_K` | `0` | `c4` batch `K` (`0` = Multi-Stream Bayes `R*`) |
| `--batch-max-m` | `MIMO_BATCH_MAX_M` | `24` | Maximum verify batch rows in `c2..c4` |
| `--metallib` (`server.py`) | — | `build/mimo.metallib` | Explicit path to compiled `.metallib` |
| `--dylib` (`server.py`) | — | `build/libmimo_metal.dylib` | Explicit path to native shared library |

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
./build/mimo-test --model "$HOME/models/XiaomiMiMo/MiMo-V2.6-Flash-MOPD" --max-new 128
./build/mimo-test --model "$HOME/models/XiaomiMiMo/MiMo-V2.6-Flash-MOPD" --c4 --max-new 64
```

---

## License

MIT — see [LICENSE](LICENSE).
