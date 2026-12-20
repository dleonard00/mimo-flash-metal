#!/usr/bin/env bash
# Control script for MiMo-V2.6-Flash-MOPD Bare-Metal Metal 4.1 Engine (MXFP4/FP8 + Zero-LUT Q4_0 DFlash + Bayes-Martingale R*).
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

HOST="${HOST:-${MIMO_FLASH_HOST:-0.0.0.0}}"
PORT="${PORT:-${MIMO_FLASH_PORT:-8099}}"
MAX_CTX="${MAX_CTX:-${MIMO_FLASH_MAX_CTX:-32768}}"
SLOTS="${SLOTS:-${MIMO_FLASH_SLOTS:-32}}"
DEFAULT_MODEL_DIR="$HOME/apps/ai/models/xiaomi/MiMo-V2.6-Flash-MOPD"
[[ ! -d "$DEFAULT_MODEL_DIR" ]] && DEFAULT_MODEL_DIR="/Users/Shared/ai/models/xiaomi/MiMo-V2.6-Flash-MOPD"
[[ ! -d "$DEFAULT_MODEL_DIR" ]] && DEFAULT_MODEL_DIR="$HOME/models/XiaomiMiMo/MiMo-V2.6-Flash-MOPD"
MODEL_DIR="${MODEL_DIR:-${MIMO_FLASH_MODEL_DIR:-$DEFAULT_MODEL_DIR}}"
MODEL_NAME="${MODEL_NAME:-${MIMO_FLASH_MODEL_NAME:-mimo-v2.6-flash}}"
NO_DFLASH="${MIMO_NO_DFLASH:-0}"
PYTHON_BIN="${MIMO_FLASH_PYTHON:-$DIR/.venv/bin/python}"

export MIMO_DFLASH_PRUNER="${MIMO_DFLASH_PRUNER:-bayes}"
export MIMO_DFLASH_TAU="${MIMO_DFLASH_TAU:-0.65}"
export MIMO_BATCH_K="${MIMO_BATCH_K:-0}"
export MIMO_TREE_BR="${MIMO_TREE_BR:-2}"
export MIMO_DFLASH_QUANT="${MIMO_DFLASH_QUANT:-q4}"
export MIMO_PLD="${MIMO_PLD:-1}"

usage() {
  cat <<EOF
Usage: $0 {start|stop|restart|status} [options]

Commands:
  start       Start the mimo-flash-metal HTTP server in the background
  stop        Stop the running server
  restart     Stop and start the server
  status      Show server status

Options:
  --model PATH          Path to MiMo-V2.6-Flash-MOPD directory (default: \$MODEL_DIR or \$HOME/models/XiaomiMiMo/MiMo-V2.6-Flash-MOPD)
  --model-name NAME     Model ID advertised by /v1/models (default: $MODEL_NAME)
  --host ADDR           Bind address (default: $HOST)
  --port PORT           HTTP listen port (default: $PORT)
  --max-ctx N           Maximum KV context length (default: $MAX_CTX)
  --no-dflash           Disable DFlash speculative decoding (pure AR)
  --dflash-quant MODE   DFlash quantization: q4, q4_body, q8, bf16 (default: $MIMO_DFLASH_QUANT)
  --dflash-pruner MODE  DFlash pruner: bayes, tau, fixed (default: $MIMO_DFLASH_PRUNER)
  --batch-max-m N       Max batched verify rows for c2..c4 R* pruner (default: $MIMO_BATCH_MAX_M)
  -h, --help            Show this help message

Environment variables:
  MODEL_DIR / MIMO_FLASH_MODEL_DIR   Model directory path
  HOST / MIMO_FLASH_HOST             Bind address (default: 0.0.0.0)
  PORT / MIMO_FLASH_PORT             HTTP listen port (default: 8099)
  MAX_CTX / MIMO_FLASH_MAX_CTX       Max context length (default: 32768)
  MIMO_DFLASH_QUANT                  DFlash weight format (default: q4)
  MIMO_DFLASH_PRUNER                 c1 pruner mode (default: bayes)
  MIMO_DFLASH_TAU                    Static tau threshold if pruner=tau (default: 0.65)
  MIMO_BATCH_K                       c4 batch K: 0=Bayes R* adaptive (default: 0)
  MIMO_BATCH_MAX_M                   Max verify batch size in c4 (default: 24)
EOF
}

cmd="${1:-start}"
if [[ "$cmd" == "-h" || "$cmd" == "--help" || "$cmd" == "help" ]]; then
  usage
  exit 0
fi
if [[ $# -gt 0 ]]; then
  shift
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model|--model-dir) MODEL_DIR="$2"; shift 2 ;;
    --model-name) MODEL_NAME="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --max-ctx) MAX_CTX="$2"; shift 2 ;;
    --slots) SLOTS="$2"; shift 2 ;;
    --no-dflash) NO_DFLASH=1; shift ;;
    --dflash-quant) export MIMO_DFLASH_QUANT="$2"; shift 2 ;;
    --dflash-pruner) export MIMO_DFLASH_PRUNER="$2"; shift 2 ;;
    --batch-max-m) export MIMO_BATCH_MAX_M="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

LOG_DIR="$DIR/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/server-${PORT}.log"
PID_FILE="$LOG_DIR/server-${PORT}.pid"
URL="http://127.0.0.1:${PORT}"

url_ready() { curl -sf -m 3 "${URL}/health" >/dev/null 2>&1; }

cmd_start() {
  if url_ready; then echo "mimo-flash-metal already running at ${URL}"; return 0; fi
  if [[ ! -d "$MODEL_DIR" ]]; then
    echo "ERROR: Model directory not found: $MODEL_DIR" >&2
    echo "Set MODEL_DIR or pass --model /path/to/MiMo-V2.6-Flash-MOPD" >&2
    return 1
  fi
  if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Creating .venv with uv..."
    (cd "$DIR" && uv sync)
  fi
  need_build=0
  if [[ ! -f "$DIR/build/mimo-flash-http" || ! -f "$DIR/build/mimo.metallib" ]]; then
    need_build=1
  else
    for f in "$DIR"/metal/*.metal "$DIR"/src/*.hpp "$DIR"/src/*.cpp "$DIR"/native/*.mm "$DIR"/native/*.h; do
      if [[ "$f" -nt "$DIR/build/mimo-flash-http" || "$f" -nt "$DIR/build/mimo.metallib" ]]; then
        need_build=1
        break
      fi
    done
  fi
  if [[ "$need_build" == "1" ]]; then
    (cd "$DIR" && make -j4)
  fi
  extra_args=()
  [[ "$NO_DFLASH" == "1" ]] && extra_args+=(--no-dflash)
  if [[ "${MIMO_USE_PYTHON_SERVER:-0}" == "1" ]]; then
    nohup "$PYTHON_BIN" "$DIR/server.py" \
      --host "$HOST" --port "$PORT" \
      --model-dir "$MODEL_DIR" \
      --model-name "$MODEL_NAME" \
      --max-ctx "$MAX_CTX" \
      ${extra_args[@]+"${extra_args[@]}"} \
      </dev/null >>"$LOG_FILE" 2>&1 &
  else
    nohup taskpolicy -a -t 0 -l 0 caffeinate -dims "$DIR/build/mimo-flash-http" \
      --host "$HOST" --port "$PORT" \
      --model-dir "$MODEL_DIR" \
      --model-name "$MODEL_NAME" \
      --max-ctx "$MAX_CTX" \
      --slots "$SLOTS" \
      --repo-dir "$DIR" \
      --python "$PYTHON_BIN" \
      ${extra_args[@]+"${extra_args[@]}"} \
      </dev/null >>"$LOG_FILE" 2>&1 &
  fi
  echo $! >"$PID_FILE"
  for _ in $(seq 1 120); do
    if url_ready; then echo "mimo-flash-metal ready at ${URL}"; return 0; fi
    sleep 0.5
  done
  echo "ERROR: mimo-flash-metal did not become ready on ${URL}" >&2
  tail -n 30 "$LOG_FILE" >&2 || true
  return 1
}

cmd_stop() {
  if [[ -f "$PID_FILE" ]]; then
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    [[ -n "$pid" ]] && kill "$pid" 2>/dev/null || true
    rm -f "$PID_FILE"
  fi
  for lp in $(lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true); do
    kill "$lp" 2>/dev/null || true
  done
  for _ in $(seq 1 15); do
    lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1 || return 0
    sleep 0.5
  done
  for lp in $(lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true); do
    kill -9 "$lp" 2>/dev/null || true
  done
}

case "$cmd" in
  start) cmd_start ;;
  stop) cmd_stop ;;
  restart) cmd_stop; sleep 2; cmd_start ;;
  status) url_ready && echo "running at ${URL}" || { echo "stopped"; exit 1; } ;;
  *) usage >&2; exit 2 ;;
esac
