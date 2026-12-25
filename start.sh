#!/usr/bin/env bash
# Control script for Sabi-Noema-1.5 Bare-Metal Metal 4.1 Engine (BF16 LoopRes R=2 + Q4_0 DFlash2 + Adaptive 4-Branch Tree + Native C++20 HTTP Server).
set -euo pipefail

export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"
if [[ -f "$DIR/.env" ]]; then set -a; source "$DIR/.env"; set +a; fi

HOST="${SABI_HOST:-${HOST:-0.0.0.0}}"
PORT="${SABI_PORT:-${PORT:-8110}}"
MAX_CTX="${SABI_MAX_CTX:-${MAX_CTX:-262144}}"
MODEL_NAME="${SABI_MODEL_NAME:-${MODEL_NAME:-sabi-noema-1.5}}"
detect_dir() {
  for p in "$@"; do
    if [[ -n "$p" && -d "$p" ]]; then echo "$p"; return 0; fi
  done
  echo "$1"
}
if [[ -n "${SABI_MODEL_DIR:-}" ]]; then MODEL_DIR="$SABI_MODEL_DIR"
elif [[ -n "${MODEL_DIR:-}" ]]; then MODEL_DIR="$MODEL_DIR"
else MODEL_DIR="$(detect_dir "$HOME/models/sabicap/sabi-noema-1.5")"
fi
if [[ -n "${SABI_DFLASH_DIR:-}" ]]; then DFLASH_DIR="$SABI_DFLASH_DIR"
elif [[ -n "${DRAFT_DIR:-}" ]]; then DFLASH_DIR="$DRAFT_DIR"
else DFLASH_DIR="$(detect_dir "$HOME/models/incoai/Qwen3.8-27B-DFlash2")"
fi
PYTHON_BIN="${SABI_PYTHON:-${DIR}/.venv/bin/python}"
export SABI_PYTHON="$PYTHON_BIN"
LOG_DIR="$DIR/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/server-${PORT}.log"
PID_FILE="$LOG_DIR/server-${PORT}.pid"
URL="http://127.0.0.1:${PORT}"

export SABI_DFLASH_TAU="${SABI_DFLASH_TAU:-0.0}"
export SABI_DF_TAP_PASS="${SABI_DF_TAP_PASS:-2}"
export SABI_MAX_TREE_BR="${SABI_MAX_TREE_BR:-4}"

usage() {
  cat <<EOF
Usage: $0 {start|stop|restart|status|run|--help} [extra server flags...]

Environment variables:
  MODEL_DIR / SABI_MODEL_DIR    Target model directory (default: \$HOME/models/sabicap/sabi-noema-1.5)
  DRAFT_DIR / SABI_DFLASH_DIR   DFlash2 drafter directory (default: \$HOME/models/incoai/Qwen3.8-27B-DFlash2)
  HOST / SABI_HOST              Bind host (default: 0.0.0.0)
  PORT / SABI_PORT              Bind port (default: 8110)
  MAX_CTX / SABI_MAX_CTX        Max context per slot (default: 262144)
  SABI_KV_POOL_TOK              Elastic global FA KV token pool (default: 524288 on >=192 GiB Mac, 262144 otherwise)
  SABI_PREFIX_CAP               Prefix-cache snapshot cap tokens (default: min(MAX_CTX, 32768))
  SABI_DFLASH_MAX_CTX           Max context for DFlash2 speculation (default: 262144)
  SABI_SLOTS                    Concurrent request slots 1..64 (default: 64; auto-capped to 92% Metal WS)
  SABI_FA_PF_MODE               FA prefill kernel 0=nax_gate (default), 1=gqa30_bk64_2b
  SABI_MAX_TREE_BR              Max speculative tree branches 1..4 (default: 4)
  SABI_DFLASH_TAU               DFlash2 early-exit threshold (default: 0.0)
  SABI_DF_TAP_PASS              LoopRes hidden-state tap pass 1 or 2 (default: 2)
  SABI_GPU_TOPK_MODE            Exact GPU Top-K mode: hybrid (default), all, or off
  SABI_NGRAM                    Escalating 8/7-gram prompt/history lookup hybrid 1/0 (default: 1)
  SABI_USE_PYTHON_SERVER        Set to 1 to fall back to legacy Python server.py
  SABI_NO_DFLASH                Set to 1 to disable DFlash2 speculation
  SABI_NAX_M8                   Set to 1 to enable M=8 NAX micro-kernel
EOF
}

ensure_env() {
  if [[ ! -d "$DIR/.venv" && -z "${SABI_PYTHON:-}" ]]; then
    uv sync
  fi
  if [[ "${SABI_USE_PYTHON_SERVER:-0}" == "1" ]]; then
    if [[ ! -f "$DIR/build/libsabi_metal.dylib" ]]; then
      make -j8 dylib
    fi
  else
    if [[ ! -x "$DIR/build/sabi-http" ]]; then
      make -j8 http dylib
    fi
  fi
  if [[ -f "$DIR/build/sabi.metallib" && ! "$DIR/metal/kernels_sabi.metal" -nt "$DIR/build/sabi.metallib" && ! "$DIR/metal/common.metal" -nt "$DIR/build/sabi.metallib" ]]; then
    METALLIB_PATH="$DIR/build/sabi.metallib"
  else
    METALLIB_PATH="$DIR/metal/kernels_sabi.metal"
  fi
}

build_cmd() {
  if [[ "${SABI_USE_PYTHON_SERVER:-0}" == "1" ]]; then
    CMD=("$PYTHON_BIN" "$DIR/server.py"
      --host "$HOST" --port "$PORT"
      --model-dir "$MODEL_DIR"
      --dflash-dir "$DFLASH_DIR"
      --max-ctx "$MAX_CTX"
      --model-name "$MODEL_NAME" "$@")
  else
    CMD=("$DIR/build/sabi-http"
      --host "$HOST" --port "$PORT"
      --model-dir "$MODEL_DIR"
      --dflash-dir "$DFLASH_DIR"
      --metallib "$METALLIB_PATH"
      --max-ctx "$MAX_CTX"
      --model-name "$MODEL_NAME" "$@")
  fi
}

url_ready() { curl -sf -m 3 "${URL}/health" >/dev/null 2>&1; }

cmd_start() {
  if url_ready; then echo "sabi-noema-metal already running at ${URL}"; return 0; fi
  ensure_env
  build_cmd "$@"
  nohup taskpolicy -a -t 0 -l 0 /usr/bin/caffeinate -dims "${CMD[@]}" </dev/null >>"$LOG_FILE" 2>&1 &
  echo $! >"$PID_FILE"
  for _ in $(seq 1 120); do
    if url_ready; then echo "sabi-noema-metal ready at ${URL}"; return 0; fi
    sleep 0.2
  done
  echo "ERROR: sabi-noema-metal did not become ready on ${URL}" >&2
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

case "${1:-}" in
  -h|--help|help) usage ;;
  start) shift; cmd_start "$@" ;;
  stop) cmd_stop ;;
  restart) shift; cmd_stop; cmd_start "$@" ;;
  status) url_ready && echo "running at ${URL}" || { echo "stopped"; exit 1; } ;;
  run)
    shift
    ensure_env
    build_cmd "$@"
    exec "${CMD[@]}"
    ;;
  *) usage >&2; exit 2 ;;
esac
