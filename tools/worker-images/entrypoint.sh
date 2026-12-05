#!/usr/bin/env bash
# Unified fail-fast worker entrypoint for pre-baked Arca / Jerry GPU worker images.
# 1. Fail-fast CUDA driver check (cuInit(0) == 0 + VRAM floor) -> exits 42 on broken cloud host
# 2. Fast weight sync via hf_transfer into persistent /data volume (skips if cached)
# 3. Launches exact verified recipe flags for SGLang (SM80/89/120) or Strata (SM80/89/120)
set -euo pipefail

RECIPE_ID="${RECIPE_ID:-}"
PORT="${PORT:-8000}"
HOST="${HOST:-0.0.0.0}"
DATA_DIR="${DATA_DIR:-/data}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen/Qwen4-35B-A3B}"
MIN_VRAM_GIB="${MIN_VRAM_GIB:-15}"

export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/opt/jit-cache/inductor}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/opt/jit-cache/triton}"
# DeepGEMM JIT requires nvcc >= 12.9; disable cleanly on CUDA 12.8 containers
export SGLANG_ENABLE_JIT_DEEPGEMM="${SGLANG_ENABLE_JIT_DEEPGEMM:-0}"

log() {
  echo "[arca-worker $(date -u +%H:%M:%SZ)] $*"
}

resolve_chat_template_args() {
  local model_dir="$1"
  CHAT_TEMPLATE_ARGS=()
  if [[ -n "${CHAT_TEMPLATE:-}" && -f "${CHAT_TEMPLATE}" ]]; then
    CHAT_TEMPLATE_ARGS=(--chat-template "$CHAT_TEMPLATE")
  elif [[ -f "$model_dir/tokenizer-compat/chat_template.jinja" ]]; then
    CHAT_TEMPLATE_ARGS=(--chat-template "$model_dir/tokenizer-compat/chat_template.jinja")
  elif [[ -f "$model_dir/chat_template.jinja" ]]; then
    CHAT_TEMPLATE_ARGS=(--chat-template "$model_dir/chat_template.jinja")
  fi
}

# 1. Fail-fast cuInit(0) + GPU VRAM + hardware reset-state verification (<5s)
#    On multi-GPU cloud containers, a single card in "[GPU requires reset]"
#    poisons cuInit(0)=999 for every new CUDA process. Catch it immediately.
log "Running fail-fast cuInit(0) and GPU health/VRAM check (min=${MIN_VRAM_GIB} GiB)..."
python3 - <<PY || { log "FATAL: cuInit/GPU check failed (exit 42)"; exit 42; }
import ctypes, subprocess, sys

out = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,compute_cap,pstate", "--format=csv,noheader,nounits"],
    text=True,
).strip()
if not out:
    print("nvidia-smi returned no GPUs", file=sys.stderr)
    sys.exit(42)

min_mib = int("${MIN_VRAM_GIB}") * 1024 * 0.92
for line in out.splitlines():
    parts = [p.strip() for p in line.split(",")]
    print(f"GPU {parts[0]} ({parts[1]}): {parts[2]} | {parts[3]} MiB | SM {parts[4]} | pstate={parts[5]}")
    joined = line.lower()
    if "requires reset" in joined or "unknown error" in joined or "err!" in joined:
        print(f"GPU {parts[0]} ({parts[1]}) hardware fault detected: {line}", file=sys.stderr)
        sys.exit(42)
    if float(parts[3]) < min_mib:
        print(f"VRAM {parts[3]} MiB below required floor {min_mib:.0f} MiB", file=sys.stderr)
        sys.exit(42)

lib = ctypes.CDLL("libcuda.so.1")
rc = lib.cuInit(0)
if rc != 0:
    print(f"cuInit(0) failed with CUDA error {rc}", file=sys.stderr)
    sys.exit(42)
PY

if [[ -z "$RECIPE_ID" ]]; then
  log "ERROR: RECIPE_ID env var is required."
  exit 2
fi

mkdir -p "$DATA_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"

log "Launching recipe: $RECIPE_ID on ${HOST}:${PORT} (served_model=${SERVED_MODEL_NAME})"

case "$RECIPE_ID" in
  qwen4-35b-a3b/cmp-170hx-64gb/sglang-sm80-bf16kv)
    MODEL_DIR="${MODEL_DIR:-$DATA_DIR/Qwen4-35B-A3B-NVFP4}"
    if [[ ! -f "$MODEL_DIR/config.json" ]]; then
      log "Downloading RadixArk/Qwen4-35B-A3B-NVFP4 into $MODEL_DIR ..."
      huggingface-cli download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir "$MODEL_DIR"
    fi
    resolve_chat_template_args "$MODEL_DIR"
    export TRITON_NO_PDL=1
    export SGLANG_QSA_TRITON_PACKED=1
    export SGLANG_ENABLE_JIT_DEEPGEMM=0
    exec python3 -m sglang.launch_server \
      --model-path "$MODEL_DIR" \
      --served-model-name "$SERVED_MODEL_NAME" \
      --host "$HOST" --port "$PORT" \
      --tp 1 \
      --kv-cache-dtype bfloat16 \
      --mamba-ssm-dtype bfloat16 \
      --mem-fraction-static 0.88 \
      --context-length 131072 \
      --reasoning-parser qwen4 \
      --tool-call-parser qwen4 \
      --disable-prefill-cuda-graph \
      --trust-remote-code \
      --enable-metrics \
      --enable-cache-report \
      "${CHAT_TEMPLATE_ARGS[@]}"
    ;;

  qwen4-35b-a3b/rtx-pro-6000-maxq-96gb/sglang-nvfp4-s128)
    MODEL_DIR="${MODEL_DIR:-$DATA_DIR/Qwen4-35B-A3B-NVFP4}"
    if [[ ! -f "$MODEL_DIR/config.json" ]]; then
      log "Downloading RadixArk/Qwen4-35B-A3B-NVFP4 into $MODEL_DIR ..."
      huggingface-cli download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir "$MODEL_DIR"
    fi
    resolve_chat_template_args "$MODEL_DIR"
    exec python3 -m sglang.launch_server \
      --model-path "$MODEL_DIR" \
      --served-model-name "$SERVED_MODEL_NAME" \
      --host "$HOST" --port "$PORT" \
      --tp 1 \
      --kv-cache-dtype fp8_e4m3 \
      --mamba-ssm-dtype bfloat16 \
      --mem-fraction-static 0.90 \
      --context-length 131072 \
      --max-running-requests 128 \
      --reasoning-parser qwen4 \
      --tool-call-parser qwen4 \
      --trust-remote-code \
      --enable-metrics \
      --enable-cache-report \
      "${CHAT_TEMPLATE_ARGS[@]}"
    ;;

  qwen4-35b-a3b/rtx-pro-5000-48gb/sglang-nvfp4-s64)
    MODEL_DIR="${MODEL_DIR:-$DATA_DIR/Qwen4-35B-A3B-NVFP4}"
    if [[ ! -f "$MODEL_DIR/config.json" ]]; then
      log "Downloading RadixArk/Qwen4-35B-A3B-NVFP4 into $MODEL_DIR ..."
      huggingface-cli download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir "$MODEL_DIR"
    fi
    resolve_chat_template_args "$MODEL_DIR"
    exec python3 -m sglang.launch_server \
      --model-path "$MODEL_DIR" \
      --served-model-name "$SERVED_MODEL_NAME" \
      --host "$HOST" --port "$PORT" \
      --tp 1 \
      --kv-cache-dtype fp8_e4m3 \
      --mamba-ssm-dtype bfloat16 \
      --mem-fraction-static 0.88 \
      --context-length 131072 \
      --max-running-requests 64 \
      --reasoning-parser qwen4 \
      --tool-call-parser qwen4 \
      --trust-remote-code \
      --enable-metrics \
      --enable-cache-report \
      "${CHAT_TEMPLATE_ARGS[@]}"
    ;;

  qwen4-35b-a3b/rtx-5090-32gb/sglang-nvfp4-s64)
    MODEL_DIR="${MODEL_DIR:-$DATA_DIR/Qwen4-35B-A3B-NVFP4}"
    if [[ ! -f "$MODEL_DIR/config.json" ]]; then
      log "Downloading RadixArk/Qwen4-35B-A3B-NVFP4 into $MODEL_DIR ..."
      huggingface-cli download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir "$MODEL_DIR"
    fi
    resolve_chat_template_args "$MODEL_DIR"
    exec python3 -m sglang.launch_server \
      --model-path "$MODEL_DIR" \
      --served-model-name "$SERVED_MODEL_NAME" \
      --host "$HOST" --port "$PORT" \
      --tp 1 \
      --kv-cache-dtype fp8_e4m3 \
      --mamba-ssm-dtype bfloat16 \
      --mem-fraction-static 0.88 \
      --context-length 131072 \
      --max-running-requests 64 \
      --reasoning-parser qwen4 \
      --tool-call-parser qwen4 \
      --disable-prefill-cuda-graph \
      --trust-remote-code \
      --enable-metrics \
      --enable-cache-report \
      "${CHAT_TEMPLATE_ARGS[@]}"
    ;;

  qwen4-35b-a3b/rtx-5090-32gb/sglang-voice-8k-bf16kv)
    MODEL_DIR="${MODEL_DIR:-$DATA_DIR/Qwen4-35B-A3B-NVFP4}"
    if [[ ! -f "$MODEL_DIR/config.json" ]]; then
      log "Downloading RadixArk/Qwen4-35B-A3B-NVFP4 into $MODEL_DIR ..."
      huggingface-cli download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir "$MODEL_DIR"
    fi
    resolve_chat_template_args "$MODEL_DIR"
    exec python3 -m sglang.launch_server \
      --model-path "$MODEL_DIR" \
      --served-model-name "$SERVED_MODEL_NAME" \
      --host "$HOST" --port "$PORT" \
      --tp 1 \
      --kv-cache-dtype bfloat16 \
      --mamba-ssm-dtype bfloat16 \
      --mem-fraction-static 0.88 \
      --context-length 8192 \
      --max-running-requests 64 \
      --chunked-prefill-size 512 \
      --schedule-policy lpm \
      --reasoning-parser qwen4 \
      --tool-call-parser qwen4 \
      --disable-multimodal \
      --disable-prefill-cuda-graph \
      --trust-remote-code \
      --enable-metrics \
      --enable-cache-report \
      "${CHAT_TEMPLATE_ARGS[@]}"
    ;;

  qwen4-35b-a3b/rtx-pro-6000-maxq-96gb/sglang-voice-16k-bf16kv)
    MODEL_DIR="${MODEL_DIR:-$DATA_DIR/Qwen4-35B-A3B-NVFP4}"
    if [[ ! -f "$MODEL_DIR/config.json" ]]; then
      log "Downloading RadixArk/Qwen4-35B-A3B-NVFP4 into $MODEL_DIR ..."
      huggingface-cli download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir "$MODEL_DIR"
    fi
    resolve_chat_template_args "$MODEL_DIR"
    exec python3 -m sglang.launch_server \
      --model-path "$MODEL_DIR" \
      --served-model-name "$SERVED_MODEL_NAME" \
      --host "$HOST" --port "$PORT" \
      --tp 1 \
      --kv-cache-dtype bfloat16 \
      --mamba-ssm-dtype bfloat16 \
      --mem-fraction-static 0.90 \
      --context-length 16384 \
      --max-running-requests 128 \
      --chunked-prefill-size 512 \
      --schedule-policy lpm \
      --reasoning-parser qwen4 \
      --tool-call-parser qwen4 \
      --disable-multimodal \
      --trust-remote-code \
      --enable-metrics \
      --enable-cache-report \
      "${CHAT_TEMPLATE_ARGS[@]}"
    ;;

  qwen4-35b-a3b/rtx-5090-32gb/strata-voice-16x8k-fp16kv|\
  qwen4-35b-a3b/rtx-5090-32gb/strata-dedicated-6x131k|\
  qwen4-35b-a3b/rtx-5090-32gb/strata-w24-batch24|\
  qwen4-35b-a3b/rtx-pro-5000-48gb/strata-w24-batch24|\
  qwen4-35b-a3b/rtx-4090-48gb/strata-w24-batch24|\
  qwen4-35b-a3b/rtx-5070-ti-16gb-x2/strata-swarm-6x131k-pipedmtp|\
  qwen4-35b-a3b/cmp-170hx-64gb/strata-6x131k-fp16kv)
    STRATA_DIR="${STRATA_DIR:-/opt/strata}"
    STRATA_BIN="${STRATA_BIN:-$STRATA_DIR/build-q4lite/strata}"
    STRATA_DATA_DIR="${STRATA_DATA_DIR:-$DATA_DIR/qwen4-strata}"
    GGUF_DIR="${GGUF_DIR:-$DATA_DIR/qwen4-gguf/UD-IQ4_XS}"
    PLE_GGUF="${PLE_GGUF:-$GGUF_DIR/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf}"

    if [[ ! -f "$PLE_GGUF" ]]; then
      log "Downloading unsloth/Qwen4-35B-A3B-GGUF UD-IQ4_XS into $GGUF_DIR ..."
      huggingface-cli download unsloth/Qwen4-35B-A3B-GGUF \
        --include "UD-IQ4_XS/*" --local-dir "$DATA_DIR/qwen4-gguf"
    fi

    if [[ ! -d "$STRATA_DATA_DIR/pack-trunk40" ]]; then
      log "ERROR: Packed Strata weights missing at $STRATA_DATA_DIR/pack-trunk40 (mount or sync pre-packed volume)."
      exit 43
    fi

    # Single-GPU Strata MUST disable piped MTP (+16% solo speed) and omit multi-GPU split flags!
    GPU_LIST="${GPU_INDEX:-0}"
    MULTI_GPU_ARGS=""
    PARALLEL_SLOTS="6"
    MAX_CONTEXT="131072"
    KV_DTYPE="q4_0"
    VRAM_RESERVE_MIB="256"
    PREFILL_CHUNK="1024"
    export STRATA_PIPED_MTP=0

    case "$RECIPE_ID" in
      *rtx-5090-32gb/strata-voice-16x8k-fp16kv)
        PARALLEL_SLOTS="16"
        MAX_CONTEXT="8192"
        KV_DTYPE="fp16"
        PREFILL_CHUNK="512"
        ;;
      *rtx-5070-ti-16gb-x2*)
        export STRATA_PIPED_MTP=1
        GPU_LIST="0,1"
        MULTI_GPU_ARGS='"--layer-split", "22", "--split-device", "1", "--batch-mtp", "--batch-groups", "2",'
        PARALLEL_SLOTS="6"
        MAX_CONTEXT="131072"
        KV_DTYPE="q4_0"
        VRAM_RESERVE_MIB="192"
        ;;
      *cmp-170hx-64gb/strata-6x131k-fp16kv)
        KV_DTYPE="fp16"
        ;;
      *rtx-5090-32gb/strata-dedicated-6x131k)
        PARALLEL_SLOTS="6"
        MAX_CONTEXT="131072"
        KV_DTYPE="q4_0"
        ;;
      *)
        PARALLEL_SLOTS="24"
        MAX_CONTEXT="16384"
        KV_DTYPE="q4_0"
        ;;
    esac

    export STRATA_BATCH_SELF_COMMIT=0
    CFG_FILE="$(mktemp "${TMPDIR:-/tmp}/strata-worker-XXXXXX.json")"
    cat >"$CFG_FILE" <<EOF
{
  "exe": "${STRATA_BIN}",
  "cwd": "${STRATA_DATA_DIR}",
  "tokenizer": "${STRATA_DATA_DIR}/pack-trunk40/tokenizer",
  "model_name": "${SERVED_MODEL_NAME}",
  "answer_room": false,
  "allowed_hosts": ["*"],
  "args": [
    "--gpu", "${GPU_LIST}",
    ${MULTI_GPU_ARGS}
    "--pack", "${STRATA_DATA_DIR}/pack-trunk40",
    "--native", "${STRATA_DATA_DIR}/Qwen4-35B-A3B-UD-IQ4_XS-trunk40.gguf",
    "--ple-gguf", "${PLE_GGUF}",
    "--ple-io", "ram",
    "--kv", "${KV_DTYPE}",
    "--max-context", "${MAX_CONTEXT}",
    "--vram-reserve-mib", "${VRAM_RESERVE_MIB}",
    "--conversation-cache-mib", "12288",
    "--expert-profile", "${STRATA_DATA_DIR}/pack-trunk40/expert-profile-40x256.bin",
    "--expert-cache", "10240",
    "--mtp", "${STRATA_DATA_DIR}/mtp-rt-q4_0",
    "--mtp-hnorm", "stream",
    "--mtp-q4", "all",
    "--spec", "6",
    "--spec-min-p", "0.35",
    "--prefill", "${PREFILL_CHUNK}",
    "--serve"
  ]
}
EOF
    cd "$STRATA_DIR/terminal"
    exec python3 -m serve.server \
      --engine strata \
      --config "$CFG_FILE" \
      --host "$HOST" \
      --port "$PORT" \
      --parallel "$PARALLEL_SLOTS"
    ;;

  *)
    log "ERROR: Unsupported RECIPE_ID '$RECIPE_ID'. Check jerry-pools.json / recipes.json."
    exit 2
    ;;
esac
