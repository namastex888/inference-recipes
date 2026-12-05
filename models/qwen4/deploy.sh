#!/usr/bin/env bash
# One-command Qwen4-35B-A3B consumer GPU deployer.
# Detects GPUs via nvidia-smi, loads a verified pure-BF16/FP16-KV profile under
# gpus/<slug>/, verifies patches when using SGLang on SM89, and launches Strata,
# SGLang, or llama.cpp.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPU_SLUG="${GPU_SLUG:-auto}"
PROFILE_NAME="${PROFILE_NAME:-default}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
SERVED_MODEL_NAME_OVERRIDE=""
APPLY_PATCHES="1"
DRY_RUN="0"

# Engine-specific paths
MODEL_DIR="${MODEL_DIR:-}"           # SGLang NVFP4 dir OR GGUF shard-1 path (llama.cpp)
VENV_DIR="${VENV_DIR:-}"             # Python venv for Strata terminal/serve or SGLang
SGLANG_SRC="${SGLANG_SRC:-}"         # Optional SGLang PR #55182 source checkout (python/ added to PYTHONPATH)
STRATA_DIR="${STRATA_DIR:-}"         # Strata checkout dir (contains build-q4lite/strata + terminal/)
STRATA_BIN="${STRATA_BIN:-}"         # Override path to strata q4_lite binary
STRATA_DATA_DIR="${STRATA_DATA_DIR:-}" # Directory with pack-trunk40/, trunk40.gguf, mtp-rt-q4_0/
PLE_GGUF="${PLE_GGUF:-}"             # Path to original shard 2 (*-00002-of-00002.gguf) for Strata PLE
LLAMA_BIN="${LLAMA_BIN:-}"           # Path to llama-server binary (for llama profiles)

usage() {
  cat <<EOF
Usage: ./deploy.sh [options]

Common Options:
  --gpu SLUG                 GPU profile folder under gpus/ (default: auto-detect)
  --profile NAME             Profile under gpus/<slug>/ (default: default)
                             rtx-4060-ti-16gb-x2 profiles:
                               - default / strata-262k-mtp-pipe2      (Strata 262k FP16 KV, 127 tok/s med / 145 peak c=1)
                               - strata-swarm-6x131k-pipedmtp         (Strata 6x131K adaptive swarm + piped MTP, 122 c=1 / 293 c=5)
                               - strata-batch8-32k                    (Strata 8x32k FP16 KV, 359 tok/s @ c=8)
                               - strata-batch4-64k                    (Strata 4x64k FP16 KV, 235 tok/s @ c=4)
                               - strata-batch8-64k-int8kv             (Strata 8x64k INT8 KV + piped MTP, 427.1 peak @ c=8)
                               - strata-w16-batch32                   (Strata build-w16 adaptive 144 c=1 <-> 560.1 peak @ c=32)
                               - strata-w24-batch48                   (Strata patched build-w24 48x8K Q4_0 KV, 585.6 peak @ c=32..48)
                               - sglang-swarm-vision-hicache-s16      (SGLang multimodal swarm: 5-PNG Vision + 87K VRAM + 354K HiCache + LPM)
                               - sglang-maxtps-s64                    (SGLang FP8 KV s64 record: 837.9 E2E / 924.59 peak @ c=64)
                               - sglang-131k-nvfp4-s32                (SGLang NVFP4 TP2 pure BF16 KV, 588.6 tok/s @ c=32)
                               - sglang-131k-nvfp4-s16                (SGLang NVFP4 TP2 131k pure BF16 KV admission-verified)
                               - llama-262k-tensor-mtp                (llama.cpp 262k F16 KV reference)
  --served-model-name NAME   OpenAI served model ID (default: Qwen/Qwen4-35B-A3B)
  --host ADDR                Bind host (default: 127.0.0.1)
  --port PORT                Bind port (default: 8000)
  --no-patch                 Check SGLang SM89 patches without applying them
  --dry-run                  Print detected GPU, profile, and exact launch command without starting
  -h, --help                 Show this help

Strata Profile Options:
  --strata-dir PATH          Path to Strata qwen4-opt checkout (has terminal/ and build-q4lite/strata)
  --strata-bin PATH          Explicit path to compiled q4_lite strata binary
  --strata-data-dir PATH     Directory holding pack-trunk40/, Qwen4-35B-A3B-UD-IQ4_XS-trunk40.gguf, mtp-rt-q4_0/
  --ple-gguf PATH            Path to UD-IQ4_XS-00002-of-00002.gguf (20B PLE n-gram table)
  --venv PATH                Python virtualenv (or python3 on PATH)

SGLang Profile Options:
  --model-dir PATH           Path to RadixArk/Qwen4-35B-A3B-NVFP4 checkpoint directory
  --venv PATH                Path to SGLang Python virtualenv
  --sglang-src PATH          Optional SGLang Qwen4 source checkout (adds <path>/python to PYTHONPATH)

llama.cpp Profile Options:
  --model-dir PATH           Path to Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
  --llama-bin PATH           Path to llama-server binary (b12977+)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU_SLUG="$2"; shift 2 ;;
    --profile) PROFILE_NAME="$2"; shift 2 ;;
    --served-model-name) SERVED_MODEL_NAME_OVERRIDE="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --venv) VENV_DIR="$2"; shift 2 ;;
    --sglang-src) SGLANG_SRC="$2"; shift 2 ;;
    --strata-dir) STRATA_DIR="$2"; shift 2 ;;
    --strata-bin) STRATA_BIN="$2"; shift 2 ;;
    --strata-data-dir) STRATA_DATA_DIR="$2"; shift 2 ;;
    --ple-gguf) PLE_GGUF="$2"; shift 2 ;;
    --llama-bin) LLAMA_BIN="$2"; shift 2 ;;
    --no-patch) APPLY_PATCHES="0"; shift ;;
    --dry-run) DRY_RUN="1"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

detect_gpu_slug() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "unknown"
    return
  fi
  local count name vram
  count="$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l | tr -d ' ')"
  name="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 | tr '[:upper:]' '[:lower:]')"
  vram="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
  if [[ "$name" == *"4060 ti"* && "$vram" -ge 15000 && "$count" -eq 2 ]]; then
    echo "rtx-4060-ti-16gb-x2"
  else
    echo "custom-${count}x"
  fi
}

if [[ "$GPU_SLUG" == "auto" ]]; then
  GPU_SLUG="$(detect_gpu_slug)"
fi

GPU_DIR="$ROOT/gpus/$GPU_SLUG"
if [[ ! -d "$GPU_DIR" ]]; then
  echo "No verified profile folder found for '$GPU_SLUG' under $ROOT/gpus/." >&2
  echo "Available GPU folders:" >&2
  ls -1 "$ROOT/gpus/" >&2
  exit 1
fi

if [[ "$PROFILE_NAME" == "default" ]]; then
  PROFILE_FILE="$GPU_DIR/profile-default.env"
else
  PROFILE_FILE="$GPU_DIR/profile-${PROFILE_NAME}.env"
fi

if [[ ! -f "$PROFILE_FILE" ]]; then
  echo "Profile file not found: $PROFILE_FILE" >&2
  echo "Available profiles in $GPU_DIR:" >&2
  ls -1 "$GPU_DIR"/profile-*.env >&2
  exit 1
fi

# shellcheck disable=SC1090
source "$PROFILE_FILE"

if [[ -n "$SERVED_MODEL_NAME_OVERRIDE" ]]; then
  SERVED_MODEL_NAME="$SERVED_MODEL_NAME_OVERRIDE"
fi

echo "=== Qwen4-35B-A3B Consumer GPU Deployer ==="
echo "  GPU slug : $GPU_SLUG"
echo "  Profile  : $PROFILE_NAME ($PROFILE_DESC)"
echo "  Engine   : $ENGINE"
echo "  Bind     : http://$HOST:$PORT/v1"
echo "  Model ID : $SERVED_MODEL_NAME"

case "$ENGINE" in
  strata)
    if [[ -z "$STRATA_DIR" || -z "$STRATA_DATA_DIR" || -z "$PLE_GGUF" ]]; then
      echo "Error: Strata profiles require --strata-dir, --strata-data-dir, and --ple-gguf." >&2
      exit 2
    fi
    STRATA_BUILD_SUBDIR="${STRATA_BUILD_DIR:-build-q4lite}"
    STRATA_BIN="${STRATA_BIN:-$STRATA_DIR/$STRATA_BUILD_SUBDIR/strata}"
    PY="${VENV_DIR:+$VENV_DIR/bin/python}"
    PY="${PY:-python3}"

    EXTRA_ARGS=()
    if [[ "${PIPELINE_WINDOWS:-0}" != "0" ]]; then
      EXTRA_ARGS+=("\"--pipeline-windows\", \"${PIPELINE_WINDOWS}\",")
    fi
    if [[ "${BATCH_MTP:-0}" == "1" ]]; then
      EXTRA_ARGS+=("\"--batch-mtp\",")
    fi
    if [[ -n "${BATCH_GROUPS:-}" ]]; then
      EXTRA_ARGS+=("\"--batch-groups\", \"${BATCH_GROUPS}\",")
    fi

    EXTRA_ENV=()
    if [[ "${PIPED_MTP:-0}" == "1" ]]; then
      EXTRA_ENV+=("STRATA_PIPED_MTP=1")
    fi
    if [[ -n "${BATCH_SELF_COMMIT:-}" ]]; then
      EXTRA_ENV+=("STRATA_BATCH_SELF_COMMIT=${BATCH_SELF_COMMIT}")
    fi

    ALLOWED_HOSTS_LINE=""
    if [[ -n "${ALLOWED_HOSTS:-}" ]]; then
      ALLOWED_HOSTS_LINE="  \"allowed_hosts\": ${ALLOWED_HOSTS},"
    fi

    CFG_JSON="$(cat <<EOF
{
  "exe": "${STRATA_BIN}",
  "cwd": "${STRATA_DATA_DIR}",
  "tokenizer": "${STRATA_DATA_DIR}/pack-trunk40/tokenizer",
  "model_name": "${SERVED_MODEL_NAME}",
  "answer_room": ${ANSWER_ROOM:-false},
${ALLOWED_HOSTS_LINE:+$ALLOWED_HOSTS_LINE
}  "args": [
    "--gpu", "${GPU_LIST}",
    "--layer-split", "${LAYER_SPLIT}",
    "--split-device", "${SPLIT_DEVICE}",
    ${EXTRA_ARGS[*]:-}
    "--pack", "${STRATA_DATA_DIR}/pack-trunk40",
    "--native", "${STRATA_DATA_DIR}/Qwen4-35B-A3B-UD-IQ4_XS-trunk40.gguf",
    "--ple-gguf", "${PLE_GGUF}",
    "--ple-io", "${PLE_IO}",
    "--kv", "${KV_DTYPE}",
    "--max-context", "${MAX_CONTEXT}",
    "--vram-reserve-mib", "${VRAM_RESERVE_MIB}",
    "--expert-profile", "${STRATA_DATA_DIR}/pack-trunk40/expert-profile-40x256.bin",
    "--expert-cache", "${EXPERT_CACHE}",
    "--mtp", "${STRATA_DATA_DIR}/mtp-rt-q4_0",
    "--mtp-hnorm", "${MTP_HNORM}",
    "--mtp-q4", "${MTP_Q4}",
    "--spec", "${SPEC_WINDOW}",
    "--spec-min-p", "${SPEC_MIN_P}",
    "--prefill", "${PREFILL_CHUNK}",
    "--serve"
  ]
}
EOF
)"
    SRV_CMD=("$PY" -m serve.server --engine strata --config "<generated-config.json>" --host "$HOST" --port "$PORT")
    if [[ "${PARALLEL_SLOTS:-1}" -gt 1 ]]; then
      SRV_CMD+=(--parallel "${PARALLEL_SLOTS}")
    fi

    if [[ "$DRY_RUN" == "1" ]]; then
      echo ""
      if [[ "${#EXTRA_ENV[@]}" -gt 0 ]]; then
        echo "Environment:"
        printf '  %s\n' "${EXTRA_ENV[@]}"
        echo ""
      fi
      echo "Generated Strata config:"
      echo "$CFG_JSON"
      echo ""
      echo "Command (from $STRATA_DIR/terminal):"
      printf '  %q' "${SRV_CMD[@]}"
      echo ""
      exit 0
    fi

    CFG_FILE="$(mktemp "${TMPDIR:-/tmp}/strata-qwen4-XXXXXX.json")"
    printf '%s\n' "$CFG_JSON" > "$CFG_FILE"
    trap 'rm -f "$CFG_FILE"' EXIT
    for kv in "${EXTRA_ENV[@]}"; do
      export "$kv"
    done
    cd "$STRATA_DIR/terminal"
    RUN_CMD=("$PY" -m serve.server --engine strata --config "$CFG_FILE" --host "$HOST" --port "$PORT")
    if [[ "${PARALLEL_SLOTS:-1}" -gt 1 ]]; then
      RUN_CMD+=(--parallel "${PARALLEL_SLOTS}")
    fi
    exec "${RUN_CMD[@]}"
    ;;

  sglang)
    if [[ -z "$MODEL_DIR" || -z "$VENV_DIR" ]]; then
      echo "Error: SGLang profiles require --model-dir and --venv." >&2
      exit 2
    fi
    PATCH_TARGET="${SGLANG_SRC:-$VENV_DIR}"
    if [[ "${NEEDS_SM89_PATCHES:-0}" == "1" ]]; then
      if [[ "$DRY_RUN" == "1" ]]; then
        echo "[check] SM89 SGLang patches required (patches/sglang-sm89/apply_patches.py --sglang-src $PATCH_TARGET)"
      elif [[ "$APPLY_PATCHES" == "0" ]]; then
        python3 "$ROOT/patches/sglang-sm89/apply_patches.py" --sglang-src "$PATCH_TARGET" --check
      else
        python3 "$ROOT/patches/sglang-sm89/apply_patches.py" --sglang-src "$PATCH_TARGET"
      fi
    fi

    CMD=(
      "$VENV_DIR/bin/python" -m sglang.launch_server
      --model-path "$MODEL_DIR"
      --served-model-name "$SERVED_MODEL_NAME"
      --trust-remote-code
      --host "$HOST"
      --port "$PORT"
      --tp "$TP_SIZE"
      --quantization "$QUANTIZATION"
      --kv-cache-dtype "$KV_CACHE_DTYPE"
      --mamba-ssm-dtype "$MAMBA_SSM_DTYPE"
      --context-length "$CONTEXT_LENGTH"
      --mem-fraction-static "$MEM_FRACTION_STATIC"
      --max-running-requests "$MAX_RUNNING_REQUESTS"
      --chunked-prefill-size "$CHUNKED_PREFILL_SIZE"
      --max-prefill-tokens "$MAX_PREFILL_TOKENS"
      --reasoning-parser "$REASONING_PARSER"
      --tool-call-parser "$TOOL_CALL_PARSER"
      --enable-metrics
      --enable-cache-report
    )
    if [[ -n "${CUDA_GRAPH_BS_DECODE:-}" ]]; then
      # shellcheck disable=SC2206
      BS_ARR=($CUDA_GRAPH_BS_DECODE)
      CMD+=(--cuda-graph-bs-decode "${BS_ARR[@]}")
    elif [[ -n "${CUDA_GRAPH_MAX_BS_DECODE:-}" ]]; then
      CMD+=(--cuda-graph-max-bs-decode "$CUDA_GRAPH_MAX_BS_DECODE")
    fi
    if [[ "${DISABLE_PREFILL_CUDA_GRAPH:-0}" == "1" ]]; then
      CMD+=(--disable-prefill-cuda-graph)
    fi
    if [[ "${DISABLE_RADIX_CACHE:-0}" == "1" ]]; then
      CMD+=(--disable-radix-cache)
    fi
    if [[ "${DISABLE_MULTIMODAL:-0}" == "1" ]]; then
      CMD+=(--disable-multimodal)
    fi
    if [[ "${DISABLE_CUSTOM_ALL_REDUCE:-0}" == "1" ]]; then
      CMD+=(--disable-custom-all-reduce)
    fi
    if [[ -n "${SCHEDULE_POLICY:-}" ]]; then
      CMD+=(--schedule-policy "$SCHEDULE_POLICY")
    fi
    if [[ -n "${SCHEDULE_CONSERVATIVENESS:-}" ]]; then
      CMD+=(--schedule-conservativeness "$SCHEDULE_CONSERVATIVENESS")
    fi
    if [[ -n "${MAMBA_RADIX_CACHE_STRATEGY:-}" ]]; then
      CMD+=(--mamba-radix-cache-strategy "$MAMBA_RADIX_CACHE_STRATEGY")
    fi
    if [[ -n "${MAX_MAMBA_CACHE_SIZE:-}" ]]; then
      CMD+=(--max-mamba-cache-size "$MAX_MAMBA_CACHE_SIZE")
    fi
    if [[ "${ENABLE_HICACHE:-0}" == "1" ]]; then
      CMD+=(--enable-hierarchical-cache)
      [[ -n "${HICACHE_SIZE:-}" ]] && CMD+=(--hicache-size "$HICACHE_SIZE")
      [[ -n "${HICACHE_WRITE_POLICY:-}" ]] && CMD+=(--hicache-write-policy "$HICACHE_WRITE_POLICY")
    fi

    SGLANG_EXTRA_ENV=()
    if [[ "${MAMBA_HOST_ONLY_CHECKPOINT:-0}" == "1" ]]; then
      SGLANG_EXTRA_ENV+=("SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1")
    fi
    if [[ "${MAMBA_SKIP_DECODE_LOCK:-0}" == "1" ]]; then
      SGLANG_EXTRA_ENV+=("SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1")
    fi

    if [[ "$DRY_RUN" == "1" ]]; then
      echo ""
      echo "Environment:"
      echo "  TRITON_NO_PDL=1"
      echo "  NCCL_P2P_DISABLE=1"
      echo "  SGLANG_ENABLE_POST_CAPTURE_KV_SIZING=0"
      echo "  SGLANG_QSA_TRITON_PACKED=1"
      for kv in "${SGLANG_EXTRA_ENV[@]}"; do
        echo "  $kv"
      done
      [[ -n "$SGLANG_SRC" ]] && echo "  PYTHONPATH=$SGLANG_SRC/python"
      echo ""
      echo "Command:"
      printf '  %q' "${CMD[@]}"
      echo ""
      exit 0
    fi

    export PATH="$VENV_DIR/bin:/usr/local/cuda/bin:$PATH"
    [[ -n "$SGLANG_SRC" ]] && export PYTHONPATH="$SGLANG_SRC/python:${PYTHONPATH:-}"
    # NOTE: Do NOT export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (+0.43 GB/GPU overhead on SM89).
    export TRITON_NO_PDL=1
    export NCCL_P2P_DISABLE=1
    export SGLANG_ENABLE_POST_CAPTURE_KV_SIZING=0
    export SGLANG_QSA_TRITON_PACKED=1
    for kv in "${SGLANG_EXTRA_ENV[@]}"; do
      export "$kv"
    done
    exec "${CMD[@]}"
    ;;

  llama)
    if [[ -z "$MODEL_DIR" || -z "$LLAMA_BIN" ]]; then
      echo "Error: llama.cpp profiles require --model-dir (shard-1 GGUF path) and --llama-bin." >&2
      exit 2
    fi
    CMD=(
      "$LLAMA_BIN"
      --host "$HOST"
      --port "$PORT"
      --alias "$SERVED_MODEL_NAME"
      -m "$MODEL_DIR"
      --device "$DEVICES"
      --split-mode "$SPLIT_MODE"
      --tensor-split "$TENSOR_SPLIT"
      -ngl 999
      -ot "per_layer_token_embd=CPU"
      --load-mode none --lazy-mode off
      --fit off
      -fa on
      --kv-unified
      -ctk f16 -ctv f16
      -c "$CTX_SIZE"
      -np "$PARALLEL_SLOTS"
      -b "$BATCH_SIZE" -ub "$UBATCH_SIZE"
      -t "$THREADS"
      --spec-type draft-mtp
      --spec-draft-n-max "$DRAFT_N_MAX"
      --spec-draft-n-ubatch "$DRAFT_UBATCH"
      --spec-draft-p-min 0.0
      -ctkd f16 -ctvd f16
      --reasoning on
      --reasoning-format deepseek
      --reasoning-preserve
      --metrics
    )
    if [[ "$DRY_RUN" == "1" ]]; then
      echo ""
      echo "Environment:"
      echo "  CUDA_SCALE_LAUNCH_QUEUES=4x"
      echo "  NCCL_P2P_DISABLE=1"
      echo ""
      echo "Command:"
      printf '  %q' "${CMD[@]}"
      echo ""
      exit 0
    fi
    export CUDA_SCALE_LAUNCH_QUEUES=4x
    export NCCL_P2P_DISABLE=1
    exec "${CMD[@]}"
    ;;

  *)
    echo "Unsupported ENGINE='$ENGINE' in $PROFILE_FILE" >&2
    exit 1
    ;;
esac
