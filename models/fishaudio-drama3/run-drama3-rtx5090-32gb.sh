#!/usr/bin/env bash
# Turnkey 1x RTX 5090 32GB (sm_120) launcher for Fish Audio Drama 3 INT4 via SGLang-Omni
# License scope: Fish Audio Community License v1.0 Section III(c)(1) — first-party assistant voice ONLY.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROFILE="${1:-${SCRIPT_DIR}/profile-sglang-omni-rtx5090-32gb.env}"
# shellcheck source=/dev/null
source "${PROFILE}"

if [[ "${ALEX_PUBLIC_TTS_RESALE_BLOCKED:-0}" != "1" ]]; then
  echo "ERROR: Refusing to launch without ALEX_PUBLIC_TTS_RESALE_BLOCKED=1 (Fish Audio Community License v1.0 Section III(c))." >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES="${DRAMA3_CUDA_VISIBLE_DEVICES:-0}"
export PATH="/opt/sglang/bin:/usr/local/bin:${PATH}"

exec sgl-omni serve \
  --model-path "${DRAMA3_MODEL_PATH:-fishaudio/drama-3-int4}" \
  --host "${DRAMA3_HOST:-127.0.0.1}" \
  --port "${DRAMA3_PORT:-8102}" \
  --preprocessing.total_reserve_bytes "${DRAMA3_PREPROC_RESERVE:-2GiB}" \
  --preprocessing.factory.reference_encode_graph_max_seconds "${DRAMA3_PREPROC_REF_GRAPH_MAX_S:-0}" \
  --tts_engine.gpu_memory_fraction "${DRAMA3_ENGINE_GPU_MEM_FRACTION:-0.75}" \
  --tts_engine.factory.max_running_requests "${DRAMA3_MAX_RUNNING_REQUESTS:-16}" \
  --tts_engine.factory.max_new_tokens "${DRAMA3_MAX_NEW_TOKENS:-1024}" \
  --vocoder.gpu_memory_fraction "${DRAMA3_VOCODER_GPU_MEM_FRACTION:-0.15}" \
  --vocoder.factory.stream_slot_count "${DRAMA3_VOCODER_STREAM_SLOT_COUNT:-32}" \
  --vocoder.factory.non_streaming_cuda_graph_max_frames "${DRAMA3_VOCODER_NON_STREAM_GRAPH_MAX_FRAMES:-0}"
