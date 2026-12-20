#!/usr/bin/env bash
# Launch DeepSeek-V4.1-Flash-1214 (Smart-YAQA EXL3) via Docker on 2x DGX Sparks.
#
# Uses the unified vanilla ashhart/TensorFold @ 0d6f7697 + 14-patch engine
# (serve/env.spark.example), including native CUDA vision (patch 09),
# concurrent streaming smoothness, RoCE TD+inline, short-idx skip, DSML & v1.4.7
# backports (patches 10-14), and zero-rebuild memory reclaim defaults. Supports
# concurrent Stock + -Ablit serving in one rank pair when ABLIT_MODEL_DIR is set.
#
# Usage:
#   ./serve/run_rank.sh 1                 # on worker (rank 1)
#   ./serve/run_rank.sh 0                 # on head (rank 0)
#   ./serve/run_rank.sh 0 --check-aot     # emit aot-needs for this serving profile
#   ./serve/run_rank.sh 0 --dry-run       # print docker run command without starting
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RANK="${1:?usage: $0 0|1 [--dry-run|--check-aot]}"
MODE="${2:-}"
[[ "${RANK}" == "0" || "${RANK}" == "1" ]] || { echo "rank must be 0 or 1" >&2; exit 2; }

CONFIG="${CONFIG:-${SCRIPT_DIR}/spark.env}"
[[ -f "${CONFIG}" ]] || { echo "Missing ${CONFIG}. Copy serve/env.spark.example to serve/spark.env first." >&2; exit 2; }

# Preserve caller-supplied overrides (used by start.sh for rank 1 remote launch).
_ov_model="${MODEL_DIR:-}"
_ov_engram="${ENGRAM_DIR:-}"
_ov_assets="${ASSETS_DIR:-}"
_ov_prep="${PREPARED_DIR:-}"
_ov_state="${STATE_DIR:-}"
_ov_cache="${CACHE_DIR:-}"
_ov_hca="${NCCL_IB_HCA:-}"
_ov_roce_hca="${TF_TP_ROCE_HCA:-}"
_ov_master="${TF_TP_MASTER:-}"
_ov_ifname="${NCCL_SOCKET_IFNAME:-}"
_ov_ablit="${ABLIT_MODEL_DIR-__UNSET__}"
_ov_secret="${RANK_SECRET_FILE:-}"
_ov_seccomp="${SECCOMP_PROFILE:-}"
_ov_image="${IMAGE:-}"

set -a
# shellcheck disable=SC1090
source "${CONFIG}"
set +a

[[ -n "${_ov_model}" ]] && MODEL_DIR="${_ov_model}"
[[ -n "${_ov_engram}" ]] && ENGRAM_DIR="${_ov_engram}"
[[ -n "${_ov_assets}" ]] && ASSETS_DIR="${_ov_assets}"
[[ -n "${_ov_prep}" ]] && PREPARED_DIR="${_ov_prep}"
[[ -n "${_ov_state}" ]] && STATE_DIR="${_ov_state}"
[[ -n "${_ov_cache}" ]] && CACHE_DIR="${_ov_cache}"
[[ -n "${_ov_hca}" ]] && NCCL_IB_HCA="${_ov_hca}"
[[ -n "${_ov_roce_hca}" ]] && TF_TP_ROCE_HCA="${_ov_roce_hca}"
[[ -n "${_ov_master}" ]] && TF_TP_MASTER="${_ov_master}"
[[ -n "${_ov_ifname}" ]] && NCCL_SOCKET_IFNAME="${_ov_ifname}"
[[ "${_ov_ablit}" != "__UNSET__" ]] && ABLIT_MODEL_DIR="${_ov_ablit}"
[[ -n "${_ov_secret}" ]] && RANK_SECRET_FILE="${_ov_secret}"
[[ -n "${_ov_seccomp}" ]] && SECCOMP_PROFILE="${_ov_seccomp}"
[[ -n "${_ov_image}" ]] && IMAGE="${_ov_image}"
export MODEL_DIR ENGRAM_DIR ASSETS_DIR PREPARED_DIR STATE_DIR CACHE_DIR \
  NCCL_IB_HCA TF_TP_ROCE_HCA TF_TP_MASTER NCCL_SOCKET_IFNAME ABLIT_MODEL_DIR RANK_SECRET_FILE SECCOMP_PROFILE IMAGE

for key in IMAGE TF_TP_MASTER NCCL_SOCKET_IFNAME NCCL_IB_HCA MODEL_DIR ENGRAM_DIR ASSETS_DIR PREPARED_DIR STATE_DIR CACHE_DIR; do
  [[ -n "${!key:-}" ]] || { echo "Set ${key} in ${CONFIG}" >&2; exit 2; }
done

# When invoked directly (without start.sh auto-detection), refuse literal "auto"
# placeholders so TensorFold never tries to connect to hostname "auto".
for key in TF_TP_MASTER NCCL_SOCKET_IFNAME NCCL_IB_HCA; do
  if [[ "${!key}" == "auto" ]]; then
    echo "ERROR: ${key}=auto is only resolved by ./start.sh. Set an explicit value in ${CONFIG} for direct run_rank.sh / Docker Compose use." >&2
    exit 2
  fi
done

# Off-grid KV pool sizes under CUDA graphs can trigger MissingTritonVariant past 262,144 tokens.
POOL_CHECK="${TF_DSV41_POOL_TOKENS:-${TF_DSV41_CONTEXT:-1048576}}"
if [[ "${TF_DSV41_GRAPHS:-1}" == "1" ]] && (( POOL_CHECK % 4096 != 0 )); then
  echo "ERROR: TF_DSV41_POOL_TOKENS (${POOL_CHECK}) must be a multiple of 4096 when TF_DSV41_GRAPHS=1 (e.g. 4194304)." >&2
  exit 2
fi

# Collect engine/fabric env vars cleanly (deduplicated; rank-specific TF_TP_* set below).
envs=()
run_envs=()
while IFS='=' read -r key value; do
  case "${key}" in
    TF_DSV41_THINKING|TF_DSV41_VISION_MAX_IMAGES|TF_DSV41_VISION_IMAGE_TOKENS|TF_DSV41_VISION_IMAGE_CACHE_MIB|TF_TP_WORLD|TF_TP_RANK|TF_TP_DEVICE|TF_TP_MASTER|TF_TP_PORT|TF_TP_ROCE_HCA|TF_TP_KERNEL_IMAGE|TF_DSV41_ABLIT_PACK|TF_RANK_SECRET_FILE|TF_COMM_BACKEND)
      continue
      ;;
    TF_DSV41_*|TF_TP_*|NCCL_*|TF_EXPERIMENTAL|TENSORFOLD_TOOL_GRAMMAR|TF_DRAIN_S|TF_SSE_KEEPALIVE_S|HF_HUB_OFFLINE)
      envs+=(-e "${key}=${value}")
      ;;
    TF_CUDA_CARVEOUT*|TF_DRM_CARD|TF_SSE_PACE|MALLOC_ARENA_MAX|MALLOC_MMAP_THRESHOLD_|MALLOC_TRIM_THRESHOLD_)
      run_envs+=(-e "${key}=${value}")
      ;;
  esac
done < <(env | LC_ALL=C sort)

FOLLOWER_BIN="${FOLLOWER_BIN:-tf-dsv41}"
AOT_BIN="${AOT_BIN:-tf-dsv41-assets}"
SECCOMP_PROFILE="${SECCOMP_PROFILE:-${SCRIPT_DIR}/seccomp-io-uring.json}"
RANK_SECRET_FILE="${RANK_SECRET_FILE:-${STATE_DIR}/rank-secret}"

if [[ "${MODE}" == "--check-aot" ]]; then
  mkdir -p "${STATE_DIR}"
  exec docker run --rm --init \
    -v "${ASSETS_DIR}:/assets:ro" \
    -v "${STATE_DIR}:/state" \
    "${envs[@]}" \
    -e TF_TP_WORLD=2 \
    -e "TF_TP_RANK=${RANK}" \
    "${IMAGE}" \
    "${AOT_BIN}" aot-needs /assets/sigs.json "/state/aot-needs-r${RANK}.json"
fi

args=(
  docker run --rm --init
  --name "tensorfold-zig-r${RANK}"
  --gpus all
  --ipc=host
  --network host
  --device /dev/infiniband
  --ulimit memlock=-1
  --ulimit stack=67108864
  --cap-add IPC_LOCK
)

if [[ "${SECCOMP_IO_URING:-1}" == "1" && -n "${SECCOMP_PROFILE}" ]]; then
  if [[ "${MODE}" == "--dry-run" || -s "${SECCOMP_PROFILE}" ]]; then
    args+=(--security-opt "seccomp=${SECCOMP_PROFILE}")
  fi
fi

args+=(
  -v "${MODEL_DIR}:/model:ro"
  -v "${ENGRAM_DIR}:/engram:ro"
  -v "${ASSETS_DIR}:/assets:ro"
  -v "${PREPARED_DIR}:/prepared"
  -v "${STATE_DIR}:/state"
  -v "${STATE_DIR}/sessions:/sessions"
  -v "${CACHE_DIR}:/cache"
)

# Multi-host TensorFold bootstrap requires a shared mode-0600 rank secret on both ranks.
if [[ -n "${RANK_SECRET_FILE}" && ( "${MODE}" == "--dry-run" || -s "${RANK_SECRET_FILE}" ) ]]; then
  args+=(-v "${RANK_SECRET_FILE}:/run/secrets/rank-secret:ro" -e TF_RANK_SECRET_FILE=/run/secrets/rank-secret)
fi

args+=("${envs[@]}" "${run_envs[@]}")

if [[ "${TF_CUDA_CARVEOUT:-0}" == "1" && "${TF_CUDA_CARVEOUT_SOURCE:-drm}" == "drm" ]]; then
  drm_card="${TF_DRM_CARD:-/dev/dri/card0}"
  if [[ "${MODE}" == "--dry-run" || -e "${drm_card}" ]]; then
    args+=(--device "${drm_card}")
  fi
fi

if [[ -n "${ABLIT_MODEL_DIR:-}" ]]; then
  if [[ "${MODE}" != "--dry-run" ]]; then
    [[ -d "${ABLIT_MODEL_DIR}" && "${ABLIT_MODEL_DIR}" != "${MODEL_DIR}" ]] || {
      echo "Invalid ABLIT_MODEL_DIR=${ABLIT_MODEL_DIR}" >&2
      exit 2
    }
  fi
  args+=(-v "${ABLIT_MODEL_DIR}:/model-ablit:ro" -e TF_DSV41_ABLIT_PACK=/model-ablit)
fi

args+=(
  -e TF_TP_WORLD=2
  -e "TF_TP_RANK=${RANK}"
  -e TF_TP_DEVICE=0
  -e "TF_TP_MASTER=${TF_TP_MASTER}"
  -e "TF_TP_PORT=${TF_TP_PORT:-29571}"
  -e "TF_TP_ROCE_HCA=${TF_TP_ROCE_HCA:-${NCCL_IB_HCA}}"
  -e "TF_COMM_BACKEND=${TF_COMM_BACKEND:-roce}"
  -e TF_TP_KERNEL_IMAGE=/opt/tensorfold/share/tp_mailbox.fatbin
  "${IMAGE}"
)

if [[ "${RANK}" == "0" ]]; then
  args+=(
    tensorfold-dsv41 serve /model
    --host "${HOST:-0.0.0.0}"
    --port "${PORT:-8888}"
    --parallel "${TF_DSV41_SLOTS:-8}"
    --context "${TF_DSV41_CONTEXT:-1048576}"
    --name "${MODEL_NAME:-DeepSeek-V4.1-Flash-1214}"
    --max-tokens "${MAX_TOKENS:-262144}"
    --top-p "${TOP_P:-0.95}"
  )
  if [[ "${TF_DSV41_THINKING:-1}" == "0" ]]; then
    args+=(--no-thinking)
  elif [[ -n "${REASONING_EFFORT:-}" ]]; then
    args+=(--reasoning-effort "${REASONING_EFFORT}")
  fi
  if [[ "${TF_DSV41_IMAGES:-0}" == "native" ]]; then
    args+=(
      --vision
      --vision-max-images "${TF_DSV41_VISION_MAX_IMAGES:-16}"
      --vision-image-tokens "${TF_DSV41_VISION_IMAGE_TOKENS:-4096}"
      --vision-image-cache-mib "${TF_DSV41_VISION_IMAGE_CACHE_MIB:-512}"
    )
  fi
else
  args+=("${FOLLOWER_BIN}" follow /model /assets)
fi

if [[ "${MODE}" == "--dry-run" ]]; then
  printf '%q ' "${args[@]}"
  printf '\n'
  exit 0
fi

mkdir -p "${PREPARED_DIR}" "${STATE_DIR}/sessions" "${CACHE_DIR}"
exec "${args[@]}"
