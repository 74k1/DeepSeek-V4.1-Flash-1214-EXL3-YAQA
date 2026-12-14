#!/usr/bin/env bash
# One-click two-DGX-Spark installer & launcher for DeepSeek-V4.1-Flash-1214 (Smart-YAQA EXL3).
#
# Run on the head Spark (rank 0) with key-based SSH to the worker Spark (rank 1):
#   WORKER=user@192.168.100.11 ./start.sh
#
# Options:
#   ./start.sh                    Prepare both Sparks (idempotent) and start rank 1 + rank 0
#   ./start.sh restart            Stop existing containers on both Sparks, then start cleanly
#   ./start.sh --prepare-only     Download/verify pack, pack 1214 Engram, build/sync image & assets
#   ./start.sh --with-ablit       Also fetch & graft the isolated 104-tensor 1214 wo_b overlay
#   ./start.sh --skip-prepare     Skip weight/image sync and launch containers immediately
#   DRY_RUN=1 ./start.sh          Print every step and docker command without changing anything
#   FOREGROUND=1 ./start.sh       Keep rank 0 attached to the terminal (for systemd)
#
# Optional env overrides:
#   CONFIG=serve/spark.env        Override config file (auto-created from serve/env.spark.example)
#   ENGINE_PROFILE=mia|jayleaton  Default: mia (MiaAI-Lab 0001-0074 wins over TensorFold 83b5b7f1)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
cd "${ROOT_DIR}"

# Preserve caller-supplied env overrides across sourcing serve/spark.env.
_cli_worker="${WORKER:-}"
_cli_fabric_peer="${FABRIC_PEER:-}"
_cli_image="${IMAGE:-}"
_cli_profile="${ENGINE_PROFILE:-}"
_cli_vision="${VISION_SIDECAR:-}"

CONFIG="${CONFIG:-${ROOT_DIR}/serve/spark.env}"
MODE="start"
PREPARE_ONLY=0
SKIP_PREPARE=0
WITH_ABLIT=0
DRY_RUN="${DRY_RUN:-0}"
FOREGROUND="${FOREGROUND:-0}"
WAIT_TIMEOUT="${WAIT_TIMEOUT:-1200}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    restart) MODE="restart"; shift ;;
    --prepare-only) PREPARE_ONLY=1; shift ;;
    --skip-prepare) SKIP_PREPARE=1; shift ;;
    --with-ablit) WITH_ABLIT=1; shift ;;
    --config) CONFIG="$2"; shift 2 ;;
    -h|--help)
      awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ ! -f "${CONFIG}" ]]; then
  if [[ "${_cli_profile}" == "jayleaton" ]]; then
    template="${ROOT_DIR}/serve/env.jayleaton.example"
  else
    template="${ROOT_DIR}/serve/env.spark.example"
  fi
  if [[ "${DRY_RUN}" == "1" ]]; then
    CONFIG="${template}"
  else
    cp "${template}" "${CONFIG}"
    printf '[dsq] Created %s from %s\n' "${CONFIG}" "${template}"
  fi
fi

set -a
# shellcheck disable=SC1090
source "${CONFIG}"
set +a

[[ -n "${_cli_worker}" ]] && WORKER="${_cli_worker}"
[[ -n "${_cli_fabric_peer}" ]] && FABRIC_PEER="${_cli_fabric_peer}"
[[ -n "${_cli_image}" ]] && IMAGE="${_cli_image}"
[[ -n "${_cli_profile}" ]] && ENGINE_PROFILE="${_cli_profile}"
[[ -n "${_cli_vision}" ]] && VISION_SIDECAR="${_cli_vision}"
if [[ "${WITH_ABLIT}" == "1" && -z "${ABLIT_MODEL_DIR:-}" ]]; then
  ABLIT_MODEL_DIR="${DATA_ROOT}/models/ablit"
fi
export WORKER FABRIC_PEER IMAGE ENGINE_PROFILE VISION_SIDECAR ABLIT_MODEL_DIR

# shellcheck source=serve/nodes.sh
source "${ROOT_DIR}/serve/nodes.sh"

require_worker
detect_cx7_link

# Enforce 4096-aligned KV pool when CUDA graphs are enabled (MiaAI-Lab #65/#63).
POOL_CHECK="${TF_DSV41_POOL_TOKENS:-${TF_DSV41_CONTEXT:-1048576}}"
if [[ "${TF_DSV41_GRAPHS:-1}" == "1" ]] && (( POOL_CHECK % 4096 != 0 )); then
  die "TF_DSV41_POOL_TOKENS (${POOL_CHECK}) must be a multiple of 4096 when TF_DSV41_GRAPHS=1 (e.g. 2097152)."
fi

WORKER_DATA_ROOT="${WORKER_DATA_ROOT:-${DATA_ROOT}}"
WORKER_MODEL_DIR="${WORKER_MODEL_DIR:-${WORKER_DATA_ROOT}/models/stock}"
WORKER_ENGRAM_DIR="${WORKER_ENGRAM_DIR:-${WORKER_DATA_ROOT}/engram/rank-1}"
WORKER_ASSETS_DIR="${WORKER_ASSETS_DIR:-${WORKER_DATA_ROOT}/assets}"
WORKER_PREPARED_DIR="${WORKER_PREPARED_DIR:-${WORKER_DATA_ROOT}/prepared/rank-1}"
WORKER_STATE_DIR="${WORKER_STATE_DIR:-${WORKER_DATA_ROOT}/state/rank-1}"
WORKER_CACHE_DIR="${WORKER_CACHE_DIR:-${WORKER_DATA_ROOT}/cache/rank-1}"
WORKER_ABLIT_DIR="${WORKER_ABLIT_DIR:-${WORKER_DATA_ROOT}/models/ablit}"

RANK_SECRET_LOCAL="${STATE_DIR}/rank-secret"
RANK_SECRET_WORKER="${WORKER_STATE_DIR}/rank-secret"
SECCOMP_LOCAL="${ROOT_DIR}/serve/seccomp-io-uring.json"
SECCOMP_WORKER="${WORKER_STATE_DIR}/seccomp-io-uring.json"

log "DeepSeek-V4.1-Flash-1214 (Smart-YAQA 2.86 bpw) | profile=${ENGINE_PROFILE:-mia} | head=${HEAD_ADDR} (${HEAD_DEV}/${HEAD_HCA}) <-> worker=${WORKER}"

if [[ "${MODE}" == "restart" ]]; then
  log "[0/6] Stopping any running containers on both Sparks"
  DRY_RUN="${DRY_RUN}" CONFIG="${CONFIG}" WORKER="${WORKER}" "${ROOT_DIR}/stop.sh" || true
fi

# ---- [1/6] Preflight ---------------------------------------------------------
log "[1/6] Preflight checks (Docker, GPU, SSH to ${WORKER})"
if [[ "${DRY_RUN}" != "1" ]]; then
  command -v docker >/dev/null || die "docker not found on rank 0"
  docker info >/dev/null 2>&1 || die "docker daemon unreachable on rank 0"
  command -v rsync >/dev/null || die "rsync not found on rank 0 (sudo apt install -y rsync)"
  worker_ssh "docker info >/dev/null 2>&1" || die "docker daemon unreachable on ${WORKER}"
  worker_ssh "command -v rsync >/dev/null" || die "rsync not found on ${WORKER}"
fi

# ---- [2/6] Weights, optional ablit graft & 1214 Engram on both Sparks --------
if [[ "${SKIP_PREPARE}" != "1" ]]; then
  log "[2/6] Preparing stock 1214 Smart-YAQA weights & 1214 Engram tables (both ranks)"
  if [[ "${DRY_RUN}" == "1" ]]; then
    log "[dry-run] CONFIG=${CONFIG} ./serve/setup_spark.sh --rank 0$([[ "${WITH_ABLIT}" == "1" ]] && printf ' --with-ablit') --skip-build"
    log "[dry-run] sync ${MODEL_DIR} -> ${WORKER}:${WORKER_MODEL_DIR}"
    log "[dry-run] pack rank-1 1214 Engram into ${DATA_ROOT}/engram/rank-1 and sync -> ${WORKER}:${WORKER_ENGRAM_DIR}"
  else
    setup_args=(--rank 0 --config "${CONFIG}" --skip-build)
    [[ "${WITH_ABLIT}" == "1" ]] && setup_args+=(--with-ablit)
    "${ROOT_DIR}/serve/setup_spark.sh" "${setup_args[@]}"

    # Mirror verified stock weights once over CX-7 instead of downloading twice.
    log "Syncing verified stock pack to ${WORKER}:${WORKER_MODEL_DIR}"
    sync_dir_to_worker "${MODEL_DIR}" "${WORKER_MODEL_DIR}"

    if [[ "${WITH_ABLIT}" == "1" && -d "${ABLIT_MODEL_DIR:-${DATA_ROOT}/models/ablit}" ]]; then
      log "Syncing grafted abliterated pack to ${WORKER}:${WORKER_ABLIT_DIR}"
      sync_dir_to_worker "${ABLIT_MODEL_DIR:-${DATA_ROOT}/models/ablit}" "${WORKER_ABLIT_DIR}"
    fi

    # Pack rank-1 1214 Engram from rank-0's cached source shards, then sync rank-1 bin files.
    local_r1_engram="${DATA_ROOT}/engram/rank-1"
    remote_r1_ok="$(worker_ssh "test -s $(printf '%q' "${WORKER_ENGRAM_DIR}/engram-l1-r1of2.bin") && test -s $(printf '%q' "${WORKER_ENGRAM_DIR}/engram-l14-r1of2.bin") && echo ok || true")"
    if [[ "${remote_r1_ok}" != "ok" ]]; then
      mkdir -p "${local_r1_engram}"
      if [[ ! -s "${local_r1_engram}/engram-l1-r1of2.bin" || ! -s "${local_r1_engram}/engram-l14-r1of2.bin" ]]; then
        python3 "${DATA_ROOT}/tensorfold-kit/scripts/pack_engram.py" \
          --src "${ENGRAM_SOURCE_DIR}" --config "${MODEL_DIR}/config.json" \
          --out "${local_r1_engram}" --rank 1
        python3 "${DATA_ROOT}/tensorfold-kit/scripts/pack_engram.py" \
          --src "${ENGRAM_SOURCE_DIR}" --config "${MODEL_DIR}/config.json" \
          --check "${local_r1_engram}" --rank 1
      fi
      log "Syncing packed rank-1 1214 Engram tables to ${WORKER}:${WORKER_ENGRAM_DIR}"
      sync_dir_to_worker "${local_r1_engram}" "${WORKER_ENGRAM_DIR}"
    else
      log "Rank-1 1214 Engram tables already present on ${WORKER}; skipping."
    fi
  fi

  # ---- [3/6] Engine image & AOT assets ---------------------------------------
  log "[3/6] Ensuring TensorFold Zig image (${IMAGE}) & sm_121 AOT assets on both Sparks"
  if [[ "${DRY_RUN}" == "1" ]]; then
    log "[dry-run] build/verify ${IMAGE} (profile=${ENGINE_PROFILE:-mia}) and stream to ${WORKER}"
    log "[dry-run] sync ${ASSETS_DIR} -> ${WORKER}:${WORKER_ASSETS_DIR}"
  else
    need_assets=0
    [[ -s "${ASSETS_DIR}/rope.bin" && -s "${ASSETS_DIR}/sigs.json" && -d "${ASSETS_DIR}/aot" ]] || need_assets=1
    if ! docker image inspect "${IMAGE}" >/dev/null 2>&1 || [[ "${need_assets}" == "1" ]]; then
      if [[ "${ENGINE_PROFILE:-mia}" == "mia" && -x "${DATA_ROOT}/mia-recipe/scripts/prepare.sh" ]]; then
        log "Building MiaAI-Lab 0001-0074 sm_121 image and AOT assets into ${ASSETS_DIR} (one-time)..."
        (
          cd "${DATA_ROOT}/mia-recipe"
          MODEL_DIR="${MODEL_DIR}" \
          WORKER_MODEL_DIR="${WORKER_MODEL_DIR}" \
          HEAD_ENGRAM_DIR="${ENGRAM_DIR}" \
          WORKER_ENGRAM_DIR="${WORKER_ENGRAM_DIR}" \
          ASSETS_DIR="${ASSETS_DIR}" \
          WORKER_ASSETS_DIR="${WORKER_ASSETS_DIR}" \
          PREPARED_DIR="${PREPARED_DIR}" \
          WORKER_PREPARED_DIR="${WORKER_PREPARED_DIR}" \
          SESSIONS_DIR="${STATE_DIR}/sessions" \
          WORKER_SESSIONS_DIR="${WORKER_STATE_DIR}/sessions" \
          RUNTIME_CACHE_DIR="${CACHE_DIR}" \
          WORKER_RUNTIME_CACHE_DIR="${WORKER_CACHE_DIR}" \
          WORKER="${WORKER}" \
          FABRIC_PEER="${FABRIC_PEER:-}" \
          IMAGE="${IMAGE}" \
          CONTEXT="${TF_DSV41_CONTEXT:-1048576}" \
          POOL_TOKENS="${TF_DSV41_POOL_TOKENS:-2097152}" \
          PARALLEL="${TF_DSV41_SLOTS:-4}" \
          DRAFTS="${TF_DSV41_DRAFTS:-1}" \
          KV_SPLIT="${TF_DSV41_KV_SPLIT:-0}" \
          VISION="${VISION_SIDECAR:-0}" \
          ./scripts/prepare.sh
        )
      else
        die "Docker image '${IMAGE}' or AOT assets (${ASSETS_DIR}/rope.bin) missing. Build them from ${DATA_ROOT}/mia-recipe (profile=mia) or ${DATA_ROOT}/tensorfold-kit (profile=jayleaton), or set IMAGE= in ${CONFIG}."
      fi
    fi
    sync_image_to_worker "${IMAGE}"
    if [[ -s "${ASSETS_DIR}/rope.bin" ]]; then
      sync_dir_to_worker "${ASSETS_DIR}" "${WORKER_ASSETS_DIR}"
    fi
  fi
fi

if [[ "${PREPARE_ONLY}" == "1" ]]; then
  log "Prepare complete (--prepare-only). Run ./start.sh to boot both Sparks."
  exit 0
fi

# ---- Sync shared rank-secret & io_uring seccomp profile to worker ------------
if [[ "${DRY_RUN}" == "1" ]]; then
  log "[dry-run] ensure mode-0600 rank-secret (${RANK_SECRET_LOCAL} -> ${WORKER}:${RANK_SECRET_WORKER})"
  log "[dry-run] sync io_uring seccomp profile (${SECCOMP_LOCAL} -> ${WORKER}:${SECCOMP_WORKER})"
else
  mkdir -p "${STATE_DIR}"
  if [[ ! -s "${RANK_SECRET_LOCAL}" ]]; then
    ( umask 077; head -c 32 /dev/urandom | base64 > "${RANK_SECRET_LOCAL}" )
    chmod 600 "${RANK_SECRET_LOCAL}"
  fi
  worker_ssh "mkdir -p $(printf '%q' "${WORKER_STATE_DIR}") && chmod 700 $(printf '%q' "${WORKER_STATE_DIR}")"
  scp -q -o BatchMode=yes "${RANK_SECRET_LOCAL}" "${WORKER}:${RANK_SECRET_WORKER}"
  worker_ssh "chmod 600 $(printf '%q' "${RANK_SECRET_WORKER}")"
  if [[ "${SECCOMP_IO_URING:-1}" == "1" && -s "${SECCOMP_LOCAL}" ]]; then
    scp -q -o BatchMode=yes "${SECCOMP_LOCAL}" "${WORKER}:${SECCOMP_WORKER}"
  fi
fi

# ---- [4/6] Optional MiaAI-Lab 0074 vision/video sidecar (rank 0) -------------
if [[ "${VISION_SIDECAR:-0}" == "1" ]]; then
  VISION_CONTAINER="${VISION_CONTAINER:-dsv41-vision}"
  TF_DSV41_VISION_ADDR="${TF_DSV41_VISION_ADDR:-127.0.0.1:18950}"
  VISION_PORT="${TF_DSV41_VISION_ADDR##*:}"
  VISION_TOOLS_DIR="${DATA_ROOT}/mia-recipe/tools/vision"
  log "[4/6] Starting vision/video sidecar (${VISION_CONTAINER} on 127.0.0.1:${VISION_PORT})"
  if [[ "${DRY_RUN}" == "1" ]]; then
    log "[dry-run] docker run -d --name ${VISION_CONTAINER} --init --gpus all --network host --memory=6g -e VISION_PRELOAD=1 -v ${MODEL_DIR}:/model:ro -v ${VISION_TOOLS_DIR}:/vision:ro --entrypoint python3 ${IMAGE} /vision/vision_encoder.py --model /model --host 127.0.0.1 --port ${VISION_PORT} --max-images ${TF_DSV41_VISION_MAX_IMAGES:-50} --max-rows ${TF_DSV41_VISION_MAX_ROWS:-40000}"
  else
    [[ -f "${VISION_TOOLS_DIR}/vision_encoder.py" ]] || die "Missing ${VISION_TOOLS_DIR}/vision_encoder.py (required for VISION_SIDECAR=1; run with ENGINE_PROFILE=mia)."
    docker rm -f "${VISION_CONTAINER}" >/dev/null 2>&1 || true
    docker run -d --name "${VISION_CONTAINER}" --init --gpus all --network host --memory=6g \
      -e VISION_PRELOAD=1 \
      -v "${MODEL_DIR}:/model:ro" \
      -v "${VISION_TOOLS_DIR}:/vision:ro" \
      --entrypoint python3 \
      "${IMAGE}" /vision/vision_encoder.py \
      --model /model --host 127.0.0.1 --port "${VISION_PORT}" \
      --max-images "${TF_DSV41_VISION_MAX_IMAGES:-50}" \
      --max-rows "${TF_DSV41_VISION_MAX_ROWS:-40000}" >/dev/null
    for _ in $(seq 1 60); do
      ss -ltn "sport = :${VISION_PORT}" 2>/dev/null | grep -q LISTEN && break
      sleep 1
    done
    ss -ltn "sport = :${VISION_PORT}" 2>/dev/null | grep -q LISTEN || die "Vision sidecar failed to listen on 127.0.0.1:${VISION_PORT} (check: docker logs ${VISION_CONTAINER})"
  fi
else
  log "[4/6] Vision sidecar off (set VISION_SIDECAR=1 for 50-image / MP4 video_url)"
fi

# ---- [5/6] Launch worker (rank 1) first, then head (rank 0) ------------------
log "[5/6] Launching rank 1 on ${WORKER}, then rank 0 locally"

# Build the exact docker run command for rank 1 via run_rank.sh --dry-run (single source of truth).
r1_cmd="$(
  MODEL_DIR="${WORKER_MODEL_DIR}" \
  ENGRAM_DIR="${WORKER_ENGRAM_DIR}" \
  ASSETS_DIR="${WORKER_ASSETS_DIR}" \
  PREPARED_DIR="${WORKER_PREPARED_DIR}" \
  STATE_DIR="${WORKER_STATE_DIR}" \
  CACHE_DIR="${WORKER_CACHE_DIR}" \
  NCCL_IB_HCA="${WORKER_HCA}" \
  TF_TP_ROCE_HCA="${WORKER_IB_HCA:-${WORKER_HCA}}" \
  RANK_SECRET_FILE="${RANK_SECRET_WORKER}" \
  SECCOMP_PROFILE="${SECCOMP_WORKER}" \
  ABLIT_MODEL_DIR="${ABLIT_MODEL_DIR:+${WORKER_ABLIT_DIR}}" \
  CONFIG="${CONFIG}" \
  "${ROOT_DIR}/serve/run_rank.sh" 1 --dry-run
)"
# Run worker detached so SSH returns immediately while rank 1 connects over CX-7.
r1_cmd="${r1_cmd/docker run --rm --init/docker run -d --init}"

r0_cmd="$(
  TF_TP_ROCE_HCA="${TF_TP_ROCE_HCA:-${HEAD_HCA}}" \
  VISION_SIDECAR="${VISION_SIDECAR:-0}" \
  ABLIT_MODEL_DIR="${ABLIT_MODEL_DIR:-}" \
  RANK_SECRET_FILE="${RANK_SECRET_LOCAL}" \
  SECCOMP_PROFILE="${SECCOMP_LOCAL}" \
  CONFIG="${CONFIG}" \
  "${ROOT_DIR}/serve/run_rank.sh" 0 --dry-run
)"
if [[ "${FOREGROUND}" != "1" ]]; then
  r0_cmd="${r0_cmd/docker run --rm --init/docker run -d --init}"
fi

if [[ "${DRY_RUN}" == "1" ]]; then
  printf '\n--- Rank 1 (%s) ---\n%s\n' "${WORKER}" "${r1_cmd}"
  printf '\n--- Rank 0 (local) ---\n%s\n\n' "${r0_cmd}"
  exit 0
fi

worker_ssh "mkdir -p $(printf '%q' "${WORKER_PREPARED_DIR}") $(printf '%q' "${WORKER_STATE_DIR}/sessions") $(printf '%q' "${WORKER_CACHE_DIR}") && docker rm -f tensorfold-zig-r1 >/dev/null 2>&1 || true"
worker_ssh "${r1_cmd}" >/dev/null

mkdir -p "${PREPARED_DIR}" "${STATE_DIR}/sessions" "${CACHE_DIR}"
docker rm -f tensorfold-zig-r0 >/dev/null 2>&1 || true

if [[ "${FOREGROUND}" == "1" ]]; then
  exec bash -c "${r0_cmd}"
fi

bash -c "${r0_cmd}" >/dev/null

# ---- [6/6] Wait for /v1/models readiness -------------------------------------
log "[6/6] Waiting for http://127.0.0.1:${PORT:-8888}/v1/models (timeout ${WAIT_TIMEOUT}s)..."
deadline=$(( $(date +%s) + WAIT_TIMEOUT ))
while (( $(date +%s) < deadline )); do
  if curl -fsS "http://127.0.0.1:${PORT:-8888}/v1/models" >/dev/null 2>&1; then
    log "READY: http://${HEAD_ADDR}:${PORT:-8888}/v1 (model: ${MODEL_NAME:-DeepSeek-V4.1-Flash-1214})"
    log "Verify with: ./serve/smoke_test.sh http://127.0.0.1:${PORT:-8888} ${MODEL_NAME:-DeepSeek-V4.1-Flash-1214}"
    exit 0
  fi
  if ! docker ps --format '{{.Names}}' | grep -qx 'tensorfold-zig-r0'; then
    docker logs --tail 40 tensorfold-zig-r0 >&2 || true
    die "tensorfold-zig-r0 exited early (see logs above)."
  fi
  sleep 3
done

die "Timed out waiting for rank 0 readiness after ${WAIT_TIMEOUT}s (check: docker logs tensorfold-zig-r0)."
