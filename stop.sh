#!/usr/bin/env bash
# Cleanly stop DeepSeek-V4.1-Flash-1214 containers on BOTH DGX Sparks, archiving
# gzipped container logs before removal so GPU unified memory is freed cleanly.
#
# Usage:
#   ./stop.sh
#   WORKER=user@192.168.100.11 ./stop.sh
#   DRY_RUN=1 ./stop.sh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
cd "${ROOT_DIR}"

_cli_worker="${WORKER:-}"
CONFIG="${CONFIG:-${ROOT_DIR}/serve/spark.env}"
DRY_RUN="${DRY_RUN:-0}"
STOP_TIMEOUT="${STOP_TIMEOUT:-45}"
LOG_KEEP="${LOG_KEEP:-10}"

if [[ -f "${CONFIG}" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${CONFIG}"
  set +a
fi
[[ -n "${_cli_worker}" ]] && WORKER="${_cli_worker}"
export WORKER

# shellcheck source=serve/nodes.sh
source "${ROOT_DIR}/serve/nodes.sh"

LOG_DIR="${LOG_DIR:-${STATE_DIR:-/tmp/dsq-logs}/logs}"
VISION_CONTAINER="${VISION_CONTAINER:-dsv41-vision}"
rc=0

stop_local() {
  local cname="$1" label="$2"
  if [[ "${DRY_RUN}" == "1" ]]; then
    log "[dry-run] local: save logs & docker stop -t ${STOP_TIMEOUT} ${cname} && docker rm -f ${cname}"
    return 0
  fi
  if docker ps -a --format '{{.Names}}' 2>/dev/null | grep -qx "${cname}"; then
    log "Stopping local container ${cname} (timeout ${STOP_TIMEOUT}s)..."
    save_container_log "${LOG_DIR}" "${label}" "${cname}" "${LOG_KEEP}" || true
    docker stop -t "${STOP_TIMEOUT}" "${cname}" >/dev/null 2>&1 || true
    docker rm -f "${cname}" >/dev/null 2>&1 || rc=1
  else
    log "Local container ${cname} is not running."
  fi
}

stop_local "tensorfold-zig-r0" "rank0"
stop_local "${VISION_CONTAINER}" "vision"

if [[ -n "${WORKER:-}" ]]; then
  if [[ "${DRY_RUN}" == "1" ]]; then
    log "[dry-run] ${WORKER}: save logs & docker stop -t ${STOP_TIMEOUT} tensorfold-zig-r1 && docker rm -f tensorfold-zig-r1"
  else
    log "Stopping worker container tensorfold-zig-r1 on ${WORKER}..."
    remote_log_dir="${WORKER_STATE_DIR:-${DATA_ROOT:-/srv/deepseek-1214}/state/rank-1}/logs"
    worker_ssh "$(declare -f save_container_log); \
      if docker ps -a --format '{{.Names}}' | grep -qx 'tensorfold-zig-r1'; then \
        save_container_log $(printf '%q' "${remote_log_dir}") rank1 tensorfold-zig-r1 ${LOG_KEEP} || true; \
        docker stop -t ${STOP_TIMEOUT} tensorfold-zig-r1 >/dev/null 2>&1 || true; \
        docker rm -f tensorfold-zig-r1 >/dev/null 2>&1; \
      fi" || { warn "Failed to stop worker on ${WORKER}"; rc=1; }
  fi
else
  warn "WORKER is not set; only rank 0 was stopped locally."
fi

exit "${rc}"
