#!/usr/bin/env bash
# Two-Spark cluster helpers (sourced by start.sh and stop.sh).
#
# Drives rank 0 locally and rank 1 over key-based SSH (WORKER=user@host),
# auto-detects the direct ConnectX-7 RoCEv2 link when left unset/"auto",
# and mirrors weights/images/assets from rank 0 to rank 1 so heavy downloads
# happen once. Inspired by MiaAI-Lab's scripts/nodes.sh.

log()  { printf '[dsq] %s\n' "$*"; }
warn() { printf '[dsq] WARN: %s\n' "$*" >&2; }
die()  { printf '[dsq] ERROR: %s\n' "$*" >&2; exit 1; }

require_worker() {
  [[ -n "${WORKER:-}" ]] || die "WORKER is not set. Run: WORKER=user@<second-spark> ./start.sh (or set WORKER in serve/spark.env)."
}

worker_ssh() {
  local target="${WORKER:?WORKER not set}"
  ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=15 "${target}" "$@"
}

# Detect the direct CX-7 RoCEv2 link between head (rank 0) and worker (rank 1).
# Honors explicit non-empty, non-"auto" values in serve/spark.env.
detect_cx7_link() {
  local dry="${DRY_RUN:-0}"
  local peer="${FABRIC_PEER:-${WORKER#*@}}"

  if [[ "${TF_TP_MASTER:-auto}" != "auto" && -n "${TF_TP_MASTER:-}" && \
        "${NCCL_SOCKET_IFNAME:-auto}" != "auto" && -n "${NCCL_SOCKET_IFNAME:-}" && \
        "${NCCL_IB_HCA:-auto}" != "auto" && -n "${NCCL_IB_HCA:-}" ]]; then
    HEAD_ADDR="${TF_TP_MASTER}"
    HEAD_DEV="${NCCL_SOCKET_IFNAME}"
    HEAD_HCA="${NCCL_IB_HCA}"
    WORKER_HCA="${WORKER_IB_HCA:-${HEAD_HCA}}"
    return 0
  fi

  if [[ "${dry}" == "1" ]]; then
    HEAD_ADDR="${TF_TP_MASTER:-auto}"
    [[ "${HEAD_ADDR}" == "auto" ]] && HEAD_ADDR="<auto:head-cx7-ip>"
    HEAD_DEV="${NCCL_SOCKET_IFNAME:-auto}"
    [[ "${HEAD_DEV}" == "auto" ]] && HEAD_DEV="<auto:head-cx7-dev>"
    HEAD_HCA="${NCCL_IB_HCA:-auto}"
    [[ "${HEAD_HCA}" == "auto" ]] && HEAD_HCA="<auto:mlx5_0>"
    WORKER_HCA="${WORKER_IB_HCA:-${HEAD_HCA}}"
    export TF_TP_MASTER="${HEAD_ADDR}" NCCL_SOCKET_IFNAME="${HEAD_DEV}" NCCL_IB_HCA="${HEAD_HCA}"
    return 0
  fi

  # Prefer an active RDMA netdev that can reach a direct peer subnet, else route to peer.
  local dev="" ip="" hca=""
  if command -v ip >/dev/null 2>&1; then
    local route
    route="$(ip -o route get "${peer}" 2>/dev/null || true)"
    dev="$(awk '{for(i=1;i<=NF;i++) if($i=="dev"){print $(i+1); exit}}' <<<"${route}")"
    ip="$(awk '{for(i=1;i<=NF;i++) if($i=="src"){print $(i+1); exit}}' <<<"${route}")"
  fi

  # Map netdev -> InfiniBand HCA via sysfs when available.
  if [[ -n "${dev}" && -d /sys/class/infiniband ]]; then
    local cand
    for cand in /sys/class/infiniband/*; do
      [[ -e "${cand}/device/net/${dev}" ]] && { hca="$(basename "${cand}")"; break; }
    done
  fi

  # If route went over management NIC instead of CX-7, pick first UP mlx5 netdev.
  if [[ -z "${hca}" && -d /sys/class/infiniband ]]; then
    local cand nd nd_ip
    for cand in /sys/class/infiniband/mlx5_*; do
      [[ -d "${cand}/device/net" ]] || continue
      for nd in "${cand}/device/net"/*; do
        nd="$(basename "${nd}")"
        nd_ip="$(ip -4 -o addr show dev "${nd}" scope global 2>/dev/null | awk '{split($4,a,"/"); print a[1]; exit}')"
        if [[ -n "${nd_ip}" ]]; then
          dev="${nd}"
          ip="${nd_ip}"
          hca="$(basename "${cand}")"
          break 2
        fi
      done
    done
  fi

  [[ "${TF_TP_MASTER:-auto}" == "auto" || -z "${TF_TP_MASTER:-}" ]] && TF_TP_MASTER="${ip}"
  [[ "${NCCL_SOCKET_IFNAME:-auto}" == "auto" || -z "${NCCL_SOCKET_IFNAME:-}" ]] && NCCL_SOCKET_IFNAME="${dev}"
  [[ "${NCCL_IB_HCA:-auto}" == "auto" || -z "${NCCL_IB_HCA:-}" ]] && NCCL_IB_HCA="${hca:-mlx5_0}"

  [[ -n "${TF_TP_MASTER}" && -n "${NCCL_SOCKET_IFNAME}" ]] || \
    die "Could not auto-detect CX-7 IP/interface. Set TF_TP_MASTER, NCCL_SOCKET_IFNAME, and NCCL_IB_HCA in serve/spark.env."

  HEAD_ADDR="${TF_TP_MASTER}"
  HEAD_DEV="${NCCL_SOCKET_IFNAME}"
  HEAD_HCA="${NCCL_IB_HCA}"
  if [[ -n "${WORKER_IB_HCA:-}" ]]; then
    WORKER_HCA="${WORKER_IB_HCA}"
  else
    local remote_hca=""
    remote_hca="$(worker_ssh "
      dev=\$(ip -o route get $(printf '%q' "${HEAD_ADDR}") 2>/dev/null | awk '{for(i=1;i<=NF;i++) if(\$i==\"dev\"){print \$(i+1); exit}}')
      for c in /sys/class/infiniband/*; do
        [ -n \"\${dev}\" ] && [ -e \"\${c}/device/net/\${dev}\" ] && { basename \"\${c}\"; exit 0; }
      done
    " 2>/dev/null || true)"
    WORKER_HCA="${remote_hca:-${HEAD_HCA}}"
  fi
  export TF_TP_MASTER NCCL_SOCKET_IFNAME NCCL_IB_HCA
}

# Save gzipped logs of a container before removal, keeping the newest N files.
save_container_log() {
  local dir="$1" label="$2" cname="$3" keep="${4:-10}"
  docker inspect "${cname}" >/dev/null 2>&1 || return 0
  mkdir -p "${dir}"
  local stamp out
  stamp="$(date +%Y%m%d-%H%M%S)"
  out="${dir}/${stamp}-${label}.log.gz"
  docker logs --timestamps "${cname}" 2>&1 | gzip > "${out}" || rm -f "${out}"
  ls -1 "${dir}"/*-"${label}".log.gz 2>/dev/null | LC_ALL=C sort -r | tail -n +"$((keep + 1))" | xargs -r rm -f --
}

# Stream Docker image to WORKER only when its image ID differs.
sync_image_to_worker() {
  local img="$1"
  local local_id remote_id
  local_id="$(docker image inspect -f '{{.Id}}' "${img}" 2>/dev/null || true)"
  [[ -n "${local_id}" ]] || die "Local Docker image not found: ${img}"
  remote_id="$(worker_ssh "docker image inspect -f '{{.Id}}' $(printf '%q' "${img}") 2>/dev/null || true")"
  if [[ "${local_id}" == "${remote_id}" ]]; then
    log "Worker already has matching image ${img} (${local_id:7:12}); skipping transfer."
    return 0
  fi
  log "Streaming Docker image ${img} to ${WORKER}..."
  docker save "${img}" | gzip -1 | worker_ssh 'gunzip | docker load'
}

# Mirror a directory from head to worker preserving hardlinks (uses FABRIC_PEER when set).
sync_dir_to_worker() {
  local src="$1" dst="$2"
  local sync_target="${WORKER}"
  if [[ -n "${FABRIC_PEER:-}" ]]; then
    if [[ "${WORKER}" == *@* ]]; then
      sync_target="${WORKER%%@*}@${FABRIC_PEER}"
    else
      sync_target="${FABRIC_PEER}"
    fi
  fi
  worker_ssh "mkdir -p $(printf '%q' "${dst}")"
  rsync -aH --info=progress2 -e "ssh -o BatchMode=yes -o ConnectTimeout=10" \
    "${src%/}/" "${sync_target}:${dst%/}/"
}
