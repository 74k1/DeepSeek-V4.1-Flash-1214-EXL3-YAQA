#!/usr/bin/env bash
# Per-node setup script for 2x NVIDIA DGX Sparks (Ubuntu / DGX OS).
#
# Run once on EACH node (with `--rank 0` on head and `--rank 1` on worker):
#   cp serve/env.spark.example serve/spark.env
#   # edit serve/spark.env (paths, rank, CX-7 IP/HCA)
#   ./serve/setup_spark.sh --rank 0 [--with-ablit] [--skip-build]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
CONFIG="${CONFIG:-${SCRIPT_DIR}/spark.env}"
RANK=""
WITH_ABLIT=0
SKIP_BUILD=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --rank) RANK="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    --with-ablit) WITH_ABLIT=1; shift ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    -h|--help)
      echo "Usage: $0 --rank 0|1 [--config serve/spark.env] [--with-ablit] [--skip-build]"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

[[ "$RANK" == "0" || "$RANK" == "1" ]] || { echo "Specify --rank 0 (head) or --rank 1 (worker)." >&2; exit 2; }
[[ -f "$CONFIG" ]] || { echo "Missing ${CONFIG}. Copy serve/env.spark.example to serve/spark.env first." >&2; exit 2; }

set -a
# shellcheck disable=SC1090
source "$CONFIG"
set +a

mkdir -p "${MODEL_DIR}" "${ENGRAM_SOURCE_DIR}" "${ENGRAM_DIR}" "${ASSETS_DIR}" \
  "${PREPARED_DIR}" "${STATE_DIR}/sessions" "${CACHE_DIR}"

echo "=== [1/5] Checking dependencies (docker, python3, huggingface_hub) ==="
command -v docker >/dev/null || { echo "docker is required." >&2; exit 1; }
command -v python3 >/dev/null || { echo "python3 is required." >&2; exit 1; }
if ! command -v hf >/dev/null && ! python3 -c "import huggingface_hub" 2>/dev/null; then
  echo "Installing huggingface_hub + hf-xet..."
  python3 -m pip install --user -q huggingface_hub hf-xet numpy safetensors
fi

hf_dl() {
  local repo="$1" rev="$2" dest="$3"
  shift 3
  python3 - "$repo" "$rev" "$dest" "$@" <<'PY'
import os, sys
from huggingface_hub import snapshot_download, hf_hub_download
repo, rev, dest = sys.argv[1:4]
files = sys.argv[4:]
token = os.environ.get("HF_TOKEN") or None
if files:
    for f in files:
        hf_hub_download(repo_id=repo, filename=f, revision=rev, local_dir=dest, token=token)
else:
    snapshot_download(repo_id=repo, revision=rev, local_dir=dest, token=token, max_workers=6)
PY
}

echo "=== [2/5] Building or verifying TensorFold Zig image (${IMAGE}) ==="
if ! docker image inspect "${IMAGE}" >/dev/null 2>&1; then
  if [[ "${SKIP_BUILD}" == "1" ]]; then
    echo "WARNING: Docker image '${IMAGE}' not found locally (--skip-build set)."
  else
    echo "Building ${IMAGE} from vanilla ashhart/TensorFold @ ${TENSORFOLD_REV:-0d6f769775afd2e66896eb1081b59c7a1318155c} + patches/tensorfold/01..08..."
    docker build -f "${SCRIPT_DIR}/Dockerfile" -t "${IMAGE}" "${ROOT_DIR}"
  fi
fi

echo "=== [3/5] Downloading & verifying DeepSeek-V4.1-Flash-1214 EXL3-YAQA stock pack ==="
export HF_XET_HIGH_PERFORMANCE=1
hf_dl "${HF_MODEL_REPO}" "${HF_MODEL_REVISION}" "${MODEL_DIR}"
if [[ -f "${MODEL_DIR}/weights.sha256" ]]; then
  (cd "${MODEL_DIR}" && sha256sum -c weights.sha256)
elif [[ -f "${MODEL_DIR}/SHA256SUMS" ]]; then
  (cd "${MODEL_DIR}" && sha256sum -c SHA256SUMS)
fi

echo "=== [4/5] Packing 1214 Engram shards for rank ${RANK} (tf-dsv41-engram-pack) ==="
if [[ -f "${ENGRAM_DIR}/engram-l1-r${RANK}of2.bin" && -f "${ENGRAM_DIR}/engram-l14-r${RANK}of2.bin" ]]; then
  echo "Packed 1214 Engram files already exist in ${ENGRAM_DIR}; skipping."
else
  hf_dl "${HF_ENGRAM_REPO}" "${HF_ENGRAM_REVISION}" "${ENGRAM_SOURCE_DIR}" \
    config.json model.safetensors.index.json model-00047-of-00048.safetensors model-00048-of-00048.safetensors
  docker image inspect "${IMAGE}" >/dev/null 2>&1 || {
    echo "Docker image '${IMAGE}' is required to run tf-dsv41-engram-pack. Build it first or re-run without --skip-build." >&2
    exit 1
  }
  docker run --rm --init \
    -v "${ENGRAM_SOURCE_DIR}:/engram-src:ro" \
    -v "${ENGRAM_DIR}:/engram-out" \
    "${IMAGE}" tf-dsv41-engram-pack pack /engram-src /engram-out --rank "${RANK}" --world 2
  docker run --rm --init \
    -v "${ENGRAM_SOURCE_DIR}:/engram-src:ro" \
    -v "${ENGRAM_DIR}:/engram-out:ro" \
    "${IMAGE}" tf-dsv41-engram-pack verify /engram-src /engram-out --rank "${RANK}" --world 2
fi

if [[ "${WITH_ABLIT}" == "1" ]]; then
  echo "=== [4b] Downloading & grafting 104-tensor 1214 wo_b abliteration overlay ==="
  ABLIT_SRC="${DATA_ROOT}/ablit-source"
  ABLIT_OUT="${ABLIT_MODEL_DIR:-${DATA_ROOT}/models/ablit}"
  mkdir -p "${ABLIT_SRC}" "${ABLIT_OUT}"
  hf_dl "${HF_ABLIT_REPO}" "${HF_ABLIT_REVISION}" "${ABLIT_SRC}"
  # ABLIT_OVERLAY_FILE selects a sweep entry, e.g. r1_a1.5/exl3_wo_b_l10_35.safetensors.
  # Default: v2 r1_a1.0, else the v1 root overlay.
  ABLIT_REL="${ABLIT_OVERLAY_FILE:-}"
  if [[ -z "${ABLIT_REL}" ]]; then
    if [[ -f "${ABLIT_SRC}/r1_a1/exl3_wo_b_l10_35.safetensors" ]]; then
      ABLIT_REL="r1_a1/exl3_wo_b_l10_35.safetensors"
    else
      ABLIT_REL="exl3_wo_b_l10_35.safetensors"
    fi
  fi
  ABLIT_OV_DIR="${ABLIT_SRC}/$(dirname "${ABLIT_REL}")"
  if [[ -f "${ABLIT_OV_DIR}/SHA256SUMS" ]]; then
    (cd "${ABLIT_OV_DIR}" && sha256sum -c SHA256SUMS)
  fi
  python3 "${ABLIT_OV_DIR}/apply_wo_b_graft.py" \
    --src "${MODEL_DIR}" \
    --dst "${ABLIT_OUT}" \
    --wo-b "${ABLIT_SRC}/${ABLIT_REL}"
  echo "Grafted abliterated 1214 pack ready at ${ABLIT_OUT}."
  echo "Set ABLIT_MODEL_DIR=${ABLIT_OUT} in ${CONFIG} to serve stock and -Ablit simultaneously."
fi

echo "=== [5/5] Checking AOT serving assets (${ASSETS_DIR}) ==="
if [[ ! -s "${ASSETS_DIR}/engram-token-map.bin" ]] && docker image inspect "${IMAGE}" >/dev/null 2>&1; then
  echo "Generating engram-token-map.bin via tf-dsv41-token-map..."
  docker run --rm --init \
    -v "${MODEL_DIR}:/model:ro" \
    -v "${ASSETS_DIR}:/assets" \
    "${IMAGE}" tf-dsv41-token-map \
      --tokenizer /model/tokenizer.json \
      --config /model/config.json \
      --output /assets/engram-token-map.bin
fi
if [[ ! -s "${ASSETS_DIR}/rope.bin" || ! -s "${ASSETS_DIR}/aot/aot.json" ]]; then
  echo "NOTE: ${ASSETS_DIR} still requires sm_121 AOT Triton cubins (aot/aot.json) and rope.bin."
  echo "See patches/tensorfold/README.md and upstream TensorFold docs/recipes/deepseek-v41-cuda.md."
  echo "Run ./serve/run_rank.sh ${RANK} --check-aot to generate needs.json for this profile."
fi

echo "=== Setup complete for rank ${RANK} ==="
echo "Recommended host kernel tuning on both Sparks:"
echo "  sudo sysctl -w vm.compaction_proactiveness=0"
echo "  echo never | sudo tee /sys/kernel/mm/transparent_hugepage/enabled /sys/kernel/mm/transparent_hugepage/defrag"
echo "Start rank 1 (worker) first, then rank 0 (head):"
echo "  ./serve/run_rank.sh ${RANK}"
