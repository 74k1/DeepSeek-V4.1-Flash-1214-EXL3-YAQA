#!/usr/bin/env bash
# Turnkey non-NixOS (Ubuntu / DGX OS) setup script for 2x NVIDIA DGX Sparks.
#
# Run once on EACH node (with `--rank 0` on head and `--rank 1` on worker):
#   cp serve/env.spark.example serve/spark.env        # MiaAI-Lab 0001-0074 wins (recommended)
#   # or: cp serve/env.jayleaton.example serve/spark.env  # Jayleaton 0001-0095 profile
#   # edit serve/spark.env (paths, rank, CX-7 IP/HCA)
#   ./serve/setup_spark.sh --rank 0 [--with-ablit] [--skip-build]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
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

ENGINE_PROFILE="${ENGINE_PROFILE:-mia}"
KIT_DIR="${DATA_ROOT}/tensorfold-kit"
MIA_DIR="${DATA_ROOT}/mia-recipe"
mkdir -p "${MODEL_DIR}" "${ENGRAM_SOURCE_DIR}" "${ENGRAM_DIR}" "${ASSETS_DIR}" \
  "${PREPARED_DIR}" "${STATE_DIR}/sessions" "${CACHE_DIR}"

echo "=== [1/5] Checking dependencies (docker, python3, hf CLI) ==="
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

git_sync() {
  local repo="$1" rev="$2" dest="$3"
  if [[ ! -d "${dest}/.git" ]]; then
    git clone "${repo}" "${dest}"
  fi
  git -C "${dest}" fetch --all --tags -q
  git -C "${dest}" checkout -q "${rev}"
}

echo "=== [2/5] Fetching pinned engine recipe(s) (profile=${ENGINE_PROFILE}) ==="
git_sync "${TENSORFOLD_KIT_REPO}" "${TENSORFOLD_KIT_REV}" "${KIT_DIR}"
if [[ ! -f "${CACHE_DIR}/pfdense-table.json" && -f "${KIT_DIR}/config/pfdense-table.json" ]]; then
  cp "${KIT_DIR}/config/pfdense-table.json" "${CACHE_DIR}/pfdense-table.json"
fi
if [[ "${ENGINE_PROFILE}" == "mia" && -n "${MIA_RECIPE_REPO:-}" ]]; then
  git_sync "${MIA_RECIPE_REPO}" "${MIA_RECIPE_REV}" "${MIA_DIR}"
fi

echo "=== [3/5] Downloading & verifying DeepSeek-V4.1-Flash-1214 EXL3-YAQA stock pack ==="
export HF_XET_HIGH_PERFORMANCE=1
hf_dl "${HF_MODEL_REPO}" "${HF_MODEL_REVISION}" "${MODEL_DIR}"
if [[ -f "${MODEL_DIR}/weights.sha256" ]]; then
  (cd "${MODEL_DIR}" && sha256sum -c weights.sha256)
elif [[ -f "${MODEL_DIR}/SHA256SUMS" ]]; then
  (cd "${MODEL_DIR}" && sha256sum -c SHA256SUMS)
fi

echo "=== [4/5] Packing 1214 Engram shards for rank ${RANK} ==="
if [[ -f "${ENGRAM_DIR}/engram-l1-r${RANK}of2.bin" && -f "${ENGRAM_DIR}/engram-l14-r${RANK}of2.bin" ]]; then
  echo "Packed 1214 Engram files already exist in ${ENGRAM_DIR}; skipping download."
else
  hf_dl "${HF_ENGRAM_REPO}" "${HF_ENGRAM_REVISION}" "${ENGRAM_SOURCE_DIR}" \
    model.safetensors.index.json model-00047-of-00048.safetensors model-00048-of-00048.safetensors
  python3 "${KIT_DIR}/scripts/pack_engram.py" \
    --src "${ENGRAM_SOURCE_DIR}" \
    --config "${MODEL_DIR}/config.json" \
    --out "${ENGRAM_DIR}" \
    --rank "${RANK}"
  python3 "${KIT_DIR}/scripts/pack_engram.py" \
    --src "${ENGRAM_SOURCE_DIR}" \
    --config "${MODEL_DIR}/config.json" \
    --check "${ENGRAM_DIR}" \
    --rank "${RANK}"
fi

if [[ "${WITH_ABLIT}" == "1" ]]; then
  echo "=== [4b] Downloading & grafting 104-tensor 1214 wo_b abliteration overlay ==="
  ABLIT_SRC="${DATA_ROOT}/ablit-source"
  ABLIT_OUT="${ABLIT_MODEL_DIR:-${DATA_ROOT}/models/ablit}"
  mkdir -p "${ABLIT_SRC}" "${ABLIT_OUT}"
  hf_dl "${HF_ABLIT_REPO}" "${HF_ABLIT_REVISION}" "${ABLIT_SRC}"
  if [[ -f "${ABLIT_SRC}/SHA256SUMS" ]]; then
    (cd "${ABLIT_SRC}" && sha256sum -c SHA256SUMS)
  fi
  python3 "${ABLIT_SRC}/apply_wo_b_graft.py" \
    --src "${MODEL_DIR}" \
    --dst "${ABLIT_OUT}" \
    --wo-b "${ABLIT_SRC}/exl3_wo_b_l10_35.safetensors"
  echo "Grafted abliterated 1214 pack ready at ${ABLIT_OUT}."
fi

echo "=== [5/5] Checking TensorFold Zig image & AOT assets ==="
if ! docker image inspect "${IMAGE}" >/dev/null 2>&1; then
  if [[ "${SKIP_BUILD}" == "1" ]]; then
    echo "WARNING: Docker image '${IMAGE}' not found locally (--skip-build set)."
  elif [[ "${ENGINE_PROFILE}" == "mia" ]]; then
    echo "Docker image '${IMAGE}' not found locally."
    echo "Build MiaAI-Lab's 0001-0074 sm_121 image and AOT assets from ${MIA_DIR}:"
    echo "  cd ${MIA_DIR} && MODEL_DIR=${MODEL_DIR} ./scripts/prepare.sh"
    echo "Then tag or set IMAGE= in ${CONFIG} to match the built image."
  else
    echo "Docker image '${IMAGE}' not found locally."
    echo "Build Jayleaton's 0001-0095 sm_121 image and AOT assets following ${KIT_DIR}/docs/ZIG-SERVE.md,"
    echo "or set IMAGE= in ${CONFIG} to your existing TensorFold Zig image."
  fi
fi

echo "=== Setup complete for rank ${RANK}! ==="
echo "Recommended host clock lock on both Sparks: sudo nvidia-smi -lgc 0,2200"
echo "Start rank 1 (worker) first, then rank 0 (head):"
echo "  ./serve/run_rank.sh ${RANK}"
echo "Or with Docker Compose:"
echo "  docker compose -f serve/docker-compose.yml --env-file ${CONFIG} --profile rank${RANK} up -d"
