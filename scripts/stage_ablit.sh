#!/usr/bin/env bash
# Ablit-only v2 run (4x GPU box, ~600 GB unified VRAM required for the 552B + Engram weights):
#   1. Fetch existing YAQA Hessians + cal rows from the private hessians repo
#   2. Download deepseek-ai/DeepSeek-V4.1-Flash-1214 (510 GB) and build patched exllamav3
#   3. Forward-only pass: wo_b input Hessians (all 40 layers) + thinking/non-thinking refusal bases
#   4. Build wo_b overlays for ranks 1,4 x alphas 1.0,1.5,2.0 (projected, norm-preserving)
#   5. Upload overlays, wo_b Hin files and directions to HF
set -euo pipefail

source /root/.dsq_secrets

export WORKSPACE=/workspace
export BASE_DIR="${WORKSPACE}/ds41-1214"
export HESS_DIR="${WORKSPACE}/yaqa_hess"
export EXL3_DIR="${WORKSPACE}/exllamav3"
export DSQ_DIR="${WORKSPACE}/DSQ"
export ABLIT_DIR="${WORKSPACE}/ds41-1214-ablit-v2"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PIP_BREAK_SYSTEM_PACKAGES=1
export HF_HUB_DISABLE_PROGRESS_BARS=1

mkdir -p "${WORKSPACE}/logs" "${ABLIT_DIR}"

echo "=== [Ablit] GPUs & disk ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv
df -h "${WORKSPACE}"

echo "=== [Ablit] Installing OS & Python dependencies ==="
apt-get update -qq && apt-get install -y -qq git build-essential curl aria2 python3-dev ninja-build >/dev/null
python3 -m pip install -q --break-system-packages --upgrade-strategy only-if-needed \
  huggingface_hub hf-xet "safetensors>=0.6.0" datasets tokenizers transformers \
  sympy pyyaml ninja setuptools wheel packaging rich pillow marisa_trie pydantic "llguidance>=1.7.0"

echo "=== [Ablit] Downloading existing YAQA Hessians + cal rows from ${HF_HESSIANS_REPO} ==="
if [ ! -f "${HESS_DIR}/cal_1214.safetensors" ]; then
  python3 - <<'PY'
import os, tarfile
from huggingface_hub import hf_hub_download
p = hf_hub_download(repo_id=os.environ["HF_HESSIANS_REPO"], filename="yaqa_hess.tar", local_dir="/workspace", token=os.environ["HF_TOKEN"])
with tarfile.open(p) as tf:
    tf.extractall("/workspace")
print("Extracted", p)
PY
fi
du -sh "${HESS_DIR}"

echo "=== [Ablit] Downloading deepseek-ai/DeepSeek-V4.1-Flash-1214 (510 GB via aria2c) ==="
if [ ! -f "${BASE_DIR}/model.safetensors.index.json" ]; then
  python3 "${DSQ_DIR}/scripts/download_1214.py" \
    --repo "deepseek-ai/DeepSeek-V4.1-Flash-1214" \
    --revision "8108c1f477ea07125394e8be834696f6f9b13cfe" \
    --out-dir "${BASE_DIR}" \
    --workers 8 \
    --connections 8
fi

echo "=== [Ablit] Cloning & patching turboderp-org/exllamav3 ==="
if [ ! -d "${EXL3_DIR}" ]; then
  git clone --depth 1 https://github.com/turboderp-org/exllamav3.git "${EXL3_DIR}"
fi
python3 "${DSQ_DIR}/patches/apply_exllamav3_patches.py" "${EXL3_DIR}"
cd "${EXL3_DIR}"
CUDA_ARCH=$(python3 -c 'import torch; m,n=torch.cuda.get_device_capability(0); print(f"{m}.{n}")')
echo "    Detected CUDA compute capability: ${CUDA_ARCH}"
TORCH_CUDA_ARCH_LIST="${CUDA_ARCH}" MAX_JOBS="$(nproc)" python3 -m pip install -q --break-system-packages --no-build-isolation --no-deps -e .

cd "${WORKSPACE}"
NGPUS=$(nvidia-smi -L | wc -l)
ABLIT_CORPUS="${DSQ_DIR}/recipe/ablit_corpus_v2.json"
ABLIT_RANK_SAVED="${ABLIT_RANK_SAVED:-8}"

echo "=== [Ablit] Forward-only pass: wo_b Hin (all layers) + refusal directions (${NGPUS} GPUs) ==="
python3 -m torch.distributed.run --standalone --nproc-per-node="${NGPUS}" \
  "${DSQ_DIR}/scripts/collect_yaqa_dsv41.py" \
  --model-dir "${BASE_DIR}" \
  --cal-data "${HESS_DIR}/cal_1214.safetensors" \
  --out-dir "${HESS_DIR}" \
  --rows "${DSQ_YAQA_ROWS:-250}" \
  --cols 2048 \
  --tf32 \
  --hin-only \
  --ablit-corpus "${ABLIT_CORPUS}" \
  --ablit-rank "${ABLIT_RANK_SAVED}"

echo "=== [Ablit] Persisting wo_b Hin + directions to ${HF_HESSIANS_REPO} ==="
python3 "${DSQ_DIR}/scripts/upload_ablit.py" hess

echo "=== [Ablit] Building wo_b overlays: ranks ${ABLIT_RANKS:-1,4,8} x alphas ${ABLIT_ALPHAS:-1.0,1.5,2.0} ==="
python3 "${DSQ_DIR}/scripts/build_ablit_overlay.py" \
  --base-dir "${BASE_DIR}" \
  --hess-dir "${HESS_DIR}" \
  --wob-hin-dir "${HESS_DIR}" \
  --exl3-repo "${EXL3_DIR}" \
  --out-dir "${ABLIT_DIR}" \
  --bpw 5 \
  --alphas "${ABLIT_ALPHAS:-1.0,1.5,2.0}" \
  --ranks "${ABLIT_RANKS:-1,4,8}" \
  --direction-source "${ABLIT_DIRECTION_SOURCE:-thinking}" \
  --projected \
  --device 0

echo "=== [Ablit] Uploading overlays + run log to HF ==="
python3 "${DSQ_DIR}/scripts/upload_ablit.py" overlays

echo "=== [Ablit] DONE ==="
