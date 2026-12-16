#!/usr/bin/env bash
# Stage 1 (Remote Vast.ai 8x GPU box):
#   1. Install deps + clone/build patched exllamav3 (used in Stage 2 too)
#   2. Download deepseek-ai/DeepSeek-V4.1-Flash-1214 (510 GB)
#   3. Build in-domain 512K-token cal_1214.safetensors via 1214's encoding.py
#   4. Run TP=8 Smart-YAQA Hessian collection + 1214 refusal direction extraction
#   5. Upload ~8 GiB Hessians + ablit directions + cal_1214 to your HF staging repo
set -euo pipefail

source /root/.dsq_secrets

export WORKSPACE=/workspace
export BASE_DIR="${WORKSPACE}/ds41-1214"
export HESS_DIR="${WORKSPACE}/yaqa_hess"
export CAL_FILE="${WORKSPACE}/cal_1214.safetensors"
export DSQ_DIR="${WORKSPACE}/DSQ"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PIP_BREAK_SYSTEM_PACKAGES=1

mkdir -p "${WORKSPACE}" "${HESS_DIR}" "${WORKSPACE}/logs"

echo "=== [Stage 1] Checking GPU & disk ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv
df -h "${WORKSPACE}"

echo "=== [Stage 1] Installing OS & Python dependencies ==="
apt-get update -qq && apt-get install -y -qq git build-essential curl aria2 python3-dev ninja-build >/dev/null
python3 -m pip install -q --break-system-packages --upgrade-strategy only-if-needed \
  huggingface_hub hf-xet "safetensors>=0.6.0" datasets tokenizers transformers \
  sympy pyyaml ninja setuptools wheel packaging rich pillow marisa_trie pydantic "llguidance>=1.7.0"

echo "=== [Stage 1] Running 2s synthetic GPU & HF upload preflight ==="
python3 "${DSQ_DIR}/tests/test_yaqa_synthetic.py"
python3 - <<'PY'
import io, os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
assert hasattr(api, "upload_file") and hasattr(api, "upload_folder"), "HfApi missing upload_file/upload_folder"
api.upload_file(
    path_or_fileobj=io.BytesIO(b"preflight-ok\n"),
    path_in_repo="logs/preflight_ok.txt",
    repo_id=os.environ["HF_HESSIANS_REPO"],
    repo_type="model",
    commit_message="stage1 preflight check",
)
print(" [preflight] HfApi.upload_file & upload_folder verified!")
PY

echo "=== [Stage 1] Downloading deepseek-ai/DeepSeek-V4.1-Flash-1214 (510 GB via aria2c) ==="
python3 "${DSQ_DIR}/scripts/download_1214.py" \
  --repo "deepseek-ai/DeepSeek-V4.1-Flash-1214" \
  --revision "8108c1f477ea07125394e8be834696f6f9b13cfe" \
  --out-dir "${BASE_DIR}" \
  --workers 4 \
  --connections 8

echo "=== [Stage 1] Building 1214-templated calibration set (250 x 2048) ==="
if [ ! -f "${CAL_FILE}" ]; then
  python3 "${DSQ_DIR}/scripts/build_cal_1214.py" \
    --model-dir "${BASE_DIR}" \
    --out "${CAL_FILE}" \
    --rows 250 \
    --cols 2048 \
    --seed 1214
fi

YAQA_ROWS="${DSQ_YAQA_ROWS:-250}"
echo "=== [Stage 1] Running TP=${NGPUS:-auto} Smart-YAQA (${YAQA_ROWS} rows) + 1214 Abliteration collector ==="
NGPUS=$(nvidia-smi -L | wc -l)
ABLIT_CORPUS="${ABLIT_CORPUS:-${DSQ_DIR}/recipe/ablit_corpus_v2.json}"
python3 -m torch.distributed.run --standalone --nproc-per-node="${NGPUS}" \
  "${DSQ_DIR}/scripts/collect_yaqa_dsv41.py" \
  --model-dir "${BASE_DIR}" \
  --cal-data "${CAL_FILE}" \
  --out-dir "${HESS_DIR}" \
  --rows "${YAQA_ROWS}" \
  --cols 2048 \
  --tf32 \
  --ablit-corpus "${ABLIT_CORPUS}"

echo "=== [Stage 1] Generating YAQA-guided 2.86 bpw Hybrid recipe ==="
python3 "${DSQ_DIR}/scripts/make_recipe.py" \
  --sensitivity "${HESS_DIR}/layer_sensitivity.json" \
  --n-25-layers 13 \
  --out-yaml "${HESS_DIR}/recipe_1214_yaqa_2.86bpw.yaml" \
  --out-w2-layers "${HESS_DIR}/selective_w2_layers.txt"

cp "${CAL_FILE}" "${HESS_DIR}/cal_1214.safetensors"
cp "${CAL_FILE%.safetensors}.manifest.json" "${HESS_DIR}/cal_1214.manifest.json"

echo "=== [Stage 1] Archiving & uploading Smart-YAQA Hessians + ablit directions to ${HF_HESSIANS_REPO} ==="
tar -cf "${WORKSPACE}/yaqa_hess.tar" -C "${WORKSPACE}" yaqa_hess
ls -lh "${WORKSPACE}/yaqa_hess.tar"
python3 - <<'PY'
import os, time
from pathlib import Path
from huggingface_hub import HfApi

api = HfApi(token=os.environ["HF_TOKEN"])
repo = os.environ["HF_HESSIANS_REPO"]
api.create_repo(repo_id=repo, repo_type="model", private=True, exist_ok=True)

ws = Path(os.environ["WORKSPACE"])
hess = Path(os.environ["HESS_DIR"])
uploads = [
    (ws / "yaqa_hess.tar", "yaqa_hess.tar"),
    (hess / "layer_sensitivity.json", "layer_sensitivity.json"),
    (hess / "recipe_1214_yaqa_2.86bpw.yaml", "recipe_1214_yaqa_2.86bpw.yaml"),
    (hess / "selective_w2_layers.txt", "selective_w2_layers.txt"),
    (hess / "ablit_directions.safetensors", "ablit_directions.safetensors"),
    (hess / "ablit_report.json", "ablit_report.json"),
    (hess / "cal_1214.safetensors", "cal_1214.safetensors"),
    (hess / "cal_1214.manifest.json", "cal_1214.manifest.json"),
]

for local_p, remote_p in uploads:
    if not local_p.exists():
        continue
    sz_mb = local_p.stat().st_size / 1024**2
    for attempt in range(1, 4):
        try:
            t0 = time.time()
            api.upload_file(
                path_or_fileobj=str(local_p),
                path_in_repo=remote_p,
                repo_id=repo,
                repo_type="model",
                commit_message=f"stage1: upload {remote_p}",
            )
            print(f" [ul] Uploaded {remote_p} ({sz_mb:.1f} MiB) in {time.time()-t0:.1f}s", flush=True)
            break
        except Exception as e:
            print(f" [ul] Retry {attempt}/3 for {remote_p}: {e}", flush=True)
            if attempt == 3:
                raise
            time.sleep(5 * attempt)

print("Stage 1 Hessians archive & artifacts uploaded successfully!", flush=True)
PY
rm -f "${WORKSPACE}/yaqa_hess.tar"

echo "=== [Stage 1] DONE ==="
