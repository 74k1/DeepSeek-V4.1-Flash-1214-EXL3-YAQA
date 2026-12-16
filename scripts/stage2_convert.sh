#!/usr/bin/env bash
# Stage 2 (Runs right on the same 8x RTX PRO 6000 box — or a fresh 2x PRO 6000 box):
#   1. Clone & patch upstream turboderp-org/exllamav3 (+ build CUDA ext for sm_120)
#   2. Run Smart-YAQA + Selective w2 Two-Sided + EAQ (-mae 0.01) EXL3 conversion across all GPUs
#   3. Build matching 1214 104-tensor wo_b abliteration overlay (layers 10..35 @ 5 bpw)
#   4. Verify every TensorFold fa8853a0 invariant + smoke test + write SHA256SUMS
#   5. Upload stock pack + ablit overlay to your target HF repos (${HF_TARGET_REPO}, ${HF_ABLIT_REPO})
set -euo pipefail

source /root/.dsq_secrets

export WORKSPACE=/workspace
export BASE_DIR="${WORKSPACE}/ds41-1214"
export HESS_DIR="${WORKSPACE}/yaqa_hess"
export CAL_FILE="${HESS_DIR}/cal_1214.safetensors"
export WORK_DIR="${WORKSPACE}/exl3_work"
export OUT_DIR="${WORKSPACE}/ds41-1214-exl3-yaqa"
export WOB_HIN_DIR="${WORKSPACE}/wob_hin"
export EXL3_DIR="${WORKSPACE}/exllamav3"
export DSQ_DIR="${WORKSPACE}/DSQ"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PIP_BREAK_SYSTEM_PACKAGES=1

mkdir -p "${WORK_DIR}" "${OUT_DIR}" "${WOB_HIN_DIR}" "${HESS_DIR}"

echo "=== [Stage 2] Ensuring OS & Python dependencies ==="
apt-get update -qq && apt-get install -y -qq git build-essential curl aria2 python3-dev ninja-build >/dev/null
python3 -m pip install -q --break-system-packages --upgrade-strategy only-if-needed \
  huggingface_hub hf-xet "safetensors>=0.6.0" datasets tokenizers transformers \
  sympy pyyaml ninja setuptools wheel packaging rich pillow marisa_trie pydantic "llguidance>=1.7.0"

echo "=== [Stage 2] Verifying HF upload API ==="
python3 - <<'PY'
import io, os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
assert hasattr(api, "upload_file") and hasattr(api, "upload_folder"), "HfApi missing upload methods"
api.upload_file(
    path_or_fileobj=io.BytesIO(b"stage2-preflight-ok\n"),
    path_in_repo="logs/stage2_preflight_ok.txt",
    repo_id=os.environ["HF_HESSIANS_REPO"],
    repo_type="model",
    commit_message="stage2 preflight check",
)
print(" [preflight] Stage 2 HfApi verified!")
PY

if [ ! -f "${HESS_DIR}/layer_sensitivity.json" ]; then
  echo "=== [Stage 2] Downloading yaqa_hess.tar from ${HF_HESSIANS_REPO} ==="
  python3 - <<'PY'
import os
from huggingface_hub import hf_hub_download
p = hf_hub_download(
    repo_id=os.environ["HF_HESSIANS_REPO"],
    filename="yaqa_hess.tar",
    local_dir=os.environ["WORKSPACE"],
    token=os.environ["HF_TOKEN"],
)
print("Downloaded", p)
PY
  tar -xf "${WORKSPACE}/yaqa_hess.tar" -C "${WORKSPACE}"
  rm -f "${WORKSPACE}/yaqa_hess.tar"
fi

if [ ! -f "${BASE_DIR}/model.safetensors.index.json" ]; then
  echo "=== [Stage 2] Downloading deepseek-ai/DeepSeek-V4.1-Flash-1214 (510 GB via aria2c) ==="
  python3 "${DSQ_DIR}/scripts/download_1214.py" \
    --repo "deepseek-ai/DeepSeek-V4.1-Flash-1214" \
    --revision "8108c1f477ea07125394e8be834696f6f9b13cfe" \
    --out-dir "${BASE_DIR}" \
    --workers 8 \
    --connections 8
fi

echo "=== [Stage 2] Cloning & patching turboderp-org/exllamav3 ==="
if [ ! -d "${EXL3_DIR}" ]; then
  git clone --depth 1 https://github.com/turboderp-org/exllamav3.git "${EXL3_DIR}"
fi
python3 "${DSQ_DIR}/patches/apply_exllamav3_patches.py" "${EXL3_DIR}"

echo "=== [Stage 2] Building exllamav3 CUDA extension (native arch fast build) ==="
cd "${EXL3_DIR}"
CUDA_ARCH=$(python3 -c 'import torch; m,n=torch.cuda.get_device_capability(0); print(f"{m}.{n}")')
echo "    Detected CUDA compute capability: ${CUDA_ARCH}"
TORCH_CUDA_ARCH_LIST="${CUDA_ARCH}" MAX_JOBS="$(nproc)" python3 -m pip install -q --break-system-packages --no-build-isolation --no-deps -e .

echo "=== [Stage 2] Running 2s GPU preflight on patched exllamav3 (PLE capture + two-sided + stacked batch + no_swap) ==="
EXL3_FORCE_FP16_SCALES=1 python3 - <<'PY'
import inspect, os, sys, tempfile
import torch
sys.path.insert(0, os.environ["EXL3_DIR"])
from exllamav3.modules.ple import PLELayer
from exllamav3.modules.quant.exl3_lib import quantize as exl3_q
from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3, quantize_exl3_batch
from exllamav3.modules.quant.exl3_lib.hessian_packed import pack as pack_hin, unpack as unpack_hin
from exllamav3.loader.safetensors_alt import save_file

ple_src = inspect.getsource(PLELayer.forward_streams)
assert '"capture" not in params' in ple_src, "PLELayer capture patch missing empty-dict guard!"
assert 'not params.get("capture")' not in ple_src, "PLELayer still has falsy empty-dict capture bug!"

dev = torch.device("cuda:0")
torch.manual_seed(0)
w = torch.randn(256, 256, dtype=torch.float32, device=dev) * 0.05
x = torch.randn(512, 256, dtype=torch.float32, device=dev)
H_in = unpack_hin(pack_hin((x.T @ x).cpu()), 256).to(dev)
H_out = (torch.eye(256, dtype=torch.float32) + 0.05 * torch.randn(256, 256)).float()
H_out = H_out @ H_out.T
def mk_h(key):
    return {
        "H": H_in.clone(),
        "H_swap_device": dev,
        "first_key": key,
        "count": 512,
        "finalized": False,
        "num_total": 0,
        "inf_nan": torch.zeros(2, dtype=torch.long, device=dev),
        "device": dev,
    }
q_args = {
    "seed": 10,
    "K": 5,
    "devices": [0],
    "device_ratios": None,
    "apply_out_scales": None,
    "out_hessian_diag": H_out.diagonal().clone(),
    "H_out": H_out,
    "scaled_hessian": True,
    "mul1": True,
    "key": "preflight.wo_b",
}
_, proxy_err, q_tensors = quantize_exl3(w, mk_h("preflight.wo_b"), q_args, return_weight_q=False)
assert set(q_tensors.keys()) == {"suh", "svh", "trellis", "mul1"}, f"Unexpected EXL3 keys: {sorted(q_tensors.keys())}"

# Verify stacked EAQ (w1/w3 pairs sharing per-expert H_data) with scaled_hessian=True and NO_SWAP=True
exl3_q.NO_SWAP = True
h0, h1 = mk_h("preflight.e0.w1"), mk_h("preflight.e1.w1")
ws = [torch.randn(256, 256, dtype=torch.float16, device=dev) * 0.05 for _ in range(4)]
qas = [
    {"seed": 10, "K": 3, "devices": [0], "device_ratios": None, "apply_out_scales": None, "scaled_hessian": True, "mul1": True, "key": f"preflight.t{i}"}
    for i in range(4)
]
res = quantize_exl3_batch(ws, [h0, h0, h1, h1], qas)
assert len(res) == 4 and all(set(qt.keys()) == {"suh", "svh", "trellis", "mul1"} for _, qt in res), "Stacked batch quant failed!"
if torch.cuda.device_count() >= 2:
    with tempfile.NamedTemporaryFile(suffix=".safetensors") as tf:
        save_file({"a": torch.zeros(16, device="cuda:0"), "b": torch.ones(16, device="cuda:1")}, tf.name)
print(f" [preflight] Patched exllamav3 + two-sided + stacked batch + multi-GPU no_swap save OK (proxy_err={proxy_err:.6f})")
PY

RECIPE_YAML="${HESS_DIR}/recipe_1214_yaqa_2.86bpw.yaml"
SEL_W2=$(tr -d '\n' < "${HESS_DIR}/selective_w2_layers.txt")
NGPUS=$(nvidia-smi -L | wc -l)
DEV_LIST=$(seq -s, 0 $((NGPUS - 1)))
MIN_GPU_VRAM_GB=$(python3 -c 'import torch; print(int(min(torch.cuda.get_device_properties(i).total_memory for i in range(torch.cuda.device_count())) / 1024**3))')

NO_SWAP_FLAG=""
if [ "${MIN_GPU_VRAM_GB}" -ge 120 ]; then
  export EXL3_MOE_AFF_BATCH=384
  NO_SWAP_FLAG="--no_swap"
elif [ "${MIN_GPU_VRAM_GB}" -ge 70 ]; then
  export EXL3_MOE_AFF_BATCH=128
  NO_SWAP_FLAG="--no_swap"
else
  export EXL3_MOE_AFF_BATCH=64
fi

echo "=== [Stage 2] Starting EXL3 conversion on devices=${DEV_LIST} (min_vram=${MIN_GPU_VRAM_GB} GiB, no_swap='${NO_SWAP_FLAG}', moe_aff_batch=${EXL3_MOE_AFF_BATCH}) ==="
echo "    Recipe: ${RECIPE_YAML}"
echo "    Selective two-sided w2 layers: ${SEL_W2}"

export EXL3_FORCE_FP16_SCALES=1
export EXL3_SKIP_NGRAM_COPY=1
export EXL3_CAPTURE_AFF_2X=1
export EXL3_STACK_SCALED_GROUPS=1
export EXL3_SELECTIVE_W2_LAYERS="${SEL_W2}"
export EXL3_SAVE_WOB_HIN_DIR="${WOB_HIN_DIR}"

RESUME_FLAG=""
if [ -f "${WORK_DIR}/ckpt/job.json" ]; then
  echo "    Resuming existing job in ${WORK_DIR}"
  RESUME_FLAG="-r"
fi

if [ -n "${RESUME_FLAG}" ]; then
  python3 "${EXL3_DIR}/convert.py" -w "${WORK_DIR}" -r -d "${DEV_LIST}" ${NO_SWAP_FLAG}
else
  python3 "${EXL3_DIR}/convert.py" \
    -i "${BASE_DIR}" \
    -o "${OUT_DIR}" \
    -w "${WORK_DIR}" \
    -rcp "${RECIPE_YAML}" \
    -hq \
    -hb 6 \
    -mb 4 \
    -vb 16 \
    -cb mul1 \
    --out_scales yaqa \
    -hess "${HESS_DIR}" \
    -mae 0.01 \
    -mar 262144 \
    -cd "${CAL_FILE}" \
    -cr 250 \
    -cc 2048 \
    -ss 5120 \
    -cpi 120 \
    -d "${DEV_LIST}" \
    ${NO_SWAP_FLAG}
fi

# convert.py prints " !! Error: ..." and exits 0 if prepare() fails; verify output exists!
if [ ! -f "${OUT_DIR}/model.safetensors.index.json" ]; then
  echo "FATAL: EXL3 conversion did not produce ${OUT_DIR}/model.safetensors.index.json!" >&2
  exit 1
fi

echo "=== [Stage 2] Verifying stock pack against TensorFold fa8853a0 binary invariants ==="
cp "${RECIPE_YAML}" "${OUT_DIR}/recipe_1214_yaqa_2.86bpw.yaml"
cp "${HESS_DIR}/layer_sensitivity.json" "${OUT_DIR}/layer_sensitivity.json"

python3 "${DSQ_DIR}/scripts/verify_pack.py" \
  --pack-dir "${OUT_DIR}" \
  --base-dir "${BASE_DIR}"

export ABLIT_DIR="${WORKSPACE}/ds41-1214-ablit"
mkdir -p "${ABLIT_DIR}"

echo "=== [Stage 2] Building 1214 wo_b abliteration overlays (layers 10..35, 104 tensors each, ranks ${ABLIT_RANKS:-1,4}, alphas ${ABLIT_ALPHAS:-1.0,1.5,2.0}) ==="
python3 "${DSQ_DIR}/scripts/build_ablit_overlay.py" \
  --base-dir "${BASE_DIR}" \
  --hess-dir "${HESS_DIR}" \
  --wob-hin-dir "${WOB_HIN_DIR}" \
  --exl3-repo "${EXL3_DIR}" \
  --out-dir "${ABLIT_DIR}" \
  --stock-dir "${OUT_DIR}" \
  --bpw 5 \
  --alphas "${ABLIT_ALPHAS:-1.0,1.5,2.0}" \
  --ranks "${ABLIT_RANKS:-1,4}" \
  --direction-source "${ABLIT_DIRECTION_SOURCE:-thinking}" \
  --projected \
  --device 0

echo "=== [Stage 2] Uploading PURE STOCK pack to ${HF_TARGET_REPO} ==="
python3 - <<'PY'
import os, time
from huggingface_hub import HfApi

api = HfApi(token=os.environ["HF_TOKEN"])
stock_repo = os.environ["HF_TARGET_REPO"]
ablit_repo = os.environ["HF_ABLIT_REPO"]

api.create_repo(repo_id=stock_repo, repo_type="model", private=True, exist_ok=True)
for attempt in range(1, 4):
    try:
        t0 = time.time()
        api.upload_folder(
            repo_id=stock_repo,
            repo_type="model",
            folder_path=os.environ["OUT_DIR"],
            commit_message="Upload DeepSeek-V4.1-Flash-1214 Smart-YAQA EXL3 ~2.86 bpw pack",
        )
        print(f"Uploaded pure stock pack to {stock_repo} in {(time.time()-t0)/60:.1f}m", flush=True)
        break
    except Exception as e:
        print(f" [ul] Retry {attempt}/3 stock upload: {e}", flush=True)
        if attempt == 3:
            raise
        time.sleep(10 * attempt)

api.create_repo(repo_id=ablit_repo, repo_type="model", private=True, exist_ok=True)
for attempt in range(1, 4):
    try:
        t0 = time.time()
        api.upload_folder(
            repo_id=ablit_repo,
            repo_type="model",
            folder_path=os.environ["ABLIT_DIR"],
            commit_message="Upload DeepSeek-V4.1-Flash-1214 wo_b abliteration overlays (one directory per alpha)",
        )
        print(f"Uploaded separate 104-tensor ablit overlay to {ablit_repo} in {time.time()-t0:.1f}s", flush=True)
        break
    except Exception as e:
        print(f" [ul] Retry {attempt}/3 ablit upload: {e}", flush=True)
        if attempt == 3:
            raise
        time.sleep(5 * attempt)
PY

TOTAL_VRAM_GB=$(python3 -c 'import torch; print(int(sum(torch.cuda.get_device_properties(i).total_memory for i in range(torch.cuda.device_count())) / 1024**3))')
if [ "${TOTAL_VRAM_GB}" -ge 280 ]; then
  echo "=== [Stage 2] Total VRAM=${TOTAL_VRAM_GB} GiB >= 280 GiB: running post-upload GPU smoke test ==="
  python3 "${DSQ_DIR}/scripts/verify_pack.py" \
    --pack-dir "${OUT_DIR}" \
    --base-dir "${BASE_DIR}" \
    --exl3-repo "${EXL3_DIR}" \
    --smoke-only || echo " [warn] Optional GPU smoke test failed (verified pack is already uploaded to HF)"
else
  echo "=== [Stage 2] Total VRAM=${TOTAL_VRAM_GB} GiB < 280 GiB: static invariants verified; skipping full-pack GPU load ==="
fi

echo "=== [Stage 2] ALL DONE! ==="
