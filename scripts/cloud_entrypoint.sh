#!/usr/bin/env bash
# Fully autonomous cloud entrypoint for Vast.ai `onstart` (zero SSH required; 100% HTTPS).
# Expects env vars: HF_TOKEN, HF_TARGET_REPO, HF_HESSIANS_REPO, HF_ABLIT_REPO, VAST_API_KEY
set -uo pipefail
export PIP_BREAK_SYSTEM_PACKAGES=1
export PATH="/opt/venv/bin:/opt/conda/bin:/usr/local/cuda/bin:/usr/local/bin:$PATH"

# Pick the Python interpreter that actually has CUDA PyTorch installed
for _pybin in /opt/venv/bin/python3 /opt/conda/bin/python3 /usr/local/bin/python3 /usr/bin/python3; do
  if [ -x "$_pybin" ] && "$_pybin" -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    export PATH="$(dirname "$_pybin"):$PATH"
    break
  fi
done

mkdir -p /workspace/logs /workspace/DSQ
LOGFILE=/workspace/logs/dsq.log
STATUS_FILE=/workspace/logs/status.json

# Write secrets to /root/.dsq_secrets (0600)
umask 077
cat > /root/.dsq_secrets <<EOF
export HF_TOKEN='${HF_TOKEN}'
export HF_TARGET_REPO='${HF_TARGET_REPO}'
export HF_HESSIANS_REPO='${HF_HESSIANS_REPO}'
export HF_ABLIT_REPO='${HF_ABLIT_REPO}'
EOF
chmod 600 /root/.dsq_secrets
umask 022

exec > >(tee -a "${LOGFILE}") 2>&1

update_status() {
  local phase="$1"
  local detail="$2"
  python3 - "$phase" "$detail" "$STATUS_FILE" "$LOGFILE" <<'PY' || true
import base64, json, os, subprocess, sys, time, urllib.request
phase, detail, status_file, logfile = sys.argv[1:5]
tail = ""
if os.path.exists(logfile):
    with open(logfile, "rb") as f:
        f.seek(0, os.SEEK_END)
        f.seek(max(0, f.tell() - 28000))
        tail = f.read().decode("utf-8", "replace")
try:
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu", "--format=csv,noheader"],
        text=True, timeout=5,
    )
except Exception:
    gpu = ""
try:
    disk = subprocess.check_output(["df", "-h", "/workspace"], text=True, timeout=5).strip()
except Exception:
    disk = ""
st = {
    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "phase": phase,
    "detail": detail,
    "contract_id": os.environ.get("VAST_CONTRACT_ID", ""),
    "disk": disk,
    "gpu": gpu.strip(),
    "log_tail": tail[-24000:],
}
raw = json.dumps(st, indent=2).encode("utf-8")
with open(status_file, "wb") as f:
    f.write(raw)

# Pure stdlib upload via HF NDJSON commit API (works before pip install!)
repo = os.environ["HF_HESSIANS_REPO"]
token = os.environ["HF_TOKEN"]
ndjson = (
    json.dumps({"key": "header", "value": {"summary": f"status: {phase}", "description": ""}}) + "\n" +
    json.dumps({"key": "file", "value": {"content": base64.b64encode(raw).decode("ascii"), "path": "logs/status.json", "encoding": "base64"}}) + "\n"
).encode("utf-8")
req = urllib.request.Request(
    f"https://huggingface.co/api/models/{repo}/commit/main",
    data=ndjson,
    headers={"Authorization": f"Bearer {token}", "Content-Type": "application/x-ndjson"},
    method="POST",
)
try:
    with urllib.request.urlopen(req, timeout=25) as r:
        r.read()
except Exception as e:
    print(f"[heartbeat] HF status upload err: {e}", flush=True)
PY
}

HB_PID=""
self_destroy() {
  local exit_code=$?
  set +e
  [ -n "${HB_PID}" ] && kill "${HB_PID}" 2>/dev/null || true
  sleep 1
  if [ "$exit_code" -eq 0 ]; then
    echo "=== [DSQ] PIPELINE SUCCEEDED! Uploading final status & destroying Vast.ai instance ==="
    update_status "completed" "All stages succeeded and uploaded to target HF repositories."
  else
    echo "=== [DSQ] PIPELINE FAILED (exit=${exit_code})! Uploading failure log & destroying Vast.ai instance ==="
    update_status "failed" "Pipeline exited with code ${exit_code}."
  fi
  if [ -n "${VAST_API_KEY:-}" ] && [ -n "${VAST_CONTRACT_ID:-}" ] && [ "${DSQ_AUTO_DESTROY:-1}" = "1" ]; then
    echo "=== [DSQ] Self-destroying contract ${VAST_CONTRACT_ID} ==="
    curl -fsS -X DELETE \
      -H "Authorization: Bearer ${VAST_API_KEY}" \
      "https://console.vast.ai/api/v1/instances/${VAST_CONTRACT_ID}/" || \
    curl -fsS -X DELETE \
      -H "Authorization: Bearer ${VAST_API_KEY}" \
      "https://console.vast.ai/api/v0/instances/${VAST_CONTRACT_ID}/" || true
  fi
}
trap self_destroy EXIT

set -e

echo "=== [DSQ] Autonomous Cloud Runner Started at $(date -u) ==="
echo "Contract: ${VAST_CONTRACT_ID:-unknown} | Target: ${HF_TARGET_REPO} | Ablit: ${HF_ABLIT_REPO}"
which python3 pip || true
python3 -c 'import sys, torch; print("Python:", sys.executable, sys.version.split()[0], "| torch:", torch.__version__, "| cuda:", torch.version.cuda, "| gpus:", torch.cuda.device_count())' || python3 --version || true
nvidia-smi --query-gpu=index,name,memory.total --format=csv || true

update_status "boot" "Container booted; installing huggingface_hub and pulling dsq-pipeline"

# Start background heartbeat every 120s
(
  while true; do
    sleep 120
    update_status "running" "heartbeat"
  done
) &
HB_PID=$!

# Use python3 -m pip with --break-system-packages (Ubuntu 24.04 PEP 668)
python3 -m pip install -q --break-system-packages --upgrade huggingface_hub hf-xet hf_transfer

python3 - <<'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id=os.environ["HF_HESSIANS_REPO"],
    allow_patterns=["dsq-pipeline/**"],
    local_dir="/workspace/_dl",
    token=os.environ["HF_TOKEN"],
)
PY
cp -a /workspace/_dl/dsq-pipeline/* /workspace/DSQ/
chmod +x /workspace/DSQ/scripts/*.sh /workspace/DSQ/scripts/*.py /workspace/DSQ/patches/*.py

DSQ_STAGE="${DSQ_STAGE:-all}"
echo "=== [DSQ] Mode: DSQ_STAGE=${DSQ_STAGE} | DSQ_YAQA_ROWS=${DSQ_YAQA_ROWS:-250} ==="

if [ "${DSQ_STAGE}" = "all" ] || [ "${DSQ_STAGE}" = "stage1" ]; then
  update_status "stage1" "Running Stage 1 (download 1214 + cal + Smart-YAQA + 1214 ablit directions + tar upload)"
  bash /workspace/DSQ/scripts/stage1_yaqa.sh
fi

if [ "${DSQ_STAGE}" = "all" ] || [ "${DSQ_STAGE}" = "stage2" ]; then
  update_status "stage2" "Running Stage 2 (EXL3 YAQA+EAQ conversion + 1214 ablit overlay + verify + upload)"
  bash /workspace/DSQ/scripts/stage2_convert.sh
fi

if [ "${DSQ_STAGE}" = "ablit" ]; then
  update_status "ablit" "Running ablit v2 (forward-only wo_b Hin + refusal bases + overlay grid + upload)"
  bash /workspace/DSQ/scripts/stage_ablit.sh
fi

echo "=== [DSQ] Complete (${DSQ_STAGE})! ==="
