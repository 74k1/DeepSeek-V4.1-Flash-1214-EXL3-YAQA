#!/usr/bin/env bash
# Smoke-test a running DeepSeek-V4.1-Flash-1214 endpoint (models + arithmetic canary
# + optional OpenAI `prediction` copy-drafting check from MiaAI-Lab patch 0072).
#
# Usage:
#   ./serve/smoke_test.sh [API_URL] [MODEL_ID] [--with-prediction]
set -euo pipefail

API_URL="${1:-http://127.0.0.1:8888}"
MODEL="${2:-DeepSeek-V4.1-Flash-1214}"
WITH_PREDICTION="${3:-}"

echo "=== Checking ${API_URL}/v1/models ==="
curl -fsS "${API_URL}/v1/models" | python3 -m json.tool

echo "=== Running deterministic 17 * 23 == 391 canary on ${MODEL} ==="
python3 - "${API_URL}" "${MODEL}" "${WITH_PREDICTION}" <<'PY'
import json, re, sys, time, urllib.request

api, model, with_pred = sys.argv[1], sys.argv[2], sys.argv[3]

def post(body):
    t0 = time.time()
    req = urllib.request.Request(
        f"{api}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        resp = json.loads(r.read().decode())
    return resp, time.time() - t0

resp, dt = post({
    "model": model,
    "messages": [{"role": "user", "content": "What is 17 * 23? Answer with just the number."}],
    "temperature": 0,
    "reasoning_effort": "low",
    "max_tokens": 128,
})
msg = resp["choices"][0]["message"]
content = msg.get("content") or ""
usage = resp.get("usage") or {}
print(f"Answer ({dt:.2f}s): {content.strip()!r} | usage={usage}")
assert re.search(r"\b391\b", content), f"Expected 391 in answer, got: {content!r}"
print("PASS: 391 canary verified!")

if with_pred == "--with-prediction":
    snippet = "def add(a: int, b: int) -> int:\n    return a + b\n"
    resp2, dt2 = post({
        "model": model,
        "messages": [{"role": "user", "content": f"Repeat this code verbatim with no markdown fences:\n{snippet}"}],
        "prediction": {"type": "content", "content": snippet},
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
        "max_tokens": 64,
    })
    content2 = (resp2["choices"][0]["message"].get("content") or "").strip()
    print(f"Prediction check ({dt2:.2f}s): {content2!r} | usage={resp2.get('usage') or {}}")
    assert "return a + b" in content2, f"Unexpected prediction response: {content2!r}"
    print("PASS: OpenAI prediction copy-drafting verified!")
PY
