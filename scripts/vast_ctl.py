#!/usr/bin/env python3
"""Thin-client Vast.ai REST API + SSH controller for DSQ.

Reads credentials from DSQ/.env without ever printing secrets.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
API_BASE = "https://console.vast.ai/api/v0"
API_V1 = "https://console.vast.ai/api/v1"


def load_env(env_path: Path | None = None) -> dict[str, str]:
    path = env_path or (ROOT / ".env")
    env: dict[str, str] = {}
    if path.exists():
        for raw in path.read_text().splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            v = os.path.expandvars(v.strip().strip('"').strip("'"))
            env[k.strip()] = v
    for k in ("VAST_API_KEY", "HF_TOKEN", "HF_TARGET_REPO", "VAST_SSH_KEY"):
        if k in os.environ and os.environ[k]:
            env[k] = os.environ[k]
    return env


def api_request(
    env: dict[str, str],
    method: str,
    endpoint: str,
    payload: dict | None = None,
    timeout: int = 30,
) -> dict:
    key = env.get("VAST_API_KEY", "")
    if not key:
        raise RuntimeError("VAST_API_KEY missing in .env")
    url = endpoint if endpoint.startswith("http") else f"{API_BASE}{endpoint}"
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {
        "Authorization": f"Bearer {key}",
        "Accept": "application/json",
    }
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read().decode("utf-8", "replace")
            return json.loads(body) if body.strip() else {}
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        raise RuntimeError(f"Vast API {method} {endpoint} failed ({e.code}): {body[:500]}") from None


def cmd_balance(env: dict[str, str], _args: argparse.Namespace) -> None:
    d = api_request(env, "GET", "/users/current/")
    print(json.dumps({
        "username": d.get("username") or d.get("email"),
        "credit": d.get("credit"),
        "balance": d.get("balance"),
        "ssh_key_set": bool(d.get("ssh_key")),
    }, indent=2))


def cmd_search(env: dict[str, str], args: argparse.Namespace) -> None:
    q: dict = {
        "verified": {"eq": True},
        "rentable": {"eq": True},
        "rented": {"eq": False},
        "gpu_total_ram": {"gte": int(args.min_vram_gb * 1024)},
        "gpu_ram": {"gte": int(args.min_per_gpu_gb * 1024)},
        "disk_space": {"gte": args.min_disk_gb},
        "cpu_ram": {"gte": int(args.min_ram_gb * 1024)},
        "inet_down": {"gte": args.min_dl_mbps},
        "reliability": {"gte": args.min_rel},
        "order": [["dph_total", "asc"]],
        "type": "on-demand",
        "limit": args.limit,
    }
    if args.num_gpus:
        q["num_gpus"] = {"eq": args.num_gpus}
    if args.gpu_name:
        q["gpu_name"] = {"eq": args.gpu_name}
    offers = api_request(env, "POST", "/bundles/", q).get("offers", [])
    for o in offers:
        dl_c = o.get("inet_down_cost", 0) * 510
        ul_c = o.get("inet_up_cost", 0) * 205
        print(
            f"id={o['id']} | {o['num_gpus']}x {o['gpu_name']} "
            f"({o['gpu_total_ram']/1024:.0f}GB VRAM) | "
            f"RAM={o['cpu_ram']/1024:.0f}GB | disk={o['disk_space']:.0f}GB | "
            f"dl={o['inet_down']:.0f}M ul={o['inet_up']:.0f}M | "
            f"${o['dph_total']:.2f}/hr | bw_715GB=${dl_c+ul_c:.2f} | cuda={o.get('cuda_max_good')} | "
            f"rel={o['reliability']:.3f} | {o.get('geolocation')}"
        )


def cmd_instances(env: dict[str, str], _args: argparse.Namespace) -> None:
    insts = api_request(env, "GET", f"{API_V1}/instances/").get("instances", [])
    if not insts:
        print("No active instances.")
        return
    for inst in insts:
        print(
            f"id={inst['id']} | status={inst.get('actual_status')}/{inst.get('cur_state')} | "
            f"{inst.get('num_gpus')}x {inst.get('gpu_name')} | "
            f"${inst.get('dph_total', 0):.2f}/hr | "
            f"ssh={inst.get('ssh_host')}:{inst.get('ssh_port')} | "
            f"label={inst.get('label')}"
        )


def cmd_create(env: dict[str, str], args: argparse.Namespace) -> None:
    payload = {
        "client_id": "me",
        "image": args.image,
        "disk": args.disk_gb,
        "runtype": "ssh_direct",
        "env": {"-p 22:22": "1"},
        "label": args.label,
        "onstart": args.onstart or "mkdir -p /workspace && touch /workspace/.dsq_ready",
    }
    res = api_request(env, "PUT", f"/asks/{args.offer_id}/", payload)
    print(json.dumps(res, indent=2))


def get_instance(env: dict[str, str], instance_id: int) -> dict:
    insts = api_request(env, "GET", f"{API_V1}/instances/").get("instances", [])
    for inst in insts:
        if int(inst["id"]) == instance_id:
            return inst
    raise RuntimeError(f"Instance {instance_id} not found")


def resolve_ssh_endpoint(inst: dict) -> tuple[str, str]:
    ports = inst.get("ports") or {}
    tcp22 = ports.get("22/tcp") or []
    if tcp22 and inst.get("public_ipaddr") and tcp22[0].get("HostPort"):
        return str(inst["public_ipaddr"]), str(tcp22[0]["HostPort"])
    return str(inst.get("ssh_host") or ""), str(inst.get("ssh_port") or "")


def ssh_base_args(env: dict[str, str], inst: dict) -> list[str]:
    key = env["VAST_SSH_KEY"]
    host, port = resolve_ssh_endpoint(inst)
    return [
        "-i", key,
        "-p", port,
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ConnectTimeout=15",
        "-o", "ServerAliveInterval=30",
        "-o", "LogLevel=ERROR",
        f"root@{host}",
    ]


def cmd_wait_ssh(env: dict[str, str], args: argparse.Namespace) -> None:
    deadline = time.time() + args.timeout
    while time.time() < deadline:
        inst = get_instance(env, args.instance_id)
        status = inst.get("actual_status")
        host, port = resolve_ssh_endpoint(inst)
        print(f"[wait] id={args.instance_id} status={status} ssh={host}:{port}", flush=True)
        if status == "running" and host and port:
            probe = subprocess.run(
                ["ssh", *ssh_base_args(env, inst), "echo DSQ_SSH_OK && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if probe.returncode == 0 and "DSQ_SSH_OK" in probe.stdout:
                print(probe.stdout.strip())
                return
        time.sleep(10)
    raise RuntimeError(f"Timed out waiting for SSH on instance {args.instance_id}")


def cmd_ssh(env: dict[str, str], args: argparse.Namespace) -> None:
    inst = get_instance(env, args.instance_id)
    cmd = ["ssh", *ssh_base_args(env, inst), args.command]
    rc = subprocess.call(cmd)
    sys.exit(rc)


def cmd_scp_up(env: dict[str, str], args: argparse.Namespace) -> None:
    inst = get_instance(env, args.instance_id)
    key = env["VAST_SSH_KEY"]
    host, port = resolve_ssh_endpoint(inst)
    cmd = [
        "scp", "-r",
        "-i", key,
        "-P", port,
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "LogLevel=ERROR",
        *args.src,
        f"root@{host}:{args.dst}",
    ]
    subprocess.run(cmd, check=True)


def cmd_push_secrets(env: dict[str, str], args: argparse.Namespace) -> None:
    """Securely write HF_TOKEN and HF_TARGET_REPO to /root/.dsq_secrets (0600) via SSH stdin."""
    inst = get_instance(env, args.instance_id)
    secret_blob = (
        f"export HF_TOKEN={shlex.quote(env['HF_TOKEN'])}\n"
        f"export HF_TARGET_REPO={shlex.quote(env['HF_TARGET_REPO'])}\n"
        f"export HF_HESSIANS_REPO={shlex.quote(env['HF_TARGET_REPO'] + '-hessians')}\n"
        f"export HF_ABLIT_REPO={shlex.quote(env['HF_TARGET_REPO'] + '-ablit')}\n"
    )
    proc = subprocess.run(
        ["ssh", *ssh_base_args(env, inst), "umask 077 && cat > /root/.dsq_secrets && chmod 600 /root/.dsq_secrets && echo SECRETS_OK"],
        input=secret_blob,
        text=True,
        capture_output=True,
        check=True,
    )
    print(proc.stdout.strip())


def cmd_logs(env: dict[str, str], args: argparse.Namespace) -> None:
    res = api_request(env, "PUT", f"/instances/request_logs/{args.instance_id}/", {"tail": str(args.tail)})
    url = res.get("result_url")
    if not url:
        print(json.dumps(res, indent=2))
        return
    time.sleep(2)
    with urllib.request.urlopen(url, timeout=20) as r:
        print(r.read().decode("utf-8", "replace"))


def cmd_hf_status(env: dict[str, str], _args: argparse.Namespace) -> None:
    """Fetch live logs/status.json from your HF staging repo over HTTPS 443."""
    repo = env["HF_TARGET_REPO"] + "-hessians"
    url = f"https://huggingface.co/{repo}/resolve/main/logs/status.json"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {env['HF_TOKEN']}"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            d = json.loads(r.read().decode("utf-8", "replace"))
            print(f"timestamp: {d.get('timestamp_utc')} | phase: {d.get('phase')} | detail: {d.get('detail')} | contract: {d.get('contract_id')}")
            if d.get("disk"):
                print("--- DISK ---\n" + d["disk"])
            if d.get("gpu"):
                print("--- GPUs ---\n" + d["gpu"])
            if d.get("log_tail"):
                print("--- LOG TAIL ---\n" + d["log_tail"][-3500:])
    except urllib.error.HTTPError as e:
        print(f"No status yet ({e.code})")


def cmd_push_pipeline(env: dict[str, str], _args: argparse.Namespace) -> None:
    """Upload DSQ scripts/, patches/, recipe/, tests/ to your HF staging repo under dsq-pipeline/."""
    import base64
    repo = env["HF_TARGET_REPO"] + "-hessians"
    files = []
    for sub in ("scripts", "patches", "recipe", "tests"):
        for p in sorted((ROOT / sub).rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                files.append((f"dsq-pipeline/{p.relative_to(ROOT).as_posix()}", p.read_bytes()))
    ndjson_lines = [
        json.dumps({"key": "header", "value": {"summary": "Upload DSQ autonomous pipeline scripts", "description": ""}})
    ]
    for path_in_repo, raw in files:
        ndjson_lines.append(json.dumps({
            "key": "file",
            "value": {
                "content": base64.b64encode(raw).decode("ascii"),
                "path": path_in_repo,
                "encoding": "base64",
            },
        }))
    body = ("\n".join(ndjson_lines) + "\n").encode("utf-8")
    req = urllib.request.Request(
        f"https://huggingface.co/api/models/{repo}/commit/main",
        data=body,
        headers={
            "Authorization": f"Bearer {env['HF_TOKEN']}",
            "Content-Type": "application/x-ndjson",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        res = json.loads(r.read().decode("utf-8", "replace"))
        print(f"Uploaded {len(files)} pipeline files to {repo}/dsq-pipeline/ -> commit {res.get('commitOid', '')[:12]}")


def cmd_launch_autonomous(env: dict[str, str], args: argparse.Namespace) -> None:
    """Launch a fully autonomous Vast.ai instance driven via official `onstart` (100% HTTPS)."""
    onstart = """#!/bin/bash
set -euo pipefail
export PIP_BREAK_SYSTEM_PACKAGES=1
export PATH="/opt/venv/bin:/opt/conda/bin:/usr/local/cuda/bin:/usr/local/bin:$PATH"
mkdir -p /workspace/logs
cat > /tmp/dsq_boot.py <<'PYEOF'
import json, os, urllib.request
req = urllib.request.Request(
    "https://console.vast.ai/api/v1/instances/",
    headers={"Authorization": "Bearer " + os.environ["VAST_API_KEY"]},
)
insts = json.loads(urllib.request.urlopen(req, timeout=20).read()).get("instances", [])
m = [str(i["id"]) for i in insts if i.get("label") == os.environ.get("DSQ_LABEL")]
open("/tmp/contract_id", "w").write(m[-1] if m else "")

repo = os.environ["HF_HESSIANS_REPO"]
url = f"https://huggingface.co/{repo}/resolve/main/dsq-pipeline/scripts/cloud_entrypoint.sh"
req2 = urllib.request.Request(url, headers={"Authorization": "Bearer " + os.environ["HF_TOKEN"]})
open("/tmp/cloud_entrypoint.sh", "wb").write(urllib.request.urlopen(req2, timeout=30).read())
PYEOF
python3 /tmp/dsq_boot.py
export VAST_CONTRACT_ID="$(cat /tmp/contract_id)"
chmod +x /tmp/cloud_entrypoint.sh
nohup bash /tmp/cloud_entrypoint.sh >/workspace/logs/boot.log 2>&1 &
"""
    payload = {
        "client_id": "me",
        "image": args.image,
        "disk": args.disk_gb,
        "runtype": "ssh_direct",
        "env": {
            "-p 22:22": "1",
            "HF_TOKEN": env["HF_TOKEN"],
            "HF_TARGET_REPO": env["HF_TARGET_REPO"],
            "HF_HESSIANS_REPO": env["HF_TARGET_REPO"] + "-hessians",
            "HF_ABLIT_REPO": env["HF_TARGET_REPO"] + "-ablit",
            "VAST_API_KEY": env["VAST_API_KEY"],
            "DSQ_LABEL": args.label,
            "DSQ_AUTO_DESTROY": "1" if args.auto_destroy else "0",
            "DSQ_STAGE": args.stage,
            "DSQ_YAQA_ROWS": str(args.yaqa_rows),
        },
        "label": args.label,
        "onstart": onstart,
    }
    res = api_request(env, "PUT", f"/asks/{args.offer_id}/", payload)
    print(json.dumps(res, indent=2))


def cmd_destroy(env: dict[str, str], args: argparse.Namespace) -> None:
    try:
        res = api_request(env, "DELETE", f"{API_V1}/instances/{args.instance_id}/")
    except RuntimeError:
        res = api_request(env, "DELETE", f"/instances/{args.instance_id}/")
    print(json.dumps(res, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description="Vast.ai controller for DSQ")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("balance").set_defaults(fn=cmd_balance)
    sub.add_parser("instances").set_defaults(fn=cmd_instances)

    ps = sub.add_parser("search")
    ps.add_argument("--min-vram-gb", type=float, default=500)
    ps.add_argument("--min-per-gpu-gb", type=float, default=78)
    ps.add_argument("--min-disk-gb", type=float, default=1500)
    ps.add_argument("--min-ram-gb", type=float, default=256)
    ps.add_argument("--min-dl-mbps", type=float, default=1000)
    ps.add_argument("--min-rel", type=float, default=0.98)
    ps.add_argument("--num-gpus", type=int, default=0)
    ps.add_argument("--gpu-name", type=str, default="")
    ps.add_argument("--limit", type=int, default=15)
    ps.set_defaults(fn=cmd_search)

    pc = sub.add_parser("create")
    pc.add_argument("offer_id", type=int)
    pc.add_argument("--image", default="pytorch/pytorch:2.14.1-cuda13.0-cudnn9-devel")
    pc.add_argument("--disk-gb", type=int, default=1800)
    pc.add_argument("--label", default="dsq-1214-yaqa")
    pc.add_argument("--onstart", default="")
    pc.set_defaults(fn=cmd_create)

    pw = sub.add_parser("wait-ssh")
    pw.add_argument("instance_id", type=int)
    pw.add_argument("--timeout", type=int, default=600)
    pw.set_defaults(fn=cmd_wait_ssh)

    px = sub.add_parser("ssh")
    px.add_argument("instance_id", type=int)
    px.add_argument("command")
    px.set_defaults(fn=cmd_ssh)

    pu = sub.add_parser("scp-up")
    pu.add_argument("instance_id", type=int)
    pu.add_argument("src", nargs="+")
    pu.add_argument("dst")
    pu.set_defaults(fn=cmd_scp_up)

    pk = sub.add_parser("push-secrets")
    pk.add_argument("instance_id", type=int)
    pk.set_defaults(fn=cmd_push_secrets)

    pd = sub.add_parser("destroy")
    pd.add_argument("instance_id", type=int)
    pd.set_defaults(fn=cmd_destroy)

    pl = sub.add_parser("logs")
    pl.add_argument("instance_id", type=int)
    pl.add_argument("--tail", type=int, default=120)
    pl.set_defaults(fn=cmd_logs)

    sub.add_parser("hf-status").set_defaults(fn=cmd_hf_status)
    sub.add_parser("push-pipeline").set_defaults(fn=cmd_push_pipeline)

    pa = sub.add_parser("launch-autonomous")
    pa.add_argument("offer_id", type=int)
    pa.add_argument("--image", default="pytorch/pytorch:2.14.1-cuda13.0-cudnn9-devel")
    pa.add_argument("--disk-gb", type=int, default=1800)
    pa.add_argument("--label", default="dsq-1214-yaqa-auto")
    pa.add_argument("--auto-destroy", action=argparse.BooleanOptionalAction, default=True)
    pa.add_argument("--stage", choices=("all", "stage1", "stage2", "ablit"), default="all")
    pa.add_argument("--yaqa-rows", type=int, default=250)
    pa.set_defaults(fn=cmd_launch_autonomous)

    args = p.parse_args()
    env = load_env()
    args.fn(env, args)


if __name__ == "__main__":
    main()
