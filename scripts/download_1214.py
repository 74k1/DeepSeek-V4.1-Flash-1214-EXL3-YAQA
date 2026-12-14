#!/usr/bin/env python3
"""Fail-closed, observable parallel downloader for deepseek-ai/DeepSeek-V4.1-Flash-1214.

Avoids hf-xet multi-worker CAS deadlocks on high-core-count hosts by:
  1. Downloading small metadata/code files via huggingface_hub.snapshot_download.
  2. Downloading all 48 safetensors shards via aria2c (direct CloudFront HTTP/2
     range streams with stall detection, automatic resume, and exact size checks).
  3. Logging per-shard throughput and aggregate ETA after every completed file.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download


def download_shard_aria2(
    repo_id: str,
    revision: str,
    rel_path: str,
    expected_size: int,
    dest_dir: Path,
    token: str | None,
    connections: int = 8,
    max_attempts: int = 4,
) -> tuple[str, int, float]:
    out_path = dest_dir / rel_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and out_path.stat().st_size == expected_size:
        return rel_path, expected_size, 0.0

    url = f"https://huggingface.co/{repo_id}/resolve/{revision}/{rel_path}"
    t0 = time.time()
    last_err = ""
    for attempt in range(1, max_attempts + 1):
        cmd = [
            "aria2c",
            "--dir", str(out_path.parent),
            "--out", out_path.name,
            "--continue=true",
            "--file-allocation=none",
            "--allow-overwrite=true",
            "--auto-file-renaming=false",
            f"--max-connection-per-server={connections}",
            f"--split={connections}",
            "--min-split-size=16M",
            "--max-tries=5",
            "--retry-wait=3",
            "--timeout=30",
            "--connect-timeout=15",
            "--lowest-speed-limit=256K",
            "--console-log-level=error",
            "--summary-interval=0",
            url,
        ]

        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0 and out_path.exists() and out_path.stat().st_size == expected_size:
            return rel_path, expected_size, time.time() - t0
        actual = out_path.stat().st_size if out_path.exists() else -1
        last_err = f"rc={proc.returncode} size={actual}/{expected_size} stderr={(proc.stderr or proc.stdout)[-300:]}"
        print(f" [dl] retry {attempt}/{max_attempts} for {rel_path}: {last_err}", flush=True)
        time.sleep(min(5 * attempt, 15))

    raise RuntimeError(f"Failed downloading {rel_path} after {max_attempts} attempts: {last_err}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Observable aria2c downloader for DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--repo", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--revision", default="8108c1f477ea07125394e8be834696f6f9b13cfe")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--connections", type=int, default=8)
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN") or None
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f" [dl] Fetching non-safetensors metadata/code from {args.repo}@{args.revision[:12]}...", flush=True)
    snapshot_download(
        repo_id=args.repo,
        revision=args.revision,
        local_dir=str(args.out_dir),
        ignore_patterns=["*.safetensors"],
        token=token,
        max_workers=8,
    )

    api = HfApi(token=token)
    info = api.repo_info(repo_id=args.repo, revision=args.revision, files_metadata=True)
    shards = sorted(
        [(s.rfilename, int(s.size)) for s in info.siblings if s.rfilename.endswith(".safetensors") and s.size],
        key=lambda x: (-x[1], x[0]),
    )
    total_bytes = sum(sz for _, sz in shards)
    print(
        f" [dl] Downloading {len(shards)} safetensors shards ({total_bytes / 1024**3:.1f} GiB) "
        f"via aria2c (workers={args.workers}, conns={args.connections})...",
        flush=True,
    )

    done_bytes = 0
    done_count = 0
    lock = threading.Lock()
    t_start = time.time()

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(
                download_shard_aria2,
                args.repo,
                args.revision,
                rel,
                sz,
                args.out_dir,
                token,
                args.connections,
            ): (rel, sz)
            for rel, sz in shards
        }
        for fut in as_completed(futs):
            rel, sz, dt = fut.result()
            with lock:
                done_count += 1
                done_bytes += sz
                elapsed = max(time.time() - t_start, 0.1)
                rate_mbs = (done_bytes / 1e6) / elapsed
                rem_s = (total_bytes - done_bytes) / max(done_bytes / elapsed, 1.0)
                print(
                    f" [dl] {done_count:2d}/{len(shards)} {rel} ({sz / 1024**3:.2f} GiB in {dt:.1f}s) | "
                    f"total {done_bytes / 1024**3:.1f}/{total_bytes / 1024**3:.1f} GiB | "
                    f"avg {rate_mbs:.0f} MB/s | ETA {rem_s / 60:.1f}m",
                    flush=True,
                )

    print(
        f" [dl] All {len(shards)} shards verified ({total_bytes / 1024**3:.1f} GiB) in {(time.time() - t_start) / 60:.1f}m!",
        flush=True,
    )


if __name__ == "__main__":
    main()
