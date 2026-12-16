#!/usr/bin/env python3
"""Upload abliteration v2 artifacts to the private hessians repo and the ablit repo.

Two modes so a build failure cannot lose the collector output:
  hess      stage and upload `wob_hin/*.hin.safetensors` plus v2 directions/report to hessians
  overlays  copy METHODS.md, upload the overlay tree to the ablit repo, and upload the run log
"""
from __future__ import annotations

import argparse
import os
import shutil
import time
from pathlib import Path

from huggingface_hub import HfApi


def retry(label: str, fn, attempts: int = 3) -> None:
    for attempt in range(1, attempts + 1):
        try:
            t0 = time.time()
            fn()
            print(f" [ul] {label} in {time.time()-t0:.1f}s", flush=True)
            return
        except Exception as e:  # noqa: BLE001 - upload retries are deliberate
            print(f" [ul] {label} attempt {attempt}/{attempts}: {e}", flush=True)
            if attempt == attempts:
                raise
            time.sleep(5 * attempt)


def main() -> None:
    ap = argparse.ArgumentParser(description="Upload abliteration v2 artifacts")
    ap.add_argument("mode", choices=("hess", "overlays"))
    args = ap.parse_args()

    api = HfApi(token=os.environ["HF_TOKEN"])
    hess_repo = os.environ["HF_HESSIANS_REPO"]
    hess_dir = Path(os.environ["HESS_DIR"])
    workspace = Path(os.environ["WORKSPACE"])

    def upload_file(repo: str, path: Path, path_in_repo: str, msg: str) -> None:
        retry(f"{repo}/{path_in_repo}", lambda: api.upload_file(
            path_or_fileobj=str(path), path_in_repo=path_in_repo, repo_id=repo, repo_type="model", commit_message=msg))

    if args.mode == "hess":
        hin_stage = workspace / "upload_wob_hin"
        if hin_stage.exists():
            shutil.rmtree(hin_stage)
        hin_stage.mkdir(parents=True)
        hins = sorted(hess_dir.glob("layers.*.attn.wo_b.hin.safetensors"))
        for p in hins:
            os.link(p, hin_stage / p.name)
        print(f" [ul] {len(hins)} wo_b Hin files staged ({sum(p.stat().st_size for p in hins) / 1024**3:.2f} GiB)", flush=True)
        retry(f"{hess_repo}/wob_hin", lambda: api.upload_folder(
            repo_id=hess_repo, repo_type="model", folder_path=str(hin_stage), path_in_repo="wob_hin",
            commit_message="Upload wo_b input Hessians (E[x x^T] sums + count)"))
        for name in ("ablit_directions.safetensors", "ablit_report.json"):
            upload_file(hess_repo, hess_dir / name, name, f"Upload v2 {name}")
        return

    ablit_dir = Path(os.environ["ABLIT_DIR"])
    dsq_dir = Path(os.environ["DSQ_DIR"])
    ablit_repo = os.environ["HF_ABLIT_REPO"]
    shutil.copy2(dsq_dir / "recipe" / "abliteration_v2.md", ablit_dir / "METHODS.md")
    api.create_repo(repo_id=ablit_repo, repo_type="model", private=True, exist_ok=True)
    retry(f"{ablit_repo}/overlays", lambda: api.upload_folder(
        repo_id=ablit_repo, repo_type="model", folder_path=str(ablit_dir),
        commit_message="Upload v2 wo_b overlays (ranks x alphas, projected, thinking directions)"))
    logp = workspace / "logs" / "dsq.log"
    if logp.exists():
        upload_file(hess_repo, logp, "logs/ablit_run.log", "Upload ablit run log")


if __name__ == "__main__":
    main()
