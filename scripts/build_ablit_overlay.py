#!/usr/bin/env python3
"""Build a 1214 EXL3 wo_b abliteration overlay (layers 10..35, 104 tensors) for TensorFold.

Schema matches `drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated` and
TensorFold's concurrent-variants (`TF_DSV41_ABLIT_PACK`) loader so stock +
abliterated run concurrently on 2x DGX Sparks with ~0.65 GiB/rank extra memory
and zero model swap!

Method:
  1. Dequantize native FP8 `layers.{10..35}.attn.wo_b` from the 1214 base checkpoint.
  2. Apply Norm-Preserving Projected Abliteration (Arditi et al. 2024 + norm preservation):
       W_proj = W - alpha * (r @ (r^T @ W))
       W_ablit = W_proj * (||W||_row / ||W_proj||_row)
     where r is the unit refusal direction at layer L (or global best direction).
  3. Re-quantize each abliterated `wo_b` to EXL3 5 bpw (`mul1`, FP16 `suh` + `svh`) using
     the EXACT calibrated `Hin` saved during Stage 2 and YAQA two-sided `Hout` from Stage 1!
  4. Write `exl3_wo_b_l10_35.safetensors` (104 tensors) + `apply_wo_b_graft.py` + metadata.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def dequant_fp8_block(w: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    out_bs = w.size(0) // scale.size(0)
    in_bs = w.size(1) // scale.size(1)
    s = (scale.float() - 127.0).exp2() if scale.dtype == torch.uint8 else scale.float()
    wf = (
        w.unflatten(0, (-1, out_bs))
        .unflatten(-1, (-1, in_bs))
        .float()
        * s[:, None, :, None]
    )
    return wf.flatten(2, 3).flatten(0, 1)


def norm_preserving_abliterate(w_out_in: torch.Tensor, r_unit: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    """Project out refusal direction `r_unit` from output space of W [out, in] while preserving norms."""
    wf = w_out_in.float()
    r = r_unit.float().view(-1)
    r = r / r.norm().clamp_min(1e-8)
    orig_norm = wf.norm(dim=0, keepdim=True).clamp_min(1e-8)
    # Remove component along r from each input column's output vector
    proj = torch.outer(r, r @ wf)
    w_new = wf - alpha * proj
    # Preserve column norms so downstream LayerNorm/mHC scale stays unchanged
    new_norm = w_new.norm(dim=0, keepdim=True).clamp_min(1e-8)
    w_new = w_new * (orig_norm / new_norm)
    return w_new


def unpack_sym(t: torch.Tensor, n: int) -> torch.Tensor:
    if t.dim() == 2:
        return t.float()
    out = torch.zeros((n, n), dtype=torch.float32)
    out[torch.ones((n, n), dtype=torch.bool).triu_()] = t.float()
    out += out.triu(1).T
    return out


GRAFT_SCRIPT = '''#!/usr/bin/env python3
"""Graft 104 EXL3 wo_b abliteration tensors (layers 10..35) onto a stock DeepSeek-V4.1-Flash-1214 pack.

Hardlinks unchanged shards and rewrites only the shards containing `layers.{10..35}.attn.wo_b.*`.
Writes `ABLIT_META.json` with `edited = 104` for reproducible verification.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def main() -> None:
    ap = argparse.ArgumentParser(description="Graft EXL3 wo_b abliteration overlay onto stock pack")
    ap.add_argument("--src", "--stock-dir", dest="stock_dir", type=Path, required=True)
    ap.add_argument("--wo-b", "--overlay", dest="overlay", type=Path, required=True)
    ap.add_argument("--dst", "--out-dir", dest="out_dir", type=Path, required=True)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    overlay = load_file(str(args.overlay))
    idx_path = args.stock_dir / "model.safetensors.index.json"
    index = json.loads(idx_path.read_text())
    wmap: dict[str, str] = index["weight_map"]

    # Find which shards contain overlay tensors
    touched_shards: dict[str, list[str]] = {}
    missing = []
    for k in overlay:
        sf = wmap.get(k)
        if sf is None:
            missing.append(k)
        else:
            touched_shards.setdefault(sf, []).append(k)
    if missing:
        raise RuntimeError(f"Stock pack missing {len(missing)} overlay keys, e.g. {missing[:5]}")

    # Copy metadata & non-safetensors files
    for item in args.stock_dir.iterdir():
        dst = args.out_dir / item.name
        if item.name.endswith(".safetensors"):
            continue
        if item.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(item, dst)
        else:
            shutil.copy2(item, dst)

    # Link untouched shards, rewrite touched shards with replaced wo_b tensors
    all_shards = sorted(set(wmap.values()))
    edited = 0
    for sf in all_shards:
        src_p = args.stock_dir / sf
        dst_p = args.out_dir / sf
        if sf not in touched_shards:
            if dst_p.exists():
                dst_p.unlink()
            try:
                os.link(src_p, dst_p)
            except OSError:
                shutil.copy2(src_p, dst_p)
            continue

        tensors = {}
        with safe_open(str(src_p), framework="pt", device="cpu") as f:
            meta = f.metadata()
            for k in f.keys():
                if k in overlay:
                    orig = f.get_tensor(k)
                    repl = overlay[k]
                    if orig.shape != repl.shape or orig.dtype != repl.dtype:
                        raise RuntimeError(
                            f"Shape/dtype mismatch for {k}: stock={orig.shape}/{orig.dtype} vs overlay={repl.shape}/{repl.dtype}"
                        )
                    tensors[k] = repl
                    edited += 1
                else:
                    tensors[k] = f.get_tensor(k)
        save_file(tensors, str(dst_p), metadata=meta)

    meta_out = {
        "base": str(args.stock_dir),
        "overlay": args.overlay.name,
        "n_edited": edited,
        "edited": edited,
        "layers": list(range(10, 36)),
        "projection": "attn.wo_b",
    }
    (args.out_dir / "ABLIT_META.json").write_text(json.dumps(meta_out, indent=2))
    print(f"Grafted {edited} tensors into {args.out_dir} (rewrote {len(touched_shards)}/{len(all_shards)} shards)")
    if edited != 104:
        raise RuntimeError(f"Expected 104 edited tensors, got {edited}")


if __name__ == "__main__":
    main()
'''


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description="Build EXL3 5bpw wo_b abliteration overlay (layers 10..35)")
    ap.add_argument("--base-dir", type=Path, required=True, help="Unquantized 1214 HF checkpoint")
    ap.add_argument("--hess-dir", type=Path, required=True, help="Stage 1 YAQA Hessians + ablit_directions.safetensors")
    ap.add_argument("--wob-hin-dir", type=Path, required=True, help="Saved Stage 2 calibrated wo_b Hin files")
    ap.add_argument("--exl3-repo", type=Path, required=True, help="Path to patched exllamav3 checkout")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for ablit overlay")
    ap.add_argument("--stock-dir", type=Path, default=None, help="Optional stock EXL3 pack dir to verify 104 tensor shapes/dtypes against")
    ap.add_argument("--bpw", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=1.0, help="Abliteration projection strength (1.0 = full orthogonalization)")
    ap.add_argument("--direction-mode", choices=["per-layer", "global-best"], default="per-layer")
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args()

    sys.path.insert(0, str(args.exl3_repo))
    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3
    from exllamav3.modules.quant.exl3_lib.hessian_packed import unpack as unpack_hin

    device = torch.device(f"cuda:{args.device}")
    dirs = load_file(str(args.hess_dir / "ablit_directions.safetensors"))
    ablit_rep = json.loads((args.hess_dir / "ablit_report.json").read_text())
    best_layer = int(ablit_rep["best_layer"])
    global_r = dirs[f"layers.{best_layer}.refusal_dir"]

    idx = json.loads((args.base_dir / "model.safetensors.index.json").read_text())["weight_map"]
    out_tensors: dict[str, torch.Tensor] = {}

    for li in range(10, 36):
        key = f"layers.{li}.attn.wo_b"
        w_key = f"{key}.weight"
        s_key = f"{key}.scale"
        with safe_open(str(args.base_dir / idx[w_key]), framework="pt", device="cpu") as f:
            w_raw = f.get_tensor(w_key)
        with safe_open(str(args.base_dir / idx[s_key]), framework="pt", device="cpu") as f:
            s_raw = f.get_tensor(s_key)

        w_fp32 = dequant_fp8_block(w_raw, s_raw)  # [out=5120, in=8192]
        r_vec = global_r if args.direction_mode == "global-best" else dirs[f"layers.{li}.refusal_dir"]
        w_ablit = norm_preserving_abliterate(w_fp32, r_vec, alpha=args.alpha)

        # Load calibrated Hin from Stage 2
        hin_file = args.wob_hin_dir / f"{key}.hin.safetensors"
        hin_d = load_file(str(hin_file))
        H_in = hin_d["H"]
        if int(hin_d["packed"].item()) == 1:
            H_in = unpack_hin(H_in, w_ablit.shape[1])
        H_data = {
            "H": H_in.to(device, dtype=torch.float32),
            "H_swap_device": device,
            "first_key": key,
            "count": int(hin_d["count"].item()),
            "finalized": False,
            "num_total": 0,
            "inf_nan": torch.zeros(2, dtype=torch.long, device=device),
            "device": device,
        }

        # Load YAQA Hout + hout_diag from Stage 1
        hout_file = args.hess_dir / f"{key}.safetensors"
        H_out = None
        hout_diag = None
        if hout_file.exists():
            with safe_open(str(hout_file), framework="pt", device="cpu") as f:
                if "hout" in f.keys():
                    H_out = unpack_sym(f.get_tensor("hout"), w_ablit.shape[0])
                if "hout_diag" in f.keys():
                    hout_diag = f.get_tensor("hout_diag").float()

        quant_args = {
            "seed": li,
            "K": args.bpw,
            "devices": [args.device],
            "device_ratios": None,
            "apply_out_scales": None if hout_diag is not None else True,
            "out_hessian_diag": hout_diag,
            "H_out": H_out,
            "scaled_hessian": True,
            "mul1": True,
            "key": key,
        }
        # exllamav3 quantize_exl3 expects weight in [in_features, out_features] float32 and returns (weight_q, proxy_err, out_tensors)
        w_in_out = w_ablit.T.contiguous().to(dtype=torch.float32, device=device)
        os.environ["EXL3_FORCE_FP16_SCALES"] = "1"
        _, proxy_err, q_tensors = quantize_exl3(w_in_out, H_data, quant_args, return_weight_q=False)
        for suffix, t in q_tensors.items():
            out_tensors[f"{key}.{suffix}"] = t.cpu().contiguous()
        print(f" [ablit-q] {key} @ {args.bpw} bpw | proxy_err={proxy_err:.6f} | keys={sorted(q_tensors.keys())}", flush=True)

    assert len(out_tensors) == 104, f"Expected 104 tensors (26 layers x 4), got {len(out_tensors)}"
    bad_signs = [k for k in out_tensors if k.endswith((".su", ".sv"))]
    assert not bad_signs, f"Found forbidden packed-sign tensors in overlay: {bad_signs[:5]}"
    if args.stock_dir is not None:
        stock_idx = json.loads((args.stock_dir / "model.safetensors.index.json").read_text())["weight_map"]
        by_shard: dict[str, list[str]] = {}
        for k in out_tensors:
            sf = stock_idx.get(k)
            assert sf is not None, f"Stock pack missing overlay key {k}"
            by_shard.setdefault(sf, []).append(k)
        for sf, ks in by_shard.items():
            with safe_open(str(args.stock_dir / sf), framework="pt", device="cpu") as f:
                for k in ks:
                    orig = f.get_tensor(k)
                    repl = out_tensors[k]
                    assert orig.shape == repl.shape and orig.dtype == repl.dtype, (
                        f"Overlay mismatch on {k}: stock={orig.shape}/{orig.dtype} vs overlay={repl.shape}/{repl.dtype}"
                    )
        print(f" [ablit-q] Verified all {len(out_tensors)} overlay tensors match stock pack shapes & dtypes!", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    overlay_path = args.out_dir / "exl3_wo_b_l10_35.safetensors"
    save_file(out_tensors, str(overlay_path))

    graft_path = args.out_dir / "apply_wo_b_graft.py"
    graft_path.write_text(GRAFT_SCRIPT)
    graft_path.chmod(0o755)

    meta_path = args.out_dir / "EXL3_ABLIT_META.json"
    meta_path.write_text(json.dumps({
        "model": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "layers": list(range(10, 36)),
        "projection": "attn.wo_b",
        "bpw": args.bpw,
        "alpha": args.alpha,
        "direction_mode": args.direction_mode,
        "tensor_count": len(out_tensors),
    }, indent=2))

    report_src = args.hess_dir / "ablit_report.json"
    report_dst = args.out_dir / "ablit_report.json"
    sha_targets = [overlay_path, graft_path, meta_path]
    if report_src.exists():
        shutil.copy2(report_src, report_dst)
        sha_targets.append(report_dst)

    # Write SHA256SUMS for reproducible pinning and integrity verification
    sums = []
    for p in sorted(sha_targets):
        sums.append(f"{sha256_file(p)}  {p.name}")
    (args.out_dir / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print(f" [ablit-q] Wrote 104-tensor overlay to {overlay_path} ({overlay_path.stat().st_size / 1024**2:.1f} MiB)")


if __name__ == "__main__":
    main()
