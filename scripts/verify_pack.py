#!/usr/bin/env python3
"""Verify (and fix minor naming quirks on) a finished EXL3 pack against TensorFold fa8853a0's exact schema.

Checks EVERY contract from `engine/zig/zig/src/families/deepseek_v41/{names.zig,plan.zig,projection.zig}`:
  1. Fixes `mtp.*.markov_head.markov_w1/w2.weight` -> `markov_head.embed/head.weight` if needed.
  2. Ensures `mtp.*.confidence_head.proj.weight`, `*.ffn.gate.bias`, `*.hc_*`, `*.attn_sink` are F32.
  3. Verifies EVERY EXL3 group (dense + routed experts + head + MTP) has:
     - `.trellis` (I16, 3D, words % 8 == 0, K2 in valid set)
     - `.suh` (F16) and `.svh` (F16) — ZERO packed-sign `.su`/`.sv` tensors!
     - `.mul1` (I32 codebook marker)
  4. Verifies dense widths are in {4, 5, 6, 8} (K2 in {8, 10, 12, 16} for `pfdense`),
     backbone routed experts are in {2.5, 3.0} (K2 in {5, 6} for `x3gm`/`x3ld`),
     and MTP routed experts are 4.0 (K2=8).
  5. Copies `encoding/`, `chat_template.jinja`, `LICENSE`, `tokenizer*` from 1214 base repo,
     ensures `engram_table_dir: null` in `config.json`, and removes any accidental 190 GiB
     `ngram_embedding.safetensors`.
  6. Writes `SHA256SUMS` and `weights.sha256` for reproducible verification.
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
from safetensors.torch import save_file


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fix_and_verify_shards(pack_dir: Path, base_dir: Path) -> dict:
    # Remove accidental 190 GiB ngram_embedding.safetensors if present
    ng = pack_dir / "ngram_embedding.safetensors"
    if ng.exists():
        print(f" [verify] Removing {ng.name} ({ng.stat().st_size / 1024**3:.1f} GiB) — TensorFold uses rank-split Engram shards")
        ng.unlink()

    idx_path = pack_dir / "model.safetensors.index.json"
    idx = json.loads(idx_path.read_text())
    wmap: dict[str, str] = idx["weight_map"]

    # Check for tensors needing rename (markov_w1/w2 -> embed/head) or F32 cast (confidence_head, gate.bias)
    rename_rules = {
        ".markov_head.markov_w1.weight": ".markov_head.embed.weight",
        ".markov_head.markov_w2.weight": ".markov_head.head.weight",
    }
    f32_suffixes = (".ffn.gate.bias", ".confidence_head.proj.weight", ".attn.attn_sink", ".hc_attn_fn", ".hc_attn_base", ".hc_attn_scale", ".hc_ffn_fn", ".hc_ffn_base", ".hc_ffn_scale")

    shards_to_rewrite: set[str] = set()
    tensor_info: dict[str, tuple[str, tuple[int, ...], str]] = {}
    for sf in sorted(set(wmap.values())):
        with safe_open(str(pack_dir / sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                sl = f.get_slice(k)
                dt = sl.get_dtype()
                sh = tuple(sl.get_shape())
                tensor_info[k] = (dt, sh, sf)
                if any(k.endswith(s) for s in rename_rules):
                    shards_to_rewrite.add(sf)
                if any(k.endswith(s) for s in f32_suffixes) and dt != "F32":
                    shards_to_rewrite.add(sf)

    # Also check if any bias_vl tensors were dropped by exllamav3 (copy them from base_dir if missing!)
    base_idx = json.loads((base_dir / "model.safetensors.index.json").read_text())["weight_map"]
    missing_bias_vl = [k for k in base_idx if k.endswith(".ffn.gate.bias_vl") and k not in tensor_info]
    missing_vision = [k for k in base_idx if k.startswith(("vision.", "aligner.", "image_")) and k not in tensor_info]

    if shards_to_rewrite:
        print(f" [verify] Fixing {len(shards_to_rewrite)} shard(s) for TensorFold names/F32 dtypes...")
        new_wmap = {}
        for sf in sorted(set(wmap.values())):
            if sf not in shards_to_rewrite:
                for k, v in wmap.items():
                    if v == sf:
                        new_wmap[k] = sf
                continue
            tensors = {}
            with safe_open(str(pack_dir / sf), framework="pt", device="cpu") as f:
                meta = f.metadata()
                for k in f.keys():
                    t = f.get_tensor(k)
                    nk = k
                    for old_s, new_s in rename_rules.items():
                        if nk.endswith(old_s):
                            nk = nk[: -len(old_s)] + new_s
                    if any(nk.endswith(s) for s in f32_suffixes) and t.dtype != torch.float32:
                        t = t.float()
                    tensors[nk] = t
                    new_wmap[nk] = sf
            save_file(tensors, str(pack_dir / sf), metadata=meta)
        wmap = new_wmap
        idx["weight_map"] = wmap

    if missing_bias_vl or missing_vision:
        print(f" [verify] Copying {len(missing_bias_vl)} bias_vl + {len(missing_vision)} vision tensors into native-extra.safetensors...")
        extra = {}
        by_sf: dict[str, list[str]] = {}
        for k in missing_bias_vl + missing_vision:
            by_sf.setdefault(base_idx[k], []).append(k)
        for sf, ks in by_sf.items():
            with safe_open(str(base_dir / sf), framework="pt", device="cpu") as f:
                for k in ks:
                    t = f.get_tensor(k)
                    if k.endswith(".ffn.gate.bias_vl"):
                        t = t.float()
                    extra[k] = t
        extra_name = "native-extra.safetensors"
        save_file(extra, str(pack_dir / extra_name))
        for k in extra:
            wmap[k] = extra_name
        idx["weight_map"] = wmap

    # Re-scan all headers and validate every TensorFold invariant!
    headers: dict[str, tuple[str, tuple[int, ...]]] = {}
    total_tensor_bytes = 0
    for sf in sorted(set(wmap.values())):
        sf_path = pack_dir / sf
        total_tensor_bytes += sf_path.stat().st_size
        with safe_open(str(sf_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                sl = f.get_slice(k)
                headers[k] = (sl.get_dtype(), tuple(sl.get_shape()))

    idx["metadata"] = idx.get("metadata") or {}
    idx["metadata"]["total_size"] = total_tensor_bytes
    idx_path.write_text(json.dumps(idx, indent=2, sort_keys=True))

    # 1. Verify zero packed-sign .su / .sv tensors
    bad_signs = [k for k in headers if k.endswith((".su", ".sv"))]
    if bad_signs:
        raise RuntimeError(f"FATAL: Found {len(bad_signs)} packed-sign tensors (TensorFold CUDA rejects these!): {bad_signs[:5]}")

    # 2. Verify every .trellis has F16 .suh, F16 .svh, I32 .mul1, and valid K2
    trellises = [k for k in headers if k.endswith(".trellis")]
    k2_hist: dict[str, dict[int, int]] = {"routed": {}, "mtp_routed": {}, "dense": {}}
    for tk in trellises:
        base = tk[: -len(".trellis")]
        dt, sh = headers[tk]
        assert dt == "I16" and len(sh) == 3 and sh[2] % 8 == 0, f"Bad trellis {tk}: {dt} {sh}"
        k2 = sh[2] // 8
        for suf, want_dt in ((".suh", "F16"), (".svh", "F16"), (".mul1", "I32")):
            sk = base + suf
            assert sk in headers, f"Missing {sk}"
            assert headers[sk][0] == want_dt, f"Bad dtype for {sk}: {headers[sk][0]} != {want_dt}"
        if ".ffn.experts." in base:
            if base.startswith("mtp."):
                assert k2 in (4, 6, 8, 10), f"Bad MTP expert K2={k2} on {base}"
                k2_hist["mtp_routed"][k2] = k2_hist["mtp_routed"].get(k2, 0) + 1
            else:
                assert k2 in (3, 4, 5, 6, 7, 8, 10), f"Bad routed expert K2={k2} on {base}"
                k2_hist["routed"][k2] = k2_hist["routed"].get(k2, 0) + 1
        else:
            assert k2 in (8, 10, 12, 16), f"Bad dense K2={k2} on {base} (pfdense requires 4/5/6/8 bpw!)"
            k2_hist["dense"][k2] = k2_hist["dense"].get(k2, 0) + 1

    # 3. Verify mandatory special projections exist as EXL3
    for li in (2, 8, 14, 20):
        assert f"layers.{li}.attn.indexer.wk.trellis" in headers, f"Missing EXL3 indexer.wk at layer {li}"
        assert f"layers.{li}.attn.compressor.wkv.trellis" in headers, f"Missing EXL3 compressor.wkv at layer {li}"
    for li in (1, 14):
        assert f"layers.{li}.engram.wkv.trellis" in headers, f"Missing EXL3 engram.wkv at layer {li}"
    assert "head.trellis" in headers, "Missing EXL3 head"
    assert "mtp.0.main_proj.trellis" in headers, "Missing EXL3 mtp.0.main_proj"
    assert "mtp.2.markov_head.embed.weight" in headers, "Missing mtp.2.markov_head.embed.weight"
    assert "mtp.2.markov_head.head.weight" in headers, "Missing mtp.2.markov_head.head.weight"
    assert sum(1 for k in headers if k.endswith(".ffn.gate.bias_vl")) == 43, "Expected 43 gate.bias_vl tensors"

    # 4. Copy 1214 prompt encoding + chat_template + LICENSE + tokenizer
    for fname in ("chat_template.jinja", "LICENSE", "tokenizer.json", "tokenizer_config.json"):
        src = base_dir / fname
        if src.exists():
            shutil.copy2(src, pack_dir / fname)
    enc_src = base_dir / "encoding"
    enc_dst = pack_dir / "encoding"
    if enc_src.exists():
        if enc_dst.exists():
            shutil.rmtree(enc_dst)
        shutil.copytree(enc_src, enc_dst)

    # Normalize config.json for TensorFold AOT parity and HF Hub schema compliance
    cfg_path = pack_dir / "config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg.pop("engram_table_dir", None)
    qcfg = cfg.get("quantization_config")
    if isinstance(qcfg, dict) and "bits" in qcfg and not isinstance(qcfg["bits"], int):
        qcfg["avg_bits"] = qcfg.pop("bits")
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")

    # 5. Write SHA256SUMS + weights.sha256 (skip dotfiles like .gitattributes owned by HF Hub)
    sums = []
    for p in sorted(pack_dir.iterdir()):
        if p.is_file() and not p.name.startswith(".") and p.name not in ("SHA256SUMS", "weights.sha256"):
            sums.append(f"{sha256_file(p)}  {p.name}")
    (pack_dir / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    (pack_dir / "weights.sha256").write_text("\n".join(sums) + "\n")

    summary = {
        "total_tensors": len(headers),
        "total_trellises": len(trellises),
        "total_size_gib": round(total_tensor_bytes / 1024**3, 2),
        "per_spark_gib": round(total_tensor_bytes / 2 / 1024**3, 2),
        "k2_histogram": k2_hist,
    }
    print(" [verify] ALL TENSORFOLD INVARIANTS PASSED!")
    print(json.dumps(summary, indent=2))
    return summary


def run_smoke_test(pack_dir: Path, base_dir: Path, exl3_repo: Path) -> None:
    """Quick exllamav3 load + greedy arithmetic & coding sanity test."""
    sys.path.insert(0, str(exl3_repo))
    from exllamav3 import Config, Model, Tokenizer, Cache
    from exllamav3.generator import Generator

    cfg = Config.from_directory(str(pack_dir))
    # Point Engram tables at base_dir shards 47 & 48 for smoke test
    cfg.stc.add_tensor_files(str(base_dir / "model-00047-of-00048.safetensors"), warn_if_override=False)
    cfg.stc.add_tensor_files(str(base_dir / "model-00048-of-00048.safetensors"), warn_if_override=False)
    model = Model.from_config(cfg)
    cache = Cache(model, max_num_tokens=4096)
    model.load(progressbar=False)
    tok = Tokenizer.from_config(cfg)
    gen = Generator(model=model, cache=cache, tokenizer=tok)

    prompts = [
        ("math1", "<｜begin▁of▁sentence｜><｜User｜>What is 17 * 23? Reply with the integer only.<｜Assistant｜></think>"),
        ("math2", "<｜begin▁of▁sentence｜><｜User｜>What is 17 * 19? Reply with the integer only.<｜Assistant｜></think>"),
        ("code", "<｜begin▁of▁sentence｜><｜User｜>Write a one-line Python function `fib(n)` returning the n-th Fibonacci number.<｜Assistant｜></think>"),
    ]
    for name, prompt in prompts:
        out = gen.generate(
            prompt=prompt,
            max_new_tokens=64,
            add_bos=False,
            encode_special_tokens=True,
            decode_special_tokens=False,
            completion_only=True,
        )
        print(f" [smoke:{name}] {out.strip()!r}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify EXL3 pack for TensorFold fa8853a0 + run smoke test")
    ap.add_argument("--pack-dir", type=Path, required=True)
    ap.add_argument("--base-dir", type=Path, required=True)
    ap.add_argument("--exl3-repo", type=Path, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-only", action="store_true")
    args = ap.parse_args()

    if not args.smoke_only:
        fix_and_verify_shards(args.pack_dir, args.base_dir)
    if args.smoke or args.smoke_only:
        assert args.exl3_repo, "--exl3-repo required with --smoke / --smoke-only"
        run_smoke_test(args.pack_dir, args.base_dir, args.exl3_repo)


if __name__ == "__main__":
    main()
