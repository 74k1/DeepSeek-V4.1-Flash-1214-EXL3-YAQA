#!/usr/bin/env python3
"""Idempotent patches to upstream turboderp-org/exllamav3 (v1.7.4+) for DSQ Smart-YAQA + TensorFold.

Applies 6 clean, surgical patches:
  1. dsv4.py: add `qmap = f"{key}.idx_wk"` to `self.idx_wk` so TensorFold Zig gets EXL3 indexer.wk.
  2. deepseek_v41.py: add `qmap = f"{key}.engram"` to PLELayer so TensorFold Zig gets EXL3 engram.wkv.
  3. quantize.py: when EXL3_FORCE_FP16_SCALES=1, ensure `--out_scales yaqa` never drops FP16 svh into packed signs.
  4. convert_model.py: per-linear `hout` detection so fast batched MoE grouping stays enabled for diag-only experts,
     plus layer-shared `layers.{L}.ffn.hout_w2.safetensors` loading for EXL3_SELECTIVE_W2_LAYERS,
     plus saving calibrated `wo_b` Hin matrices to EXL3_SAVE_WOB_HIN_DIR for Stage-2 abliteration overlay!
  5. ngram.py: when EXL3_SKIP_NGRAM_COPY=1, skip duplicating the 190 GiB FP8 Engram tables into out_dir.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def patch_file(path: Path, marker: str, old: str, new: str) -> None:
    text = path.read_text()
    if marker in text:
        print(f" [patch] Already applied ({marker}) in {path.name}")
        return
    if old not in text:
        raise RuntimeError(f"Patch target not found in {path}:\n{old}")
    path.write_text(text.replace(old, new, 1))
    print(f" [patch] Applied ({marker}) in {path.name}")


def apply_all(exl3_dir: Path) -> None:
    # 1. dsv4.py: quantize indexer.wk (required as EXL3 by TensorFold Zig names.zig)
    patch_file(
        exl3_dir / "exllamav3" / "modules" / "dsv4.py",
        "DSQ_PATCH_IDX_WK",
        'self.idx_wk = Linear(config, f"{key}.indexer.wk", head_dim, index_head_dim, out_dtype = torch.half)',
        'self.idx_wk = Linear(config, f"{key}.indexer.wk", head_dim, index_head_dim, qmap = f"{key}.idx_wk", out_dtype = torch.half)  # DSQ_PATCH_IDX_WK',
    )

    # 2. deepseek_v41.py: quantize engram.wkv (required as EXL3 by TensorFold Zig names.zig)
    patch_file(
        exl3_dir / "exllamav3" / "architecture" / "deepseek_v41.py",
        "DSQ_PATCH_ENGRAM_WKV",
        '                kv_proj_key = "wkv",\n',
        '                qmap = f"{key}.engram",  # DSQ_PATCH_ENGRAM_WKV\n                kv_proj_key = "wkv",\n',
    )

    # 2b. ple.py: bypass fused Engram fast path during calibration capture so kv_proj captures its Hessian
    # NOTE: params["capture"] starts as an empty dict `{}`, which is falsy — MUST use `"capture" not in params`!
    ple_path = exl3_dir / "exllamav3" / "modules" / "ple.py"
    ple_text = ple_path.read_text()
    if "not self.conv_kernel_size and not adapted \\" in ple_text:
        patch_file(
            ple_path,
            "DSQ_PATCH_PLE_CAPTURE",
            '''        if self.kv_proj is not None and not self.conv_kernel_size and not adapted \\
                and self.kv_proj.quant_type == "fp16" and self.kv_proj.inner.bias is None \\
                and streams.dtype == torch.float and streams.is_contiguous():''',
            '''        if self.kv_proj is not None and not self.conv_kernel_size and not adapted and "capture" not in params \\
                and self.kv_proj.quant_type == "fp16" and self.kv_proj.inner.bias is None \\
                and streams.dtype == torch.float and streams.is_contiguous():  # DSQ_PATCH_PLE_CAPTURE''',
        )
    else:
        patch_file(
            ple_path,
            "DSQ_PATCH_PLE_CAPTURE",
            '''        if self.kv_proj is not None and not self.conv_kernel_size \\
                and self.kv_proj.quant_type == "fp16" and self.kv_proj.inner.bias is None \\
                and streams.dtype == torch.float and streams.is_contiguous():''',
            '''        if self.kv_proj is not None and not self.conv_kernel_size and "capture" not in params \\
                and self.kv_proj.quant_type == "fp16" and self.kv_proj.inner.bias is None \\
                and streams.dtype == torch.float and streams.is_contiguous():  # DSQ_PATCH_PLE_CAPTURE''',
        )

    # 3. quantize.py: guarantee FP16 svh output scales for TensorFold CUDA when EXL3_FORCE_FP16_SCALES=1
    patch_file(
        exl3_dir / "exllamav3" / "modules" / "quant" / "exl3_lib" / "quantize.py",
        "DSQ_PATCH_FORCE_FP16_SCALES",
        '            if force_out_scales is None and ratio is not None:\n                apply_out_scales = ratio <= out_scales_max_ratio',
        '            if force_out_scales is None and ratio is not None:\n                import os as _os  # DSQ_PATCH_FORCE_FP16_SCALES\n                apply_out_scales = True if _os.environ.get("EXL3_FORCE_FP16_SCALES") == "1" else (ratio <= out_scales_max_ratio)',
    )

    # 4a. convert_model.py: layer-shared hout_w2 for EXL3_SELECTIVE_W2_LAYERS + per-linear hout helper + save wo_b Hin
    cm_path = exl3_dir / "exllamav3" / "conversion" / "convert_model.py"
    patch_file(
        cm_path,
        "DSQ_PATCH_SELECTIVE_W2_HOUT",
        '''def get_H_data(args, linear, capture_H, state):
    """
    Hessians for one Linear, as (H_data, H_out). H_data: captured online (calibrated conversion), or built from the
    hin (in, in) of the tensor's --hessians file, or the uncalibrated placeholder. H_out: the file's hout (out, out)
    if present, enabling two-sided LDLQ; a --hessians export with hout only keeps the online input-side capture
    """
    hin = hout = None
    path = os.path.join(args["hessians"], linear.key + ".safetensors") if args.get("hessians") else None
    if path and os.path.exists(path):
        two_sided = not args.get("hessians_one_sided")
        with safe_open(path, framework = "pt", device = "cpu") as f:
            hin = unpack_sym(f.get_tensor("hin"), linear.in_features) if "hin" in f.keys() and not state else None
            hout = unpack_sym(f.get_tensor("hout"), linear.out_features) if "hout" in f.keys() and two_sided else None
        assert hin is None or hin.shape == (linear.in_features, linear.in_features), f"{linear.key}: hin shape"
        assert hout is None or hout.shape == (linear.out_features, linear.out_features), f"{linear.key}: hout shape"
    if state:
        return capture_H[linear.qmap], hout''',
        '''_dsq_hout_w2_cache = {}
_dsq_hout_w2_lock = threading.Lock()
_dsq_sel_w2_layers = {int(x) for x in os.environ.get("EXL3_SELECTIVE_W2_LAYERS", "").split(",") if x.strip().isdigit()}

def _dsq_has_two_sided_hout(args, linear):
    if not args.get("hessians") or args.get("hessians_one_sided"):
        return False
    p = os.path.join(args["hessians"], linear.key + ".safetensors")
    if os.path.exists(p):
        with safe_open(p, framework = "pt", device = "cpu") as f:
            if "hout" in f.keys():
                return True
    if _dsq_sel_w2_layers and linear.key.startswith("layers.") and ".ffn.experts." in linear.key and linear.key.endswith(".w2"):
        li = int(linear.key.split(".")[1])
        if li in _dsq_sel_w2_layers:
            sp = os.path.join(args["hessians"], f"layers.{li}.ffn.hout_w2.safetensors")
            return os.path.exists(sp)
    return False

def get_H_data(args, linear, capture_H, state):  # DSQ_PATCH_SELECTIVE_W2_HOUT
    hin = hout = None
    two_sided = not args.get("hessians_one_sided")
    path = os.path.join(args["hessians"], linear.key + ".safetensors") if args.get("hessians") else None
    if path and os.path.exists(path):
        with safe_open(path, framework = "pt", device = "cpu") as f:
            hin = unpack_sym(f.get_tensor("hin"), linear.in_features) if "hin" in f.keys() and not state else None
            hout = unpack_sym(f.get_tensor("hout"), linear.out_features) if "hout" in f.keys() and two_sided else None
        assert hin is None or hin.shape == (linear.in_features, linear.in_features), f"{linear.key}: hin shape"
        assert hout is None or hout.shape == (linear.out_features, linear.out_features), f"{linear.key}: hout shape"
    if hout is None and two_sided and args.get("hessians") and _dsq_sel_w2_layers and linear.key.startswith("layers.") and ".ffn.experts." in linear.key and linear.key.endswith(".w2"):
        li = int(linear.key.split(".")[1])
        if li in _dsq_sel_w2_layers:
            with _dsq_hout_w2_lock:
                if li not in _dsq_hout_w2_cache:
                    _dsq_hout_w2_cache.clear()
                    sp = os.path.join(args["hessians"], f"layers.{li}.ffn.hout_w2.safetensors")
                    if os.path.exists(sp):
                        with safe_open(sp, framework = "pt", device = "cpu") as f:
                            _dsq_hout_w2_cache[li] = unpack_sym(f.get_tensor("hout"), linear.out_features)
                    else:
                        _dsq_hout_w2_cache[li] = None
                hout = _dsq_hout_w2_cache[li]
    wob_dir = os.environ.get("EXL3_SAVE_WOB_HIN_DIR")
    if state and wob_dir and linear.key.endswith(".attn.wo_b") and linear.key.startswith("layers."):
        li = int(linear.key.split(".")[1])
        if 10 <= li <= 35:
            os.makedirs(wob_dir, exist_ok = True)
            hd_s = capture_H[linear.qmap]
            H_s = hd_s["H"].cpu()
            save_file({"H": H_s, "count": torch.tensor([hd_s["count"]], dtype = torch.long), "packed": torch.tensor([1 if hd_s.get("packed") else 0], dtype = torch.int32)}, os.path.join(wob_dir, linear.key + ".hin.safetensors"))
    if state:
        return capture_H[linear.qmap], hout''',
    )

    # 4b. convert_model.py: keep fast batched MoE grouping for diag-only experts even when dense/selective-w2 have hout
    patch_file(
        cm_path,
        "DSQ_PATCH_PER_LINEAR_GROUPING",
        '''    # Batched group quantization has no two-sided LDLQ: per-tensor path when precomputed Hessians are in play
    allow_grouping = state is not None and not args["image_dump"] and not args["verbose"] and not args.get("hessians_two_sided")
    groups = group_quant_linears(linears, strategy, capture_H if allow_grouping else None)''',
        '''    # DSQ_PATCH_PER_LINEAR_GROUPING: split two-sided linears into singletons while keeping batched MoE grouping for the rest
    allow_grouping = state is not None and not args["image_dump"] and not args["verbose"]
    if allow_grouping and args.get("hessians_two_sided"):
        ts_lins = [l for l in linears if _dsq_has_two_sided_hout(args, l)]
        os_lins = [l for l in linears if not _dsq_has_two_sided_hout(args, l)]
        groups = [[l] for l in ts_lins] + group_quant_linears(os_lins, strategy, capture_H)
    else:
        groups = group_quant_linears(linears, strategy, capture_H if allow_grouping else None)''',
    )

    patch_file(
        cm_path,
        "DSQ_PATCH_PER_LINEAR_GROUPING_PAR",
        '''    allow_grouping = state is not None and not args["verbose"] and not args.get("hessians_two_sided")
    groups = group_quant_linears(linears, strategy, capture_H if allow_grouping else None)''',
        '''    # DSQ_PATCH_PER_LINEAR_GROUPING_PAR: keep parallel batched MoE grouping for diag-only experts
    allow_grouping = state is not None and not args["verbose"]
    if allow_grouping and args.get("hessians_two_sided"):
        ts_lins = [l for l in linears if _dsq_has_two_sided_hout(args, l)]
        os_lins = [l for l in linears if not _dsq_has_two_sided_hout(args, l)]
        groups = [[l] for l in ts_lins] + group_quant_linears(os_lins, strategy, capture_H)
    else:
        groups = group_quant_linears(linears, strategy, capture_H if allow_grouping else None)''',
    )

    # 4c. convert_model.py: account for 2x Hessian memory (H + H_aff) on expert down qmaps when EAQ (-mae) is active
    patch_file(
        cm_path,
        "DSQ_PATCH_CAPTURE_PASSES_AFF",
        '''    for m in module:
        if isinstance(m, Linear) and m.qmap and m.qmap not in sizes:
            sizes[m.qmap] = packed_numel(m.in_features) * 4''',
        '''    _aff_2x = os.environ.get("EXL3_CAPTURE_AFF_2X") == "1"  # DSQ_PATCH_CAPTURE_PASSES_AFF
    for m in module:
        if isinstance(m, Linear) and m.qmap and m.qmap not in sizes:
            sizes[m.qmap] = packed_numel(m.in_features) * (8 if _aff_2x and m.qmap.endswith(".down") else 4)''',
    )

    # 4d. convert_model.py: stack same-shape small shared groups (e.g. EAQ expert w1/w3 pairs) up to max_stack under --scaled_hessian
    # Zero quality difference: quantize_exl3_batch already factors per-tensor scaled_ldl and runs ldlq_batched at 16-wide vs 2-wide.
    patch_file(
        cm_path,
        "DSQ_PATCH_STACK_SCALED_GROUPS",
        '''    loners = {}
    for (qmap, K, k), ls in shared.items():
        if len(ls) == 1:
            linear = ls[0]
            loners.setdefault((linear.in_features, linear.out_features, K), []).append(linear)
            continue''',
        '''    _stack_scaled = os.environ.get("EXL3_STACK_SCALED_GROUPS") == "1"  # DSQ_PATCH_STACK_SCALED_GROUPS
    loners = {}
    for (qmap, K, k), ls in shared.items():
        if len(ls) == 1 or (_stack_scaled and len(ls) < max_stack and len({l.out_features for l in ls}) == 1):
            for linear in ls:
                loners.setdefault((linear.in_features, linear.out_features, K), []).append(linear)
            continue''',
    )

    # 5. ngram.py: skip duplicating 190 GiB FP8 Engram tables into out_dir when EXL3_SKIP_NGRAM_COPY=1
    patch_file(
        exl3_dir / "exllamav3" / "conversion" / "ngram.py",
        "DSQ_PATCH_SKIP_NGRAM_COPY",
        '''        copy_tensors_streamed(stc, names, out_path)
        config.stc.add_tensor_files(out_path, warn_if_override = False)
        return out_path''',
        '''        if os.environ.get("EXL3_SKIP_NGRAM_COPY") == "1":  # DSQ_PATCH_SKIP_NGRAM_COPY
            print(" -- DSQ: skipping 190 GiB Engram copy (reading directly from base checkpoint shards 47-48)")
            return None
        copy_tensors_streamed(stc, names, out_path)
        config.stc.add_tensor_files(out_path, warn_if_override = False)
        return out_path''',
    )

    # 6. moe_affinity.py: allow larger EXPERT_BATCH via EXL3_MOE_AFF_BATCH (e.g. 384 on B200/H200) to avoid 24 GPU barriers/layer
    patch_file(
        exl3_dir / "exllamav3" / "conversion" / "moe_affinity.py",
        "DSQ_PATCH_MOE_AFF_BATCH",
        '''import torch
from ..modules.quant.exl3_lib import quantize as exl3_quantize
from ..modules.quant.exl3_lib.hessian_packed import unpack

EXPERT_BATCH = 16''',
        '''import os
import torch
from ..modules.quant.exl3_lib import quantize as exl3_quantize
from ..modules.quant.exl3_lib.hessian_packed import unpack

EXPERT_BATCH = int(os.environ.get("EXL3_MOE_AFF_BATCH", "16"))  # DSQ_PATCH_MOE_AFF_BATCH''',
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Apply DSQ Smart-YAQA + TensorFold patches to exllamav3")
    ap.add_argument("exl3_dir", type=Path)
    args = ap.parse_args()
    apply_all(args.exl3_dir)


if __name__ == "__main__":
    main()
