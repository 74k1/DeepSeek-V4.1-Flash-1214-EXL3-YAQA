#!/usr/bin/env python3
"""Generate YAQA-guided 2.86 bpw Hybrid EXL3 recipe (2.5 bpw / 3.0 bpw, zero 2-bit layers).

Reads `layer_sensitivity.json` from Stage 1 Smart-YAQA Hessian collection, protects
start/end/Engram/KV-source layers at 3.0 bpw, selects the `n_25_layers` least-sensitive
middle layers for 2.5 bpw (K2=5), keeps ALL dense projections in {4, 5, 6, 8} (exact
TensorFold `pfdense` kernels), and writes:
  - recipe YAML compatible with `exllamav3/convert.py -rcp`
  - selective_w2_layers.txt (layers whose routed experts' w2 receive full two-sided Hout)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

# Protected layers always kept at 3.0 bpw for routed experts:
# - First 4 layers (0..3) and last 4 layers (36..39): ends-first stability
# - Layer 14 (second Engram layer + KV/index source)
# - Layer 20 (CED encoder->decoder boundary + candidate/KV/index source)
PROTECTED_3B_LAYERS = {0, 1, 2, 3, 8, 14, 20, 36, 37, 38, 39}

# Default fallback based on measured 250-row 1214 Smart-YAQA Fisher ranking
DEFAULT_25_LAYERS = [15, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35]


def choose_25_layers(sensitivity_path: Path | None, n_25: int = 13) -> tuple[list[int], dict]:
    if sensitivity_path is None or not sensitivity_path.exists():
        layers = sorted(DEFAULT_25_LAYERS[:n_25])
        return layers, {"source": "default_fallback", "layers_25": layers}

    data = json.loads(sensitivity_path.read_text())
    per_layer: dict[int, float] = {}
    raw_layers = data.get("layer_routed_fisher") or data.get("layers") or {}
    for k, v in raw_layers.items():
        li = int(k)
        score = float(v["routed_hout_trace"] if isinstance(v, dict) else v)
        per_layer[li] = score

    candidates = [li for li in range(40) if li not in PROTECTED_3B_LAYERS and li in per_layer]
    if len(candidates) < n_25:
        layers = sorted(DEFAULT_25_LAYERS[:n_25])
        return layers, {"source": "fallback_insufficient_candidates", "layers_25": layers}

    ranked = sorted(candidates, key=lambda li: per_layer[li])
    chosen = sorted(ranked[:n_25])
    return chosen, {
        "source": str(sensitivity_path),
        "protected_3b": sorted(PROTECTED_3B_LAYERS),
        "ranked_candidates": [(li, per_layer[li]) for li in ranked],
        "layers_25": chosen,
    }


def build_yaml(layers_25: list[int], target_bpw: float = 2.86) -> str:
    lines = [
        f"# DeepSeek-V4.1-Flash-1214 Smart-YAQA Hybrid EXL3 Recipe (~{target_bpw:.2f} bpw)",
        "# - Zero 2.0-bit layers: 27 layers @ 3.0 bpw, 13 YAQA-least-sensitive middle layers @ 2.5 bpw (K2=5)",
        "# - Every dense projection in {4, 5, 6, 8} (exact TensorFold pfdense kernels)",
        "# - Head = 6 bpw (-hb 6), MTP routed = 4 bpw (-mb 4), MTP dense = 6 bpw (-hq), Vision = BF16 (-vb 16)",
        f"target_bpw: {target_bpw:.2f}",
        "head_bits: 6",
        "tensors:",
        '  # Default: 3.0 bpw for routed experts',
        '  "layers.*.ffn.experts.*": 3',
    ]
    for li in sorted(layers_25):
        lines.append(f'  "layers.{li}.ffn.experts.*": 2.5')

    lines += [
        "",
        "  # Shared experts: 5 bpw across all 40 layers (tiny memory cost, high fidelity)",
        '  "layers.*.ffn.shared_experts.*": 5',
        "",
        "  # Attention projections: 5 bpw (layer 0 wq_a/wkv promoted to 6 bpw)",
        '  "layers.*.attn.wq_a": 5',
        '  "layers.*.attn.wq_b": 5',
        '  "layers.*.attn.wkv": 5',
        '  "layers.*.attn.wo_a.slice.*": 5',
        '  "layers.*.attn.wo_b": 5',
        '  "layers.0.attn.wq_a": 6',
        '  "layers.0.attn.wkv": 6',
        "",
        "  # CSA2 KV compressor & lightning indexer (indexer.wk patched to EXL3 8 bpw for TensorFold fa8853a0)",
        '  "layers.*.attn.compressor.wkv": 5',
        '  "layers.*.attn.compressor.wgate": 5',
        '  "layers.*.attn.indexer.wq_b": 5',
        '  "layers.*.attn.indexer.wk": 8',
        "",
        "  # Engram projections (layers 1 & 14)",
        '  "layers.*.engram.wkv": 5',
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Build YAQA-guided 2.86 bpw EXL3 recipe.yaml")
    ap.add_argument("--sensitivity", type=Path, default=None, help="Stage 1 layer_sensitivity.json")
    ap.add_argument("--n-25-layers", type=int, default=13, help="Number of routed layers at 2.5 bpw (13 -> ~195.4 GiB)")
    ap.add_argument("--out-yaml", type=Path, required=True)
    ap.add_argument("--out-w2-layers", type=Path, default=None, help="Write comma-separated selective w2 layer IDs")
    args = ap.parse_args()

    layers_25, meta = choose_25_layers(args.sensitivity, args.n_25_layers)
    # Approximate body bpw: 13 layers @ 2.5 -> 2.864 bpw
    approx_bpw = 3.025 - 0.01235 * len(layers_25)
    yaml_text = build_yaml(layers_25, target_bpw=approx_bpw)
    args.out_yaml.parent.mkdir(parents=True, exist_ok=True)
    args.out_yaml.write_text(yaml_text)
    if args.out_w2_layers:
        args.out_w2_layers.write_text(",".join(str(x) for x in layers_25) + "\n")
    print(f"Wrote {args.out_yaml} (2.5 bpw layers: {layers_25}, est. body bpw={approx_bpw:.3f})")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
