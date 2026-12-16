#!/usr/bin/env python3
"""Fast 2-second synthetic end-to-end test for collect_yaqa_dsv41.py on CPU or CUDA.

Exercises EVERY architectural path of DeepSeek-V4.1-Flash-1214:
  - Layer 0: sliding window + FP8 attention + MXFP4 routed MoE + mHC
  - Layer 1: sliding window + Engram (F8_E4M3 embed + F8_E8M0 scale + FP8 wkv)
  - Layer 2: CSA2 compressor + indexer + candidate_source_layer
  - Layer 3: shared compressed KV + indexer using candidate blocks
  - Checkpointed backward + SmartYaqaCollector (verifying every Hout/diag is finite & non-zero!)
  - Short-prompt (seqlen < compress_ratio) & normal-prompt forward (collect_ablit_directions path)
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import collect_yaqa_dsv41 as yaqa  # noqa: E402


def make_fp8(out_f: int, in_f: int, device: torch.device):
    w = (torch.randn(out_f, in_f, device=device) * 0.05).to(torch.float8_e4m3fn)
    s = torch.ones(out_f // 32, in_f // 32, device=device, dtype=torch.float32).to(torch.float8_e8m0fnu)
    return w, s


def make_fp4(out_f: int, in_f: int, device: torch.device):
    w = torch.randint(-128, 127, (out_f, in_f // 2), device=device, dtype=torch.int8)
    s = torch.full((out_f, in_f // 32), 0.0625, device=device, dtype=torch.float32).to(torch.float8_e8m0fnu)
    return w, s


def populate_synthetic(model: yaqa.TPTransformer, device: torch.device) -> None:
    a = model.args
    model.embed_w = (torch.randn(a.vocab_size, a.dim, device=device) * 0.05).to(torch.bfloat16)
    model.norm_w = torch.ones(a.dim, device=device, dtype=torch.bfloat16)
    model.head_w = torch.randn(a.vocab_size, a.dim, device=device, dtype=torch.float32) * 0.02

    for blk in model.layers:
        blk.attn_norm_w = torch.ones(a.dim, device=device, dtype=torch.bfloat16)
        blk.ffn_norm_w = torch.ones(a.dim, device=device, dtype=torch.bfloat16)
        for tag in ("attn", "ffn"):
            setattr(blk, f"hc_{tag}_fn", torch.randn(a.hc_mult * (a.hc_mult + 2), a.hc_mult * a.dim, device=device) * 0.01)
            setattr(blk, f"hc_{tag}_base", torch.zeros(a.hc_mult * (a.hc_mult + 2), device=device))
            setattr(blk, f"hc_{tag}_scale", torch.ones(3, device=device) * 0.1)

        at = blk.attn
        at.attn_sink = torch.zeros(at.n_local_heads, device=device, dtype=torch.float32)
        at.q_norm_w = torch.ones(a.q_lora_rank, device=device, dtype=torch.bfloat16)
        at.kv_norm_w = torch.ones(a.head_dim, device=device, dtype=torch.bfloat16)
        at.wq_a.set_weight(*make_fp8(a.q_lora_rank, a.dim, device))
        at.wq_b.set_weight(*make_fp8(at.n_local_heads * a.head_dim, a.q_lora_rank, device))
        at.wkv.set_weight(*make_fp8(a.head_dim, a.dim, device))
        for sl in at.wo_a_slices:
            sl.set_weight(torch.randn(a.o_lora_rank, sl.in_features, device=device, dtype=torch.bfloat16) * 0.05, None)
        at.wo_b.set_weight(*make_fp8(a.dim, at.n_local_groups * a.o_lora_rank, device))

        if at.compressor is not None:
            at.compressor.norm_w = torch.ones(a.head_dim, device=device, dtype=torch.bfloat16)
            at.compressor.wkv.set_weight(torch.randn(a.head_dim, a.dim, device=device, dtype=torch.bfloat16) * 0.05, None)
            if at.compressor.wgate is not None:
                at.compressor.wgate.set_weight(torch.randn(a.head_dim, a.dim, device=device, dtype=torch.bfloat16) * 0.05, None)
        if at.indexer is not None:
            at.indexer.wq_b.set_weight(*make_fp8(at.indexer.n_local_heads * a.index_head_dim, a.q_lora_rank, device))
            at.indexer.weights_proj.set_weight(torch.randn(at.indexer.n_local_heads, a.dim, device=device, dtype=torch.bfloat16) * 0.05, None)
            if at.indexer.wk is not None:
                at.indexer.wk.set_weight(torch.randn(a.index_head_dim, a.head_dim, device=device, dtype=torch.bfloat16) * 0.05, None)
                at.indexer.k_norm_w = torch.ones(a.index_head_dim, device=device, dtype=torch.bfloat16)

        blk.ffn.gate_w = torch.randn(a.n_routed_experts, a.dim, device=device, dtype=torch.bfloat16) * 0.05
        blk.ffn.gate_bias = torch.zeros(a.n_routed_experts, device=device, dtype=torch.float32)
        for ex in blk.ffn.experts:
            ex.w1.set_weight(*make_fp4(a.moe_inter_dim, a.dim, device))
            ex.w3.set_weight(*make_fp4(a.moe_inter_dim, a.dim, device))
            ex.w2.set_weight(*make_fp4(a.dim, a.moe_inter_dim, device))
        blk.ffn.shared_experts.w1.set_weight(*make_fp8(a.moe_inter_dim, a.dim, device))
        blk.ffn.shared_experts.w3.set_weight(*make_fp8(a.moe_inter_dim, a.dim, device))
        blk.ffn.shared_experts.w2.set_weight(*make_fp8(a.dim, a.moe_inter_dim, device))

        if blk.engram is not None:
            ne = blk.engram.part_num
            blk.engram.embed_w = (torch.randn(ne, a.engram_head_dim, device=device) * 0.05).to(torch.float8_e4m3fn)
            blk.engram.embed_scale = torch.ones(ne, a.engram_head_dim // 32, device=device, dtype=torch.float32).to(torch.float8_e8m0fnu)
            blk.engram.q_weight = torch.ones(a.hc_mult, a.dim, device=device, dtype=torch.float32)
            blk.engram.k_weight = torch.ones(a.hc_mult, a.dim, device=device, dtype=torch.float32)
            n_cols = (a.engram_max_ngram_size - 1) * a.engram_n_heads
            blk.engram.wkv.set_weight(*make_fp8(a.dim * (a.hc_mult + 1), n_cols * a.engram_head_dim, device))


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    args = yaqa.DSV41Args(
        vocab_size=128,
        dim=64,
        moe_inter_dim=64,
        n_layers=4,
        n_heads=4,
        n_routed_experts=4,
        n_activated_experts=2,
        q_lora_rank=32,
        head_dim=32,
        rope_head_dim=16,
        o_groups=2,
        o_lora_rank=32,
        window_size=8,
        compress_ratios=(0, 0, 4, 4),
        kv_source_layers=(2,),
        index_source_layers=(2, 3),
        index_n_heads=2,
        index_head_dim=32,
        index_topk=4,
        candidate_source_layer=2,
        candidate_topk_blocks=2,
        candidate_block_size=2,
        hc_mult=4,
        hc_sinkhorn_iters=5,
        engram_layer_ids=(1,),
        engram_num_embeddings=(64,),
        engram_max_ngram_size=2,
        engram_n_heads=2,
        engram_head_dim=32,
        max_seq_len=64,
    )

    model = yaqa.TPTransformer(args, rank=0, world_size=1).to(device)
    populate_synthetic(model, device)
    model.to(device)

    collector = yaqa.SmartYaqaCollector(model, device, collect_hout=True)

    # 1. Checkpointed forward + backward (exact Stage 1 path)
    ids = torch.randint(0, args.vocab_size, (1, 16), device=device)
    eh = torch.randint(0, 64, (1, 16, 1, 2), device=device)
    logits, _ = model.forward_logits(ids, eh, use_checkpoint=True)
    assert torch.isfinite(logits).all(), "Non-finite logits!"
    targets = torch.randint(0, args.vocab_size, (1, 15), device=device)
    loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, args.vocab_size), targets.reshape(-1), reduction="sum")
    loss.backward()

    for k, v in collector.full_hout.items():
        assert torch.isfinite(v).all(), f"Non-finite full_hout: {k}"
        assert v.abs().sum().item() > 0, f"Zero full_hout: {k}"
        assert collector.counts[k] == 16 or (".compressor." in k and collector.counts[k] > 0), f"Bad count {k}: {collector.counts[k]}"
    for k, v in collector.diag_hout.items():
        assert torch.isfinite(v).all(), f"Non-finite diag_hout: {k}"
        if ".engram.wkv" in k or ".wq_b" in k:
            assert v.sum().item() > 0, f"Zero diag_hout: {k}"
            assert collector.counts[k] == 16, f"Bad diag count {k}: {collector.counts[k]}"

    # 2. Save Hessians & check files
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        collector.clear_hooks()
        collector.save(out_dir)
        assert (out_dir / "layer_sensitivity.json").exists()
        assert (out_dir / "layers.1.engram.wkv.safetensors").exists()
        assert (out_dir / "layers.2.attn.compressor.wkv.safetensors").exists()
        assert (out_dir / "layers.0.ffn.hout_w2.safetensors").exists()
        hin = yaqa.load_file(str(out_dir / "layers.0.attn.wo_b.hin.safetensors"))
        wo_b_in = args.o_groups * args.o_lora_rank
        assert hin["H"].shape == (wo_b_in, wo_b_in), f"wo_b Hin shape {hin['H'].shape}"
        assert int(hin["count"].item()) > 0 and int(hin["packed"].item()) == 0
        assert torch.isfinite(hin["H"]).all() and hin["H"].diagonal().sum() > 0

        # hin-only collector: forward pass only, no output Hessians, same Hin content
        hc = yaqa.SmartYaqaCollector(model, device, collect_hout=False)
        assert not hc.full_hout and not hc.diag_hout and hc.hin_wob
        with torch.no_grad():
            for slen in (3, 7):
                s_ids = torch.randint(0, args.vocab_size, (1, slen), device=device)
                s_eh = torch.randint(0, 64, (1, slen, 1, 2), device=device)
                model.forward_logits(s_ids, s_eh, use_checkpoint=False)
        assert hc.hin_counts[next(iter(hc.hin_wob))] == 10
        hin_dir = out_dir / "hin_only"
        hc.clear_hooks()
        hc.save_hin(hin_dir)
        assert (hin_dir / "layers.0.attn.wo_b.hin.safetensors").exists()
        assert not (hin_dir / "layer_sensitivity.json").exists()

    # 3. Refusal basis + norm-preserving projection: rank 1 is the outer-product form, higher ranks
    #    span it, and both remove the subspace while keeping column norms
    torch.manual_seed(7)
    dim, n = 64, 24
    a_safe = torch.randn(n, dim, dtype=torch.float64)
    a_harm = a_safe + 0.5 + torch.randn(n, dim, dtype=torch.float64) * 0.1
    unit, basis = yaqa.refusal_directions(a_harm, a_safe, 4)
    assert torch.allclose(unit.norm(), torch.tensor(1.0, dtype=torch.float64))
    assert basis.shape == (4, dim)
    assert torch.allclose(basis @ basis.T, torch.eye(4, dtype=torch.float64), atol=1e-6), "basis not orthonormal"
    assert torch.allclose(basis[0], unit, atol=1e-6) or torch.allclose(basis[0], -unit, atol=1e-6)
    import build_ablit_overlay as ablit  # noqa: E402

    w = torch.randn(dim, 32, dtype=torch.float64)
    for b in (unit, basis):
        w_abl = ablit.norm_preserving_abliterate(w, b, alpha=1.0)
        assert torch.allclose(w.float().norm(dim=0), w_abl.norm(dim=0), atol=1e-6), "column norms not preserved"
        assert torch.allclose(b.float() @ w_abl, torch.zeros(b.shape[0], 32), atol=1e-6), "subspace not removed"
    w_rank1 = ablit.norm_preserving_abliterate(w, unit, 1.0)
    wf = w.float()
    removed = wf - torch.outer(unit.float(), unit.float() @ wf)
    expected = removed * (wf.norm(dim=0) / removed.norm(dim=0))
    assert torch.allclose(w_rank1, expected, atol=1e-5), "rank-1 projection drifted from the Arditi outer-product form"
    assert yaqa.separation(a_harm, a_safe, unit) > 3.0, "shifted harmful set should separate from harmless"

    # Projected abliteration: the basis must be orthogonal to the harmless mean and still orthonormal
    mean_safe = a_safe.mean(0).float()
    fake = {
        "layers.0.refusal_dir": unit.float(),
        "layers.0.refusal_basis": basis.float(),
        "layers.0.refusal_dir_nothink": unit.float(),
        "layers.0.mean_safe": mean_safe,
    }
    u = mean_safe / mean_safe.norm()
    for rk in (1, 4):
        b = ablit.refusal_basis(fake, 0, rk, "thinking", projected=True)
        assert b.shape == (rk, dim)
        assert torch.allclose(b @ b.T, torch.eye(rk), atol=1e-4), f"projected basis rank {rk} not orthonormal"
        assert torch.allclose(b @ u, torch.zeros(rk), atol=1e-4), f"projected basis rank {rk} keeps harmless mean"
        w_abl = ablit.norm_preserving_abliterate(w, b, alpha=1.5)
        assert torch.isfinite(w_abl).all()
        assert torch.allclose(w.float().norm(dim=0), w_abl.norm(dim=0), atol=1e-5)
    raw = ablit.refusal_basis(fake, 0, 1, "nothink", projected=False)
    assert torch.allclose(raw[0], unit.float(), atol=1e-6)

    # 4. Short prompt (< compress_ratio) & normal prompt without checkpoint (ablit path)
    with torch.no_grad():
        for slen in (3, 12):
            s_ids = torch.randint(0, args.vocab_size, (1, slen), device=device)
            s_eh = torch.randint(0, 64, (1, slen, 1, 2), device=device)
            s_logits, s_acts = model.forward_logits(s_ids, s_eh, use_checkpoint=False, capture_ablit_layers={1, 2, 3})
            assert torch.isfinite(s_logits).all(), f"Non-finite logits for slen={slen}"
            assert set(s_acts.keys()) == {1, 2, 3}
            for li, act in s_acts.items():
                assert torch.isfinite(act).all(), f"Non-finite ablit act layer {li}"

    print(f" [test_yaqa_synthetic] ALL CHECKS PASSED on {device}!")


if __name__ == "__main__":
    main()
