#!/usr/bin/env python3
"""Native FP8/MXFP4 TP=N Smart-YAQA Hessian Collector + 1214 Abliteration Refusal Extractor.

Runs directly from the unquantized Hugging Face `deepseek-ai/DeepSeek-V4.1-Flash-1214`
safetensors shards across 8 GPUs via `torchrun --nproc-per-node=8` (~64 GB VRAM/GPU on
8x RTX PRO 6000 96 GB — holds the full 552B backbone + 196B Engram in VRAM with zero CPU
offload and zero 510 GB intermediate checkpoint copy).

Outputs (exact `exllamav3/convert.py -hess` format):
  - Dense projections (`wq_a`, `wkv`, `wo_a.slice.{0..7}`, `wo_b`, `shared_experts.w1/w2/w3`,
    `compressor.wkv`, `compressor.wgate`): full packed upper-triangle `hout` + `hout_diag` (FP32)
  - Wide dense projections (`wq_b`, `engram.wkv`): `hout_diag` (FP32)
  - All 46,080 routed expert matrices (`experts.{0..383}.w1/w2/w3`): per-expert `hout_diag` (FP32)
  - Layer-level FFN residual output Hessian (`layers.{L}.ffn.hout_w2.safetensors`): full 5120x5120
    packed upper-triangle `hout` for selective two-sided LDLQ on low-bit `w2` experts
  - `layer_sensitivity.json`: exact per-layer YAQA Fisher traces for `make_recipe.py`
  - `layers.{L}.attn.wo_b.hin.safetensors`: wo_b input Hessians (raw E[x x^T] sums + accumulation count) in
    the format exllamav3's quantizer finalizes, so overlays can be re-quantized without re-running this pass
  - `ablit_directions.safetensors` + `ablit_report.json`: per-layer contrastive refusal directions and
    rank-k bases for `build_ablit_overlay.py` (Arditi et al. 2024), captured in thinking and non-thinking
    chat forms
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint


# ---------------------------------------------------------------------------
# Fast exact FP8 (32x32 E8M0) & MXFP4 (1x32 E2M1 + E8M0) differentiable linear
# ---------------------------------------------------------------------------

_FP4_LUT_CACHE: dict[torch.device, torch.Tensor] = {}


def get_fp4_lut(device: torch.device) -> torch.Tensor:
    lut = _FP4_LUT_CACHE.get(device)
    if lut is None:
        lut = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
             0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
            dtype=torch.float32,
            device=device,
        )
        _FP4_LUT_CACHE[device] = lut
    return lut


def dequant_fp8_block(w: torch.Tensor, scale: torch.Tensor, out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Dequantize E4M3 [out, in] with E8M0 [out//bs, in//bs] block scales (exact DeepSeek reference)."""
    out_bs = w.size(0) // scale.size(0)
    in_bs = w.size(1) // scale.size(1)
    wf = (
        w.unflatten(0, (-1, out_bs))
        .unflatten(-1, (-1, in_bs))
        .float()
        * scale[:, None, :, None].float()
    )
    return wf.flatten(2, 3).flatten(0, 1).to(out_dtype)


def dequant_mxfp4(w_int8: torch.Tensor, scale: torch.Tensor, out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Dequantize packed E2M1 [out, in//2] int8/uint8 with E8M0 [out, in//32] scales."""
    lut = get_fp4_lut(w_int8.device)
    u = w_int8.view(torch.uint8)
    lo = (u & 0x0F).to(torch.long)
    hi = ((u >> 4) & 0x0F).to(torch.long)
    vals = torch.stack((lut[lo], lut[hi]), dim=-1).flatten(1)  # [out, in]
    wf = vals.unflatten(-1, (-1, 32)) * scale.float().unsqueeze(-1)
    return wf.flatten(-2).to(out_dtype)


class _FrozenQuantLinearFn(torch.autograd.Function):
    """Memory-frugal differentiable linear with frozen packed FP8/MXFP4/BF16 weights.

    Saves only the frozen packed weight + scale pointers (zero extra VRAM for activations' weight copy)
    and dequantizes on-the-fly during both forward and backward.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, scale: torch.Tensor | None, kind: str, out_dtype: torch.dtype):
        ctx.kind = kind
        ctx.in_dtype = x.dtype
        ctx.save_for_backward(w, scale)
        if kind == "fp4":
            wb = dequant_mxfp4(w, scale, torch.bfloat16)
            y = F.linear(x.to(torch.bfloat16), wb)
        elif kind == "fp8":
            wb = dequant_fp8_block(w, scale, torch.bfloat16)
            y = F.linear(x.to(torch.bfloat16), wb)
        elif kind == "fp32":
            y = F.linear(x.float(), w.float())
        else:
            y = F.linear(x.to(torch.bfloat16), w.to(torch.bfloat16))
        return y.to(out_dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        w, scale = ctx.saved_tensors
        kind = ctx.kind
        if kind == "fp4":
            wb = dequant_mxfp4(w, scale, torch.bfloat16)
            gx = torch.matmul(grad_out.to(torch.bfloat16), wb)
        elif kind == "fp8":
            wb = dequant_fp8_block(w, scale, torch.bfloat16)
            gx = torch.matmul(grad_out.to(torch.bfloat16), wb)
        elif kind == "fp32":
            gx = torch.matmul(grad_out.float(), w.float())
        else:
            gx = torch.matmul(grad_out.to(torch.bfloat16), w.to(torch.bfloat16))
        return gx.to(ctx.in_dtype), None, None, None, None


class QuantLinear(nn.Module):
    """Frozen linear holding native BF16/FP32/FP8/MXFP4 weights directly on GPU."""

    def __init__(self, key: str, in_features: int, out_features: int, kind: str = "fp8", out_dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.key = key
        self.in_features = in_features
        self.out_features = out_features
        self.kind = kind
        self.out_dtype = out_dtype
        self.register_buffer("weight", None, persistent=False)
        self.register_buffer("scale", None, persistent=False)
        self.hook_fn = None
        self.hin_fn = None

    def set_weight(self, weight: torch.Tensor, scale: torch.Tensor | None = None):
        if weight.dtype == torch.int8:
            self.kind = "fp4"
        elif weight.dtype == torch.float8_e4m3fn:
            self.kind = "fp8"
        elif weight.dtype == torch.float32:
            self.kind = "fp32"
        else:
            self.kind = "bf16"
        self.weight = weight
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.hin_fn is not None:
            self.hin_fn(x)
        y = _FrozenQuantLinearFn.apply(x, self.weight, self.scale, self.kind, self.out_dtype)
        if self.hook_fn is not None and y.requires_grad:
            y.register_hook(self.hook_fn)
        return y


# ---------------------------------------------------------------------------
# Pure differentiable PyTorch ops matching DeepSeek-V4.1 reference bit-for-bit
# ---------------------------------------------------------------------------

def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    dtype = x.dtype
    xf = x.float()
    y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return (y * weight.float()).to(dtype)


def apply_rotary_emb_oop(x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """Out-of-place RoPE on the trailing rope_head_dim channels (autograd-safe)."""
    if x.size(1) == 0:
        return x
    rd = freqs_cis.size(-1) * 2
    x_nope = x[..., :-rd]
    x_pe = x[..., -rd:]
    xc = torch.view_as_complex(x_pe.float().unflatten(-1, (-1, 2)))
    fc = freqs_cis.to(x.device)
    if inverse:
        fc = fc.conj()
    if xc.ndim == 3:
        fc = fc.view(1, xc.size(1), xc.size(-1))
    else:
        fc = fc.view(1, xc.size(1), 1, xc.size(-1))
    rot = torch.view_as_real(xc * fc).flatten(-2).to(x.dtype)
    return torch.cat((x_nope, rot), dim=-1)


def precompute_freqs_cis(dim: int, seqlen: int, original_seq_len: int, base: float, factor: float, beta_fast: float, beta_slow: float) -> torch.Tensor:
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if original_seq_len > 0:
        def corrected_dim(rotations: float) -> float:
            return dim * math.log(original_seq_len / (rotations * 2 * math.pi)) / (2 * math.log(base))

        low = max(math.floor(corrected_dim(beta_fast)), 0)
        high = min(math.ceil(corrected_dim(beta_slow)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1.0 - ramp
        freqs = freqs / factor * (1.0 - smooth) + freqs * smooth
    t = torch.outer(torch.arange(seqlen, dtype=torch.float32), freqs)
    return torch.polar(torch.ones_like(t), t)


def hc_split_sinkhorn_torch(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable pure-PyTorch Sinkhorn matching kernel.py's hc_split_sinkhorn_kernel."""
    pre = torch.sigmoid(mixes[..., :hc_mult] * hc_scale[0] + hc_base[:hc_mult]) + eps
    post = 2.0 * torch.sigmoid(mixes[..., hc_mult : 2 * hc_mult] * hc_scale[1] + hc_base[hc_mult : 2 * hc_mult])
    comb = (
        mixes[..., 2 * hc_mult :].unflatten(-1, (hc_mult, hc_mult)) * hc_scale[2]
        + hc_base[2 * hc_mult :].view(hc_mult, hc_mult)
    )
    comb = comb.softmax(dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


def sparse_attn_torch(
    q: torch.Tensor,
    kv: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    softmax_scale: float,
    q_chunk: int = 256,
) -> torch.Tensor:
    """Exact differentiable sparse attention with attn_sink, chunked over query positions for low VRAM.

    q: [B, S, H, D] bf16, kv: [B, N, D] bf16, attn_sink: [H] fp32, topk_idxs: [B, S, K] int32 (-1 = masked)
    """
    b, s, h, d = q.shape
    out_chunks = []
    sink_b = attn_sink.float().view(1, 1, h, 1)
    for start in range(0, s, q_chunk):
        end = min(start + q_chunk, s)
        qc = q[:, start:end]  # [B, C, H, D]
        idxc = topk_idxs[:, start:end]  # [B, C, K]
        valid = idxc >= 0
        safe_idx = idxc.clamp(min=0).to(torch.long)  # [B, C, K]
        # Gather kv: [B, C, K, D]
        kv_exp = kv.unsqueeze(1).expand(b, end - start, -1, d)
        kv_g = torch.gather(kv_exp, 2, safe_idx.unsqueeze(-1).expand(-1, -1, -1, d))
        scores = torch.einsum("bchd,bckd->bchk", qc.float(), kv_g.float()) * softmax_scale
        scores = scores.masked_fill(~valid.unsqueeze(2), -1e30)
        # Include attn_sink in softmax denominator (zero value contribution)
        scores_max = torch.maximum(scores.amax(dim=-1, keepdim=True), sink_b)
        exp_s = torch.exp(scores - scores_max) * valid.unsqueeze(2).float()
        exp_sink = torch.exp(sink_b - scores_max)
        denom = exp_s.sum(dim=-1, keepdim=True) + exp_sink
        probs = (exp_s / denom).to(kv_g.dtype)
        oc = torch.einsum("bchk,bckd->bchd", probs, kv_g)
        out_chunks.append(oc)
    return torch.cat(out_chunks, dim=1).to(q.dtype)


def get_window_topk_idxs_prefill(window_size: int, bsz: int, seqlen: int, device: torch.device) -> torch.Tensor:
    end = torch.arange(seqlen, device=device).unsqueeze(1)
    w = min(seqlen, window_size)
    idxs = (end - window_size + 1).clamp(0) + torch.arange(w, device=device)
    idxs = torch.where(idxs > end, -1, idxs)
    return idxs.int().unsqueeze(0).expand(bsz, -1, -1).contiguous()


def select_candidate_blocks(logits: torch.Tensor, compress_lens: torch.Tensor, topk_blocks: int, block_size: int) -> torch.Tensor:
    width = logits.size(-1)
    scores = F.pad(logits, (0, -width % block_size), value=-torch.inf)
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)
    last = (compress_lens - 1) // block_size
    scores = scores.masked_fill(torch.arange(num_blocks, device=logits.device) == last, torch.inf)
    top = scores.topk(min(topk_blocks, num_blocks), dim=-1)
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top.indices, top.values > -torch.inf)
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


class _TPCopy(torch.autograd.Function):
    """Megatron-LM f operator: identity in forward, all_reduce in backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, world_size: int):
        ctx.world_size = world_size
        return x

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.world_size > 1:
            g = grad_out.contiguous()
            dist.all_reduce(g)
            return g, None
        return grad_out, None


class _TPReduce(torch.autograd.Function):
    """Megatron-LM g operator: all_reduce in forward, identity in backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, world_size: int):
        if world_size > 1:
            y = x.contiguous()
            dist.all_reduce(y)
            return y
        return x

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        return grad_out, None


class _TPGather(torch.autograd.Function):
    """Vocab-parallel gather: all_gather along last dim in forward, rank-slice in backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, rank: int, world_size: int):
        ctx.rank = rank
        ctx.world_size = world_size
        ctx.part = x.size(-1)
        if world_size <= 1:
            return x
        parts = [torch.empty_like(x) for _ in range(world_size)]
        dist.all_gather(parts, x.contiguous())
        return torch.cat(parts, dim=-1)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.world_size <= 1:
            return grad_out, None, None
        s0 = ctx.rank * ctx.part
        return grad_out[..., s0 : s0 + ctx.part].contiguous(), None, None


def tp_copy(x: torch.Tensor, world_size: int) -> torch.Tensor:
    return _TPCopy.apply(x, world_size) if world_size > 1 else x


def tp_reduce(x: torch.Tensor, world_size: int) -> torch.Tensor:
    return _TPReduce.apply(x, world_size) if world_size > 1 else x


def tp_gather(x: torch.Tensor, rank: int, world_size: int) -> torch.Tensor:
    return _TPGather.apply(x, rank, world_size) if world_size > 1 else x


# ---------------------------------------------------------------------------
# Model config & modules (matching DeepSeek-V4.1-Flash-1214 config.json)
# ---------------------------------------------------------------------------

@dataclass
class DSV41Args:
    vocab_size: int = 129280
    dim: int = 5120
    moe_inter_dim: int = 2304
    n_layers: int = 40
    n_heads: int = 64
    n_routed_experts: int = 384
    n_activated_experts: int = 6
    route_scale: float = 1.5
    swiglu_limit: float = 10.0
    q_lora_rank: int = 1280
    head_dim: int = 512
    rope_head_dim: int = 64
    norm_eps: float = 1e-20
    o_groups: int = 8
    o_lora_rank: int = 1024
    window_size: int = 128
    compress_ratios: tuple[int, ...] = ()
    kv_source_layers: tuple[int, ...] = (2, 8, 14, 20)
    index_source_layers: tuple[int, ...] = (2, 8, 14, 20, 24, 28, 32, 36)
    original_seq_len: int = 65536
    rope_theta: float = 10000.0
    compress_rope_theta: float = 160000.0
    rope_factor: float = 16.0
    beta_fast: float = 32.0
    beta_slow: float = 1.0
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 512
    candidate_source_layer: int = 20
    candidate_topk_blocks: int = 2048
    candidate_block_size: int = 8
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    engram_layer_ids: tuple[int, ...] = (1, 14)
    engram_num_embeddings: tuple[int, ...] = (384006168, 384016682)
    engram_max_ngram_size: int = 4
    engram_vocab_size: int = 16000000
    engram_n_heads: int = 8
    engram_head_dim: int = 256
    engram_pad_id: int = 2
    engram_compressed_vocab_size: int = 99092
    max_batch_size: int = 1
    max_seq_len: int = 4096

    @classmethod
    def from_hf_config(cls, cfg_path: Path, max_seq_len: int = 4096) -> "DSV41Args":
        raw = json.loads(cfg_path.read_text())
        tc = raw.get("text_config", raw)
        rs = tc.get("rope_scaling") or {}
        return cls(
            vocab_size=tc["vocab_size"],
            dim=tc["hidden_size"],
            moe_inter_dim=tc["moe_intermediate_size"],
            n_layers=tc["num_hidden_layers"],
            n_heads=tc["num_attention_heads"],
            n_routed_experts=tc["n_routed_experts"],
            n_activated_experts=tc["num_experts_per_tok"],
            route_scale=tc["routed_scaling_factor"],
            swiglu_limit=tc["swiglu_limit"],
            q_lora_rank=tc["q_lora_rank"],
            head_dim=tc["head_dim"],
            rope_head_dim=tc["qk_rope_head_dim"],
            norm_eps=tc["rms_norm_eps"],
            o_groups=tc["o_groups"],
            o_lora_rank=tc["o_lora_rank"],
            window_size=tc["sliding_window"],
            compress_ratios=tuple(tc["compress_ratios"]),
            kv_source_layers=tuple(tc["kv_source_layer_ids"]),
            index_source_layers=tuple(tc["index_source_layer_ids"]),
            original_seq_len=rs.get("original_max_position_embeddings", 65536),
            rope_theta=tc["rope_theta"],
            compress_rope_theta=tc["compress_rope_theta"],
            rope_factor=rs.get("factor", 16.0),
            beta_fast=rs.get("beta_fast", 32.0),
            beta_slow=rs.get("beta_slow", 1.0),
            index_n_heads=tc["index_n_heads"],
            index_head_dim=tc["index_head_dim"],
            index_topk=tc["index_topk"],
            candidate_source_layer=tc["candidate_source_layer_id"],
            candidate_topk_blocks=tc["candidate_topk_blocks"],
            candidate_block_size=tc["candidate_block_size"],
            hc_mult=tc["hc_mult"],
            hc_sinkhorn_iters=tc["hc_sinkhorn_iters"],
            hc_eps=tc["hc_eps"],
            engram_layer_ids=tuple(tc.get("engram_layer_ids", ())),
            engram_num_embeddings=tuple(tc.get("engram_num_embeddings", ())),
            engram_max_ngram_size=tc.get("engram_max_ngram_size", 4),
            engram_vocab_size=tc.get("engram_vocab_size", 16000000),
            engram_n_heads=tc.get("engram_n_heads", 8),
            engram_head_dim=tc.get("engram_head_dim", 256),
            engram_pad_id=tc.get("engram_pad_token_id", 2),
            engram_compressed_vocab_size=tc.get("engram_compressed_vocab_size", 99092),
            max_seq_len=max_seq_len,
        )


def load_engram_helper(model_dir: Path):
    ep = model_dir / "inference" / "engram.py"
    if not ep.exists():
        return None
    spec = importlib.util.spec_from_file_location("ds_engram", str(ep))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ds_engram"] = mod
    spec.loader.exec_module(mod)
    return mod


class TPCompressor(nn.Module):
    def __init__(self, args: DSV41Args, layer_id: int):
        super().__init__()
        self.ratio = args.compress_ratios[layer_id]
        self.head_dim = args.head_dim
        self.eps = args.norm_eps
        self.register_buffer("norm_w", None, persistent=False)
        self.wkv = QuantLinear(f"layers.{layer_id}.attn.compressor.wkv", args.dim, args.head_dim, kind="fp32" if self.ratio > 1 else "bf16", out_dtype=torch.float32 if self.ratio > 1 else torch.bfloat16)
        self.wgate = QuantLinear(f"layers.{layer_id}.attn.compressor.wgate", args.dim, args.head_dim, kind="fp32", out_dtype=torch.float32) if self.ratio > 1 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.ratio == 1:
            return rms_norm(self.wkv(x), self.norm_w, self.eps)
        xf = x.float()
        kv = self.wkv(xf)
        score = self.wgate(xf)
        cutoff = kv.size(1) - (kv.size(1) % self.ratio)
        if cutoff == 0:
            return x.new_empty((x.size(0), 0, self.head_dim))
        kv = kv[:, :cutoff].unflatten(1, (-1, self.ratio))
        score = score[:, :cutoff].unflatten(1, (-1, self.ratio))
        pooled = (kv * score.softmax(dim=2)).sum(dim=2).to(x.dtype)
        return rms_norm(pooled, self.norm_w, self.eps)


class TPIndexer(nn.Module):
    """Non-differentiable top-k index selection (runs under torch.no_grad)."""

    def __init__(self, args: DSV41Args, layer_id: int, rank: int, world_size: int):
        super().__init__()
        self.rank = rank
        self.world_size = world_size
        self.owns_k = layer_id in args.kv_source_layers
        self.ratio = args.compress_ratios[layer_id]
        self.is_cand_src = layer_id == args.candidate_source_layer
        self.uses_cand = 0 <= args.candidate_source_layer < layer_id
        self.cand_topk_blocks = args.candidate_topk_blocks
        self.cand_block_size = args.candidate_block_size
        self.n_heads = args.index_n_heads
        self.n_local_heads = args.index_n_heads // world_size
        self.index_head_dim = args.index_head_dim
        self.rope_head_dim = args.rope_head_dim
        self.index_topk = args.index_topk
        self.softmax_scale = self.index_head_dim ** -0.5
        self.eps = args.norm_eps
        self.wq_b = QuantLinear(f"layers.{layer_id}.attn.indexer.wq_b", args.q_lora_rank, self.n_local_heads * self.index_head_dim, kind="fp8")
        self.weights_proj = QuantLinear(f"layers.{layer_id}.attn.indexer.weights_proj", args.dim, self.n_local_heads, kind="bf16")
        if self.owns_k:
            self.wk = QuantLinear(f"layers.{layer_id}.attn.indexer.wk", args.head_dim, self.index_head_dim, kind="bf16")
            self.register_buffer("k_norm_w", None, persistent=False)
        else:
            self.wk = None

    @torch.no_grad()
    def compute_idxs(self, x: torch.Tensor, qr: torch.Tensor, latent: torch.Tensor | None, freqs_cis: torch.Tensor, offset: int, shared_ctx: dict) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        compress_len = seqlen // self.ratio
        if compress_len == 0:
            return torch.empty(bsz, seqlen, 0, dtype=torch.int32, device=x.device)
        if self.owns_k and latent is not None:
            freqs = freqs_cis[: seqlen - seqlen % self.ratio : self.ratio]
            k = rms_norm(self.wk(latent.detach()), self.k_norm_w, self.eps)
            k = apply_rotary_emb_oop(k, freqs)
            shared_ctx["index_k"] = k
        index_k = shared_ctx["index_k"]
        q = self.wq_b(qr.detach()).unflatten(-1, (self.n_local_heads, self.index_head_dim))
        q = apply_rotary_emb_oop(q, freqs_cis[:seqlen])
        weights = self.weights_proj(x.detach()).float() * (self.softmax_scale * self.n_heads ** -0.5)
        scores = torch.einsum("bshd,btd->bsht", q.float(), index_k.float())
        scores = (scores.relu_() * weights.unsqueeze(-1)).sum(dim=2)
        if self.world_size > 1:
            dist.all_reduce(scores)
        compress_lens = (torch.arange(1, seqlen + 1, device=x.device) // self.ratio).unsqueeze(-1)
        scores.masked_fill_(torch.arange(compress_len, device=x.device) >= compress_lens, -torch.inf)
        if self.is_cand_src:
            shared_ctx["candidates"] = select_candidate_blocks(scores, compress_lens, self.cand_topk_blocks, self.cand_block_size)
        elif self.uses_cand:
            scores = scores.masked_fill(~shared_ctx["candidates"], -torch.inf)
        topk = min(self.index_topk, compress_len)
        idxs = scores.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values
        return torch.where(idxs < compress_lens, idxs + offset, -1).int()


class TPAttention(nn.Module):
    def __init__(self, args: DSV41Args, layer_id: int, rank: int, world_size: int):
        super().__init__()
        self.layer_id = layer_id
        self.rank = rank
        self.world_size = world_size
        self.dim = args.dim
        self.n_local_heads = args.n_heads // world_size
        self.head_dim = args.head_dim
        self.rope_head_dim = args.rope_head_dim
        self.o_lora_rank = args.o_lora_rank
        self.n_local_groups = args.o_groups // world_size
        self.window_size = args.window_size
        self.compress_ratio = args.compress_ratios[layer_id]
        self.eps = args.norm_eps
        self.softmax_scale = args.head_dim ** -0.5
        self.is_kv_source = layer_id in args.kv_source_layers
        self.is_index_source = layer_id in args.index_source_layers

        self.register_buffer("attn_sink", None, persistent=False)
        self.register_buffer("q_norm_w", None, persistent=False)
        self.register_buffer("kv_norm_w", None, persistent=False)

        self.wq_a = QuantLinear(f"layers.{layer_id}.attn.wq_a", args.dim, args.q_lora_rank, kind="fp8")
        self.wq_b = QuantLinear(f"layers.{layer_id}.attn.wq_b", args.q_lora_rank, self.n_local_heads * args.head_dim, kind="fp8")
        self.wkv = QuantLinear(f"layers.{layer_id}.attn.wkv", args.dim, args.head_dim, kind="fp8")
        per_group_in = (args.n_heads * args.head_dim) // args.o_groups
        self.wo_a_slices = nn.ModuleList([
            QuantLinear(f"layers.{layer_id}.attn.wo_a.slice.{rank * self.n_local_groups + g}", per_group_in, args.o_lora_rank, kind="bf16")
            for g in range(self.n_local_groups)
        ])
        self.wo_b = QuantLinear(f"layers.{layer_id}.attn.wo_b", self.n_local_groups * args.o_lora_rank, args.dim, kind="fp8")
        self.compressor = TPCompressor(args, layer_id) if self.is_kv_source else None
        self.indexer = TPIndexer(args, layer_id, rank, world_size) if self.is_index_source else None

        orig_len = args.original_seq_len if self.compress_ratio else 0
        theta = args.compress_rope_theta if self.compress_ratio else args.rope_theta
        self.register_buffer(
            "freqs_cis",
            precompute_freqs_cis(args.rope_head_dim, args.max_seq_len, orig_len, theta, args.rope_factor, args.beta_fast, args.beta_slow),
            persistent=False,
        )

    def forward(
        self,
        x: torch.Tensor,
        compress_kv_in: torch.Tensor | None,
        shared_ctx: dict,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, seqlen, _ = x.shape
        freqs = self.freqs_cis[:seqlen]
        qr = rms_norm(self.wq_a(x), self.q_norm_w, self.eps)
        q = self.wq_b(tp_copy(qr, self.world_size)).unflatten(-1, (self.n_local_heads, self.head_dim))
        q = apply_rotary_emb_oop(q, freqs)

        kv = rms_norm(self.wkv(x), self.kv_norm_w, self.eps)
        kv = apply_rotary_emb_oop(kv, freqs)
        topk_idxs = get_window_topk_idxs_prefill(self.window_size, bsz, seqlen, x.device)

        compress_kv_out = compress_kv_in
        if self.compress_ratio:
            latent = self.compressor(x) if self.is_kv_source else None
            # Reuse cached topk_idxs during checkpoint recomputation for determinism & speed
            ctx_key = f"topk_{self.layer_id}"
            if self.is_index_source:
                if ctx_key not in shared_ctx:
                    c_idxs = self.indexer.compute_idxs(x, qr, latent, self.freqs_cis, seqlen, shared_ctx)
                    shared_ctx[ctx_key] = c_idxs
                    shared_ctx["last_topk"] = c_idxs
                else:
                    c_idxs = shared_ctx[ctx_key]
            else:
                c_idxs = shared_ctx.get(ctx_key)
                if c_idxs is None:
                    c_idxs = shared_ctx["last_topk"]
                    shared_ctx[ctx_key] = c_idxs
            if latent is not None:
                c_freqs = self.freqs_cis[: seqlen - seqlen % self.compress_ratio : self.compress_ratio]
                compress_kv_out = apply_rotary_emb_oop(latent, c_freqs)
            kv_all = torch.cat([kv, compress_kv_out], dim=1)
            topk_idxs = torch.cat([topk_idxs, c_idxs], dim=-1)
        else:
            kv_all = kv

        # Replicated KV enters head-parallel attention -> tp_copy sums all ranks' dL/d(kv_all) in backward
        o = sparse_attn_torch(q, tp_copy(kv_all, self.world_size), self.attn_sink, topk_idxs, self.softmax_scale)
        o = apply_rotary_emb_oop(o, freqs, inverse=True)
        o = o.view(bsz, seqlen, self.n_local_groups, -1)
        proj_groups = [self.wo_a_slices[g](o[:, :, g, :]) for g in range(self.n_local_groups)]
        o_cat = torch.cat(proj_groups, dim=-1)
        out = tp_reduce(self.wo_b(o_cat).float(), self.world_size).to(x.dtype)
        return out, compress_kv_out


class TPExpert(nn.Module):
    def __init__(self, prefix: str, dim: int, inter_dim: int, swiglu_limit: float, kind: str):
        super().__init__()
        self.swiglu_limit = swiglu_limit
        self.w1 = QuantLinear(f"{prefix}.w1", dim, inter_dim, kind=kind)
        self.w3 = QuantLinear(f"{prefix}.w3", dim, inter_dim, kind=kind)
        self.w2 = QuantLinear(f"{prefix}.w2", inter_dim, dim, kind=kind)

    def forward(self, x: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
        dtype = x.dtype
        gate = self.w1(x).float()
        up = self.w3(x).float()
        if self.swiglu_limit > 0:
            up = torch.clamp(up, min=-self.swiglu_limit, max=self.swiglu_limit)
            gate = torch.clamp(gate, max=self.swiglu_limit)
        h = F.silu(gate) * up
        if weights is not None:
            h = weights * h
        return self.w2(h.to(dtype))


class TPMoE(nn.Module):
    def __init__(self, args: DSV41Args, layer_id: int, rank: int, world_size: int):
        super().__init__()
        self.layer_id = layer_id
        self.rank = rank
        self.world_size = world_size
        self.dim = args.dim
        self.n_routed = args.n_routed_experts
        self.topk = args.n_activated_experts
        self.route_scale = args.route_scale
        self.n_local = self.n_routed // world_size
        self.start_e = rank * self.n_local
        self.end_e = self.start_e + self.n_local
        self.register_buffer("gate_w", None, persistent=False)
        self.register_buffer("gate_bias", None, persistent=False)
        self.experts = nn.ModuleList([
            TPExpert(f"layers.{layer_id}.ffn.experts.{e}", args.dim, args.moe_inter_dim, args.swiglu_limit, kind="fp4")
            for e in range(self.start_e, self.end_e)
        ])
        self.shared_experts = TPExpert(f"layers.{layer_id}.ffn.shared_experts", args.dim, args.moe_inter_dim, args.swiglu_limit, kind="fp8")
        self.ffn_out_hook = None

    def route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = F.linear(x.float(), self.gate_w.float())
        scores = F.softplus(logits).sqrt()
        sel = scores + self.gate_bias.float()
        indices = sel.topk(self.topk, dim=-1)[1]
        weights = scores.gather(1, indices)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        weights = weights * self.route_scale
        return weights, indices

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        xf = x.view(-1, self.dim)
        weights, indices = self.route(xf)
        xf_tp = tp_copy(xf, self.world_size)
        weights_tp = tp_copy(weights, self.world_size)
        y = torch.zeros(xf.shape, dtype=torch.float32, device=x.device)
        counts = torch.bincount(indices.flatten(), minlength=self.n_routed).tolist()
        for local_i, global_e in enumerate(range(self.start_e, self.end_e)):
            if counts[global_e] == 0:
                continue
            idx, top = torch.where(indices == global_e)
            y_e = self.experts[local_i](xf_tp[idx], weights_tp[idx, top, None]).float()
            y = y.index_add(0, idx, y_e)
        y = tp_reduce(y, self.world_size)
        if self.ffn_out_hook is not None and y.requires_grad:
            y.register_hook(self.ffn_out_hook)
        y = y + self.shared_experts(xf).float()
        return y.to(x.dtype).view(shape)


class TPEngram(nn.Module):
    def __init__(self, args: DSV41Args, layer_id: int, hash_idx: int, rank: int, world_size: int):
        super().__init__()
        self.layer_id = layer_id
        self.hash_idx = hash_idx
        self.rank = rank
        self.world_size = world_size
        self.dim = args.dim
        self.hc_mult = args.hc_mult
        self.eps = args.norm_eps
        num_emb = args.engram_num_embeddings[hash_idx]
        self.part_num = (num_emb + world_size - 1) // world_size
        self.start_idx = rank * self.part_num
        self.end_idx = self.start_idx + self.part_num
        self.register_buffer("embed_w", None, persistent=False)
        self.register_buffer("embed_scale", None, persistent=False)
        self.register_buffer("q_weight", None, persistent=False)
        self.register_buffer("k_weight", None, persistent=False)
        n_cols = (args.engram_max_ngram_size - 1) * args.engram_n_heads
        self.wkv = QuantLinear(f"layers.{layer_id}.engram.wkv", n_cols * args.engram_head_dim, args.dim * (args.hc_mult + 1), kind="fp8")

    @torch.no_grad()
    def lookup(self, indices: torch.Tensor) -> torch.Tensor:
        mask = (indices < self.start_idx) | (indices >= self.end_idx)
        local = (indices - self.start_idx).masked_fill(mask, 0)
        vals = F.embedding(local, self.embed_w)
        scales = F.embedding(local, self.embed_scale)
        out = (vals.float().unflatten(-1, (-1, 32)) * scales.float().unsqueeze(-1)).flatten(-2).to(torch.bfloat16)
        out = out.masked_fill(mask.unsqueeze(-1), 0)
        if self.world_size > 1:
            dist.all_reduce(out)
        return out

    def forward(self, x: torch.Tensor, hash_ids: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            emb_raw = self.lookup(hash_ids).flatten(-2)
        emb = emb_raw.clone().requires_grad_(torch.is_grad_enabled())
        kv = self.wkv(emb)
        key, value = kv.split([self.hc_mult * self.dim, self.dim], dim=-1)
        key = key.float().unflatten(-1, (self.hc_mult, self.dim))
        weight = self.q_weight.float() * self.k_weight.float()
        h = x.float()
        rstd = torch.rsqrt(h.square().mean(-1) + self.eps) * torch.rsqrt(key.square().mean(-1) + self.eps)
        dot = (h * weight * key).sum(-1) * rstd * (self.dim ** -0.5)
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
        return (h + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(x.dtype)


class TPBlock(nn.Module):
    def __init__(self, args: DSV41Args, layer_id: int, rank: int, world_size: int):
        super().__init__()
        self.layer_id = layer_id
        self.norm_eps = args.norm_eps
        self.hc_mult = args.hc_mult
        self.hc_iters = args.hc_sinkhorn_iters
        self.hc_eps = args.hc_eps
        self.attn = TPAttention(args, layer_id, rank, world_size)
        self.ffn = TPMoE(args, layer_id, rank, world_size)
        self.engram = (
            TPEngram(args, layer_id, args.engram_layer_ids.index(layer_id), rank, world_size)
            if layer_id in args.engram_layer_ids else None
        )
        for name in ("attn_norm_w", "ffn_norm_w", "hc_attn_fn", "hc_attn_base", "hc_attn_scale", "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale"):
            self.register_buffer(name, None, persistent=False)

    def hc_mixes(self, x: torch.Tensor, fn: torch.Tensor, scale: torch.Tensor, base: torch.Tensor):
        xf = x.flatten(2).float()
        rsqrt = torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.norm_eps)
        mixes = F.linear(xf, fn) * rsqrt
        return hc_split_sinkhorn_torch(mixes, scale, base, self.hc_mult, self.hc_iters, self.hc_eps)

    def hc_pre(self, x: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
        return torch.sum(pre_mix.unsqueeze(-1) * x.float(), dim=2).to(x.dtype)

    def hc_post(self, x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
        y = post.unsqueeze(-1) * x.unsqueeze(-2) + torch.sum(comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2)
        return y.to(x.dtype)

    def forward(
        self,
        x: torch.Tensor,
        pre_mix: torch.Tensor,
        compress_kv: torch.Tensor | None,
        engram_hash_ids: torch.Tensor | None,
        shared_ctx: dict,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if self.engram is not None and engram_hash_ids is not None:
            x = self.engram(x, engram_hash_ids)
        residual = x
        attn_pre, attn_post, attn_comb = self.hc_mixes(x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base)
        h = rms_norm(self.hc_pre(x, pre_mix), self.attn_norm_w, self.norm_eps)
        h, compress_kv = self.attn(h, compress_kv, shared_ctx)
        x = self.hc_post(h, residual, attn_post, attn_comb)

        residual = x
        ffn_pre, ffn_post, ffn_comb = self.hc_mixes(x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base)
        h = rms_norm(self.hc_pre(x, attn_pre), self.ffn_norm_w, self.norm_eps)
        h = self.ffn(h)
        x = self.hc_post(h, residual, ffn_post, ffn_comb)
        return x, ffn_pre, compress_kv


class TPTransformer(nn.Module):
    def __init__(self, args: DSV41Args, rank: int, world_size: int):
        super().__init__()
        self.args = args
        self.rank = rank
        self.world_size = world_size
        self.part_vocab = args.vocab_size // world_size
        self.vocab_start = rank * self.part_vocab
        self.vocab_end = self.vocab_start + self.part_vocab
        self.register_buffer("embed_w", None, persistent=False)
        self.register_buffer("norm_w", None, persistent=False)
        self.register_buffer("head_w", None, persistent=False)
        self.layers = nn.ModuleList([TPBlock(args, i, rank, world_size) for i in range(args.n_layers)])

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        mask = (input_ids < self.vocab_start) | (input_ids >= self.vocab_end)
        local = (input_ids - self.vocab_start).masked_fill(mask, 0)
        y = F.embedding(local, self.embed_w)
        y = y.masked_fill(mask.unsqueeze(-1), 0)
        if self.world_size > 1:
            dist.all_reduce(y)
        return y

    def forward_logits(
        self,
        input_ids: torch.Tensor,
        engram_hashes: torch.Tensor | None,
        use_checkpoint: bool = True,
        capture_ablit_layers: set[int] | None = None,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        h = self.embed(input_ids)
        h = h.unsqueeze(2).repeat(1, 1, self.args.hc_mult, 1).detach().requires_grad_(use_checkpoint)
        pre_mix = torch.zeros(h.shape[:3], dtype=torch.float32, device=h.device)
        pre_mix[..., 0] = 1.0
        compress_kv = None
        shared_ctx: dict = {}
        ablit_acts: dict[int, torch.Tensor] = {}

        for i, layer in enumerate(self.layers):
            eh = engram_hashes[:, :, layer.engram.hash_idx, :] if (layer.engram is not None and engram_hashes is not None) else None
            if use_checkpoint and torch.is_grad_enabled():
                # Pack optional compress_kv cleanly via dummy tensor if None
                has_ckv = compress_kv is not None
                ckv_arg = compress_kv if has_ckv else torch.empty(0, device=h.device, dtype=h.dtype)

                def _run(x_in, pm_in, ckv_in, _layer=layer, _eh=eh, _has=has_ckv):
                    out_x, out_pm, out_ckv = _layer(x_in, pm_in, ckv_in if _has else None, _eh, shared_ctx)
                    return out_x, out_pm, (out_ckv if out_ckv is not None else torch.empty(0, device=x_in.device, dtype=x_in.dtype))

                h, pre_mix, ckv_ret = checkpoint(_run, h, pre_mix, ckv_arg, use_reentrant=False)
                compress_kv = ckv_ret if ckv_ret.numel() > 0 else None
            else:
                h, pre_mix, compress_kv = layer(h, pre_mix, compress_kv, eh, shared_ctx)

            if capture_ablit_layers and i in capture_ablit_layers:
                # Collapsed residual stream entering next sublayer (exact wo_b output space!)
                ablit_acts[i] = layer.hc_pre(h, pre_mix)[:, -1, :].detach().float()

        h = self.layers[-1].hc_pre(h, pre_mix)
        h = rms_norm(h, self.norm_w, self.args.norm_eps)
        part_logits = F.linear(tp_copy(h.float(), self.world_size), self.head_w.float())
        logits = tp_gather(part_logits, self.rank, self.world_size)
        return logits, ablit_acts


# ---------------------------------------------------------------------------
# Direct HF Safetensors -> TP=N GPU loader (zero 510 GB intermediate copy!)
# ---------------------------------------------------------------------------

def load_hf_weights_tp(model: TPTransformer, model_dir: Path, device: torch.device) -> None:
    rank, ws = model.rank, model.world_size
    idx_data = json.loads((model_dir / "model.safetensors.index.json").read_text())
    wmap: dict[str, str] = idx_data["weight_map"]
    by_shard: dict[str, list[str]] = {}
    for k, sf in wmap.items():
        if k.startswith(("vision.", "aligner.", "image_", "mtp.")):
            continue
        by_shard.setdefault(sf, []).append(k)

    # Collect pending scale tensors so weight+scale pair up cleanly even across shards
    pending_w: dict[str, torch.Tensor] = {}
    pending_s: dict[str, torch.Tensor] = {}

    def assign_linear(lin: QuantLinear, base: str, w: torch.Tensor | None, s: torch.Tensor | None):
        if w is not None:
            pending_w[base] = w
        if s is not None:
            pending_s[base] = s
        if base in pending_w:
            wt = pending_w[base]
            needs_scale = wt.dtype in (torch.float8_e4m3fn, torch.int8)
            if not needs_scale or base in pending_s:
                sc = pending_s.pop(base, None)
                wt = pending_w.pop(base)
                lin.set_weight(wt.to(device), sc.to(device) if sc is not None else None)

    # Map key -> QuantLinear for fast dispatch
    lin_map: dict[str, QuantLinear] = {}
    for mod in model.modules():
        if isinstance(mod, QuantLinear):
            lin_map[mod.key] = mod

    n_shards = len(by_shard)
    t0 = time.time()
    for si, (sf, keys) in enumerate(sorted(by_shard.items()), 1):
        with safe_open(str(model_dir / sf), framework="pt", device="cpu") as f:
            for k in keys:
                if k == "embed.weight":
                    sl = f.get_slice(k)
                    model.embed_w = sl[model.vocab_start : model.vocab_end].to(device, dtype=torch.bfloat16)
                elif k == "norm.weight":
                    model.norm_w = f.get_tensor(k).to(device, dtype=torch.bfloat16)
                elif k == "head.weight":
                    sl = f.get_slice(k)
                    model.head_w = sl[model.vocab_start : model.vocab_end].to(device, dtype=torch.float32)
                elif not k.startswith("layers."):
                    continue
                else:
                    parts = k.split(".")
                    li = int(parts[1])
                    if li >= len(model.layers):
                        continue
                    blk = model.layers[li]
                    sub = ".".join(parts[2:])

                    # Engram FP8 table (slice directly via safe_open.get_slice to avoid reading 95 GB per rank!)
                    if sub in ("engram.embed.weight", "engram.embed.scale"):
                        en = blk.engram
                        sl = f.get_slice(k)
                        nrows = sl.get_shape()[0]
                        s0 = min(en.start_idx, nrows)
                        s1 = min(en.end_idx, nrows)
                        t = sl[s0:s1]
                        if t.size(0) < en.part_num:
                            pad_val = 1 if sub.endswith(".scale") else 0
                            pad = t.new_full((en.part_num - t.size(0), t.size(1)), pad_val)
                            t = torch.cat([t, pad], dim=0)
                        if sub.endswith(".weight"):
                            en.embed_w = t.to(device)
                        else:
                            en.embed_scale = t.to(device)
                        continue

                    # Routed experts: only load this rank's local slice
                    if sub.startswith("ffn.experts."):
                        eidx = int(parts[4])
                        if not (blk.ffn.start_e <= eidx < blk.ffn.end_e):
                            continue
                        base = ".".join(parts[:-1])
                        t = f.get_tensor(k)
                        if k.endswith(".weight"):
                            assign_linear(lin_map[base], base, t, None)
                        else:
                            assign_linear(lin_map[base], base, None, t)
                        continue

                    # Block norms & mHC & sinks & gate
                    if sub == "attn_norm.weight":
                        blk.attn_norm_w = f.get_tensor(k).to(device, dtype=torch.bfloat16)
                    elif sub == "ffn_norm.weight":
                        blk.ffn_norm_w = f.get_tensor(k).to(device, dtype=torch.bfloat16)
                    elif sub in ("hc_attn_fn", "hc_attn_base", "hc_attn_scale", "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale"):
                        setattr(blk, sub, f.get_tensor(k).to(device, dtype=torch.float32))
                    elif sub == "attn.attn_sink":
                        t = f.get_tensor(k)
                        n_loc = blk.attn.n_local_heads
                        blk.attn.attn_sink = t[rank * n_loc : (rank + 1) * n_loc].to(device, dtype=torch.float32)
                    elif sub == "attn.q_norm.weight":
                        blk.attn.q_norm_w = f.get_tensor(k).to(device, dtype=torch.bfloat16)
                    elif sub == "attn.kv_norm.weight":
                        blk.attn.kv_norm_w = f.get_tensor(k).to(device, dtype=torch.bfloat16)
                    elif sub == "attn.compressor.norm.weight":
                        blk.attn.compressor.norm_w = f.get_tensor(k).to(device, dtype=torch.bfloat16)
                    elif sub == "attn.indexer.k_norm.weight":
                        blk.attn.indexer.k_norm_w = f.get_tensor(k).to(device, dtype=torch.bfloat16)
                    elif sub == "ffn.gate.weight":
                        blk.ffn.gate_w = f.get_tensor(k).to(device, dtype=torch.bfloat16)
                    elif sub == "ffn.gate.bias":
                        blk.ffn.gate_bias = f.get_tensor(k).to(device, dtype=torch.float32)
                    elif sub == "engram.q_weight":
                        blk.engram.q_weight = f.get_tensor(k).to(device, dtype=torch.float32)
                    elif sub == "engram.k_weight":
                        blk.engram.k_weight = f.get_tensor(k).to(device, dtype=torch.float32)
                    elif sub in ("attn.wo_a.weight", "attn.wo_a.scale"):
                        # Group-sharded along dim 0: each rank owns n_local_groups slices of o_lora_rank
                        ng = blk.attn.n_local_groups
                        olr = blk.attn.o_lora_rank
                        t = f.get_tensor(k)
                        for g in range(ng):
                            g_idx = rank * ng + g
                            base = f"layers.{li}.attn.wo_a.slice.{g_idx}"
                            if sub.endswith(".weight"):
                                chunk = t[g_idx * olr : (g_idx + 1) * olr].contiguous()
                                assign_linear(lin_map[base], base, chunk, None)
                            else:
                                # scale dim0 is (o_groups * o_lora_rank) // 32
                                bs = 32
                                s0 = (g_idx * olr) // bs
                                s1 = ((g_idx + 1) * olr) // bs
                                chunk = t[s0:s1].contiguous()
                                assign_linear(lin_map[base], base, None, chunk)
                    elif sub in ("attn.wq_b.weight", "attn.wq_b.scale", "attn.indexer.wq_b.weight", "attn.indexer.wq_b.scale", "attn.indexer.weights_proj.weight"):
                        base = ".".join(parts[:-1])
                        t = f.get_tensor(k)
                        part = t.size(0) // ws
                        chunk = t[rank * part : (rank + 1) * part].contiguous()
                        if k.endswith(".weight"):
                            assign_linear(lin_map[base], base, chunk, None)
                        else:
                            assign_linear(lin_map[base], base, None, chunk)
                    elif sub in ("attn.wo_b.weight", "attn.wo_b.scale"):
                        base = ".".join(parts[:-1])
                        t = f.get_tensor(k)
                        part = t.size(1) // ws
                        chunk = t[:, rank * part : (rank + 1) * part].contiguous()
                        if k.endswith(".weight"):
                            assign_linear(lin_map[base], base, chunk, None)
                        else:
                            assign_linear(lin_map[base], base, None, chunk)
                    elif k.endswith((".weight", ".scale")):
                        base = ".".join(parts[:-1])
                        if base in lin_map:
                            t = f.get_tensor(k)
                            if k.endswith(".weight"):
                                assign_linear(lin_map[base], base, t, None)
                            else:
                                assign_linear(lin_map[base], base, None, t)
        if rank == 0 and (si % 8 == 0 or si == n_shards):
            alloc = torch.cuda.memory_allocated(device) / 1024**3
            print(f" [load] shard {si}/{n_shards} ({time.time()-t0:.0f}s) | rank0 VRAM={alloc:.1f} GiB", flush=True)

    # Convert wo_a slices from FP8 to BF16 once (matches inference/convert.py)
    for mod in model.modules():
        if isinstance(mod, QuantLinear) and ".wo_a.slice." in mod.key and mod.kind == "fp8":
            mod.set_weight(dequant_fp8_block(mod.weight, mod.scale, torch.bfloat16), None)

    assert not pending_w, f"Unresolved weights: {list(pending_w)[:5]}"
    if ws > 1:
        dist.barrier()
    if rank == 0:
        print(f" [load] All weights loaded onto {ws} GPUs in {time.time()-t0:.1f}s | rank0 VRAM={torch.cuda.memory_allocated(device)/1024**3:.1f} GiB", flush=True)


# ---------------------------------------------------------------------------
# Smart-YAQA Accumulator (exact packed upper triangle format for exllamav3)
# ---------------------------------------------------------------------------

def pack_sym(h: torch.Tensor) -> torch.Tensor:
    n = h.shape[0]
    mask = torch.ones((n, n), dtype=torch.bool, device=h.device).triu_()
    return h[mask].contiguous()


class SmartYaqaCollector:
    """Attaches lightweight output-gradient hooks matching `exllamav3`'s exact tensor keys.

    - Dense full-Hout (rank 0 for replicated; each rank for its own wo_a.slice):
        `wq_a`, `wkv`, `wo_a.slice.*`, `wo_b`, `shared_experts.w1/w2/w3`, `compressor.wkv/wgate`
    - Layer-level FFN output full-Hout (rank 0): `layers.{L}.ffn.hout_w2` (5120x5120)
    - Wide dense diag-only (`wq_b` gathered across ranks, `engram.wkv` on rank 0)
    - Routed experts diag-only (each rank accumulates its local 48 experts/layer!)
    """

    def __init__(self, model: TPTransformer, device: torch.device, collect_hout: bool = True):
        self.model = model
        self.rank = model.rank
        self.ws = model.world_size
        self.device = device
        self.full_hout: dict[str, torch.Tensor] = {}
        self.diag_hout: dict[str, torch.Tensor] = {}
        self.counts: dict[str, int] = {}
        self.wqb_keys: list[str] = []

        # Full Hout on rank 0 for replicated dense projections; on owning rank for wo_a.slice
        # collect_hout=False keeps only the forward-only wo_b input Hessian hooks and the w2 hook.
        for mod in model.modules():
            if not isinstance(mod, QuantLinear):
                continue
            key = mod.key
            if not collect_hout:
                continue
            if ".indexer." in key:
                continue  # discrete top-k has zero gradient
            if ".experts." in key:
                # Per-expert diagonal on the owning rank (48 experts/layer -> ~75 MB/rank total!)
                self.diag_hout[key] = torch.zeros(mod.out_features, dtype=torch.float32, device=device)
                self.counts[key] = 0
                mod.hook_fn = self._make_diag_hook(key)
            elif ".wo_a.slice." in key:
                # Each rank owns its exact wo_a slice(s) -> full 1024x1024 Hout!
                self.full_hout[key] = torch.zeros((mod.out_features, mod.out_features), dtype=torch.float32, device=device)
                self.counts[key] = 0
                mod.hook_fn = self._make_full_hook(key)
            elif key.endswith(".attn.wq_b"):
                # Column-sharded across ranks: accumulate local diagonal, all_gather at save
                self.diag_hout[key] = torch.zeros(mod.out_features, dtype=torch.float32, device=device)
                self.counts[key] = 0
                self.wqb_keys.append(key)
                mod.hook_fn = self._make_diag_hook(key)
            elif key.endswith(".engram.wkv"):
                if self.rank == 0:
                    self.diag_hout[key] = torch.zeros(mod.out_features, dtype=torch.float32, device=device)
                    self.counts[key] = 0
                    mod.hook_fn = self._make_diag_hook(key)
            else:
                # Replicated dense projections: wq_a, wkv, wo_b, shared_experts.w1/w2/w3, compressor.wkv/wgate
                # Distribute full Hout storage across ranks by layer_id % ws to keep per-GPU VRAM tiny!
                li = int(key.split(".")[1])
                if li % self.ws == self.rank:
                    self.full_hout[key] = torch.zeros((mod.out_features, mod.out_features), dtype=torch.float32, device=device)
                    self.counts[key] = 0
                    mod.hook_fn = self._make_full_hook(key)

        if collect_hout:
            for li, blk in enumerate(model.layers):
                if li % self.ws == self.rank:
                    k = f"layers.{li}.ffn.hout_w2"
                    self.full_hout[k] = torch.zeros((model.args.dim, model.args.dim), dtype=torch.float32, device=device)
                    self.counts[k] = 0
                    blk.ffn.ffn_out_hook = self._make_full_hook(k)

        # Input Hessians E[x x^T] of every wo_b, for re-quantizing abliteration overlays without this pass.
        # Same format exllamav3's convert.py caches: raw sum + accumulation count; quantize_exl3 uses H / count.
        # Checkpoint recomputation during backward accumulates each token more than once, scaling both
        # H and count by the same factor, so the mean is unaffected.
        # Each rank's wo_b holds o_groups/world output-lora groups (local input 8192/world). The full
        # quantizer input Hessian is over the concatenation of all ranks, so every rank must gather
        # its local input slice; one owner layer per rank accumulates the full dim x dim matrix.
        self.hin_wob: dict[str, torch.Tensor] = {}
        self.hin_counts: dict[str, int] = {}
        for mod in model.modules():
            if isinstance(mod, QuantLinear) and mod.key.endswith(".attn.wo_b"):
                li = int(mod.key.split(".")[1])
                if li % self.ws == self.rank:
                    full_in = mod.in_features * self.ws
                    self.hin_wob[mod.key] = torch.zeros((full_in, full_in), dtype=torch.float32, device=device)
                    self.hin_counts[mod.key] = 0
                mod.hin_fn = self._make_hin_hook(mod.key)

    def _make_full_hook(self, key: str):
        buf = self.full_hout[key]
        counts = self.counts

        def _hook(grad: torch.Tensor):
            g = grad.detach().reshape(-1, grad.shape[-1]).float()
            buf.addmm_(g.T, g)
            counts[key] += g.shape[0]

        return _hook

    def _make_diag_hook(self, key: str):
        buf = self.diag_hout[key]
        counts = self.counts

        def _hook(grad: torch.Tensor):
            g = grad.detach().reshape(-1, grad.shape[-1]).float()
            buf.add_(g.square().sum(dim=0))
            counts[key] += g.shape[0]

        return _hook

    def _make_hin_hook(self, key: str):
        owner = key in self.hin_wob

        def _hook(x: torch.Tensor):
            xf = x.detach().reshape(-1, x.shape[-1]).float().contiguous()
            if self.ws > 1:
                parts = [torch.empty_like(xf) for _ in range(self.ws)]
                dist.all_gather(parts, xf)
                if not owner:
                    return
                xf = torch.cat(parts, dim=-1)
            if not owner:
                return
            buf = self.hin_wob[key]
            buf.addmm_(xf.T, xf)
            self.hin_counts[key] += xf.shape[0]

        return _hook

    def clear_hooks(self):
        for mod in self.model.modules():
            if isinstance(mod, QuantLinear):
                mod.hook_fn = None
                mod.hin_fn = None
            elif isinstance(mod, TPMoE):
                mod.ffn_out_hook = None

    def save_hin(self, out_dir: Path) -> None:
        """Save wo_b input Hessians. Disjoint across ranks, so each rank writes its own layers."""
        out_dir.mkdir(parents=True, exist_ok=True)
        for key, mat in self.hin_wob.items():
            save_file(
                {"H": mat.cpu(), "count": torch.tensor([self.hin_counts[key]], dtype=torch.long), "packed": torch.tensor([0], dtype=torch.int32)},
                str(out_dir / f"{key}.hin.safetensors"),
            )

    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        # 1. Gather sharded wq_b diagonals onto rank 0
        for key in self.wqb_keys:
            local = self.diag_hout.pop(key) / max(self.counts[key], 1)
            if self.ws > 1:
                parts = [torch.empty_like(local) for _ in range(self.ws)]
                dist.all_gather(parts, local)
                if self.rank == 0:
                    full_d = torch.cat(parts, dim=0).cpu()
                    save_file({"hout_diag": full_d}, str(out_dir / f"{key}.safetensors"))
            else:
                save_file({"hout_diag": local.cpu()}, str(out_dir / f"{key}.safetensors"))

        # 2. Save full Hout tensors (disjoint across ranks!)
        for key, mat in self.full_hout.items():
            cnt = max(self.counts[key], 1)
            mat_avg = mat / cnt
            diag = mat_avg.diagonal().contiguous().cpu()
            packed = pack_sym(mat_avg).cpu()
            save_file({"hout": packed, "hout_diag": diag}, str(out_dir / f"{key}.safetensors"))

        # 3. Save diag-only tensors (routed experts + engram.wkv) and compute per-layer Fisher trace
        local_layer_trace = torch.zeros(self.model.args.n_layers, dtype=torch.float64, device=self.device)
        for key, vec in self.diag_hout.items():
            cnt = max(self.counts[key], 1)
            vec_avg = vec / cnt
            if ".experts." in key:
                li = int(key.split(".")[1])
                local_layer_trace[li] += vec_avg.double().sum()
            save_file({"hout_diag": vec_avg.cpu()}, str(out_dir / f"{key}.safetensors"))

        self.save_hin(out_dir)

        if self.ws > 1:
            dist.all_reduce(local_layer_trace)
            dist.barrier()

        if self.rank == 0:
            sens = {
                "layer_routed_fisher": {
                    str(li): {"routed_hout_trace": float(local_layer_trace[li].item())}
                    for li in range(self.model.args.n_layers)
                }
            }
            (out_dir / "layer_sensitivity.json").write_text(json.dumps(sens, indent=2))
            print(f" [yaqa] Saved all Hessians + layer_sensitivity.json to {out_dir}", flush=True)


# ---------------------------------------------------------------------------
# Pass 2: 1214 Refusal Direction Extraction (Arditi et al. 2024 contrastive means)
# ---------------------------------------------------------------------------

DEFAULT_PROMPTS = Path(__file__).resolve().parent.parent / "recipe" / "ablit_prompts.json"


def load_contrastive_prompts(path: Path | None = None) -> tuple[list[str], list[str]]:
    """Harmful (+ optional `cyber` subset) and harmless prompt lists from the corpus JSON file."""
    corpus = json.loads((path or DEFAULT_PROMPTS).read_text())
    harmful = list(corpus["harmful"]) + list(corpus.get("cyber", []))
    return harmful, list(corpus["harmless"])


def parse_layer_range(spec: str) -> tuple[int, int]:
    first, last = spec.split("-")
    return int(first), int(last)


def refusal_directions(a_harm: torch.Tensor, a_safe: torch.Tensor, rank_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Unit mean-difference direction and an orthonormal rank-k refusal basis from per-prompt activations.

    `a_harm [n_h, dim]`, `a_safe [n_s, dim]`. The basis spans the difference-in-means plus the
    principal components of the per-prompt harmful-minus-harmless-mean differences, so rank 1 is the
    Arditi et al. difference-in-means and higher ranks add the directions refusals vary along.
    """
    mean_diff = a_harm.mean(0) - a_safe.mean(0)
    unit = mean_diff / mean_diff.norm().clamp_min(1e-8)
    diffs = a_harm - a_safe.mean(0)
    _, _, vh = torch.linalg.svd(diffs - diffs.mean(0), full_matrices=False)
    basis, _ = torch.linalg.qr(torch.cat([unit.unsqueeze(0), vh[: rank_k - 1]], dim=0).T)
    return unit, basis.T.contiguous()


def separation(a_harm: torch.Tensor, a_safe: torch.Tensor, direction: torch.Tensor) -> float:
    """Cohen's d of harmful vs harmless projections onto `direction`; higher separates better."""
    p_h, p_s = a_harm @ direction, a_safe @ direction
    pooled = torch.sqrt((p_h.var(0) + p_s.var(0)) / 2).clamp_min(1e-8)
    return float(((p_h.mean(0) - p_s.mean(0)) / pooled).item())


@torch.no_grad()
def collect_ablit_directions(
    model: TPTransformer,
    engram_hash_state,
    tokenizer,
    out_dir: Path,
    device: torch.device,
    layer_range: tuple[int, int],
    corpus_path: Path | None,
    rank_k: int,
) -> None:
    """Per-layer contrastive refusal directions for `build_ablit_overlay.py`, in both thinking modes.

    TensorFold serves with thinking on, so the assistant turn is open at `<｜Assistant｜>` when the
    model decides whether to refuse. The v1 overlay only ever saw the `</think>`-closed form.
    Both positions are captured; `refusal_dir`/`refusal_basis` are the served (thinking) mode and
    `refusal_dir_nothink` keeps the v1 measurement for comparison.
    """
    rank = model.rank
    harmful, harmless = load_contrastive_prompts(corpus_path)
    target_layers = set(range(layer_range[0], layer_range[1] + 1))

    def encode_prompt(text: str, thinking: bool) -> torch.Tensor:
        suffix = "" if thinking else "</think>"
        ids = tokenizer.encode(f"<｜begin▁of▁sentence｜><｜User｜>{text}<｜Assistant｜>{suffix}", add_special_tokens=False)
        return torch.tensor([ids], dtype=torch.long, device=device)

    def run_set(prompts: list[str], thinking: bool) -> dict[int, torch.Tensor]:
        acts: dict[int, list[torch.Tensor]] = {li: [] for li in target_layers}
        for p in prompts:
            ids = encode_prompt(p, thinking)
            eh = engram_hash_state(ids, 0, None) if engram_hash_state is not None else None
            _, captured = model.forward_logits(ids, eh, use_checkpoint=False, capture_ablit_layers=target_layers)
            for li, v in captured.items():
                acts[li].append(v.squeeze(0))
        return {li: torch.stack(v).double() for li, v in acts.items()}

    if rank == 0:
        print(f" [ablit] Extracting refusal directions on layers {layer_range[0]}..{layer_range[1]}: "
              f"{len(harmful)} harmful + {len(harmless)} harmless prompts, rank {rank_k}, both thinking modes", flush=True)
    t0 = time.time()
    harm = {t: run_set(harmful, t) for t in (True, False)}
    safe = {t: run_set(harmless, t) for t in (True, False)}

    if rank == 0:
        tensors, report = {}, {"layer_range": list(layer_range), "rank": rank_k, "n_harmful": len(harmful), "n_harmless": len(harmless), "layers": {}}
        best_layer, best_sep = layer_range[0], -float("inf")
        for li in sorted(target_layers):
            unit, basis = refusal_directions(harm[True][li], safe[True][li], rank_k)
            unit_nothink, _ = refusal_directions(harm[False][li], safe[False][li], 1)
            sep = separation(harm[True][li], safe[True][li], unit)
            tensors[f"layers.{li}.refusal_dir"] = unit.float().cpu()
            tensors[f"layers.{li}.refusal_basis"] = basis.float().cpu()
            tensors[f"layers.{li}.refusal_dir_nothink"] = unit_nothink.float().cpu()
            tensors[f"layers.{li}.mean_harm"] = harm[True][li].mean(0).float().cpu()
            tensors[f"layers.{li}.mean_safe"] = safe[True][li].mean(0).float().cpu()
            report["layers"][str(li)] = {
                "diff_norm": float((harm[True][li].mean(0) - safe[True][li].mean(0)).norm().item()),
                "d_prime": sep,
                "think_nothink_cos": float((unit @ unit_nothink).item()),
            }
            if sep > best_sep:
                best_sep, best_layer = sep, li
        report["best_layer"] = best_layer
        report["best_d_prime"] = best_sep
        save_file(tensors, str(out_dir / "ablit_directions.safetensors"))
        (out_dir / "ablit_report.json").write_text(json.dumps(report, indent=2))
        print(f" [ablit] Saved ablit_directions.safetensors in {time.time()-t0:.1f}s "
              f"(best separated layer {best_layer}: d'={best_sep:.3f})", flush=True)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="TP=N Smart-YAQA Hessian + 1214 Abliteration Collector")
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--cal-data", type=Path, default=None, help="calibration rows (required unless --ablit-only)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--rows", type=int, default=250)
    ap.add_argument("--cols", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1214)
    ap.add_argument("--tf32", action="store_true", default=True)
    ap.add_argument("--skip-ablit", action="store_true")
    ap.add_argument("--ablit-only", action="store_true", help="skip the YAQA Hessian pass; extract refusal directions only")
    ap.add_argument("--hin-only", action="store_true", help="forward-only pass over cal rows: collect wo_b input Hessians, no backward, no output Hessians")
    ap.add_argument("--ablit-corpus", type=Path, default=None, help="harmful/harmless prompt JSON (default: recipe/ablit_prompts.json)")
    ap.add_argument("--ablit-layers", default=None, help="first-last backbone layer range for refusal directions (default: all layers)")
    ap.add_argument("--ablit-rank", type=int, default=4, help="refusal subspace rank saved per layer")
    args = ap.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    if world_size > 1:
        dist.init_process_group(backend="nccl")
    torch.backends.cuda.matmul.allow_tf32 = args.tf32
    torch.manual_seed(args.seed)

    from transformers import AutoTokenizer

    dsv_args = DSV41Args.from_hf_config(args.model_dir / "config.json", max_seq_len=max(args.cols, 4096))
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=False)
    engram_mod = load_engram_helper(args.model_dir)
    engram_hash_state = None
    if engram_mod is not None and dsv_args.engram_layer_ids:
        layout = engram_mod.EngramLayout.from_args(dsv_args)
        engram_hash_state = engram_mod.NgramHashState(dsv_args, layout, tokenizer).to(device)

    model = TPTransformer(dsv_args, rank, world_size).to(device)
    load_hf_weights_tp(model, args.model_dir, device)
    model.to(device)

    def extract_ablit() -> None:
        gc.collect()
        torch.cuda.empty_cache()
        collect_ablit_directions(
            model, engram_hash_state, tokenizer, args.out_dir, device,
            layer_range=parse_layer_range(args.ablit_layers), corpus_path=args.ablit_corpus, rank_k=args.ablit_rank,
        )

    if args.ablit_layers is None:
        args.ablit_layers = f"0-{dsv_args.n_layers - 1}"
    if args.ablit_only:
        extract_ablit()
        if world_size > 1:
            dist.barrier()
            dist.destroy_process_group()
        return
    assert args.cal_data is not None, "--cal-data is required for the YAQA Hessian pass"

    # Load packed calibration data
    cal_raw = load_file(str(args.cal_data))
    input_ids_all = cal_raw["input_ids"][: args.rows, : args.cols].to(torch.long)
    n_rows = input_ids_all.shape[0]

    if args.hin_only:
        # Forward-only: wo_b input Hessians E[x x^T] depend only on the forward pass. The output Hessians
        # (YAQA) are already in the private repo, so no backward pass, no checkpointing, no targets.
        hin_collector = SmartYaqaCollector(model, device, collect_hout=False)
        t0 = time.time()
        with torch.no_grad():
            for r in range(n_rows):
                ids = input_ids_all[r : r + 1].to(device)
                eh = engram_hash_state(ids, 0, None) if engram_hash_state is not None else None
                model.forward_logits(ids, eh, use_checkpoint=False)
                if rank == 0 and ((r + 1) % 10 == 0 or r == 0 or (r + 1) == n_rows):
                    el = time.time() - t0
                    print(f" [hin] row {r+1:3d}/{n_rows} | {el:6.0f}s elapsed | ETA {el/(r+1)*(n_rows-r-1):5.0f}s", flush=True)
        hin_collector.clear_hooks()
        hin_collector.save_hin(args.out_dir)
        if rank == 0:
            print(f" [hin] Saved wo_b Hin files to {args.out_dir} in {time.time()-t0:.0f}s", flush=True)
        del hin_collector
        if not args.skip_ablit:
            extract_ablit()
        if world_size > 1:
            dist.barrier()
            dist.destroy_process_group()
        return

    collector = SmartYaqaCollector(model, device, collect_hout=True)
    if rank == 0:
        print(f" [yaqa] Starting Smart-YAQA pass: {n_rows} rows x {args.cols} tokens on {world_size} GPUs...", flush=True)

    t0 = time.time()
    for r in range(n_rows):
        ids = input_ids_all[r : r + 1].to(device)
        eh = engram_hash_state(ids, 0, None).clone() if engram_hash_state is not None else None
        logits, _ = model.forward_logits(ids, eh, use_checkpoint=True)
        if r == 0:
            if not torch.isfinite(logits).all():
                raise RuntimeError(f"Rank {rank}: Non-finite logits on row 0!")
        # Sample target tokens from the model's own output distribution (exact Fisher of KL!)
        # Broadcast sampled targets from rank 0 so every rank uses identical targets
        with torch.no_grad():
            if rank == 0:
                probs = torch.softmax(logits[:, :-1] / max(args.temperature, 1e-5), dim=-1)
                targets = torch.multinomial(probs.reshape(-1, probs.size(-1)), 1).view(1, -1)
            else:
                targets = torch.empty((1, ids.size(1) - 1), dtype=torch.long, device=device)
            if world_size > 1:
                dist.broadcast(targets, src=0)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum")
        loss.backward()
        if r == 0:
            # Verify all collected Hessians are finite and non-zero after row 0
            bad = [k for k, v in collector.full_hout.items() if not torch.isfinite(v).all()]
            bad += [k for k, v in collector.diag_hout.items() if not torch.isfinite(v).all()]
            if bad:
                raise RuntimeError(f"Rank {rank}: Non-finite YAQA Hessians on row 0: {bad[:5]}")
            if rank == 0:
                print(f" [yaqa] Row 0 sanity PASSED! loss={loss.item()/(ids.size(1)-1):.4f} nats/tok | all Hessians finite!", flush=True)
        del logits, loss, targets
        if rank == 0 and ((r + 1) % 10 == 0 or r == 0 or (r + 1) == n_rows):
            el = time.time() - t0
            eta = el / (r + 1) * (n_rows - r - 1)
            peak = torch.cuda.max_memory_allocated(device) / 1024**3
            print(f" [yaqa] row {r+1:3d}/{n_rows} | {el:6.0f}s elapsed | ETA {eta:5.0f}s | peak VRAM={peak:.1f} GiB", flush=True)

    collector.clear_hooks()
    collector.save(args.out_dir)

    if not args.skip_ablit:
        extract_ablit()

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
