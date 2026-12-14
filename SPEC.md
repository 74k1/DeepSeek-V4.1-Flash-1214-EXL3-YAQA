# DSQ Technical Specification

Document:    DSQ-1214-SPEC
Target:      deepseek-ai/DeepSeek-V4.1-Flash-1214
Runtime:     TensorFold Zig (MiaAI-Lab 209f3908 / 0001-0074 or jayleaton c2ff5c72 / 0001-0095)
Hardware:    2x NVIDIA DGX Spark (GB10, sm_121, 128 GiB unified RAM each, CX-7 RoCEv2)

------------------------------------------------------------------------
1. System Topology & Trust Boundaries
------------------------------------------------------------------------

All heavy artifacts transfer directly between the ephemeral 8x GPU build
node and Hugging Face repositories over HTTPS (TCP 443). The local
workstation acts solely as a thin control plane and never holds model
weights, Hessians, or Engram tables.

```text
  +--------------------+        HTTPS/443 (API)        +------------------------+
  |  Workstation       | ----------------------------> |  Vast.ai 8x GPU Node   |
  |  (thin client)     |                               |  (ephemeral; auto-     |
  |  .env (0600)       | <-- HF logs/status.json ----- |   destroyed on exit)   |
  +--------------------+                               +-----------+------------+
                                                                   |
                          +----------------------------------------+
                          | 1. Pull 510 GB base (FP8 + MXFP4)
                          | 2. Stage ~8 GiB Hessians + refusal vectors (Stage 1, 4x B200)
                          | 3. Push 193.98 GiB stock EXL3-YAQA pack (Stage 2, 8x B200)
                          | 4. Push 650.67 MiB 104-tensor wo_b overlay (Stage 2, 8x B200)
                          v
  +----------------------------------------------------------------------------+
  |  Published Hugging Face Artifacts                                          |
  |                                                                            |
  |  [A] 74k1/DeepSeek-V4.1-Flash-1214-EXL3-YAQA          @ 02d9577c (public)  |
  |  [B] 74k1/DeepSeek-V4.1-Flash-1214-EXL3-YAQA-ablit    @ 23320fc2 (gated)   |
  |  [S] ${HF_TARGET_REPO}-hessians (user-owned build staging when reproducing)|
  +------------------------------------+---------------------------------------+
                                       |
                                       v  (pull + SHA256 verify + 1214 Engram)
  +-----------------------------+  CX-7 RoCEv2   +-----------------------------+
  |  Rank 0 / Head              | <============> |  Rank 1 / Worker            |
  |  GB10 sm_121, 128 GiB       |   MTU 9000     |  GB10 sm_121, 128 GiB       |
  |  API :8888 (OpenAI/Anthr.)  |   mlx5_0       |  TP follower                |
  +-----------------------------+                +-----------------------------+
```

Repository separation rationale:
  - Repo [A] contains unmodified base-model weights quantized with EXL3
    and YAQA. It can be audited, shared, or mirrored independently.
  - Repo [B] isolates the 104 behavioral overlay tensors (layers 10..35
    attn.wo_b) behind independent access controls and SHA256 pins.
  - Staging [S] (created under your own HF namespace during reproduction)
    holds intermediate Fisher/Hessian factors and run telemetry so Stage 2
    conversion can be retuned without repeating Stage 1 gradient collection.

------------------------------------------------------------------------
2. Memory & Bitrate Budget (2x DGX Spark, TP=2)
------------------------------------------------------------------------

Available unified memory per Spark: ~121 GiB usable (~116 GiB above the
5 GiB OS/hard floor). TP=2 shards routed experts, attention heads, and
split KV pools across both nodes; replicated dense weights, norms, and
buffers occupy both nodes.

Component                         Count       Rate       Codebook  Notes
------------------------------------------------------------------------
Routed experts (27 layers)        31,104      3.0 bpw    mul1/K2=6 EAQ + YAQA hout_diag
Routed experts (13 mid layers)    14,976      2.5 bpw    mul1/K2=5 EAQ + selective w2 Hout
Shared experts (40 layers)           120      5.0 bpw    mul1/K2=10 Full two-sided Hout
Attention wq_a, wkv (L0)               2      6.0 bpw    mul1/K2=12 Full two-sided Hout
Attention wq_a, wkv (L1..39)          78      5.0 bpw    mul1/K2=10 Full two-sided Hout
Attention wq_b (40 layers)            40      5.0 bpw    mul1/K2=10 YAQA hout_diag
Attention wo_a.slice.{0..7}          320      5.0 bpw    mul1/K2=10 Full two-sided Hout
Attention wo_b (40 layers)            40      5.0 bpw    mul1/K2=10 Full two-sided Hout
CSA2 compressor wkv, wgate             8      5.0 bpw    mul1/K2=10 Full two-sided Hout
CSA2 indexer wq_b                      4      5.0 bpw    mul1/K2=10 Full two-sided Hout
CSA2 indexer wk                        4      8.0 bpw    mul1/K2=16 TensorFold invariant
Engram wkv (L1, L14)                   2      5.0 bpw    mul1/K2=10 YAQA hout_diag
Output head (head)                     1      6.0 bpw    mul1/K2=12 pfdense integer rate
MTP / DSpark (mtp.0..2)           routed      4.0 bpw    mul1/K2=8  Draft acceptance
MTP / DSpark (mtp.0..2)            dense      6.0 bpw    mul1/K2=12 --hq promoted
Vision tower + aligner + bias_vl     all      BF16/F32   unquant   Native image path
Engram tables (model-00047/48)    L1,L14      FP8/E8M0   unquant   NVMe-packed per rank
------------------------------------------------------------------------
Total EXL3 pack on disk:          193.98 GiB  (96.99 GiB resident per Spark)
Verified tensors / trellises:     192,499 tensors / 47,900 trellises (0 packed signs)
Effective body bitrate:           2.86 bpw    (zero 2.0-bit layers)
KV pool headroom (4096-aligned):  2,097,152 tokens (512 x 4096) across 4 slots;
                                  KV_SPLIT=0 replicated FP8 MLA KV uses 3.50 GiB/rank
                                  (4 KV source layers [2,8,14,20], 1,790 B/tok)

------------------------------------------------------------------------
3. Smart-YAQA + EAQ Formulation & Literature Basis
------------------------------------------------------------------------

Quantization methods and citations combined in DSQ:
  - GPTQ / OPTQ    Frantar et al. (ICLR 2023, arXiv:2210.17323) — H_in error feedback
  - QuIP#          Tseng et al. (ICML 2024, arXiv:2402.04396) — RHT + LDLQ rounding
  - QTIP           Tseng et al. (NeurIPS 2024, arXiv:2406.11235) — EXL3 mul1 TCQ
  - YAQA           Tseng, Sun, De Sa (2025, arXiv:2505.22988) — H_out two-sided LDLQ
  - LLM Quant Ref  Lang, Guo, Huang (2024, arXiv:2411.02530) — mixed-precision design
  - EAQ            ExLlamaV3 moe_affinity (-mae 0.01, -mar 262144) — MoE H_in
  - Abliteration   Arditi et al. (NeurIPS 2024, arXiv:2406.11717) — refusal projection

Standard EXL3 minimizes input-weighted Frobenius error:
    min_Q  tr( (W - Q) H_in (W - Q)^T )

YAQA (Yet Another Quantization Algorithm) incorporates output-side
curvature via the empirical Fisher / Gauss-Newton approximation
H_out = E[g g^T] where g = dL/dy under KL-sampled targets from the
model's own distribution:
    min_Q  tr( H_out (W - Q) H_in (W - Q)^T )

Because full two-sided LDLQ executes 463 anti-diagonal steps per matrix,
running it over all 46,080 routed expert matrices is unnecessary. DSQ
partitions curvature work by marginal perplexity impact:

  1. Full two-sided H_out LDLQ on all dense projections whose output
     dimension fits cleanly (wq_a, wkv, wo_a.slice.*, wo_b,
     shared_experts.w1/w2/w3, compressor.wkv/wgate).
  2. Selective layer-shared two-sided H_out LDLQ on w2 (down_proj) of
     the 13 lowest-sensitivity 2.5 bpw MoE layers, using the exact
     5120x5120 FFN output curvature layers.{L}.ffn.hout_w2.
  3. Per-expert diagonal output weighting (hout_diag via --out_scales
     yaqa) plus router-affinity input Hessians (EAQ: -mae 0.01,
     -mar 262144) across all 46,080 routed expert matrices.
  4. Sensitivity-guided bit allocation: Stage 1 records the exact per-
     layer routed Fisher trace in layer_sensitivity.json. Protected
     structural layers {0,1,2,3,8,14,20,36,37,38,39} remain pinned at
     3.0 bpw; the 13 lowest-trace remaining layers take 2.5 bpw.

------------------------------------------------------------------------
4. TensorFold Zig (fa8853a0) Binary Contract Invariants
------------------------------------------------------------------------

Every generated pack is validated by scripts/verify_pack.py before
upload against the exact invariants enforced by TensorFold Zig:

  - Codebook:   mul1 only; every EXL3 tensor carries FP16 `suh` and
                `svh` scales (zero packed-sign `su`/`sv` tensors;
                enforced via EXL3_FORCE_FP16_SCALES=1).
  - Bitrates:   Dense pfdense projections strictly in K2 in {8,10,12,16}
                (4, 5, 6, 8 bpw). Backbone routed experts in {5, 6}
                (2.5, 3.0 bpw). MTP routed experts at K2=8 (4.0 bpw).
  - Required:   EXL3 quantized `layers.{2,8,14,20}.attn.indexer.wk` and
                `layers.{1,14}.engram.wkv` (via upstream exllamav3
                patches in patches/apply_exllamav3_patches.py).
  - Naming:     `mtp.2.markov_head.{embed,head}.weight` (repaired from
                exllamav3's internal markov_w1/w2 alias if present).
  - F32 exact:  `ffn.gate.bias`, `hc_*`, `attn_sink`, `confidence_head`.
  - Metadata:   1214 `encoding/`, `chat_template.jinja`, `vision.*`,
                `aligner.*`, and `gate.bias_vl` preserved verbatim.
  - Engram:     190 GiB FP8 tables excluded from EXL3 pack
                (EXL3_SKIP_NGRAM_COPY=1) and packed per-rank directly
                from deepseek-ai/DeepSeek-V4.1-Flash-1214 @ 8108c1f4.

------------------------------------------------------------------------
5. Abliteration Overlay Contract (104 Tensors)
------------------------------------------------------------------------

Refusal directions are extracted directly from the unquantized 1214
model across 64 contrastive prompt pairs (layers 10..35, collapsed mHC
residual stream in exact wo_b output space). For each layer L in 10..35:

    W_proj  = W - alpha * (r_L (r_L^T W))
    W_ablit = W_proj * (||W||_col / ||W_proj||_col)

Each edited FP8 wo_b matrix is re-quantized to EXL3 5 bpw (mul1, FP16
suh/svh) using Stage 2's calibrated wo_b H_in and Stage 1's two-sided
wo_b H_out (measured proxy_err 0.000140..0.000511). The resulting
overlay (`exl3_wo_b_l10_35.safetensors`, 650.67 MiB) contains exactly
104 tensors (26 layers x {trellis, suh, svh, mul1} = 104 keys) and
writes ABLIT_META.json with `"n_edited": 104` when grafted.

------------------------------------------------------------------------
6. Compatibility with 1017 Engine & Assets
------------------------------------------------------------------------

Verified directly against upstream checkpoints:
  - config.json (architecture, RoPE, Engram, MoE): byte-identical
    between 1017 and 1214 (sha256 8be45ce0476004a3f529fd896115a4a2...).
  - tokenizer.json: byte-identical between 1017 and 1214
    (sha256 c90dfa01249db1be4245780a052ede75...).
  - encoding/encoding.py: updated in 1214 (parallel tool calls and
    grounding spans); used during calibration and copied into the pack.

Consequently, existing TensorFold Zig binaries, serving containers, and
compiled sm_121 AOT Triton/RoPE/Engram-host assets require zero recompilation
when migrating from 1017 to 1214. Only the EXL3 pack, optional 1214 wo_b
overlay, and 1214 Engram shards change. For full 1214 grounding control-token
parity (<|ref|>, <|box|>, <|point|>, <|polygon|>), use an engine carrying
MiaAI-Lab patch 0073 (serve/env.spark.example).

------------------------------------------------------------------------
7. Serving Engine Speedup Profiles (MiaAI-Lab + Jayleaton)
------------------------------------------------------------------------

Two curated serving profiles sit under serve/ for 2x DGX Spark (TP=2):

  - serve/env.spark.example (MiaAI-Lab @ 209f3908, TensorFold @ 83b5b7f1 +
    patches 0001-0074): sets KV_SPLIT=0 (replicated compressed MLA KV, -8
    RoCE KV syncs/round), PF_DENSE_FP8=1 (sm_121 QMMA.16832 FP8 prefill),
    MARKOV_FP8=1 (0070, halves Markov W2 read traffic), COPY_FIRST=1 +
    PREDICTION=1 (0071-0072), 0073 1214 grounding tokens, optional 0074
    50-image/video vision sidecar, 4096-aligned POOL_TOKENS=2097152, and
    GB10 memory floors 3.5/2.0/2.0 GiB (#157).

  - serve/env.jayleaton.example (jayleaton @ c2ff5c72, TensorFold @ f212eeab
    + patches 0001-0095): sets 0092 x3gm v3 + idle RoCE CQ skip, 0093 4K
    prefill workspace retention above 6.5 GiB, 0094 zero-spill x3ld decode
    + RT=8 prefetch, 0095 in-place dense3 + fused DSpark r1, and
    TF_DSV41_SESSION_LCP_RESUME=1 (32K rewritten-history checkpoints), with
    optional concurrent-variants stock+ablit serving.

Both profiles lock GPU clocks identically on both Sparks
(`sudo nvidia-smi -lgc 0,2200`), disable cuMem on GB10 UMA
(`NCCL_CUMEM_ENABLE=0`, `NCCL_CUMEM_HOST_ENABLE=0`), mount a shared
mode-0600 32-byte `rank-secret` at `/run/secrets/rank-secret`
(`TF_RANK_SECRET_FILE`), pass `serve/seccomp-io-uring.json` plus
`--ulimit stack=67108864` for `io_uring` Engram streaming, and enforce
`POOL_TOKENS % 4096 == 0` in `serve/run_rank.sh` when `TF_DSV41_GRAPHS=1`.
