# DSQ Technical Specification

Document:    DSQ-1214-SPEC
Target:      deepseek-ai/DeepSeek-V4.1-Flash-1214
Runtime:     ashhart/TensorFold @ 0d6f769775afd2e66896eb1081b59c7a1318155c + patches/tensorfold/01..17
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
  |  [A] 74k1/DeepSeek-V4.1-Flash-1214-EXL3-YAQA          @ 1b8d7f92 (public)  |
  |  [B] 74k1/DeepSeek-V4.1-Flash-1214-EXL3-YAQA-ablit    @ bf4b2671 (gated)   |
  |  [S] User-owned HF staging repo (created during reproduction runs only)    |
  +------------------------------------+---------------------------------------+
                                       |
                                       v  (pull + SHA256 verify + 1214 Engram)
  +-----------------------------+  CX-7 RoCEv2   +-----------------------------+
  |  Rank 0 / Head              | <============> |  Rank 1 / Worker            |
  |  GB10 sm_121, 128 GiB       |   MTU 9000     |  GB10 sm_121, 128 GiB       |
  |  API :8888 (OpenAI/Anthr.)  |   dual-rail    |  TP follower                |
  +-----------------------------+                +-----------------------------+
```

Repository separation rationale:
  - Repo [A] contains unmodified base-model weights quantized with EXL3
    and YAQA. It can be audited, shared, or mirrored independently.
  - Repo [B] isolates the 104 behavioral overlay tensors (layers 10..35
    attn.wo_b) behind independent access controls and SHA256 pins.
  - Staging [S] (created under the user's own HF namespace during
    reproduction) holds intermediate Fisher/Hessian factors and run
    telemetry so Stage 2 conversion can be retuned without repeating
    Stage 1 gradient collection.

------------------------------------------------------------------------
2. Memory & Bitrate Budget (2x DGX Spark, TP=2)
------------------------------------------------------------------------

Available unified memory per Spark: ~121 GiB usable (~116 GiB above the
5 GiB OS/hard floor). TP=2 shards routed experts and attention heads
across both nodes; replicated dense weights, norms, compressed MLA KV
(`KV_SPLIT=0`), and buffers occupy both nodes.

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
Concurrent -Ablit wo_b banks:     ~650 MiB/rank (both variants resident simultaneously)
Verified tensors / trellises:     192,499 tensors / 47,900 trellises (0 packed signs)
Effective body bitrate:           2.86 bpw    (zero 2.0-bit layers)
KV pool headroom (4096-aligned):  4,194,304 tokens (1024 x 4096 = 4.19M) across 8 slots;
                                  KV_SPLIT=0 replicated FP8 MLA KV uses 6.99 GiB/rank
                                  (4 KV source layers [2,8,14,20], 1,790 B/tok; 1.66 GiB
                                  in GB10 DRM carveout + 5.34 GiB unified RAM; leaves
                                  6.86 GiB r0 / 8.35 GiB r1 MemAvailable post-boot)

------------------------------------------------------------------------
3. Smart-YAQA + EAQ Formulation & Literature Basis
------------------------------------------------------------------------

Quantization methods combined in DSQ:
  - GPTQ / OPTQ    Frantar et al. (ICLR 2023, arXiv:2210.17323) -- H_in error feedback
  - QuIP#          Tseng et al. (ICML 2024, arXiv:2402.04396) -- RHT + LDLQ rounding
  - QTIP           Tseng et al. (NeurIPS 2024, arXiv:2406.11235) -- EXL3 mul1 TCQ
  - YAQA           Tseng, Sun, De Sa (2025, arXiv:2505.22988) -- H_out two-sided LDLQ
  - LLM Quant Ref  Lang, Guo, Huang (2024, arXiv:2411.02530) -- mixed-precision design
  - EAQ            ExLlamaV3 moe_affinity (-mae 0.01, -mar 262144) -- MoE H_in
  - Abliteration   Arditi et al. (NeurIPS 2024, arXiv:2406.11717) -- refusal projection

Standard EXL3 minimizes input-weighted Frobenius error:
    min_Q  tr( (W - Q) H_in (W - Q)^T )

YAQA incorporates output-side curvature via the empirical Fisher /
Gauss-Newton approximation H_out = E[g g^T] where g = dL/dy under
KL-sampled targets from the model's own distribution:
    min_Q  tr( H_out (W - Q) H_in (W - Q)^T )

DSQ partitions curvature work by marginal perplexity impact:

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
4. TensorFold Binary Contract Invariants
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
                `layers.{1,14}.engram.wkv` (via patches/apply_exllamav3_patches.py).
  - Naming:     `mtp.2.markov_head.{embed,head}.weight` (repaired from
                exllamav3's internal markov_w1/w2 alias if present).
  - F32 exact:  `ffn.gate.bias`, `hc_*`, `attn_sink`, `confidence_head`.
  - Metadata:   1214 `encoding/`, `chat_template.jinja`, `vision.*`,
                `aligner.*`, and `gate.bias_vl` preserved verbatim.
  - Engram:     190 GiB FP8 tables excluded from EXL3 pack
                (EXL3_SKIP_NGRAM_COPY=1) and packed per-rank directly
                from deepseek-ai/DeepSeek-V4.1-Flash-1214 @ 8108c1f4
                using tf-dsv41-engram-pack.

------------------------------------------------------------------------
5. Abliteration Overlay & Concurrent Serving Contract (104 Tensors)
------------------------------------------------------------------------

Refusal bases are extracted from the unquantized 1214 model in thinking
mode (layers 10..35, collapsed mHC residual stream in exact wo_b output
space, peak d' = 7.43 at layer 25), orthogonalized against the harmless
mean direction (`--projected`), and applied with column-norm preservation:

    B_proj  = orthonormalize(B - (B u) u^T),   u = mean_safe / ||mean_safe||
    W_proj  = W - alpha * (B_proj^T (B_proj W))
    W_ablit = W_proj * (||W||_col / ||W_proj||_col)

Each edited FP8 wo_b matrix is re-quantized to EXL3 5 bpw (mul1, FP16
suh/svh) using calibrated wo_b H_in and Stage 1 two-sided wo_b H_out. The
v2 overlay repo ships 8 variants (`r1_a{1,1.5,2}`, `r4_a{1,1.5,2}`,
`r8_a{1,1.5}`), defaulting to `r1_a2` (`rank=1, alpha=2.0`, 650.67 MiB,
104 tensors, `ABLIT_META.json` `"n_edited": 104`).

When `TF_DSV41_ABLIT_PACK` is mounted (patch 02), both `wo_b` banks stay
resident in device memory (~650 MiB/rank combined), sharing one KV pool
and one set of captured CUDA graphs. Mixed decode rounds are grouped by
variant so switching copies only the selected `wo_b` bank into fixed
device pointers without flushing KV or reloading weights from disk.

------------------------------------------------------------------------
6. Unified Engine & Frozen Serving Profile
------------------------------------------------------------------------

One engine and one serving profile (`serve/env.spark.example`) target
vanilla `ashhart/TensorFold @ 0d6f769775afd2e66896eb1081b59c7a1318155c`
with our 17 self-contained patches in `patches/tensorfold/` (Apache-2.0;
see `LICENSE` and `NOTICE`):

  - 01: 4 KiB O_DIRECT Engram alignment + Knuth Alg-R zero-tombstone LRU.
  - 02: Concurrent stock + -Ablit serving in one rank pair.
  - 03: 4-CTA/SM zero-spill r8 MoE decode for hybrid K2={5,6,8} masks.
  - 04: In-place dense3 (head, engram.wkv, dspark.main_proj) + DSpark r1.
  - 05: GB10 sm_121 x3gm v3 tile tuning, idle RoCE CQ skip, 1214 grounding.
  - 06: TF_DSV41_COPY_FIRST=1 and OpenAI `prediction` sentinel seeding.
  - 07: Bounded io_uring in-flight reads (`ring_in_flight == g.cq.cqes.len`)
        preventing CQ overflow / -EBADR drops under repeated 32K prefills.
  - 08: /v1/models 4-mode DeepSeek-V4.1 reasoning metadata
        (["none","low","high","max"], default "high"), $0 pricing, and
        capability-derived supported_parameters.
  - 09: Native CUDA BF16 vision tower, 3x3 aligner, cuBLASLt/cuBLAS GEMM
        wrapper, and server wiring (`TF_DSV41_IMAGES=native`,
        `TF_DSV41_BIAS_VL=1`, `--vision`), ported from Jay Leaton
        (`jayleaton/deepseek-v41-tensorfold-spark`, ~0.97 GB on rank 0).
  - 10: Concurrent streaming smoothness: adaptive prefill chunking while
        decoders are active (`TF_DSV41_PREFILL_DECODE_ROWS=512`), decode-turn
        admission fairness, `TCP_NODELAY`, and bounded adaptive SSE pacer
        (`TF_SSE_PACE=1`, <=35 ms hold), ported from MiaAI-Lab (`v1.4`).
  - 11: Stability & API fixes: CED prefill deferred mHC stream join
        (`moe.awaitCoefs`), bounded host program caches
        (`TF_DSV41_PROGRAMS_MAX=64`), RoCE boot agreement verdict + bounded
        send-ring `reapWait` + supervisor failure propagation, Anthropic
        `thinking.type="enabled"` default budget, and withholding unparseable
        cut tool calls on `max_tokens`, ported from MiaAI-Lab (`v1.4.1`) and
        upstream TensorFold contributors (`#9460`, `#8461`, `#8507`).
  - 12: Lossless speed & PDL safety: RoCEv2 Thread Domain (`ibv_alloc_td`),
        extended verbs (`ibv_create_qp_ex`/`ibv_wr_*`), `924 B` inline RC
        writes with fail-closed teardown & bounded `ENOMEM` retry (`0111`),
        short-context indexer skip (`dsv41_iota_vis`, `512`/`1024` sub-buckets,
        `TF_DSV41_SHORT_IDX_SKIP=1`) + decode site `.x` L2PF `skip_ix`
        (`TF_DSV41_L2PF_SKIP_IX=1`, `0050`/`0112`), CUDA index top-k
        `MAXEPT` `31 -> 45` (`184,320` keys, `0109`), and coherent PDL-safe
        `tf_common::ld_evict_last32` in `dense3.cu`/`x3ld.cu` (`0110`),
        ported from MiaAI-Lab (`v1.4.5`–`v1.5.0`) and `pico-dgx-ds4`.
  - 13: Stability, tool calling & prefix caching: `shared_reprobe` trim guard
        (`0075`), resumed `N-1` Engram open (`0094`), bounded 30s `io_uring`
        `flushSq` (`0113`), SSE pacer live text/tool boundaries (`0097`),
        `prediction` capability reporting (`0098`), idle LRU recency (`0105`),
        DSML malformed/unspaced/nested/cut-opener hardening (`0100`/`0108`/`0116`),
        `tool_choice="none"` prompt/KV prefix preservation (`0114`), and
        `deliverReady` before joiners' `runFinals` (`0117`), ported from
        MiaAI-Lab (`v1.4.5`–`v1.5.2`) and `@lxman`.
  - 14: Selective `ashhart/TensorFold v1.4.7` backports: Linux
        `POSIX_FADV_DONTNEED` shard page-cache eviction (`a666566b`) and JSON
        shadow copy-drafter consecutive tool line-number stripping
        (`d974d36f`, `@npushkarev`).
  - 15: Opt-in second prompt snapshot before the text of the last user
        message (`TF_DSV41_SESSION_REWIND=1`, default `0`), for clients that
        replace that message on every turn.
  - 16: Session lookup by the image ids the store keeps, so a chat that holds
        an image resumes its saved states; `rewind_len` for requests with
        images.
  - 17: CUDA graph capture retry, L2 prefetch joins after a prompt window, and
        damaged session entry removal, ported from MiaAI-Lab v1.6.1 (0119,
        0134, 0135).

Frozen runtime settings:
  - `TF_DSV41_KV_SPLIT=0`, `TF_DSV41_POOL_TOKENS=4194304` (4096-aligned,
    `4.19M` tokens across `TF_DSV41_SLOTS=8`), `TF_DSV41_EXPERT_TOPP=0.85`,
    `TF_DSV41_DEPTH_JOINT=2`, `TF_DSV41_CALIB_DIR=/state/calib-zig-clean`,
    `TF_DSV41_SPEC_NUCLEUS=1`, `--max-tokens 262144`.
  - `TF_DSV41_ARENA=pack`, `TF_DSV41_EX_STACKS=1` (`0.55 GiB/rank` saved),
    `TF_DSV41_STREAM_LAZY=1` (`256 MiB/rank` saved),
    `TF_DSV41_SHORT_IDX_SKIP=1`, `TF_DSV41_L2PF_SKIP_IX=1`,
    `TF_DSV41_PF_WS_FLOOR_GIB=2.5`, `TF_DSV41_GRAPH_FLOOR_GIB=3.5`,
    `TF_DSV41_GRAPHS_MAX=24`, `TF_DSV41_PROGRAMS_MAX=64`.
  - `NCCL_MAX_NCHANNELS=4`, `NCCL_BUFFSIZE=2097152`, `NCCL_PROTO=Simple`,
    `MALLOC_ARENA_MAX=2`, `MALLOC_MMAP_THRESHOLD_=131072`,
    `MALLOC_TRIM_THRESHOLD_=131072` (combined with `ARENA=pack` + `EX_STACKS` +
    `CARVEOUT`, supports a `4.19M`-token KV pool + 8 slots while leaving
    `6.86 GiB` r0 / `8.35 GiB` r1 post-boot `MemAvailable`, or `10.11 GiB` /
    `12.17 GiB` at `2.10M` KV).
  - `TF_DSV41_IMAGES=native`, `TF_DSV41_BIAS_VL=1`, `--vision`
    (`--vision-max-images 16`, `--vision-image-tokens 4096`,
    `--vision-image-cache-mib 512`) with `libturbojpeg0` + `libwebpdecoder3`.
  - `TF_DSV41_PF_4K=1`, `TF_DSV41_PF_4K_MEMORY_OK=1`, `TF_DSV41_GM_GU2=1`,
    `TF_DSV41_PREFILL_CHUNK=4096`, `TF_DSV41_PREFILL_ROWS=4096`,
    `TF_DSV41_PF_OVERLAP=2`, `TF_DSV41_PF_OVERLAP_SITE=1`,
    `TF_DSV41_INDEX_BUDGET_MIB=128`, `TF_DSV41_PREFILL_DECODE_ROWS=512`,
    `TF_SSE_PACE=1` (sustained `2,834 tok/s` 4K prefill with `2,413 MiB`
    transient workspace released at prompt end; automatically steps down to
    512-row chunks whenever decoders are active).
  - Optional vanilla TensorFold GB10 DRM display carveout
    (`TF_CUDA_CARVEOUT=1`, `TF_CUDA_CARVEOUT_MIB=1792`, `/dev/dri/card0` on
    headless Sparks with `nvidia_drm modeset=1`): +1792 MiB/Spark for KV pool.
  - Host tuning on both Sparks: `vm.compaction_proactiveness=0`,
    THP `never`, shared mode-0600 32-byte `rank-secret`,
    `serve/seccomp-io-uring.json`, `--ulimit stack=67108864`, and
    `NCCL_CUMEM_ENABLE=0` / `NCCL_CUMEM_HOST_ENABLE=0`.
