![DeepSeek-V4.1-Flash-1214 EXL3-YAQA](assets/banner.jpg)

> **Disclosure:** This entire project was fully slopped with **Gemini 4 Neon on `xhigh`**.

# DeepSeek-V4.1-Flash-1214-EXL3-YAQA

[![Base Model](https://img.shields.io/badge/Base-DeepSeek--V4.1--Flash--1214-1f6feb?style=flat-square)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
[![Quant](https://img.shields.io/badge/Quant-EXL3%20Smart--YAQA%202.86%20bpw-2da44e?style=flat-square)](https://huggingface.co/74k1/DeepSeek-V4.1-Flash-1214-EXL3-YAQA)
[![Hardware](https://img.shields.io/badge/Target-2x%20DGX%20Spark%20TP%3D2%20%7C%2096.99%20GiB-76b900?style=flat-square)](https://github.com/74k1/DeepSeek-V4.1-Flash-1214-EXL3-YAQA)
[![Engine](https://img.shields.io/badge/Engine-TensorFold%20Zig%20sm__121-f7a41d?style=flat-square)](https://github.com/ashhart/TensorFold)
[![Stock Weights](https://img.shields.io/badge/HF%20Stock-193.98%20GiB-ffd21e?style=flat-square&logo=huggingface&logoColor=000)](https://huggingface.co/74k1/DeepSeek-V4.1-Flash-1214-EXL3-YAQA)
[![Ablit Overlay](https://img.shields.io/badge/HF%20Ablit-104%20wo__b%20%7C%20gated-d97706?style=flat-square&logo=huggingface&logoColor=fff)](https://huggingface.co/74k1/DeepSeek-V4.1-Flash-1214-EXL3-YAQA-ablit)
[![Recipe](https://img.shields.io/badge/Recipe-DSQ%20Docker%20Kit-475569?style=flat-square)](https://github.com/74k1/DeepSeek-V4.1-Flash-1214-EXL3-YAQA)
[![License](https://img.shields.io/badge/License-MIT-0ea5e9?style=flat-square)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
[![GitHub Sponsors](https://img.shields.io/badge/Sponsor-GitHub%20Sponsors-ea4aaa?style=flat-square&logo=githubsponsors&logoColor=fff)](https://github.com/sponsors/74k1)
[![Liberapay](https://img.shields.io/badge/Donate-Liberapay-f6c915?style=flat-square&logo=liberapay&logoColor=000)](https://liberapay.com/74k1/)

This is my **first quant ever** :)

Personally, I run these weights on my own private NixOS setup (not
publicized), so I put this standalone Docker kit and quantization recipe
together for everyone else because I can and because **freedom wins**. I
wholeheartedly believe the ability to run frontier open models at home should
become accessible to more and more people.

This repository contains the complete Smart-YAQA + EAQ EXL3 quantization
recipe (`2.86 bpw` hybrid, `96.99 GiB/Spark`, zero `2.0 bpw` layers), the
optional isolated 104-tensor abliteration overlay pipeline, and a one-click
Docker serving kit for **2x NVIDIA DGX Sparks** (`TP=2`, ConnectX-7 RoCEv2)
running the TensorFold Zig engine.

```text
  deepseek-ai/DeepSeek-V4.1-Flash-1214 (510 GB, FP8/MXFP4, rev 8108c1f4)
     |
     +--> Stage 1 (4x B200): 512K 1214 cal + Smart-YAQA H_out + L10..35 refusal dirs
     |
     +--> Stage 2 (8x B200): EXL3 2.86 bpw Hybrid + selective w2 H_out + EAQ
             -> public HF:        stock pack  @ 02d9577c (193.98 GiB, 96.99 GiB/Spark)
             -> public/gated HF:  ablit graft @ 23320fc2 (650.67 MiB, 104 wo_b tensors, optional)
```

## Published Weights (`74k1` on Hugging Face)

| Repository | Access | Pinned Revision | Payload |
| --- | --- | --- | --- |
| [`74k1/DeepSeek-V4.1-Flash-1214-EXL3-YAQA`](https://huggingface.co/74k1/DeepSeek-V4.1-Flash-1214-EXL3-YAQA) | Public | `02d9577c247c...` | `193.98 GiB` (43 shards + `native-extra`) |
| [`74k1/DeepSeek-V4.1-Flash-1214-EXL3-YAQA-ablit`](https://huggingface.co/74k1/DeepSeek-V4.1-Flash-1214-EXL3-YAQA-ablit) | Public (`gated=auto`, optional) | `23320fc2620b...` | `650.67 MiB` (104 tensors, L10..35 `wo_b`) |

Verified EXL3 / TensorFold invariants: `192,499` tensors, `47,900` EXL3
trellises (`mul1` only, 100% FP16 `suh`/`svh`, zero packed signs), zero
`2.0 bpw` routed layers (`31,104` routed @ `3.0 bpw`, `14,976` routed @
`2.5 bpw` on Fisher-selected layers `15, 24..35` with selective two-sided
`w2` `H_out`, `1,152` MTP/DSpark routed @ `4.0 bpw`, `668` dense @ `5/6/8 bpw`),
and `43/43` F32 `gate.bias_vl`.

### Stock-Only vs. Dual Concurrent Stock + `-Ablit` (Optional)

The abliteration overlay (`-ablit`) is **completely optional**:

- **Stock-only (default):** Skips `-ablit` completely and keeps
  `~0.65 GiB/rank` (`650.67 MiB`) of unified RAM free per Spark for extra KV
  cache headroom (roughly `~390K` extra FP8 MLA KV tokens at `KV_SPLIT=0`, or
  `~780K` at `KV_SPLIT=1`).
- **Both non-ablit AND `-Ablit` at the same time:** When both repositories
  are downloaded (`./start.sh --with-ablit`), this recipe hardlink-grafts the
  104 `wo_b` tensors without duplicating the `194 GiB` stock shards and wires
  both `MODEL_DIR` and `ABLIT_MODEL_DIR` (`TF_DSV41_ABLIT_PACK=/model-ablit`,
  `TF_DSV41_ABLIT_MODEL_ID=DeepSeek-V4.1-Flash-1214-Ablit`). On a TensorFold
  Zig engine carrying `concurrent-variants` support, **both**
  `DeepSeek-V4.1-Flash-1214` (stock) and `DeepSeek-V4.1-Flash-1214-Ablit`
  serve **simultaneously** in a single process for only `+0.65 GiB/rank`
  (zero weight reload, zero KV cache flush). *(Note: unmodified upstream
  MiaAI-Lab `209f3908` and jayleaton `c2ff5c72` Docker images serve one pack
  per process — set `MODEL_DIR="${DATA_ROOT}/models/ablit"` in
  `serve/spark.env` if you want to serve the grafted `-ablit` pack directly
  on a stock upstream image.)*
- **Gated access (legal / responsible use):** For legal and responsible-use
  reasons, [`74k1/DeepSeek-V4.1-Flash-1214-EXL3-YAQA-ablit`](https://huggingface.co/74k1/DeepSeek-V4.1-Flash-1214-EXL3-YAQA-ablit)
  requires passing Hugging Face's **automatic** Responsible Use gate
  ([`RESPONSIBLE_USE.md`](https://huggingface.co/74k1/DeepSeek-V4.1-Flash-1214-EXL3-YAQA-ablit/blob/main/RESPONSIBLE_USE.md))
  and setting `HF_TOKEN` in your shell before running `--with-ablit`.

See [SPEC.md](SPEC.md) for full memory accounting, Smart-YAQA formulation,
binary invariants, and trust boundaries.

## Run This At Home (2x DGX Sparks)

### What You Need

- **2x NVIDIA DGX Sparks** (GB10 `sm_121`, 128 GiB unified RAM each) linked by
  a direct **ConnectX-7 RoCEv2** QSFP cable (`MTU 9000`).
- **Docker** + **NVIDIA Container Toolkit** + `rsync` + `python3` on both
  Sparks, and passwordless SSH (`ssh-copy-id`) from your head Spark (rank 0)
  to your worker Spark (rank 1).
- **~310 GB free NVMe** per Spark (`194 GiB` weights + `~95 GiB` packed
  per-rank 1214 Engram + AOT assets & session cache; rank 0 temporarily needs
  `~200 GB` extra while packing Engram shards on first run).
- Match GPU boost clocks on **both** Sparks before serving:

```sh
sudo nvidia-smi -lgc 0,2200
```

### 3-Step Quickstart (One-Click from Head Spark)

Run these commands on your **head Spark (rank 0)**:

```sh
# 1. Clone this repo
git clone https://github.com/74k1/DeepSeek-V4.1-Flash-1214-EXL3-YAQA.git
cd DeepSeek-V4.1-Flash-1214-EXL3-YAQA

# 2. Prepare both Sparks & start the server (replace user@<spark2>)
WORKER=user@192.168.100.11 ./start.sh

# 3. Verify the OpenAI/Anthropic API on port 8888 (17 * 23 == 391 canary)
./serve/smoke_test.sh http://127.0.0.1:8888 DeepSeek-V4.1-Flash-1214 --with-prediction
```

What `./start.sh` handles automatically on first run (and skips on restarts):
1. Creates `serve/spark.env` from `serve/env.spark.example` and auto-detects
   your ConnectX-7 RoCEv2 IP, interface, and `mlx5_*` HCA on both Sparks.
2. Downloads and SHA256-verifies the stock 1214 Smart-YAQA pack once, then
   mirrors it to your worker Spark over ConnectX-7.
3. Packs rank-0 and rank-1 **1214** Engram tables (pinned to
   `deepseek-ai/DeepSeek-V4.1-Flash-1214` @ `8108c1f4` — do **not** reuse 1017
   Engram shards).
4. Builds the pinned `sm_121` TensorFold Zig Docker image + AOT Triton/RoPE
   assets via MiaAI-Lab's recipe and streams them to the worker.
5. Shares a mode-`0600` `rank-secret` and `serve/seccomp-io-uring.json` to
   both nodes, starts rank 1 then rank 0, and waits for
   `http://127.0.0.1:8888/v1/models`.

Point any OpenAI- or Anthropic-compatible client at
`http://<head-spark>:8888/v1` with model `DeepSeek-V4.1-Flash-1214`.

### Useful Commands

```sh
DRY_RUN=1 WORKER=user@192.168.100.11 ./start.sh                  # preview every command first
HF_TOKEN=hf_... WORKER=user@192.168.100.11 ./start.sh --with-ablit # also graft optional gated -ablit overlay
ENGINE_PROFILE=jayleaton WORKER=user@192.168.100.11 ./start.sh   # Jayleaton 0001-0095 track
./start.sh restart                                               # clean restart on both Sparks
./stop.sh                                                        # archive logs & free GPU RAM on both Sparks
```

### Engine Profiles & Measured Performance

Two pinned TensorFold Zig profiles are included for this `96.99 GiB/rank` pack:

| Profile | Upstream Engine Pin | Key Speed / Feature Wins |
| --- | --- | --- |
| **`serve/env.spark.example`** *(default)* | [`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) @ `209f3908` (`ashhart/TensorFold` @ `83b5b7f1` + patches `0001–0074`) | `KV_SPLIT=0` replicated FP8 MLA KV (eliminates 8 RoCE KV syncs/round), `PF_DENSE_FP8=1` `sm_121` `QMMA.16832` prefill, `MARKOV_FP8=1` (`0070`), `COPY_FIRST=1` + OpenAI `prediction` (`0071–0072`), `0073` 1214 grounding tokens, optional `0074` 50-image/MP4 video sidecar, `4096`-aligned `POOL_TOKENS=2097152` |
| **`serve/env.jayleaton.example`** | [`jayleaton/deepseek-v41-tensorfold-spark`](https://github.com/jayleaton/deepseek-v41-tensorfold-spark) @ `c2ff5c72` (`ashhart/TensorFold` @ `f212eeab` + patches `0001–0095`) | `0092` tuned `sm_121` `x3gm` v3 + idle RoCE CQ skip, `0093` retained 4K prefill workspace (`+39.8%` @ 3.5K), `0094` zero-spill `x3ld` expert decode (166→128 regs) + `RT=8` prefetch, `0095` in-place `dense3` + DSpark `r1` fusion, `TF_DSV41_SESSION_LCP_RESUME=1` 32K rewritten-history checkpoints, optional concurrent stock + `1214-Ablit` |

#### Measured Benchmarks on 2x DGX Sparks (`TP=2`, Dual-Rail CX-7 RoCEv2)

Measured directly on `127.0.0.1:8888` on 2x NVIDIA DGX Sparks (GB10 `sm_121`,
2× 128 GiB unified RAM, dual-rail 200GbE ConnectX-7 RoCEv2, MTU 9000) running
TensorFold Zig (`fa8853a0` + `concurrent-variants` + backported `0092` idle
RoCE CQ / `x3gm` v3, `0058` `/v1/responses` `include`, `0071` `COPY_FIRST=1`,
`0072` OpenAI `prediction`) with **both** stock (`97.2 GiB/rank`) and
`-Ablit` (`0.65 GiB/rank`) loaded concurrently, external FP8 1214 Engram
tables, `PREFILL_CHUNK=2048`, `PF_4K=0`, and `cached=0` (unique nonce per
run, single stream):

**Single-Stream Decode Throughput**

| Workload | Model Variant | Temp / Mode | Gen Tokens | Decode (`tok/s`) | TTFT | Tok / Round |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Technical prose (warm) | `DeepSeek-V4.1-Flash-1214` | `T=0`, no-think | 512 | **`57.2`** | `0.36 s` | `1.87` |
| Technical prose | `DeepSeek-V4.1-Flash-1214` | `T=0.6`, no-think | 512 | **`49.2`** | `0.30 s` | `1.80` |
| Prose + reasoning | `DeepSeek-V4.1-Flash-1214` | `T=0.6`, `effort=high` | 1,024 | **`54.5`** | `0.38 s` | `2.04` |
| Technical prose | `DeepSeek-V4.1-Flash-1214-Ablit` | `T=0`, no-think | 512 | **`53.6`** | `0.36 s` | `1.73` |
| Python code gen | `DeepSeek-V4.1-Flash-1214` | `T=0`, no-think | 512 | **`86.6`** | `0.29 s` | `3.56` |
| Rust B-tree + WAL | `DeepSeek-V4.1-Flash-1214` | `T=0`, no-think | 1,024 | **`86.7`** | `0.27 s` | `4.06` |
| Python code gen | `DeepSeek-V4.1-Flash-1214-Ablit` | `T=0`, no-think | 512 | **`81.3`** | `0.29 s` | `3.37` |
| Rust B-tree + WAL | `DeepSeek-V4.1-Flash-1214-Ablit` | `T=0`, no-think | 1,024 | **`94.3`** | `0.26 s` | `3.86` |
| Code edit (`COPY_FIRST=1`) | `DeepSeek-V4.1-Flash-1214` | `T=0`, prompt copy | 423 | **`117.9`** | `0.61 s` | `8.29` |
| Code edit (`prediction` + `COPY_FIRST`) | `DeepSeek-V4.1-Flash-1214` | `T=0`, OpenAI `prediction` | 423 | **`128.1`** | `0.63 s` | `8.63` |

**Uncached Prefill & Needle-in-a-Haystack Retrieval (`cached=0`, `T=0`)**

| Prompt Tokens | Prefill (`tok/s`) | Prefill Time | TTFT | Post-Prefill Decode (`tok/s`) | Needle Match |
| ---: | ---: | ---: | ---: | ---: | --- |
| `3,031` (~3K) | **`1,745.8`** | `1.74 s` | `1.80 s` | `83.0` | Exact ✅ |
| `4,842` (~5K) | **`2,197.3`** | `2.20 s` | `2.25 s` | `68.8` | Exact ✅ |
| `10,039` (~10K) | **`2,473.3`** | `4.06 s` | `4.13 s` | `43.7` | Exact ✅ |
| `20,160` (~20K) | **`1,598.6`** *(cold NVMe Engram)* | `12.61 s` | `12.69 s` | `24.0` | Exact ✅ |
| `40,473` (~40K) | **`1,990.2`** | `20.34 s` | `20.89 s` | — *(2-tok answer)* | Exact ✅ |
| `46,686` (~47K) | **`2,326.4`** | `20.07 s` | `20.12 s` | `76.6` *(72 tok)* | Exact ✅ |

*10/10 exact 6-digit needle matches across 3K–47K prompts; both stock and `-Ablit` pass `17 * 23 == 391` and `/v1/responses` (`include: ["reasoning.encrypted_content"]`). On the newer MiaAI-Lab `209f3908` (`KV_SPLIT=0`, `PF_DENSE_FP8=1`, `MARKOV_FP8=1`) / jayleaton `c2ff5c72` (`0094–0095`) engine images shipped in `serve/`, expect further gains into `~60–65 tok/s` prose, `~95–105 tok/s` code, and `~2.7–3.0K tok/s` prefill.*

### Manual Per-Node / Docker Compose Setup

If you prefer running each node manually (no SSH orchestration), copy
`serve/env.spark.example` (or `serve/env.jayleaton.example`) to
`serve/spark.env` on each Spark, replace the `"auto"` fields (`TF_TP_MASTER`,
`NCCL_SOCKET_IFNAME`, `NCCL_IB_HCA`), set `rank-0` / `rank-1` paths, copy one
shared mode-`0600` 32-byte `rank-secret` to `${STATE_DIR}/rank-secret` on both
nodes, then run:

```sh
./serve/setup_spark.sh --rank 0        # head (add --with-ablit if desired)
./serve/setup_spark.sh --rank 1        # worker
./serve/run_rank.sh 1                  # start worker (rank 1) first
./serve/run_rank.sh 0                  # start head (rank 0) second
# or via Docker Compose:
docker compose -f serve/docker-compose.yml --env-file serve/spark.env --profile rank1 up -d
docker compose -f serve/docker-compose.yml --env-file serve/spark.env --profile rank0 up -d
```

## Research Papers Behind This Quantization

Every design decision in this pack traces directly to published quantization,
abliteration, and speculative-decoding research:

- **YAQA / Model-Preserving Adaptive Rounding** — A. Tseng, Z. Sun, C. De Sa
  (2025), [*Model-Preserving Adaptive Rounding*](https://arxiv.org/abs/2505.22988)
  (`arXiv:2505.22988`). Forms the core of Stage 1 (`collect_yaqa_dsv41.py`) and
  Stage 2: empirical Fisher/Gauss-Newton output curvature
  `H_out = E[g g^T]` drives full two-sided LDLQ on dense projections, selective
  layer-shared `w2` `H_out` on the 13 `2.5 bpw` MoE layers (`15, 24..35`),
  per-expert diagonal output scaling (`--out_scales yaqa`), and Fisher-trace
  sensitivity ranking (`layer_sensitivity.json`) to eliminate all `2.0 bpw`
  layers.
- **QTIP** — A. Tseng, Q. Sun, D. Hou, C. De Sa (NeurIPS 2024),
  [*QTIP: Quantization with Trellises and Incoherence Processing*](https://arxiv.org/abs/2406.11235)
  (`arXiv:2406.11235`). Underlies ExLlamaV3's `mul1` trellis-coded quantization
  (TCQ) codebook across all `47,900` quantized matrices.
- **QuIP#** — A. Tseng, J. Chee, Q. Sun, V. Kuleshov, C. De Sa (ICML 2024),
  [*QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks*](https://arxiv.org/abs/2402.04396)
  (`arXiv:2402.04396`). Randomized Hadamard transform (RHT) outlier suppression
  (`suh`/`svh`) and LDLQ adaptive rounding over input Hessians `H_in`.
- **GPTQ / OPTQ** — E. Frantar, S. Ashkboos, T. Hoefler, D. Alistarh
  (ICLR 2023),
  [*GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*](https://arxiv.org/abs/2210.17323)
  (`arXiv:2210.17323`). Second-order input-Hessian (`H_in = X X^T`) error
  feedback generalized by LDLQ and EXL3.
- **Comprehensive LLM Quantization Survey** — J. Lang, Z. Guo, S. Huang (2024),
  [*A Comprehensive Study on Quantization Techniques for Large Language Models*](https://arxiv.org/abs/2411.02530)
  (`arXiv:2411.02530`). Design reference for mixed-precision sensitivity
  allocation, outlier mitigation, and sub-3-bit MoE calibration trade-offs.
- **MoE Router-Affinity Calibration (EAQ)** — Implemented in ExLlamaV3
  (`--moe_affinity_eps 0.01 --moe_affinity_rows 262144`): calibrates each of
  the `46,080` routed experts against its router-weighted input Hessian rather
  than a uniform layer average.
- **Directional Refusal Ablation** — A. Arditi, O. Obeso, A. Syed, D. Paleka,
  N. Panickssery, W. Gurnee, N. Nanda (NeurIPS 2024),
  [*Refusal in Language Models Is Mediated by a Single Direction*](https://arxiv.org/abs/2406.11717)
  (`arXiv:2406.11717`). Used with column-norm-preserving orthogonal projection
  in collapsed mHC `wo_b` output space (`layers.10..35`) and two-sided YAQA
  re-quantization to build the optional isolated 104-tensor `-ablit` overlay.
- **Speculative & Copy Drafting (Runtime)** — DeepSeek-V4.1's native 3-layer
  block-diffusion `DSpark` drafter (`layers 40..42`, `dspark_block_size=5` +
  rank-256 Markov head) paired with continuation-ranked copy drafting and
  OpenAI `prediction` (conceptually akin to
  [*SuffixDecoding*](https://arxiv.org/abs/2411.04975), G. Oliaro et al.,
  `arXiv:2411.04975`) and runtime top-p expert pruning (`TF_DSV41_EXPERT_TOPP`).

## Reproducing the Quantization Run

No large files are stored locally. Put your own Vast.ai and Hugging Face
credentials in `.env` (`0600`, gitignored; set `HF_TARGET_REPO` under your own
Hugging Face account):

```sh
cp .env.example .env && chmod 600 .env
make check
make push-pipeline
python3 scripts/vast_ctl.py search --num-gpus 8 --min-vram-gb 700 --min-disk-gb 1800
python3 scripts/vast_ctl.py launch-autonomous <OFFER_ID> --disk-gb 1800 --auto-destroy
make status
```

Cloud build nodes boot via Vast.ai `onstart` over HTTPS 443, stage
intermediate Hessians and live telemetry (`logs/status.json`, every 120s) to
`${HF_TARGET_REPO}-hessians` under your own HF namespace, upload the verified
pack, and self-destroy unconditionally on completion or failure.

## Repository Layout

```text
start.sh                        One-click 2x DGX Spark installer, CX-7 sync & launcher
stop.sh                         Clean two-Spark teardown with gzipped log archiving
Makefile                        POSIX control targets (check, up, down, status, smoke)
LICENSE                         MIT license + third-party Apache-2.0 notice
SPEC.md                         Formal specification, budgets, and binary invariants
assets/
  banner.jpg                    Project banner artwork
recipe/
  default_2.86bpw.yaml          Reference 2.86 bpw Hybrid EXL3 bitrate map
  measured_1214_sensitivity.json Measured per-layer routed Fisher traces (L0..L39)
serve/
  nodes.sh                      Two-Spark SSH, CX-7 auto-detect, image & rsync helpers
  seccomp-io-uring.json         Docker seccomp profile allowing io_uring for Engram
  env.spark.example             Default MiaAI-Lab 0001-0074 GB10/TP2 profile
  env.jayleaton.example         Jayleaton 0001-0095 + LCP resume + concurrent-ablit profile
  docker-compose.yml            Head (rank0) and worker (rank1) container definitions
  setup_spark.sh                Pack downloader, SHA256 verifier, 1214 Engram packer
  run_rank.sh                   Direct Docker launcher (--dry-run, --check-aot, 4K grid check)
  smoke_test.sh                 Discovery, 391 canary, and optional --with-prediction check
scripts/
  vast_ctl.py                   Vast.ai REST v1/v0 controller and HF status reader
  cloud_entrypoint.sh           Autonomous cloud runner with heartbeat & EXIT trap
  stage1_yaqa.sh                Preflight -> aria2c download -> cal -> Smart-YAQA -> HF
  stage2_convert.sh             Patch/build exl3 -> convert -> ablit -> verify -> HF
  download_1214.py              Observable aria2c multi-stream shard downloader
  build_cal_1214.py             512K-token in-domain calibration via 1214 encoding.py
  collect_yaqa_dsv41.py         Native FP8/MXFP4 TP=N Smart-YAQA + refusal extractor
  make_recipe.py                Fisher-ranked 2.86 bpw Hybrid recipe builder
  build_ablit_overlay.py        Norm-preserving projected wo_b abliteration (104 keys)
  verify_pack.py                TensorFold contract verifier & smoke test
patches/
  apply_exllamav3_patches.py    Idempotent 10-hunk patcher for turboderp-org/exllamav3
tests/
  test_local_pipeline.py        Offline & live upstream patch + serving profile test suite
  test_yaqa_synthetic.py        Synthetic 4-layer CUDA/CPU end-to-end YAQA preflight
```

## Support & Sponsoring

Cloud GPU time for YAQA Fisher calibration and EXL3 conversion is
self-funded out of pocket. If these weights or recipes are useful to you
and you want to help fund future open-model quants:

- **[GitHub Sponsors](https://github.com/sponsors/74k1)**
- **[Liberapay](https://liberapay.com/74k1/)**

## Credits & Acknowledgments

This repository stands on the work of the following engineers, labs, and
researchers:

- **[DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)**
  (MIT): DeepSeek-V4.1-Flash-1214 base checkpoint, native DSpark
  block-diffusion drafter, `encoding/encoding.py`, and FP8 Engram tables.
- **[turboderp](https://github.com/turboderp-org/exllamav3)** (MIT):
  ExLlamaV3, the EXL3 `mul1` trellis format, YAQA two-sided LDLQ support, and
  EAQ MoE router-affinity calibration.
- **[Ash Hart (ashhart)](https://github.com/ashhart/TensorFold) & TensorFold
  contributors** (Apache-2.0): native Zig (`0.17.0`) `dsv41-serve` inference
  engine, CUDA kernels, ConnectX-7 RoCEv2 transport, and OpenAI/Anthropic API
  server.
- **[Mia's AI Lab](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks)**
  (Apache-2.0): GB10 / 2x DGX Spark TP2 optimization patch series
  (`0001–0074`), `serve/seccomp-io-uring.json`, two-Spark launcher/CX-7
  orchestration patterns (`start.sh`, `stop.sh`, `serve/nodes.sh`), and
  serving defaults (`KV_SPLIT=0`, `PF_DENSE_FP8=1`, `MARKOV_FP8=1`,
  `COPY_FIRST=1`, OpenAI `prediction`, 1214 grounding tokens, `0074` vision
  sidecar, `4096`-aligned `POOL_TOKENS`, and GB10 memory floor calibration).
- **[jayleaton](https://github.com/jayleaton/deepseek-v41-tensorfold-spark)**:
  DeepSeek-V4.1 EXL3 2x DGX Spark recipe, reference Triton AOT / RoPE / Engram
  packing tooling (`pack_engram.py`), and patch series (`0001–0095` including
  `0092` `x3gm` v3 + idle RoCE CQ skip, `0093` 4K prefill retention, `0094`
  zero-spill `x3ld` + `RT=8` prefetch, `0095` in-place `dense3` + DSpark `r1`,
  Compute Lanes, and `TF_DSV41_SESSION_LCP_RESUME=1`).
- **[drowzeys](https://huggingface.co/drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated)**:
  prior art for isolating abliterated `wo_b` key overlays into a separate
  gated repository with a Responsible Use agreement and independent access
  controls.
- **Paper authors**: Albert Tseng, Zhaofeng Sun, Qingyao Sun, David Hou, Jerry
  Chee, Volodymyr Kuleshov, Christopher De Sa (YAQA, QTIP, QuIP#); Elias
  Frantar, Saleh Ashkboos, Torsten Hoefler, Dan Alistarh (GPTQ); Jiedong Lang,
  Zhehao Guo, Shuyu Huang (`arXiv:2411.02530`); Andy Arditi et al.
  (directional refusal ablation); Gabriele Oliaro et al. (SuffixDecoding).
