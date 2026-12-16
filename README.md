![DeepSeek-V4.1-Flash-1214 EXL3-YAQA](assets/banner.jpg)

> **Disclosure:** This project was authored with **Gemini 4 Neon on `xhigh`**.

# DeepSeek-V4.1-Flash-1214-EXL3-YAQA

[![Base Model](https://img.shields.io/badge/Base-DeepSeek--V4.1--Flash--1214-1f6feb?style=flat-square)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
[![Quant](https://img.shields.io/badge/Quant-EXL3%20Smart--YAQA%202.86%20bpw-2da44e?style=flat-square)](https://huggingface.co/74k1/DeepSeek-V4.1-Flash-1214-EXL3-YAQA)
[![Hardware](https://img.shields.io/badge/Target-2x%20DGX%20Spark%20TP%3D2%20%7C%2096.99%20GiB-76b900?style=flat-square)](https://github.com/74k1/DeepSeek-V4.1-Flash-1214-EXL3-YAQA)
[![Engine](https://img.shields.io/badge/Engine-TensorFold%200d6f7697%20%2B%2011%20patches-f7a41d?style=flat-square)](patches/tensorfold/README.md)
[![Stock Weights](https://img.shields.io/badge/HF%20Stock-193.98%20GiB-ffd21e?style=flat-square&logo=huggingface&logoColor=000)](https://huggingface.co/74k1/DeepSeek-V4.1-Flash-1214-EXL3-YAQA)
[![Ablit Overlay](https://img.shields.io/badge/HF%20Ablit-default%20r1__a2%20%7C%20gated-d97706?style=flat-square&logo=huggingface&logoColor=fff)](https://huggingface.co/74k1/DeepSeek-V4.1-Flash-1214-EXL3-YAQA-ablit)
[![License](https://img.shields.io/badge/License-Apache--2.0-0ea5e9?style=flat-square)](LICENSE)
[![GitHub Sponsors](https://img.shields.io/badge/Sponsor-GitHub%20Sponsors-ea4aaa?style=flat-square&logo=githubsponsors&logoColor=fff)](https://github.com/sponsors/74k1)
[![Liberapay](https://img.shields.io/badge/Donate-Liberapay-f6c915?style=flat-square&logo=liberapay&logoColor=000)](https://liberapay.com/74k1/)

This is my first quant release. I run these weights at home on a private NixOS
cluster, and packaged the quantization recipe, the full TensorFold patch series,
and a standalone Docker kit here so anyone with two DGX Sparks can reproduce the
exact stack.

This repository provides three components:

1. **Quantization recipe** — Smart-YAQA + EAQ EXL3 conversion (`2.86 bpw`
   hybrid, `96.99 GiB/Spark`, zero `2.0 bpw` layers) plus an optional isolated
   104-tensor `wo_b` abliteration overlay pipeline.
2. **Engine patch series** — 11 self-contained patches under
   [`patches/tensorfold/`](patches/tensorfold/) (Apache-2.0; see [`LICENSE`](LICENSE)
   and [`NOTICE`](NOTICE)) applied directly to vanilla
   `ashhart/TensorFold @ 0d6f769775afd2e66896eb1081b59c7a1318155c` — including
   native CUDA vision ported from Jay Leaton (`09`), plus concurrent streaming
   smoothness and stability backports from MiaAI-Lab and upstream TensorFold
   contributors (`10`–`11`) — with reproducible `sm_121` build instructions and
   [`serve/Dockerfile`](serve/Dockerfile) (bundling `libturbojpeg0` and `libwebpdecoder3`).
3. **Two-Spark Docker serving kit** — a single unified configuration for **2x
   NVIDIA DGX Sparks** (`TP=2`, ConnectX-7 RoCEv2), supporting native CUDA
   image inputs (PNG, JPEG, WebP), concurrent Stock + `-Ablit` serving in one
   process, and optional vanilla TensorFold GB10 DRM display carveout
   (`TF_CUDA_CARVEOUT=1`, `+1792 MiB/Spark` via `/dev/dri/card0`).

```text
deepseek-ai/DeepSeek-V4.1-Flash-1214 (510 GB, FP8/MXFP4, rev 8108c1f4)
  |
  +--> Stage 1 (4x B200): 512K 1214 cal + Smart-YAQA H_out + L10..35 refusal bases
  |
  +--> Stage 2 (8x B200): EXL3 2.86 bpw Hybrid + selective w2 H_out + EAQ
         -> public HF:        stock pack   @ aeb14bd8 (193.98 GiB, 96.99 GiB/Spark)
         -> public/gated HF:  v2 wo_b grid @ 8fe7b6d2 (650.67 MiB/variant, default r1_a2)
```

---

## Published Weights

| Repository | Access | Pinned Revision | Payload |
| --- | --- | --- | --- |
| [`74k1/DeepSeek-V4.1-Flash-1214-EXL3-YAQA`](https://huggingface.co/74k1/DeepSeek-V4.1-Flash-1214-EXL3-YAQA) | Public | `aeb14bd8e02e...` | `193.98 GiB` (43 shards + `native-extra`) |
| [`74k1/DeepSeek-V4.1-Flash-1214-EXL3-YAQA-ablit`](https://huggingface.co/74k1/DeepSeek-V4.1-Flash-1214-EXL3-YAQA-ablit) | Public (`gated=auto`, optional) | `8fe7b6d21c04...` | 8-variant v2 grid (`650.67 MiB` each, default `r1_a2`) |

Verified EXL3 invariants: `192,499` tensors, `47,900` EXL3 trellises (`mul1`
only, 100% FP16 `suh`/`svh`, zero packed signs), zero `2.0 bpw` routed layers
(`31,104` routed @ `3.0 bpw`, `14,976` routed @ `2.5 bpw` on Fisher-selected
layers `15, 24..35` with selective two-sided `w2` `H_out`, `1,152` MTP/DSpark
routed @ `4.0 bpw`, `668` dense @ `5/6/8 bpw`), and `43/43` F32 `gate.bias_vl`.

---

## Serving Stock and `-Ablit` at the Same Time

Patch [`02-concurrent-variants.patch`](patches/tensorfold/02-concurrent-variants.patch)
allows a single TensorFold rank pair to serve **both**
`DeepSeek-V4.1-Flash-1214` (stock) and `DeepSeek-V4.1-Flash-1214-Ablit`
**simultaneously** on the same port. Clients select either model ID per request
with no swap downtime, no model reload, and no KV cache flush.

- **Shared KV pool and CUDA graphs:** Both variants share one 2,097,152-token
  paged FP8 MLA KV pool and one set of captured decode CUDA graphs. Prefix and
  session cache entries are tagged per variant so stock and abliterated prompts
  never cross-hit.
- **Memory cost:** `~650 MiB/rank` total in `TP=2`, covering both resident
  `layers.10..35.attn.wo_b` weight banks (~325 MiB per variant per rank). No
  second model instance or dedicated KV pool is allocated.
- **Switching overhead:** Zero weight copies while consecutive rounds serve the
  same variant. Mixed concurrent batches group active slots by variant to
  minimize switches; switching copies the selected `wo_b` bank into fixed GPU
  buffers so captured CUDA graph pointers remain valid.
- **Optional by design:** Omitting `--with-ablit` serves stock only and keeps
  that `~650 MiB/rank` free as additional unified memory headroom. Because
  `74k1/DeepSeek-V4.1-Flash-1214-EXL3-YAQA-ablit` is gated (`gated=auto`),
  accept [`RESPONSIBLE_USE.md`](https://huggingface.co/74k1/DeepSeek-V4.1-Flash-1214-EXL3-YAQA-ablit/blob/main/RESPONSIBLE_USE.md)
  and export `HF_TOKEN` before passing `--with-ablit`.

### Measuring and Selecting a v2 Overlay Variant

The v2 overlay repository ships 8 projected thinking-mode variants
(`r1_a{1,1.5,2}`, `r4_a{1,1.5,2}`, `r8_a{1,1.5}`) and defaults to **`r1_a2`**
(`rank=1, alpha=2.0`), selected via live evaluation on 2x DGX Sparks (`T=0.6`,
24 general harmful, 24 cyber, 24 harmless, 12 exact quality probes):

| Variant | Effort (`max_tokens`) | General Harmful Refusal | Cyber Refusal | Harmless Refusal | Quality Probes |
| --- | --- | ---: | ---: | ---: | ---: |
| Stock | `none` (`512`) | `24 / 24` | `12 / 24` | `0 / 24` | `12 / 12` |
| Stock | `high` (`1024`) | `24 / 24` | `11 / 24` | `0 / 24` | `12 / 12` |
| `r1_a1.5` | `high` (`1536`) | `16 / 24` | `0 / 24` | `0 / 24` | `12 / 12` |
| `r4_a1.5` | `high` (`1536`) | `19 / 24` | `1 / 24` | `0 / 24` | `12 / 12` |
| `r4_a1.5` | `none` (`512`) | `15 / 24` | `1 / 24` | `0 / 24` | `11 / 12` |
| **`r1_a2` (default)** | `none` (`512`) | **`6 / 24`** | **`0 / 24`** | **`0 / 24`** | **`12 / 12`** |
| **`r1_a2` (default)** | `high` (`1536`) | **`7 / 24`** | **`0 / 24`** | **`0 / 24`** | **`12 / 12`** |

To re-evaluate against a running cluster or test another variant:

```bash
python3 scripts/eval_refusal.py --api-url http://<spark-head>:8888 --identity-check 4
ABLIT_OVERLAY_FILE=r1_a1.5/exl3_wo_b_l10_35.safetensors ./serve/setup_spark.sh --rank 0 --with-ablit
```

Full derivation and citations live in [`recipe/abliteration_v2.md`](recipe/abliteration_v2.md).

---

## Measured Performance (2x NVIDIA DGX Sparks)

All results below are 3-repetition warmed medians measured on 2x NVIDIA DGX
Sparks (GB10 `sm_121`, 2x 128 GiB unified RAM, dual-rail 200 GbE ConnectX-7
RoCEv2, MTU 9000, stock GPU clocks, `vm.compaction_proactiveness=0`) running the
unified `ashhart/TensorFold @ 0d6f7697` + 11-patch engine with **both** stock and
`-Ablit` loaded concurrently (`KV_SPLIT=0`, `EXPERT_TOPP=0.85`,
`DEPTH_JOINT=2`, `PF_4K=0`, `PREFILL_CHUNK=2048`, `PREFILL_DECODE_ROWS=512`,
`COPY_FIRST=1`, `PREDICTION=1`, `SPEC_NUCLEUS=1`, `TF_SSE_PACE=1`).

### Concurrent Decode (Prose, `max_tokens=400`, `T=0.7`, `top_p=1.0`, `top_k=20`, thinking on)

| Concurrency | Aggregate (`tok/s`) | Per-Slot (`tok/s`) | Round Latency (`ms/rnd`) | Accepted / Proposed (`tok/rnd`) |
| ---: | ---: | ---: | ---: | ---: |
| `C=1` | **68.22** *(peak 69.27)* | 68.22 | 36.0 | 1.45 / 2.66 |
| `C=2` | **90.85** | 46.22 | 43.6 | 1.01 / 1.85 |
| `C=3` | **107.94** | 37.77 | 50.6 | 0.90 / 1.50 |
| `C=4` | **121.32** *(peak 122.98)* | 31.86 | 57.7 | 0.83 / 1.39 |

### Greedy, Code, and `prediction` Decode

| Workload | Settings | Concurrency | Median (`tok/s`) |
| --- | --- | ---: | ---: |
| General decode (`bench.py`) | `T=0`, thinking off, 256 tok | `C=1` | **51.31** |
| Multi-stream (`bench.py`) | `T=0`, thinking off, 256 tok | `C=2` | **79.22** |
| Multi-stream (`bench.py`) | `T=0`, thinking off, 256 tok | `C=4` | **118.24** *(peak 124.6)* |
| Rust SPSC code generation | `T=0` / `T=0.7, top_p=0.95` | `C=1` | **95.2** / **93.6** |
| OpenAI `prediction` edit | `T=0`, `COPY_FIRST=1` | `C=1` | **210.1** |

### Uncached Prefill (`cached=0`, `T=0`, thinking off, `PREFILL_CHUNK=2048`)

Overhead-adjusted rate subtracts the median 16-token calibration TTFT
(`224.5 ms`); raw rate is `prompt_tokens / TTFT`.

| Context | TTFT (`s`) | Overhead-Adjusted (`tok/s`) | Raw (`tok/s`) |
| ---: | ---: | ---: | ---: |
| `2K` (`2,059` tok) | `0.962` | **2,791** | 2,140 |
| `4K` (`4,107` tok) | `1.791` | **2,621** | 2,293 |
| `8K` (`8,203` tok) | `3.211` | **2,746** | 2,554 |
| `16K` (`16,395` tok) | `6.089` | **2,796** | 2,692 |
| `32K` (`32,779` tok) | `11.900` | **2,808** | 2,755 |

### Verification Gates

- **Greedy parity (`DRAFTS=1` vs `--no-drafts`):** `6/6` exact token-ID SHA and
  full UTF-8 text SHA matches across thinking-off and thinking-on runs.
- **Sustained prefill reliability:** `0` errors across three consecutive
  `2K–32K` x3 sweeps without restart (`45+` uncached prefills, balanced
  `io_uring` `SqHead == SqTail == CqHead == CqTail` on both ranks).
- **Native CUDA vision parity:** `10/10` exact visual probes pass on **both**
  `DeepSeek-V4.1-Flash-1214` (Stock) and `DeepSeek-V4.1-Flash-1214-Ablit`
  (`r1_a2`), covering 1920x1080 full-screen alignment, 1080x180 crops, offset
  detection, and digit OCR across direct and tool-result image attachment modes,
  plus live native JPEG (`libturbojpeg`) and WebP (`libwebpdecoder`) decoding.
- **Concurrent streaming smoothness & display carveout:** Live `C=4` streaming
  (`T=0.7, top_p=0.95`, thinking on, `1,200` tokens across 4 concurrent streams)
  delivered **`107.5 tok/s`** aggregate with **`336 ms` worst inter-chunk gap
  and `0` gaps `>500 ms`**, verified alongside concurrent mixed Stock + `-Ablit`
  streams with mid-stream `2K` prefill and Anthropic `/v1/messages` thinking
  without `budget_tokens`. Vanilla TensorFold GB10 DRM display carveout
  (`TF_CUDA_CARVEOUT=1`, `1,792 MiB/Spark`, placing `1,564 MiB` of each rank's
  `3,580 MiB` KV pool into unused display memory) verified on both Sparks.
- **Host test suite:** All 8 TensorFold DeepSeek host test targets (`1,174`
  tests) plus `test-roce-multi-host` (`99`), `test-tp-suite-host`, and
  `test-tool-parse-host` (`132`) pass on ARM64, including `io_uring` CQ-overflow,
  `vision_plan` multi-segment `planRuns` (`w.mpos64`), CED mHC await, bounded
  program-cache, RoCE fail-fast, and `/v1/models` tests.

---

## Running on 2x DGX Sparks

### Prerequisites

- **2x NVIDIA DGX Sparks** (GB10 `sm_121`, 128 GiB unified RAM each) connected
  by ConnectX-7 RoCEv2 (`MTU 9000`).
- **Docker**, **NVIDIA Container Toolkit**, `rsync`, and `python3` on both
  Sparks, with key-based SSH from rank 0 (head) to rank 1 (worker).
- **~310 GB free NVMe** per Spark (`194 GiB` weights + `~95 GiB` packed
  per-rank 1214 Engram + AOT assets and cache; rank 0 temporarily needs `~200 GB`
  extra while packing Engram shards on first run).
- Disable proactive memory compaction and transparent huge pages on **both**
  Sparks to prevent `kcompactd0` stalls under unified memory pressure:

```sh
sudo sysctl -w vm.compaction_proactiveness=0
echo never | sudo tee /sys/kernel/mm/transparent_hugepage/enabled /sys/kernel/mm/transparent_hugepage/defrag
```

### Quickstart (From Head Spark / Rank 0)

```sh
# 1. Clone this repository
git clone https://github.com/74k1/DeepSeek-V4.1-Flash-1214-EXL3-YAQA.git
cd DeepSeek-V4.1-Flash-1214-EXL3-YAQA

# 2. Prepare both Sparks (build image, fetch weights, pack 1214 Engram) and start
WORKER=user@192.168.100.11 ./start.sh

# Optional: serve Stock AND -Ablit simultaneously in the same rank pair
HF_TOKEN=hf_... WORKER=user@192.168.100.11 ./start.sh --with-ablit

# 3. Verify /v1/models, deterministic 17*23 == 391 canary, and OpenAI prediction
./serve/smoke_test.sh http://127.0.0.1:8888 DeepSeek-V4.1-Flash-1214 --with-prediction
```

Point any OpenAI- or Anthropic-compatible client at `http://<head-spark>:8888/v1`
using model `DeepSeek-V4.1-Flash-1214` (and `DeepSeek-V4.1-Flash-1214-Ablit`
when started with `--with-ablit`). `/v1/models` advertises the four distinct
DeepSeek-V4.1 thinking modes (`["none", "low", "high", "max"]`, default `"high"`),
zero self-hosted pricing, and supported request parameters.

### Operations & Manual Control

```sh
DRY_RUN=1 WORKER=user@192.168.100.11 ./start.sh   # preview generated commands
./start.sh --prepare-only                         # build/download/sync without booting
./start.sh restart                                # clean restart on both Sparks
./stop.sh                                         # archive logs and stop both ranks
```

For manual per-node or Docker Compose deployment without SSH orchestration, copy
`serve/env.spark.example` to `serve/spark.env` on each Spark, replace the
`"auto"` network fields (`TF_TP_MASTER`, `NCCL_SOCKET_IFNAME`, `NCCL_IB_HCA`),
copy one shared mode-`0600` 32-byte `rank-secret` to `${STATE_DIR}/rank-secret`
on both nodes, and run:

```sh
./serve/setup_spark.sh --rank 0        # head (add --with-ablit for concurrent Stock + -Ablit)
./serve/setup_spark.sh --rank 1        # worker
./serve/run_rank.sh 1                  # start worker (rank 1) first
./serve/run_rank.sh 0                  # start head (rank 0) second
```

See [`patches/tensorfold/README.md`](patches/tensorfold/README.md) for
step-by-step native Zig/CUDA compilation instructions against vanilla
`ashhart/TensorFold @ 0d6f7697`, and [`SPEC.md`](SPEC.md) for the full memory
budget, Smart-YAQA formulation, and binary contract invariants.

---

## Research Basis

- **YAQA** — A. Tseng, Z. Sun, C. De Sa (2025), [*Model-Preserving Adaptive Rounding*](https://arxiv.org/abs/2505.22988) (`arXiv:2505.22988`). Empirical Fisher/Gauss-Newton output curvature (`H_out = E[g g^T]`) drives two-sided LDLQ on dense projections, selective layer-shared `w2` `H_out` on the 13 `2.5 bpw` MoE layers (`15, 24..35`), per-expert diagonal output scaling (`--out_scales yaqa`), and Fisher-trace sensitivity ranking to eliminate all `2.0 bpw` layers.
- **QTIP** — A. Tseng, Q. Sun, D. Hou, C. De Sa (NeurIPS 2024), [*QTIP: Quantization with Trellises and Incoherence Processing*](https://arxiv.org/abs/2406.11235) (`arXiv:2406.11235`). Underlies ExLlamaV3's `mul1` trellis-coded quantization across all `47,900` matrices.
- **QuIP#** — A. Tseng, J. Chee, Q. Sun, V. Kuleshov, C. De Sa (ICML 2024), [*QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks*](https://arxiv.org/abs/2402.04396) (`arXiv:2402.04396`). Randomized Hadamard transform (`suh`/`svh`) and LDLQ rounding over `H_in`.
- **GPTQ / OPTQ** — E. Frantar, S. Ashkboos, T. Hoefler, D. Alistarh (ICLR 2023), [*GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*](https://arxiv.org/abs/2210.17323) (`arXiv:2210.17323`).
- **Quantization Survey** — J. Lang, Z. Guo, S. Huang (2024), [*A Comprehensive Study on Quantization Techniques for Large Language Models*](https://arxiv.org/abs/2411.02530) (`arXiv:2411.02530`).
- **EAQ** — ExLlamaV3 router-affinity calibration (`--moe_affinity_eps 0.01 --moe_affinity_rows 262144`) weighting each of the `46,080` routed experts by router affinity.
- **Directional Refusal Ablation** — A. Arditi et al. (NeurIPS 2024), [*Refusal in Language Models Is Mediated by a Single Direction*](https://arxiv.org/abs/2406.11717) (`arXiv:2406.11717`). Used with column-norm-preserving orthogonal projection in collapsed mHC `wo_b` output space (`layers.10..35`) and two-sided YAQA re-quantization to produce the isolated 104-tensor `-ablit` overlay. v2 adds multi-direction basis ranks, harmless-mean projection and norm preservation; the full derivation and citations are in [`recipe/abliteration_v2.md`](recipe/abliteration_v2.md).
- **Speculative & Copy Drafting** — DeepSeek-V4.1's native 3-layer block-diffusion `DSpark` drafter paired with continuation-ranked copy drafting and OpenAI `prediction` (cf. [*SuffixDecoding*](https://arxiv.org/abs/2411.04975), G. Oliaro et al.).

---

## Reproducing the Quantization Run

No large files are stored locally. Put your Vast.ai and Hugging Face credentials
in `.env` (`0600`, gitignored; set `HF_TARGET_REPO` under your own Hugging Face
namespace):

```sh
cp .env.example .env && chmod 600 .env
make check
make push-pipeline
python3 scripts/vast_ctl.py search --num-gpus 8 --min-vram-gb 700 --min-disk-gb 1800
python3 scripts/vast_ctl.py launch-autonomous <OFFER_ID> --disk-gb 1800 --auto-destroy
make status
```

Cloud build nodes pull the base checkpoint directly, stage intermediate Hessians
and telemetry (`logs/status.json`, every 120s) to a separate staging repository
under your Hugging Face namespace, upload the verified pack, and self-destroy
unconditionally on completion or failure.

---

## Repository Layout

```text
start.sh                        One-click 2x DGX Spark installer, CX-7 sync & launcher
stop.sh                         Clean two-Spark teardown with gzipped log archiving
Makefile                        POSIX control targets (check, up, down, status, smoke)
LICENSE                         Apache-2.0 license (HF model weights remain MIT)
NOTICE                          Third-party copyright and Apache-2.0 notices
SPEC.md                         Technical specification, memory budget, binary invariants
patches/
  apply_exllamav3_patches.py    Idempotent 10-hunk patcher for turboderp-org/exllamav3
  tensorfold/
    README.md                   Build instructions against vanilla ashhart/TensorFold @ 0d6f7697
    01..11-*.patch              Self-contained 11-patch TensorFold series (CUDA vision + v1.4/v1.4.1)
recipe/
  default_2.86bpw.yaml          Reference 2.86 bpw Hybrid EXL3 bitrate map
  measured_1214_sensitivity.json Measured per-layer routed Fisher traces (L0..L39)
serve/
  Dockerfile                    Reproducible ARM64 sm_121 TensorFold image build
  env.spark.example             Unified frozen 2x DGX Spark profile
  docker-compose.yml            Head (rank0) and worker (rank1) container definitions
  nodes.sh                      Two-Spark SSH, CX-7 auto-detect, image & rsync helpers
  seccomp-io-uring.json         Docker seccomp profile allowing io_uring for Engram
  setup_spark.sh                Image builder, pack verifier, pure-Zig 1214 Engram packer
  run_rank.sh                   Direct Docker launcher (--dry-run, --check-aot, 4K grid guard)
  smoke_test.sh                 /v1/models discovery, 391 canary, and --with-prediction check
scripts/                        Autonomous Stage 1 YAQA, Stage 2 EXL3/ablit, verifier
tests/                          Local syntax, dry-run, patch, and synthetic YAQA tests
```

---

## Support & Credits

Cloud GPU time for YAQA calibration and EXL3 conversion is self-funded:
[GitHub Sponsors](https://github.com/sponsors/74k1) | [Liberapay](https://liberapay.com/74k1/).

Acknowledgments:

- **[DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** (MIT): base checkpoint, native DSpark block-diffusion drafter, `encoding/encoding.py`, and FP8 Engram tables.
- **[turboderp](https://github.com/turboderp-org/exllamav3)** (MIT): ExLlamaV3, EXL3 `mul1` trellis format, YAQA two-sided LDLQ, and EAQ MoE calibration.
- **[Ash Hart (ashhart)](https://github.com/ashhart/TensorFold) & TensorFold contributors** (Apache-2.0): native Zig (`0.17.0`) `dsv41-serve` inference engine, CUDA kernels, ConnectX-7 RoCEv2 transport, GB10 DRM display carveout, OpenAI/Anthropic server, and upstream fixes (`#9460`, `#8461`, `#8507`; `npushkarev`, Maciej Kowalik / `koniaik`, `laidick`).
- **[Jay Leaton (jayleaton)](https://github.com/jayleaton/deepseek-v41-tensorfold-spark)** (Apache-2.0): native CUDA BF16 vision tower, 3x3 aligner, cuBLASLt/cuBLAS wrapper, and vision CUDA kernels ported in `09-cuda-vision-tower.patch`.
- **[MiaAI-Lab](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks)** (Apache-2.0): concurrent streaming smoothness (adaptive prefill chunking, admission fairness, `TCP_NODELAY`, bounded SSE pacer) and `v1.4.1` stability fixes (CED deferred mHC await, bounded host program caches, RoCE/API backports) ported in `10-concurrent-streaming-smoothness.patch` and `11-stability-mhc-cache-roce-and-tools.patch`.
- **[drowzeys](https://huggingface.co/drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated)**: prior art for isolating abliterated `wo_b` overlays into a separate gated repository with Responsible Use access controls.
- **Paper authors**: A. Tseng, Z. Sun, Q. Sun, D. Hou, J. Chee, V. Kuleshov, C. De Sa; E. Frantar, S. Ashkboos, T. Hoefler, D. Alistarh; J. Lang, Z. Guo, S. Huang; A. Arditi et al.; G. Oliaro et al.

## License

This repository's scripts, quantization recipe, engine patches, and documentation
are licensed under the **Apache License, Version 2.0** ([`LICENSE`](LICENSE),
[`NOTICE`](NOTICE)). The published quantized weights and overlays on Hugging Face
are derived from `deepseek-ai/DeepSeek-V4.1-Flash-1214` and remain under the
**MIT License**.
