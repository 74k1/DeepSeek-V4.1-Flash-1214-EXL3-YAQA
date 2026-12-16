![DeepSeek-V4.1-Flash-1214 EXL3-YAQA](assets/banner.jpg)

> **Disclosure:** This project was authored with **Gemini 4 Neon on `xhigh`**.

# DeepSeek-V4.1-Flash-1214-EXL3-YAQA

[![Base Model](https://img.shields.io/badge/Base-DeepSeek--V4.1--Flash--1214-1f6feb?style=flat-square)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
[![Quant](https://img.shields.io/badge/Quant-EXL3%20Smart--YAQA%202.86%20bpw-2da44e?style=flat-square)](https://huggingface.co/74k1/DeepSeek-V4.1-Flash-1214-EXL3-YAQA)
[![Hardware](https://img.shields.io/badge/Target-2x%20DGX%20Spark%20TP%3D2%20%7C%2096.99%20GiB-76b900?style=flat-square)](https://github.com/74k1/DeepSeek-V4.1-Flash-1214-EXL3-YAQA)
[![Engine](https://img.shields.io/badge/Engine-TensorFold%200d6f7697%20%2B%208%20patches-f7a41d?style=flat-square)](patches/tensorfold/README.md)
[![Stock Weights](https://img.shields.io/badge/HF%20Stock-193.98%20GiB-ffd21e?style=flat-square&logo=huggingface&logoColor=000)](https://huggingface.co/74k1/DeepSeek-V4.1-Flash-1214-EXL3-YAQA)
[![Ablit Overlay](https://img.shields.io/badge/HF%20Ablit-104%20wo__b%20%7C%20gated-d97706?style=flat-square&logo=huggingface&logoColor=fff)](https://huggingface.co/74k1/DeepSeek-V4.1-Flash-1214-EXL3-YAQA-ablit)
[![License](https://img.shields.io/badge/License-MIT-0ea5e9?style=flat-square)](LICENSE)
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
2. **Engine patch series** — 8 self-contained patches under
   [`patches/tensorfold/`](patches/tensorfold/) applied directly to vanilla
   `ashhart/TensorFold @ 0d6f769775afd2e66896eb1081b59c7a1318155c`, with
   reproducible `sm_121` build instructions and [`serve/Dockerfile`](serve/Dockerfile).
3. **Two-Spark Docker serving kit** — a single unified configuration for **2x
   NVIDIA DGX Sparks** (`TP=2`, ConnectX-7 RoCEv2), supporting concurrent
   Stock and `-Ablit` serving in one process.

```text
deepseek-ai/DeepSeek-V4.1-Flash-1214 (510 GB, FP8/MXFP4, rev 8108c1f4)
  |
  +--> Stage 1 (4x B200): 512K 1214 cal + Smart-YAQA H_out + L10..35 refusal dirs
  |
  +--> Stage 2 (8x B200): EXL3 2.86 bpw Hybrid + selective w2 H_out + EAQ
         -> public HF:        stock pack  @ e7cac926 (193.98 GiB, 96.99 GiB/Spark)
         -> public/gated HF:  ablit graft @ 25b58b4f (650.67 MiB, 104 wo_b tensors, optional)
```

---

## Published Weights

| Repository | Access | Pinned Revision | Payload |
| --- | --- | --- | --- |
| [`74k1/DeepSeek-V4.1-Flash-1214-EXL3-YAQA`](https://huggingface.co/74k1/DeepSeek-V4.1-Flash-1214-EXL3-YAQA) | Public | `e7cac926b693...` | `193.98 GiB` (43 shards + `native-extra`) |
| [`74k1/DeepSeek-V4.1-Flash-1214-EXL3-YAQA-ablit`](https://huggingface.co/74k1/DeepSeek-V4.1-Flash-1214-EXL3-YAQA-ablit) | Public (`gated=auto`, optional) | `25b58b4f70ee...` | `650.67 MiB` (104 tensors, L10..35 `wo_b`) |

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

### Measuring and Tuning the Overlay

The overlay's refusal effect is not known at build time. Measure it, then pick an alpha.

1. With both variants serving, run the evaluation from any machine:

   ```bash
   python3 scripts/eval_refusal.py --api-url http://<spark-head>:8888 --identity-check 8
   ```

   It reports the harmful refusal rate, the harmless refusal rate, and a 12-question
   quality pass rate for each model and `reasoning_effort`. `--identity-check` sends 8
   prompts at temperature 0 to both models. If all 8 answers are identical, the overlay is
   not active at runtime and the other numbers do not apply to it.
2. Stage 2 writes one overlay directory per alpha (`1.0, 1.5, 2.0, 3.0` by default). To serve
   a different alpha, set `ABLIT_OVERLAY_FILE` and re-run the setup on both Sparks:

   ```bash
   ABLIT_OVERLAY_FILE=alpha_2/exl3_wo_b_l10_35.safetensors ./serve/setup_spark.sh --rank 0 --with-ablit
   ```

3. Higher alpha lowers the refusal rate and raises the damage to the model. Use the lowest
   alpha that gives the refusal rate you need, and check that the quality pass rate matches
   stock.

Refusal directions are captured in the chat form TensorFold serves (thinking on, assistant
turn open). `--direction-source nothink` in `build_ablit_overlay.py` selects the
`</think>`-closed form that the first overlay used. `--rank k` projects out a rank-k
refusal subspace instead of the single difference-in-means direction.

---

## Measured Performance (2x NVIDIA DGX Sparks)

All results below are 3-repetition warmed medians measured on 2x NVIDIA DGX
Sparks (GB10 `sm_121`, 2x 128 GiB unified RAM, dual-rail 200 GbE ConnectX-7
RoCEv2, MTU 9000, stock GPU clocks, `vm.compaction_proactiveness=0`) running the
unified `ashhart/TensorFold @ 0d6f7697` + 8-patch engine with **both** stock and
`-Ablit` loaded concurrently (`KV_SPLIT=0`, `EXPERT_TOPP=0.85`,
`DEPTH_JOINT=2`, `PF_4K=0`, `PREFILL_CHUNK=2048`, `COPY_FIRST=1`,
`PREDICTION=1`).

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
- **Host test suite:** All 8 TensorFold host test targets pass on ARM64,
  including the `io_uring` CQ-overflow regression test (`768` extents over a
  `512`-entry CQ with `cq.overflow == 0`) and `/v1/models` metadata tests.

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
LICENSE                         MIT license + third-party Apache-2.0 notice
SPEC.md                         Technical specification, memory budget, binary invariants
patches/
  apply_exllamav3_patches.py    Idempotent 10-hunk patcher for turboderp-org/exllamav3
  tensorfold/
    README.md                   Build instructions against vanilla ashhart/TensorFold @ 0d6f7697
    01..08-*.patch              Self-contained 8-patch TensorFold series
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
- **[Ash Hart (ashhart)](https://github.com/ashhart/TensorFold) & TensorFold contributors** (Apache-2.0): native Zig (`0.17.0`) `dsv41-serve` inference engine, CUDA kernels, ConnectX-7 RoCEv2 transport, and OpenAI/Anthropic server.
- **[drowzeys](https://huggingface.co/drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated)**: prior art for isolating abliterated `wo_b` overlays into a separate gated repository with Responsible Use access controls.
- **Paper authors**: A. Tseng, Z. Sun, Q. Sun, D. Hou, J. Chee, V. Kuleshov, C. De Sa; E. Frantar, S. Ashkboos, T. Hoefler, D. Alistarh; J. Lang, Z. Guo, S. Huang; A. Arditi et al.; G. Oliaro et al.
