# TensorFold Patch Series (`ashhart/TensorFold @ 0d6f7697`)

This directory contains the complete, self-contained 17-patch series (Apache-2.0;
see [`../../LICENSE`](../../LICENSE) and [`../../NOTICE`](../../NOTICE)) applied
directly to vanilla [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold)
at commit `0d6f769775afd2e66896eb1081b59c7a1318155c`.

## Patch Index

| # | File | Purpose |
| --- | --- | --- |
| 01 | `01-engram-4k-btrfs-and-knuth-lru.patch` | 4 KiB `O_DIRECT` alignment for Btrfs and 4Kn NVMe namespaces, Knuth Algorithm-R zero-tombstone LRU map, and bounded bulk fill. |
| 02 | `02-concurrent-variants.patch` | Concurrent stock + `-Ablit` serving in one rank pair (`TF_DSV41_ABLIT_PACK`, `TF_DSV41_ABLIT_MODEL_ID`) over one shared KV pool and shared CUDA graphs (~650 MiB/rank). |
| 03 | `03-moe-k56-4cta-and-x3gm3-funnelshift.patch` | 4-CTA/SM zero-spill `r8` MoE decode for exact `{5,10}` / `{6,10}` / `{8,12}` hybrid layer masks, 32-bit funnelshift decode, and L2 cache discard hints. |
| 04 | `04-dense3-dspark-r1-and-width.patch` | In-place `dense3` for output head, `engram.wkv`, and `dspark.main_proj`, DSpark `r1` fusion, L2 discard, and `TF_DSV41_DSPARK_WIDTH`. |
| 05 | `05-sm121-x3gm3-tune-roce-idle-and-1214-grounding.patch` | GB10 (`sm_121`) `x3gm` v3 tile tuning, idle RoCE CQ poll skip, and DeepSeek-V4.1-1214 visual grounding token preservation. |
| 06 | `06-copy-first-and-openai-prediction.patch` | `TF_DSV41_COPY_FIRST=1` (skip DSpark pass on priced copy hits) and OpenAI `prediction` sentinel seeding (`TF_DSV41_PREDICTION=1`). |
| 07 | `07-engram-uring-cq-bound.patch` | Bounds `io_uring` in-flight reads to CQ ring capacity (`g.cq.cqes.len`) to prevent CQ overflow and `-EBADR` drops during repeated 32K prefill sweeps; includes host regression test. |
| 08 | `08-models-reasoning-metadata.patch` | Exposes DeepSeek-V4.1's four distinct thinking modes (`["none", "low", "high", "max"]`, `default_effort: "high"`), zero self-hosted `pricing`, and capability-derived `supported_parameters` in `/v1/models` while keeping request-side alias compatibility (`minimal`/`medium`/`xhigh`). |
| 09 | `09-cuda-vision-tower.patch` | Native CUDA BF16 vision tower, 3x3 aligner, cuBLASLt/cuBLAS wrapper, vision CUDA kernels, OpenAI/Anthropic server image wiring (`TF_DSV41_IMAGES=native`, `TF_DSV41_BIAS_VL=1`, `--vision`), and `block_prefill_emit.planRuns` multi-segment workspace fix (`w.mpos64` under `image_rows=-1`). Ported from **[Jay Leaton (`jayleaton/deepseek-v41-tensorfold-spark`)](https://github.com/jayleaton/deepseek-v41-tensorfold-spark)**. |
| 10 | `10-concurrent-streaming-smoothness.patch` | Adaptive prefill chunking while decoders are active (`TF_DSV41_PREFILL_DECODE_ROWS=512`), decode-turn admission fairness, `TCP_NODELAY`, and bounded adaptive SSE pacer (`TF_SSE_PACE=1`, `<=35 ms` hold). Ported from **[MiaAI-Lab (`DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks` v1.4)](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks)**. |
| 11 | `11-stability-mhc-cache-roce-and-tools.patch` | CED prefill deferred mHC stream join (`moe.awaitCoefs`), bounded host program caches (`TF_DSV41_PROGRAMS_MAX=64`), RoCE boot agreement verdict + bounded send-ring `reapWait` + supervisor failure propagation, Anthropic `thinking.type="enabled"` default budget, and withholding unparseable cut tool calls on `max_tokens`. Ported from **[MiaAI-Lab (`v1.4.1`)](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks)** and upstream TensorFold contributors (`#9460`, `#8461`, `#8507`; `npushkarev`, `koniaik`, `laidick`). |
| 12 | `12-roce-td-inline-short-idx-l2pf-and-pdl-l2.patch` | RoCE Thread Domain (`ibv_alloc_td`) + extended verbs (`ibv_create_qp_ex`/`ibv_wr_*`) + 924B inline RC writes, short-context indexer skip (`dsv41_iota_vis`, `TF_DSV41_SHORT_IDX_SKIP=1`) + decode `.x` L2PF `skip_ix` (`TF_DSV41_L2PF_SKIP_IX=1`), CUDA index top-k `MAXEPT 31 -> 45` (`184,320` keys), and PDL-safe coherent `ld_evict_last32` activation loads. Ported from **[MiaAI-Lab (`v1.4.5–v1.5.0`)](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks)** and `pico-dgx-ds4`. |
| 13 | `13-dsml-tools-caching-engram-and-streaming.patch` | Concurrent `shared_reprobe` fix (`#163`), Engram resume & 30s bounded `io_uring` `flushSq()` deadline, SSE pacer & `deliverReady`-before-finals flush, `prediction` capability export, idle LRU recency fix, `tool_choice: "none"` KV prefix cache preservation, and DSML malformed/unspaced/nested/cut-opener parser hardening. Ported from **[MiaAI-Lab (`v1.4.3–v1.5.1`)](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks)**, `pico-dgx-ds4`, and `@lxman`. |
| 14 | `14-v147-fadv-dontneed-and-json-copy-linenum.patch` | Upstream **[TensorFold `v1.4.7`](https://github.com/ashhart/TensorFold/releases/tag/v1.4.7)** backports: Linux `POSIX_FADV_DONTNEED` shard page-cache eviction (`a666566b`) and JSON shadow copy-drafter numbered-line prefix stripping (`d974d36f`, `@npushkarev`). |
| 15 | `15-session-rewind-snapshot.patch` | Opt-in second prompt snapshot before the text of the last user message (`TF_DSV41_SESSION_REWIND=1`, default `0`): a client that replaces its last user message on every turn (Autolith's `Temporary context`) resumes from the history before it, not from token 0. |
| 16 | `16-session-image-lookup.patch` | A chat that holds an image resumes its saved states: the round planner looks a prompt up by the image ids the session store keeps, not by placeholders. Also gives requests with images the `rewind_len` that patch 15 uses. |
| 17 | `17-graph-capture-retry-and-session-restore.patch` | A failed CUDA graph capture keeps the held graphs and tries again later, a prompt window joins the L2 prefetches it forked (error 905), and a failed session restore removes only the entry that failed. Ported from **[MiaAI-Lab (`v1.6.1`: 0119, 0134, 0135)](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks)** (`@lxman`, `@hackenschere`). |

## How Concurrent Stock + `-Ablit` Works (`02-concurrent-variants.patch`)

- **KV pool & CUDA graphs:** Shared. Both `DeepSeek-V4.1-Flash-1214` and
  `DeepSeek-V4.1-Flash-1214-Ablit` share one 2M-token paged KV pool and one set
  of captured decode CUDA graphs. Prefix and session cache entries are tagged
  per variant so stock and abliterated prompts never cross-hit.
- **Memory cost:** `~650 MiB/rank` total in TP=2, covering both resident
  `layers.10..35.attn.wo_b` weight banks (~325 MiB per variant per rank). No
  second model instance or second KV pool is allocated.
- **Switching overhead:** Zero weight copies while consecutive rounds serve the
  same variant. Mixed decode batches group slots by variant to minimize
  switches; switching copies the active `wo_b` bank into fixed device buffers
  so captured CUDA graph pointers stay valid without flushing KV or touching
  disk.

## Reproducible Native Build (ARM64 / GB10 `sm_121`)

Prerequisites on a DGX Spark (ARM64 Linux):

- Zig `0.17.0`
- CUDA Toolkit `13.3` (`nvcc`, `libcublas`, `libcudart`)
- `rdma-core` (`libibverbs`, `libmlx5`) and NCCL
- `git`, `patch`

```sh
# 1. Fetch pure vanilla upstream TensorFold at the exact pinned commit
git clone https://github.com/ashhart/TensorFold.git tensorfold-src
cd tensorfold-src
git checkout 0d6f769775afd2e66896eb1081b59c7a1318155c

# 2. Apply the 17-patch series in order
for p in /path/to/repo/patches/tensorfold/[0-9][0-9]-*.patch; do
  patch -p1 --batch --forward < "$p"
done

# 3. Compile the TP mailbox / RoCE device fatbin
NVCC=/usr/local/cuda/bin/nvcc
"$NVCC" -fatbin -O3 -std=c++17 \
  -gencode=arch=compute_120,code=sm_120 \
  -gencode=arch=compute_121,code=sm_121 \
  -gencode=arch=compute_90,code=compute_90 \
  -o tp_mailbox.fatbin zig/src/fabric/tp/mailbox.cu

# 4. Run host unit tests (including io_uring, RoCE, DSML tool parsing, and /v1/models tests)
zig build -j10 \
  test-dsv41-env-host \
  test-dsv41-serve-host \
  test-dsv41-cuda-host \
  test-kernel-symbols-host \
  test-dsv41-shared \
  test-dsv41-kv \
  test-dsv41-draft \
  test-dsv41-assets-host \
  test-dsv41-token-map \
  test-roce-multi-host \
  test-tool-parse-host

# 5. Build native sm_121 server, TP follower, AOT planner, token-map, and Engram packer
zig build dsv41-serve dsv41-assets dsv41-engram-pack \
  -Dtarget=aarch64-linux-gnu \
  -Dcpu=baseline+sha2+aes \
  -Dnvcc="$NVCC" \
  -Ddsv41-nvcc="$NVCC" \
  -Dtp-fatbin="$PWD/tp_mailbox.fatbin" \
  -Dsm=121 \
  -Doptimize=ReleaseFast \
  -j10 \
  --prefix ./out

install -Dm444 tp_mailbox.fatbin ./out/share/tp_mailbox.fatbin
```

Installed artifacts under `./out/`:

- `bin/tensorfold-dsv41`: rank 0 OpenAI/Anthropic/Responses server
- `bin/tf-dsv41`: rank 1..N TP follower and CLI
- `bin/tf-dsv41-assets`: CPU-only AOT Triton needs planner (`aot-needs`)
- `bin/tf-dsv41-token-map`: CPU-only `DSENGR01` `engram-token-map.bin` builder
- `bin/tf-dsv41-engram-pack`: CPU-only Engram table packer and verifier
- `share/tp_mailbox.fatbin`: TP mailbox / RoCE device kernel image

## Docker Image Build

From the repository root on a DGX Spark (ARM64):

```sh
docker build -f serve/Dockerfile -t deepseek-1214-tensorfold:0d6f7697-p17 .
```
