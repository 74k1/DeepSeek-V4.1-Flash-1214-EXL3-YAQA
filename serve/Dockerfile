# Reproducible ARM64 (GB10 sm_121) serving image built from pure vanilla
# ashhart/TensorFold @ 0d6f769775afd2e66896eb1081b59c7a1318155c + patches/tensorfold/01..15.
#
# Build from the repository root on a DGX Spark (aarch64):
#   docker build -f serve/Dockerfile -t deepseek-1214-tensorfold:0d6f7697-p15 .

ARG CUDA_BASE=nvidia/cuda:13.0.0-devel-ubuntu24.04
ARG TENSORFOLD_REV=0d6f769775afd2e66896eb1081b59c7a1318155c
ARG ZIG_VERSION=0.17.0
ARG BUILD_JOBS=10

FROM ${CUDA_BASE} AS builder

ARG TENSORFOLD_REV
ARG ZIG_VERSION
ARG BUILD_JOBS

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl git patch xz-utils build-essential pkg-config \
      libibverbs-dev librdmacm-dev \
    && rm -rf /var/lib/apt/lists/*

# Install Zig 0.17.0 (aarch64-linux)
RUN curl -fsSL "https://ziglang.org/download/${ZIG_VERSION}/zig-aarch64-linux-${ZIG_VERSION}.tar.xz" \
      | tar -xJ -C /usr/local \
    && ln -s "/usr/local/zig-aarch64-linux-${ZIG_VERSION}/zig" /usr/local/bin/zig \
    && zig version

WORKDIR /src
RUN git init tensorfold \
    && git -C tensorfold remote add origin https://github.com/ashhart/TensorFold.git \
    && git -C tensorfold fetch --depth 1 origin "${TENSORFOLD_REV}" \
    && git -C tensorfold checkout --detach FETCH_HEAD

COPY patches/tensorfold /patches/tensorfold
RUN cd /src/tensorfold \
    && for p in /patches/tensorfold/[0-9][0-9]-*.patch; do \
         echo "Applying $(basename "$p")..."; \
         patch -p1 --batch --forward < "$p"; \
       done

WORKDIR /src/tensorfold
RUN NVCC="$(command -v nvcc)" \
    && "$NVCC" -fatbin -O3 -std=c++17 \
         -gencode=arch=compute_120,code=sm_120 \
         -gencode=arch=compute_121,code=sm_121 \
         -gencode=arch=compute_90,code=compute_90 \
         -o tp_mailbox.fatbin zig/src/fabric/tp/mailbox.cu \
    && zig build -j"${BUILD_JOBS}" \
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
         test-tool-parse-host \
    && zig build dsv41-serve dsv41-assets dsv41-engram-pack \
         -Dtarget=aarch64-linux-gnu \
         -Dcpu=baseline+sha2+aes \
         -Dnvcc="$NVCC" \
         -Ddsv41-nvcc="$NVCC" \
         -Dtp-fatbin="$PWD/tp_mailbox.fatbin" \
         -Dsm=121 \
         -Doptimize=ReleaseFast \
         -j"${BUILD_JOBS}" \
         --prefix /opt/tensorfold \
    && install -Dm444 tp_mailbox.fatbin /opt/tensorfold/share/tp_mailbox.fatbin

FROM nvidia/cuda:13.0.0-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl libibverbs1 ibverbs-providers librdmacm1 libnccl2 \
      libturbojpeg0 libwebpdecoder3 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/tensorfold /opt/tensorfold

ENV PATH="/opt/tensorfold/bin:${PATH}" \
    TF_TP_KERNEL_IMAGE="/opt/tensorfold/share/tp_mailbox.fatbin" \
    TF_EXPERIMENTAL="deepseek" \
    NVIDIA_VISIBLE_DEVICES="all" \
    NVIDIA_DRIVER_CAPABILITIES="compute,utility"

LABEL org.tensorfold.zig-commit="0d6f769775afd2e66896eb1081b59c7a1318155c" \
      org.tensorfold.patches="01..15"

CMD ["tensorfold-dsv41", "--help"]
