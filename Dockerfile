ARG ROCM_BUILDER_IMAGE=rocm/dev-ubuntu-24.04:7.2-complete
ARG ZIG_VERSION=0.17.1
ARG ROCM_PATH=/opt/rocm

# -----------------------------------------------------------------------------
# Stage 1: Full offline HIP->HSACO + eBPF + static musl Zig compiler stage
# ROCm toolchain exists ONLY in this builder stage and never ships at runtime.
# -----------------------------------------------------------------------------
FROM ${ROCM_BUILDER_IMAGE} AS builder

ARG ZIG_VERSION
ARG ROCM_PATH

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    clang \
    curl \
    libbpf-dev \
    linux-libc-dev \
    python3 \
    xz-utils \
 && rm -rf /var/lib/apt/lists/* \
 && curl -fsSL "https://ziglang.org/download/${ZIG_VERSION}/zig-x86_64-linux-${ZIG_VERSION}.tar.xz" \
    | tar -xJ -C /usr/local \
 && ln -s "/usr/local/zig-x86_64-linux-${ZIG_VERSION}/zig" /usr/local/bin/zig

WORKDIR /src
COPY . .

RUN zig build test --summary all \
 && zig build -Doptimize=ReleaseFast -Dtarget=x86_64-linux-musl \
      -Drocm-path="${ROCM_PATH}" \
      -Dllvm-bin="${ROCM_PATH}/llvm/bin" \
      -Dbpf-clang=/usr/bin/clang \
 && mkdir -p /opt/hix2/bin /opt/hix2/hsaco /opt/hix2/ebpf \
 && cp zig-out/bin/hix2 /opt/hix2/bin/hix2 \
 && cp zig-out/hsaco/*.hsaco /opt/hix2/hsaco/ \
 && cp zig-out/ebpf/kfd_watch.bpf.o /opt/hix2/ebpf/kfd_watch.bpf.o

# -----------------------------------------------------------------------------
# Fast local distroless packaging target (docker build --target prebuilt ...)
# Packages pre-built zig-out/bin/hix2 + HSACOs + eBPF into distroless/static.
# -----------------------------------------------------------------------------
FROM gcr.io/distroless/static-debian12:nonroot AS prebuilt

WORKDIR /opt/hix2
COPY zig-out/bin/hix2 /opt/hix2/bin/hix2
COPY zig-out/hsaco/ /opt/hix2/hsaco/
COPY zig-out/ebpf/kfd_watch.bpf.o /opt/hix2/ebpf/kfd_watch.bpf.o

LABEL org.opencontainers.image.title="hix2" \
      org.opencontainers.image.description="Zero-ROCm bare-metal KFD/AQL gfx1030 LLM inference engine" \
      org.opencontainers.image.source="https://github.com/BlivionIaG/hix2"

EXPOSE 8000
ENTRYPOINT ["/opt/hix2/bin/hix2"]
CMD ["--serve", "--host", "0.0.0.0", "--port", "8000"]

# -----------------------------------------------------------------------------
# Default Stage: Distroless static runtime (ZERO ROCm userspace libs inside)
# -----------------------------------------------------------------------------
FROM gcr.io/distroless/static-debian12:nonroot AS runtime

WORKDIR /opt/hix2
COPY --from=builder /opt/hix2/bin/hix2 /opt/hix2/bin/hix2
COPY --from=builder /opt/hix2/hsaco/ /opt/hix2/hsaco/
COPY --from=builder /opt/hix2/ebpf/kfd_watch.bpf.o /opt/hix2/ebpf/kfd_watch.bpf.o

LABEL org.opencontainers.image.title="hix2" \
      org.opencontainers.image.description="Zero-ROCm bare-metal KFD/AQL gfx1030 LLM inference engine" \
      org.opencontainers.image.source="https://github.com/BlivionIaG/hix2"

EXPOSE 8000
ENTRYPOINT ["/opt/hix2/bin/hix2"]
CMD ["--serve", "--host", "0.0.0.0", "--port", "8000"]
