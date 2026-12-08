# hix2

Zero-ROCm, bare-metal Zig `0.17.1` inference engine for AMD RDNA2 (`gfx1030`–`gfx1036`) and RDNA3 (`gfx1100`–`gfx1103`, experimental, verified on `gfx1100`) GPUs, with an x86_64 CPU SIMD backend (`AVX2` / `AVX-512 VNNI`) for diagnostics and benchmarks.

`hix2` serves **Inkling-2-Mini** (`HI2 v4.1` + DSpark), **Qwen4** (`HI2 v5` + Vision/M-RoPE), and **LFM3-Omni** (text, vision, video, audio, and speech) over an OpenAI- and Anthropic-compatible HTTP/SSE API with no ROCm runtime required.

## Architecture at a Glance

```mermaid
flowchart LR
    C["OpenAI / Anthropic Client"] -->|"HTTP/1.1 Request"| H["Linux io_uring Server"]
    E["eBPF KFD Watchdog (Optional)"] -.->|"Eviction / Reclaim Telemetry"| H
    H -->|"Enqueue / Prefix Lookup"| S["Continuous Batch Scheduler + RadixTree"]
    S -->|"Images / Video / Audio"| M["Media & Vision Ingest (VCN 3.0/4.0 DMA-BUF, ViT & Audio)"]
    M -->|"Embeddings"| X["Execution Engine (/dev/kfd AQL: Megakernel & AqlGraphCache, RDNA2/RDNA3 TP=1,2,4)"]
    S -->|"Scheduled Batches"| X
    S -.->|"test / bench"| P["CPU Backend (AVX2 / AVX-512 / VNNI)"]
    X -->|"Logits"| G["GPU Sampling (Top-K / Top-P / Greedy)"]
    G -->|"Token / Audio Deltas"| H
    H -->|"SSE Token Stream"| C
```

- **Zero-ROCm `/dev/kfd` Runtime & Distroless Delivery:** Pure Zig `0.17.1` host (`zero_rocm_maps=true`) driving `/dev/kfd` usermode AQL queues and 64-bit PCIe doorbells directly—shipped as a native glibc binary, a `17MB` static `x86_64-linux-musl` (`x86_64_v3`) binary, and a `28.9MB` distroless container (`gcr.io/distroless/static-debian13:nonroot`, published via [`.github/workflows/release.yml`](.github/workflows/release.yml)).
- **Offline Wave32 Kernels & Dual-Arch Bundles:** Ahead-of-time `.hsaco` kernels (`-Dgpu-arch=auto`, `both`, or explicit RDNA2/RDNA3 targets) audited for `0B` register scratch, paired with persistent decode megakernels, `AqlGraphCache` graph replay, L3 Split-KV attention, single-process peer BAR TP (`TP=1, 2, 4`), and single-copy `.hix2pack` weights.
- **Multimodal Hardware Media & Continuous Batching:** Hardened Linux `io_uring` server (`/health`, `/metrics`, `/v1/models`, `/v1/completions`, `/v1/chat/completions`, `/v1/messages`) with disconnect cancellation, RadixTree prefix caching, KV/MoE host RAM and disk offload, and bare-metal `/dev/dri/renderD*` VCN 3.0/4.0 JPEG/MJPEG PRIME `dma-buf` decode.
- **CPU SIMD & Optional Profiling Backend:** `--backend cpu` (`scalar`, `avx2`, `avx512` with VNNI) runs `test`/`bench` suites without a GPU; native glibc builds also keep `--backend hip` (`dlopen("libamdhip64.so")`) strictly for `rocprofv3`/`rocprof`/`rocgdb` profiling and debugging (omitted in static `musl`/distroless builds).

## Supported Models & Targets

| Model Family | Modalities | GPU Serving (`--gpus`) | CPU Diagnostics (`--backend cpu`) |
|---|---|---|---|
| **Inkling-2-Mini** (`inkling2_loop`) | Text, Image, MJPEG | 1–8 GPUs (`TP=1, 2, 4` P2P qualified) | No |
| **Qwen4** (`qwen4_moe`) | Text, Image, MJPEG | 1, 2, or 4 GPUs | No |
| **LFM3-Omni** (`lfm3_omni`) | Text, Image, Video, Audio, Speech | 1 GPU | `test` / `bench` only |
| **Vektor-1** (`vektor1`) | Text self-test | No (`test` only) | `test vektor1` only |

- **Runtime:** Linux `x86_64` with `/dev/kfd` and `/dev/dri` access (`RLIMIT_MEMLOCK=unlimited`). No host ROCm runtime required.
  - **RDNA2 (Qualified):** `gfx1030`–`gfx1036` (qualified on Radeon PRO V620 `gfx1030`, `TP=1, 2, 4`, VCN 3.0).
  - **RDNA3 (Experimental):** `gfx1100`–`gfx1103` (verified on RX 7900 XTX `gfx1100`, including WMMA prefill/ViT and VCN 4.0; default `:latest` container images target `gfx1030`—rebuild with `--build-arg GPU_ARCH=gfx1100` or `both` for RDNA3).
  - **CPU (`test`/`bench`):** `x86_64` scalar, AVX2, and AVX-512 (VNNI).
- **Build from source:** Zig `0.17.1`, AMDGPU LLVM/clang toolchain (`clang`, `llvm-mc`, `ld.lld`, `llvm-objdump`, `llvm-readelf`), Python 3, and `libbpf-dev` / `linux-libc-dev` headers for the optional eBPF watchdog (`ebpf/kfd_watch.bpf.c`).

## Quick Start

### 1. Run the Distroless Container (Zero Host ROCm Dependencies)

```bash
# Inspect CLI subcommands and options
docker run --rm ghcr.io/blivioniag/hix2:latest --help

# Serve directly from HuggingFace Hub sharing ~/.cache/huggingface
KFD_GID="$(stat -c '%g' /dev/kfd)"
DRI_GID="$(stat -c '%g' /dev/dri/renderD128)"
docker run --rm -p 8000:8000 \
  --user "$(id -u):$(id -g)" \
  --device=/dev/kfd --device=/dev/dri \
  --group-add "$KFD_GID" --group-add "$DRI_GID" \
  --ulimit memlock=-1:-1 \
  --security-opt seccomp=unconfined \
  -v "$HOME/.cache/huggingface:/cache/huggingface" \
  ghcr.io/blivioniag/hix2:latest \
  serve BlivionIaG/Inkling-2-Mini-HI2-3.5bpw --prune-safetensors \
  --gpus 0,1 --kv-cache int8
```

### 2. Build from Source

```bash
# Native binary + offline .hsaco kernels (-Dgpu-arch=auto|both|gfx1030..gfx1103) + audits + tests
zig build -Doptimize=ReleaseFast
# Or build a single dual-arch binary + per-arch HSACO bundle for RDNA2 + RDNA3:
# zig build -Doptimize=ReleaseFast -Dgpu-arch=both
zig build isa-audit
zig build cpu-isa-audit
zig build test --summary all

# Standalone static musl binary + distroless image (see Dockerfile)
zig build ebpf
zig build -Doptimize=ReleaseFast -Dtarget=x86_64-linux-musl -Dcpu=x86_64_v3
docker build --target prebuilt -t hix2:distroless .
# Or full multi-stage build for RDNA3: docker build --build-arg GPU_ARCH=gfx1100 -t hix2:rdna3 .
```

### 3. Direct Serve, Pack, and Query

```bash
# Serve directly from HuggingFace Hub (auto-downloads/packs .hix2pack)
./zig-out/bin/hix2 serve BlivionIaG/Inkling-2-Mini-HI2-3.5bpw --prune-safetensors --gpus 0

# Or pre-pack a local checkpoint directory and serve the .hix2pack file
./zig-out/bin/hix2 pack /path/to/checkpoint /tmp/model.hix2pack --prune-safetensors
./zig-out/bin/hix2 serve /tmp/model.hix2pack --gpus 0 --kv-cache int8 --host 0.0.0.0 --port 8000

# Run CPU SIMD diagnostics without a GPU
./zig-out/bin/hix2 test vektor1 --cpu-isa auto --cpu-threads 8
```

Query the running server:

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"BlivionIaG/Inkling-2-Mini-HI2-3.5bpw","max_tokens":64,"messages":[{"role":"user","content":"Hello hix2"}]}'
```

## Configuration

`hix2` exposes four subcommands (`serve`, `pack`, `test`, `bench`) and 10 documented environment variables (`HIX2_MODEL`, `HIX2_HOST`, `HIX2_PORT`, `HIX2_GPUS`, `HIX2_HSACO_DIR`, `HF_HOME`, `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_ENDPOINT`, `HF_HUB_OFFLINE`), with **CLI flags overriding env vars**. `--max-seq-len` and memory offload adapt automatically to `--gpu-memory-utilization`, `--ram-budget-mb`, and `--spill-dir`. See **[docs/MANUAL.md](docs/MANUAL.md)** for all flags, endpoints, Prometheus metrics, and troubleshooting.

## Measured Performance

All GPU runs verified `zero_rocm_maps=true`, `wave=32`, `0B` register scratch, and `0 ms` KFD queue evictions:

| Hardware | Workload | Verified Result | Parity / Notes |
|---|---|---|---|
| **V620 (`gfx1030`)** | **Qwen4-35B-A3B-HI2-4bpw** live decode (`L=512`, `fp16` KV) | `62.07 tok/s` (`T=0.0`) / `60.35 tok/s` (`T=0.7`) | `+48.9%` at `T=0.7` via GPU megakernel sampling |
| **RX 7900 XTX (`gfx1100`)** | **Qwen4-35B-A3B-HI2-4bpw** live decode (`L=512`, `fp16` KV) | `83.18 tok/s` (`T=0.0`) / `80.67 tok/s` (`T=0.7`) | `+53.0%` at `T=0.7` via GPU megakernel sampling |
| **V620 (`gfx1030`)** | **Qwen4-35B-A3B-HI2-4bpw** `int8_per32` decode (`T=0.0`) | `57.55 tok/s` (`L=4096`) / `52.56 tok/s` (`L=98304`) | `int8_per32 cos=0.999640`, `0/34` diffs; `56.23 tok/s` (`T=0.7`) |
| **RX 7900 XTX (`gfx1100`)** | **Qwen4-35B-A3B-HI2-4bpw** `int8_per32` decode (`T=0.0`) | `76.79 tok/s` (`L=4096`) / `69.49 tok/s` (`L=98304`) | `int8_per32 cos=0.999942`, `0/34` diffs; `75.01 tok/s` (`T=0.7`) |
| **V620 (`gfx1030`)** | **Inkling-2-Mini-HI2-3.5bpw** live decode (`dense=fp16`) | `56.71 tok/s` (`fp16 L=512, T=0.7`) / `42.03 tok/s` (`int8_per32 L=98304`) | `+68.0%` at `T=0.7` via GPU megakernel sampling |
| **RX 7900 XTX (`gfx1100`)** | **Inkling-2-Mini-HI2-3.5bpw** live decode (`dense=fp16`) | `97.75 tok/s` (`fp16 L=512, T=0.7`) / `64.04 tok/s` (`int8_per32 L=98304`) | `+42.4%` at `T=0.7` via GPU megakernel sampling |
| **V620 (`gfx1030`)** | **Inkling-2-Mini HI2 v4.1** `TP=1 / 2 / 4` (`2K` real weights) | `44.2` / `52.1` / `57.8 tok/s` (`24,670` / `13,278` / `7,583 MiB`/GPU) | `greedy_match=12/12`, `prefill_cos=0.999858` (`TP=2`) / `0.999430` (`TP=4`) |
| **V620 (`gfx1030`)** | **Inkling-2-Mini** `128K` L3 MQ shared-prefix decode (`c=8`) | `66.30 tok/s` (`w8a16_fp16kv`) / `65.15 tok/s` (`w8a16_i8kv`) | `1.17x` / `1.19x` speedup over baseline |
| **RX 7900 XTX (`gfx1100`)** | **Inkling-2-Mini** `128K` L3 MQ shared-prefix decode (`c=8`) | `75.77 tok/s` (`w8a16_fp16kv`) / `74.55 tok/s` (`w8a16_i8kv`) | `1.14x` / `1.18x` speedup over baseline |
| **V620 / XTX** | **Attention & Prefill** (`bench attn fp16 M=512 L=128K`) | `38.265 ms` (V620) / `28.365 ms` (`29.02 TF`, XTX) | 48v prefill: `1990.6 tok/s` (`1K`, V620) / `2741.5 tok/s` (`16K`, XTX) |
| **V620 (`gfx1030`)** | **DSpark Speculative Draft** (`32,768` hot vocab, `K=2..7`) | `2.774`–`3.199 ms` (`2K`) / `8.621`–`9.028 ms` (`128K`) | `16/16` closed-loop lossless greedy (`48v + K=4`) |
| **V620 (`gfx1030`)** | **LFM3-Omni** (`--bench-lfm3` `ctx=1024` & `bench_serve.py`) | `7866 tok/s` prefill / `91.2 tok/s` e2e decode; `90.0 tok/s` (`c=1`) / `70.8 tok/s/req` (`c=8`) | HF golden `worst rel_l2=1.023e-3, argmax 597 == HF`; speech `3.11x RT` |
| **V620 / XTX** | **Vision & VCN 3.0/4.0** (`Queue 1` ViT & `VcnVisionPool`) | Qwen4 `after_merger cos=0.999994` (both); Inkling-2 ViT `dev_p50=52.48 ms` + VCN `0.64 ms` (`640×640`) | VCN vs CPU JPEG `cos=0.999375` (V620) / `0.999310` (XTX); `2.79×` vs CPU PNG (`640×640`) |
| **EPYC 7K62 / 5800X3D** | **CPU SIMD (`--backend cpu --cpu-isa avx2`)** | `Vektor-1-132M`: `209.17 tok/s` (EPYC) / `216.29 tok/s` (5800X3D, 8T) | LFM3 AVX2 16T HF golden `worst rel_l2=1.094e-3, argmax 597 == HF` |
| **Container** | **Distroless Image (`hix2:distroless`)** | `28.9MB` image (`17MB` static musl binary) | `gcr.io/distroless/static-debian13:nonroot`, zero ROCm libs |

Full hardware receipts, ABBA measurements, and per-kernel ISA tables are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Documentation

- [docs/MANUAL.md](docs/MANUAL.md) — Operator manual: deployment, CLI subcommands/flags, `HIX2_*` env vars, API/media reference, Prometheus metrics, and troubleshooting
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Hardware utilization, HAL & `/dev/kfd` design, HI2 v4.1 ISA layout, 48-visit megakernel, P2P TP, and server internals
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — Complete verified performance matrices and parity receipts
- [docs/LFM3_OMNI.md](docs/LFM3_OMNI.md) — LFM3-Omni multimodal engine, media decoders, and speech pipeline details
- [docs/RDNA1_ISA_QUICKREF.md](docs/RDNA1_ISA_QUICKREF.md) — Official RDNA1 (`gfx1010`/`gfx1011` BC-160/`gfx1012`) ISA quick reference ([specs/README.md](specs/README.md))
- [docs/RDNA2_ISA_QUICKREF.md](docs/RDNA2_ISA_QUICKREF.md) — Official RDNA2 (`gfx1030`) ISA quick reference, VCN 3.0 & 128 MiB Infinity Cache hierarchy ([specs/README.md](specs/README.md))
- [docs/RDNA3_ISA_QUICKREF.md](docs/RDNA3_ISA_QUICKREF.md) — Official RDNA3 (`gfx1100`) ISA quick reference, WMMA/BF16, RDNA2 -> RDNA3 deltas, VCN 4.0 & Infinity Cache hierarchy
- [docs/RDNA35_ISA_QUICKREF.md](docs/RDNA35_ISA_QUICKREF.md) — Official RDNA3.5 (`gfx1151` Strix Halo) ISA quick reference, XML diff, and APU/MALL/VCN 4.0.6 deltas ([specs/README.md](specs/README.md))
- [CONTRIBUTING.md](CONTRIBUTING.md) — PR validation contract, numerical quality gates, and ABBA workflow
- [AGENTS.md](AGENTS.md) — Operational guide and remote test-server workflow for agents/maintainers

## License

`hix2` is licensed under the [Apache License 2.0](LICENSE), except for [`ebpf/kfd_watch.bpf.c`](ebpf/kfd_watch.bpf.c) which is licensed under `GPL-2.0-only` as required by the Linux kernel BPF verifier for GPL-only tracepoint/kprobe/ringbuf helpers.
