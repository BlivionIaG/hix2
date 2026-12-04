# hix2

Zero-ROCm, bare-metal Zig `0.17.1` inference engine for AMD RDNA2 (`gfx1030`–`gfx1036`) and RDNA3 (`gfx1100`–`gfx1103`, experimental) GPUs, built for **Inkling-2-Mini** (`inkling2_loop`, Vision + Text + DSpark/MTP) and **HI2 v4.1** (`BlivionIaG/hi2`) at **TP = 1, 2, 4**.

## Architecture at a Glance

```mermaid
flowchart LR
    C["OpenAI / Anthropic Client"] -->|"HTTP/1.1 + SSE"| H["io_uring Server"]
    H -->|"enqueue / deltas"| S["Continuous Batch Scheduler + RadixTree"]
    S -->|"VCN 3.0/4.0 + Queue 1"| V["23-Block ViT"]
    S -->|"TP=1,2,4 Draft"| D["DSpark Speculator"]
    S -->|"Single-Process /dev/kfd AQL + Peer BAR"| K["Wave32 RDNA2/RDNA3 Kernels (.hsaco)"]
    H -->|"Optional Host Telemetry"| E["eBPF / KFD Watchdog"]
```

- **Zero-ROCm Production Runtime:** Pure Zig `0.17.1` host (`zero_rocm_maps=true`) talking directly to `/dev/kfd` usermode AQL queues and 64-bit PCIe doorbells — shipped as a native glibc binary, a `17MB` static `x86_64-linux-musl` (`x86_64_v3`) binary, and a `28.9MB` distroless container (`gcr.io/distroless/static-debian13:nonroot`, auto-published to GHCR on `v*` tag releases via `.github/workflows/release.yml`).
- **Offline Wave32 RDNA2/RDNA3 Kernels & Single-Copy HI2 Weights:** Offline `.hsaco` kernels (`-Dgpu-arch=auto`, `0B` register scratch, `v_dot2_f32_f16`, `sdot4`/`sudot4`, `v_perm_b32`, zero-LDS `FWHT-128`, Infinity Cache L3 Split-KV up to `128K`+ context, small-BAR KFD blit fallback) operating on a **single** K-first SoA HI2 weight copy on disk and in VRAM (`--moe-prefill-act int8|fp16`, default `int8`).
- **Zero-Intermediate Decode, Ragged Prefill & Preemptive Scheduler:** Persistent CU-auto-sized megakernel (`simd_count / 2` CTAs, optional `HIX2_MEGA_CTAS` override) spanning all 48 visits with inline P2P push/reduce (`TP=1, 2, 4`), single-pass wide batched decode (`B=1..64`), ragged prefill+decode fusion, automatic LRU radix/snapshot eviction, KV OOM preemption & requeue, and async Queue 1 ViT embed injection (`VIS_OUT_SLOTS=4`).
- **Zero-Copy VCN 3.0 / 4.0 Hardware Media & Native APIs:** Bare-metal `/dev/dri/renderD*` VCN 3.0 (RDNA2) / VCN 4.0 (RDNA3) JPEG/MJPEG decode -> PRIME `dma-buf` -> `AMDKFD_IOC_IMPORT_DMABUF` -> Wave32 `nv12_to_cells`/`rgb_to_cells` -> ViT, served by a hardened Linux `io_uring` server (`/health`, `/metrics`, `/v1/models`, `/v1/completions`, `/v1/chat/completions`, `/v1/messages`) with disconnect cancellation and structured `400`/`413`/`422`/`500` errors.

> **Note:** An optional `--backend hip` (`dlopen("libamdhip64.so")`) path exists in native glibc builds strictly for profiler (`rocprofv3`/`rocprof`) and debugger (`rocgdb`) compatibility and is disabled in static `musl`/distroless builds.

## Requirements

- **Runtime:** Linux x86_64 kernel with `/dev/kfd` and `/dev/dri` access (`RLIMIT_MEMLOCK=unlimited`). **No ROCm runtime installation required.**
  - **RDNA 2 (Qualified):** `gfx1030`–`gfx1036` (verified on Radeon PRO V620 `gfx1030`, `TP=1, 2, 4`, VCN 3.0).
  - **RDNA 3 (Experimental):** `gfx1100`–`gfx1103` (compute/decode/prefill/DSpark and VCN 4.0 hardware JPEG/MJPEG decode verified on RX 7900 XTX `gfx1100`). Published `:latest` container images target `gfx1030` by default — rebuild with `--build-arg GPU_ARCH=gfx1100` for RDNA3.
- **Building from source:** Zig `0.17.1`, AMDGPU LLVM/clang toolchain (`clang`, `llvm-mc`, `ld.lld`, `llvm-objdump`, `llvm-readelf`), and Python 3 (offline ISA audit / PR tooling).

## Quick Start

### 1. Run the Distroless Container (Zero Host Dependencies)

```bash
# Inspect CLI options
docker run --rm ghcr.io/blivioniag/hix2:latest --help

# Serve directly from HuggingFace Hub sharing your classic ~/.cache/huggingface cache
# Use host UID/GID + numeric KFD/DRI GIDs for distroless /dev/kfd + /dev/dri + cache write access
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
  --serve BlivionIaG/Inkling-2-Mini-HI2-3.5bpw --prune-safetensors \
  --tp 2 --gpus 0,1 --kv-cache int8
```

### 2. Build from Source

```bash
# Native binary + offline RDNA2/RDNA3 .hsaco kernels (-Dgpu-arch=auto) + ISA audit + unit tests
zig build -Doptimize=ReleaseFast
# Or target a specific GPU arch explicitly (gfx1030..gfx1036, gfx1100..gfx1103):
# zig build -Doptimize=ReleaseFast -Dgpu-arch=gfx1100
zig build isa-audit
zig build test --summary all

# Standalone static musl binary + distroless image
zig build ebpf
zig build -Doptimize=ReleaseFast -Dtarget=x86_64-linux-musl -Dcpu=x86_64_v3
docker build --target prebuilt -t hix2:distroless .
# Or full multi-stage build for RDNA3: docker build --build-arg GPU_ARCH=gfx1100 -t hix2:rdna3 .
```

### 3. Direct Serve (HF Hub, Local Dir, or `.hix2pack`)

```bash
# Serve directly from HuggingFace Hub (zero-dep Zig TLS, resumable shards, auto-pack,
# embedded 32K DSpark hot vocab, config-driven dims/EOS/image_token_id)
./zig-out/bin/hix2 --serve BlivionIaG/Inkling-2-Mini-HI2-3.5bpw --prune-safetensors --gpu 0

# Or pre-pack manually and serve from explicit paths
./zig-out/bin/hix2 \
  --pack-model /path/to/Inkling-2-Mini-HI2-3.5bpw \
  --pack-out /tmp/inkling2-mini-hi2v41.hix2pack \
  --prune-safetensors

./zig-out/bin/hix2 \
  --serve --pack-file /tmp/inkling2-mini-hi2v41.hix2pack \
  --tp 1 --gpu 0 --kv-cache int8 --speculator auto \
  --host 0.0.0.0 --port 8000
```

Query the running server (`/v1/models` dynamically reports the served repo/model ID):

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"BlivionIaG/Inkling-2-Mini-HI2-3.5bpw","max_tokens":64,"messages":[{"role":"user","content":"Hello hix2"}]}'
```

## Configuration

Every serving, scheduler, memory, media, and HTTP limit can be configured via CLI flags or `HIX2_*` environment variables (**CLI flags override `HIX2_*`**). With `--pack-file`, `--max-seq-len` defaults to the model's `1,048,576` context automatically clamped to available GPU VRAM via `--gpu-memory-utilization`. See **[docs/MANUAL.md](docs/MANUAL.md)** for all flags, environment variables, API endpoints, Prometheus metrics, and deployment recipes.

## Measured Performance (Radeon PRO V620, `gfx1030`)

All runs verified zero ROCm userspace libraries (`zero_rocm_maps=true`), `wave=32`, `0B` register scratch, and `0 ms` KFD queue evictions:

| Workload | Configuration | Result | Parity / Notes |
|---|---|---:|---|
| **Inkling-2-Mini HI2 v4.1 Decode** | `TP=1` (1× V620) | `44.2 tok/s` (`22.65 ms` ITL @ `2K`), `24.67 GiB` | `kfd_evicted_ms_delta=0 ms` |
| **Inkling-2-Mini HI2 v4.1 Decode** | `TP=2` (2× V620, single-process P2P) | `52.1 tok/s` (`19.20 ms` ITL @ `2K`), `13.28 GiB/GPU` | `greedy_match=12/12`, `prefill_cos=0.999858` |
| **Inkling-2-Mini HI2 v4.1 Decode** | `TP=4` (4× V620, single-process P2P) | `57.8 tok/s` (`17.29 ms` ITL @ `2K`), `7.58 GiB/GPU` | `greedy_match=12/12`, `prefill_cos=0.999430` |
| **TP Decode After P2P/W1+W3 Fusion** | Synthetic `TP=2` / `TP=4` (`ctx=2K`) | **`116.2 tok/s`** (`8.60 ms`) / **`125.5 tok/s`** (`7.97 ms`) | `+13.7%` / `+7.2%` vs pre-fusion (`rank_diff=0`) |
| **`128K` L3 Split-KV Prefill / Decode** | `1×` V620 (`131,072` tokens) | `1,193.4 tok/s` prefill / `65.99 tok/s` (`c=8` shared decode) | `128K` needle `cos=1.000000` (`fp16`) |
| **DSpark Speculative Draft** | `32,768` hot vocab (`K=2..7`) | `2.76 ms`–`3.17 ms` (`2K`) / `8.60 ms`–`9.04 ms` (`128K`) | `16/16` closed-loop lossless greedy |
| **23-Block ViT & VCN 3.0 Media (`Queue 1`)** | `16×16` cells (`1,025` ViT tokens) + `64×64` VCN3 JPEG | `52.04 ms` device `p50` + VCN3 PRIME `dma-buf` -> KFD | `rel_l2=4.196e-4` real ViT parity; `nv12_to_cells` quadrants exact |
| **Distroless Image (`hix2:distroless`)** | `gcr.io/distroless/static-debian13:nonroot` | **`28.9MB`** image (`17MB` static musl binary) | Live GPU `--bench-sched` (Gates S1–S4), `--test-server` (`10/10`, `vcn_decodes=2`), `--smoke` pass |

Full hardware receipts, ABBA measurements, and per-kernel ISA tables are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Documentation

- [docs/MANUAL.md](docs/MANUAL.md) — Operator manual: deployment, CLI flags, `HIX2_*` env vars, API/media reference, diagnostics, and troubleshooting
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Hardware utilization, HAL & `/dev/kfd` design, HI2 v4.1 ISA layout, 48-visit megakernel, P2P TP, and server internals
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — Complete verified performance matrices and parity receipts
- [docs/RDNA1_ISA_QUICKREF.md](docs/RDNA1_ISA_QUICKREF.md) — Official RDNA1 (`gfx1010`/`gfx1011` BC-160/`gfx1012`) ISA quick reference, LLVM dot-op matrix, VCN 2.0 & cache notes (`specs/README.md`)
- [docs/RDNA2_ISA_QUICKREF.md](docs/RDNA2_ISA_QUICKREF.md) — Official RDNA2 (`gfx1030`) ISA quick reference, VCN 3.0 & 128 MiB Infinity Cache hierarchy (`specs/README.md`)
- [docs/RDNA3_ISA_QUICKREF.md](docs/RDNA3_ISA_QUICKREF.md) — Official RDNA3 (`gfx1100`) ISA quick reference, WMMA/BF16, RDNA2 -> RDNA3 deltas, VCN 4.0 & Infinity Cache hierarchy
- [docs/RDNA35_ISA_QUICKREF.md](docs/RDNA35_ISA_QUICKREF.md) — Official RDNA3.5 (`gfx1151` Strix Halo) ISA quick reference, XML diff, and APU/MALL/VCN 4.0.6 deltas (`specs/README.md`)
- [CONTRIBUTING.md](CONTRIBUTING.md) — PR validation contract, numerical quality gates, and ABBA workflow
- [AGENTS.md](AGENTS.md) — Operational guide and remote test-server workflow for agents/maintainers

## License

`hix2` is licensed under the [Apache License 2.0](LICENSE), except for [`ebpf/kfd_watch.bpf.c`](ebpf/kfd_watch.bpf.c) which is licensed under `GPL-2.0-only` as required by the Linux kernel BPF verifier for GPL-only tracepoint/kprobe/ringbuf helpers.
