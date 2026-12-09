# hix2

Bare-metal Zig 0.17.1 inference engine for AMD RDNA2 and RDNA3 GPUs — no ROCm runtime required.

Serves **Inkling-2-Mini**, **Qwen4**, and **LFM3-Omni** over OpenAI- and Anthropic-compatible HTTP/SSE APIs.

## Highlights

- **No ROCm runtime:** Talks directly to Linux `/dev/kfd`. Ships as a `17MB` static binary or `28.9MB` distroless container.
- **Fast RDNA2/RDNA3 execution:** Ahead-of-time Wave32 kernels, persistent decode megakernels, AQL graph cache, and peer-to-peer `TP=1, 2, 4`.
- **Multimodal & batching:** Linux `io_uring` server, RadixTree prefix caching, memory offload, and hardware VCN 3.0/4.0 JPEG/MJPEG decode.
- **CPU backend:** Built-in x86_64 AVX2 / AVX-512 backend (`--backend cpu`) for GPU-free tests and benchmarks.

## Architecture

```mermaid
flowchart LR
    Client["OpenAI / Anthropic Client"] --> Server["io_uring HTTP/SSE Server"]
    Server --> Sched["Batch Scheduler + RadixTree"]
    Sched --> Media["VCN 3.0/4.0 + ViT / Audio"]
    Media --> Engine["/dev/kfd AQL Engine"]
    Sched --> Engine
    Engine --> Sample["GPU Sampling"]
    Sample --> Server
    Server --> Client
```

## Supported Models & Hardware

| Model | Modalities | GPU Serve | CPU Diagnostics |
|---|---|---|---|
| **Inkling-2-Mini** (`HI2 v4.1` + DSpark) | Text, Image, MJPEG | 1–8 GPUs (`TP=1, 2, 4` P2P) | — |
| **Qwen4** (`HI2 v5` + Vision) | Text, Image, MJPEG | 1, 2, or 4 GPUs | — |
| **LFM3-Omni** | Text, Image, Video, Audio, Speech | 1 GPU | `test` / `bench` |
| **Vektor-1** | Text self-test | — | `test vektor1` |

- **RDNA2 (qualified):** `gfx1030`–`gfx1036` — verified on Radeon PRO V620 (`TP=1, 2, 4`, VCN 3.0).
- **RDNA3 (experimental):** `gfx1100`–`gfx1103` — verified on RX 7900 XTX (WMMA prefill/ViT, VCN 4.0).
- **Host OS:** Linux `x86_64` with `/dev/kfd`, `/dev/dri`, and `RLIMIT_MEMLOCK=unlimited`.
- **Build deps:** Zig `0.17.1`, AMDGPU LLVM/clang toolchain, Python 3.

## Quick Start

### Container

```bash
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

`:latest` targets `gfx1030`. For RDNA3, build with `--build-arg GPU_ARCH=gfx1100` or `both`.

### Build from Source

```bash
zig build -Doptimize=ReleaseFast                 # auto-detect arch, or -Dgpu-arch=both
zig build isa-audit && zig build cpu-isa-audit
zig build test --summary all
```

### Serve & Query

```bash
# Direct from HuggingFace Hub (auto-packs .hix2pack)
./zig-out/bin/hix2 serve BlivionIaG/Inkling-2-Mini-HI2-3.5bpw --prune-safetensors --gpus 0

# Or pre-pack locally
./zig-out/bin/hix2 pack /path/to/checkpoint /tmp/model.hix2pack --prune-safetensors
./zig-out/bin/hix2 serve /tmp/model.hix2pack --gpus 0 --kv-cache int8 --port 8000
```

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"BlivionIaG/Inkling-2-Mini-HI2-3.5bpw","max_tokens":64,"messages":[{"role":"user","content":"Hello hix2"}]}'
```

Subcommands: `serve`, `pack`, `test`, `bench`. CLI flags override env vars; see [docs/MANUAL.md](docs/MANUAL.md).

## Measured Performance

Verified with `0B` register scratch, `0 ms` KFD evictions, and no ROCm libraries loaded.

| Workload | V620 (`gfx1030`) | RX 7900 XTX (`gfx1100`) | Notes |
|---|---:|---:|---|
| **Qwen4-35B-A3B (`HI2 v5 4bpw`)** decode `c=1` (`T=0`) | **`88.1 tok/s`** (`11.35 ms/tok`) | **`161.2 tok/s`** (`6.20 ms/tok`) | `PR #73` (`f15815c`), `0/34` diffs, `evicted=0 ms` (pre-#64: `62.07` / `83.18`) |
| **Qwen4-35B-A3B (`4bpw`)** cold prefill `4K / 16K / 32K` | **`2,388 / 2,210 / 2,144 tok/s`** (`1.67s / 7.19s / 14.84s` TTFT) | **`4,295 / 3,938 / 3,782 tok/s`** (`0.93s / 4.04s / 8.41s` TTFT) | `int8` KV, `+65–75%` vs pre-Wave-1 (`V620`) |
| **Qwen4-35B-A3B (`4bpw`)** warm Radix `16K` | **`0.175s` TTFT** (`92,034 tok/s` eff) | **`0.106s` TTFT** (`152,278 tok/s` eff) | `15,872+256` tokens, `int8` KV |
| **Qwen4-35B-A3B (`4bpw`)** serve `warm4k c=2 / c=4` | **`108.0 / 175.8 tok/s`** | **`182.0 / 289.0 tok/s`** | `int8` KV, `2dec_4k+1cold_4k stalls=0` |
| **Qwen4-35B-A3B (`4bpw`)** decode `int8` KV `4K / 98K` | `57.55` / `52.56 tok/s` | `76.79` / `69.49 tok/s` | pre-#64 baseline (`T=0`), `0/34` diffs |
| **Inkling-2-Mini (`3.5bpw`)** decode `L=512` `T=0.7` | `56.71 tok/s` | `97.75 tok/s` | `42.03` / `64.04 tok/s` at `98K` `int8` KV |
| **Inkling-2-Mini (`3.5bpw`)** `TP=1 / 2 / 4` `2K` | `44.2` / `52.1` / `57.8 tok/s` | — | `24.1` / `13.0` / `7.4 GiB` per GPU |
| **Inkling-2-Mini** `128K` shared-prefix `c=8` | `66.30 tok/s` `fp16` / `65.15` `i8` | `75.77 tok/s` `fp16` / `74.55` `i8` | L3 multi-query attention |
| **Prefill / Attention** `128K` attn & 48v prefill | `38.265 ms`; `1,990.6 tok/s` (`1K`) | `28.365 ms` (`29.02 TF`); `2,741.5 tok/s` (`16K`) | `fp16` |
| **LFM3-Omni** `1K` ctx & serving | `7,866 tok/s` prefill; `91.5 tok/s` decode | — | `c=8`: `71.0 tok/s/req`; speech `3.11x` RT |
| **DSpark Speculative Draft** `32K` vocab `K=2..7` | `2.774–3.199 ms` (`2K`) / `8.621–9.028 ms` (`128K`) | — | Lossless greedy |
| **Vision & VCN 3.0** `640×640` JPEG + 23L ViT | `0.64 ms` VCN (`2.79x` vs PNG); `52.48 ms` ViT | Qwen4 ViT `cos=0.999994` | Zero-copy `dma-buf` |
| **CPU SIMD (`AVX2`)** `Vektor-1-132M` | `209.17 tok/s` (EPYC) / `216.29 tok/s` (5800X3D, 8T) | — | No GPU |

Full receipts and methodology: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Docs

- [docs/MANUAL.md](docs/MANUAL.md) — CLI flags, env vars, API endpoints, metrics, troubleshooting
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — HAL, `/dev/kfd` AQL, HI2 layout, megakernel, P2P TP
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — Full benchmark matrices and parity receipts
- [docs/LFM3_OMNI.md](docs/LFM3_OMNI.md) — LFM3-Omni multimodal and speech pipeline
- [docs/RDNA1_ISA_QUICKREF.md](docs/RDNA1_ISA_QUICKREF.md) · [RDNA2](docs/RDNA2_ISA_QUICKREF.md) · [RDNA3](docs/RDNA3_ISA_QUICKREF.md) · [RDNA3.5](docs/RDNA35_ISA_QUICKREF.md) — ISA quick references
- [CONTRIBUTING.md](CONTRIBUTING.md) · [AGENTS.md](AGENTS.md)

## License

[Apache 2.0](LICENSE), except [`ebpf/kfd_watch.bpf.c`](ebpf/kfd_watch.bpf.c) (`GPL-2.0-only`).
