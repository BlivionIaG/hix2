# `hix2` User and Operator Manual

`hix2` is a zero-ROCm bare-metal inference engine for AMD RDNA2 (`gfx1030`–`gfx1036`) and RDNA3 (`gfx1100`–`gfx1103`, experimental, verified on `gfx1100`) GPUs, with x86_64 CPU SIMD support for diagnostics.
It serves **Inkling-2-Mini**, **Qwen4**, and **LFM3-Omni** over an OpenAI- and Anthropic-compatible HTTP/SSE API with no ROCm runtime libraries required.

```mermaid
flowchart LR
  Src["Model Source (HF Hub / Local Dir / .hix2pack)"] --> Prep["Auto-Pack & Loader"]
  Prep --> Exec["Execution Backend (KFD AQL GPU + VCN / CPU SIMD)"]
  Exec --> Api["HTTP/SSE API (/v1/chat/completions, /v1/completions, /v1/messages, /metrics)"]
```

---

## 1. Quick Start

### Distroless Container (Zero Host ROCm Dependencies)

Run on Linux x86_64 with `/dev/kfd` and `/dev/dri` access (`ghcr.io/blivioniag/hix2` builds from [Dockerfile](../Dockerfile) using `gcr.io/distroless/static-debian13:nonroot`):

```bash
KFD_GID=$(stat -c '%g' /dev/kfd)
DRI_GID=$(stat -c '%g' /dev/dri/renderD128)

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

### Native Binary (`hix2 serve`)

```bash
./zig-out/bin/hix2 serve BlivionIaG/Inkling-2-Mini-HI2-3.5bpw \
  --prune-safetensors --gpus 0
```

### CPU-Only Diagnostics (`--backend cpu`)

`hix2 serve` requires a GPU (`--backend kfd`).
Use `--backend cpu` (x86_64 AVX2 / AVX-512 / scalar) to run CPU diagnostic and benchmark suites without a GPU:

```bash
./zig-out/bin/hix2 test vektor1 --cpu-isa auto --cpu-threads 8
```

---

## 2. Supported Models

`hix2` reads `config.json` and `generation_config.json` (or embedded `.hix2pack` metadata) to detect the model family, stop tokens, and maximum context length.
Inkling-2-Mini fits context length to `--gpu-memory-utilization` (default `0.90`); Qwen4 defaults to `min(131072, model max)` and LFM3-Omni defaults to `min(32768, model max)`, reporting insufficient VRAM and prompting for `--max-seq-len` if the default does not fit.

| Model Family | Serving GPUs (`--gpus`) | CPU SIMD (`--backend cpu`) | Modalities | Memory Offload (`--ram-budget-mb`, `--spill-dir`) | Default `--kv-cache auto` |
|---|---|---|---|---|---|
| **Inkling-2-Mini** (`inkling2_loop`) | 1–8 GPUs | No | Text, Image, MJPEG | Yes (KV + MoE) | `int8` |
| **Qwen4** (`qwen4_moe`) | 1, 2, or 4 GPUs | No | Text, Image, MJPEG | Yes (KV + MoE) | `fp16` |
| **LFM3-Omni** (`lfm3_omni`) | 1 GPU | `test` / `bench` only | Text, Image, Video, Audio, Speech | No (rejected) | `fp16` |
| **Vektor-1** (`vektor1`) | No (`test` only) | `test vektor1` only | Text self-test | No | — |

---

## 3. Build and Packing

### Repack Checkpoints (`.hix2pack`)

`hix2` stores a single quantized weight layout on disk and in VRAM instead of separate copies for prefill and decode, saving ~10+ GiB of memory on MoE checkpoints.
`hix2 serve` downloads prebuilt `.hix2pack` files when present on HuggingFace or auto-packs safetensors on first launch; legacy dual-copy `.hix2pack` files also load cleanly with duplicate weights stripped automatically.

Repack a local checkpoint directory manually into a `128 B`-aligned, SHA-256-verified `.hix2pack` file (defaults to `<model-dir>/model.hix2pack`):

```bash
./zig-out/bin/hix2 pack /path/to/checkpoint /tmp/model.hix2pack --prune-safetensors
```

### Memory and Offload Tiers

```mermaid
flowchart TD
  VRAM["GPU VRAM (Weights + KV Cache)"] -->|"--ram-budget-mb > 0"| RAM["Host RAM Offload (KV + Experts)"]
  RAM -->|"--spill-dir (KV spill requires --ram-budget-mb > 0)"| Disk["Private Disk Spill (Inkling-2-Mini / Qwen4)"]
  VRAM -.->|"Auto MoE offload with --ram-budget-mb 0 (full experts in host RAM)"| RAM
```

KV disk spill requires **both** `--ram-budget-mb` (`> 0`) and `--spill-dir`: passing `--spill-dir` with `--ram-budget-mb 0` disables KV disk spill.
When VRAM is exceeded on Inkling-2-Mini or Qwen4, automatic MoE offload with `--ram-budget-mb 0` holds the full expert set in host RAM; if `--spill-dir` is also set, it writes a disk copy without reducing that host RAM requirement.

```bash
./zig-out/bin/hix2 serve BlivionIaG/Qwen3.5-35B-A3B \
  --gpus 0 --ram-budget-mb 8192 --spill-dir /mnt/spill
```

### Build from Source

Building from source ([build.zig](../build.zig)) requires Zig `0.17.1`, AMDGPU LLVM tools (`clang`, `llvm-mc`, `ld.lld`, `llvm-objdump`, `llvm-readelf`), Python 3, and `libbpf-dev` / `linux-libc-dev` headers for the eBPF watchdog.

```bash
# 1. Native glibc binary + offline GPU kernels (-Dgpu-arch=auto) + unit tests + audits
zig build -Doptimize=ReleaseFast
zig build isa-audit
zig build cpu-isa-audit
zig build test --summary all

# 2. Target specific GPU architectures or custom toolchain paths
#    Supported -Dgpu-arch: auto | both | comma-separated gfx1030..gfx1036, gfx1100..gfx1103
zig build -Doptimize=ReleaseFast \
  -Dgpu-arch=gfx1100 \
  -Dllvm-bin=/opt/rocm/core-7.14/llvm/bin \
  -Drocm-path=/opt/rocm/core-7.14 \
  -Dbpf-clang=/usr/bin/clang

# 3. Static x86_64-linux-musl binary + distroless container image
zig build ebpf
zig build -Doptimize=ReleaseFast -Dtarget=x86_64-linux-musl -Dcpu=x86_64_v3
docker build --target prebuilt -t hix2:distroless .
# Full source container build for RDNA3:
# docker build --build-arg GPU_ARCH=gfx1100 -t hix2:rdna3 .
```

Tagged `v*` releases auto-publish the distroless image to `ghcr.io/blivioniag/hix2` and a standalone static tarball via [release.yml](../.github/workflows/release.yml).

---

## 4. CLI and Environment Reference

**Precedence:** `CLI flag > environment variable > built-in default`. Options accept `--flag value` or `--flag=value`.

### Environment Variables

- **Deployment:** `HIX2_MODEL`, `HIX2_HOST`, `HIX2_PORT`, `HIX2_GPUS`, `HIX2_HSACO_DIR`
- **HuggingFace Hub:** `HF_HOME`, `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_ENDPOINT`, `HF_HUB_OFFLINE` (`1` or `true`)

### `hix2 serve [<model>]` Options

| CLI Flag | Env Var | Default | Valid Values / Range | Purpose |
|---|---|---|---|---|
| `<model>` / `--model <spec>` | `HIX2_MODEL` | `null` | `org/repo` \| `hf://org/repo[@rev]` \| dir \| `.hix2pack` | Model source |
| `--revision <rev>` | — | `main` | branch, tag, or commit SHA | HuggingFace revision |
| `--cache-dir <dir>` | `HF_HOME` | `~/.cache/huggingface` | directory path | Snapshot and `.hix2pack` cache root (`/cache/huggingface` in container) |
| `--hf-token <tok>` | `HF_TOKEN` | `null` | token string | HuggingFace Hub auth token (also reads `HUGGING_FACE_HUB_TOKEN` or `$HF_HOME/token`) |
| `--offline` | `HF_HUB_OFFLINE` | `false` | flag | Resolve cached snapshot only without network access |
| `--prune-safetensors` | — | `false` | flag | Delete top-level `*.safetensors` after `.hix2pack` header opens (does not re-hash full payload; keep source backups until verified) |
| `--served-model-name <id>` | — | auto | string | Override model ID returned by `/v1/models` and completions |
| `--tokenizer <path>` | — | auto | file path | Override `tokenizer.json` path |
| `--host <ip>` | `HIX2_HOST` | `0.0.0.0` | dotted IPv4 address | HTTP listener bind IP |
| `--port <port>` | `HIX2_PORT` | `8000` | `0..65535` | HTTP listener port |
| `--gpus <csv>` | `HIX2_GPUS` | `0` | 1–8 comma-separated GPU indices | GPU index or tensor-parallel GPU list |
| `--arch <gfx...>` | — | auto | compiled arch (e.g. `gfx1030`, `gfx1100`) | Restrict runtime GPU architecture selection |
| `--backend <name>` | — | `kfd` | `kfd` \| `cpu` \| `hip` | `kfd` (default zero-ROCm HAL), `cpu` (SIMD, `test`/`bench` only), or `hip` (glibc-only profiler/debugger) |
| `--cpu-isa <isa>` | — | `auto` | `auto` \| `scalar` \| `avx2` \| `avx512` | Select CPU SIMD ISA for `--backend cpu` |
| `--cpu-threads <n>` | — | `0` (`auto`) | integer >= 0 | Worker threads for `--backend cpu` |
| `--hsaco-dir <dir>` | `HIX2_HSACO_DIR` | auto | directory path | Override GPU kernel directory (`zig-out/hsaco` or `/opt/hix2/hsaco`) |
| `--max-seq-len <n>` | — | auto-fit (Inkling-2-Mini); `min(131072, max)` (Qwen4); `min(32768, max)` (LFM3-Omni) | `>= 128` (up to model max) | Maximum context length |
| `--max-active-seqs <n>` | — | `8` | `1..64` (Qwen4 caps at 4; LFM3 caps at 16) | Maximum concurrent scheduler slots |
| `--kv-cache <mode>` | — | `auto` | `auto` \| `fp16` \| `int8` | KV cache precision |
| `--moe-act <mode>` | — | `a8` | `a8` \| `a16` | MoE prefill activation precision (Inkling-2-Mini only) |
| `--gpu-memory-utilization <f>` | — | `0.90` | `0.10..0.98` | Fraction of GPU VRAM used for sizing |
| `--ram-budget-mb <n>` | — | `0` | `0` or `>= TP world` (MiB) | Host RAM offload budget (Inkling-2-Mini / Qwen4 only; required `> 0` for KV disk spill) |
| `--spill-dir <dir>` | — | `null` | directory path | Parent directory for private disk spill (Inkling-2-Mini / Qwen4 only; KV spill requires `--ram-budget-mb > 0`, auto MoE offload may still spill experts at `0`) |
| `-h`, `--help` | — | — | flag | Print command usage and exit |

### `hix2 pack <model-dir> [out.hix2pack]`

Repacks a safetensors directory into a `.hix2pack` archive (defaults to `<model-dir>/model.hix2pack`). Pass `--prune-safetensors` to delete top-level `*.safetensors` after `.hix2pack` header check (keep backups until payload integrity is independently verified).

---

## 5. HTTP API, Vision, and Metrics

### Endpoints

- `GET /health`: Returns runtime status JSON (`status`, `engine`, `backend`, `zero_rocm`).
- `GET /metrics`: Exports Prometheus gauges and counters (`text/plain; version=0.0.4`).
- `GET /v1/models`: Returns the active served model ID in OpenAI list format.
- `POST /v1/completions`: OpenAI text completions (`stream: false | true` SSE).
- `POST /v1/chat/completions`: OpenAI chat completions (`stream: false | true` SSE, multimodal text, image, video, and audio).
- `POST /v1/messages`: Anthropic Messages API (`system`, text, base64 `image` blocks, `stream: false | true` SSE).

### Multimodal Media Inputs

```mermaid
flowchart LR
  In["Image / Video Input"] --> Check{"Baseline YCbCr 4:2:0 or Gray JPEG/MJPEG + VCN?"}
  Check -->|"Yes (/dev/dri/renderD*)"| VCN["VCN Hardware Zero-Copy Decode"]
  Check -->|"No (PNG / BMP / PPM / 4:4:4 / CPU Fallback)"| Host["Host Decode + Staging Upload"]
```

- **Images:** Supports baseline 8-bit JPEG (hardware-decoded via VCN 3.0/4.0 when `/dev/dri/renderD*` is available under `--backend kfd`, with host fallback), 8-bit PNG (alpha composited over an 8x8 checkerboard), uncompressed 24/32-bit BMP, and binary PPM (`P6`).
- **Video (`POST /v1/chat/completions`):** Supports MJPEG data URIs (`data:video/x-motion-jpeg`, `data:video/mjpeg`), `frames` arrays of image data URIs, and non-fragmented MP4/MOV (`data:video/mp4`, `data:video/quicktime`, `data:video/x-m4v` on LFM3-Omni with MJPEG or progressive H.264 video—fragmented MP4s and interlaced H.264 are rejected with HTTP `422`—plus AAC-LC audio; HE-AAC decodes the AAC-LC core only).
- **Audio (`POST /v1/chat/completions` on LFM3-Omni):** Supports WAV input (`input_audio`, `audio_url`, resampled to 16 kHz mono) and spoken 24 kHz mono output via `modalities` (`["text", "audio"]` or `["audio"]`), returned in `message.audio.data` (base64 WAV, with `format`, `sample_rate`, `transcript`) when `stream: false`, and in `delta.audio.data` (base64 little-endian `pcm16`, with `format`, `sample_rate`) inside SSE chunks when `stream: true`.

### HTTP Limits and Error Codes

- **Limits:** `64 KiB` max headers, `64 MiB` max request body, `32` max concurrent connections.
- **`400 Bad Request`:** Malformed HTTP/JSON, invalid prompt, or headers exceeding `64 KiB`.
- **`404 Not Found`:** Unknown endpoint.
- **`413 Content Too Large`:** Request body exceeding `64 MiB`.
- **`422 Unprocessable Entity`:** Corrupt base64, unsupported/invalid media, or vision/audio input sent to a non-capable model.
- **`500 Internal Server Error`:** Engine execution failure.
- **Disconnect Cancellation:** Closing an active SSE stream immediately cancels the request and frees its KV cache blocks.

### Prometheus Metrics (`GET /metrics`)

- **Gauges:** `hix2_requests_active`, `hix2_requests_waiting`, `hix2_connections_active`, `hix2_tp_world_size`, `hix2_kv_blocks_free`, `hix2_kv_blocks_total`.
- **Requests and HTTP Counters:** `hix2_requests_completed_total`, `hix2_requests_cancelled_total`, `hix2_requests_preempted_total`, `hix2_http_errors_total{code="400|413|422|500"}`.
- **Prefix Cache Counters:** `hix2_radix_hits_total`, `hix2_radix_blocks_evicted_total`, `hix2_prefill_tokens_saved_total`, `hix2_prefill_tokens_computed_total`.
- **Execution and Speculation Counters:** `hix2_decode_steps_total`, `hix2_ragged_steps_total`, `hix2_megakernel_steps_total`, `hix2_spec_steps_total`, `hix2_spec_proposed_total`, `hix2_spec_accepted_total`.
- **Vision Counters:** `hix2_vision_calls_total`, `hix2_vcn_decodes_total`.

---

## 6. Diagnostics (`test` and `bench`)

Run diagnostic or benchmark suites via `hix2 test <suite...> [options]` or `hix2 bench <suite...> [options]`.
`test` accepts all `serve` options plus `--iters <n>` (default `200`), `--prefill-len <n>` (default `16384`), `--prefill-chunk <32..2048>`, `--ref <path>`, `--golden-dir <dir>`, `--vision-golden-dir <dir>`, `--video-golden-dir <dir>`, `--audio-golden-dir <dir>`, and `--speech-golden-dir <dir>`. Run `test vektor1` separately from `test loader` and `test hf` (combining them skips `test vektor1`).
`bench` accepts the model and hardware options (`--model`, `--revision`, `--cache-dir`, `--hf-token`, `--offline`, `--tokenizer`, `--gpus`, `--arch`, `--backend`, `--cpu-isa`, `--cpu-threads`, `--hsaco-dir`), plus `--iters <n>`, `--prefill-len <n>`, and `--profile` for `bench lfm3` (`attn`, `decode-l3`, `sched`, and `16k1k` run fixed workloads).

| Subcommand / Suite | Scope | Key Companion Options |
|---|---|---|
| `test smoke` | Doorbell ping, Hadamard, and quantized GEMV kernel checks | `--backend`, `--gpus`, `--iters` |
| `test layer0`, `decode`, `contract` | Inkling-2-Mini layer-0, megakernel decode, and determinism parity | `--gpus`, `--iters`, `--ref` |
| `test prefill`, `concurrency`, `spec`, `vision` | Inkling-2-Mini prefill, multi-sequence decode, speculative verify, and VCN vision | `--gpus`, `--prefill-len`, `--prefill-chunk`, `--ref` |
| `test graphs`, `vpage`, `kv-offload`, `moe-offload`, `hi2v5` | Graph capture, paging, KV/MoE offload, and HI2 v5.0 kernel suites | `--gpus` |
| `test real-inkling2` | Full Inkling-2-Mini real-weight acceptance suite | `--gpus`, `--model`, `--tokenizer`, `--ref` |
| `test loader`, `hf [<org/repo>]` | Safetensors / `.hix2pack` / tokenizer and HuggingFace Hub resolution checks | `--model`, `--tokenizer`, `--revision`, `--cache-dir`, `--hf-token`, `--offline` |
| `test server` | End-to-end `io_uring` HTTP/SSE loopback suite | `--gpus` + `serve` options |
| `test p2p`, `tp` | Multi-GPU peer-to-peer all-reduce and TP parity | `--gpus <id,id,...>` (required), `--model` |
| `test ebpf` | eBPF watchdog ELF, `MEMLOCK`, and compaction sysctl checks | `--gpus` |
| `test qwen4`, `qwen4-e2e`, `qwen4-vision`, `qwen4-megakernel`, `qwen4-tp`, `real-qwen4` | Qwen4 kernel, E2E, vision (`--model <local-hf-dir>`), megakernel, TP (`--gpus <id,id,...>`), and real-weight suites | `--gpus`, `--model`, `--golden-dir`, `--max-seq-len`, `--kv-cache` |
| `test lfm3` | LFM3-Omni kernel ops and golden fixture verification (golden checks require both `--model` and a golden dir; omitted if `--model` is unset) | `--gpus`, `--backend`, `--model`, `--*-golden-dir` |
| `test vektor1` | Vektor-1 CPU SIMD self-tests and decode microbenchmark (no GPU required) | `--cpu-isa`, `--cpu-threads` |
| `bench attn`, `decode-l3`, `sched`, `16k1k` | Fixed workloads: `attn` (`16K`/`32K`/`128K`, 5 iters), `decode-l3` (`16K`–`128K`, 10 iters), `sched` (`2K` context), `16k1k` (`16,384` prefill + `1,024` decode) | `--gpus` |
| `bench lfm3` | LFM3 prefill/decode latency and per-op breakdown benchmark | `--model`, `--prefill-len`, `--iters`, `--profile`, `--backend`, `--gpus` |

---

## 7. Host Setup and Troubleshooting

- **Zero KFD evictions:** Set `RLIMIT_MEMLOCK=unlimited` (via `/etc/security/limits.d/` on host or `--ulimit memlock=-1:-1` in Docker) and run `sysctl -w vm.compact_unevictable_allowed=0`.
- **Resizable BAR (`Above 4G Decoding`):** Enable in host BIOS; small-BAR GPUs fall back to GPU blit staging, while multi-GPU peer-to-peer requires direct BAR mapping.
- **Docker `io_uring` `Operation not permitted`:** Pass `--security-opt seccomp=unconfined` (or a custom seccomp profile permitting `io_uring_setup` and `io_uring_enter`).
- **Container `/dev/kfd` or `/dev/dri/renderD*` permission denied:** Pass numeric host GIDs with `--group-add "$(stat -c '%g' /dev/kfd)" --group-add "$(stat -c '%g' /dev/dri/renderD128)"`.
- **Multi-GPU selection:** Pass homogeneous GPU indices explicitly via `--gpus`; all GPUs in a multi-GPU run must share the same architecture, and runtime discovery filters to architectures compiled via `-Dgpu-arch`.
- **Profiling with `rocprofv3` / `rocgdb`:** Use a native glibc build (`zig build -Doptimize=ReleaseFast`) with `--backend hip`; static `musl` and distroless builds omit HIP support.
