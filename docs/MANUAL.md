# `hix2` User & Operator Manual

Zero-ROCm inference engine for **Inkling-2-Mini** (`inkling2_loop`, Vision + Text + DSpark/MTP) and **HI2 v4.1** on AMD RDNA2 (`gfx1030`–`gfx1036`) and RDNA3 (`gfx1100`–`gfx1103`, experimental) GPUs.

---

## 1. Deployment & Build

### Distroless Container (Zero Host ROCm Dependencies)

Run directly on Linux x86_64 with `/dev/kfd` and `/dev/dri` access (`gcr.io/distroless/static-debian13:nonroot`, `28.9MB` image; builder stage uses `rocm/dev-ubuntu-24.04:7.2.4` at compile time only — zero ROCm runtime libs ship in the final image; tagged `v*` releases auto-publish to `ghcr.io/blivioniag/hix2` via `.github/workflows/release.yml`):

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

Why the container flags are needed:
- `--device=/dev/kfd --device=/dev/dri`: KFD usermode AQL queues and VCN 3.0 (RDNA2) / VCN 4.0 (RDNA3) `/dev/dri/renderD*` hardware JPEG/MJPEG decode.
- `--group-add` (`video`, `render`): grants the distroless `nonroot` user (`uid=65532`) read/write permissions on `/dev/kfd` and `/dev/dri/renderD*`.
- `--ulimit memlock=-1:-1`: lets `hix2` lock (`mlock`) coherent AQL ring buffers and `StepPacket` rings with `0 ms` KFD evictions.
- `--security-opt seccomp=unconfined`: allows `io_uring_setup` inside containers whose default seccomp profile blocks `io_uring`.

### Build from Source

Requires Zig `0.17.1`, AMDGPU LLVM/clang (`clang`, `llvm-mc`, `ld.lld`, `llvm-objdump`, `llvm-readelf`), and Python 3:

```bash
# 1. Native binary + offline Wave32 .hsaco kernels (-Dgpu-arch=auto) + ISA audit + unit tests
zig build -Doptimize=ReleaseFast
zig build isa-audit
zig build test --summary all

# 2. Target RDNA3 explicitly or pass custom toolchain paths
#    Supported -Dgpu-arch: auto | gfx1030..gfx1036 | gfx1100..gfx1103
zig build -Doptimize=ReleaseFast \
  -Dgpu-arch=gfx1100 \
  -Dllvm-bin=/opt/rocm/core-7.14/llvm/bin \
  -Drocm-path=/opt/rocm/core-7.14 \
  -Dbpf-clang=/usr/bin/clang

# 3. eBPF watchdog + static x86_64-linux-musl (x86_64_v3) binary + distroless image
zig build ebpf
zig build -Doptimize=ReleaseFast -Dtarget=x86_64-linux-musl -Dcpu=x86_64_v3
docker build --target prebuilt -t hix2:distroless .
# Full container build targeting RDNA3:
# docker build --build-arg GPU_ARCH=gfx1100 -t hix2:rdna3 .
```

Static `musl` / distroless builds omit `dlopen("libamdhip64.so")` (`--backend hip`) completely. Resizable BAR (`Above 4G Decoding`) is strongly recommended: small-BAR GPUs fall back to GPU blit staging for H2D/D2H transfers, while multi-GPU P2P requires direct BAR mapping.

---

## 2. Packing & Serving Recipes

### Repack Safetensors to `.hix2pack` (Single-Copy HI2 Layout)

Stream-repack a checkpoint once into a `128 B`-aligned single-copy `.hix2pack` file (`split_w13`, `PACK_FLAG_SINGLE_COPY_MOE = 0x8`, single K-first SoA `w_i3`/`w_i4`/`w_i2` planes + `row_scale_i8`, pre-inverted `inv_col_scale`):

```bash
./zig-out/bin/hix2 \
  pack /path/to/Inkling-2-Mini-HI2-3.5bpw \
  /tmp/inkling2-mini-hi2v41.hix2pack
```

### Single-Copy HI2 Weights & Auto-Selected Optimizations

`hix2` always stores **one** quantized HI2 weight copy (`w_i3`, `w_i4`, `w_i2` in K-first SoA layout) on disk and in VRAM, reclaiming ~10+ GiB compared to maintaining a separate byte-lane-shuffled copy for INT8 prefill. Older dual-copy `.hix2pack` files already on disk remain supported: the loader automatically strips legacy `w_i*_i8` slabs on load (and during TP slicing) while preserving `row_scale_i8` (`4 B/row`). All fast-path optimizations (persistent CU-sized megakernel, AQL graphs, VCN 3.0/4.0 JPEG/MJPEG decode, DSpark speculation, INT8 MoE prefill, MoE lookahead, and host RAM + disk offload when VRAM is exceeded on Inkling2/Qwen4) are automatically engaged from model & hardware telemetry. KV disk spill requires **both** `--ram-budget-mb` (`> 0`) and `--spill-dir`: passing `--spill-dir` with `--ram-budget-mb 0` leaves KV disk spill disabled (`--ram-budget-mb 8192 --spill-dir /mnt/spill` enables Tier-3 KV and MoE spill inside a private per-instance subdirectory).

```bash
# Enable host RAM + disk spill under VRAM pressure (Inkling2 / Qwen4)
./zig-out/bin/hix2 \
  serve BlivionIaG/Qwen3.5-35B-A3B \
  --gpus 0 \
  --ram-budget-mb 8192 \
  --spill-dir /mnt/spill
```

### Serve with Auto-Fitted Model Context (`1,048,576` Max)

When serving an HF repo (`hix2 serve <org/repo>`), local HF directory (`hix2 serve /path/to/dir`), or pre-packed `.hix2pack` (`hix2 serve /path/to/model.hix2pack`), `hix2` reads `config.json` / `generation_config.json` (or embedded `meta.config_json` in `.hix2pack`) for native `max_position_embeddings`, KV heads, sliding-window/full visit counts, `eos_token_id`, `image_token_id`, and automatically clamps `max_seq_len` and `blocks_per_visit` to `--gpu-memory-utilization` (default `0.90`) of rank-0 VRAM discovered from KFD topology sysfs. Packing embeds the top-32K `mtp.draft_vocab_ids` table inside `model.hix2pack` automatically:

```bash
# Direct HuggingFace Hub launch (auto-download, auto-pack, embedded DSpark 32K vocab, safe prune)
./zig-out/bin/hix2 \
  serve BlivionIaG/Inkling-2-Mini-HI2-3.5bpw \
  --prune-safetensors \
  --gpus 0

# TP=2 across two V620s from pre-packed checkpoint
./zig-out/bin/hix2 \
  serve /models/inkling2-mini-hi2v41.hix2pack \
  --gpus 0,1
```

### Environment-Variable-Driven Container / Systemd Launch

Core deployment settings can be supplied via minimal `HIX2_*` / `HF_*` environment variables with `hix2 serve`:

```bash
KFD_GID="$(stat -c '%g' /dev/kfd)"
DRI_GID="$(stat -c '%g' /dev/dri/renderD128)"
docker run --rm -p 8000:8000 \
  --user "$(id -u):$(id -g)" \
  --device=/dev/kfd --device=/dev/dri \
  --group-add "$KFD_GID" --group-add "$DRI_GID" \
  --ulimit memlock=-1:-1 --security-opt seccomp=unconfined \
  -e HIX2_MODEL=BlivionIaG/Inkling-2-Mini-HI2-3.5bpw \
  -e HIX2_GPUS=0,1 \
  -v "$HOME/.cache/huggingface:/cache/huggingface" \
  ghcr.io/blivioniag/hix2:latest serve --prune-safetensors --kv-cache int8
```

---

## 3. CLI Reference (`serve`, `pack`, `test`, `bench`)

**Precedence:** `CLI flag > environment variable > built-in default`.

### Environment Variables (10 total)

- **Deployment overrides:** `HIX2_MODEL`, `HIX2_HOST`, `HIX2_PORT`, `HIX2_GPUS`, `HIX2_HSACO_DIR`
- **HuggingFace / POSIX:** `HF_HOME`, `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_ENDPOINT`, `HF_HUB_OFFLINE` (plus `HOME`)

### `hix2 serve [<model>]` Options

| CLI Flag | Env Var | Default | Valid Values / Range | Purpose |
|---|---|---:|---|---|
| `<model>` / `--model <spec>` | `HIX2_MODEL` | `null` | `org/repo` \| dir \| `.hix2pack` | Unified model source (`hf://org/repo[@rev]` supported) |
| `--revision <rev>` | — | `main` | branch / tag / commit SHA | HuggingFace revision to resolve |
| `--cache-dir <dir>` | `HF_HOME` | `~/.cache/huggingface` | dir path | Cache root (`/cache/huggingface` in container) for HF snapshots and `.hix2pack` |
| `--hf-token <tok>` | `HF_TOKEN` | `null` | token string | HF Hub auth token (stripped on CDN redirects) |
| `--offline` | `HF_HUB_OFFLINE` | `false` | flag | Resolve only cached `refs/<rev>` snapshot without network |
| `--prune-safetensors` | — | `false` | flag | Delete top-level `*.safetensors` only after `.hix2pack` verifies |
| `--served-model-name <id>` | — | auto | string | Override model ID reported by `/v1/models` and completions |
| `--tokenizer <path>` | — | auto | file path | Override `tokenizer.json` path (else auto-loaded from dir) |
| `--host <ip>` | `HIX2_HOST` | `0.0.0.0` | IPv4 string | HTTP listener bind IP |
| `--port <port>` | `HIX2_PORT` | `8000` | `0..65535` | HTTP listener port |
| `--gpus <csv>` | `HIX2_GPUS` | `0` | `0` or e.g. `4,5` or `4,5,6,7` | Single GPU index or comma-separated TP GPUs (`TP = count`) |
| `--arch <gfx...>` | — | auto | `gfx1030`, `gfx1100`, ... | Restrict runtime GPU arch selection |
| `--backend <name>` | — | `kfd` | `kfd` \| `hip` \| `cpu` | `kfd` (default zero-ROCm HAL), `hip` (profiler/debugger), or `cpu` SIMD |
| `--cpu-isa <isa>` | — | `auto` | `auto` \| `scalar` \| `avx2` \| `avx512` | Select CPU SIMD ISA when `--backend cpu` |
| `--cpu-threads <n>` | — | `0` (`auto`) | integer | Worker threads when `--backend cpu` |
| `--hsaco-dir <dir>` | `HIX2_HSACO_DIR` | auto | dir path | Override `.hsaco` directory (`zig-out/hsaco` or `/opt/hix2/hsaco`) |
| `--max-seq-len <n>` | — | auto-fit | `>= 128` | Max sequence length (auto-fit to VRAM budget) |
| `--max-active-seqs <n>` | — | `8` | `1..64` | Max concurrent active scheduler slots |
| `--kv-cache <mode>` | — | `auto` | `auto` \| `fp16` \| `int8` | KV cache precision (`int8` for Inkling2, `fp16` for Qwen4 when `auto`) |
| `--gpu-memory-utilization <f>` | — | `0.90` | `0.10..0.98` | Fraction of GPU VRAM budget used by auto-sizing |
| `--ram-budget-mb <n>` | — | `0` | MiB | Host RAM offload budget (Inkling2/Qwen4; required `>0` with `--spill-dir` for KV disk spill) |
| `--spill-dir <dir>` | — | `null` | dir path | Parent directory for private per-instance KV/MoE disk spill files (Inkling2/Qwen4; rejected by `lfm3_omni`) |

### `hix2 pack <model-dir> [out.hix2pack]`

Repacks a HuggingFace safetensors directory into a `128 B`-aligned `.hix2pack` file (defaults output to `<model-dir>/model.hix2pack`; pass `--prune-safetensors` to delete verified safetensors).

---

## 4. HTTP/SSE API, Multimodal Media & Prometheus Metrics

### Endpoints

- `GET /health`: returns runtime health JSON (`zero_rocm`, `backend`, `tp_world`, `max_active_seqs`, etc.).
- `GET /metrics`: exports Prometheus counters and gauges (`text/plain; version=0.0.4`).
- `GET /v1/models`: OpenAI-compatible model listing (dynamically returns the resolved HF repo ID, directory/pack name, or `--served-model-name`).
- `POST /v1/completions`: OpenAI text completions (`stream: false | true` SSE).
- `POST /v1/chat/completions`: OpenAI chat completions (`stream: false | true` SSE, multimodal `image_url`, `video_url`, `video`).
- `POST /v1/messages`: Anthropic Messages API (`system`, text + base64 `image` blocks, `stream: false | true` SSE).

### Multimodal Image & Video Inputs

- **JPEG / MJPEG Zero-Copy Path (`auto` when `/dev/dri/renderD*` VCN is available):**
  - Baseline YCbCr 4:2:0 or grayscale JPEG (`image_url`) and MJPEG (`data:video/x-motion-jpeg;base64,...` or `data:video/mjpeg;base64,...` in `video_url` / `video`) skip CPU pixel decode (`vcn.parseJpegHeader` / `vcn.splitMjpegFrames`) and stream through a double-buffered `VcnVisionPool` (2 reusable DRM bitstream/IB/VRAM BO slots with cached `AMDKFD_IOC_IMPORT_DMABUF` mappings and pipelined `VCN_JPEG` + Queue 1 `hix2_vit_nv12_to_cells` dispatch into the 23-block ViT).
- **Non-JPEG / Frame-List / CPU-Fallback Path:**
  - PNG, BMP, and PPM images (and `video_url.frames` / `video.frames` arrays of non-JPEG frame data URIs) decode on host, upload via a reusable `host_pinned` staging buffer, and pack on GPU with the Wave32 `hix2_vit_rgb_to_cells` kernel. If VCN is unavailable on a host without `/dev/dri/renderD*`, image decode falls back cleanly on host.

### Structured HTTP Errors & Disconnect Cancellation

- Malformed JSON / oversized headers (`> MAX_HEADER_BYTES` = 64 KiB): **`400 Bad Request`**
- Payload exceeding `MAX_BODY_BYTES` (64 MiB): **`413 Content Too Large`**
- Corrupt base64 or unsupported image/video payload: **`422 Unprocessable Entity`**
- Execution failure: **`500 Internal Server Error`**
- Mid-stream SSE client disconnect (`EPOLLRDHUP`) immediately cancels the active request slot (`cancelRequest`) and frees its KV/SWA blocks.

### Prometheus Metrics (`GET /metrics`)

- Gauges: `hix2_requests_active`, `hix2_requests_waiting`, `hix2_connections_active`, `hix2_tp_world_size`, `hix2_kv_blocks_free`, `hix2_kv_blocks_total`.
- Counters: `hix2_requests_completed_total`, `hix2_requests_cancelled_total`, `hix2_requests_preempted_total`, `hix2_http_errors_total{code="400|413|422|500"}`, `hix2_radix_hits_total`, `hix2_radix_blocks_evicted_total`, `hix2_prefill_tokens_saved_total`, `hix2_prefill_tokens_computed_total`, `hix2_ragged_steps_total`, `hix2_decode_steps_total`, `hix2_megakernel_steps_total`, `hix2_spec_steps_total`, `hix2_spec_proposed_total`, `hix2_spec_accepted_total`, `hix2_vision_calls_total`, `hix2_vcn_decodes_total`.

---

## 5. Diagnostics & Validation Suites (`test` / `bench`)

Run any diagnostic or benchmark target via `hix2 test <suite...> --gpus <N>` or `hix2 bench <suite...> --gpus <N>`:

| Subcommand / Suite | Purpose | Companion Options |
|---|---|---|
| `test smoke` | KFD doorbell ping, `FWHT-128`, HI2 GEMV | `--backend`, `--gpus`, `--iters` |
| `test layer0` | Single-layer 48-op Inkling-2-Mini parity against CPU FP64 / ref | `--gpus`, `--ref` |
| `test decode` / `test contract` | 48-visit persistent megakernel parity & determinism contract | `--gpus`, `--iters`, `--ref` |
| `test prefill` | Chunked `sdot4` prefill parity & latency | `--gpus`, `--prefill-len`, `--prefill-chunk`, `--ref` |
| `test concurrency` | `c=1..8` batched decode parity vs solo + L3 prefix reuse | `--gpus` |
| `bench attn` | Isolated L3 split-KV Flash-Rel-Attention prefill benchmark | `--gpus`, `--prefill-len`, `--iters` |
| `bench decode-l3` | Isolated `128K` L3 multi-query shared-prefix & DSpark verify benchmark | `--gpus` |
| `test vision` | VCN 3.0/4.0 probe, ViT parity, `rgb_to_cells`, `vcn_jpeg_dmabuf_vit` | `--gpus` |
| `test spec` | CPU FP64, closed-loop lossless DSpark verify (`16/16`) | `--gpus` |
| `bench sched` | Continuous batcher + RadixTree + VRAM prefix snapshots (`TP=1,2,4`) | `--gpus <N\|csv>` |
| `test server` | End-to-end `io_uring` HTTP/SSE loopback test (`10/10` checks) | `--gpus` + serve/model options |
| `test p2p` | Push-only cross-GPU BAR all-reduce + P2P argmax stress test | `--gpus <csv>` |
| `test tp` | Multi-GPU `TP=2,4` synthetic/real decode parity & latency | `--gpus <csv>`, `--model` |
| `test ebpf` | Verify `kfd_watch.bpf.o` ELF, `MEMLOCK`, `vm.compact_unevictable_allowed` | `--gpus` |
| `test loader` | Safetensors + `.hix2pack` + BPE tokenizer self-tests | `--model`, `--tokenizer` |
| `test hf [<org/repo>]` | Verify pure-Zig HF Hub TLS resolution + `config.json` validation | `--revision`, `--cache-dir`, `--hf-token` |
| `test real-inkling2` | Full Inkling-2-Mini HI2 v4.1 real-weight acceptance suite | `--gpus`, `--model`, `--tokenizer`, `--ref` |
| `test qwen4` / `qwen4-e2e` / `qwen4-vision` / `qwen4-megakernel` / `qwen4-tp` | Qwen4 kernel, E2E, VCN vision golden, megakernel & TP suites | `--gpus`, `--golden-dir`, `--model` |
| `test lfm3` / `bench lfm3` / `test vektor1` | LFM3 omni ops + goldens / LFM3 bench (`--profile`) / Vektor-1 CPU SIMD | `--backend`, `--cpu-isa`, `--model`, `--golden-dir` |

---

## 6. Host Requirements & Troubleshooting

- **Zero KFD Evictions (`kfd_evicted_ms_delta=0 ms`):** Configure `RLIMIT_MEMLOCK=unlimited` (e.g. `/etc/security/limits.d/`) and `sysctl -w vm.compact_unevictable_allowed=0`.
- **`io_uring` in Docker (`Operation not permitted` / `ENOSYS`):** Pass `--security-opt seccomp=unconfined` (or a custom seccomp policy permitting `io_uring_setup` / `io_uring_enter`).
- **`/dev/kfd` or `/dev/dri/renderD*` permission denied in container:** Distroless images do not populate `/etc/group` with `video`/`render` names; pass numeric GIDs from the host (`--group-add "$(stat -c '%g' /dev/kfd)" --group-add "$(stat -c '%g' /dev/dri/renderD128)"`).
- **Profiling with `rocprofv3` / `rocgdb`:** Use a native glibc build (`zig build -Doptimize=ReleaseFast`) with `--backend hip` (excluded from static `musl` / distroless builds).
- **Multi-GPU host topology:** Select only matching `gfx1030` V620 indices explicitly via `--gpus` (KFD discovery in [kfd_aql.zig](../src/hal/kfd_aql.zig) filters strictly to `gfx_target_version == 100300`).
