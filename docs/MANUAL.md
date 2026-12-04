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
  --serve BlivionIaG/Inkling-2-Mini-HI2-3.5bpw --prune-safetensors \
  --tp 2 --gpus 0,1 --kv-cache int8
```

Why the container flags are needed:
- `--device=/dev/kfd --device=/dev/dri`: KFD usermode AQL queues and VCN 3.0 `/dev/dri/renderD*` hardware JPEG decode on RDNA2 (RDNA3 uses host CPU image decode until VCN 4.0 support is added).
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
  --pack-model /path/to/Inkling-2-Mini-HI2-3.5bpw \
  --pack-out /tmp/inkling2-mini-hi2v41.hix2pack
```

### Single-Copy HI2 Weights & MoE Prefill Activation Mode (`--moe-prefill-act`)

`hix2` always stores **one** quantized HI2 weight copy (`w_i3`, `w_i4`, `w_i2` in K-first SoA layout) on disk and in VRAM, reclaiming ~10+ GiB compared to maintaining a separate byte-lane-shuffled copy for INT8 prefill. Older dual-copy `.hix2pack` files already on disk remain supported: the loader automatically strips legacy `w_i*_i8` slabs on load (and during TP slicing) while preserving `row_scale_i8` (`4 B/row`).

Both prefill activation paths read that same single weight copy — switchable at `--serve` time with `--moe-prefill-act <int8|fp16>` (`HIX2_MOE_PREFILL_ACT`) and zero repacking or VRAM overhead:

- **`int8` (default):** `hix2_moe_prefill_a8_v8` unpacks `w_i3`/`w_i4`/`w_i2` directly through a 1 KiB shared-memory LUT union (`lds_lut`) into INT8 codebook values and runs fast `v_dot4_i32_i8` (`sdot4`) prefill (`rel_l2=0.000e0` bit-exact to CPU-A8 reference; `cos_sim=0.999357` vs FP16 reference). Decode (`B=1` megakernel and `B=2..64` batched decode) always runs exact FP16 `v_dot2_f32_f16` on the same weights.
- **`fp16`:** Dispatches `hix2_batched_hi2_moe` (W3.5A16 FP16 `v_dot2_f32_f16`) during prefill as well. Eliminates INT8 activation/codebook quantization error during prefill for exact prefill/decode numerical parity at lower prefill throughput and identical VRAM footprint.

### Serve with Auto-Fitted Model Context (`1,048,576` Max)

When serving an HF repo (`--serve <org/repo>`), local HF directory (`--serve /path/to/dir`), or `--pack-file`, `hix2` reads `config.json` / `generation_config.json` (or embedded `meta.config_json` in `.hix2pack`) for native `max_position_embeddings`, KV heads, sliding-window/full visit counts, `eos_token_id`, `image_token_id`, and automatically clamps `max_seq_len` and `blocks_per_visit` to `--gpu-memory-utilization` (default `0.90`) of rank-0 VRAM discovered from KFD topology sysfs. Packing embeds the top-32K `mtp.draft_vocab_ids` table inside `model.hix2pack`, so `--draft-vocab` is only needed to override (`.npy` path) or disable (`full` / `none`) hot-vocab folding:

```bash
# Direct HuggingFace Hub launch (auto-download, auto-pack, embedded DSpark 32K vocab, safe prune)
./zig-out/bin/hix2 \
  --serve BlivionIaG/Inkling-2-Mini-HI2-3.5bpw \
  --prune-safetensors \
  --tp 1 --gpu 0

# TP=2 across two V620s from pre-packed checkpoint
./zig-out/bin/hix2 \
  --serve --pack-file /models/inkling2-mini-hi2v41.hix2pack \
  --tp 2 --gpus 0,1
```

### Environment-Variable-Driven Container / Systemd Launch

Every serving setting can be supplied via `HIX2_*` environment variables with `--serve`:

```bash
KFD_GID="$(stat -c '%g' /dev/kfd)"
DRI_GID="$(stat -c '%g' /dev/dri/renderD128)"
docker run --rm -p 8000:8000 \
  --user "$(id -u):$(id -g)" \
  --device=/dev/kfd --device=/dev/dri \
  --group-add "$KFD_GID" --group-add "$DRI_GID" \
  --ulimit memlock=-1:-1 --security-opt seccomp=unconfined \
  -e HIX2_MODEL=BlivionIaG/Inkling-2-Mini-HI2-3.5bpw \
  -e HIX2_PRUNE_SAFETENSORS=1 \
  -e HIX2_TP=2 \
  -e HIX2_GPUS=0,1 \
  -e HIX2_KV_CACHE=int8 \
  -e HIX2_DENSE_MODE=auto \
  -e HIX2_SPECULATOR=auto \
  -e HIX2_VCN=auto \
  -e HIX2_MAX_ACTIVE_SEQS=16 \
  -e HIX2_MAX_CONNS=64 \
  -v "$HOME/.cache/huggingface:/cache/huggingface" \
  ghcr.io/blivioniag/hix2:latest --serve
```

---

## 3. CLI Flags & `HIX2_*` Environment Variables Reference

**Precedence:** `CLI flag > HIX2_* environment variable > built-in default`.

### Packing, Device & Serving Options

| CLI Flag | Env Var | Default | Valid Values / Range | Purpose |
|---|---|---:|---|---|
| `--serve [<model>]` | — | `false` | optional model arg | Start OpenAI + Anthropic `io_uring` HTTP/SSE server |
| `--model <spec>` | `HIX2_MODEL` | `null` | `org/repo` \| dir \| `.hix2pack` | Unified model source (`hf://org/repo[@rev]` supported) |
| `--revision <rev>` | `HIX2_REVISION` | `main` | branch / tag / commit SHA | HuggingFace revision to resolve |
| `--cache-dir <dir>` | `HIX2_CACHE_DIR` / `HF_HOME` | `~/.cache/huggingface` | dir path | Cache root (`/cache/huggingface` in container) for HF snapshots and `.hix2pack` |
| `--hf-token <tok>` | `HF_TOKEN` | `null` | token string | HF Hub auth token (stripped on CDN redirects) |
| `--offline` | `HF_HUB_OFFLINE` | `false` | flag | Resolve only cached `refs/<rev>` snapshot without network |
| `--prune-safetensors` | `HIX2_PRUNE_SAFETENSORS` | `false` | flag | Delete top-level `*.safetensors` only after `.hix2pack` verifies |
| `--served-model-name <id>` | `HIX2_SERVED_MODEL_NAME` | auto | string | Override model ID reported by `/v1/models` and completions |
| `--test-hf <org/repo>` | — | `null` | `org/repo[@rev]` | Verify HF Hub HTTPS resolution + `config.json` validation |
| `--host <ip>` | `HIX2_HOST` | `0.0.0.0` | IPv4 string | HTTP listener bind IP |
| `--port <port>` | `HIX2_PORT` | `8000` | `0..65535` | HTTP listener port |
| `--pack-file <path>` | `HIX2_PACK_FILE` | `null` | file path | Load `.hix2pack` checkpoint (overrides auto-resolved pack) |
| `--tokenizer <path>` | `HIX2_TOKENIZER` | `null` | file path | Load HuggingFace `tokenizer.json` (else auto-loaded from dir) |
| `--draft-vocab <spec>` | `HIX2_DRAFT_VOCAB` | embedded | `.npy` \| `full` \| `none` | Override or disable embedded DSpark 32K hot-vocab table |
| `--tp <n>` | `HIX2_TP` | `1` | `1`, `2`, `4` | Tensor-parallel world size (single-process P2P) |
| `--gpu <n>` | `HIX2_GPU` | `0` | KFD GPU index (matching `-Dgpu-arch`) | Primary GPU index when `--gpus` is not set |
| `--gpus <csv>` | `HIX2_GPUS` | `null` | e.g. `4,5` or `4,5,6,7` | Explicit comma-separated GPU indices (infers `--tp` if `--tp=1`) |
| `--max-seq-len <n>` | `HIX2_MAX_SEQ_LEN` | model max (`1,048,576`) | `128..1,048,576` | Max sequence length (`4096` for synthetic self-test) |
| `--kv-blocks <n>` | `HIX2_KV_BLOCKS` | auto | `>= 16` | Override physical full-attention KV blocks per visit |
| `--gpu-memory-utilization <f>` | `HIX2_GPU_MEMORY_UTILIZATION` | `0.90` | `0.10..0.98` | Fraction of GPU VRAM budget used by auto-sizing |
| `--kv-cache <mode>` | `HIX2_KV_CACHE` | `int8` | `fp16` \| `int8` | KV cache precision (`int8` = per-32 asymmetric `int8_per32`) |
| `--dense-mode <mode>` | `HIX2_DENSE_MODE` | `auto` | `auto` \| `fp16` \| `w8a16` | Decode dense projections (`auto` = `fp16` for `.hix2pack`, `w8a16` synthetic) |
| `--moe-prefill-act <mode>` | `HIX2_MOE_PREFILL_ACT` | `int8` | `int8` \| `fp16` | MoE prefill activation precision on single-copy HI2 weights (`int8` = fast `sdot4`, `fp16` = exact W3.5A16) |
| `--speculator <mode>` | `HIX2_SPECULATOR` | `auto` | `auto` \| `none` \| `dspark` | Speculative decoder (`auto` enables DSpark if pack carries MTP weights) |
| `--spec-steps <n>` | `HIX2_SPEC_STEPS` | `3` | `1..7` | Initial adaptive DSpark draft length |
| `--vcn <mode>` | `HIX2_VCN` | `auto` | `auto` \| `off` | VCN 3.0 (RDNA2) hardware JPEG/MJPEG decode -> PRIME `dma-buf` -> KFD import (CPU fallback on RDNA3) |
| `--megakernel <toggle>` | `HIX2_MEGAKERNEL` | `on` | `on`/`true`/`1` \| `off`/`false`/`0` | Use persistent 48-visit megakernel for `B=1` greedy decode |
| *(env only)* | `HIX2_MEGA_CTAS` | auto (`simd_count / 2`) | `1..cu_count` | Override persistent megakernel CTA grid size (clamped to detected CU count) |
| `--max-active-seqs <n>` | `HIX2_MAX_ACTIVE_SEQS` | `8` | `1..64` | Max active scheduler request slots (single-pass wide batched decode `B=1..64`) |
| `--max-snapshots <n>` | `HIX2_MAX_SNAPSHOTS` | `16` | `0..128` | Max cached RadixTree prefix snapshot slots (`0` disables snapshots; automatic LRU eviction/recycling) |
| `--prefill-chunk <n>` | `HIX2_PREFILL_CHUNK` | `256` serve / `512` bench | `32..2048` | Max tokens processed per chunked prefill pass |
| `--vision-max-cells <n>` | `HIX2_VISION_MAX_CELLS` | `1024` pack / `128` synth | `16..16384` | Preallocated ViT `40x40` cell capacity per request |
| `--vision-max-images <n>` | `HIX2_VISION_MAX_IMAGES` | `32` pack / `16` synth | `1..256` | Max image/video frames encoded per multimodal request |
| `--max-conns <n>` | `HIX2_MAX_CONNS` | `32` | `1..1024` | Max concurrent `io_uring` HTTP socket slots |
| `--max-body-mb <n>` | `HIX2_MAX_BODY_MB` | `64` | `1..512` | Max HTTP request payload size in MiB (excess returns `413`) |
| `--max-header-kb <n>` | `HIX2_MAX_HEADER_KB` | `64` | `4..1024` | Max HTTP header size in KiB (excess returns `400`) |
| `--hsaco-dir <dir>` | `HIX2_HSACO_DIR` | auto | dir path | Override `.hsaco` directory (`zig-out/hsaco` or `/opt/hix2/hsaco`) |
| `--backend <name>` | `HIX2_BACKEND` | `kfd` | `kfd` \| `hip` | `kfd` (default zero-ROCm HAL) or `hip` (native-only `rocprof`/`rocgdb`) |
| `--pack-model <dir>` | — | `null` | dir path | Repack HuggingFace safetensors directory into `.hix2pack` |
| `--pack-out <path>` | — | `/tmp/inkling2-mini-hi2v41.hix2pack` | file path | Destination path for `--pack-model` |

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

- **JPEG / MJPEG Zero-Copy Path (`--vcn auto`, default):**
  - Baseline YCbCr 4:2:0 or grayscale JPEG (`image_url`) and MJPEG (`data:video/x-motion-jpeg;base64,...` or `data:video/mjpeg;base64,...` in `video_url` / `video`) skip CPU pixel decode (`vcn.parseJpegHeader` / `vcn.splitMjpegFrames`) and stream through a double-buffered `VcnVisionPool` (2 reusable DRM bitstream/IB/VRAM BO slots with cached `AMDKFD_IOC_IMPORT_DMABUF` mappings and pipelined `VCN_JPEG` + Queue 1 `hix2_vit_nv12_to_cells` dispatch into the 23-block ViT).
- **Non-JPEG / Frame-List Path (`--vcn off` or PNG/BMP/PPM):**
  - PNG, BMP, and PPM images (and `video_url.frames` / `video.frames` arrays of non-JPEG frame data URIs) decode on host, upload via a reusable `host_pinned` staging buffer, and pack on GPU with the Wave32 `hix2_vit_rgb_to_cells` kernel. With `--vcn off`, baseline JPEG/MJPEG inputs return `Unsupported` (no CPU software JPEG decoder is shipped).

### Structured HTTP Errors & Disconnect Cancellation

- Malformed JSON / oversized headers (`> --max-header-kb`): **`400 Bad Request`**
- Payload exceeding `--max-body-mb`: **`413 Content Too Large`**
- Corrupt base64 or unsupported image/video payload: **`422 Unprocessable Entity`**
- Execution failure: **`500 Internal Server Error`**
- Mid-stream SSE client disconnect (`EPOLLRDHUP`) immediately cancels the active request slot (`cancelRequest`) and frees its KV/SWA blocks.

### Prometheus Metrics (`GET /metrics`)

- Gauges: `hix2_requests_active`, `hix2_requests_waiting`, `hix2_connections_active`, `hix2_tp_world_size`, `hix2_kv_blocks_free`, `hix2_kv_blocks_total`.
- Counters: `hix2_requests_completed_total`, `hix2_requests_cancelled_total`, `hix2_requests_preempted_total`, `hix2_http_errors_total{code="400|413|422|500"}`, `hix2_radix_hits_total`, `hix2_radix_blocks_evicted_total`, `hix2_prefill_tokens_saved_total`, `hix2_prefill_tokens_computed_total`, `hix2_ragged_steps_total`, `hix2_decode_steps_total`, `hix2_megakernel_steps_total`, `hix2_spec_steps_total`, `hix2_spec_proposed_total`, `hix2_spec_accepted_total`, `hix2_vision_calls_total`, `hix2_vcn_decodes_total`.

---

## 5. Diagnostics & Validation Suites

Run any diagnostic target directly with `./zig-out/bin/hix2 --gpu <N> ...`:

| Flag | Purpose | Companion Options |
|---|---|---|
| `--smoke` | KFD doorbell ping, `FWHT-128`, HI2 GEMV, KFD vs HIP parity | `--backend`, `--gpu`, `--iters`, `--ref` |
| `--test-layer0` | Single-layer 48-op Inkling-2-Mini parity against CPU FP64 / ref | `--gpu`, `--ref` |
| `--test-decode` | 48-visit persistent megakernel parity & multi-context sweep | `--gpu`, `--iters`, `--ref`, `--contract` |
| `--contract` | Determinism repeat, `M=1` vs `M=2` split-KV, `128K` needle parity | combine with `--test-decode` |
| `--test-prefill` | Chunked `sdot4` prefill parity & latency | `--gpu`, `--prefill-len`, `--prefill-chunk`, `--ref` |
| `--concurrency` | `c=1..8` batched decode parity vs solo + L3 prefix reuse | `--gpu` |
| `--bench-attn` | Isolated L3 split-KV Flash-Rel-Attention prefill benchmark | `--gpu`, `--prefill-len`, `--iters` |
| `--bench-decode-l3` | Isolated `128K` L3 multi-query shared-prefix & DSpark verify benchmark | `--gpu` |
| `--vision` | VCN 3.0 probe, ViT parity, 23L Queue 1 bench, `rgb_to_cells`, `vcn_jpeg_dmabuf_vit`, Gate V4 VCN vs CPU ingest | `--gpu` |
| `--test-spec [dspark]` | CPU FP64, closed-loop lossless verify (`16/16`), draft latency sweep | `--gpu`, `--draft-vocab` |
| `--bench-sched` | Continuous batcher + RadixTree + VRAM prefix snapshots (`TP=1,2,4`) | `--gpu` or `--tp <2\|4> --gpus <csv>` |
| `--test-server` | End-to-end `io_uring` HTTP/SSE loopback test (`10/10` checks, KV leak check) | `--gpu` / `--tp` + all server/engine flags |
| `--test-p2p` | Push-only cross-GPU BAR all-reduce + P2P argmax stress test | `--tp <2\|4> --gpus <csv>` |
| `--test-tp` | Multi-GPU `TP=2,4` synthetic/real decode parity & latency | `--tp <2\|4> --gpus <csv>`, `--pack-file` |
| `--test-ebpf` | Verify `kfd_watch.bpf.o` ELF, `MEMLOCK`, `vm.compact_unevictable_allowed`, `vmstat` | `--gpu` |
| `--test-loader` | Safetensors + `.hix2pack` + BPE tokenizer self-tests | `--model-dir`, `--tokenizer` |
| `--test-hf <org/repo>` | Verify pure-Zig HF Hub TLS resolution + `config.json` validation without weight downloads | `--revision`, `--cache-dir`, `--hf-token` |
| `--test-real-inkling2` | Full Inkling-2-Mini HI2 v4.1 real-weight acceptance suite | `--gpu`, `--model` / `--pack-file`, `--tokenizer`, `--draft-vocab`, `--ref` |

---

## 6. Host Requirements & Troubleshooting

- **Zero KFD Evictions (`kfd_evicted_ms_delta=0 ms`):** Configure `RLIMIT_MEMLOCK=unlimited` (e.g. `/etc/security/limits.d/`) and `sysctl -w vm.compact_unevictable_allowed=0`.
- **`io_uring` in Docker (`Operation not permitted` / `ENOSYS`):** Pass `--security-opt seccomp=unconfined` (or a custom seccomp policy permitting `io_uring_setup` / `io_uring_enter`).
- **`/dev/kfd` or `/dev/dri/renderD*` permission denied in container:** Distroless images do not populate `/etc/group` with `video`/`render` names; pass numeric GIDs from the host (`--group-add "$(stat -c '%g' /dev/kfd)" --group-add "$(stat -c '%g' /dev/dri/renderD128)"`).
- **Profiling with `rocprofv3` / `rocgdb`:** Use a native glibc build (`zig build -Doptimize=ReleaseFast`) with `--backend hip` (excluded from static `musl` / distroless builds).
- **Multi-GPU host topology:** Select only matching `gfx1030` V620 indices explicitly via `--gpus` (KFD discovery in [kfd_aql.zig](../src/hal/kfd_aql.zig) filters strictly to `gfx_target_version == 100300`).
