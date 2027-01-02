# hix2

Bare-metal Zig 0.17.1 inference engine for AMD RDNA1/2 GPUs (`gfx1011`, `gfx1030`), experimental RDNA3 (`gfx1100`), Apple Silicon Metal 4 / NAX (`hix2-kir-metal`), and CPU SIMD (`AVX-512` / `AVX2` / `NEON`), with no ROCm runtime required on Linux.
Serves text, vision, video, audio, speech, context-pruning, and decision models over OpenAI, Anthropic, Spotlight (`/v1/spotlight`), and System One Decision (`/v1/decisions`, `/v1/systemone`, `/alpha/decisions`) HTTP/SSE APIs for coding and agentic harnesses.

## Highlights

- **No ROCm runtime:** Talks directly to Linux `/dev/kfd` and ships as a `17 MB` static binary or `28.9 MB` distroless image.
- **Fast native execution:** Ahead-of-time Wave32 `HIX2-KIR` kernels, persistent decode megakernels, zero-eager AQL graphs, P2P `TP=1, 2, 4, 8`, unified `PP=N` / `TP×PP` (`PpCoordinator`), and Metal 4 / NAX (`M4 Pro`, `M5 Ultra`).
- **Quantization:** **`FITQ 2.0`** + **`HI2 v7.0`** (`HI2BLOB7`, preserving vision + MTP/speculator weights) as primary formats; `FITQ 1.x` compat folded into unified `fitq2` KIR, canonical **`HI4`**, `TrellisMX`, `GGUF`, legacy `HI2 v4.1/v5/v6` loading, and `EXLR8 v5` (isolated kernels/loader/tests only).
- **Speculation:** Unified `SpeculatorDriver` across `MTP`, `DFlash-2`, `DFly2.1`, `DSpark`, `DSpine2`, and `SoloSpec` + `LiteTree`.
- **Caching, steering & hardware media:** RadixTree prefix caching, rotated **`HI2-KV`** (`--kv-cache hi2-8b|hi2-6b|hi2-5b|hi2-4b|hi4-kv` across `DeepSeek-V4.1`, `Qwen4`, `Mistral-5`, `Inkling-2`, `Muse-Glimmer-1.5`, and `LFM3-Omni-2B`), clean-room `O(1)` `KirKvO1` KV-cache, NVMe/RAM MoE offload, unified `GLP v1–v5` + native Activation-Space Programming (ASP), AMD VCN 3.0/4.0, and Apple Silicon `VideoToolbox` / `ImageIO` / `IOSurface` zero-copy vision.
- **Tokenizer, CPU SIMD & tooling:** Native `tiktoken.model` BPE discovery (fail-closed `MissingTokenizer`), `--backend cpu` (`AVX-512` / `AVX2` / `NEON`), `hix2 init-config <omp|freehand|pi|opencode>`, `hix2 tune-experts`, `hix2 quality`, opt-in `--profile` / `/debug/profile`, and zero-overhead eBPF KFD watchdog.
- **v0.7.0 modules:** `ACE-Music-V1-Flash` runs through `hix2 music` and `/v1/audio/generations` as a CPU reference pipeline with placeholder embedding and PCM synthesis; `minimax_h3` video generation with `hw_encode` runs through `hix2 video` as a CPU reference path; `XGrammar-2` mask engine (`response_format` and constrained `tool_choice` return HTTP 501 until wired), `LeanAttention` Stream-K, `nvme_pager` direct storage, and `EXLR8 v5` remain test/library paths.

## Architecture

![hix2 architecture: OpenAI/Anthropic clients reach the io_uring HTTP server and continuous batch engine, which own the RadixTree and paged KV caches, DSpark speculator, P2P TP group and eBPF KFD watchdog before the KFD AQL device HAL dispatches Wave32 .hsaco kernels and VCN media decode in one process without ROCm](docs/assets/hix2-architecture-light.svg#gh-light-mode-only)
![hix2 architecture: OpenAI/Anthropic clients reach the io_uring HTTP server and continuous batch engine, which own the RadixTree and paged KV caches, DSpark speculator, P2P TP group and eBPF KFD watchdog before the KFD AQL device HAL dispatches Wave32 .hsaco kernels and VCN media decode in one process without ROCm](docs/assets/hix2-architecture-dark.svg#gh-dark-mode-only)

Component layout, execution flow, caches, speculators, and media pipelines are documented in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Models & Hardware

| Model | Quant | GPU | Notes |
|---|---|---|---|
| **DeepSeek-V4.1** | `FITQ 2.0`, `HI2 v6.x`, `TrellisMX`, native `MXFP4` / `MXFP8` | RDNA2, RDNA3 (exp.) (`TP=1, 2, 4, 8`), Metal (`M5 Ultra`) | Text, NVMe Engrams, `DSpine2`, `DSpark`, Wave32 MLA Spotlight; CPU `pack`/tests |
| **Hy4.1-Flash-INT4** | `INT4` g128 + `FP8` E4M3 (`compressed-tensors`) | RDNA2 (`TP=1, 2, 4, 8`; `TP=4`/`EP=4` primary) | Text, disk-Engram (`0 GiB` VRAM), `DFly2.1` |
| **Mistral-5-Nano** (`95B-A7B`) | `FITQ 2.0`, `HI2 v6.2`, `MXFP4` | RDNA2, RDNA3 (exp.) (`TP=1, 2, 4`, `PP=N`), Metal (`M5 Ultra`) | Text, Image (Pixtral), `MTP`, `KirKvO1`, Spotlight |
| **Muse-Glimmer-1.5** (`30B`) | `HI2 v7.0`, `FITQ 2.0` (`FITQ 1.x` compat) | RDNA1/2, RDNA3 (exp.) (`TP=1..N`, `PP=N`, `TP×PP`), Metal (`M5 Ultra`) | Text, `DFlash-2`, `SoloSpec`, `KirKvO1`, Spotlight |
| **Qwen4** | `HI2 v7.0`, `FITQ 2.0` (`FITQ 1.x` compat), `GGUF IQ4` (legacy `HI2 v5/v6`) | RDNA1/2, RDNA3 (exp.) (`TP=1, 2, 4`, `PP=N`, `--pd-local`), Metal (`M5 Ultra`) | Text, Image, MJPEG; `MTP` / `DFlash-2` / `SoloSpec` + `LiteTree`, Spotlight *(Metal: text + MTP + `HI2-KV`, no vision/Spotlight)* |
| **Inkling-2-Mini** | `HI2 v7.0`, `FITQ 2.0`, legacy `HI2 v4.1` | RDNA1/2, RDNA3 (exp.) (`TP=1, 2, 4`, `PP=N`), Metal (`M5 Ultra`) | Text, Image, MJPEG, `DSpark`, Spotlight |
| **LFM3-Omni / LFM3-2B** | `FP16`, `HI2 v7.0`, `FITQ 2.0`, canonical `HI4` | RDNA1/2 (incl. `gfx1036` APU), RDNA3 (exp.), Metal (1 GPU) | Text, Image, Video, Audio, Speech; `256K` SWA, `SoloSpec`, Spotlight; CPU `serve`/test |
| **LiquidAI `d1-Omni-2B` / `d1-2B`** | `FP16` | RDNA1/2, RDNA3 (exp.), Metal (1 GPU) | Text, Image, Video, Audio (`d1-Omni-2B`); `/v1/decisions`; CPU `serve`/test |
| **`ctxprune-small`** (ModernBERT) | Unquantized | CPU SIMD (auto) | Text; `/v1/spotlight`; CPU `serve`/test |

- **RDNA1 (`gfx1011`, supported):** `4×` / `2×` V520/BC-160 — `Qwen4` (`TP=4`/`TP=2`/`--pd-local` `262K`), `Inkling-2-Mini` (`TP=4`/`TP=2` `262K`), `Muse-Glimmer-1.5` (`TP=4`/`PP=N`), `LFM3`, `d1`, plus `GGUF`/`FITQ` MoE offload.
- **RDNA2 (`gfx1030`–`gfx1036`, supported):** Radeon PRO V620 (`TP=1, 2, 4, 8`, L3 RAST, VCN 3.0) and unified-GTT RDNA APUs (`gfx1036`).
- **RDNA3 (`gfx1100`–`gfx1103`, experimental):** RX 7900 XTX / W7800 (WMMA prefill/ViT, L3 RAST, VCN 4.0); offline `gfx1100` ISA gates run in CI, and live hardware validation is tracked in [#980](https://github.com/BlivionIaG/hix2/issues/980).
- **Apple Silicon & CPU:** Metal 4 / NAX (`M4 Pro`, `M5 Ultra`) with `HI2-KV` parity and `VideoToolbox` / `ImageIO` / `IOSurface` vision; `--backend cpu` SIMD (`AVX-512` / `AVX2` / `NEON`) on Linux and macOS.
- **Formats & runtime modules:** `FITQ 2.0` + `HI2 v7.0` (`HI2BLOB7`) are the primary quant formats (`FITQ 1.x` compat lives inside unified `hix2_kir_fitq2.h`; legacy `HI2 v4.1/v5/v6` checkpoints remain loadable where supported). `EXLR8 v5` ships isolated HIP/Metal kernels, loader, and CPU oracle tests (`src/loader/exlr8.zig`, `kernels/{hip,metal}/quant/exlr8_*`) with no model runner wiring yet. All 6 chat families support native tool calling & reasoning round-trips with unified JSON tool-call recovery.

## Quick Start

### Homebrew (`v0.6.16`)

```bash
brew tap BlivionIaG/hix2
brew install hix2
```

Installs prebuilt `v0.6.16` binaries for Linux `x86_64` AMD RDNA1/2 (experimental RDNA3, zero ROCm runtime) and Apple Silicon macOS `arm64` Metal 4 (`--hsaco-dir` / `metallib` injected automatically).

### Container

```bash
KFD_GID="$(stat -c '%g' /dev/kfd)" && DRI_GID="$(stat -c '%g' /dev/dri/renderD128)"
docker run --rm -p 8000:8000 --user "$(id -u):$(id -g)" \
  --device=/dev/kfd --device=/dev/dri --group-add "$KFD_GID" --group-add "$DRI_GID" \
  --ulimit memlock=-1:-1 --security-opt seccomp=unconfined \
  -v "$HOME/.cache/huggingface:/cache/huggingface" \
  ghcr.io/blivioniag/hix2:latest \
  serve BlivionIaG/Inkling-2-Mini-HI2-v7-3.75bpw --gpus 0,1 --tp 2 --host 0.0.0.0 --port 8000
```

`:latest` ships kernels for `gfx1011,gfx1030,gfx1100` (Linux `x86_64`, `RLIMIT_MEMLOCK=unlimited`).

### Build from Source

```bash
zig build -Doptimize=ReleaseFast                 # auto-detect arch, or -Dgpu-arch=both
zig build isa-audit && zig build cpu-isa-audit
zig build test --summary all
zig build test-hal                               # or test-{mem,sched,spec,kir,pd} for fast subsystem loops
```

### Serve & Query

Auto-sizing defaults to `--gpu-memory-utilization 0.94` (override for tighter or wider VRAM budgets). Lossless `--kv-cache fp16` is the default (`--kv-cache hi2-8b` / `int8` are opt-in).

```bash
# Mistral-5-Nano (TP=4, 262K, lossless fp16 KV, MTP)
./zig-out/bin/hix2 serve /path/to/Mistral-5-Nano-FITQ2-3.15bpw --gpus 0,1,2,3 --max-seq-len 262144

# DeepSeek-V4.1 (FITQ 2.0 TP=4 offload with near-lossless hi2-8b KV, or Apple Silicon Metal)
./zig-out/bin/hix2 serve Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw --gpus 0,1,2,3 --kv-cache hi2-8b --max-seq-len 262144
./zig-out/bin/hix2 serve BlivionIaG/DeepSeek-V4.1-Flash-1214-HI2-2.8bpw --max-seq-len 262144 --speculator auto

# Qwen4 (HI2 v7.0, FITQ 2.0, or .gguf directly)
./zig-out/bin/hix2 serve BlivionIaG/Qwen4-35B-A3B-HI2-v7-3.75bpw --gpus 0 --max-seq-len 262144

# Spotlight (/v1/spotlight, auto CPU SIMD) and Decision (/v1/decisions)
./zig-out/bin/hix2 serve darioooooo0o/ctxprune-small --cpu-threads 8 --port 8000
./zig-out/bin/hix2 serve LiquidAI/d1-Omni-2B --gpus 0 --port 8000
```

```bash
# Match "model" to the active id returned by GET /v1/models
curl -s http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"Qwen4-35B-A3B-HI2-v7-3.75bpw","max_tokens":64,"messages":[{"role":"user","content":"Hello hix2"}]}'
```

Subcommands: `serve`, `router` (see `hix2 router --help` for `--worker` flags), `pack`, `test`, `bench`, `quality`, `tune-experts`, `init-config`. See [docs/MANUAL.md](docs/MANUAL.md) and [docs/HARNESSES.md](docs/HARNESSES.md) for all flags, harness setup, and endpoints.

## Headline Performance

All AMD runs below are verified with `0B` register scratch, `0 ms` KFD evictions (`kfd_evicted_ms_delta=0`), needle verification passing through the highest tested context tier, and zero ROCm libraries loaded. Radeon PRO V620 (`gfx1030`) runs are measured within a fixed `175 W` power cap.

| Model & Quant | Hardware | Decode (`c=1` `math / code`, `c=4`) | Cold Prefill (`64K–262K`) |
|---|---|---:|---:|
| **Mistral-5-Nano** (`FITQ 2.0` `3.15bpw`, `fp16` KV, `262K`) | `4×` V620 (`gfx1030`, `175 W`, `TP=4`, MTP `k=3`) | `112.3 / 115.3 tok/s` (`82.6 / 84.0` off; `c=4` `181.9` agg; `99.5` @ `64K`) | `5,063 / 4,568 / 4,000 / 3,718 tok/s` (`64K–256K`) |
| **DeepSeek-V4.1** (`FITQ 2.0`, `hi2-8b` `lb12` KV, `262K`) | `4×` V620 (`gfx1030`, `175 W`, `TP=4` offload, `DSpine2`) | `33.2 / 32.3 tok/s` (`28.6` @ `64K`, `24.3` @ `252K`) | `1,537 / 1,490 / 1,458 / 1,480 tok/s` (`64K–252K`; `fp16` `1,505 / 1,457` @ `64K / 200K`) |
| **DeepSeek-V4.1** (`HI2 v6.2` `2.8bpw`, `fp16` KV, `262K`) | Apple M5 Ultra (Metal 4, NVMe Engrams, `DSpark`) | `42.9 / 36.9 tok/s` (`37.0 / 37.0` off) | `1,504 / 1,361 / 1,225 / 1,144 tok/s` (`64K–256K`) |
| **Inkling-2-Mini** (`HI2 v7.0` `3.75bpw`, `fp16` KV, `180K`) | `4×` V520 (`gfx1011`, `TP=4`, `DSpark`) | `76.3 / 89.7 tok/s` (`74.0` @ `67K`, `49.4` @ `129K`) | `1,645 / 1,396 / 1,273 tok/s` (`67K / 129K / 169K`) |
| **Inkling-2-Mini** (`HI2 v7.0` `3.75bpw`, `int8` KV, `262K`) | `4×` V520 (`gfx1011`, `TP=4`, `DSpark`) | `78.0 / 88.4 tok/s` (`c=4` `100.6` agg; `73.3` @ `67K`) | `1,705 / 1,481 / 1,291 / 1,211 tok/s` (`67K–246K`) |
| **Inkling-2-Mini** (`HI2 v7.0` `3.75bpw`, `int8` KV, `262K`) | `2×` V620 (`gfx1030`, `175 W`, `TP=2`, `DSpark` / off) | `38.1 / 33.1 tok/s` (`32.0 / 32.2` off; `c=2` `59.6` off) | `2,561 / 2,172 / 1,852 / 1,669 tok/s` (`64K–252K`) |
| **Qwen4-35B-A3B** (`FITQ 2.0` `3.75bpw`, `fp16` KV, `262K`) | Apple M5 Ultra (Metal 4 / NAX, MTP / off) | `267.7 / 233.7 tok/s` (`c=4` `386.6` agg; `138.9` @ `64K` off) | `8,000 / 7,824 / 7,545 / 7,342 tok/s` (`64K–262K`; `8,433 / 7,668` off) |
| **Qwen4-35B-A3B** (`HI2 v7.0` `3.75bpw`, `fp16` KV, `262K`) | `4×` V620 (`gfx1030`, `175 W`, `TP=4`, no-spec) | `74.4 / 75.9 tok/s` (`c=4` `138.5` agg; `52.9` @ `64K`) | `6,686 / 6,369 / 6,096 / 5,920 tok/s` (`64K–262K`) |
| **Qwen4-35B-A3B** (`HI2 v7.0` `3.75bpw`, `262K`) | RX 7900 XTX (`gfx1100`, MTP) | `263.6 / 162.3 tok/s` (`c=4` `96.9` agg; `214.0` @ `64K`, `208.0` @ `256K`) | `4,722 / 4,635 / 4,554 / 4,497 tok/s` (`64K–256K`; `chunk=1536` up to `5,452 / 5,157`) |
| **Qwen4-35B-A3B** (`HI2 v7.0` `3.75bpw`, `262K`) | `4×` V520 (`gfx1011`, `TP=4`, MTP) | `185.1 / 137.6 tok/s` (`148.9` @ `64K`, `152.5` @ `256K`) | `2,793 / 2,648 / 2,491 / 2,404 tok/s` (`64K–256K`; `int8` `3,745 / 3,195` @ `85K / 259K`) |
| **Muse-Glimmer-1.5** (`HI2 v7.0` `3.07bpw`, `int8` KV, `200K`) | `4×` V520 (`gfx1011`, `TP=4`, no-spec) | `63.9 tok/s` (`c=4` `82.6` agg; `54.2` @ `64K`, `44.2` @ `200K`) | `706 / 545 tok/s` (`64K / 200K`) |
| **Muse-Glimmer-1.5** (`HI2 v7.0`, `fp16` KV, `262K`) | Apple M5 Ultra (Metal 4 / NAX, no-spec) | `40.0 tok/s` (`35.7` @ `66K`, `32.4` @ `141K`) | `884 / 715 tok/s` (`66K / 141K`) |
| **LFM3-1.7B** (`HI2-KV` `hi2-8b`, `69K`) | Apple M5 Ultra (Metal 4 / NAX, no-spec) | `72.7 tok/s` (`69K`) | `7,502 tok/s` (`69K`) |
| **LFM3-Omni-2B** (`FP16`, `128K`) | RX 7900 XTX (`gfx1100`, no-spec) | `238.9 / 238.9 tok/s` | `7,543 tok/s` (`64K`) |

Decode pairs report sustained `c=1` `math512 / code512` (`math700 / code512` on `DeepSeek-V4.1` `TP=4`); `off` denotes `--speculator none`. On `Mistral-5-Nano` `TP=4`, decode numbers come from `#953` and prefill tiers from `#949`/`#951` (`v0.6.16`), with `#954` cutting `dsa_mqa_prefill_f16` an additional `1.51×` (`-505 ms` at `64K`). On `Qwen4-35B-A3B` (`RX 7900 XTX`, `chunk=1536`), `FITQ 2.0` (`#518`) measures `5,432 / 5,311 / 5,216 / 5,142 tok/s` (`64K–256K`) and `151.4 / 127.7 tok/s` decode; on `M5 Ultra` (`#829`), `hi2-8b` KV reaches `8,166 / 7,489 tok/s` (`64K / 262K`). Full receipts, speech/vision/APU (`gfx1036`) results, concurrency tables, needle checks, and methodology: [docs/BENCHMARKS.md](docs/BENCHMARKS.md) · [BENCHMARKING.md](BENCHMARKING.md).

## Docs

Full directory map: [docs/README.md](docs/README.md)

- [MANUAL.md](docs/MANUAL.md) · [ENV_VARS.md](docs/ENV_VARS.md) — CLI flags, `HIX2_*` env vars, API endpoints, and troubleshooting
- [HARNESSES.md](docs/HARNESSES.md) — Coding & agentic harnesses setup, `hix2 init-config`, and 6-family tool/reasoning syntax
- [ARCHITECTURE.md](docs/ARCHITECTURE.md) — `DeviceHAL` (`/dev/kfd` AQL, Metal 4/NAX, CPU SIMD), `hix2-kir`, `KirKvO1`, caches, and media
- [BENCHMARKS.md](docs/BENCHMARKS.md) · [TESTED_MODELS.md](docs/TESTED_MODELS.md) · [BENCHMARKING.md](BENCHMARKING.md) — Full receipts, tested HF models & hardware matrix, and benchmark standard
- [guides/spotlight-and-decisions.md](docs/guides/spotlight-and-decisions.md) · [architecture/spotlight.md](docs/architecture/spotlight.md) — `/v1/spotlight` and `/v1/decisions`
- [specs/kir.md](docs/specs/kir.md) · [specs/hi2-kv-multimode.md](docs/specs/hi2-kv-multimode.md) · [guides/kir-portability.md](docs/guides/kir-portability.md) · [KIR_GLP_V3_V4_SPEC.md](docs/KIR_GLP_V3_V4_SPEC.md) — HIX2-KIR IR, `HI2-KV`, RDNA1/2/3 portability, and GLP v1–v5 / ASP
- Quantization specs (`BlivionIaG/hi2`): [hi2-v7.md](https://github.com/BlivionIaG/hi2/blob/main/docs/specs/hi2-v7.md) · [hi4.md](https://github.com/BlivionIaG/hi2/blob/main/docs/specs/hi4.md)
- [ISA Quick Refs](docs/isa/README.md): [RDNA1](docs/isa/rdna1.md) · [RDNA2](docs/isa/rdna2.md) · [RDNA3](docs/isa/rdna3.md) · [RDNA3.5 (future ref)](docs/isa/rdna35.md)
- [CONTRIBUTING.md](CONTRIBUTING.md) · [AGENTS.md](AGENTS.md)

## Credits & License

Credits: **GLP v1–v4** by Matthieu Suiche & Duncan Ogilvie ([`weightle.ss`](https://github.com/msuiche/weightless)) · **FITQ** by Morrowmake & contributors · **MoE Token-Alpha** by Ebing & Glavaš (`arXiv:2612.13386`).

Licensed under [Apache 2.0](LICENSE), except [`ebpf/kfd_watch.bpf.c`](ebpf/kfd_watch.bpf.c) (`GPL-2.0-only`).
