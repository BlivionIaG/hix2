# `hix2` Architecture Reference: Bare-Metal RDNA2 / RDNA3 Inference Engine

- **Status:** RDNA2 qualified on `par1-cs25` (`gfx1030`, `TP=1, 2, 4`, VCN 3.0 zero-copy media, Zero-ROCm Distroless); RDNA3 experimental (`gfx1100`–`gfx1103`, compute/decode/prefill/DSpark and VCN 4.0 zero-copy media verified on RX 7900 XTX `gfx1100`)
- **Target Hardware:** AMD RDNA2 (`gfx1030`–`gfx1036`, e.g., Radeon PRO V620 on `par1-cs25`, `TP = 1, 2, 4`) and RDNA3 (`gfx1100`–`gfx1103`, e.g., RX 7900 XTX)
- **Target Model & Quantization:** `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`, full multimodal Vision + Text + DSpark/MTP) quantized with `BlivionIaG/hi2` v4.0/v4.1 (`hi2v4_*`)
- **Host Stack:** Zig `0.17.1` (`.dependencies = .{}`) + AMD `clang 23` / `llvm-mc` / `ld.lld` (`.s` ISA + minimal HIP-C++ -> `.hsaco`) + C eBPF probes

---

## 1. Executive Summary & Design Philosophy

**Less is more. Zero framework intermediates.**

`hix2` is a ground-up, single-binary inference engine built specifically for AMD RDNA2 (`gfx1030`) silicon and the `HI2 v4.1` + `Inkling-2-Mini` workload. Existing serving stacks (`vLLM` + `PyTorch` + `HIP-CLR` + `rocBLAS` + `RCCL` + `Triton` + multi-process Python workers) impose massive control-plane and memory-traffic taxes:

- ~1,000–1,400 kernel launches per decode token across 48 layer visits, incurring host Python/C++/HIP dispatch jitter and cross-rank skew.
- Multi-process TP (`TP=2/4`) forcing IPC handles, ZMQ/TCP coordination, and `RCCL` host-enqueue overhead.
- Uncontrolled L2 and 128 MiB Infinity Cache (MALL/LLC) pollution from general-purpose GEMM/attention kernels that do not distinguish cold streamed MoE weights from hot looped-core weights and KV blocks.
- Intermediate global VRAM writes between fused mathematical stages (`AttnRes -> MessageGate -> RMSNorm`, `Q/K/V -> Sconv -> KV`, `SwiGLU -> FWHT-128 -> down_proj -> P2P push`).

`hix2` strips out **Python, PyTorch, vLLM, rocBLAS, hipBLASLt, RCCL, Triton, Vulkan/RADV, and (on the primary HAL) the entire ROCm userspace runtime**. The host binary executes in Zig 0.17 with compile-time-enforced zero-allocation hot paths, talks directly to `/dev/kfd` and `/dev/dri/renderD*`, manages `TP = 1, 2, 4` from **a single OS process**, and drives static offline-compiled `gfx1030` `.hsaco` code objects containing hand-tuned AMDGCN RDNA2 assembly.

### Non-Negotiable Invariant: Never Trade Quality for Speed

> **WE MUST NOT TRADE QUALITY FOR SPEED.** Every optimization in `hix2`—from AMDGCN assembly down to speculative verification and HTTP serving—must preserve mathematical, numerical, and distributional fidelity. Speedups that degrade perplexity, KL divergence, greedy token exactness, vision accuracy, or sampling distribution are unconditionally rejected.

- **Exact Accumulation & Precision Rules:**
  - **FP32 accumulation everywhere:** `v_dot2_f32_f16` and `v_dot4_i32_i8` (`sdot4`) accumulate in FP32/INT32->FP32; `RMSNorm`, `AttnRes` (`block_states`), `MessageGate`, attention softmax/log-scaling, `StaticSconv`/`DynamicSconv`, `DSpark` Markov recurrence, and final logit softcapping (`30.0`) run in **FP32**.
  - **Deterministic TP reduction:** Cross-rank all-reduce sums in strict fixed **`rank 0 -> 1 -> ... -> W-1` FP32 order** across all 48 layer visits so `TP=2,4` never suffer ULP drift or rank divergence.
  - **Exact `DSpark` & `Vision` numerics:** DSpark target taps (visits `5, 23, 41` + final norm) are captured as **bf16 bits** (matching DSpark's training precision without fp16 overflow); speculative verification uses **100% mathematically lossless** Leviathan/Chen rejection sampling (`0` distribution drift); ViT preserves `clip_bf16` / `exact` pixel normalization and FP32 residual streams.
  - **Exact `HI2 v4.1` semantics:** Full `col_off` / `act_offset` 128-tile alignment on `intermediate_size = 1152` across `TP = 1, 2, 4`, exact `2+1` sign-magnitude INT3 / QAD `cb2`/`cb3`/`cb4` tables, and zero shortcuts in `FWHT-128`.
- **Mandatory Acceptance Gate:** Every new kernel or runtime path must pass bit-exact / tight-ULP layer parity, greedy token exactness, PPL/KLD, and vision accuracy gates against the `vllm-rocm-less` reference before landing.

### Goals
1. **Sub-microsecond GPU submission & single-process TP:** Direct `/dev/kfd` AQL usermode queues with 64-bit PCIe doorbell MMIO writes and single-process cross-GPU BAR P2P mapping (`TP = 1, 2, 4`).
2. **Zero-intermediate decode:** A persistent 72-CU megakernel executing all 48 Inkling-2-Mini layer visits in one resident grid, keeping `AttnRes`, `MessageGate`, `RMSNorm`, `Sconv`, `FWHT-128`, `SwiGLU`, and TP P2P pushes inside VGPRs/LDS/LLC until final cross-rank reduction.
3. **Full silicon utilization:** Deliberate orchestration of Navi21 SIMD32 VALU (`v_dot2_f32_f16`, `v_dot4_i32_i8`, `v_perm_b32`, DPP), SALU/SMEM dual-issue, Buffer SRD hardware OOB clamping, 64 KiB/CU LDS, 128 MiB Infinity Cache (`slc`/`glc` partitioning), MEC async compute queues, and VCN 3.0 hardware media decode.
4. **Full Inkling-2-Mini feature completeness from v1:** `HI2 v4.1` (`2/3/4`-bit + A8 `sdot4`), 48-visit looped MoE, 23-block ViT vision tower, DSpark/MTP speculative decode + block-of-8 verification, continuous batching, and OpenAI/Anthropic `io_uring` HTTP/SSE serving.
5. **Bit-exactness & qualification:** Dual `DeviceHAL` (`kfd_aql` + `hip_thin`) executing identical `.hsaco` objects so every kernel can be verified bit-for-bit against `vllm-rocm-less` from day 1.

### Non-Goals
- Multi-vendor portability (no NVIDIA CUDA, no Apple Metal, no CDNA/MFMA; RDNA3 currently executes portable Wave32 VALU/`v_dot2_f32_f16`/`v_dot4_i32_iu8` without WMMA yet).
- Runtime JIT compilation (no Triton, no `amd_comgr` / `hiprtc` in production).
- Dynamic graph frameworks or generic autograd tensors.

### System Architecture Overview

```mermaid
flowchart TD
    Clients["Clients (OpenAI / Anthropic HTTP + SSE + Multimodal)"]
    IoUring["Linux io_uring HTTP/1.1 + SSE Ingress (64 MiB RX, Double-Buffered TX, EPOLLRDHUP Cancel)"]
    Control["Zig 0.17.1 Control Plane (Tokenizer, Continuous Batcher, 48-Visit KV/Conv Pager, DSpark State)"]
    Ebpf["Linux 7.1.7 eBPF Watchdog (KFD Eviction / kcompactd / vmscan Ringbuf)"]
    Hal["17-Method DeviceHAL (incl. importDmabuf)"]
    Kfd["Primary HAL: Direct /dev/kfd AQL Rings + 64-bit Doorbell MMIO + Peer BAR Map"]
    Hip["Bring-up HAL: dlopen libamdhip64.so (Parity Toggle)"]
    GpuCompute["Navi21 CUs: Queue 0 (Decode Megakernel / A8 Prefill) + Queue 1 (ViT) + Queue 2 (DSpark)"]
    GpuMedia["VCN 3.0 (/dev/dri/renderD*): Hardware JPEG / Video Decode -> VRAM"]
    P2P["PEX880xx x8 P2P: Push-Only Uncached VRAM Staging + Local Flag Polling (TP=2,4)"]

    Clients --> IoUring
    IoUring --> Control
    Ebpf --> Control
    Control --> Hal
    Hal --> Kfd
    Hal --> Hip
    Kfd --> GpuCompute
    Kfd --> GpuMedia
    Hip --> GpuCompute
    Control --> GpuMedia
    GpuCompute <--> P2P
```

---

## 2. Prior-Art Synthesis: Adopting `TensorFold` (`vulkan_tf`) vs. Going Closer to Metal

[`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) (`engines/vulkan_tf` and `zig/`) proves that a zero-dependency Zig 0.17 binary can replace Python/PyTorch end-to-end—handling checkpoint loading, tokenization, paged KV, multimodal ViT, Inkling-2-Mini looped MoE, DSpark/DFlash2 speculative decoding, and HTTP/SSE serving natively.

`hix2` explicitly adopts the strongest architectural patterns from `vulkan_tf`, while stripping out the Vulkan/RADV/SPIR-V abstraction layer to reach RDNA2 bare metal:

| Subsystem | What `hix2` Adopts from `TensorFold` (`vulkan_tf`) | Where `hix2` Goes Closer to Metal on `gfx1030` |
|---|---|---|
| **Build & Dependency Discipline** | Zig 0.17 with `.dependencies = .{}` (zero third-party Zig packages), native tokenizer, native HTTP/SSE server, native safetensors reader. | Single `build.zig` directly invokes AMD `clang 23` + `llvm-mc` + `ld.lld` for `.s`/`.hip` -> `.hsaco` and `clang -target bpf`, plus automated VGPR/spill/ISA gates. |
| **Memory & Hazard Management** | Monotonic mark/reset device `Arena` (`arena.zig`) + range-based read/write `Hazards` tracker (`hazard.zig`) eliminating blind global barriers. | Decode path collapses 48 visits into **one persistent megakernel** (internal register/LDS + on-chip `global_atomic_add(..., glc)` step-tagged chunk counters); non-megakernel prefill/ViT uses `Hazards` + direct AQL barrier packets. |
| **Infinity Cache / MALL Streaming** | Non-temporal load hint (`OpLoad Nontemporal` -> `slc dlc`) on cold weight reads so weights do not evict KV/activations from LLC. | Explicit ISA-level `SLC`/`GLC`/`DLC` control per operand: `nt` (`slc=1 glc=1`) on cold MoE experts, cacheable (`slc=0`) on **looped layers 6..17 dense weights** (~65–90 MiB/GPU @ TP=4, 100% resident in 128 MiB LLC across all 3 passes). |
| **MoE Dispatch** | 3-pass GPU parallel bucket builder + zero-empty-workgroup indirect dispatch (`vkCmdDispatchIndirect` equivalent). | **Homogeneous width-bucketed (`INT3`, `INT4`, `INT2`) slices** + `uint16` row scatter + AQL indirect/persistent packet dispatch + **`sdot4` (`v_dot4_i32_i8`)** prefill GEMM (unavailable in RDNA2 Vulkan where WMMA does not exist). |
| **Attention (Inkling-2)** | Cooperative multi-query shared-KV decode (`rows=2..8` verify queries sharing 1 KV DRAM read across 3 GQA heads, cutting KV traffic up to 8x) + zero-LDS-softmax register-Q Flash-Rel-Attention. | Hand-scheduled AMDGCN Wave32 ISA with 128-bit Buffer SRD OOB clamping, `v_dot2_f32_f16`, and direct inline KV write -> split-KV inside the decode megakernel (no intermediate launch). |
| **DSpark / MTP Speculative Decode** | Lockstep `absorb`/`draft` overlap, 32K/65K remapped hot-vocab `lm_head` fast path (`markov_w1`-ranked), dynamic lossless GPU reach early-exit, and exact Leviathan/Chen rejection sampling. | Target tap capture (visits 5, 23, 41 + final norm in bf16 bits) is **emitted inline by the decode megakernel**; verification (`B x 8`) executes inside the same megakernel; draft can overlap on Queue 2. |
| **Warm Repack Cache** | Load-time weight repacking persisted to a warm cache file (`mmap` / zero-copy `HOST_CACHED` staging -> GPU). | `.hix2pack` stores exact `INT3` `2+1` SoA planes, width-bucketed row tables, TP-sliced `col_off`/`act_offset` layouts, and pre-inverted `inv_col_scale`, loaded via `io_uring` directly into GPU-mapped buffers. |
| **GPU Runtime & Multi-GPU** | Zero HIP/ROCm/Python dependency; `libvulkan.so.1` dynamic load; VCN hardware media queue discovery. | **Eliminates Vulkan/RADV/ACO/SPIR-V completely.** Direct `/dev/kfd` AQL usermode queues + 64-bit PCIe doorbell MMIO (~0.2–0.5 us) + **single-process TP=1,2,4** cross-GPU BAR mapping (`AMDKFD_IOC_MAP_MEMORY_TO_GPU`). |
| **OS / Kernel Integration** | Standard POSIX/Win32 OS abstractions. | Exploits `par1-cs25` Linux `7.1.7` **`IO_URING_ZCRX`**, **`IO_URING_BPF`**, and **eBPF kprobes/tracepoints** for instant KFD eviction/reclaim telemetry. |

---

## 3. Full Navi21 (`gfx1030`) Silicon Utilization Map

Radeon PRO V620 (`gfx1030`) silicon parameters (verified against Navi21 ISA & `par1-cs25` measurements):

| Hardware Unit / Resource | Physical Specification (`V620` / `gfx1030`) | `hix2` Exploitation Strategy |
|---|---|---|
| **Compute Units & Wavefronts** | 72 CUs (36 WGPs, 144 SIMD32), Wave32 native, 256 VGPRs/SIMD (allocated in multiples of 4), 106 SGPRs/wave | Target **<= 64 VGPRs (4 waves/SIMD, 8 waves/CU), <= 48 VGPRs (5 waves/SIMD, 10 waves/CU), <= 40 VGPRs (6 waves/SIMD, 12 waves/CU)**, and **0 B scratch spill** on memory-bound decode/attention/glue; up to 128 VGPRs (2 waves/SIMD = 8-wave WGP ping-pong) only for double-buffered `sdot4` prefill GEMM. |
| **SIMD32 Vector ALU (VALU)** | ~40 TFLOPS FP16 (`v_dot2_f32_f16`), ~80 TOPS INT8 (`v_dot4_i32_i8` / `sdot4`), `v_perm_b32`, `v_permlane16_b32` / DPP | `v_dot2_f32_f16` for decode GEMV, attention QK/PV, ViT, DSpark; `v_dot4_i32_i8` for HI2 v4.1 A8 prefill MoE, dense prefill & optional INT8 KV; `v_perm_b32` + `v_xor_b32` for zero-LDS INT3 decode; `v_permlane16_b32` + DPP for zero-LDS `FWHT-128`. |
| **Scalar Unit (SALU + SMEM + SGPR)** | 1 Scalar ALU + Scalar D-cache per wave, dual-issued with VALU/VMEM | Hoist HI2 `row_scale`, `cb3_pack[4]` (8B LUT in 2 SGPRs), `code_off` strides, and 48-visit `LayerDesc` pointers onto SALU/SMEM—zero VALU cycle waste on indexing. Cross-CU step-tagged chunk counters use `global_atomic_add(..., glc)` + `s_waitcnt_vscnt null, 0` (`s_atomic_*` does not exist on `gfx1030`). |
| **Texture / Buffer Addressing Unit (TA/TD)** | 4 Texture Mapping Units / CU; 128-bit Buffer SRD (`V#`) & Image SRD (`T#`) | Use **`buffer_load_dwordx4` / `buffer_load_ushort` via 128-bit SRDs** for hardware OOB zero-return on unaligned `1152/TP` K-tiles (`576` @ TP=2, `288` @ TP=4), M-tails, and KV bounds—eliminates branch divergence and makes tile overreads structurally impossible. Optional `T#` bilinear/gather sampling for ViT image preprocessing. |
| **Local Data Share (LDS)** | 64 KiB / CU (4.5 MiB chip-wide), 32 banks x 4 B | XOR-swizzled double-buffered `A`+`B` tiles (`ds_write_b128` / `ds_read_b128`) in prefill GEMM; 256-entry `lds_lut` for INT4/INT2 (0 LDS for INT3); intra-CTA reductions & softmax scratch when registers spill. |
| **L0 / L1 / L2 / 128 MiB Infinity Cache (LLC)** | 16 KiB L0/CU, 128 KiB L1/array, 4 MiB L2, **128 MiB LLC (MALL)**, 512 GB/s GDDR6 | Explicit per-instruction `SLC`/`GLC`/`DLC` policy + Morton CTA tile swizzling (detailed in Section 3.1 below). |
| **MEC / ACE Async Compute Queues** | Hardware Micro-Engine Compute queues (independent dispatch pipes) | **Queue 0:** Persistent text decode megakernel / chunked prefill. **Queue 1:** Async 23-block ViT vision encoder + shader weight/activation staging copies. **Queue 2:** Overlapped DSpark draft / async KV prep. |
| **VCN 3.0 (Video Core Next)** | 2x hardware H.264/HEVC/AV1/JPEG decode engines via `/dev/dri/renderD*` | Offload JPEG / video frame decoding directly into GPU VRAM buffers asynchronously while CUs run LLM decode/prefill—zero CPU decode bottleneck for multimodal bursts. |
| **PEX880xx PCIe Gen4 x8 P2P** | Broadcom PEX880xx tree; 13.6 GB/s posted write/pair (45.5 GB/s 4-flow intra-switch); 5.7 GB/s read | Strict **push-only** posted writes into peer uncached BAR staging + local-only VRAM flag polling (`TP = 2, 4`). |

### Explicitly Banned / Excluded Units
- **SDMA Engines (`HSA_ENABLE_SDMA=0`):** Hard-banned. On `par1-cs25` (`gfx1030`), SDMA queues caused 54-minute hangs under P2P benchmarking and `PERMISSION_FAULTS 0x3` (`UTCL2 client SDMA0`) during `hi2` QAD runs. All H2D/D2D/P2P transfers use compute shaders (Queue 1) or posted P2P BAR stores from CUs.
- **Ray Accelerators (1/CU):** Fixed-function FP32 BVH AABB/triangle intersection units sharing the TA path; unusable for integer/FP16 dot products or Hadamard math.
- **Render Backends / ROPs:** Graphics-pipe-only fixed function; entering the GFX pipe forces cache flushes and breaks KFD AQL usermode queue simplicity.

### 3.1 128 MiB Infinity Cache (LLC) Partitioning Strategy

Inkling-2-Mini's **looped transformer** (`layers 6..17` executed **3 times** per token) aligns directly with Navi21's **128 MiB Infinity Cache**:

| Data Class | Footprint (`TP=1` / `TP=2` / `TP=4`) | Access Pattern | ISA Cache Bits & Rationale |
|---|---|---|---|
| **HI2 v4.1 Routed Experts** (`9,216` tensors, 24.46B @ 3.5 bpw) | ~10.7 GB / ~5.35 GB / ~2.68 GB | Cold per-token streaming (`8/128` experts per visit) at low batch (`B <= 8`) | **Bypass LLC (`slc=1 glc=1`, non-temporal `nt`):** Prevents 10+ GB of cold expert streams from thrashing the 128 MiB LLC. *(Flip to `slc=0` dynamically only when prefill/large-batch expert reuse exceeds threshold.)* |
| **Looped Core Dense Weights** (`layers 6..17` Q/K/V/O, gate/rel, norms, convs, routers, AttnRes, MessageGates; FP16) | ~310 MiB / ~165 MiB / **~90 MiB** | Re-read **3x per token** across loop passes `0, 1, 2` | **Pin in LLC (`slc=0 glc=0`):** At `TP=4` (~90 MiB) and `TP=2` (partial), passes 2 and 3 hit the 128 MiB Infinity Cache at ~1.5–2 TB/s effective bandwidth instead of GDDR6 (512 GB/s). |
| **Hot Decode Working Set** (hidden, AttnRes `block_states`, `prev_blocks`, 48 conv rings `k=4`, DSpark taps) | < 8 MiB per GPU | Read/written every layer visit | **Pin in L2/LLC (`slc=0`):** Stays resident on-chip across all 48 visits. |
| **Active KV Blocks** (40 SWA `W=1024` + hot Full blocks) | ~20–80 MiB active window | Re-read across GQA heads and verify blocks | **Cacheable (`slc=0`)** + Morton/head-group scheduling so all 3 GQA heads and `rows=2..8` verify queries share a single LLC/L2 line fetch. |
| **Prefill Weight/Activation Slabs** | Chunked `M >= 64` | 2D tiled reuse across 72 CUs | **Morton / LLC-strip CTA workgroup swizzling:** Groups spatially adjacent `(M_tile, N_tile)` CTAs concurrently so L2 + LLC capture cross-CU reuse before retiring a slab. |

---

## 4. Host Stack, Language Choice & Dual `DeviceHAL`

### 4.1 Why Zig 0.17 + Offline AMD `clang 23`/`llvm-mc` + C eBPF
1. **Zero-dependency single binary:** Following `TensorFold` (`.dependencies = .{}`), Zig 0.17 compiles the entire host runtime—`/dev/kfd` HAL, `.hsaco` ELF parser, pure-Zig TLS HuggingFace Hub client (`std.http.Client` with redirect-stripped Bearer auth and resumable `Range` transfers), `config.json` + `.hix2pack` loader, BPE tokenizer, continuous batcher, DSpark controller, `io_uring` HTTP/SSE server, and eBPF consumer—with zero external Zig packages.
2. **Compile-time enforcement of zero-alloc hot paths:** The decode/scheduler step takes a fixed-buffer/arena `std.mem.Allocator` directly; accidental heap allocations in the critical loop fail loudly.
3. **Zero FFI / `bindgen` seam:** `@cImport` directly parses `<linux/kfd_ioctl.h>`, `<drm/amdgpu_drm.h>`, `<bpf/libbpf.h>`, and our own single-source-of-truth **`abi/hix2_abi.h`** shared with the GPU kernels. `packed struct(u64)` models AQL packets, HI2 headers, and hardware bitfields bit-for-bit.
4. **Why GPU kernels are NOT compiled with Zig's `amdgcn` target:** Zig's LLVM backend lacks ergonomic RDNA2 intrinsics (`__builtin_amdgcn_sdot4`, `v_perm_b32`, DPP, explicit LDS address spaces, `__launch_bounds__`) and trails AMD's patched `clang 23` already installed on `par1-cs25` (`/opt/rocm/core-7.14/llvm/bin/clang`). Instead, `build.zig` invokes AMD `clang 23` + `llvm-mc` + `ld.lld` offline to emit static `.hsaco` ELFs containing both hand-written `.s` ISA routines and minimal HIP-C++ glue.

### 4.2 Single-Source-of-Truth ABI (`abi/hix2_abi.h`)
All host-GPU structures (`AqlDispatchPacket`, `StepPacket`, `LayerDesc`, `Hi2SliceDesc`, `DsparkTapDesc`, `ArControlBlock`, `VisionPlanHeader`) live in `abi/hix2_abi.h`.
- Device kernels `.hip` include `abi/hix2_abi.h` directly (`static_assert(sizeof(...) == ...)`).
- Zig imports `abi/hix2_abi.h` via `@cImport` (`comptime` assertions verify `@sizeOf` and `@offsetOf`).
- Assembly `.s` files receive generated `.equ` struct offsets emitted at build time from a tiny host-only offset probe.

### 4.3 The 17-Method `DeviceHAL` Interface

Both backends execute the **identical `.hsaco` code objects** behind a thin vtable (`src/hal/hal.zig`):

```zig
pub const MemKind = enum {
    device_cached,    // Standard VRAM (weights, KV pool, activations)
    device_uncached,  // Coarse-uncached VRAM (TP P2P staging & local flag pages)
    host_pinned,      // mlock()-backed GTT coherent (StepPacket ring, completion ring, staging)
    host_vram_bar,    // CPU-visible WC BAR window for direct small-table writes
};

pub const DeviceHAL = struct {
    // 1. Lifecycle & topology
    initDevices: fn (gpu_indices: []const u32) Error!TopologyInfo,
    deinit: fn () void,
    // 2. Memory, PRIME dma-buf import, and P2P BAR mapping (all GPUs inside one process)
    allocMem: fn (dev: u32, bytes: usize, kind: MemKind) Error!GpuBuf,
    importDmabuf: fn (dev: u32, dmabuf_fd: i32, size: usize) Error!GpuBuf, // AMDKFD_IOC_IMPORT_DMABUF + MAP
    freeMem: fn (buf: GpuBuf) void,
    enablePeerAccess: fn (src_dev: u32, dst_dev: u32, buf: GpuBuf) Error!u64, // returns peer GPUVA
    // 3. Code object & kernel symbols
    loadHsaco: fn (dev: u32, elf_bytes: []const u8) Error!ModuleHandle,
    getKernel: fn (mod: ModuleHandle, symbol: [:0]const u8) Error!KernelDesc,
    // 4. Hardware queues, AQL/doorbell submission, and host<->device staging
    createQueue: fn (dev: u32, priority: QueuePriority) Error!QueueHandle,
    destroyQueue: fn (q: QueueHandle) void,
    submitKernel: fn (q: QueueHandle, k: KernelDesc, grid: [3]u32, block: [3]u32, lds_bytes: u32, kernarg_bytes: []const u8, signal: ?*Signal) Error!void,
    submitBarrier: fn (q: QueueHandle, deps: []const Signal, signal: ?*Signal) Error!void,
    waitSignal: fn (q: QueueHandle, sig: *Signal, timeout_ns: u64) Error!void,
    copyH2D: fn (buf: GpuBuf, offset: usize, src: []const u8) Error!void,
    copyD2H: fn (dst: []u8, buf: GpuBuf, offset: usize) Error!void,
    allocSignal: fn (dev: u32) Error!Signal,
    freeSignal: fn (dev: u32, sig: Signal) void,
};
```

### 4.4 Backend A (`KfdAql` — Zero-ROCm Primary) vs. Backend B (`HipThin` — Profiler/Debugger Compatibility Only)

> **Policy:** `HipThin` (`--backend hip`) is not a production runtime target. It is kept **only for profiler (`rocprofv3`/`rocprof`) and debugger (`rocgdb`) compatibility** (until `hix2` implements its own bare-metal profiler and debugger) and is disabled in static `x86_64-linux-musl` / distroless builds (`Dockerfile`).

| Operation | `KfdAql` (`src/hal/kfd_aql.zig`) | `HipThin` (`src/hal/hip_thin.zig`) |
|---|---|---|
| **Runtime Libraries** | **Zero ROCm libs.** Only `libc` + Linux `/dev/kfd` & `/dev/dri/renderD*`. | `dlopen("libamdhip64.so")` (~400 LOC). Diagnostic use only (`rocprof`/`rocgdb` hooks). Zero PyTorch/rocBLAS/RCCL. |
| **Device Open & VM** | `open("/dev/kfd")`, `AMDKFD_IOC_GET_VERSION`, enumerate sysfs KFD topology nodes (`/sys/class/kfd/kfd/topology/nodes/*`, filtering strictly to `gfx1030` V620s—never touching W7800s), `open("/dev/dri/renderD*")`, `AMDKFD_IOC_ACQUIRE_VM`. | `hipSetDevice` on pre-filtered V620 PCI BDFs (`HIP_VISIBLE_DEVICES`). |
| **Memory Allocation** | Reserve aligned GPUVA range, `AMDKFD_IOC_ALLOC_MEMORY_OF_GPU` with `KFD_IOC_ALLOC_MEM_FLAGS_VRAM` (+ `COHERENT`/`UNCACHED` for P2P staging/flags, or `GTT` + `USERPTR` over `mlock()`ed pages for rings), then `AMDKFD_IOC_MAP_MEMORY_TO_GPU`. | `hipMalloc` / `hipDeviceMallocUncached` / `hipHostMalloc`. |
| **Multi-GPU P2P (TP=2,4)** | Single-process `AMDKFD_IOC_MAP_MEMORY_TO_GPU` maps GPU `i`'s `device_uncached` staging buffer directly into the `device_ids_array` of all peer GPUs `[0..W-1]`. Zero IPC handles, zero sockets. | `hipDeviceEnablePeerAccess` (single-process `fork`/threads or IPC handle). |
| **`.hsaco` Loading** | Native Zig ELF64 parser maps `PT_LOAD` segments into `device_cached` executable VRAM, reads `NT_AMDGPU_METADATA` (MsgPack) + `.kd` (`amdhsa_kernel_descriptor_t`) for VGPR/SGPR/LDS/kernarg_size. | `hipModuleLoadData` + `hipModuleGetFunction`. |
| **Kernel Dispatch** | Allocate kernarg slot in `host_pinned` ring -> write 64-byte `hsa_kernel_dispatch_packet_t` into `mlock()`ed AQL ring -> `sfence` -> 64-bit write to mapped PCIe Doorbell MMIO page (**~0.5 us**). Persistent megakernel needs **0 packets per decode step** (writes only to `StepPacket` ring). | `hipModuleLaunchKernel` (used only for day-1 bit-exact comparison against `vllm-rocm-less`). |

---

## 5. HI2 v4.1 Storage, Warm-Pack (`.hix2pack`), and In-Register ISA Design

### 5.1 Normative HI2 v4.0/v4.1 Contract (`BlivionIaG/hi2`)
Per `docs/format-spec-v4.md` and `vllm/models/inkling2_loop/amd/hi2.py`:
- **Mandatory 1D FWHT-128:** For each 128-column strip $c$, $D_{R,c} = \mathrm{diag}(\mathrm{sgn}(\mathrm{SEED\_COL}, \mathrm{col\_off} + c + j))$ with `SEED_COL = 0x12345678`, Knuth multiplier `2654435761u`, and $H_{128} = \frac{1}{\sqrt{128}} H_2^{\otimes 7}$. Input activation rotation only ($\widetilde{x} = H_{128} D_{R,c} (x / s)$); **zero `unrot_output`** after GEMM.
- **Per-row hoisted scaling:** Single `fp16` `row_scale[r]` per output row (`16/K bpw`), zero block `(lo, step)` arrays. Optional `col_scale[K]` (`fp16`) and optional QAD-trained `cb2`/`cb3`/`cb4` overrides (else normative `gauss_lm` or `uniform_sym`).
- **Widths & `2+1` Split INT3:** `row_nbits[r] in {2, 3, 4}`. `INT2` = 16 codes/word, `INT4` = 8 codes/word, `INT3` = 3 words (`w0, w1, w2`) per 32 weights (`w0` = 2-bit mags `0..15`, `w1` = 2-bit mags `16..31`, `w2` = 32 IEEE-754 sign bits).

### 5.2 Load-Time Transforms & `.hix2pack` Warm Cache
On first load of a `safetensors` checkpoint (either local or fetched from HuggingFace Hub into `<cache>/hub/models--<org>--<repo>/snapshots/<sha>`), `hix2` acquires a file lock (`model.hix2pack.lock`), packs into `model.hix2pack.tmp.<pid>`, embeds `meta.config_json` / `meta.generation_config_json` and the top-32K DSpark hot-vocab table (`mtp.draft_vocab_ids` computed from `mtp.w1`), atomically renames to `model.hix2pack`, and optionally prunes `*.safetensors` (`--prune-safetensors`) only after the `.hix2pack` header verifies cleanly:
1. **Homogeneous Width-Bucketing:** Reorder rows within each `(expert, part)` slice into contiguous `INT3`, `INT4`, and `INT2` buckets with `width_off[4] = [0, c3, c3+c4, rows_per_part]` and a `uint16` `row_id` scatter table. Every CTA/wave executes 100% pure single-width code with zero runtime width divergence.
2. **Plane-Major INT3 SoA Repack:** Convert interleaved `(w0, w1, s)` triplets into `[w0[0..ng-1], w1[0..ng-1], s[0..ng-1]]` aligned to 128 bytes for coalesced Wave32 `dwordx4` loads.
3. **TP = 1, 2, 4 Sharding (`intermediate_size = 1152` alignment):**
   - `gate_up` (`w13`): output-channel sharded (`N = 2304 / TP`, `K = H = 2304`, `K % 128 == 0`, `col_off = 0`).
   - `down` (`w2`): input-channel sharded (`N = 2304`, `K_local = 1152 / TP` -> `1152` @ TP=1, **`576` @ TP=2**, **`288` @ TP=4**). Since `576` and `288` are **not multiples of `TILE = 128`**, we apply the exact `hi2.slice_stack` rule: `tile_lo = (lo / 128) * 128`, `col_off = tile_lo`, `act_offset = lo - tile_lo`, `k_pad = ceil((act_offset + K_local) / 128) * 128`, zero-padding unused lanes before `FWHT-128`. Buffer SRDs enforce free hardware zero-clamping on unpadded reads.
4. **Pre-inverted `inv_col_scale` (`1.0 / col_scale`)** stored as `fp16` to eliminate inner-loop divisions.
5. **Single-Copy HI2 Storage (`PACK_FLAG_SINGLE_COPY_MOE = 0x8`) & Pre-Packed Metadata:** `.hi2blob` stores only **one** K-first SoA weight copy (`w_i3`, `w_i4`, `w_i2`), plus `cb3_pack[4]` (`u32[4]` positive `fp16` magnitudes for `v_perm_b32`), quantized `cb*_i8` header words, and per-row `row_scale_i8` (`4 B/row`). Legacy dual-copy `.hix2pack` files with `w_i*_i8` slabs are automatically stripped on load (`stripI8FromHi2Blob` / TP slicing) while preserving `row_scale_i8`, reclaiming ~10+ GiB of VRAM unconditionally.

### 5.3 Offline RDNA 2 / RDNA 3 ISA Kernels (`kernels/hip/*.hip`)
- **Zero-LDS Wave32 `1D FWHT-128` (`kernels/hip/fwht128_dpp.hip`):**
  - Each of 32 lanes holds 4 elements (`v0..v3`) in VGPRs -> local 4-point butterfly -> 5 cross-lane butterfly stages (`bit = 1, 2, 4, 8, 16`) using **`v_permlane16_b32` / `v_permlanex16_b32` / DPP** (`row_shr`/`quad_perm`) rather than generic LDS or expensive fallback shuffles -> multiply by `1/sqrt(128)` -> either pack directly to `fp16x2` (`v_cvt_pkrtz_f16_f32`) or fuse directly into per-token symmetric INT8 quantization (`pack_i8x4`) for A8 prefill.
  - Knuth Rademacher sign XOR uses branchless integer multiply in SALU/VALU + `v_xor_b32` on the IEEE sign bit.
- **Zero-LDS `INT3` `v_perm_b32` Decode (`kernels/hip/hi2_gemv.hip`):**
  - Host/load-time packs the 4 positive `fp16` magnitudes `[m0, m1, m2, m3]` into 2 SGPRs (`s_cb_lo`, `s_cb_hi`, 8 bytes total).
  - Decoding 2 weights from a 4-bit pair of 2-bit magnitudes + 2 sign bits executes a single `v_perm_b32` byte-permute selector + `v_xor_b32` (`0x8000` / `0x80008000` from plane `s`) -> feeds directly into `v_dot2_f32_f16` (or `v_dot4_i32_i8` after INT8 codebook table). **Zero LDS reads, zero `__syncthreads()`, zero bank conflicts.**
- **`INT4` / `INT2` Minimal LDS LUT:** Single-barrier 256-entry `lds_lut` loaded directly by the wave into LDS (`ds_read_u32` indexed by packed nibbles/crumbs) for arbitrary QAD-trained `cb4`/`cb2`, keeping VGPR count `<= 64`.
- **Dual Compute Paths:**
  - **Decode GEMV (`M = 1..32`, `kernels/hip/hi2_gemv.hip` & `kernels/hip/inkling2_megakernel.hip`):** `v_dot2_f32_f16`, software weight prefetch (`prefetch = 2`), `global_load_dwordx4 ... slc glc` (`nt`), Split-K `BN = 128` where needed, zero scratch spill.
  - **Prefill MoE GEMM (`kernels/hip/hi2_prefill_a8.hip` & `hix2_batched_hi2_moe`):** Default `--moe-prefill-act int8` runs `hix2_moe_prefill_a8_v8` (`v_dot4_i32_i8`, `BM=32, BN=512, BK=128`, `5,504 B` LDS, `0 B` scratch), unpacking directly from the single `w_i3`/`w_i4`/`w_i2` copy via a 1 KiB shared-memory LUT union (`i3_m8[256]`, `i4_pair[256]`, `i2_quad[256]`) and `v_perm_b32`. Optional `--moe-prefill-act fp16` routes prefill through `hix2_batched_hi2_moe` (`v_dot2_f32_f16`, exact W3.5A16 parity on the exact same weight slab).
  - **Doorbell Bring-up Probe (`kernels/hip/doorbell_ping.hip`):** Minimal unified HIP kernel with RDNA 2 / RDNA 3 `global_store_* ... glc slc` inline asm validating raw AQL submission and 64-bit doorbell MMIO latency.

---

## 6. Inkling-2-Mini End-to-End Execution Engine

### 6.1 Model Topology Summary (`Inkling-2-Mini` / `inkling2_loop`)
From `vllm/models/inkling2_loop/configs.py`, `vision.py`, and `dspark.py`:
- **Text Backbone:** `H = 2304`, `num_hidden_layers = 24`, looped core `layers 6..17` (`12` layers x `3` passes) -> **48 layer visits per token**.
  - **Attention:** `24` Q heads, `8` KV heads (3:1 GQA), `head_dim = 128`, **no RoPE**, additive relative bias (`d_rel = 16`, `rel_extent = 1024`), attention sink, sigmoid output gate, QK L2-clip (`22.627416997969522`, rel `8.0`), unweighted V-RMSNorm, log-length scaling (`n_floor = 8192`, `alpha = 0.1`).
  - **Hybrid SWA / Full & ShortConv:** 20 sliding layers (`W = 1024`, `StaticSconv k=4` on K/V) + 4 full layers (`layers 5, 11, 17, 23`; `DynamicSconv k=4` on K/V); post-attn `StaticSconv (k=4)` and post-MLP `StaticSconv (k=4)` on every visit -> **48 KV caches (40 SWA ring + 8 full paged)** and **48 Conv state slots**.
  - **AttnRes & MessageGate:** `BlockAttentionResidual` (`n_layers_per_attn_res_block = 6`, fp32 `block_states`); `MessageGate` (`gate_rank = 64`, fp32 forget/message tanh gates on passes 1 & 2 of looped layers).
  - **MoE:** `128` experts, `top_k = 8`, `intermediate_size = 1152`, `sigmoid` router + bias, `route_scale = 8.0`, softcapped SwiGLU (`4.0 / 25.0`), 9,216 expert tensors in **HI2 v4.1**.
  - **Vocab:** `unpadded = 200058` (`padded = 201024`), `final_logit_softcapping = 30.0`, `image_token_id = 200054`.
- **Vision Tower:** 23-block ViT (`width = 1024`, 16 heads x 64, 20x20 patches -> `PATCH_K = 1200` padded `1216`, 2D axial RoPE, LayerScale, 2x2 merger, 2-layer projector -> `H = 2304`, FP16 GEMM / FP32 residual, `clip_bf16` or `exact` pixel norm).
- **DSpark / MTP:** Reads 4 target taps (AttnRes partial block at entry of visits **5, 23, 41** + final norm, stored as **bf16 bits**), DFlare mix -> 3 bidirectional layers over an 8-token block (anchor + 7 masks) with own paged KV -> recurrent Markov head folded into `[V, 256]` FP16 LM head + FP32 bias.

### 6.2 Persistent Decode Megakernel (`M = 1..32`, 48 Visits in One Grid)

Used for **both** standard decode (`M = 1..16`) and DSpark block-of-8 verification (`B x 8 <= 32`). Launched **once** per resident session on Queue 0 (72 or 144 CTAs); host writes a `StepPacket` to the `mlock()`ed coherent ring and flips `seq_id`.

```mermaid
sequenceDiagram
    participant Host as Zig Scheduler (Core 0)
    participant Ring as Coherent StepPacket Ring
    participant Mega as 72-CU Megakernel (Queue 0)
    participant Peer as Peer GPUs (TP=2,4 Uncached BAR)

    Host->>Ring: Write StepPacket (batch descriptors, KV/conv ptrs, DSpark taps)
    Host->>Ring: sfence + atomic store seq_id
    Note over Mega: Polls local seq_id (~0.2 us wakeup)
    loop Visit v = 0 .. 47 (layers 6..17 looped 3x)
        Mega->>Mega: Tap check (v in {5,23,41} -> store bf16 AttnRes tap)
        Mega->>Mega: Fused AttnRes + MessageGate + RMSNorm -> QKV/gate/rel GEMV (LLC slc=0)
        Mega->>Mega: Static/Dynamic Sconv(k=4) + QK L2-clip + V-norm -> KV write
        Mega->>Mega: Cooperative Shared-KV Split-Decode (d_rel=16, sink, log-scale, sigmoid gate)
        Mega->>Peer: O-proj GEMV -> direct posted P2P store into peer BAR + announce flag
        Peer-->>Mega: Local VRAM flag poll -> deterministic rank 0..W-1 FP32 sum + post_attn Sconv
        Mega->>Mega: Fused AttnRes + MessageGate + RMSNorm + Router TopK-8 -> FWHT-128
        Mega->>Mega: HI2 v4.1 gate_up (nt slc=1) -> Softcapped SwiGLU(4/25) -> FWHT-128(col_off)
        Mega->>Peer: HI2 v4.1 down (nt slc=1) -> direct posted P2P store + announce flag
        Peer-->>Mega: Local VRAM flag poll -> deterministic rank 0..W-1 FP32 sum + post_mlp Sconv
    end
    Mega->>Mega: Final AttnRes + RMSNorm + bf16 tap3 -> LM Head GEMV + softcap(30) + Sampler
    Mega->>Ring: Write sampled token_ids / verify mask + complete_seq
```

**On-Chip Synchronization & Zero-Intermediate Guarantees:**
- Cross-CTA synchronization inside a rank uses **step-tagged per-chunk readiness (`tag == step_id`)** and L2-coherent **`global_atomic_add(..., glc)` chunk counters** + `s_waitcnt_vscnt null, 0` / `buffer_gl0_inv` rather than stalling all 72 CUs on whole-grid barriers or resetting flags between steps.
- Non-routed looped weights (`QKV`, `AttnRes`, `MessageGate`, router) issue early `buffer_load_dwordx4` prefetches ahead of upstream dependency polls, and `M <= 32` MoE expert routing uses a 512 B `uint32` bitmap compacted via `v_bcnt_u32_b32`.
- `AttnRes`, `MessageGate`, `RMSNorm`, `Sconv`, `FWHT-128`, `SwiGLU`, and the output projections of `o_proj`/`down_proj` stay in **VGPRs or 64 KiB LDS** until the tile-level P2P push or next norm—eliminating ~250–350 intermediate global VRAM round-trips per token.

### 6.3 High-Throughput Prefill Engine (`M > 32`, Chunked Prefill)
When `M > 32`, the scheduler pauses/interleaves the persistent decode loop or dispatches the **Prefill Pipeline** over the same `StepPacket` / AQL queue (with `Hazards`-tracked fine barriers):
1. **Batch-Invariant Attention Prep & Flash-Rel-Attention Prefill:** Always scatter new K/V tokens into the paged KV cache **before** attention (`attn_prep_prefill`: QKV/gate/rel + Static/Dynamic `Sconv` across sequence chunk + QK L2-clip + V-norm + KV scatter) -> Wave32 tiled Flash-Rel-Attention (`BM=64, BN=16`, register-Q, zero-LDS softmax, fixed **`SPLIT_KV = 256`** chunk granularity so `B=1` decode and `B x 8` DSpark verify share bit-identical softmax trees, exact `d_rel=16` additive bias on `rel_extent=1024`, SWA `W=1024` mask on sliding layers, log-scaling on full layers, sigmoid output gate).
2. **Single-Pass Decoupled Look-Back MoE Worklist + Zero-Empty-WG Dispatch:** Single-pass decoupled look-back scan (384 `(expert, width_bucket)` buckets fit in 1 CTA in LDS) sorts `(token, slot)` pairs into `(expert_id, width_bucket)` tiles (`INT3`, `INT4`, `INT2`), writing exact CTA counts so zero empty workgroups ever launch.
3. **HI2 v4.1 A8 (`sdot4`) Grouped MoE GEMM:** Fuses online per-token symmetric INT8 quantization into `FWHT-128`, then runs double-buffered **8-wave WGP ping-pong (`s_setprio`)** `sdot4` `gate_up` (`BM=32/64, BN=128/256, BK=128`, offline `sdot4` lane pre-shuffling, `GROUP_SIZE_M=8/9` L2 swizzle), softcapped SwiGLU, `FWHT-128` (`col_off`/`act_offset` TP-aware) + INT8 quant, and `sdot4` `down_proj`.
4. **Dual-Batch Overlapped TP All-Reduce:** Prefill chunks (`M >= 256`) split into two half-batches (`A` and `B`) or workgroup-specialized comm CUs so P2P All-Reduce for half `A` overlaps on PEX880xx links with MoE/Attention compute of half `B`.

### 6.4 Multimodal Vision Pipeline (VCN 3.0 Zero-Copy + Async MEC Queue 1)
1. **Media Decode (`AMDGPU_HW_IP_VCN_JPEG` -> PRIME `dma-buf` -> KFD):** Baseline JPEG and MJPEG (`data:video/x-motion-jpeg` / `data:video/mjpeg`) frames submit direct-mode register IBs (`DRM_IOCTL_AMDGPU_CS` on `/dev/dri/renderD*`), export the decoded linear NV12/Y8 VRAM surface via `DRM_IOCTL_PRIME_HANDLE_TO_FD`, and zero-copy map it into `/dev/kfd` GPUVM (`AMDKFD_IOC_IMPORT_DMABUF` + `IOC_MAP_MEMORY_TO_GPU`) with zero host pixel copies. Non-JPEG formats (PPM/BMP/PNG) stage via `host_pinned` upload.
2. **GPU Cell Packing & Pixel Norm:** Wave32 kernels `hix2_vit_nv12_to_cells` (BT.601 full-range YUV->RGB) and `hix2_vit_rgb_to_cells` unpack directly into `[sum(rows*cols), 40, 40, 3]` `-1.0f16`-padded cells before `hix2_vit_gather_patches` normalizes into `PATCH_K=1200` (padded `1216`) FP16 patches (`clip_bf16` or `exact`).
3. **23-Block ViT on Async Queue 1 (`VIS_OUT_SLOTS = 4`):** Runs on MEC Queue 1 (independent hardware pipe, concurrent with text decode on Queue 0) with 4 concurrent vision output slots (`VIS_OUT_SLOTS=4`) for multi-request multimodal batching: 23 blocks (`width=1024`, 16x64 heads, 2D axial RoPE, LayerScale) -> 2x2 merger -> 2-layer projector -> `[sum_cells, 2304]` FP16 embeddings written directly into prefill input buffer at `image_token_id = 200054` positions.

### 6.5 DSpark / MTP Speculative Decoding Engine
1. **Inline Tap Capture:** Target decode megakernel emits the 4 taps (AttnRes partial block at entry of visits `5, 23, 41` + final norm) as bf16 bits (matching DSpark's training precision and avoiding fp16 overflow).
2. **DFlare + 3-Layer Bidirectional Draft:** Runs on Queue 2 (or inline right after target step): mixes the 4 taps per draft layer, updates DSpark's own paged KV cache, and runs 3 bidirectional layers over the 8-position block (anchor + 7 masks).
3. **Single-Kernel 7-Step Markov Head & Exact *FlashSampling* Fast Path:** Fuses all 7 sequential Markov-GRU steps + **`markov_w1`-ranked 32K/65K remapped hot-vocab table** into one persistent kernel launch (~0.5 ms), with exact full-vocab fallback (`FlashSampling` Gumbel-max / `FlashInfer` Dual-Pivot rejection sampling reducing `[B, 201024]` TP P2P gather to `8 B/token`) + dynamic lossless reach early-exit.
4. **Lossless Verification:** Target megakernel verifies `min(7, k_r(batch_size, ema_accept)) + 1` tokens in one `B x 8` pass (cooperative shared-KV attention with `M_tile=4..8` weight reuse and fixed `SPLIT_KV=256`!) followed by exact Leviathan/Chen rejection sampling.

---

## 7. Single-Process TP = 1, 2, 4 Bare-Metal P2P Collective Protocol

Grounded in verified `par1-cs25` PEX880xx measurements (13.6 GB/s P2P write, 5.7 GB/s P2P read, SDMA banned):

- **Single-Process Ownership:** One `hix2` Zig process opens `/dev/kfd`, maps all `W in {1, 2, 4}` V620s (strictly within one PCIe switch slot where possible, e.g. `renderD` nodes for Slot A or Slot B—never W7800s), and cross-maps each rank's symmetric `device_uncached` staging buffer (`AMDKFD_IOC_MAP_MEMORY_TO_GPU`) into all `W` GPUVA tables (hoisted as peer base pointers in SGPRs).
- **Buffer Layout per Rank:**
  ```text
  Uncached VRAM allocation (per rank r):
    stage[(parity * W + src_rank) * max_elems + elem_idx]   // fp16/fp32 partials
    + 4096-byte aligned Flag Page appended at tail:
      flag[parity * W + src_rank]                           // u32 step-tagged tile/rank seq
      own_flag[parity]                                      // written last by src
  ```
- **Protocol (Zero PCIe Reads, Fixed Reduction Order):**
  1. **Tile-Level Epilogue Push:** Rank `r` finishes a tile of `o_proj` or `down_proj` (`H=2304` split into e.g. `9 x 256` tiles) -> performs **direct posted P2P `global_store_dwordx4 ... glc slc`** from VGPRs into every peer `j`'s `stage` slot (and its own local slot).
  2. **RDNA2 Release Sequence + Flag Announce:** **`s_waitcnt_vscnt null, 0`** (drains posted stores without stalling concurrent `vmcnt` weight prefetches; note `buffer_wbinvl1` does not exist on `gfx1030`) -> `global_store_dword ... glc slc` writes `seq` into peer `j`'s `flag` (same uncached page tail preserves PCIe posted-write ordering), then writes own `own_flag`.
  3. **Local-Only Poll + Deterministic Sum:** Rank `r` polls **only its own local uncached VRAM `flag` page** (`global_load_dword ... glc slc`, `s_waitcnt vmcnt(0)`), runs `buffer_gl0_inv` before reading ready peer tiles, and reduces in strict deterministic **`rank 0 -> 1 -> ... -> W-1` FP32 order** overlapping ready tiles with peer computation.
  4. **Sticky Abort & Live Heartbeat (`report[1]`):** Using `wall_clock64` (`RDNA_AR_SLOW_MS = 2000`, `RDNA_AR_PROBE_MS = 1000`, `RDNA_AR_LOST_MS = 10000`), only after slow threshold does block 0 probe peer `own_flag` to distinguish slow rank skew from a lost posted P2P write, setting a sticky abort record in host-mapped `report[1]` instead of hanging the GPU.
- **One-Shot vs. Two-Shot Threshold:**
  - Decode (`M <= 32`, `2304 * 2 B * M <= 144 KiB`, `M=1` is 4.5 KiB): fused directly inside the decode megakernel (`one-shot`).
  - Prefill (`> 64 KiB`): dual-batch overlapped reduce-scatter + all-gather over PEX880xx x8 links.

---

## 8. Continuous Batching Scheduler, 48-Visit Paged KV/Conv Arena & Memory Map

### 8.1 Zero-Allocation Steady-State VRAM Arena (per V620, 32 GiB)
At startup, `hix2` carves a single monotonic `Arena` per GPU (`~31 GiB` usable, leaving headroom for display/KFD VM), using a **two-level Jenga LCM slab allocator** over the KV/state/DSpark pools to eliminate inter-pool fragmentation while maintaining zero steady-state allocations:
1. **Static Weight Slab (`device_cached`):** `.hix2pack` HI2 experts + looped dense FP16 weights (grouped contiguously so layers `6..17` dense weights align nicely to LLC color/region) + Vision tower + DSpark weights + LM head + `32K/65K` hot-vocab table.
2. **48-Visit KV Pool (`device_cached`, FP16 or Packed Per-32-Channel INT8 + `half2(scale, zero)`):**
   - **40 SWA Ring Visits** (`W = 1024`, 8 KV heads/TP, `head_dim = 128`, FP16 `512 B/head` or packed asymmetric per-32-ch INT8 `144 B/head` matching `int8_kv_layout_common.cuh` with native `sdot4` Q·K^T): fixed maximum blocks per active sequence (blocks wrap modulo `1024`, immediately freeing physical capacity regardless of context length up to 1M!).
   - **8 Full Attention Visits** (`layers 5, 11x3, 17x3, 23`): standard paged blocks (`block_size = 16` or `32`, FP16 or packed INT8) managed by a **Radix Prefix Hash Tree** for instant system-prompt / multi-turn KV reuse.
3. **48-Visit ShortConv State Pool (`device_cached`):** Flat slot-indexed ring buffer holding `k - 1 = 3` taps per visit across K/V (`StaticSconv` / `DynamicSconv`), post-attn `StaticSconv`, and post-MLP `StaticSconv` + per-visit `AttnRes` / `MessageGate` sequence states.
4. **DSpark KV Pool & Vision Workspace (`device_cached`):** Dedicated 3-layer DSpark KV pool + bounded ViT activation arena (`<= 65,536` tokens/chunk).
5. **Mark/Reset Prefill Scratch Arena (`device_cached`):** Dynamic prefill activations, sorted MoE token buffers, A8 quantized tiles—rewound to `mark(0)` after every step via `Hazards`-verified synchronization.
6. **TP Uncached P2P Staging (`device_uncached`):** `2 * W * max_elems` + 4 KiB flag page + `report[2]` host-mapped abort mirror.

### 8.2 Scheduler Policy
- **Ragged Prefill+Decode Fusion & Single-Pass Wide Batched Decode (`B=1..64`):** Active decode sequences (`B=1` via persistent megakernel or `B=2..64` in a single wide batched pass) pack with chunked prefill tokens in ragged steps (`hix2_ragged_steps_total`) so active decoders maintain flat ITL under concurrent long prefills. `KvConvPager` tracks dirty slots to skip redundant SWA/ShortConv zeroing on clean slots.
- **Radix LRU Eviction, Partial-Prefix Resume & KV OOM Preemption/Requeue:** Automatic LRU radix block eviction (`hix2_radix_blocks_evicted_total`) and LRU VRAM snapshot recycling (`max_snapshots`) support partial-prefix resume and multi-turn intermediate checkpoints. Under KV pool oversubscription, the scheduler preempts active slots cleanly (`hix2_requests_preempted_total`), frees their KV blocks immediately, and requeues them for exact recomputation once capacity returns (host-RAM KV offloading is intentionally deferred).
- **Per-Request Multi-Seq / Multi-Temp DSpark Schedule:** Choose `k_r(batch_size, ema_accept) in {0..7}` per sequence with per-request temperature sampling, skipping speculative steps automatically on low-acceptance streams or compute-bound high-concurrency steps.

---

## 9. Linux Kernel eBPF & `io_uring` Subsystem (Grounded in `par1-cs25` Kernel `7.1.7`)

Verified live kernel config on `par1-cs25` (`7.1.7-100.p2p_post7.fc43.x86_64`):
- **Available & Exploited:** `CONFIG_BPF=y`, `CONFIG_BPF_JIT_ALWAYS_ON=y`, `CONFIG_BPF_EVENTS=y`, `CONFIG_BPF_STREAM_PARSER=y`, `CONFIG_IO_URING=y`, **`CONFIG_IO_URING_ZCRX=y`**, **`CONFIG_IO_URING_BPF=y`**, `/usr/include/bpf/libbpf.h`, and `/lib/modules/7.1.7-100.p2p_post7.fc43.x86_64/build`.
- **Absent (Explicit Design Constraint):** `CONFIG_DEBUG_INFO_BTF` (`/sys/kernel/btf/vmlinux` does NOT exist) and `CONFIG_SCHED_CLASS_EXT` are **not enabled**.
  - **Consequence 1:** eBPF probes are compiled with `clang -target bpf` against `/lib/modules/$(uname -r)/build` headers (raw tracepoints / kprobes, no `vmlinux.h` CO-RE dependency) and loaded via `libbpf` / `bpf()` syscall.
  - **Consequence 2:** Instead of `sched_ext`, deterministic host thread latency uses `sched_setaffinity` (isolated CPU core for the doorbell feeder), optional `SCHED_FIFO`, and `mlockall(MCL_CURRENT | MCL_FUTURE)` (paired with `par1-cs25`'s persisted `RLIMIT_MEMLOCK=unlimited` and `vm.compact_unevictable_allowed=0`).

### Implemented Components & Reserved Kernel Capabilities
1. **Zero-Overhead KFD Eviction & Reclaim Watchdog (`ebpf/kfd_watch.bpf.c` + `src/sched/ebpf_monitor.zig`):**
   - Attaches to `mm_vmscan_direct_reclaim_begin`, `mm_compaction_begin`, and `amdgpu_amdkfd` eviction/restore probes (`4` probes, `34` ELF sections), pushing nanosecond events through a `BPF_MAP_TYPE_RINGBUF`.
   - Paired with host `/proc/vmstat` delta tracking and KFD `evicted_ms` telemetry, flagging any benchmark or serving window tainted by reclaim.
2. **Non-Blocking Linux `io_uring` Server (`src/server/io_uring_http.zig`):**
   - Raw `io_uring` SQE/CQE server handling `/health`, `/metrics`, `/v1/models`, `/v1/completions`, `/v1/chat/completions` (`image_url` + `video_url`), and `/v1/messages` SSE streaming, with growable RX buffers (up to `64 MiB`), double-buffered TX, `EPOLLRDHUP` client disconnect -> `cancelRequest`, and structured `400`/`413`/`422`/`500` responses. *(Host kernel flags `CONFIG_IO_URING_ZCRX` / `CONFIG_IO_URING_BPF` / `CONFIG_BPF_STREAM_PARSER` are available on `par1-cs25` as optional future extensions and are not yet enabled in `io_uring_http.zig`.)*
3. **Host Pinned-Memory Integrity Guard:** Startup check in `src/sched/ebpf_monitor.zig` verifies `RLIMIT_MEMLOCK=unlimited`, `vm.compact_unevictable_allowed == 0`, and `mlock()` pinning of all `host_pinned` AQL rings and `StepPacket` buffers so neighbour workloads do not trigger KFD eviction storms.

---

## 10. Repository Layout, Build Graph & Verification Modes

### 10.1 Directory Layout (`./hix2/`)
```text
hix2/
├── build.zig                  # Zig build graph: host binaries + offline .hsaco + ISA/VGPR audit + eBPF
├── build.zig.zon              # .dependencies = .{} (zero third-party Zig dependencies)
├── Dockerfile                 # rocm/dev-ubuntu-24.04:7.2.4 builder + gcr.io/distroless/static-debian13:nonroot runtime (prebuilt/runtime)
├── .github/workflows/         # release.yml: automated GHCR container builds & SemVer tag publishing
├── README.md
├── AGENTS.md                  # Agent & maintainer operational verification checklist
├── CONTRIBUTING.md            # PR numerical gates, linkage rules, and ABBA workflow
├── LICENSE                    # Apache-2.0 (+ GPL-2.0-only notice for ebpf/kfd_watch.bpf.c)
├── docs/
│   ├── MANUAL.md              # Operator manual (deployment, CLI/env reference, API/metrics, troubleshooting)
│   ├── ARCHITECTURE.md        # Architecture reference (this document)
│   ├── BENCHMARKS.md          # Hardware performance matrices & receipts
│   ├── RDNA1_ISA_QUICKREF.md  # RDNA1 (gfx1010/gfx1011 BC-160/gfx1012) ISA quick reference & errata/dot matrix
│   ├── RDNA2_ISA_QUICKREF.md  # RDNA2 (gfx1030) ISA quick reference, VCN 3.0 & 128 MiB Infinity Cache hierarchy
│   ├── RDNA3_ISA_QUICKREF.md  # RDNA3 (gfx1100) ISA quick reference, WMMA/BF16, VCN 4.0 & RDNA2 deltas
│   └── RDNA35_ISA_QUICKREF.md # RDNA3.5 (gfx1151 Strix Halo) ISA quick reference & APU/MALL deltas
├── abi/
│   └── hix2_abi.h             # Single-source-of-truth ABI structs shared by Zig host and HIP kernels
├── specs/
│   └── README.md              # Local AMD RDNA1/2/3/3.5 ISA XML/PDF & AMDGPUUsage specification notes
├── tools/
│   ├── pr_receipt.py          # PR receipt & ABBA benchmark harness
│   ├── query_isa.py           # Multi-arch RDNA1/2/3/3.5 XML ISA query & quickref generator
│   └── gen_layer0_ref.py      # / gen_phase2_ref.py / gen_phase3_ref.py (FP64/PyTorch parity fixtures)
├── kernels/
│   ├── hip/                   # Offline Wave32 .hsaco kernels (hix2_{rdna,common,fwht,hi2_v4}.h, common_ops,
│   │                          #   inkling2_megakernel, fwht128_dpp, hi2_gemv, hi2_prefill_a8, dense_gemm,
│   │                          #   inkling2_{attn,paged_attn,batched_decode,prefill_attn,prefill_glue,glue,moe_ops,vit,dspark}, p2p_allreduce)
│   ├── check_isa.py           # Build-time ELF audit (--arch): asserts VGPR/occupancy, scratch_size == 0, forbidden insns
│   └── test_check_isa.py      # Live LLVM VGPR/occupancy probe suite across all 11 RDNA2 & RDNA3 targets
├── ebpf/
│   └── kfd_watch.bpf.c        # GPL-2.0-only non-BTF tracepoint/kprobe watchdog
└── src/
    ├── main.zig               # CLI, packer, validation suites, and HTTP/SSE server entrypoint
    ├── hal/                   # hal.zig (17-method interface), kfd_aql.zig, hip_thin.zig, elf_hsaco.zig, vcn.zig
    ├── mem/                   # arena.zig, hazards.zig, kv_conv_pager.zig, radix_tree.zig
    ├── loader/                # safetensors.zig, model_config.zig, hf_hub.zig, model_resolver.zig, hix2pack.zig, hi2_repack.zig, tokenizer.zig
    ├── model/                 # inkling2_{config,layer0,decode,batched_decode,prefill,dspark}.zig, vision_host.zig
    ├── sched/                 # continuous_batch.zig, p2p_tp.zig, ebpf_monitor.zig
    └── server/                # io_uring_http.zig, openai_anthropic.zig, multimodal_decode.zig
```

### 10.2 Build-Time ISA & Quality Gates (`zig build`)
Every `.hsaco` compiled by `build.zig` automatically passes `check_isa.py --arch <gpu-arch>` (`llvm-objdump --mcpu=<gpu-arch> -d` + `llvm-readelf`, verified in CI across all 11 `gfx1030`–`gfx1036` and `gfx1100`–`gfx1103` targets via `kernels/test_check_isa.py`):
- **Budget & spill check:** Enforces per-kernel VGPR caps (e.g., `<= 128` on `hix2_decode_megakernel`, `<= 48` on glue/ViT packing) and hard-fails on any `scratch_segment_size > 0`.
- **Forbidden-instruction audit:** Fails if `flat_load_` appears in prefill attention, L3 combine, L3 multi-query decode, P2P collective kernels, or ViT cell-packing kernels (`hix2_vit_rgb_to_cells`, `hix2_vit_nv12_to_cells`).
- **KFD eviction telemetry gate:** Every GPU verification run checks `kfd_evicted_ms_delta=0 ms`.

### 10.3 Verification Suites & Runtime Modes

| Mode / Flag | Scope | Key Pass Criteria |
|---|---|---|
| `--serve` | OpenAI + Anthropic `io_uring` HTTP/SSE server (`TP=1,2,4`) | `zero_rocm_maps=true`, VCN 3.0 zero-copy JPEG/MJPEG when available, Prometheus `/metrics` |
| `--pack-model` / `--test-loader` | Safetensors -> `128B`-aligned `.hix2pack` + BPE tokenizer | SHA-256 checksum match, `split_w13`, `hot_draft=32768`, `io_uring` mmap reload |
| `--smoke` / `--test-layer0` | KFD AQL vs HIP parity, `FWHT-128`, Layer-0 forward pass | `0` differing bytes `kfd` vs `hip`, FP64 parity tolerances, `kfd_evicted_ms_delta=0 ms` |
| `--test-decode --contract` | 48-visit megakernel `1K..128K`, split-KV needle, `det_repeat` | `M=1` vs `M=2` `0` differing bytes, `128K` needle cosine/L2, `0 ms` eviction |
| `--concurrency` / `--bench-attn` / `--bench-decode-l3` | `c=1..8` batched decode, isolated `128K` L3 prefill/MQ decode | `0` differing logit bytes vs solo, `L3 MQ` speedup & FP64 parity |
| `--test-prefill` / `--vision` | `sdot4` chunked prefill + VCN 3.0 JPEG -> PRIME `dma-buf` -> ViT | Prefill parity, 23-block ViT `p50`, bit-exact `rgb_to_cells`, exact VCN3 `nv12_to_cells` quadrants & `-1.0` OOB pad |
| `--test-spec dspark` / `--test-p2p` / `--test-tp` | Lossless DSpark speculative decode, push-only P2P & `TP=2,4` | `16/16` closed-loop exact tokens, `rank_diff=0`, `aborts=0`, `12/12` TP greedy match |
| `--bench-sched` / `--test-server` / `--test-ebpf` | Radix prefix tree + VRAM snapshots, `10/10` HTTP/SSE loopback, eBPF watchdog | `kv_leaks=0`, `48/48` TP parity, `vcn_decodes=2`, `cancelled=1`, `0` evictions |
| `--test-real-inkling2` | Full Inkling-2-Mini HI2 v4.1 real-weight E2E (`TP=1,2,4`) | Step0/8-tok parity, real 23L ViT, lossless DSpark, `P=1280` VRAM snap |
