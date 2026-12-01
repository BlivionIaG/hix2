# `hix2`

Bare-metal, zero-framework LLM/VLM inference engine for AMD RDNA2 (`gfx1030`, Radeon PRO V620), built specifically around **Inkling-2-Mini** (`inkling2_loop`, full multimodal Vision + Text + DSpark/MTP) and **HI2 v4.1** (`BlivionIaG/hi2`) at **TP = 1, 2, 4**.

## Non-Negotiable Invariant: Never Trade Quality for Speed

> **WE MUST NOT TRADE QUALITY FOR SPEED.** Every optimization in `hix2`—from AMDGCN assembly down to speculative verification and HTTP serving—must preserve mathematical, numerical, and distributional fidelity. Speedups that degrade perplexity, KL divergence, greedy token exactness, vision accuracy, or sampling distribution are unconditionally rejected.

- **FP32 accumulation everywhere** (`v_dot2_f32_f16`, `v_dot4_i32_i8` / `sdot4`, `RMSNorm`, `AttnRes`, `MessageGate`, attention softmax/log-scaling, `Sconv`, `DSpark`, and logit softcapping `30.0`).
- **Deterministic rank-ordered TP reduction** (`rank 0 -> 1 -> ... -> W-1` in FP32 across all 48 visits).
- **Exact `HI2 v4.1` semantics** (`col_off` / `act_offset` 128-tile alignment, exact `cb2`/`cb3`/`cb4` tables, zero shortcuts in `FWHT-128`).
- **Exact `DSpark` (`bf16` taps) & 100% lossless Leviathan/Chen rejection sampling** (`0` distribution drift).

## Design Summary

- **Zero-ROCm Target Runtime:** Single-process **Zig 0.17.1** host (`.dependencies = .{}`, zero third-party Zig dependencies) talking directly to `/dev/kfd` AQL usermode queues + 64-bit PCIe doorbell MMIO (`KfdAql`), plus an optional thin `dlopen("libamdhip64.so")` parity backend (`HipThin`) executing identical `.hsaco` binaries.
- **Offline RDNA2 ISA Kernels:** Static `.hsaco` objects compiled offline via AMD `clang 23` / `llvm-mc` / `ld.lld`—exploiting `v_dot2_f32_f16`, `v_dot4_i32_i8` (`sdot4`), `v_perm_b32` INT3 decode, DPP/permlane zero-LDS `FWHT-128`, 128-bit Buffer SRD OOB clamping, explicit `slc`/`glc` **128 MiB Infinity Cache** partitioning, MEC async compute queues, and **VCN 3.0** hardware media decode (with SDMA hard-banned).
- **Zero-Intermediate Decode & High-Throughput Prefill:** Persistent 72-CU megakernel spanning all 48 Inkling-2-Mini layer visits + inline DSpark tap capture and push-only P2P all-reduce; grouped `sdot4` A8 prefill with 3-pass worklists and dual-batch overlapped collectives.
- **OS & Serving Integration:** Linux `7.1.7` eBPF KFD/reclaim watchdog (non-BTF kprobes/tracepoints) and `io_uring` (`IO_URING_ZCRX` / `IO_URING_BPF`) OpenAI/Anthropic HTTP/SSE server.

## Documentation & ISA Tooling

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — full hardware utilization map, `TensorFold` prior-art synthesis, Dual HAL & `/dev/kfd` design, HI2 v4.1 ISA layout, 48-visit megakernel, TP=1/2/4 P2P protocol, eBPF/`io_uring` subsystem, and phased delivery roadmap.
- [docs/RDNA2_ISA_QUICKREF.md](docs/RDNA2_ISA_QUICKREF.md) — RDNA2 (`gfx1030`) ISA quick reference generated from official AMD machine-readable XML (`1,153` instructions).
- [specs/README.md](specs/README.md) — official AMD RDNA2 ISA PDF, machine-readable XML, and LLVM AMDGPU ABI doc download instructions & SHA256s.
- [`tools/query_isa.py`](tools/query_isa.py) — zero-dependency CLI for querying `amdgpu_isa_rdna2.xml` encodings, operands, and modifiers.

## Phase 0 Status — Verified on `par1-cs25` (Radeon PRO V620, `gfx1030`)

Verified on `par1-cs25` (`192.168.1.84`), Linux `7.1.7-100.p2p_post7.fc43.x86_64`, Zig `0.17.1`, ROCm `7.14.0` LLVM 23 offline compiler, V620 GPU 1 (`gpu_id=5110`, `/dev/dri/renderD129`, `simd_count=144`):

- **Zero-ROCm binary & runtime linkage:** `ldd zig-out/bin/hix2-smoke` links only `linux-vdso.so.1`, `libc.so.6`, `/lib64/ld-linux-x86-64.so.2`; runtime `/proc/self/maps` check prints `zero_rocm_maps=true`.
- **Offline `.hsaco` ISA audit (`kernels/check_isa.py`):**
  - `hix2_doorbell_ping` (`kernels/asm/doorbell_ping.s`): `wave=32 vgpr=3/8 sgpr=7 lds=0B scratch=0B`
  - `hix2_fwht128_f16` (`kernels/hip/fwht128_dpp.hip`): `wave=32 vgpr=15/48 sgpr=14 lds=0B scratch=0B`
- **Live GPU verification & cross-backend bit-exact parity:**
  - `KfdAql` (`--backend kfd --gpu 1 --iters 1000`):
    - `doorbell_ping`: `min=11.60 us  p50=12.40 us  p99=32.94 us`
    - `fwht128_dpp` (`8192` elems, `col_off=384`): `max_abs_err_vs_f64=0.000e0 (fp16_ulp_diff_elems=0/8192)`
    - `kfd_evicted_ms_delta=0 ms`
  - `HipThin` (`HIP_VISIBLE_DEVICES=1 ... --backend hip --gpu 0 --allow-gpu0 --iters 200`):
    - `doorbell_ping`: `min=17.35 us  p50=17.65 us  p99=24.08 us`
    - `fwht128_dpp` (`8192` elems, `col_off=384`): `max_abs_err_vs_f64=0.000e0 (fp16_ulp_diff_elems=0/8192)`
    - `cross-backend bit-exact parity: 0 differing bytes`
    - `kfd_evicted_ms_delta=0 ms`
- **GFX10 / Linux `7.1.7` KFD Bring-up Note:** On Navi21 (`gfx1030`), direct `/dev/kfd` AQL bring-up uses `KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP` (HDP coherency page), `AMDKFD_IOC_SVM` CWSR registration (`PREFETCH_LOC = gpu_id`), and an idempotent 1 ms doorbell re-ring in `waitSignal` when `rptr < write_idx` to absorb async `MAP_QUEUES` / GFXOFF wakeup latency (zero overhead on the fast path).

## Build & Run

```bash
# Host tests + offline RDNA2 .hsaco build & ISA audit
zig build test
zig build -Doptimize=ReleaseFast

# Primary zero-ROCm /dev/kfd HAL (V620 GPU 1 on par1-cs25; GPU 0 reserved)
./zig-out/bin/hix2-smoke --backend kfd --gpu 1 --iters 1000 --dump-out zig-out/kfd_fwht.bin

# Optional libamdhip64.so parity check on identical .hsaco binaries
HIP_VISIBLE_DEVICES=1 ./zig-out/bin/hix2-smoke --backend hip --gpu 0 --allow-gpu0 --iters 200 --compare zig-out/kfd_fwht.bin
```
