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
- **GFX10 / Linux `7.1.7` KFD Bring-up Note:** On Navi21 (`gfx1030`), direct `/dev/kfd` AQL bring-up uses an immediate 4 KiB faulted-page `AMDKFD_IOC_SVM` prefetch (`PREFETCH_LOC = gpu_id`) right after `IOC_ACQUIRE_VM` to wake `S: 0Mhz *` GFXOFF synchronously before memory-policy/BO mappings (zero sleeps, zero queue bounces), plus `KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP` (HDP coherency page), `AMDKFD_IOC_SVM` CWSR registration (`PREFETCH_LOC = gpu_id`), and an idempotent 1 ms doorbell re-ring in `waitSignal`.

## Phase 1A Status — Verified on `par1-cs25` (Radeon PRO V620, `gfx1030`)

Verified on `par1-cs25` (`192.168.1.84`), V620 GPU 1 (`gpu_id=5110`, `/dev/dri/renderD129`), cold-started directly from `S: 0Mhz *` GFXOFF (and cross-verified cold on GPUs 2 and 3):

- **Offline `.hsaco` ISA audit (`kernels/check_isa.py`):**
  - `hix2_fwht128_scale_f16` (`kernels/hip/fwht128_dpp.hip`): `wave=32 vgpr=15/48 sgpr=14 lds=0B scratch=0B` (fuses `inv_col_scale` + TP `act_offset`/`k_local` zero-padding + Knuth signs + zero-LDS Wave32 FWHT-128)
  - `hix2_hi2_gemv_f16` (`kernels/hip/hi2_gemv_rdna2.hip`): `wave=32 vgpr=60/64 sgpr=58 lds=2048B scratch=0B` (verified `v_perm_b32` INT3 decode, `v_dot2c_f32_f16` FP32 accumulation, `global_load_* slc` streaming)
- **Zero-copy HI2 v4.1 `.safetensors` & repacker:**
  - `zig build test`: all host unit tests pass (`elf_hsaco`, `safetensors`, `hi2_repack`, `.hix2pack` round-trip, TP `slice_stack` & FP64 oracle).
  - Live shard verification on `Hy4-flash-HI2-v4.1-3.5bpw/model-00010-of-00025.safetensors`: `tensors=32 hi2v4_tensors=32 sample=model.layers.1.mlp.experts.down.hi2v4_codes (i32[140038320])`.
- **Live GPU HI2 v4.1 GEMV parity & cross-backend check (`200` iters, vs FP64 CPU oracle):**
  - `gate_up_m1` (`M=1, R=2304 [i3=1317,i4=658,i2=329], K=2304`): `max_abs_err=9.766e-4`, `rel_l2=4.333e-4` (`KfdAql`: `min=52.54 us p50=54.42 us p99=58.46 us eff_bw=38.49 GB/s` incl. per-dispatch host sync; `HipThin`: `min=52.37 us p50=53.21 us`)
  - `gate_up_m8` (`M=8, R=2304, K=2304`): `max_abs_err=9.766e-4`, `rel_l2=3.366e-4`
  - `down_tp2_r1` (`M=1, R=2304, k_loc=576, col_off=512, act_off=64, k_pad=640`): `max_abs_err=4.883e-4`, `rel_l2=3.691e-4`
  - `down_tp4_r3` (`M=1, R=2304, k_loc=288, col_off=768, act_off=96, k_pad=384`): `max_abs_err=2.441e-4`, `rel_l2=2.665e-4`
  - **Cross-backend bit-exact parity (`KfdAql` vs `HipThin`):** `0 differing bytes` (`fwht` and `hi2`), `zero_rocm_maps=true`, `kfd_evicted_ms_delta=0 ms`.

## Phase 1B Status — Verified on par1-cs25 (Radeon PRO V620, gfx1030)

Verified end-to-end on `par1-cs25` (`gpu=3` / `renderD131`, `gpu_id=46192`, zero ROCm userspace mappings `zero_rocm_maps=true`):

- **Offline RDNA2 ISA Audit (`15/15` kernels, all `wave=32`, `scratch=0B`):**
  - `hix2_doorbell_ping`: `vgpr=3/8 (16w/simd) sgpr=7 lds=0B`
  - `hix2_fwht128_f16`: `vgpr=15/48 (16w/simd) sgpr=14 lds=0B`
  - `hix2_fwht128_scale_f16`: `vgpr=15/48 (16w/simd) sgpr=14 lds=0B`
  - `hix2_hi2_gemv_f16`: `vgpr=60/64 (4w/simd) sgpr=73 lds=2048B` (`M_tile=4` weight reuse + symmetric `1-v_perm_b32` fast path)
  - `hix2_rms_norm_f32_to_f16`: `vgpr=10/48 (16w/simd) sgpr=21 lds=32B`
  - `hix2_attn_res_f32`: `vgpr=33/64 (7w/simd) sgpr=42 lds=1312B`
  - `hix2_msg_gate_down_f32`: `vgpr=21/48 (10w/simd) sgpr=22 lds=9248B`
  - `hix2_msg_gate_mix_f32`: `vgpr=32/48 (8w/simd) sgpr=24 lds=512B`
  - `hix2_sconv_f32`: `vgpr=42/48 (5w/simd) sgpr=22 lds=0B`
  - `hix2_dense_gemv_f16`: `vgpr=12/48 (16w/simd) sgpr=22 lds=0B`
  - `hix2_kv_prep_f16`: `vgpr=57/64 (4w/simd) sgpr=51 lds=16B`
  - `hix2_rel_attn_decode_f16`: `vgpr=34/64 (7w/simd) sgpr=43 lds=32B`
  - `hix2_moe_router_topk8_f32`: `vgpr=24/48 (10w/simd) sgpr=30 lds=1280B`
  - `hix2_softcapped_swiglu_f16`: `vgpr=12/32 (16w/simd) sgpr=20 lds=0B`
  - `hix2_moe_weighted_accum_f32`: `vgpr=12/32 (16w/simd) sgpr=18 lds=0B`
- **Multi-M HI2 v4.1 GEMV Bench (`KfdAql` / `HipThin`):**
  - `gate_up_m1` (`M=1, 200 iters`): `KfdAql min=52.59 us p50=54.14 us p99=57.67 us eff_bw=38.69 GB/s`; `HipThin min=51.61 us p50=52.44 us eff_bw=39.95 GB/s`
  - `gate_up_m8` (`M=8, 50 iters`): `KfdAql min=101.07 us p50=102.79 us p99=107.72 us eff_bw=21.01 GB/s`; `HipThin min=98.35 us p50=99.66 us eff_bw=21.66 GB/s`
- **Standalone Op GPU Parity vs FP64 CPU Oracle (`zig build test` `4/4` pass):**
  - `rms_norm_add_f32`: `max_abs_err=2.384e-7`, `rel_l2=4.956e-8`
  - `softcapped_swiglu_f16`: `max_abs_err=0.000e0`, `rel_l2=0.000e0`
  - `attn_res_f32`: `max_abs_err=2.384e-7`, `rel_l2=7.074e-8`
  - `msg_gate_f32`: `max_abs_err=3.025e-6`, `rel_l2=1.564e-7`
  - `sconv_f32` (`static` / `dynamic`): `static_max=2.384e-7`, `dyn_max=2.384e-7`
  - `dense_gemv_f16`: `max_abs_err=0.000e0`, `rel_l2=0.000e0`
  - `kv_prep` + `rel_attn`: `kv_max=0.000e0`, `attn_max=3.052e-5`
  - `router_topk8` + `moe_accum`: `ids_match=true`, `w_max=1.192e-7`, `acc_max=1.907e-6`
- **End-to-End `TP=1` Full-Layer Parity (FP64 CPU Oracle & PyTorch `vllm-inkling2-qlinear`):**
  - `inkling2_layer0` (`TP=1, M=2, pos=12`, sliding + `StaticSconv` + boundary + `HI2_MoE`): `max_abs_err=6.933e-3 rel_l2=5.841e-4 ref_max=1.220e1` vs FP64 oracle; `max_abs_err=9.745e-3 rel_l2=8.323e-4 ref_max=1.220e1` vs PyTorch
  - `inkling2_layer11_p1` (`TP=1, M=1, pos=12000`, Full + `LogScale` + `AttnRes3` + `MsgGate` + `DynSconv` + `HI2_MoE`): `max_abs_err=7.923e-3 rel_l2=5.454e-4 ref_max=1.054e1` vs FP64 oracle; `max_abs_err=1.079e-2 rel_l2=8.331e-4 ref_max=1.055e1` vs PyTorch
  - **Cross-backend bit-exact parity (`KfdAql` vs `HipThin`):** `0 differing bytes` across `fwht`, `hi2`, and `layer0`, `kfd_evicted_ms_delta=0 ms`.

## Phase 2 Status — Verified on `par1-cs25` (Radeon PRO V620, `gfx1030`)

Verified end-to-end on `par1-cs25` (`192.168.1.84`, V620 `gpu=3` / `renderD131`, `gpu_id=46192`), with zero ROCm libraries linked (`ldd zig-out/bin/hix2-smoke`), `zero_rocm_maps=true`, and `7/7` host tests passing (`zig build test --summary all`):

- **Offline RDNA2 ISA Audit (`19/19` kernels PASS, all `wave=32`, `scratch=0B`):**
  - `hix2_kv_prep_paged_f16`: `vgpr=61/64 (4w/simd) sgpr=67 lds=16B`
  - `hix2_rel_attn_split_paged`: `vgpr=35/64 (7w/simd) sgpr=56 lds=32B`
  - `hix2_rel_attn_split_reduce`: `vgpr=17/32 (12w/simd) sgpr=22 lds=0B`
  - `hix2_decode_megakernel`: `vgpr=62/64 (4w/simd) sgpr=82 lds=1128B` (`72` CTAs × `256` threads = `576` resident waves)
- **Test A (`paged_split_kv`, `SPLIT_KV=256`, `pos=1199..1200`, `splits=5`):**
  - `fp16` vs FP64 oracle: `max_abs=1.526e-5 rel_l2=1.239e-5`
  - `batch_invariance` (`M=1` vs `M=2` at `pos=1200`): `0 differing bytes`
  - `int8_per32` (`144 B/head`, `sdot4`) vs FP64 oracle: `max_abs=3.052e-5 rel_l2=1.781e-5`
  - `int8_144B vs fp16_unquantized`: `rel_l2=4.989e-3 max_abs=5.131e-4`
- **Test B (`megakernel_48v`, persistent 48-visit Inkling-2-Mini decode, 4 autoregressive greedy steps `42 -> 65 -> 3640 -> 101 -> 2045`):**
  - `fp16` vs Zig FP64 oracle (`step=0..3`): `4/4` exact tokens (`65, 3640, 101, 2045`), `logits_rel_l2=4.147e-3..6.234e-3`, `taps_rel_l2=4.888e-3..5.695e-3` (`tap0=1.642e-3..2.069e-3`, `tap1=3.613e-3..4.095e-3`)
  - `int8_per32` vs Zig FP64 INT8 oracle (`step=0..3`): `4/4` exact tokens (`65, 3640, 101, 2045`), `logits_rel_l2=8.751e-3..1.213e-2`, `taps_rel_l2=9.697e-3..1.213e-2`
  - `int8_vs_fp16_unq` (`step=0..3`): `4/4` exact tokens, `logits_rel_l2=1.377e-2..2.474e-2`
  - `torch_phase2_ref` (`HIX2P2R1`, `step=0..3`): `4/4` exact tokens (`65, 3640, 101, 2045`), `logits_rel_l2=6.116e-3..7.529e-3`, `taps_rel_l2=6.192e-3..7.844e-3`
  - **Cross-backend bit-exact parity (`KfdAql` vs `HipThin`):** `0 differing bytes`, `kfd_evicted_ms_delta=0 ms`
- **Test C (`ctx=2048` ITL Speedup, `0 AQL/tok` `StepPacket` doorbell ring vs per-op AQL baseline):**
  - `KfdAql` (`--gpu 3`): `seq_perop_aql_48v` `p50=100.01 ms/tok (10.00 tok/s)` -> `megakernel_48v (fp16)` `p50=85.01 ms/tok (11.76 tok/s, avg_cycles=8500633, speedup=1.18x)`, `(int8_per32)` `p50=84.48 ms/tok (11.84 tok/s, avg_cycles=8444841, speedup=1.18x)`
  - `HipThin`: `seq_perop_aql_48v` `p50=93.76 ms/tok (10.67 tok/s)` -> `megakernel_48v (fp16)` `p50=83.37 ms/tok (11.99 tok/s, avg_cycles=8325448, speedup=1.12x)`, `(int8_per32)` `p50=84.01 ms/tok (11.90 tok/s, avg_cycles=8401470, speedup=1.12x)`

## Build & Run

```bash
# Host tests + offline RDNA2 .hsaco build & ISA audit
zig build test --summary all
zig build -Doptimize=ReleaseFast

# Generate optional PyTorch Inkling-2-Mini reference fixtures
python3 tools/gen_layer0_ref.py --out zig-out/torch_layer0_ref.bin
python3 tools/gen_phase2_ref.py zig-out/torch_phase2_ref.bin

# Phase 2: Primary zero-ROCm /dev/kfd HAL + HipThin cross-backend parity (GPU 0 reserved)
./zig-out/bin/hix2-smoke --backend kfd --gpu 3 --phase2 \
  --torch-phase2-ref zig-out/torch_phase2_ref.bin --dump-phase2 zig-out/kfd_p2.bin
HIP_VISIBLE_DEVICES=3 ./zig-out/bin/hix2-smoke --backend hip --gpu 0 --allow-gpu0 --phase2 \
  --torch-phase2-ref zig-out/torch_phase2_ref.bin --compare-phase2 zig-out/kfd_p2.bin

# Primary zero-ROCm /dev/kfd HAL (Phase 0 + 1A + 1B; GPU 0 reserved)
./zig-out/bin/hix2-smoke --backend kfd --gpu 3 --iters 200 --phase1b \
  --dump-out zig-out/kfd_fwht.bin --dump-hi2 zig-out/kfd_hi2.bin \
  --dump-layer0 zig-out/kfd_layer0.bin --torch-ref zig-out/torch_layer0_ref.bin

# Optional libamdhip64.so parity check on identical .hsaco binaries
HIP_VISIBLE_DEVICES=3 ./zig-out/bin/hix2-smoke --backend hip --gpu 0 --allow-gpu0 --iters 200 --phase1b \
  --compare zig-out/kfd_fwht.bin --compare-hi2 zig-out/kfd_hi2.bin \
  --compare-layer0 zig-out/kfd_layer0.bin --torch-ref zig-out/torch_layer0_ref.bin
```
