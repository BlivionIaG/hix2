# `hix2`

Bare-metal, zero-framework LLM/VLM inference engine for AMD RDNA2 (`gfx1030`, Radeon PRO V620), built specifically around **Inkling-2-Mini** (`inkling2_loop`, full multimodal Vision + Text + DSpark/MTP) and **HI2 v4.1** (`BlivionIaG/hi2`) at **TP = 1, 2, 4**.

## Non-Negotiable Invariant: Never Trade Quality for Speed

> **WE MUST NOT TRADE QUALITY FOR SPEED.** Every optimization in `hix2`—from AMDGCN assembly down to speculative verification and HTTP serving—must preserve mathematical, numerical, and distributional fidelity. Speedups that degrade perplexity, KL divergence, greedy token exactness, vision accuracy, or sampling distribution are unconditionally rejected.

- **FP32 accumulation everywhere** (`v_dot2_f32_f16`, `v_dot4_i32_i8` / `sdot4`, `RMSNorm`, `AttnRes`, `MessageGate`, attention softmax/log-scaling, `Sconv`, `DSpark`, and logit softcapping `30.0`).
- **Deterministic rank-ordered TP reduction** (`rank 0 -> 1 -> ... -> W-1` in FP32 across all 48 visits).
- **Exact `HI2 v4.1` semantics** (`col_off` / `act_offset` 128-tile alignment, exact `cb2`/`cb3`/`cb4` tables, zero shortcuts in `FWHT-128`).
- **Exact `DSpark` (`bf16` taps) & 100% lossless Leviathan/Chen rejection sampling** (`0` distribution drift).

## Design Summary

- **Zero-ROCm Target Runtime:** Single-process **Zig 0.17.1** host (`.dependencies = .{}`, zero third-party Zig dependencies) talking directly to `/dev/kfd` AQL usermode queues + 64-bit PCIe doorbell MMIO (`KfdAql`). We also ship a static `x86_64-linux-musl` engine binary (`zig-out/bin/hix2`) and a **zero-ROCm distroless container** (`gcr.io/distroless/static-debian12:nonroot`, `25.3MB` disk / `4.71MB` content). An optional dynamic `dlopen("libamdhip64.so")` backend (`HipThin`, `--backend hip`) is kept **strictly for profiler (`rocprofv3`/`rocprof`) and debugger (`rocgdb`) compatibility** (until we build our own native profiler and debugger) and is disabled in static `musl`/distroless builds.
- **Offline RDNA2 ISA Kernels:** Static `.hsaco` objects compiled offline via AMD `clang 23` / `llvm-mc` / `ld.lld`—exploiting `v_dot2_f32_f16`, `v_dot4_i32_i8` (`sdot4`), `v_perm_b32` INT3 decode, DPP/permlane zero-LDS `FWHT-128`, 128-bit Buffer SRD OOB clamping, explicit `slc`/`glc` **128 MiB Infinity Cache** partitioning, MEC async compute queues, and **VCN 3.0** hardware media decode (with SDMA hard-banned).
- **Zero-Intermediate Decode & High-Throughput Prefill:** Persistent 72-CU megakernel spanning all 48 Inkling-2-Mini layer visits + inline DSpark tap capture and push-only P2P all-reduce; grouped `sdot4` A8 prefill with 3-pass worklists and dual-batch overlapped collectives.
- **OS & Serving Integration:** Linux `7.1.7` eBPF KFD/reclaim watchdog (non-BTF kprobes/tracepoints) and `io_uring` (`IO_URING_ZCRX` / `IO_URING_BPF`) OpenAI/Anthropic HTTP/SSE server.

## Documentation, Contribution Contract & ISA Tooling

- [CONTRIBUTING.md](CONTRIBUTING.md) — PR validation contract (adapted from `opengfx1030/vllm-rdna`: ABBA speed receipts, token-exact & noise-relative quality gates, `>= 100K` / `128K` mandatory context floor, zero-ROCm / ISA / KFD-eviction invariants), plus `vllm-rdna` TP=1/2/4 and `hix2` `1K–128K` reference baselines.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — full hardware utilization map, `TensorFold` prior-art synthesis, Dual HAL & `/dev/kfd` design, HI2 v4.1 ISA layout, 48-visit megakernel, TP=1/2/4 P2P protocol, eBPF/`io_uring` subsystem, and phased delivery roadmap.
- [`tools/pr_receipt.py`](tools/pr_receipt.py) — zero-dependency PR contract checker & ABBA (`base, head, head, base`) verdict runner (`--mode check` / `--mode abba`).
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
- **Test C (`ctx=2048` ITL Speedup, `0 AQL/tok` `StepPacket` doorbell ring vs per-op AQL baseline, persistent 48-visit decode megakernel `vgpr=100/128 sgpr=107 lds=13944B scratch=0B`, `41/41` ISA audits PASS, `12/12` host tests PASS):**
  - `KfdAql` (`--gpu 3`, `seq_perop_aql_48v` `min=99.71 ms/tok p50=100.04 ms/tok (10.00 tok/s)`):
    - `megakernel_48v (w8a16_fp16kv)`: **`min=9.74 ms/tok  p50=9.75 ms/tok (102.60 tok/s)`** (`avg_cycles=974284`, **`speedup=10.26x`**; `4/4` exact greedy tokens `65, 3640, 101, 2045`, `cos_sim=0.999534..0.999761`, `logits_rel_l2=2.184e-2..3.053e-2`)
    - `megakernel_48v (w8a16_i8kv)`: **`min=9.83 ms/tok  p50=9.83 ms/tok (101.70 tok/s)`** (`avg_cycles=982874`, **`speedup=10.17x`**; `4/4` exact greedy tokens `65, 3640, 101, 2045`, `cos_sim=0.999289..0.999690`, `logits_rel_l2=2.491e-2..3.769e-2`)
    - `megakernel_48v (fp16)`: `min=14.09 ms/tok  p50=14.09 ms/tok (70.95 tok/s)` (`avg_cycles=1409161`, `speedup=7.10x`; `4/4` exact greedy tokens, `logits_rel_l2=4.198e-3..6.228e-3`)
    - `megakernel_48v (int8_per32)`: `min=14.00 ms/tok  p50=14.01 ms/tok (71.38 tok/s)` (`avg_cycles=1400553`, `speedup=7.14x`; `4/4` exact greedy tokens, `logits_rel_l2=1.023e-2..1.412e-2`)
  - Initial Phase 2 Track A baseline (`vgpr=62/64`): `fp16` `18.44 ms/tok (54.24 tok/s, speedup=5.39x)`, `int8_per32` `18.78 ms/tok (53.24 tok/s)`, `HipThin` `18.49 ms/tok (54.10 tok/s)` (`0 differing bytes` vs `KfdAql`).

## Phase 3 Status — Verified on `par1-cs25` (Radeon PRO V620, `gfx1030`)

Verified end-to-end on `par1-cs25` (`192.168.1.84`, V620 `gpu=3` / `renderD131`, `gpu_id=46192`), with zero ROCm libraries linked (`ldd zig-out/bin/hix2-smoke`), `zero_rocm_maps=true`, and `7/7` host tests passing (`zig build test --summary all`):

- **Offline RDNA2 ISA Audit (`41/41` kernels PASS, all `wave=32`, `scratch=0B`):**
  - `hix2_decode_megakernel`: `vgpr=64/64 (4w/simd) sgpr=64 lds=10024B` (`72` CTAs × `256` threads)
  - `hix2_dense_gemm_128x128`: `vgpr=232/256 (1w/simd) sgpr=36 lds=32768B`
  - `hix2_dense_gemm_64x128`: `vgpr=187/256 (1w/simd) sgpr=36 lds=49152B`
  - `hix2_moe_prefill_a8_v8`: `vgpr=194/256 (1w/simd) sgpr=26 lds=4480B` (`sdot4` A8 byte-lane HI2)
  - `hix2_moe_fwht_i8_prefill`: `vgpr=56/64 (4w/simd) sgpr=39 lds=32B`
  - `hix2_moe_sort_tiles_prefill`: `vgpr=35/48 (7w/simd) sgpr=20 lds=9728B`
  - `hix2_moe_router_topk8_prefill`: `vgpr=18/48 (12w/simd) sgpr=24 lds=8704B`
  - `hix2_prefill_attn_tiled_fp16` / `_i8`: `vgpr=206/256` / `205/256 (1w/simd) lds=32032B`
  - `hix2_prefill_kv_prep_paged`: `vgpr=47/64 (5w/simd) sgpr=56 lds=528B`
- **Standalone Prefill Kernels:**
  - `dense_gemm_128x128 (M=128, K=256, f16+f32 multi-seg)`: `rel_l2=(0.000e0, 0.000e0)`; `dense_gemm_64x128 (M=64, K=256)`: `rel_l2=0.000e0`
  - `hi2_prefill_a8_v8`: `(M=64, R=512, K=512)` vs FP64 `rel_l2=8.391e-3 max_abs=1.152e-1`; `w2+swiglu (M=16, R=2304, K=1152)` vs FP64 `rel_l2=8.720e-3 max_abs=7.109e-1`; `routed CPU-A8 (M=4, top_k=8, emod=16, R=512, K=512)` exact A8 oracle **`rel_l2=0.000e0 max_abs=0.000e0`**
  - `prefill_attn_tiled (M=32, win=1024/0, fp16/int8_per32)`: `rel_l2=2.604e-4..5.238e-3`
- **`L=64` 48-Visit Prefill + `pos=64` Seamless Decode Handoff (`HIX2P3R2`):**
  - `prefill_48v FP16 quality gate`: `tok_64=1613 (fp16_top1=749, rank=2/5, gap=0.0040) cos_sim=0.992414 logits_rel_l2=1.232e-1 tap_cos=0.992025`
  - `prefill_48v (L=64, A8 parity)`: `tok_64=1613 (torch_a8=2401, rank=3/5) cos_sim=0.989874 logits_rel_l2=1.423e-1`
  - `decode_handoff (pos=64 from prefill KV/conv, in=2401)`: `tok_65=3241 (torch=3241, rank=1/5) cos_sim=0.995699 logits_rel_l2=9.270e-2 tap_cos=0.994454`
  - **Cross-backend bit-exact parity (`KfdAql` vs `HipThin`):** `0 differing bytes`, `kfd_evicted_ms_delta=0 ms`
- **Track B Prefill Throughput (`c=1, chunk=512, fp16`, target `>= 1,500 tok/s`):**
  - `KfdAql` (`--gpu 3`): `L=1024`: **`min=458.45 ms (2233.6 tok/s) p50=458.80 ms (2231.9 tok/s)`**; `L=16384`: **`min=8279.13 ms (1979.0 tok/s) p50=8337.23 ms (1965.2 tok/s)`**
  - `HipThin` (`--gpu 0 --allow-gpu0`): `L=1024`: `min=517.39 ms (1979.2 tok/s) p50=518.26 ms (1975.9 tok/s)`; `L=16384`: `min=9321.93 ms (1757.6 tok/s) p50=9384.82 ms (1745.8 tok/s)`

## Long-Context (`>= 100K` / `128K`) Contract Baseline — Verified on `par1-cs25`

Dynamic split-KV scaling (`sk_shift=4..14`, `num_splits <= 65` up to `1,048,576` tokens), `8.66 GiB` 48-visit VRAM arena sizing, and `131,072` (`128K`) contract gates (`--contract`) verified on `par1-cs25` (`--backend kfd --gpu 3`, `kfd_evicted_ms_delta=0 ms`):

- **`128K` Split-KV Needle Parity (`pos=131,072`, `64 × 2048` splits, needle @ `65,536`):** `fp16` `needle_cos=1.000000`, `int8_per32` `needle_cos=0.999995` (`rel_l2=0.000e0` vs FP64 CPU oracle).
- **`128K` 48-Visit Parity & Deterministic Replay (`ctx=131,072`, 4 steps):** `0 differing bytes` across `fp16`, `w8a16_fp16kv` (`cos_sim=0.999568`), `int8_per32` (`cos_sim=0.999765`), and `w8a16_i8kv` (`cos_sim=0.999210`).
- **Multi-Context Decode ITL (`c=1`):** `w8a16_i8kv` `102.16 tok/s` (`1K`) -> `101.05` (`2K`) -> `87.63` (`16K`) -> `76.39` (`32K`) -> **`48.22 tok/s` (`20.74 ms`, `128K`)**; `w8a16_fp16kv` `101.38 tok/s` (`1K`) -> **`45.18 tok/s` (`22.13 ms`, `128K`)**. Full baseline & PR gate table in [CONTRIBUTING.md](CONTRIBUTING.md).

## Infinity Cache L3 FlashAttention, Batched Decode, CWSR Fix & `175W` Qualification

Verified on `par1-cs25` (`175W` V620 power cap, `58/58` ISA audits `wave=32 scratch=0B`, `11/11` host tests, `zero_rocm_maps=true`, `kfd_evicted_ms_delta=0 ms`, `DMESG_CLEAN`):

- **Zero-ROCm KFD CWSR Trap-Handler + CVE-2026-99981 SDMA-Drain Fix (`kfd_aql.zig`):** Drains VM page-table init SDMA work before `IOC_ACQUIRE_VM`, registers `IOC_SET_SCRATCH_BACKING_VA` and `IOC_SET_TRAP_HANDLER` (`s_endpgm`), and pre-faults the full 24 MiB CWSR buffer. Passed overlapping 2-process CWSR preemption stress on `175W` `--gpu 4` (`rc=0/0`, `kfd_evicted_ms_delta=0 ms`, `DMESG_CLEAN`).
- **Infinity Cache (128 MiB L3) Split-KV Prefill FlashAttention (`--bench-attn`, `gpu=2`):** `kTileThreads=128` (`RPT=6`, `hix2_prefill_attn_l3_split_fp16` `vgpr=234/256`, `hix2_prefill_attn_l3_combine` `vgpr=34/48`, `v_exp_f32` HW `exp2`, scalar `bva[4]` paging, nontemporal partial O/m/l stores). Parity vs `S=1`: all `<= 5.0e-4` **PASS**.
  - `fp16 M=512`: `L=16K` `S=4: 4.204 ms` (**`24.14 TF`**, `1.09×`); `L=32K` `S=8: 9.967 ms` (**`20.52 TF`**, `1.11×`); `L=128K` `S=8: 39.300 ms` (**`20.94 TF`**, `1.16×` over `S=1`).
  - `int8_per32 M=512`: `L=16K` `S=4: 4.744 ms` (**`21.39 TF`**, `1.03×`); `L=128K` `S=8: 43.219 ms` (**`19.04 TF`**, `1.12×`).
- **48-Visit Chunked Prefill at `175W` (`--phase3`, `fp16`):**
  - `gpu=0`, `chunk=512`: `L=1,024`: `553.85 ms` (`1,848.9 tok/s`); `L=16,384` (`S=4`): `9,848.44 ms` (`1,663.6 tok/s`); `L=32,768` (`S=8`): `21,254.89 ms` (`1,541.7 tok/s`).
  - `gpu=4` (post-CWSR fix): `chunk=512` `L=1,024`: `530.02 ms` (`1,932.0 tok/s`), `L=16,384`: `9,445.51 ms` (`1,734.6 tok/s`), **`L=131,072` (`128K`): `114,766.70 ms` (`1,142.1 tok/s`)**; `chunk=1024` `L=1,024`: `494.36 ms` (**`2,071.4 tok/s`**), `L=16,384`: `8,845.79 ms` (**`1,852.2 tok/s`**), **`L=131,072` (`128K`): `109,835.16 ms` (`1,193.4 tok/s`)**, `DMESG_CLEAN`.
- **Multi-Query Infinity Cache L3 Split-KV Decode Attention (`--bench-decode-l3`, `gpu=4`, `175W`):** Ref-counted prefix-sharing pager (`KvConvPager.sharePrefixBlocks`) + cooperative 3-wave CTAs (`hix2_decode_l3_mq{4,8}_{fp16,i8}`, `scratch=0B`, zero `flat_load_`) loading each 16-token KV block once into LDS across shared-prefix concurrent streams (`c=4..8`) and DSpark verification drafts (`K=2..4`).
  - Parity (`fp16` & `int8_per32`): Gate A (`shared_pure` `c=4, 8`, `shared_mix32` `c=8`) and Gate B (`dspark` `K=2..4`) at `16K/128K` all pass **`rel_l2 <= 7.298e-6`**; 48-visit E2E **`parity=exact`**.
  - Isolated `128K` speedups: `fp16` `shared_pure` `c=4` **`2.25×`**, `c=8` **`2.35×`**, `dspark` `K=2` **`2.01×`** (`218.4 GB/s`), `K=4` **`2.36×`**; `int8_per32` `shared_pure` `c=4` **`2.15×`**, `c=8` **`1.70×`**, `dspark` `K=4` **`1.77×`**.
  - 48-visit E2E `128K` shared-prefix (`w8a16_fp16kv` / `w8a16_i8kv`): `c=4` `49.07 tok/s` (**`1.52×`**) / `42.13 tok/s` (**`1.34×`**); `c=8` **`64.73 tok/s` (`1.58×`)** / `52.97 tok/s` (**`1.32×`**).
- **Multi-Sequence Batched Decode (`--concurrency`, `175W`):**
  - Parity: `batched_solo_vs_c4` / `c8` **`0` differing tokens & `0` differing logit bytes** (`fp16`, `w8a16_fp16kv`, `w8a16_i8kv`); `batched_vs_megakernel` (`pos=1024`, 4 steps) **`4/4` exact token match** (`min_cos=0.999989 / 0.999936 / 0.999908`).
  - `w8a16_fp16kv` / `w8a16_i8kv` scaling (`gpu=4`, `ctx=2,048`): `c=1 mega=99.82 / 100.35`, `c=8=119.96 / 120.09 agg tok/s`; `ctx=16,384`: `c=8=99.43 / 98.28 agg tok/s` (`DMESG_CLEAN`).
  - Standalone `--phase2` at `175W` (`gpu=4`, `ctx=2,048`): `w8a16_fp16kv` **`101.24 tok/s`**, `w8a16_i8kv` **`100.41 tok/s`**, `fp16` `70.54 tok/s`, `int8_per32` `70.73 tok/s`.
- **Phase 3B — Zero-ROCm DSpark / MTP Speculative Decoding (`--dspark`, `gpu=4`, `175W`):**
  - `11` Wave32 HIP kernels in `kernels/hip/inkling2_dspark.hip` (`69/69` ISA audits `wave=32 scratch=0B`, zero `flat_load_`), `16/16` host tests, lossless Leviathan/Chen verification + target conv/KV snapshot rollback (`ConvStateSnapshot`, `runVerifyRange48Visit`).
  - Gate 1 (CPU FP64 parity, `K=7`): `full V=4096` `bb_rel_l2=1.234e-3`, `logits_rel_l2=2.164e-3`, **`7/7` tok match**; `hot V=1024` `logits_rel_l2=2.165e-3`, **`7/7` tok match**.
  - Gate 2 (Closed-loop `48v target + DSpark K=4` lossless greedy): **`16/16` exact tokens (`0` divergence)**.
  - Gate 3 (Inkling-2-Mini `H=2304`, `inter=9216`, `3` layers): with `--draft-vocab` `32,768` (`inkling2-mini-draft-vocab-32768.npy`), `ctx=2K` **`2.762 ms`** (`K=2`) / **`3.172 ms`** (`K=7`, vs `6.740 ms` `full_200058`); `ctx=16K` `3.298 ms` (`K=2`) / `3.737 ms` (`K=7`); **`ctx=128K` `8.603 ms` (`K=2`) / `9.039 ms` (`K=7`)**, `kfd_evicted_ms_delta=0 ms`, `DMESG_CLEAN`.
- **Phase 3C — `.hix2pack` Warm-Pack (`io_uring`), Multi-Shard Safetensors & Pure-Zig BPE Tokenizer (`--test-loader`, `33/33` host tests):**
  - 128 B-aligned `.hix2pack` writer/reader with SHA256 verification and `std.os.linux.IoUring` payload reads (`io_uring=true`), canonical `model.llm.*` key map, and `HI2 v4.1` `repackHi2Slice`.
  - Validated `SafetensorsDir` on `Hy4-flash-HI2-v4.1-3.5bpw` (`25` shards, `2,530` keys, `82` HI2 expert groups) and `tokenizer.zig` on `tokenizer.json` (`120,832` vocab, `119,744` merges, exact token-ID match vs Python HF `tokenizers` + streaming UTF-8 `StreamDecoder`).
- **Phase 3E — Zero-ROCm Vision Pipeline: VCN 3.0 Probe & Queue 1 23-Block ViT (`--vision`, `gpu=4`, `175W`):**
  - `9` Wave32 HIP kernels (`inkling2_vit.hip`, `78/78` total ISA audits `wave=32 scratch=0B`, zero `flat_load_`), zero-ROCm `/dev/dri/renderD132` DRM probe (`vcn_dec=3.0 rings=0x1 vcn_jpeg=3.0 rings=0x1`), pure-Zig PNG/BMP/PPM/base64 + 8×8 checkerboard alpha preprocessor.
  - CPU FP64 parity (2-img, 2-layer `Queue 1 -> Queue 0` barrier): `clip_bf16` **`rel_l2=6.290e-4`**, `exact` **`rel_l2=7.897e-4`**. Full **23-block Inkling-2-Mini ViT** (`16×16` cells = `1,025` ViT tokens) + O(1) `inject_embeds`: **`dev_p50=52.04 ms`**, **`e2e_p50=52.26 ms`**, `parity=exact`, `DMESG_CLEAN`.
- **Phase 3D — `HazardTracker`, Block `RadixTree`, Continuous Batching & `io_uring` Server (`--bench-sched`, `--test-server`, `gpu=4`/`gpu=6`):**
  - Decode-first continuous-batching scheduler (`MAX_SEQS=8`) with `HazardTracker` VA barriers and 16-token `RadixTree` prefix cache + `SeqPrefixSnapshot`: 4× shared-prefix concurrent requests achieved **`24/24` exact parity** vs cold prefill (`radix_hits=4`, `saved_tok=1024`, `wall=589.03 ms` on `--gpu 6` / `647.76 ms` on `--gpu 4`, `kv_leaks=0`).
  - Pure-Zig `IoUring` HTTP/1.1 + OpenAI/Anthropic SSE server (`--test-server` / `--serve`): **`5/5` loopback E2E checks PASS** (`/health`, `/v1/models`, `/v1/completions`, multimodal base64 `/v1/chat/completions` SSE via Queue 1 ViT, Anthropic `/v1/messages` SSE), `kv_leaks=0`, `kfd_evicted_ms_delta=0 ms`.
- **Real Inkling-2-Mini HI2 v4.1 3.5bpw End-to-End Qualification (`--pack-model` + `--test-real-inkling2`, `par1-cs25 --gpu 4`, `35/35` host tests, `ldd` glibc-only):**
  - `.hix2pack` streaming pack: **`1,009` entries, `24.25 GiB` payload** (`26,041,279,360` B, `flags=0x7`, `sha256_ok=true`), loaded on 1× V620 (`vocab=200058`, `experts=128`, `split_w13=true`, `hot_draft=32768`, `total_vram=26298 MiB`).
  - Numerical & generation parity vs PyTorch `Inkling2LoopForConditionalGeneration`: `real_step0_logits` **`first_tok=19 (ref=19)`**, **`cos_sim=0.999357`**, `rel_l2=3.942e-2`; `real_gen_megakernel` 8 tokens in **`202.19 ms`** (`"4\n\nI’m trying to get"`); `real_c1_megakernel_vs_batched` **`cos_sim=0.999782`**, `rel_l2=2.107e-2` (`mk=202.19 ms` vs `batched=418.06 ms`).
  - Vision 23L ViT (`real_vit_23L`, 2×2 cells=4): **`rel_l2=4.196e-4`**, `max_abs=1.953e-3`; `real_vit_inject_embeds`: `logit_delta_rel_l2=2.259e-1`.
  - Lossless DSpark spec (`real_dspark_spec`): `lossless=bit_exact` (`2/12` accepted in 5 steps); VRAM prefix snapshot (`P=1280 > 1024`): `radix_hits=1`, `saved_toks=1280`, `bit_exact_toks={ 266, 68014, 1592, 149882 }`; GPU `hix2_sample_logits_f32` (`greedy_k1`, `topk16_u0`, `topp09_u0`): `tok=19 rank=1`; `zero_rocm_maps=true`, `kfd_evicted_ms_delta=0 ms`.
  - Post-edit regression checks (`--bench-decode-l3` on `--gpu 2`: `128K c=8` `w8a16_fp16kv` `65.88 tok/s` `1.47×`, `w8a16_i8kv` `54.36 tok/s` `1.22×`; `--vision`, `--dspark`, `--bench-sched`, `--test-server` on `--gpu 6`; `--test-loader` on `publish-Inkling-2-Mini-HI2-3.5bpw` `shards=2 keys=1505 hi2_experts=48`, `tokenizer.json` `vocab=200058 merges=424413 roundtrip=exact`) all pass with `kfd_evicted_ms_delta=0 ms`.

## Phase 4 Status — Single-Process `TP=2,4` Bare-Metal P2P, eBPF & Zero-ROCm Distroless Release

Verified on `par1-cs25` (`192.168.1.84`, V620 GPUs `2, 3, 4, 5, 6, 7` — GPU 0 reserved), with **`38/38` host unit tests (`10/10` steps)** passing, all `.hsaco` kernels passing `[ISA-AUDIT PASS]` (`wave=32`, `scratch=0B`), `ldd ./zig-out/bin/hix2-smoke` linking strictly `linux-vdso.so.1`, `libc.so.6`, `/lib64/ld-linux-x86-64.so.2`, `zero_rocm_maps=true`, and `kfd_evicted_ms_delta=0 ms`:

- **Single-Process Cross-GPU Peer BAR & Push-Only P2P Collective (`p2p_tp.zig`, `kernels/hip/p2p_allreduce.hip`, `--test-p2p`):**
  - Cross-maps each GPU's `device_uncached` staging buffer into peer GPUs inside a single process (`AMDKFD_IOC_MAP_MEMORY_TO_GPU`) on the same PEX88096 switch (`buses=0xdd,0xe0,0xe3,0xe6`, `same_pex_switch=true`).
  - Deterministic rank-ordered (`rank 0 -> 1 -> ... -> W-1`) FP16/FP32 push-only all-reduce (`4608B..2MiB`: `max_abs=0.000e0`, `rank_diff_bytes=0`) and 8-byte tie-preserving distributed vocab argmax (`rows=64`, `rank_exact=true`, `tie_break=exact`).
  - **`TP=2` (`gpus 4,5`):** `ar_4608B_f16 p50=27.81 us`, `ar_9216B_f32 p50=28.24 us`, `ar_64KB_f16 p50=30.25 us (2.17 GB/s)`, `stress_1000x_f32 p50=26.72 us aborts=0`, `kfd_evicted_ms_delta=0 ms`.
  - **`TP=4` (`gpus 4,5,6,7`):** `ar_4608B_f16 p50=32.43 us`, `ar_9216B_f32 p50=35.39 us`, `ar_64KB_f16 p50=48.45 us (4.06 GB/s)`, `stress_1000x_f32 p50=33.38 us aborts=0`, `kfd_evicted_ms_delta=0 ms`.
- **Non-BTF eBPF Watchdog & Host Integrity Guard (`ebpf/kfd_watch.bpf.c`, `src/sched/ebpf_monitor.zig`, `--gpu 4 --test-ebpf`):**
  - `zig build ebpf` compiles `zig-out/ebpf/kfd_watch.bpf.o` (`em_bpf=true sections=34 maps=true probes=4`: `reclaim`, `compact`, `kfd_evict`, `kfd_restore`).
  - Verifies `memlock_unlimited=true`, `compact_unevictable=0`, `allocstall_delta=0`, `compact_stall_delta=0`, `kfd_evicted_ms_delta=0 ms` (gracefully falls back to sysfs/procfs telemetry when `kernel.unprivileged_bpf_disabled=2`).
- **Sharded `TP=1, 2, 4` Real Inkling-2-Mini HI2 v4.1 & Synthetic Qualification (`--test-tp`, FP32 Stage E5 MoE reduction):**
  - **Real Inkling-2-Mini HI2 v4.1 (`publish-Inkling-2-Mini-HI2-3.5bpw` `.hix2pack`):**
    - `TP=1` (GPU 4 baseline): `vram=24670 MiB`, `prefill_16tok=117.38 ms`, `prefill_tok=220`, `itl_2k=22.65 ms (44.2 tok/s)`, `itl_16k=24.01 ms (41.6 tok/s)`
    - **`TP=2` (GPUs 4,5):** `vram_per_gpu=13278 MiB`, `rank_diff=0`, `aborts=0`, **`prefill_cos=0.999858`**, **`dec0_cos=0.999602`**, **`greedy_match=12/12`**, `ttft_16tok=78.82 ms`, `itl_2k=19.20 ms` (**`52.1 tok/s`**), `itl_16k=20.53 ms` (**`48.7 tok/s`**), `kfd_evicted_ms_delta=0 ms`
    - **`TP=4` (GPUs 4,5,6,7):** `vram_per_gpu=7583 MiB`, `rank_diff=0`, `aborts=0`, **`prefill_cos=0.999430`**, **`dec0_cos=0.999354`**, **`greedy_match=12/12`**, `ttft_16tok=77.82 ms`, `itl_2k=17.29 ms` (**`57.8 tok/s`**), `itl_16k=18.72 ms` (**`53.4 tok/s`**), `kfd_evicted_ms_delta=0 ms`
  - **Synthetic (`SEED_BASE`, `TP=1, 2, 4`):**
    - `TP=1`: `vram=2525 MiB`, `prefill_16tok=65.58 ms`, `prefill_tok=1443`, `itl_2k=10.22 ms (97.9 tok/s)`, `itl_16k=11.71 ms (85.4 tok/s)`
    - `TP=2`: `vram_per_gpu=1352 MiB`, `rank_diff=0`, `aborts=0`, `prefill_cos=0.987888`, `dec0_cos=0.986661`, `greedy_match=12/12`, `ttft_16tok=73.04 ms`, `itl_2k=9.77 ms` (**`102.3 tok/s`**), `itl_16k=11.17 ms` (**`89.6 tok/s`**), `kfd_evicted_ms_delta=0 ms`
    - `TP=4`: `vram_per_gpu=766 MiB`, `rank_diff=0`, `aborts=0`, `prefill_cos=0.987156`, `dec0_cos=0.989760`, `greedy_match=12/12`, `ttft_16tok=73.45 ms`, `itl_2k=8.54 ms` (**`117.1 tok/s`**), `itl_16k=10.10 ms` (**`99.0 tok/s`**), `kfd_evicted_ms_delta=0 ms`
- **Zero-ROCm Static `musl` Engine, Distroless Container & Release Automation:**
  - `zig build -Doptimize=ReleaseFast -Dtarget=x86_64-linux-musl` produces a standalone **`statically linked`** engine (`zig-out/bin/hix2`); `Dockerfile` packages `bin/hix2`, `.hsaco` objects, and `ebpf/kfd_watch.bpf.o` into **`gcr.io/distroless/static-debian12:nonroot`** (`hix2:distroless`, **`25.3MB` disk / `4.71MB` content**, zero ROCm libraries).
  - Verified live inside `hix2:distroless` with no ROCm mounted (`--device=/dev/kfd --device=/dev/dri --ulimit memlock=-1:-1`): `--gpu 4 --test-ebpf` PASS, `--tp 2 --gpus 4,5 --test-p2p` PASS, and `--tp 2 --gpus 4,5 --test-tp` PASS (`zero_rocm_maps=true`, `kfd_evicted_ms_delta=0 ms`).
  - Release-tag CI/CD (`.github/workflows/release.yml`) automatically builds and publishes the GHCR distroless container + `hix2-<tag>-linux-x86_64-gfx1030.tar.gz` + `SHA256SUMS.txt` on every `v*` tag push.
- **Post-Final-Edit Phase 3 Regressions:**
  - `--gpu 4 --phase3`: `L=1024` `521.37 ms (1964.1 tok/s)`, `L=16384` `9293.82 ms (1762.9 tok/s)`, `prefill_48v (L=64)` `tok_64=749, tok_65=2755`.
  - `--gpu 2 --bench-decode-l3`: `128K c=8` `w8a16_fp16kv` **`65.99 tok/s` (`1.46×`)**, `w8a16_i8kv` **`54.45 tok/s` (`1.22×`)**.
  - `--gpu 2 --bench-sched`: `exact_parity=24/24`, `radix_hits=4`, `saved_tok=1024`, `wall=581.05 ms`, `kv_leaks=0`, `hazards_avoided=14`.
  - `--gpu 2 --test-server`: `5/5` loopback E2E checks PASS (`kv_leaks=0`).
  - `--gpu 3 --vision`: `clip_bf16 rel_l2=6.290e-4`, `exact rel_l2=7.897e-4`, `vision_vit_23L` `dev_p50=52.76 ms e2e_p50=52.92 ms parity=exact`.
  - `--gpu 3 --dspark`: `dspark_cpu_parity` `7/7`, `closed_loop` `16/16`, `ctx=2K` `2.920 / 3.076 / 3.338 ms`, `ctx=128K` `8.730 / 9.281 ms`.

## Build & Run

```bash
# Host tests + offline RDNA2 .hsaco + eBPF build & ISA audit
zig build test --summary all
zig build -Doptimize=ReleaseFast
zig build -Doptimize=ReleaseFast isa-audit
zig build ebpf

# Zero-ROCm standalone static engine (`x86_64-linux-musl`) & distroless container (25.3MB disk / 4.71MB content)
zig build -Doptimize=ReleaseFast -Dtarget=x86_64-linux-musl
file ./zig-out/bin/hix2
docker build --target prebuilt -t hix2:distroless .
docker run --rm --device=/dev/kfd --device=/dev/dri --ulimit memlock=-1:-1 hix2:distroless --gpu 4 --test-ebpf
docker run --rm --device=/dev/kfd --device=/dev/dri --ulimit memlock=-1:-1 hix2:distroless --tp 2 --gpus 4,5 --test-p2p
docker run --rm --device=/dev/kfd --device=/dev/dri --ulimit memlock=-1:-1 hix2:distroless --tp 2 --gpus 4,5 --test-tp

# Phase 4 — Single-process P2P collective (`TP=2,4`), eBPF watchdog, and sharded TP parity + bench
./zig-out/bin/hix2-smoke --tp 2 --gpus 4,5 --test-p2p
./zig-out/bin/hix2-smoke --tp 4 --gpus 4,5,6,7 --test-p2p
./zig-out/bin/hix2-smoke --gpu 4 --test-ebpf
./zig-out/bin/hix2-smoke --tp 2 --gpus 4,5 --test-tp [--pack-file /path/to/inkling2-mini-hi2v41.hix2pack]
./zig-out/bin/hix2-smoke --tp 4 --gpus 4,5,6,7 --test-tp [--pack-file /path/to/inkling2-mini-hi2v41.hix2pack]

# Generate optional PyTorch Inkling-2-Mini reference fixtures
python3 tools/gen_layer0_ref.py --out zig-out/torch_layer0_ref.bin
python3 tools/gen_phase2_ref.py --out zig-out/p2_ref.bin
OMP_NUM_THREADS=4 python3 tools/gen_phase3_ref.py --out zig-out/p3_ref.bin

# Phase 3 + Contract Validation + Long-Context Baseline (`1K..128K`, zero-ROCm KFD)
python3 tools/pr_receipt.py --mode check --gpu 3 --prefill-len 32768,131072

# Isolated Infinity Cache L3 Split-KV FlashAttention micro-benchmark (`16K/32K/128K`, `S=1/4/8/16/32`)
./zig-out/bin/hix2-smoke --backend kfd --gpu 2 --bench-attn

# Multi-sequence batched decode parity (`solo == c4/c8`, `batched_vs_megakernel`) & concurrency sweep (`c=1..8`)
./zig-out/bin/hix2-smoke --backend kfd --gpu 4 --iters 10 --concurrency

# Multi-query Infinity Cache L3 Split-KV decode attention (shared-prefix c=4..8 & DSpark K=2..4, 16K..128K)
./zig-out/bin/hix2-smoke --backend kfd --gpu 4 --bench-decode-l3

# Phase 3B — Zero-ROCm DSpark / MTP speculative parity & Inkling-2-Mini latency benchmark
./zig-out/bin/hix2-smoke --backend kfd --gpu 4 --dspark --draft-vocab /home/chenco_adm/.cache/rdna/inkling2-mini-draft-vocab-32768.npy

# Phase 3C — .hix2pack (io_uring), multi-shard SafetensorsDir & pure-Zig BPE tokenizer parity check
./zig-out/bin/hix2-smoke --test-loader --model-dir /home/chenco_adm/models/Hy4-flash-HI2-v4.1-3.5bpw \
  --tokenizer /home/chenco_adm/models/Hy4-flash-HI2-v4.1-3.5bpw/tokenizer.json

# Streaming repack of Inkling-2-Mini HI2 v4.1 safetensors into 128 B-aligned .hix2pack + end-to-end real-weights qualification
./zig-out/bin/hix2-smoke --pack-model /path/to/publish-Inkling-2-Mini-HI2-3.5bpw --pack-out /tmp/inkling2-mini-hi2v41.hix2pack
./zig-out/bin/hix2-smoke --backend kfd --gpu 4 --test-real-inkling2 \
  --pack-file /tmp/inkling2-mini-hi2v41.hix2pack --ref-bin /tmp/inkling2_ref.bin \
  --draft-vocab /home/chenco_adm/.cache/rdna/inkling2-mini-draft-vocab-32768.npy \
  --tokenizer /path/to/publish-Inkling-2-Mini-HI2-3.5bpw/tokenizer.json

# Phase 3E — Zero-ROCm VCN 3.0 DRM probe & async Queue 1 23-block ViT parity + inject_embeds
./zig-out/bin/hix2-smoke --backend kfd --gpu 4 --vision

# Phase 3D — Continuous-batching scheduler (RadixTree + Hazards), loopback E2E server check, or production SSE server
./zig-out/bin/hix2-smoke --backend kfd --gpu 4 --bench-sched
./zig-out/bin/hix2-smoke --backend kfd --gpu 4 --test-server --tokenizer /home/chenco_adm/models/Hy4-flash-HI2-v4.1-3.5bpw/tokenizer.json
./zig-out/bin/hix2-smoke --backend kfd --gpu 4 --serve --pack-file /tmp/inkling2-mini-hi2v41.hix2pack \
  --draft-vocab /home/chenco_adm/.cache/rdna/inkling2-mini-draft-vocab-32768.npy \
  --tokenizer /path/to/publish-Inkling-2-Mini-HI2-3.5bpw/tokenizer.json --host 0.0.0.0 --port 8000

# Phase 2 + Long-Context (128K) Parity, Deterministic Repeat & Decode Sweep
./zig-out/bin/hix2-smoke --backend kfd --gpu 3 --iters 10 --phase2 --contract

# Phase 3 (Prefill + Seamless Decode Handoff + L=1024/16384 Bench): HipThin & KfdAql parity
HIP_VISIBLE_DEVICES=3 ./zig-out/bin/hix2-smoke --backend hip --gpu 0 --allow-gpu0 --phase3 \
  --torch-phase3-ref zig-out/p3_ref.bin --dump-phase3 zig-out/p3_hip.bin
./zig-out/bin/hix2-smoke --backend kfd --gpu 3 --phase3 \
  --torch-phase3-ref zig-out/p3_ref.bin --compare-phase3 zig-out/p3_hip.bin

# Phase 2 (Persistent 48-Visit Decode Megakernel): Primary /dev/kfd HAL + HipThin parity (GPU 0 reserved)
./zig-out/bin/hix2-smoke --backend kfd --gpu 3 --phase2 \
  --torch-phase2-ref zig-out/p2_ref.bin --dump-phase2 zig-out/kfd_p2.bin
HIP_VISIBLE_DEVICES=3 ./zig-out/bin/hix2-smoke --backend hip --gpu 0 --allow-gpu0 --phase2 \
  --torch-phase2-ref zig-out/p2_ref.bin --compare-phase2 zig-out/kfd_p2.bin

# Primary zero-ROCm /dev/kfd HAL (Phase 0 + 1A + 1B; GPU 0 reserved)
./zig-out/bin/hix2-smoke --backend kfd --gpu 3 --iters 200 --phase1b \
  --dump-out zig-out/kfd_fwht.bin --dump-hi2 zig-out/kfd_hi2.bin \
  --dump-layer0 zig-out/kfd_layer0.bin --torch-ref zig-out/torch_layer0_ref.bin

# Optional `--backend hip` parity/diagnostic path (strictly for rocprof/rocgdb profiler & debugger compatibility until a native hix2 profiler/debugger is built)
HIP_VISIBLE_DEVICES=3 ./zig-out/bin/hix2-smoke --backend hip --gpu 0 --allow-gpu0 --iters 200 --phase1b \
  --compare zig-out/kfd_fwht.bin --compare-hi2 zig-out/kfd_hi2.bin \
  --compare-layer0 zig-out/kfd_layer0.bin --torch-ref zig-out/torch_layer0_ref.bin
```
