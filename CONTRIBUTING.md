# Contributing to `hix2`

> **Hard rule: EVERY change is validated against target hardware (`par1-cs25` Radeon PRO V620, `gfx1030`) before (`base`) and after (`head`) on the same machine, same GPUs (`--backend kfd`), and same setup. Something you did not run is not a pass.**

> **Non-negotiable invariant: WE MUST NEVER TRADE QUALITY FOR SPEED.** Optimizations must preserve mathematical, numerical, and distributional fidelity across the full context range (**minimum max-context target: `>= 100K` tokens — `131,072` TP=1 floor, `180,000` TP=1 target, `1,048,576` TP=2/4 target**).

## Quick Hardware & Runtime Rules (`par1-cs25` / `gfx1030`)

- **Host:** `par1-cs25` (`192.168.1.84`). **Never connect to `192.168.1.176`** (different host).
- **GPU selection:** Select V620s via `--backend kfd --gpu <N>` (verify idle GPUs with `rocm-smi` first; **never run on HIP 0 / HIP 5 W7800s**, and `hix2-smoke` refuses `--gpu 0` without `--allow-gpu0`).
- **Zero-ROCm runtime:** `ldd zig-out/bin/hix2-smoke` must link ONLY `libc.so.6` / `linux-vdso.so.1` / `ld-linux-x86-64.so.2`, and `/proc/self/maps` must report `zero_rocm_maps=true`.
- **Zero KFD evictions:** Every benchmark and parity cell requires `kfd_evicted_ms_delta=0 ms`. Any non-zero eviction invalidates the measurement.
- **Wave32 & zero scratch:** All `hix2` offline `.hsaco` kernels must pass `kernels/check_isa.py` with `wave=32` and `scratch=0B` (`hix2_decode_megakernel` budget: `vgpr <= 128`, >=2 waves/SIMD).

## What Each Change Class Must Pass

Adapted directly from `opengfx1030/vllm-rdna`'s PR validation contract:

| Change class | Required checks |
|---|---|
| **Docs / tools / CI only** | Host unit tests (`zig build test`) + tool sanity check (`python3 tools/pr_receipt.py --help`). |
| **New or changed kernel / `.hip` / `.s`** | Offline ISA audit (`wave=32`, `scratch=0B`, VGPR cap) + standalone FP64/FP32 CPU oracle test across **every dispatched shape** reporting worst-element `max_abs` and `rel_l2`, plus `KfdAql` vs `HipThin` `0 differing bytes` parity; bug fixes add a regression test that fails on `base` and passes on `head`. |
| **Default runtime / decode / prefill path (unchanged numerics)** | **Token-Exact Gate** + **Speed Receipt** (at `1K`, `16K`, `32K`, and **`128K`** = `131,072` minimum context). |
| **Default runtime path (changed numerics)** | **Quality Gate** (noise-relative KL + fixed PPL/NLL/needle bounds) + **Speed Receipt** (up to `128K` minimum). |
| **Lossy feature (KV/act quant, approximations, etc.)** | **Opt-in only** (never silently change default FP16 behavior) + **Quality Gate** + task-eval A/B + explicit maintainer sign-off. |
| **Speculative decoding / DSpark** | **Quality Gate** + **Speed Receipt** + reported **mean acceptance length** (`> 1` with 100% lossless rejection sampling). |

Wait before publishing as Ready (`gh pr create --draft` before or as GPU qualification starts; promote via `gh pr ready` only after attaching the full passing receipt).

## Gate Definitions

### 1. Offline Build, Linkage & Host Unit Gate

Run cleanly from repo root on `par1-cs25`:

```bash
zig build test --summary all
zig build -Doptimize=ReleaseFast
ldd zig-out/bin/hix2-smoke   # no libamdhip64 / libhsa-runtime64 / librocblas / librccl
```

All host tests (`elf_hsaco`, `safetensors`, `hi2_repack`, `arena`, `kv_conv_pager` 128K/1M invariants, `computeSplitKv` `1K..1M`) and all `41/41` ISA audits (`wave=32`, `scratch=0B`) must pass.

### 2. Token-Exact Deterministic Gate (when numerics are expected unchanged)

1. `hix2-smoke --backend kfd --gpu <N> --phase2 --contract` must pass with **0 differing bytes** on:
   - `paged_split_kv batch_invariance` (`M=1` vs `M=2` at `pos=1200`)
   - `contract_det_repeat` (two independent persistent megakernel runs × 4 greedy steps at `ctx = 131,072` across `fp16`, `w8a16_fp16kv`, `int8_per32`, `w8a16_i8kv`)
   - `KfdAql` vs `HipThin` cross-backend parity (`0 differing bytes`)
2. When model-weight serving lands, greedy output token hashes (`base` vs `head`) must match on:
   - `EXACT_CELLS`: `1024:128:1:4`, `16384:128:1:2`, and **`131072:128:1:2`**
   - Concurrent batch replies (`c=4, 8`) must equal solo replies (`0 FAIL`).

### 3. Quality Gate (when numerics change — BOTH checks required)

1. **Noise-relative (`topk_kl`)**: Measure log-prob KL divergence of `head` vs `base` and keep it within the `base`-vs-`base` bootstrap noise floor (`head KL <= floor upper bound`; `top-1 agreement >= floor lower bound`).
2. **Fixed bounds & Long-Context Needle**:
   - **Kernel / 48-visit parity (`hix2-smoke --phase2 --contract`)**:
     - `long_ctx_128k_needle` (`pos=131,072`, `64 × 2048` splits, physical block permutation, depth-0.5 needle @ `65,536`): `needle_cos >= 0.99`, `rel_l2 <= 5.0e-3` (`fp16`) / `1.5e-2` (`int8_per32`), `max_abs <= 5.0e-2`.
     - `contract_48v_parity` (`ctx=131,072`): exact greedy argmax token match vs `fp16` reference and `cos_sim >= 0.9985` across `w8a16_fp16kv`, `int8_per32`, and `w8a16_i8kv`.
     - `megakernel_48v` (`ctx=2048`): exact greedy tokens + `cos_sim >= 0.998` vs FP64 CPU oracle & PyTorch fixture.
   - **Full-model serving gate (Inkling-2-Mini real weights)**:
     - Perplexity rise `<= 2%` (`max_ppl_rel <= 0.02`).
     - Teacher-forced NLL `mean |dlogp|` within calibrated bound (`<= 0.1027` on Inkling-2-Mini).
     - Real-weight Needle-In-A-Haystack (`FOUND`) at depths `32K, 64K, 128K` (`>= 100K` mandatory minimum) and `162K` (TP=1) / `1M` (TP=2,4).

### 4. Speed Receipt Matrix & ABBA Rule

Every PR changing kernels, scheduling, KV paging, or runtime dispatch reports the full multi-context matrix at **`1K / 16K / 32K / 128K`** (`131,072` minimum max context, greedy `temp=0`, `--ignore-eos`, fresh state, `kfd_evicted_ms_delta=0 ms`):

- **Current automated matrix (`tools/pr_receipt.py --mode check --gpu 3 --prefill-len 32768,131072`):**
  - Decode (`c=1`): `ctx = 1024, 2048, 16384, 32768, 131072` across `fp16`, `w8a16_fp16kv`, `int8_per32`, `w8a16_i8kv` (`min`, `p50`, `p99` ms/tok & `tok/s`).
  - Prefill (`c=1`): `L = 1024, 16384` (strict `>= 1,500 tok/s` floor on V620 TP=1) + long-context `L = 32768, 131072`.
- **Target serving matrix (once Phase 4 continuous batching lands, matching `vllm-rdna` `DEFAULT_CELLS` + `>= 100K` cell):**
  - `1024:512:1`, `1024:512:4`, `1024:512:8`
  - `16384:1024:1`, `16384:1024:4`, `16384:1024:8`
  - `32768:2048:1`, `32768:2048:4`
  - `131072:256:1` (**mandatory `>= 100K` context cell**)

**ABBA Verdict Rule (`--mode abba`):**
- Always run **4 fresh executions in `base, head, head, base` order** (`./tools/pr_receipt.py --mode abba --gpu <N> --base-bin <base> --head-bin <head>`).
- **IMPROVED:** Both `head` runs beat both `base` runs (`min(head_tok_s) > max(base_tok_s)`).
- **REGRESSED:** Both `head` runs lose to both `base` runs (`max(head_tok_s) < min(base_tok_s)`).
- **NO MEASURABLE DIFFERENCE:** Anything else (do not claim a speedup).

### 5. Concurrency Overlap & Stall Probe Gate (Phase 4 Serving Requirement)

Once continuous-batched multi-sequence decode + chunked prefill serving is wired:
- **Overlap (`c=4, 8`):** Active requests must overlap in time and aggregate `tok/s` at `c=N` MUST strictly exceed solo `c=1` `tok/s`.
- **Stall probe (`inject` and `reverse` at prefill lengths `4096, 16384` with active decoders):** Zero starved decoder streams; every active decoder emits tokens during every injected prefill chunk; report longest ITL gap, total stalled time, Jain fairness, and injected vs solo TTFT.

---

## Reference Performance Baselines (`par1-cs25`, Radeon PRO V620 `gfx1030`)

Use these two tables to track `hix2` against the `opengfx1030/vllm-rdna` reference baseline and detect regressions across every context tier.

### A. `vllm-rdna` Reference Baseline (Inkling-2-Mini Real Weights, HIP Graphs + RDNA2 C++/HIP)

Measured on `par1-cs25` (from `vllm-inkling2-qlinear/docs/rdna2/inkling2-serving.md`):

| Topology | Max Ctx | `b=1` Decode ITL (`4k`) | Concurrency Decode ITL (`4k`) | Long-Context Prefill | Long-Context Decode @ Depth | Status / Notes |
|---|---|---|---|---|---|---|
| **TP=1** (1× V620 `29.98 GiB`, FP16 + HI2) | `180,000` (`180,928` fit) | `19.1–19.3 ms` (**`51.8–52.3 tok/s`**) | `b=2: 23.2 ms`, `b=4: 30.0 ms`, `b=8: 39.9 ms`, `b=16: 48.2 ms` | **`648 tok/s`** @ `162,814` tok (`251.1 s`) | **`31.9 ms/tok` (`31.3 tok/s`)** @ `162,814` tok | Peak `25.59 GiB`, Needle@0.5 `FOUND`, `0 ms` eviction |
| **TP=1 W8** (+ W8 attn & `lm_head` proto) | `125,000+` | `15.28 ms` (**`65.5 tok/s`**) | — | — | — | `mean \|dlogp\| = 0.056` PASS (W4 failed at `0.142–0.170`) |
| **TP=1 DSpark** (`K=2` + W8) | `125,000` (`SEQS=2`) | `15.43–15.65 ms` (`1.22–1.24×`) | `b=2: 21.09–21.28 ms` (`1.10–1.11×`) | — | — | Contention causes net loss at `b >= 3` |
| **TP=2** (2× V620) | `1,048,576` (`1M`) | `14.1 ms` (**`70.9 tok/s`**) | `b=2: 16.2 ms`, `b=4: 20.0 ms`, `b=8: 25.9 ms` | `811 tok/s` @ `261K`; `349 tok/s` @ `1,046,914` | `24.4 ms` @ `261K`; `54.3 ms` @ `1,046,914` | `261K` / `1M` Needle `FOUND` |
| **TP=4** (4× V620) | `1,048,576` (`1M`) | — | `SEQS=8, MAXBAT=4096` | `1,589 tok/s` @ `261K`; `690 tok/s` @ `1,046,914` | `17.1 ms` @ `261K`; `32.0 ms` @ `1,046,914` | `261K` / `1M` Needle `FOUND` |

### B. `hix2` Measured Baseline (1× V620 `gpu=3`, Zero-ROCm `/dev/kfd`, 48-Visit Inkling-2-Mini Shape Harness)

Measured directly on `par1-cs25` (`--backend kfd --gpu 3`, `hix2_decode_megakernel`: `wave=32 vgpr=100/128 scratch=0B`, `zero_rocm_maps=true`, `kfd_evicted_ms_delta=0 ms`):

#### 1. Decode ITL Sweep Across Context (`c=1`, Persistent 72-CU Megakernel `0 AQL/tok`)

| Mode | `ctx=1,024` | `ctx=2,048` | `ctx=16,384` | `ctx=32,768` | **`ctx=131,072` (`128K`)** | `ctx=131,072` vs `fp16` Parity |
|---|---|---|---|---|---|---|
| **`w8a16_i8kv`** (W8 dense + INT8-144B KV) | `9.79 ms` (**`102.16 tok/s`**) | `9.90 ms` (**`101.05 tok/s`**) | `11.41 ms` (**`87.63 tok/s`**) | `13.09 ms` (**`76.39 tok/s`**) | `20.74 ms` (**`48.22 tok/s`**) | `cos_sim=0.999210`, `4/4` det-exact |
| **`w8a16_fp16kv`** (W8 dense + FP16 KV) | `9.86 ms` (**`101.38 tok/s`**) | `9.96 ms` (**`100.37 tok/s`**) | `11.56 ms` (**`86.49 tok/s`**) | `13.23 ms` (**`75.57 tok/s`**) | `22.13 ms` (**`45.18 tok/s`**) | `cos_sim=0.999568`, `4/4` det-exact |
| **`int8_per32`** (FP16 dense + INT8-144B KV) | `14.39 ms` (`69.48 tok/s`) | `14.50 ms` (`68.99 tok/s`) | `15.98 ms` (`62.57 tok/s`) | `17.68 ms` (`56.55 tok/s`) | `25.17 ms` (`39.72 tok/s`) | `cos_sim=0.999765`, `4/4` det-exact |
| **`fp16`** (FP16 dense + FP16 KV) | `14.44 ms` (`69.23 tok/s`) | `14.56 ms` (`68.69 tok/s`) | `16.14 ms` (`61.95 tok/s`) | `17.66 ms` (`56.63 tok/s`) | `26.52 ms` (`37.70 tok/s`) | FP16 reference, `4/4` det-exact |
| *Sequential per-op AQL reference (`fp16`)* | — | `100.04 ms` (`10.00 tok/s`, `--phase2`) / `89.2 ms` (`--phase2`) | — | — | `119.68 ms` (`8.36 tok/s`) | Launch-overhead baseline (`4.5–10.3×` slower) |

*Note:* On standalone `--phase2` (`ctx=2048` 4 GiB arena), `w8a16_fp16kv` reaches **`9.75 ms/tok` (`102.60 tok/s`)** and `w8a16_i8kv` reaches **`9.83 ms/tok` (`101.70 tok/s`)**; inside `--contract` (`8.66 GiB` 128K arena) after extended sweeps, `ctx=2048` measures `9.90–9.96 ms/tok` (`100.4–101.1 tok/s`).

#### 2. Chunked 48-Visit Prefill Baseline (`c=1`, `chunk=512`, `fp16`)

| Prompt Length | `min` (ms) | `max tok/s` | `p50` (ms) | **`p50 tok/s`** | Parity / Floor Notes |
|---|---:|---:|---:|---:|---|
| **`L=1,024`** | `458.45 ms` | `2,233.6 tok/s` | `458.80 ms` | **`2,231.9 tok/s`** | `a360cc4` (`2,233.3 tok/s`); passes `>= 1,500 tok/s` floor |
| **`L=16,384`** | `8,279.13 ms` | `1,979.0 tok/s` | `8,337.23 ms` | **`1,965.2 tok/s`** | `a360cc4` (`1,961.4 tok/s`); passes `>= 1,500 tok/s` floor |
| **`L=32,768`** / **`L=131,072`** | *Pending quiet GPU* | *Pending* | *Pending* | *Pending* | Command ready: `./zig-out/bin/hix2-smoke --backend kfd --gpu 3 --phase3 --prefill-len 131072` |

#### 3. Standalone Long-Context (`128K` = `131,072`) Split-KV Needle Parity (`pos=131,072`, `64 × 2048` splits, needle @ `65,536`)

- **`fp16`**: `needle_cos=1.000000`, `rel_l2=0.000e0`, `max_abs=0.000e0` — **PASS**
- **`int8_per32`** (`144 B/head`): `needle_cos=0.999995`, `rel_l2=0.000e0`, `max_abs=0.000e0` — **PASS**
