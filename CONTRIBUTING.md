# Contributing to `hix2`

> **Hard rule: EVERY change is validated against target hardware (`par1-cs25` Radeon PRO V620, `gfx1030`) before (`base`) and after (`head`) on the same machine, same GPUs (`--backend kfd`), and same setup. Something you did not run is not a pass.**

> **Non-negotiable invariant: WE MUST NEVER TRADE QUALITY FOR SPEED.** Optimizations must preserve mathematical, numerical, and distributional fidelity across the full context range (**minimum max-context target: `>= 100K` tokens — `131,072` TP=1 floor, `180,000` TP=1 target, `1,048,576` TP=2/4 target**).

## Quick Hardware & Runtime Rules (`par1-cs25` / `gfx1030`)

- **Host:** `par1-cs25` (`192.168.1.84`). **Never connect to `192.168.1.176`** (different host).
- **GPU selection:** Select V620s via `--backend kfd --gpu <N>` (or `--tp <2|4> --gpus <csv>`) — verify idle GPUs with `rocm-smi` first and **never run on HIP 0 / HIP 5 W7800s**.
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

All **`38/38` host tests (`10/10` steps)** (`elf_hsaco`, `safetensors`, `hi2_repack`, `arena`, `kv_conv_pager` 128K/1M invariants & shared-prefix refcounts, `computeSplitKv` `1K..1M`, `hix2pack` TP slice helpers, batched decode ABI sizes) and all offline ISA audits (`wave=32`, `scratch=0B`, zero `flat_load_` on prefill attention, L3 combine, L3 multi-query decode, and P2P collective kernels) must pass. Static `x86_64-linux-musl` builds (`zig build -Doptimize=ReleaseFast -Dtarget=x86_64-linux-musl`) must produce a statically linked `hix2` binary and distroless container (`Dockerfile`) with zero ROCm libraries. Note: `--backend hip` is strictly for profiler (`rocprofv3`/`rocprof`) and debugger (`rocgdb`) compatibility until a native `hix2` profiler/debugger exists, and is disabled in static `musl`/distroless builds.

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

- **Current automated matrix (`tools/pr_receipt.py --mode check --gpu <N> --prefill-len 32768,131072` + `--bench-attn` + `--concurrency`):**
  - Decode (`c=1`): `ctx = 1024, 2048, 16384, 32768, 131072` across `fp16`, `w8a16_fp16kv`, `int8_per32`, `w8a16_i8kv` (`min`, `p50`, `p99` ms/tok & `tok/s`).
  - Batched Decode (`c=1, 2, 4, 8`): `ctx = 2048, 16384` across `w8a16_i8kv`, `w8a16_fp16kv`, `fp16` (`solo == c4/c8` `0 differing logit bytes` + `batched_vs_megakernel` parity).
  - Prefill (`c=1`): `L = 1024, 16384` (strict `>= 1,500 tok/s` floor on V620 TP=1) + long-context `L = 32768, 131072` + isolated L3 Split-KV FlashAttention (`--bench-attn`).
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

*Note:* On standalone `--phase2` (`ctx=2048` 4 GiB arena), `gpu=3` reached `w8a16_fp16kv` `9.75 ms/tok` (`102.60 tok/s`) and `w8a16_i8kv` `9.83 ms/tok` (`101.70 tok/s`); re-verified cleanly at **`175W`** on single V620 `--gpu 0` (`kfd_evicted_ms_delta=0 ms`, `54/54` ISA audits): `w8a16_fp16kv` **`98.48 tok/s`** (`10.15 ms/tok`, `9.19×`), `w8a16_i8kv` **`97.52 tok/s`** (`10.25 ms/tok`, `9.10×`), `fp16` `69.11 tok/s` (`14.47 ms/tok`), `int8_per32` `69.23 tok/s` (`14.44 ms/tok`). Inside `--contract` (`8.66 GiB` 128K arena) after extended sweeps, `ctx=2048` measures `9.90–9.96 ms/tok` (`100.4–101.1 tok/s`).

#### 2. Chunked 48-Visit Prefill Baseline (`c=1`, `chunk=512` & `chunk=1024`, `fp16`, `175W` V620, `kfd_evicted_ms_delta=0 ms`)

Measured with Infinity Cache L3 Split-KV FlashAttention active (`kTileThreads=128`, `S=4` for `t1 <= 256` / `L=16K`, `S=8` for `t1 > 256` / `L >= 32K`) and the `kfd_aql.zig` CWSR trap-handler + CVE-2026-99981 SDMA-drain fix active (verified clean under overlapping 2-process CWSR preemption stress on `gpu=4`, `DMESG_CLEAN`):

| Prompt Length | `gpu=0 chunk=512` (`p50`) | `gpu=4 chunk=512` (`p50`) | `gpu=4 chunk=1024` (`p50`) | Parity / Floor Notes |
|---|---:|---:|---:|---|
| **`L=1,024`** | `553.85 ms` (`1,848.9 tok/s`) | `530.02 ms` (**`1,932.0 tok/s`**) | `494.36 ms` (**`2,071.4 tok/s`**) | `175W` clean (`S=1`); passes `>= 1,500 tok/s` floor (`250W` `gpu=3` prior: `2,231.9 tok/s`) |
| **`L=16,384`** (`S=4` L3 split) | `9,848.44 ms` (`1,663.6 tok/s`) | `9,445.51 ms` (**`1,734.6 tok/s`**) | `8,845.79 ms` (**`1,852.2 tok/s`**) | `175W` clean; passes `>= 1,500 tok/s` floor (`250W` `gpu=3` prior: `1,965.2 tok/s`) |
| **`L=32,768`** (`S=8` L3 split) | `21,254.89 ms` (**`1,541.7 tok/s`**) | — | — | `175W` clean; stays above `1,500 tok/s` at 32K |
| **`L=131,072`** (`S=8` L3 split) | — | `114,766.70 ms` (**`1,142.1 tok/s`**) | `109,835.16 ms` (**`1,193.4 tok/s`**) | `175W` `gpu=4` clean (`DMESG_CLEAN`, `kfd_evicted_ms_delta=0 ms`) after CWSR fix |

#### 3. Standalone Long-Context (`128K` = `131,072`) Split-KV Needle Parity (`pos=131,072`, `64 × 2048` splits, needle @ `65,536`)

- **`fp16`**: `needle_cos=1.000000`, `rel_l2=0.000e0`, `max_abs=0.000e0` — **PASS**
- **`int8_per32`** (`144 B/head`): `needle_cos=0.999995`, `rel_l2=0.000e0`, `max_abs=0.000e0` — **PASS**

#### 4. Isolated Infinity Cache L3 Split-KV FlashAttention (`--bench-attn`, `175W` V620 `--gpu 2`, `kfd_evicted_ms_delta=0 ms`)

- **Parity (`fp16` & `int8_per32`, `M=512, L=16384, S=4/8/16/32 vs S=1`):** all `<= 5.0e-4` **PASS**.
- **Kernel specs:** `kTileThreads=128`, `RPT=6`, `hix2_prefill_attn_l3_split_fp16` (`vgpr=234/256`, `lds=32032B`, `scratch=0B`), `hix2_prefill_attn_l3_split_i8` (`vgpr=238/256`, `lds=32032B`, `scratch=0B`), 1-wave `hix2_prefill_attn_l3_combine` (`vgpr=34/48`, `lds=0B`, `scratch=0B`).
- **Empirical production schedule (`computePrefillL3Splits`):** `t1 <= 32 => S=1`, `t1 <= 256 => S=4` (`<= 16K`), `t1 > 256 => S=8` (`32K..128K`). (`kTileThreads=256`, `RPT=3` was tested and rejected: halved LDS reuse and dropped `128K S=8` from `20.94 TF` to `16.65 TF`).

| Mode / Query Chunk | `L=16,384` `S=1` -> Best Split | `L=32,768` `S=1` -> Best Split | **`L=131,072` (`128K`)** `S=1` -> Best Split |
|---|---|---|---|
| **`fp16` (`M=512`)** | `4.587 ms (22.12 TF)` -> **`S=4: 4.204 ms (24.14 TF, 1.09×)`** | `11.021 ms (18.56 TF)` -> **`S=8: 9.967 ms (20.52 TF, 1.11×)`** | `45.679 ms (18.02 TF)` -> **`S=8: 39.300 ms (20.94 TF, 1.16×)`** |
| **`fp16` (`M=1,024`)** | `10.252 ms (19.48 TF)` -> **`S=4: 9.777 ms (20.43 TF, 1.05×)`** | `20.827 ms (19.49 TF)` -> **`S=4: 19.651 ms (20.65 TF, 1.06×)`** | `85.917 ms (19.12 TF)` -> **`S=8: 78.532 ms (20.92 TF, 1.09×)`** |
| **`int8_per32` (`M=512`)** | `4.898 ms (20.72 TF)` -> **`S=4: 4.744 ms (21.39 TF, 1.03×)`** | `11.874 ms (17.23 TF)` -> **`S=8: 10.888 ms (18.79 TF, 1.09×)`** | `48.332 ms (17.03 TF)` -> **`S=8: 43.219 ms (19.04 TF, 1.12×)`** |

#### 5. Multi-Sequence Batched Decode Concurrency (`--concurrency`, `175W` V620 `--gpu 0`, `kfd_evicted_ms_delta=0 ms`)

- **Parity Contract Gates (all PASS):**
  - `batched_solo_vs_c4` & `batched_solo_vs_c8` (`8 seqs × 4 steps`, `fp16`, `w8a16_fp16kv`, `w8a16_i8kv`): **`0 differing tokens`, `0 differing logit bytes`**.
  - `batched_vs_megakernel` (`pos=1024`, 4 steps): **`4/4` exact token match**; `min_cos=0.999989` (`fp16`), `0.999936` (`w8a16_fp16kv`), `0.999908` (`w8a16_i8kv`).

| Mode | Context | `c=1` Megakernel | `c=1` Batched | `c=2` Agg (`per-seq`) | `c=4` Agg (`per-seq`) | **`c=8` Agg (`per-seq`)** |
|---|---|---:|---:|---:|---:|---:|
| **`w8a16_fp16kv`** | `ctx=2,048` | `97.23 tok/s` (`10.29 ms`) | `23.19 tok/s` | `43.72 tok/s` (`21.86`) | `76.27 tok/s` (`19.07`) | **`115.26 tok/s`** (`14.41`) |
| **`w8a16_fp16kv`** | `ctx=16,384` | `84.12 tok/s` (`11.89 ms`) | `20.90 tok/s` | `39.02 tok/s` (`19.51`) | `65.11 tok/s` (`16.28`) | **`96.03 tok/s`** (`12.00`) |
| **`w8a16_i8kv`** | `ctx=2,048` | `97.31 tok/s` (`10.28 ms`) | `23.20 tok/s` | `43.75 tok/s` (`21.87`) | `76.32 tok/s` (`19.08`) | **`115.18 tok/s`** (`14.40`) |
| **`w8a16_i8kv`** | `ctx=16,384` | `84.23 tok/s` (`11.87 ms`) | `20.89 tok/s` | `39.04 tok/s` (`19.52`) | `64.97 tok/s` (`16.24`) | **`95.09 tok/s`** (`11.89`) |
| **`fp16`** | `ctx=2,048` | `69.49 tok/s` (`14.39 ms`) | `21.16 tok/s` | `39.99 tok/s` (`20.00`) | `70.78 tok/s` (`17.70`) | **`112.14 tok/s`** (`14.02`) |
| **`fp16`** | `ctx=16,384` | `62.45 tok/s` (`16.01 ms`) | `19.28 tok/s` | `36.20 tok/s` (`18.10`) | `61.53 tok/s` (`15.38`) | **`93.83 tok/s`** (`11.73`) |

#### 6. Multi-Query Infinity Cache L3 Split-KV Decode Attention (`--bench-decode-l3`, `175W` V620 `--gpu 4`, `kfd_evicted_ms_delta=0 ms`)

- **Pager & Kernels:** Ref-counted shared full-attention prefix blocks (`KvConvPager.sharePrefixBlocks` + ref-counted `freeSequence`) paired with `hix2_decode_l3_mq4_fp16` (`vgpr=65/96`, `lds=8608B`), `hix2_decode_l3_mq4_i8` (`vgpr=72/96`, `lds=5024B`), `hix2_decode_l3_mq8_fp16` (`vgpr=96/128`, `lds=9024B`), and `hix2_decode_l3_mq8_i8` (`vgpr=106/128`, `lds=5440B`) — all `wave=32`, `scratch=0B`, zero `flat_load_`, `v_exp_f32` + nontemporal split-accumulator stores.
- **Parity Gates A & B (vs `hix2_batched_rel_attn_split`):** `shared_pure` (`c=4, 8`), `shared_mix32` (`c=8`), and `dspark` (`K=2, 3, 4`) across `fp16` and `int8_per32` at `16K` and `128K` all pass with **`rel_l2 <= 7.298e-6`** (`max_abs <= 2.441e-4`), and all 48-visit end-to-end runs achieve **`parity=exact`**.

| Workload / Mode | `L=16,384` `base -> l3` (`speedup`) | `L=32,768` `base -> l3` (`speedup`) | **`L=131,072` (`128K`)** `base -> l3` (`speedup`, `kv_eff_bw`) |
|---|---|---|---|
| **Isolated `fp16` Shared-Prefix `c=4`** | `0.811 -> 0.559 ms` (**`1.45×`**) | `1.804 -> 1.120 ms` (**`1.61×`**) | `8.546 -> 3.791 ms` (**`2.25×`**, `141.6 GB/s`) |
| **Isolated `fp16` Shared-Prefix `c=8`** | `1.450 -> 1.021 ms` (**`1.42×`**) | `3.630 -> 2.014 ms` (**`1.80×`**) | `16.510 -> 7.025 ms` (**`2.35×`**, `76.4 GB/s`) |
| **Isolated `fp16` DSpark `K=2` / `K=4`** | `1.42×` (`K=2`) / `1.40×` (`K=4`) | `1.50×` (`K=2`) / `1.51×` (`K=4`) | `2.01×` (`2.458 ms`, `218.4 GB/s`) / **`2.36×`** (`4.062 ms`, `132.2 GB/s`) |
| **Isolated `int8_per32` Shared-Prefix `c=4` / `c=8`** | `1.55×` / `1.14×` (`mix32: 1.22×`) | `1.68×` / `1.42×` | `2.15×` (`4.222 ms`) / `1.70×` (`10.299 ms`) |
| **Isolated `int8_per32` DSpark `K=2` / `K=4`** | `1.22×` / `1.18×` (`K=3: 1.17×`) | `1.28×` / `1.28×` | `1.58×` (`3.379 ms`) / `1.77×` (`5.706 ms`) |
| **48-Visit E2E `w8a16_fp16kv` (`c=4` / `c=8`)** | `1.05×` (`72.41`) / `1.03×` (`106.27`) | — | `81.51 ms` (`49.07 tok/s`, **`1.52×`**) / `123.59 ms` (**`64.73 tok/s`**, **`1.58×`**) |
| **48-Visit E2E `w8a16_i8kv` (`c=4` / `c=8`)** | `1.01×` (`69.88`) / `1.00×` (`101.86`) | — | `94.93 ms` (`42.13 tok/s`, **`1.34×`**) / `151.03 ms` (`52.97 tok/s`, **`1.32×`**) |

#### 7. Zero-ROCm Inkling-2-Mini DSpark / MTP Speculative Engine (`--test-spec dspark --draft-vocab`, `175W` V620 `--gpu 4`, `kfd_evicted_ms_delta=0 ms`)

- **Build & ISA Audit:** `11` Wave32 HIP kernels in `kernels/hip/inkling2_dspark.hip` (`69/69` ISA audits `wave=32 scratch=0B`, zero `flat_load_`; `hix2_dspark_linear`: `vgpr=26/96` `9w/simd` via `global_load_* slc` + `v_dot2`; `hix2_dspark_attn_split`: `vgpr=112/128` `2w/simd`, `lds=8192B`), `16/16` host tests, `zero_rocm_maps=true`.
- **Gate 1 — CPU FP64 Parity (`K=7`):** Full vocab (`V=4096`): `bb_rel_l2=1.234e-3`, `logits_rel_l2=2.164e-3`, `tok_match=7/7`. Hot vocab (`V=1024`): `logits_rel_l2=2.165e-3`, `tok_match=7/7`.
- **Gate 2 — Lossless Closed-Loop Parity (`48v target + DSpark K=4`):** Exact Leviathan/Chen greedy & stochastic verification with target conv/KV rollback — **`16/16 exact tokens (0 divergence)`**.
- **Gate 3 — Inkling-2-Mini Shape Draft Latency (`H=2304`, `inter=9216`, `3` layers, `175.0 W` `--gpu 4`):**

| Draft Vocab | Context | `K=2` `p50` (`backbone` / `head`) | `K=4` `p50` (`backbone` / `head`) | `K=7` `p50` (`backbone` / `head`) |
|---|---|---|---|---|
| **`npy_32768`** (`inkling2-mini-draft-vocab-32768.npy`) | `ctx=2,048` | **`2.762 ms`** (`2.101` / `0.633`) | **`2.926 ms`** (`2.103` / `0.798`) | **`3.172 ms`** (`2.095` / `1.051`) |
| **`npy_32768`** (`inkling2-mini-draft-vocab-32768.npy`) | `ctx=16,384` | **`3.298 ms`** (`2.641` / `0.629`) | — | **`3.737 ms`** (`2.651` / `1.053`) |
| **`npy_32768`** (`inkling2-mini-draft-vocab-32768.npy`) | `ctx=131,072` (`128K`) | **`8.603 ms`** (`7.953` / `0.628`) | — | **`9.039 ms`** (`7.976` / `1.041`) |
| **`full_200058`** (unmapped full vocab) | `ctx=2,048` | `5.157 ms` (`2.105` / `3.026`) | — | `6.740 ms` (`2.097` / `4.615`) |

#### 8. Phase 3C — Warm-Pack `.hix2pack` (`io_uring`), Multi-Shard Safetensors & Pure-Zig BPE Tokenizer (`--test-loader`, `33/33` host tests)

- **Warm-Pack Container (`hix2pack.zig`):** 128-byte payload-aligned binary format with SHA256 verification (`ChecksumMismatch` on corruption) and asynchronous Linux `IoUring` payload reads (`io_uring=true`), canonical `model.llm.*` Inkling-2-Mini key mapping, `bf16 -> f16/f32` conversion, and `HI2 v4.1` `repackHi2Slice` integration.
- **Multi-Shard `SafetensorsDir` (`--model-dir /home/chenco_adm/models/Hy4-flash-HI2-v4.1-3.5bpw`):** Zero-copy index lookup across **`25` shards, `2,530` keys, `82` HI2 expert groups** (`sample=model.layers.13.mlp.experts.gate_up.hi2v4_codes (i32, 1096300416B)`).
- **Pure-Zig HuggingFace `tokenizer.json` BPE (`tokenizer.zig`):** Validated against `/home/chenco_adm/models/Hy4-flash-HI2-v4.1-3.5bpw/tokenizer.json` (**`120,832` vocab, `119,744` merges, `832` added special tokens**) with **exact token-ID match vs Python HF `tokenizers`**, exact decode round-trip, and partial multi-byte UTF-8 `StreamDecoder` buffering.

#### 9. Phase 3E — Zero-ROCm Vision Pipeline: VCN 3.0 DRM Probe, Image Decode & Async Queue 1 23-Block ViT (`--vision`, `175W` V620 `--gpu 4`)

- **Build & ISA Audit:** `9` Wave32 HIP kernels in `kernels/hip/inkling2_vit.hip` (`78/78` total ISA audits `wave=32 scratch=0B`, zero `flat_load_`; `hix2_vit_gemm`: `vgpr=105/256` `2w/simd`, `lds=24576B` (`KPAD=0`); `hix2_vit_attention`: `vgpr=188/256`; `hix2_vit_layernorm`: `vgpr=57/128` `4w/simd`; `hix2_vit_inject_embeds`: `vgpr=10/32` `16w/simd` O(1) `u32x4` copy).
- **Gate V0 (VCN 3.0 DRM Probe on `/dev/dri/renderD132` via `vcn.zig`):** `vcn_dec=3.0 rings=0x1`, `vcn_jpeg=3.0 rings=0x1` + pure-Zig PNG/BMP/PPM/base64 + 8×8 checkerboard alpha decoder (`multimodal_decode.zig`).
- **Gate V1 (CPU FP64 Parity, 2-image 2-layer `Queue 1 -> Queue 0` barrier):** `clip_bf16` `rel_l2=6.290e-4`, `exact` `rel_l2=7.897e-4` (`max_abs=2.441e-4`).
- **Gate V2 (23-block Inkling-2-Mini ViT, `16×16` cells = `1,025` ViT tokens, `width=1024`, `mlp/proj=4096`, `out=2304`):** Async MEC `Queue 1` execution + `submitBarrier` handoff to `Queue 0` + `inject_embeds` (`parity=exact`): **`dev_p50=52.04 ms`**, **`e2e_p50=52.26 ms`**, `kfd_evicted_ms_delta=0 ms`.

#### 10. Phase 3D — `HazardTracker`, Block `RadixTree`, Continuous Batching & `io_uring` OpenAI/Anthropic SSE Server (`175W` V620 `--gpu 4`)

- **Continuous-Batching Scheduler (`--bench-sched`, `continuous_batch.zig`, `hazards.zig`, `radix_tree.zig`):** Decode-first chunked prefill (`max_seqs=8`) + block-granular (`16`-token) `RadixTree` prefix cache with `SeqPrefixSnapshot` SWA/conv restore over `KvConvPager`: 4× concurrent shared-prefix requests (`P=256->272`, `gen=6`) achieved **`24/24` exact greedy token parity** vs cold uncached prefill, `radix_hits=4`, `saved_tok=1024`, `wall=647.76 ms`, **`kv_leaks=0`**, `hazards_avoided=24`.
- **`io_uring` HTTP/1.1 + SSE Server (`--test-server`, `--serve`, `io_uring_http.zig`, `openai_anthropic.zig`):** Direct Linux `IoUring` non-blocking reactor supporting single-process `TP=1, 2, 4` (`--tp <1|2|4> --gpus <csv> --max-seq-len <n> --kv-cache <fp16|int8> --speculator <auto|none|dspark>`) and passing **`5/5` live loopback E2E checks** (`GET /health`, `GET /v1/models`, `POST /v1/completions`, multimodal base64 PPM `POST /v1/chat/completions` streaming SSE via Queue 1 ViT, `POST /v1/messages` Anthropic SSE streaming) on both `TP=1` and `TP=2` with **`kv_leaks=0`**, `kfd_evicted_ms_delta=0 ms`.

#### 11. Real Inkling-2-Mini HI2 v4.1 3.5bpw End-to-End Qualification (`--pack-model`, `--test-real-inkling2`, `par1-cs25 --gpu 4`)

- **Host Tests, Build & Zero-ROCm Linkage:** `zig build test --summary all` passes **`35/35` unit tests (`10/10` steps)**; `zig build -Doptimize=ReleaseFast` passes all kernel ISA audits (`wave=32`, `scratch=0B`); `ldd ./zig-out/bin/hix2-smoke` links only `linux-vdso.so.1`, `libc.so.6`, and `/lib64/ld-linux-x86-64.so.2`; runtime reports `zero_rocm_maps=true`, `kfd_evicted_ms_delta=0 ms`.
- **Streaming `.hix2pack` & GPU Load (`--pack-model`):** `1,009` entries, `24.25 GiB` payload (`26,041,279,360` B, `flags=0x7`, `sha256_ok=true`) loaded onto 1× V620 (`vocab=200058`, `experts=128`, `split_w13=true`, `hot_draft=32768`, `total_vram=26298 MiB`).
- **Real-Weights Numerical & Generation Gates (vs PyTorch `Inkling2LoopForConditionalGeneration`):**
  - `real_step0_logits`: `first_tok=19 (ref=19)`, **`cos_sim=0.999357`**, `rel_l2=3.942e-2`.
  - `real_gen_megakernel` (`c=1`, 8 tok): **`202.19 ms`** (`"4\n\nI’m trying to get"`).
  - `real_c1_megakernel_vs_batched`: **`cos_sim=0.999782`**, `rel_l2=2.107e-2` (`mk=202.19 ms` vs `batched=418.06 ms`).
  - `real_vit_23L` (2×2 cells=4): **`rel_l2=4.196e-4`**, `max_abs=1.953e-3`; `real_vit_inject_embeds`: `logit_delta_rel_l2=2.259e-1`.
  - `real_dspark_spec`: `lossless=bit_exact` (`2/12` accepted in 5 steps); `real_vram_prefix_snap` (`P=1280 > 1024`): `radix_hits=1`, `saved_toks=1280`, `bit_exact_toks={ 266, 68014, 1592, 149882 }`.
  - `real_gpu_sample_logits` (`greedy_k1`, `topk16_u0`, `topp09_u0`): `tok=19 rank=1 (argmax=19)`.
- **Post-Edit Phase 3 Regressions:**
  - `--gpu 2 --bench-decode-l3`: `128K c=8` `w8a16_fp16kv` **`65.88 tok/s` (`1.47×`)**, `w8a16_i8kv` **`54.36 tok/s` (`1.22×`)**, `kfd_evicted_ms_delta=0 ms`.
  - `--gpu 6 --vision`, `--test-spec dspark`, `--bench-sched` (`24/24` exact parity, `wall=589.03 ms`, `kv_leaks=0`), `--test-server` (`5/5` E2E, `kv_leaks=0`), and `--test-loader` (`publish-Inkling-2-Mini-HI2-3.5bpw`: `shards=2 keys=1505 hi2_experts=48`; `tokenizer.json`: `vocab=200058 merges=424413 roundtrip=exact`): all pass with `kfd_evicted_ms_delta=0 ms`.

#### 12. Phase 4 — Single-Process `TP=2,4` Bare-Metal P2P, eBPF Watchdog & Distroless Baseline (`par1-cs25`, `192.168.1.84`)

- **Host Tests, Linkage & Distroless Image:** `38/38` unit tests (`10/10` steps), all ISA audits (`wave=32`, `scratch=0B`), native `ldd ./zig-out/bin/hix2-smoke` strictly glibc-only, static `x86_64-linux-musl` `hix2` (`statically linked`) + `hix2:distroless` (`25.7MB` disk / `4.68MB` content, verified live via `docker run --rm --device=/dev/kfd --device=/dev/dri --ulimit memlock=-1:-1` on `--tp 2 --test-tp`, and with `--security-opt seccomp=unconfined` for `io_uring` on `--tp 2 --test-server` / `--gpu 2 --test-server` returning `5/5` E2E, `kv_leaks=0`).
- **P2P All-Reduce & Argmax (`--test-p2p`, `same_pex_switch=true`):**
  - `TP=2` (`gpus 4,5`): `max_abs=0.000e0 rank_diff_bytes=0` (`4608B..2MiB`), `ar_4608B_f16 p50=27.81 us`, `ar_9216B_f32 p50=28.24 us`, `ar_64KB_f16 p50=30.25 us`, `stress_1000x_f32 p50=26.72 us aborts=0`, `kfd_evicted_ms_delta=0 ms`.
  - `TP=4` (`gpus 4,5,6,7`): `max_abs=0.000e0 rank_diff_bytes=0` (`4608B..2MiB`), `ar_4608B_f16 p50=32.43 us`, `ar_9216B_f32 p50=35.39 us`, `ar_64KB_f16 p50=48.45 us`, `stress_1000x_f32 p50=33.38 us aborts=0`, `kfd_evicted_ms_delta=0 ms`.
- **eBPF Watchdog (`--gpu 4 --test-ebpf`):** `kfd_watch.bpf.o` (`em_bpf=true sections=34 maps=true probes=4`), `memlock_unlimited=true`, `compact_unevictable=0`, `allocstall_delta=0`, `compact_stall_delta=0`, `kfd_evicted_ms_delta=0 ms`.
- **Inkling-2-Mini `TP=1, 2, 4` (`--test-tp`, FP32 Stage E5):**
  - **Real HI2 v4.1:** `TP=1` `24670 MiB`, `itl_2k=22.65 ms (44.2 tok/s)`, `itl_16k=24.01 ms (41.6 tok/s)` -> **`TP=2`** `13278 MiB`, `prefill_cos=0.999858`, `dec0_cos=0.999602`, `12/12` match, `ttft=78.82 ms`, `itl_2k=19.20 ms (52.1 tok/s)`, `itl_16k=20.53 ms (48.7 tok/s)` -> **`TP=4`** `7583 MiB`, `prefill_cos=0.999430`, `dec0_cos=0.999354`, `12/12` match, `ttft=77.82 ms`, `itl_2k=17.29 ms (57.8 tok/s)`, `itl_16k=18.72 ms (53.4 tok/s)`.
  - **Synthetic:** `TP=1` `2525 MiB`, `itl_2k=10.22 ms (97.9 tok/s)` -> `TP=2` `1352 MiB`, `prefill_cos=0.987888`, `dec0_cos=0.986661`, `12/12` match, `itl_2k=9.77 ms (102.3 tok/s)`, `itl_16k=11.17 ms (89.6 tok/s)` -> `TP=4` `766 MiB`, `prefill_cos=0.987156`, `dec0_cos=0.989760`, `12/12` match, `itl_2k=8.54 ms (117.1 tok/s)`, `itl_16k=10.10 ms (99.0 tok/s)`.
- **Post-Final-Edit Phase 3 Regressions:** `--gpu 4 --phase3` (`L=1024` `1964.1 tok/s`, `L=16384` `1762.9 tok/s`), `--gpu 2 --bench-decode-l3` (`128K c=8` `65.99 tok/s`), `--gpu 2 --bench-sched` (`24/24`, `581.05 ms`, `kv_leaks=0`), `--gpu 2 --test-server` (`5/5`, `kv_leaks=0`), `--gpu 3 --vision` (`dev_p50=52.76 ms`), `--gpu 3 --test-spec dspark` (`7/7`, `16/16`, `ctx=2K K=2..7` `2.920..3.338 ms`).
