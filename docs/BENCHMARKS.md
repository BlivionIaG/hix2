# `hix2` Benchmarks & Verification Receipts

Measured on AMD **Radeon PRO V620 (`gfx1030`)**, **RX 7900 XTX (`gfx1100`)**, and **x86_64 CPU SIMD (`AVX2`)**.
All GPU runs use zero-ROCm `/dev/kfd` usermode AQL queues (`zero_rocm_maps=true`, `wave=32`, `scratch=0B`, `kfd_evicted_ms_delta=0 ms`). See [docs/MANUAL.md](MANUAL.md) for CLI syntax and [docs/ARCHITECTURE.md](ARCHITECTURE.md) for design details.

- **Radeon PRO V620 (`gfx1030`):** 72 CUs / 144 SIMDs, 128 MiB Infinity Cache (L3), 512 GB/s peak GDDR6 (`par1-cs25` PEX88096 topology), VCN 3.0.
- **RX 7900 XTX (`gfx1100`):** >=96 CUs, 96 MiB L3 (`192.168.1.133`), VCN 4.0, Wave32 WMMA prefill and ViT.
- **CPU SIMD (`--backend cpu`):** EPYC 7K62 (`AVX2`) and Ryzen 7 5800X3D (`AVX2`).

---

## 1. Qualification Pipeline & Static Audits

Every change passes offline binary/ISA verification and parity gates before throughput numbers are recorded.

```mermaid
flowchart LR
    Build["ReleaseFast Dual-Arch Build"] --> Audit["Offline ISA, VGPR and 0B Scratch Audit"]
    Audit --> Parity["Host Tests, KFD and HF Golden Parity Gates"]
    Parity --> Receipts["Latency and Throughput Receipts"]
```

- **Build & Test (`zig build -Doptimize=ReleaseFast -Dgpu-arch=both`):** `zig build test --summary all` (`188/188` across 22 steps in PR #48; `191/191` unit tests in PR #54) and GitHub Actions CI (`6/6` checks green).
- **GPU ISA Audit (`zig build isa-audit`):** Passes across all kernels on `gfx1030` and `gfx1100` with `scratch=0B` and zero `flat_load_`/`flat_store_` (PR #63):
  - `hix2_decode_megakernel`: `vgpr=97/128` (`9w/simd` `gfx1030`, `12w/simd` `gfx1100`), `lds=13968B`, `scratch=0B`.
  - `hix2_qwen4_decode_megakernel`: `vgpr=106/128`, `lds=16464B`, `scratch=0B`.
  - `hix2_sample_logits_f32`: `vgpr=32/64`, `lds=9304B`, `scratch=0B`.
  - `hix2_qwen4_qsa_idx_topk`: `vgpr=23/64`, `lds=2056B`, `scratch=0B`.
  - `hix2_qwen4_qsa_attn_f16`: `vgpr=50/64` (`16w/simd`), `lds=8200B`, `scratch=0B` (PR #54).
- **CPU ISA Audit (`zig build cpu-isa-audit`):** `cpu_avx2.o` (`18` kernels, `ymm=2308`, `zmm=0`), `cpu_avx512.o` (`18` kernels, `zmm=2103`), `non_avx512_zmm=0` across `2,189` scanned functions (PR #48).

---

## 2. Qwen4-35B-A3B (`HI2 v5 4bpw`)

GPU sampling and `int8_per32` KV attention execute inside the persistent Wave32 megakernel (`hix2 serve`).

### Decode Roofline & Batched Serve (`PR #64` / `perf/qwen4-aql-ring`)

| Workload | Branch / Commit | V620 (`gfx1030`) | RX 7900 XTX (`gfx1100`) | Notes |
|---|---|---:|---:|---|
| Megakernel `c=1` decode (`T=0`) | `PR #64` (`5ba8022`) | **`84.78 tok/s`** (`11.80 ms/tok`, `55.6%` peak BW) | **`150.37 tok/s`** (`6.65 ms/tok`, `52.6%` peak BW) | `diffs=0/34`, `rel_l2=0.000e0`, `evicted=0 ms` |
| Concurrent serve `c=2` | `PR #64` (`ad0a7eb`) | **`102.5 tok/s`** (`+31.7%`) | **`150.7 tok/s`** (`+38.3%`) | Batched decode |
| Concurrent serve `c=4` | `PR #64` (`ad0a7eb`) | **`158.7 tok/s`** (`+27.8%`) | **`245.2 tok/s`** (`+40.0%`) | Batched decode |
| Mixed serve `c=3+1` decode `p99` | `PR #64` (`ad0a7eb`) | `70.93 ms` | `44.58 ms` | Mixed-chunk ITL guard |
| Non-megakernel AQL graph (`HIX2_QWEN4_NO_MEGA=1`) | `perf/qwen4-aql-ring` (`7b8eb4a`) | `71.10 tok/s` (`14.06 ms/tok`) | `—` | `B=4@16K` graph `1,307.0 tok/s` (`warm_radix` TTFT `83.47 ms`, `30.79x`) |

### Live Server Decode — `main` Baseline (pre-PR #64)

| KV Mode | Context (`L`) | Temp (`T`) | V620 (`gfx1030`) | RX 7900 XTX (`gfx1100`) | Notes |
|---|---:|---:|---:|---:|---|
| `fp16` | `512` | `0.0` | `62.07 tok/s` | `83.18 tok/s` | Greedy |
| `fp16` | `512` | `0.7` | `60.35 tok/s` | `80.67 tok/s` | `+48.9%` V620 / `+53.0%` XTX via GPU sampling |
| `fp16` | `4,096` | `0.0` | `57.75 tok/s` | `77.11 tok/s` | Megakernel |
| `fp16` | `32,768` | `0.0` | `55.94 tok/s` | `74.36 tok/s` | Megakernel |
| `fp16` | `65,536` | `0.0` | `54.07 tok/s` | `—` | Megakernel |
| `fp16` | `98,304` | `0.0` | `52.38 tok/s` | `—` | Megakernel |
| `int8_per32` | `512` | `0.0` | `61.70 tok/s` | `83.13 tok/s` | `+51.4%` V620 / `+54.5%` XTX |
| `int8_per32` | `4,096` | `0.0` | `57.55 tok/s` | `76.79 tok/s` | `+49.0%` V620 / `+53.5%` XTX |
| `int8_per32` | `32,768` | `0.0` | `55.81 tok/s` | `74.05 tok/s` | `+66.5%` V620 / `+71.6%` XTX |
| `int8_per32` | `65,536` | `0.0` | `53.91 tok/s` | `71.81 tok/s` | `+87.0%` V620 / `+92.6%` XTX |
| `int8_per32` | `98,304` | `0.0` | `52.56 tok/s` | `69.49 tok/s` | `+103.5%` V620 / `+112.3%` XTX |
| `int8_per32` | `—` | `0.7` | `56.23 tok/s` | `75.01 tok/s` | `160/160` coherent sanity |

### Parity & Kernel Receipts

- **`hix2 test qwen4-megakernel`:** PASS (`prefill+16_decode x2`, `steps=32`, `diffs=0/34`) on both V620 and XTX.
- **`hix2 test qwen4-e2e`:** PASS (`int8_per32` `cos=0.999640` on V620, `0.999942` on XTX).
- **`hix2 test qwen4` (Cooperative 8-wave LDS KV staging):** V620 `qsa_dense=1.967e-5`, `qsa_sparse=1.931e-5`, `qsa_split=1.911e-6 / 4.267e-6`; XTX `qsa_dense=2.055e-5`, `qsa_sparse=1.574e-5`, `qsa_split=1.910e-6 / 4.159e-9`; `int8_per32 cos >= 0.999987`.
- **`hix2 test qwen4-tp --gpus 4,5` (`TP=2`, V620):** `pf_cos=0.999083`, `dc_cos=0.998042`, `4/4` greedy tokens match.
- **`hix2 bench 16k1k` (`16K` `B=4`):** V620 cold TTFT `15,325.82 ms` vs warm radix TTFT `521.00 ms` (`29.42x`, `15,872` saved tokens); XTX cold TTFT `9,467.79 ms` vs warm radix TTFT `289.07 ms` (`32.75x`).

---

## 3. Inkling-2-Mini (`HI2 v4.1 3.5bpw`)

### Live Server Decode (`Inkling-2-Mini-HI2-3.5bpw`, `dense=fp16`)

| KV Mode | Context (`L`) | Temp (`T`) | V620 (`gfx1030`) | RX 7900 XTX (`gfx1100`) | Notes |
|---|---:|---:|---:|---:|---|
| `fp16` | `512` | `0.7` | `56.71 tok/s` | `97.75 tok/s` | `+68.0%` V620 / `+42.4%` XTX (`prose_temp07`) |
| `fp16` | `4,096` | `0.0` | `55.50 tok/s` | `95.75 tok/s` | Greedy |
| `fp16` | `65,536` | `0.0` | `45.39 tok/s` | `75.64 tok/s` | Greedy |
| `int8_per32` | `4,096` | `0.0` | `55.58 tok/s` | `94.22 tok/s` | Greedy |
| `int8_per32` | `98,304` | `0.0` | `42.03 tok/s` | `64.04 tok/s` | Greedy |

### Real-Weight `TP=1, 2, 4` Matrix (V620, `hix2 pack`)

Packed checkpoint: `1,009` entries, `24.25 GiB` (`26,041,279,360 B`, `flags=0x7`, `sha256_ok=true`, `vocab=200058`, `experts=128`, `split_w13=true`, `hot_draft=32768`).

| Topology | GPUs | VRAM / GPU | `prefill_cos` / `dec0_cos` | Greedy Match | `itl_2k` | `itl_16k` | `ttft_16tok` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`TP=1`** | 1× V620 (`--gpus 4`) | `24,670 MiB` | reference (`prefill_tok=220`) | `—` | `22.65 ms` (`44.2 tok/s`) | `24.01 ms` (`41.6 tok/s`) | `117.38 ms` |
| **`TP=2`** | 2× V620 (`--gpus 4,5`) | `13,278 MiB` | `0.999858` / `0.999602` | `12/12` | `19.20 ms` (`52.1 tok/s`) | `20.53 ms` (`48.7 tok/s`) | `78.82 ms` |
| **`TP=4`** | 4× V620 (`--gpus 4,5,6,7`) | `7,583 MiB` | `0.999430` / `0.999354` | `12/12` | `17.29 ms` (`57.8 tok/s`) | `18.72 ms` (`53.4 tok/s`) | `77.82 ms` |

Real-weight acceptance gates (`hix2 test real-inkling2 --gpus 4`):
- `real_step0_logits`: `first_tok=19 (ref=19)`, `cos_sim=0.999357`, `rel_l2=3.942e-2`.
- `real_gen_megakernel` (`c=1`, 8 tok): `202.19 ms` (`real_c1_megakernel_vs_batched`: `cos_sim=0.999782`, `rel_l2=2.107e-2`; `mk=202.19 ms` vs `batched=418.06 ms`).
- `real_vit_23L` (`2×2` cells): `rel_l2=4.196e-4`, `max_abs=1.953e-3`; `real_vit_inject_embeds`: `logit_delta_rel_l2=2.259e-1`.
- `real_dspark_spec`: `lossless=bit_exact` (`2/12` accepted in 5 steps); `real_vram_prefix_snap` (`P=1280`): `radix_hits=1`, `saved_toks=1280`.
- `real_gpu_sample_logits` (`greedy_k1`, `topk16_u0`, `topp09_u0`): `tok=19 rank=1`.

### Synthetic `TP=1, 2, 4` P2P & `1K–128K` Megakernel Sweep

- **`hix2 test tp` (V620):**
  - `TP=1` (`--gpus 4`): `itl_2k=10.24 ms` (`97.7 tok/s`), `itl_16k=11.73 ms` (`85.3 tok/s`).
  - `TP=2` (`--gpus 4,5`): `itl_2k=8.60 ms` (`116.2 tok/s`), `itl_16k=10.02 ms` (`99.8 tok/s`), `rank_diff=0`, `aborts=0`, `12/12` match.
  - `TP=4` (`--gpus 4,5,6,7`): `itl_2k=7.97 ms` (`125.5 tok/s`), `itl_16k=9.52 ms` (`105.0 tok/s`), `rank_diff=0`, `aborts=0`, `12/12` match (`vram_per_gpu=766 MiB`).
- **`hix2 test p2p` (`same_pex_switch=true`, V620):**
  - `TP=2`: `max_abs=0.000e0`, `rank_diff_bytes=0`, `ar_4608B_f16 p50=27.84 us`, `ar_64KB_f16 p50=30.41 us`, `stress_1000x_f32 p50=27.05 us` (`aborts=0`).
  - `TP=4`: `max_abs=0.000e0`, `rank_diff_bytes=0`, `ar_4608B_f16 p50=32.52 us`, `ar_64KB_f16 p50=48.39 us` (`4.06 GB/s`), `stress_1000x_f32 p50=33.50 us` (`aborts=0`).

Single-GPU persistent 48-visit megakernel sweep (`hix2 test decode contract`, V620):

| Mode | `ctx=1,024` | `ctx=2,048` | `ctx=16,384` | `ctx=32,768` | `ctx=131,072` (`128K`) | `128K` Parity vs `fp16` |
|---|---:|---:|---:|---:|---:|---|
| **`w8a16_i8kv`** | `9.79 ms` (`102.16 tok/s`) | `9.90 ms` (`101.05 tok/s`) | `11.41 ms` (`87.63 tok/s`) | `13.09 ms` (`76.39 tok/s`) | `20.74 ms` (`48.22 tok/s`) | `cos=0.999210`, `4/4` exact |
| **`w8a16_fp16kv`** | `9.86 ms` (`101.38 tok/s`) | `9.96 ms` (`100.37 tok/s`) | `11.56 ms` (`86.49 tok/s`) | `13.23 ms` (`75.57 tok/s`) | `22.13 ms` (`45.18 tok/s`) | `cos=0.999568`, `4/4` exact |
| **`int8_per32`** | `14.39 ms` (`69.48 tok/s`) | `14.50 ms` (`68.99 tok/s`) | `15.98 ms` (`62.57 tok/s`) | `17.68 ms` (`56.55 tok/s`) | `25.17 ms` (`39.72 tok/s`) | `cos=0.999765`, `4/4` exact |
| **`fp16`** | `14.44 ms` (`69.23 tok/s`) | `14.56 ms` (`68.69 tok/s`) | `16.14 ms` (`61.95 tok/s`) | `17.66 ms` (`56.63 tok/s`) | `26.52 ms` (`37.70 tok/s`) | reference, `4/4` exact |

On RX 7900 XTX (`gfx1100`), `hix2 test decode` reaches `110.21 tok/s` (`fp16`) and `142.02 tok/s` (`w8a16_fp16kv`).
Standalone `128K` split-KV needle (`pos=131,072`): `fp16` `needle_cos=1.000000`, `int8_per32` `needle_cos=0.999995`.

### `128K` L3 Multi-Query Shared-Prefix Decode (`hix2 bench decode-l3`, `hix2 test concurrency`)

The `decode_l3_mq` kernel activates for shared prefixes `>= 32,768` tokens (`16K` stays on `rel_attn_split` at `0.99x–1.02x` on V620 and `1.00x` on XTX). On V620 (`rocprofv3`), `SQ_INSTS_VALU` dropped `-40%` to `-51%` and `SQ_WAIT_ANY` dropped `-33%` to `-34%`.

| Workload (`L=128K`) | V620 (`gfx1030`) | RX 7900 XTX (`gfx1100`) | Notes |
|---|---:|---:|---|
| Micro `shared_pure fp16` (`q=4` / `q=8`) | `4.055 ms` (`1.44x`, `132.4 GB/s`) / `7.629 ms` (`1.46x`) | `2.524 ms` (`1.44x`, `212.7 GB/s`) / `4.684 ms` (`1.61x`) | Isolated L3 MQ |
| Micro `shared_pure int8` (`q=4` / `q=8`) | `3.439 ms` (`1.81x`) / `7.890 ms` (`1.51x`) | `2.616 ms` (`1.49x`) / `4.894 ms` (`1.66x`) | Vectorized i8 LDS |
| Micro `dspark fp16` (`q=2` / `q=4`) | `2.476 ms` (`1.42x`, `216.8 GB/s`) / `4.339 ms` (`1.54x`) | `2.104 ms` (`1.43x`, `255.1 GB/s`) / `—` | Speculative verify |
| 48v E2E `w8a16_fp16kv` `c=4` / `c=8` | `78.78 ms` (`1.22x`) / `120.67 ms` (`1.17x`, `66.30 tok/s`) | `—` / `105.58 ms` (`1.14x`, `75.77 tok/s`) | Shared-prefix decode |
| 48v E2E `w8a16_i8kv` `c=4` / `c=8` | `79.37 ms` (`1.25x`) / `122.79 ms` (`1.19x`, `65.15 tok/s`) | `—` / `107.31 ms` (`1.18x`, `74.55 tok/s`) | Shared-prefix decode |

- **Batched concurrency (`hix2 test concurrency`, V620):** `w8a16_fp16kv` `c=8` `115.26 tok/s` (`ctx=2,048`; `126.10 tok/s` on `--gpus 2`) and `96.03 tok/s` (`ctx=16,384`; `101.48 tok/s` on `--gpus 2`); `w8a16_i8kv` `c=8` `115.18 tok/s` (`ctx=2,048`; `126.19 tok/s` on `--gpus 2`); `batched_wide_c12` `0` differing tokens and `0` differing logit bytes (`cos >= 0.999905` across modes on both V620 and XTX).

### DSpark / MTP Speculative Engine (`hix2 test spec`)

- **Parity:** CPU FP64 parity (`K=7`) matches `7/7` tokens (`full V=4096` `bb_rel_l2=1.234e-3`, `logits_rel_l2=2.164e-3`; `hot V=1024` `logits_rel_l2=2.165e-3`). Closed-loop Leviathan/Chen verification (`48v target + DSpark K=4`) passes `16/16` exact tokens (`0` divergence) on both V620 and XTX.
- **Draft latency (V620, `synthetic_32768` hot vocab):**
  - `ctx=2,048`: `2.774 ms` (`K=2`), `2.946 ms` (`K=4`), `3.199 ms` (`K=7`).
  - `ctx=16,384`: `3.324 ms` (`K=2`), `3.737 ms` (`K=7`).
  - `ctx=131,072`: `8.621 ms` (`K=2`), `9.028 ms` (`K=7`).

---

## 4. Attention & Prefill

RDNA3 uses Q-split Wave32 WMMA (`28,704 B` LDS, `2 WGs/CU`) with cached L3 splits; RDNA2 uses vectorized `v_perm_b32` INT8 dequantization and `sdot4` single-copy MoE prefill (`hix2 bench attn`, `hix2 test prefill`, `hix2 bench 16k1k`).

| Benchmark | V620 (`gfx1030`) | RX 7900 XTX (`gfx1100`) | Parity / Notes |
|---|---:|---:|---|
| `hix2 bench attn` `fp16` `M=512, L=16K` | `4.105 ms` | `4.164 ms` (`24.37 TF`, `+37.9%`) | `L=32K` parity `2.3e-4` |
| `hix2 bench attn` `fp16` `M=512, L=128K` | `38.265 ms` | `28.365 ms` (`29.02 TF`, `+39.7%`) | Cached L3 splits |
| `hix2 bench attn` `int8_per32` `M=512, L=16K` | `4.422 ms` | `—` | `L=32K` parity `5.2e-3` |
| `hix2 bench attn` `int8_per32` `M=512, L=128K` | `42.279 ms` (`84.114 ms` @ `M=1024`) | `30.839 ms` (`26.69 TF`, `+42.0%`) | `v_perm_b32` / Q-split |
| `hix2 test prefill` `48v fp16` `L=1,024` | `1,990.6 tok/s` | `3,114.5 tok/s` | Chunked prefill |
| `hix2 test prefill` `48v fp16` `L=16,384` | `1,723.7 tok/s` (`9,505.14 ms`) | `2,741.5 tok/s` | Chunked prefill |
| `hix2 test prefill` `48v fp16` `L=32,768` | `—` | `2,520.8 tok/s` (`+7.2%`) | Chunked prefill |
| `hix2 bench 16k1k` `B=1` cold -> warm radix TTFT | `10,011.01 -> 401.95 ms` (`24.91x`) | `6,333.46 -> 276.92 ms` (`22.87x`) | `15,872` tokens reused |

- **`hix2_moe_prefill_a8_v8` (`M=4, top_k=8`):** `rel_l2=0.000e0`, `max_abs=0.000e0` vs CPU-A8 reference (`cos_sim=0.999357` vs FP16 reference).

---

## 5. LFM3-Omni

Measured on Radeon PRO V620 (`gfx1030`, 512 GB/s peak GDDR6) with `hix2 bench lfm3`, `hix2 serve`, and `hix2 test lfm3`.

### Microbenchmarks & Concurrent Serving (V620)

| Workload | Latency / Speed | Bandwidth / Concurrency |
|---|---|---|
| `hix2 bench lfm3` `ctx=512` prefill | `83.6 ms` (`6,125 tok/s`; `6,062 tok/s` in PR #49) | `—` |
| `hix2 bench lfm3` `ctx=512` backbone / e2e decode | `9.59 ms` (`104.2 tok/s`) / `10.89 ms` (`91.9 tok/s`) | `305.7 GB/s` / `317.6 GB/s` (`62.0%` peak) |
| `hix2 bench lfm3` `ctx=1,024` prefill | `7,866 tok/s` (`130.4 ms`, `7,853 tok/s` in PR #14) | `—` |
| `hix2 bench lfm3` `ctx=1,024` backbone / e2e decode | `9.63 ms` (`103.8 tok/s`) / `10.93 ms` (`91.5 tok/s`; `91.2` in PR #49) | `304.5 GB/s` / `316.4 GB/s` |
| `hix2 serve` `1k/512` `c=1` / `c=8` | `89.2 tok/s/req` (`p50 11.0 ms`) / `71.0 tok/s/req` (`p50 13.7 ms`) | `c=8`: `568 tok/s` agg (`70.8 tok/s/req` in PR #48) |
| `hix2 serve` `16k/1k` `c=1` / `c=8` | `81.2 tok/s/req` (`p50 12.3 ms`) / `44.6 tok/s/req` (`p50 19.3 ms`) | `c=8`: `357 tok/s` agg (`46.9 tok/s/req` in PR #48) |

### Speech Real-Time & HF Golden Parity (V620)

- **Speech RT (`hix2 serve`):**
  - Interleaved (`11.52s` audio): `3.59s` (**`3.21x` RT**).
  - TTS (`3.36s` audio): `0.97s` (**`3.46x` RT**).
  - Streaming (`11.52s` audio): `3.69–3.70s` (**`3.11x` RT**, `first_text 0.03s`, `first_audio 0.10s`; radix-`5x256` iSTFT codec reduced latency `14.3–14.7 ms -> 3.6–3.9 ms`).
- **HF Golden Parity (`hix2 test lfm3`, V620):**
  - `lfm3_golden`: `24` layers, worst `rel_l2=1.023e-3`, logits `2.547e-4`, `argmax 597 == HF`.
  - `lfm3_vision`: worst layer `rel_l2=4.170e-3`, projector `3.318e-3`, GPU prep `1.285e-2`.
  - `lfm3_video`: tower `rel_l2=7.048e-3`, GPU pair path `7.048e-3`.
  - `lfm3_audio`: worst stage `rel_l2=1.219e-3`, projector `1.377e-3`.
  - `lfm3_speech`: depth worst `rel_l2=1.294e-3` (`12/12` codes); codec worst stage `rel_l2=1.022e-3`, waveform `2.291e-3` (`71,040` samples).
- **RDNA3 Cross-Host (`gfx1100`):** `hix2 test lfm3` passes (`lfm3_vcn_420_nv12_resize_patchify rel_l2=0.000e0`, `lfm3_mel_f16 rel_l2=2.922e-5`).

---

## 6. Vision, VCN 3.0/4.0, Scheduler, Container & CPU SIMD

### Qwen4 Vision (`hix2 test qwen4-vision`, 27L HF Golden, `grid=16x18`, `delta=-63`)

| Check | V620 (`gfx1030`, VCN 3.0) | RX 7900 XTX (`gfx1100`, VCN 4.0) | CPU `AVX2` (`16T`) |
|---|---|---|---|
| Synthetic oracle | `cos=1.000000`, `rel_l2=3.208e-4` | `cos=1.000000`, `rel_l2=3.214e-4` | `cos=1.000000`, `rel_l2=2.766e-4` |
| VCN `128x96` JPEG `dma-buf` (`70` tok) | `cos=1.00000` | `cos=1.00000` | `—` |
| HF `after_blocks` / `after_merger` | `0.999995` / `0.999994` (`3.465e-3`) | `0.999994` / `0.999994` (`3.593e-3`) | `0.999995` / `0.999994` |
| HF `image.ppm` / `image.jpg` (VCN vs CPU) | `0.999988` / `0.999375` | `0.999989` / `0.999310` | `0.999990` / `—` |

### Inkling-2 23-Block ViT & VCN 3.0/4.0 Media (`hix2 test vision`)

- **Gate V1 (CPU FP64 parity):** `clip_bf16 rel_l2=6.290e-4`, `exact rel_l2=7.897e-4`.
- **Gate V2 (23-block ViT, `16×16` cells = `1,025` tokens, V620):** `dev_p50=52.48 ms`, `e2e_p50=52.67 ms`, `parity=exact`.
- **Gate V3 (GPU cell packing & VCN `dma-buf`):** `vision_rgb_to_cells_gpu` `parity=bit_exact`; `vcn_jpeg_dmabuf_vit` `quadrants=exact`, `oob_pad=-1.0` on both V620 (VCN 3.0) and XTX (VCN 4.0).
- **Gate V4 (Pooled VCN vs CPU PNG/RGB ingest, V620 `--gpus 2`):**
  - `640×640` (`256` cells): `cpu_png=1.79 ms`, `vcn_unpool=0.89 ms`, `vcn_pool=0.64 ms` (`2.79x` vs PNG, `1.39x` vs unpooled VCN); E2E (`ingest + 23L ViT`) `54.33 ms` vs `53.49 ms`.
  - `1920×1080` (`1,296` cells): `cpu_png=11.27 ms`, `vcn_unpool=2.93 ms`, `vcn_pool=2.66 ms` (`4.23x` vs PNG).
  - `16× 640×640` MJPEG (`4,096` cells): `cpu_png=28.46 ms`, `vcn_unpool=14.27 ms`, `vcn_pipe=8.30 ms` (`3.43x` vs PNG, `1.72x` vs unpooled VCN).
  - `8× 1920×1080` MJPEG (`10,368` cells): `cpu_png=90.09 ms`, `vcn_unpool=23.83 ms`, `vcn_pipe=20.41 ms` (`4.41x` vs PNG, `1.17x` vs unpooled VCN).

### Scheduler Gates (S1–S4), Server, eBPF & Distroless Container

- **Scheduler (`hix2 bench sched`):**
  - `TP=1` (V620 `--gpus 2`, `4×` concurrent `P=256->272 gen=6`): `24/24` exact parity, `radix_hits=4`, `saved_tok=1024`, `wall=508.39 ms` (`509.77 ms` in `hix2:distroless`), `kv_leaks=0`, `hazards_avoided=12`. Also passes `24/24` on XTX.
  - **Gate S1 (`ragged_fusion_parity`, `D=2+P=128`):** `ragged_steps=4`, `exact_parity=6/6`, `kv_leaks=0`.
  - **Gate S2 (`partial_prefix_multiturn_lru`, `max_snaps=2`):** `saved_tok=128`, `exact_parity=4/4`, `kv_leaks=0`.
  - **Gate S3 (`kv_oom_preemption_requeue`, `bpv=32`):** `radix_evicted=82`, `preemptions=3`, `exact_parity=32/32`, `kv_leaks=0`.
  - **Gate S4 (`moe_prefill_fp16`, `--moe-act a16`):** `i8_copy_va=0`, `exact_parity=4/4`, `kv_leaks=0`.
  - `TP=2` (V620 `--gpus 2,3`, `8×` concurrent): `48/48` exact parity, `radix_hits=8`, `saved_tok=2048`, `wall=981.34 ms`, `kv_leaks=0`.
  - `TP=4` (V620 `--gpus 4,5,6,7`, `8×` concurrent): `48/48` exact parity, `radix_hits=8`, `saved_tok=2048`, `wall=4561.90 ms`, `kv_leaks=0`.
- **Server, HF Cold-Pack & eBPF:**
  - `hix2 test server`: `io_uring_server_e2e 15/15` checks pass on V620 (`TP=1`, `TP=2`), XTX, and `hix2:distroless`.
  - `hix2 test hf BlivionIaG/Inkling-2-Mini-HI2-3.5bpw`: cold auto-pack writes `1012` entries (`14.31 GiB`, `sha256_ok=true`, `draft_vocab=32768`); `--prune-safetensors` frees `14,571 MiB` (`3` shards).
  - `hix2 test ebpf`: `zig-out/ebpf/kfd_watch.bpf.o` (`em_bpf=true sections=34 maps=true probes=4`), `memlock_unlimited=true`, `compact_unevictable=0`, `allocstall_delta=0`, `compact_stall_delta=0`.
- **Distroless Container (`hix2:distroless`):** Built on `gcr.io/distroless/static-debian13:nonroot`, **`28.9MB`** image size (**`17MB`** static `x86_64-linux-musl` / `x86_64_v3` binary), zero ROCm libraries.

### CPU SIMD (`--backend cpu`)

| Suite / Workload | ISA / Threads | Host | Result |
|---|---|---|---|
| `hix2 test vektor1` (`Vektor-1-132M`) | `avx2` / `scalar` | EPYC 7K62 (`par1-cs25`) | `209.17 tok/s` (`avx2`) / `241.57 tok/s` (`scalar`) |
| `hix2 test vektor1` (`Vektor-1-132M`) | `avx2` (`8T`) | Ryzen 7 5800X3D | `216.29 tok/s` |
| `hix2 test vektor1 --cpu-isa avx512` | `avx512` | AVX2-only hosts | `rc=1` (`error.Unsupported`, no `SIGILL`) |
| `hix2 test lfm3` (real-weight HF golden) | `avx2` (`16T`) | EPYC 7K62 (`par1-cs25`) | `24` layers, worst `rel_l2=1.094e-3`, `argmax 597 == HF` |
| `hix2 test qwen4-vision` (HF golden) | `avx2` (`16T`) | EPYC 7K62 (`par1-cs25`) | `after_merger cos=0.999994`, `image.ppm cos=0.999990` |
