# `hix2` Benchmarks & Verification Receipts (`gfx1030`)

All measurements recorded on AMD Radeon PRO V620 (`gfx1030`, 144 SIMDs / 72 CUs, PCIe PEX88096 topology on `par1-cs25`) using zero-ROCm `/dev/kfd` usermode AQL queues (`zero_rocm_maps=true`, `wave=32`, `scratch=0B`, `kfd_evicted_ms_delta=0 ms`).

---

## 1. Real Inkling-2-Mini HI2 v4.1 (3.5bpw `.hix2pack`) — `TP=1, 2, 4`

Packed checkpoint (`--pack-model`): `1,009` entries, `24.25 GiB` (`26,041,279,360 B`, `flags=0x7`, `sha256_ok=true`, `vocab=200058`, `experts=128`, `split_w13=true`, `hot_draft=32768`).

| Topology | GPUs | VRAM / GPU | `prefill_cos` / `dec0_cos` | Greedy Match | `itl_2k` | `itl_16k` | `ttft_16tok` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`TP=1`** | 1× V620 (`gpu=4`) | `24,670 MiB` | reference (`prefill_tok=220`) | — | `22.65 ms` (`44.2 tok/s`) | `24.01 ms` (`41.6 tok/s`) | `117.38 ms` |
| **`TP=2`** | 2× V620 (`4,5`) | `13,278 MiB` | `0.999858` / `0.999602` | **`12/12`** | **`19.20 ms` (`52.1 tok/s`)** | **`20.53 ms` (`48.7 tok/s`)** | `78.82 ms` |
| **`TP=4`** | 4× V620 (`4,5,6,7`) | `7,583 MiB` | `0.999430` / `0.999354` | **`12/12`** | **`17.29 ms` (`57.8 tok/s`)** | **`18.72 ms` (`53.4 tok/s`)** | `77.82 ms` |

Additional single-GPU real-weight gates (`--test-real-inkling2`, `gpu=4`):
- `real_step0_logits`: `first_tok=19 (ref=19)`, `cos_sim=0.999357`, `rel_l2=3.942e-2`.
- `real_gen_megakernel` (`c=1`, 8 tok): `202.19 ms`; `real_c1_megakernel_vs_batched`: `cos_sim=0.999782`, `rel_l2=2.107e-2` (`mk=202.19 ms` vs `batched=418.06 ms`).
- `real_vit_23L` (`2×2` cells = 4): `rel_l2=4.196e-4`, `max_abs=1.953e-3`; `real_vit_inject_embeds`: `logit_delta_rel_l2=2.259e-1`.
- `real_dspark_spec`: `lossless=bit_exact` (`2/12` accepted in 5 steps); `real_vram_prefix_snap` (`P=1280`): `radix_hits=1`, `saved_toks=1280`, `bit_exact_toks={ 266, 68014, 1592, 149882 }`.
- `real_gpu_sample_logits` (`greedy_k1`, `topk16_u0`, `topp09_u0`): `tok=19 rank=1`.

---

## 2. Single-Process `TP=2, 4` P2P Collectives & Megakernel ABBA Optimization

### Fused P2P Push/Reduce + Parallel Split `W1+W3` + Greedy Logits Skip (Synthetic `TP=1, 2, 4`, `--test-tp`)

| Topology | Revision | `itl_2k` | `itl_16k` | Parity & P2P Safety |
|---|---|---:|---:|---|
| **`TP=1`** | `base` / `head` (GPU 4) | `10.24 ms` (`97.7 tok/s`) | `11.73 ms` (`85.3 tok/s`) | `prefill_tok=1443` |
| **`TP=2`** (`4,5`) | `base` | `9.79 ms` (`102.2 tok/s`) | `11.20 ms` (`89.3 tok/s`) | `rank_diff=0`, `aborts=0`, `12/12` |
| **`TP=2`** (`4,5`) | **`head` (fused P2P + par `W1+W3`)** | **`8.60 ms` (`116.2 tok/s`, `+13.7%`)** | **`10.02 ms` (`99.8 tok/s`, `+11.8%`)** | `rank_diff=0`, `aborts=0`, `12/12`, `cos=0.987888 / 0.986661` |
| **`TP=4`** (`4,5,6,7`) | `base` | `8.54 ms` (`117.1 tok/s`) | `10.10 ms` (`99.0 tok/s`) | `rank_diff=0`, `aborts=0`, `12/12` |
| **`TP=4`** (`4,5,6,7`) | **`head` (fused P2P + par `W1+W3`)** | **`7.97 ms` (`125.5 tok/s`, `+7.2%`)** | **`9.52 ms` (`105.0 tok/s`, `+6.1%`)** | `rank_diff=0`, `aborts=0`, `12/12`, `cos=0.987156 / 0.989760` |

### Push-Only P2P Collective Latency (`--test-p2p`, `same_pex_switch=true`)

- **`TP=2` (`4,5`):** `max_abs=0.000e0`, `rank_diff_bytes=0` (`4608B..2MiB`), `p2p_argmax_f32` `rank_exact=true tie_break=exact`; `ar_4608B_f16 p50=27.84 us`, `ar_9216B_f32 p50=28.57 us`, `ar_64KB_f16 p50=30.41 us`, `stress_1000x_f32 p50=27.05 us aborts=0`.
- **`TP=4` (`4,5,6,7`):** `max_abs=0.000e0`, `rank_diff_bytes=0` (`4608B..2MiB`), `p2p_argmax_f32` `rank_exact=true tie_break=exact`; `ar_4608B_f16 p50=32.52 us`, `ar_9216B_f32 p50=35.55 us`, `ar_64KB_f16 p50=48.39 us (4.06 GB/s)`, `stress_1000x_f32 p50=33.50 us aborts=0`.

---

## 3. Single-GPU Decode, Batched Concurrency & Infinity Cache L3 Split-KV (`1K–128K`)

### Multi-Context Decode Sweep (`c=1`, Persistent 72-CU Megakernel `0 AQL/tok`, `--test-decode --contract`)

| Mode | `ctx=1,024` | `ctx=2,048` | `ctx=16,384` | `ctx=32,768` | **`ctx=131,072` (`128K`)** | `128K` Parity vs `fp16` |
|---|---|---|---|---|---|---|
| **`w8a16_i8kv`** | `9.79 ms` (`102.16 tok/s`) | `9.90 ms` (`101.05 tok/s`) | `11.41 ms` (`87.63 tok/s`) | `13.09 ms` (`76.39 tok/s`) | `20.74 ms` (**`48.22 tok/s`**) | `cos=0.999210`, `4/4` exact |
| **`w8a16_fp16kv`** | `9.86 ms` (`101.38 tok/s`) | `9.96 ms` (`100.37 tok/s`) | `11.56 ms` (`86.49 tok/s`) | `13.23 ms` (`75.57 tok/s`) | `22.13 ms` (**`45.18 tok/s`**) | `cos=0.999568`, `4/4` exact |
| **`int8_per32`** | `14.39 ms` (`69.48 tok/s`) | `14.50 ms` (`68.99 tok/s`) | `15.98 ms` (`62.57 tok/s`) | `17.68 ms` (`56.55 tok/s`) | `25.17 ms` (`39.72 tok/s`) | `cos=0.999765`, `4/4` exact |
| **`fp16`** | `14.44 ms` (`69.23 tok/s`) | `14.56 ms` (`68.69 tok/s`) | `16.14 ms` (`61.95 tok/s`) | `17.66 ms` (`56.63 tok/s`) | `26.52 ms` (`37.70 tok/s`) | reference, `4/4` exact |
| *Sequential per-op AQL (`fp16`)* | — | `89.76–100.04 ms` | — | — | `119.68 ms` (`8.36 tok/s`) | — |

Standalone `128K` split-KV needle (`pos=131,072`, `64 × 2048`, needle @ `65,536`): `fp16` `needle_cos=1.000000`, `int8_per32` `needle_cos=0.999995` (`rel_l2=0.000e0`).

### 48-Visit Chunked Prefill & Isolated L3 Split-KV FlashAttention (`--test-prefill`, `--bench-attn`)

- **Single-Copy HI2 Prefill & 48-Visit Chunked Prefill (`--test-prefill`, `gpu=2`):**
  - `hix2_moe_prefill_a8_v8 routed CPU-A8` (single-copy `w_i3`/`w_i4`/`w_i2` via 1 KiB LDS LUT + `sdot4`, `M=4, top_k=8`): **`rel_l2=0.000e0 max_abs=0.000e0`** (bit-exact vs CPU-A8 reference; `cos_sim=0.999357` vs FP16 reference).
  - `prefill_48v` (`c=1`, `chunk=512`, `fp16`): `L=64` exact handoff (`tok_64=749, tok_65=2755`), `L=1,024` `min=532.77 ms` (**`1,922.0 tok/s`**), `L=16,384` `min=9,505.14 ms` (**`1,723.7 tok/s`**), `kfd_evicted_ms_delta=0 ms`.
- **48-Visit Peak Decode Matrix (`gpu=4`, `175W`, `--test-decode --contract`, above table):**
  - Re-verified on busy-host `gpu=2` (`kfd_evicted_ms_delta=0 ms`): `w8a16_i8kv` `100.37 tok/s` (`ctx=1K`), `46.41 tok/s` (`ctx=128K`); `w8a16_fp16kv` `99.78 tok/s` (`ctx=1K`), `44.33 tok/s` (`ctx=128K`); `int8_per32` `cos=0.999765`, `w8a16_fp16kv` `cos=0.999568`, `w8a16_i8kv` `cos=0.999333` (`4/4` exact vs FP16 at `128K`, `0` differing bytes on repeat).
- **Isolated L3 Split-KV FlashAttention (`M=512`, `S=1 -> best`, all parity `<= 5.0e-4`):**
  - `fp16`: `L=16K` `4.204 ms` (**`24.14 TF`**, `1.09×`), `L=32K` `9.967 ms` (**`20.52 TF`**, `1.11×`), `L=128K` `39.300 ms` (**`20.94 TF`**, `1.16×`).
  - `int8_per32`: `L=16K` `4.744 ms` (**`21.39 TF`**, `1.03×`), `L=128K` `43.219 ms` (**`19.04 TF`**, `1.12×`).

### Batched Concurrency & Multi-Query Shared-Prefix Decode (`--concurrency`, `--bench-decode-l3`)

| Mode / Context | `c=1` Batched | `c=2` Agg | `c=4` Agg | **`c=8` Agg (`per-seq`)** | Parity |
|---|---:|---:|---:|---:|---|
| **`w8a16_fp16kv` (`ctx=2,048`)** | `23.19 tok/s` | `43.72 tok/s` | `76.27 tok/s` | **`115.26 tok/s`** (`14.41`) | `0` differing logit bytes vs solo |
| **`w8a16_i8kv` (`ctx=2,048`)** | `23.20 tok/s` | `43.75 tok/s` | `76.32 tok/s` | **`115.18 tok/s`** (`14.40`) | `0` differing logit bytes vs solo |
| **`w8a16_fp16kv` (`ctx=16,384`)** | `20.90 tok/s` | `39.02 tok/s` | `65.11 tok/s` | **`96.03 tok/s`** (`12.00`) | `0` differing logit bytes vs solo |

- **Batched Decode Scaling & Wide `B=12` Single-Pass (`--concurrency`, `gpu=2`):**
  - Latest `gpu=2`: `w8a16_i8kv` (`ctx=2,048`) `c=4` `82.54 tok/s`, `c=8` **`126.19 tok/s`**; `w8a16_fp16kv` (`ctx=2,048`) `c=8` **`126.10 tok/s`** (`ctx=16,384` **`101.48 tok/s`**); `fp16` (`ctx=2,048`) `c=8` **`120.79 tok/s`**; **`batched_wide_c12`** (`w8a16_fp16kv`, `c=12` single pass): **`0 differing tokens, 0 differing logit bytes`** (`kfd_evicted_ms_delta=0 ms`).
- **L3 Multi-Query Shared-Prefix Decode (`--bench-decode-l3`, `128K`):**
  - Isolated `fp16`: `shared_pure` `c=4` **`2.25×`**, `c=8` **`2.35×`**; DSpark `K=2` **`2.01×`** (`218.4 GB/s`), `K=4` **`2.36×`** (all parity `rel_l2 <= 7.298e-6`).
  - 48-visit E2E `128K`: `w8a16_fp16kv` `c=4` `49.07 tok/s` (`1.52×`), `c=8` **`65.99 tok/s`** (`1.46–1.58×`); `w8a16_i8kv` `c=8` **`54.45 tok/s`** (`1.22–1.32×`), `parity=exact`.

---

## 4. Speculative Decoding (`--test-spec dspark`), Vision (`--vision`), Scheduler & Container

- **DSpark / MTP Speculative Engine (`--test-spec dspark`):**
  - CPU FP64 parity (`K=7`): `7/7` tok match (`full V=4096` `bb_rel_l2=1.234e-3 logits_rel_l2=2.164e-3`; `hot V=1024` `logits_rel_l2=2.165e-3`).
  - Closed-loop lossless Leviathan/Chen verification (`48v target + DSpark K=4`): **`16/16` exact tokens (`0` divergence)**.
  - Inkling-2-Mini draft latency (`synthetic_32768` hot vocab): `ctx=2,048`: **`2.774 ms`** (`K=2`), **`2.946 ms`** (`K=4`), **`3.199 ms`** (`K=7`); `ctx=16,384`: **`3.324 ms`** (`K=2`), **`3.737 ms`** (`K=7`); **`ctx=131,072`**: **`8.621 ms`** (`K=2`), **`9.028 ms`** (`K=7`).
- **23-Block ViT & Zero-Copy VCN 3.0 Hardware Media (`--vision`):**
  - `/dev/dri/renderD130` & `renderD132` DRM probe: `vcn_dec=3.0 rings=0x1 vcn_jpeg=3.0 rings=0x1`.
  - Gate V1 CPU FP64 parity: `clip_bf16 rel_l2=6.290e-4`, `exact rel_l2=7.897e-4`.
  - Gate V2 23-block ViT (`16×16` cells = `1,025` ViT tokens, async Queue 1 -> Queue 0): **`dev_p50=52.48 ms`**, **`e2e_p50=52.67 ms`**, `parity=exact`.
  - Gate V3 GPU Cell Packing & VCN 3.0 Zero-Copy E2E: `vision_rgb_to_cells_gpu` (`53×47` -> 4 cells, `-1.0f16` OOB pad) `parity=bit_exact`; `vcn_jpeg_dmabuf_vit` (`64×64` 4:2:0 VCN 3.0 `AMDGPU_HW_IP_VCN_JPEG` -> PRIME `dma-buf` -> `AMDKFD_IOC_IMPORT_DMABUF` -> `hix2_vit_nv12_to_cells` -> ViT) **`quadrants=exact`**, **`oob_pad=-1.0`** (`kfd_evicted_ms_delta=0 ms`).
  - Gate V4 Double-Buffered Pooled VCN vs CPU PNG/RGB Ingest (`--gpu 2`): `vcn_pool_slot_reuse_4f` (`4×624×624` across 2 VCN+KFD slots) **`quadrants=exact`**, **`oob_pad=-1.0`**; **`640×640`** (`256` cells): `cpu_png=1.79 ms`, `vcn_unpool=0.89 ms`, **`vcn_pool=0.64 ms`** (`2.79×` vs PNG, `1.39×` vs unpooled VCN); **`1920×1080`** (`1,296` cells): `cpu_png=11.27 ms`, `vcn_unpool=2.93 ms`, **`vcn_pool=2.66 ms`** (`4.23×` vs PNG); **`16× 640×640` MJPEG** (`4,096` cells): `cpu_png=28.46 ms`, `vcn_unpool=14.27 ms`, **`vcn_pipe=8.30 ms`** (`3.43×` vs PNG, `1.72×` vs unpooled VCN); **`8× 1920×1080` MJPEG** (`10,368` cells): `cpu_png=90.09 ms`, `vcn_unpool=23.83 ms`, **`vcn_pipe=20.41 ms`** (`4.41×` vs PNG, `1.17×` vs unpooled VCN); **`640×640` E2E (`ingest + 23L ViT`)**: `cpu_png=53.49 ms` vs `vcn_pool=54.33 ms` (ViT dominates single-frame latency).
- **Scheduler, Ragged Fusion, Preemption, `io_uring` Server & eBPF (`--bench-sched`, `--test-server`, `--test-ebpf`):**
  - `--bench-sched` (`TP=1`, `gpu=2`, default single-copy `int8` prefill): `4×` concurrent shared-prefix `P=256->272 gen=6`: **`24/24` exact parity**, `radix_hits=4`, `saved_tok=1024`, **`wall=508.39 ms`** (`509.77 ms` inside `hix2:distroless`), `kv_leaks=0`, `hazards_avoided=12`.
  - **Gate S1 (`ragged_fusion_parity`, `D=2+P=128`):** `ragged_steps=4`, **`exact_parity=6/6`**, `kv_leaks=0`.
  - **Gate S2 (`partial_prefix_multiturn_lru`, `max_snaps=2`):** `saved_tok=128`, **`exact_parity=4/4`**, `kv_leaks=0`.
  - **Gate S3 (`kv_oom_preemption_requeue`, `bpv=32` 4-req oversubscription):** `radix_evicted=82`, `preemptions=3`, **`exact_parity=32/32`**, `kv_leaks=0`.
  - **Gate S4 (`moe_prefill_fp16`, `--moe-prefill-act fp16` on single-copy HI2 VRAM):** `i8_copy_va=0`, **`exact_parity=4/4`**, `kv_leaks=0`.
  - `--bench-sched` (`TP=2`, `gpus=2,3`): `8×` concurrent shared-prefix `P=256->272 gen=6` with mirrored per-rank `RadixTree` + VRAM prefix snapshots + L3 MQ: **`48/48` exact parity**, `radix_hits=8`, `saved_tok=2048`, **`wall=981.34 ms`**, `kv_leaks=0`, `kfd_evicted_ms_delta=0 ms`.
  - `--bench-sched` (`TP=4`, `gpus=4,5,6,7`): `8×` concurrent shared-prefix `P=256->272 gen=6`: **`48/48` exact parity**, `radix_hits=8`, `saved_tok=2048`, `wall=4561.90 ms`, `kv_leaks=0`, `kfd_evicted_ms_delta=0 ms`.
  - `--test-server`: passes `10/10` E2E loopback checks (`health+models+large_rx(>620KiB)+img_sse+video_sse(MJPEG 2-frame)+anthropic_sse+400+413+422+cancel_metrics`, `vision_calls=2`, `vcn_decodes=2`, `cancelled=1`, `kv_leaks=0`, `kfd_evicted_ms_delta=0 ms`) on `TP=1` (`gpu=2`, including auto-packed & pruned Inkling-2-Mini HI2 v4.1 checkpoint with `--served-model-name BlivionIaG/Inkling-2-Mini-HI2-3.5bpw`: `max_seq_len=212784`, `kv_blocks=13316`, `draft_vocab=32768`), `TP=2` (`gpus=2,3` & `4,5`), and live inside `hix2:distroless` (`TP=2`, `gpus=2,3`, `--security-opt seccomp=unconfined`).
  - **HF Hub HTTPS & Cold-Pack/Prune E2E (`--test-hf`, `--prune-safetensors`):** `docker run --rm -u $(id -u):$(id -g) -v "$HOME/.cache/huggingface:/cache/huggingface" hix2:distroless --test-hf BlivionIaG/Inkling-2-Mini-HI2-3.5bpw` passes inside distroless (`sha=bb0131683e1326adc1ea61298053e8820f53bd21`, `hidden=2304`, `layers=24`, `experts=128`, `eos=200006`, `cache=/cache/huggingface`, unmounted fallback `/home/nonroot/.cache/huggingface`); cold auto-pack writes `1012` entries (`14.31 GiB`, `sha256_ok=true`), embeds `mtp.draft_vocab_ids` (`32768`) + `meta.config_json`, and `--prune-safetensors` safely removes `3` shards (`14571 MiB` freed) before serving live `/v1/models` and `/v1/chat/completions`.
  - `--test-tp` (`TP=4`, `gpus=4,5,6,7`, synthetic): `vram_per_gpu=766 MiB`, `rank_diff=0`, `aborts=0`, `prefill_cos=0.987156`, `dec0_cos=0.989760`, `greedy_match=12/12`, `kfd_evicted_ms_delta=0 ms`.
  - `--test-ebpf`: `zig-out/ebpf/kfd_watch.bpf.o` (`em_bpf=true sections=34 maps=true probes=4`), `memlock_unlimited=true`, `compact_unevictable=0`, `allocstall_delta=0`, `compact_stall_delta=0`.
- **Zero-ROCm Distroless Container (`hix2:distroless`):**
  - Base image: `gcr.io/distroless/static-debian13:nonroot` (builder `rocm/dev-ubuntu-24.04:7.2.4`), **`28.9MB` image** (**`17MB` static `x86_64-linux-musl` / `x86_64_v3` binary**), zero ROCm libraries.
  - Verified live on V620s: `--gpu 2 --bench-sched` (`24/24` + Gates S1–S4, `wall=508.50 ms`), `--tp 2 --gpus 2,3 --test-server` (`10/10`, `vcn_decodes=2`, `--security-opt seccomp=unconfined`), `--gpu 2 --smoke`, `--gpu 2 --vision` (Gates V0–V3 + VCN3 PRIME `dma-buf`), `--test-spec dspark`, and `--tp 2 --test-tp`.

---

## 5. `vllm-rdna` Reference Targets (Real Inkling-2-Mini Weights, `par1-cs25`)

From `vllm-inkling2-qlinear/docs/rdna2/inkling2-serving.md` (reference bar for context & scaling targets):

| Topology | Max Ctx | `b=1` Decode ITL (`4k`) | Long-Context Prefill | Long-Context Decode @ Depth |
|---|---:|---|---|---|
| **TP=1** (`29.98 GiB`, FP16 + HI2) | `180,000` | `19.1–19.3 ms` (`51.8–52.3 tok/s`) | `648 tok/s` @ `162,814` | `31.9 ms` (`31.3 tok/s`) @ `162,814` |
| **TP=2** | `1,048,576` (`1M`) | `14.1 ms` (`70.9 tok/s`) | `811 tok/s` @ `261K`; `349 tok/s` @ `1M` | `24.4 ms` @ `261K`; `54.3 ms` @ `1M` |
| **TP=4** | `1,048,576` (`1M`) | — (`SEQS=8`) | `1,589 tok/s` @ `261K`; `690 tok/s` @ `1M` | `17.1 ms` @ `261K`; `32.0 ms` @ `1M` |
