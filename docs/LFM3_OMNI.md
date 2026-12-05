# LFM3-Omni-2B support spec (draft, 2026-12-05)

Source checkpoint: stock `LiquidAI/LFM3-Omni-2B` BF16 safetensors (decision: no
quantization for now; FP16 runtime on gfx1030, convert BF16->FP16 at pack time).
Box copy: `~/.cache/huggingface/hub/models--LiquidAI--LFM3-Omni-2B/snapshots/8a1db8d1217a2d50931d2b2e65038c9b362e2a83`
(665 tensors in `model.safetensors`, 203 in `audio_tokenizer/model.safetensors`, all BF16 except `decoder.istft.window` F32).

Derived from the HF model code (`modeling_lfm3*.py`, `processing_lfm3_omni.py`,
`feature_extraction_lfm3_omni.py`, `modeling_liquid_codec.py`) read by a subagent
and from the real tensor shapes. Items marked UNVERIFIED must be checked against the
reference implementation before porting.

## Components

| Part | Shape | Notes |
|---|---|---|
| Backbone | 24 layers, H=2048, 16Q/4KV heads, hd=128, MLP 7680, vocab 128000 | 13 conv (k=7), 5 SWA (w=256), 6 full; sandwich norm |
| Audio encoder | 17 layers, H=768, 8Q/4KV heads, hd=96, MLP 1792 | 10 conv (k=3), 7 attn, causal, sliding_window 32 |
| Audio downsampler | 3 stride-2 conv2d stages, C=256, flatten 256x16=4096 -> 768 | 8x time reduction -> 12.5 tok/s |
| Audio projector | LayerNorm(768) -> Linear 768->2048 -> GELU -> Linear 2048->2048 | |
| Vision tower | 14 layers, H=1024, 16Q/8KV heads, hd=64, MLP 2560 | 8 conv (3x3 depthwise), 6 bidirectional attn, axial RoPE |
| Vision projector | LayerNorm(1024) -> 2x2 merge (4096) -> Linear 4096->4096 -> GELU -> Linear 4096->2048 | |
| Depthformer | 3 attn layers, H=1024, 32Q/8KV heads, hd=32, MLP 2816 | bidirectional over 12 codebook positions |
| Audio feedback | `codebook_embedding` [24204, 2048] = 12 x 2017 | one backbone position per frame = sum of 12 embeddings |
| LiquidCodec | 24 kHz, 12.5 frames/s, 12 codebooks, FSQ [8,7,6,6] | decoder: 8 layers (5 conv, 3 attn), H=512, window 30 |

## Backbone block (verified in code)

```
r = x; h = operator_norm(x); h = attn(h) | shortconv(h); h = post_operator_norm(h); x = r + h
r = x; h = ffn_norm(x);      h = w2(silu(w1 h) * w3 h);   h = post_ffn_norm(h);     x = r + h
out = embedding_norm(x) -> lm_head (tied to embed_tokens)
```

- RMSNorm: fp32 stats, `y = x*rsqrt(mean(x^2)+eps)` cast to input dtype, then times weight.
  The depth/head norms (`Lfm3OmniRMSNorm`) multiply by weight in fp32 and cast once.
- Attention: q,k per-head RMSNorm (`q_norm`/`k_norm`, size 128) before RoPE; v unnormed;
  half-split rotate_half; full layers rope_theta 1e6 with partial_rotary_factor 0.5
  (pairs `j < floor(0.5*128)/2 = 32` rotate, rest freq 0; denominator is full head_dim);
  SWA layers theta 1e4, full rotary. Head-wise sigmoid gate: `g = sigmoid(gate_proj h)`
  (`gate_proj` [16, 2048]) multiplies each head output before `o_proj`. No biases.
- Short conv: `[B, C, V] = split3(in_proj u)`; `g = B*V`; causal depthwise conv k=7 on g
  (weight index K-1 = current input), no activation; `out_proj(C*g)`. Decode state =
  last 6 values of g per layer.

## Tensor-name corrections (checked against the real file)

- Backbone/depthformer attention: `self_attn.{q,k,v,o}_proj`, `q_norm`, `k_norm`, `gate_proj`.
- **Audio encoder and vision tower use the LFM2-style names**: `self_attn.out_proj`,
  `q_layernorm`/`k_layernorm`, and **no** `gate_proj`, **no** post norms.
- Vision conv layers: `conv.{in_proj,out_proj,spatial_conv}` (not `conv.conv`).
- Audio encoder conv layers: `conv.{in_proj,conv,out_proj}`, conv weight [768,1,3].
- Downsampler: `conv_in`, `conv_mid`, `lin_mid`, `conv_end`, `lin_end` (all C=256, 1x1 for `lin_*`),
  `lin_out` [768, 4096, 1] (conv1d k=1) with bias.
- Depthformer: `depth_decoder.{depth_linear [12288,2048]+bias, mask_embedding [1024],
  depth_embeddings.{0..11}.{embedding [2017,1024], embedding_norm [1024]}, model.*}`.
- Vision patchifier: `vision_tower.patchifier.weight` [1024, 1536] (1536 = 3*2*16*16).

## Audio input

16 kHz mono; n_fft 400 (periodic Hann, win 400), hop 160, `center=False`, power spectrum,
128 slaney mel (0-8000 Hz, slaney norm), `log10` clamped at -12.0, then `(x+4)/4`.
Frames `F = 1 + (pad_len-400)/160`, `pad_len = n + ((-(n-400)) mod 160)`. LLM tokens per clip
= `ceil(F/8)` (12.5/s). Chat-template wrapping: `<|vision_start|><|audio|>*N<|vision_end|>`.

Downsampler: Conv2d(1->C,k3,s2,p1)+SiLU; (depthwise k3 s2 p1 + pointwise 1x1)+SiLU twice;
flatten channel-major (`c*16+m`); Conv1d(16C->768, k1, bias). Padded frames zeroed before each conv.

## Vision input

Patch 16, temporal patch 2, 2x2 merge => one token per 32x32 px. Image tokens
`t*h*w/4`. Video: 2 fps, 4..384 frames, max 768 video tokens; per frame-pair group
`"<{t:.1f} seconds>" <|vision_start|> <|video|>*(h*w/4) <|vision_end|>`.
Axial 2D RoPE: `S = hd/2`, `inv_freq_j = theta^(-2j/S)`, `j < S/2`; height and width
freqs concatenated then duplicated to head_dim. Conv layer: `out_proj(C * dwconv3x3(B*V))`
on each frame's HxW grid (tokens must be un-merged from 2x2 block order to raster and back).
UNVERIFIED: pixel flatten order inside a merge block (image processor not read),
resize rules (`shortest_edge 65536 / longest_edge 2097152` keys).

## Audio output

Per frame: `h` = backbone hidden (post `embedding_norm`) at the position before the frame.
`s = depth_linear(h).reshape(12, 1024)`; `z_k = s_k + (mask_emb if masked else Emb_k[c_k])`;
3-layer bidirectional trunk; `logits_k = RMSNorm_k(u_k) @ Emb_k^T` (tied). MaskGIT: random
permutation of the 12 codebooks split by `maskgit_schedule` [4,4,4]; one depth forward per
pass, all codebooks in a pass sampled from the same logits. Recommended sampling:
audio temperature 0.4, repetition penalty 1.2 over a 64-frame window. EOS frame = all
codes 2016. Feedback: `x = sum_k codebook_embedding[c_k + k*2017]`.

Interleaved mode (`interleaved_n_text=6`, `interleaved_n_audio=12`): UNVERIFIED state
machine (only a summary of the generate loop was read): slots countdown toggles text/audio,
EOS frame returns to text. The tail of `modeling_lfm3_omni.py` (last ~18 KB) must be read.

## LiquidCodec decode (needed for speech output)

Codes (12, N) -> per-dim digit `(idx // basis_d) % L_d`, `v = (digit - L//2)/(L//2)` ->
Linear 48->256 -> Linear 256->512 -> nearest x6 upsample -> decoder LFM (sliding window 30)
-> Linear 512->1282 (641 log-mag + 641 angle) -> irfft 1280 * Hann, overlap-add hop 320,
divide by sum of Hann^2, trim 480/side. 1920 samples per code frame.
Encoder side is not needed for generation (only for voice-conditioning, out of scope).

## Reference gaps to close before coding

1. Last ~18 KB of `modeling_lfm3_omni.py` (generate loop, interleave state machine, EOS rule).
2. `image_processing_lfm3_vl.py`, `video_processing_lfm3_vl.py` (flatten order, resize).
3. `configuration_*.py` (exact `downsample_factor` use, audio-encoder `sliding_window` semantics).
4. Run the HF reference once on the box (CPU) to dump golden activations per stage.

## Suggested milestones

1. `lfm3_omni` config + safetensors->pack (BF16->FP16), text-only backbone, golden logits parity.
2. Server: chat template (ChatML + empty `<think></think>`), text generation, prefix cache with conv state.
3. Vision (image, then video). 4. Audio in. 5. Depthformer + codec + audio-out streaming.

---

# PR proposal: LFM3-Omni-2B in hix2 (design, 2026-12-05)

## Principle: one block, five stacks (no duplication)

LFM3 reuses a single block type everywhere. The backbone, audio encoder, depthformer,
vision tower and codec decoder differ only in parameters, so hix2 gets **one**
`lfm_block` implementation (HIP kernels + Zig descriptor) driven by a `LfmStackSpec`:

| Stack | layers (conv / attn) | conv k | attn mask | gate_proj | sandwich norm | q/k norm name |
|---|---|---|---|---|---|---|
| backbone | 13 / 11 (6 full, 5 SWA 256) | 7 | causal / SWA | yes | yes | `q_norm` |
| audio encoder | 10 / 7 | 3 | causal, window 32 | no | no | `q_layernorm` |
| depthformer | 0 / 3 | - | bidirectional (12 pos) | yes | no | `q_norm` |
| codec decoder | 5 / 3 | 7 | causal, window 30 | yes | yes | `q_norm` |
| vision tower | 8 (2D conv) / 6 | 3x3 | bidirectional per frame, axial RoPE | no | no | `q_layernorm` |

Kernels written once and shared: gated short-conv (prefill = causal depthwise over a
chunk, decode = ring state), RMSNorm (fp32), SwiGLU MLP, head-wise gated GQA attention
(mask mode = causal | window | bidirectional, rotary = partial | full | axial), and the
existing `v_dot2_f32_f16` GEMM/GEMV. Existing hix2 pieces reused as-is: `KvConvPager`
(conv ring + paged KV), radix prefix tree, continuous batching, sampling, the HTTP/SSE
server, `vision_host` patch/RGB-to-cells kernels, `VcnVisionPool`. Not copied from
`qwen4/runner.zig` (2.7k lines): the new `src/model/lfm3/` holds a thin runner that
only wires stacks to the shared scheduler and pager.

## Hardware mapping (honest)

| Unit | Use in this PR | Status |
|---|---|---|
| VALU `v_dot2_f32_f16` | all GEMV/GEMM, attention, conv1d, depthformer | per `AGENTS.md` invariants (fp32 accumulate) |
| LDS / DPP / SALU | tiles, softmax, scalar hoisting of norm eps/scales | as existing kernels |
| Buffer SRD OOB clamp | conv-ring and window-attention bounds | as existing kernels |
| Infinity Cache (128 MiB) | backbone weights are ~1.7 GB in FP16, do not fit; pin the ~12 MB of conv/state/depthformer hot set and the depthformer (3 passes per audio frame re-read the same weights, ~90 MB FP16, fits) with `slc=0` | new, measurable |
| MEC queues | Q0 backbone, Q1 vision/audio encoders + codec decode (speech output must not stall text decode), Q2 depthformer | reuse the existing queue split |
| VCN 3.0 JPEG | image input (already implemented) | reuse |
| VCN 3.0 video | video input needs H.264/HEVC/AV1 decode. **hix2 only implements JPEG/MJPEG** (`hal/vcn.zig` has only JPEG registers; `ARCHITECTURE.md` claims more). Real video decode is a separate large HAL task | proposed as its own stacked PR; until then MJPEG frames only |
| Ray accelerators | **not used.** `ARCHITECTURE.md` already records them as unusable for FP16/int dot products, and nothing in this model (conv, attention, FSQ, STFT) is a BVH/ray-box test. Forcing it would add risk for no gain | decision for the user |
| SDMA | banned by the project (hangs on par1-cs25) | not used |

## Stacked PR plan (each independently reviewable, each gated by golden parity + AGENTS.md checklist)

1. **Foundation + text** : `ModelArch.lfm3_omni`, config parser (nested
   `text_config`/`audio_encoder_config`/`depth_config`/`vision_config`), `pack_lfm3.zig`
   (safetensors BF16 -> FP16 pack, names in this doc), shared `lfm_block` kernels,
   text-only backbone with conv state in `KvConvPager`, chat template, `--test-lfm3`
   golden-logit test, server wiring, prefix cache with conv state.
2. **Vision** : tower on `lfm_block` (2D conv + axial RoPE), 2x2 merge projector,
   image path via existing VCN JPEG + `nv12_to_cells`, video as timestamped frame groups.
3. **Audio in** : mel front-end kernel (STFT as GEMM on the dot2 path), downsampler,
   17-layer encoder with streaming (causal, window 32) so prefill overlaps the user speaking,
   projector.
4. **Speech out** : depthformer + MaskGIT (3 passes), 12-codebook feedback embedding,
   interleave state machine, LiquidCodec decoder (streaming iSTFT), PCM/WAV in the API.
5. **Video decode on VCN** (optional, separate): H.264/HEVC via VCN decode queue.

## Prerequisites before PR 1 can start

- Zig is not installed on this Mac; builds and tests run on par1-cs25 (Zig 0.17.1), so
  the loop is local edit -> rsync -> build/test on the box. GPU runs only on HIP 2-5,
  or HIP 1 for single-card microbenchmarks.
- A Draft PR is opened as soon as GPU qualification starts (`AGENTS.md` rule).
- Golden activations from the HF reference (CPU on the box) per stage.
- Read the remaining reference files listed above (generate loop, image/video processor).
