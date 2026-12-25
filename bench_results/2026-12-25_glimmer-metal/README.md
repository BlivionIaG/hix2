# Muse-Glimmer-1.5 on hix2-kir-metal

## Result

`hix2 test glimmer --gpus 0` on Apple M4 Pro (Metal 4, WMMA auto):

- **52 PASS, 0 FAIL**
- `metal_mode_complete`
- Covers FQ4 embed/quant/GEMV/GEMM (row-major and ktile32), fused RMSNorm/SwiGLU quant, FP16/INT8 paged attention, split-K combine, and MQA/GQA tile variants.

## Implementation

- `kernels/metal/quant/fq4_metal.metal` — FQ4 embed, A8 quant, GEMV, GEMM, multi4, WMMA-compatible names.
- `kernels/metal/glimmer/glimmer_ops.metal` — Glimmer RMSNorm/post-add, QK prep, paged attention, SwiGLU, logit softcap, embedding, fused quantizers, pack-aux.
- `build.zig` — installs `fq4_quant.metallib` and `glimmer_ops.metallib`.
- `abi/glimmer/hix2_glimmer_abi.h` — Metal-safe `<stdint.h>` guard.

## Caveat

The kernel/runtime path is verified; the 30B INT4 checkpoint is not staged locally yet. The local
`/Users/kletorch/models/Muse-Glimmer-1.5-30B-INT4` is a partial copy from `par1-cs25` (link is
~1-3 MB/s, 15 GiB total). No model-level Glimmer text output is claimed in this receipt.
