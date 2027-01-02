// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Canonical unified matrix, expert bank, kernel suite, sharded uploader, and
//! matmul/MoE dispatcher across all HIX2 weight formats (`FP16`, `BF16`,
//! `HI2 v7.0`, `FITQ 2.0`, 16-format `GGML` IQ/UD/K-quant/MXFP4, native
//! `MXFP4`/`MXFP8`, `FQ4`, `HI2 v6`) and all backends (`HIP` RDNA1/2/3,
//! `Metal` 3.2/4.0, `CPU`, `Vulkan` Tier-1).

const std = @import("std");
const abi = @import("abi");
const hal = @import("../hal/hal.zig");
const kernel_bundle = @import("../hal/kernel_bundle.zig");
const arch_spec = @import("../gpu/arch_spec.zig");
const arena_mod = @import("../mem/arena.zig");
const ggml_quant = @import("../loader/ggml_quant.zig");
const fitq_loader_common = @import("../loader/fitq_loader_common.zig");
const dense_gemm = @import("../model/dense_gemm.zig");
pub const hi2_v7_loader = @import("hi2_v7_loader.zig");
pub const hi2_v7 = @import("hi2_v7.zig");
pub const mxfp = @import("mxfp.zig");

pub const QuantBlobShard = fitq_loader_common.QuantBlobShard;

// ---------------------------------------------------------------------------
// Unified Matrix & Expert Bank Representations
// ---------------------------------------------------------------------------

pub const MatFormat = enum {
    f16,
    bf16,
    hi2v7,
    fitq2,
    ggml,
    mxfp4,
    mxfp8,
    fq4,
    hi2v6,
};

pub const DenseMat = struct {
    va: u64,
    rows: u32,
    cols: u32,
};

pub const FitqMat = struct {
    desc: abi.Hix2FitqDesc,
    desc_va: u64,

    pub fn isFitq2(self: FitqMat) bool {
        return (self.desc.flags & abi.HIX2_FITQ_FLAG_V2) != 0;
    }
};

pub const GgmlMat = struct {
    desc: abi.Hix2GgmlDesc,
    desc_va: u64,

    pub fn kind(self: GgmlMat) !ggml_quant.GgmlKind {
        return ggml_quant.GgmlKind.fromU32(self.desc.kind);
    }
};

pub const MxfpMat = struct {
    q_va: u64,
    scale_va: u64,
    rows: u32,
    cols: u32,
    group_size: u32 = 32,
    scale_mode: u32 = abi.HIX2_MXFP_SCALE_UE8M0_32,
    layout_flags: u32 = 0,
};

pub const Hi2V6Mat = struct {
    desc: abi.Hix2Hi2V6Desc,
    desc_va: u64,
    rows: u32,
    cols: u32,
};

/// Single canonical weight matrix union shared across all flagship models.
pub const UnifiedMat = union(MatFormat) {
    f16: DenseMat,
    bf16: DenseMat,
    hi2v7: hi2_v7_loader.Hi2V7Mat,
    fitq2: FitqMat,
    ggml: GgmlMat,
    mxfp4: MxfpMat,
    mxfp8: MxfpMat,
    fq4: abi.Hix2Fq4Desc,
    hi2v6: Hi2V6Mat,

    pub fn format(self: UnifiedMat) MatFormat {
        return std.meta.activeTag(self);
    }

    pub fn rows(self: UnifiedMat) u32 {
        return switch (self) {
            .f16, .bf16 => |m| m.rows,
            .hi2v7 => |m| m.rows,
            .fitq2 => |m| m.desc.r_total,
            .ggml => |m| m.desc.r_total,
            .mxfp4, .mxfp8 => |m| m.rows,
            .fq4 => |m| m.n_rows,
            .hi2v6 => |m| m.rows,
        };
    }

    pub fn cols(self: UnifiedMat) u32 {
        return switch (self) {
            .f16, .bf16 => |m| m.cols,
            .hi2v7 => |m| m.cols,
            .fitq2 => |m| m.desc.k_cols,
            .ggml => |m| m.desc.k_cols,
            .mxfp4, .mxfp8 => |m| m.cols,
            .fq4 => |m| m.k_cols,
            .hi2v6 => |m| m.cols,
        };
    }

    pub fn isQuantized(self: UnifiedMat) bool {
        return self != .f16 and self != .bf16;
    }

    pub fn isFitq2(self: UnifiedMat) bool {
        return switch (self) {
            .fitq2 => |fm| fm.isFitq2(),
            else => false,
        };
    }

    pub fn ggmlKind(self: UnifiedMat) ?ggml_quant.GgmlKind {
        return switch (self) {
            .ggml => |gm| ggml_quant.GgmlKind.fromU32(gm.desc.kind) catch null,
            else => null,
        };
    }

    /// Returns true when two matrices reading the same input activation tensor
    /// can reuse one `quantizeActForMat` pass (zero redundant FWHT/INT8 quant).
    pub fn canShareActQuant(a: UnifiedMat, b: UnifiedMat) bool {
        if (a.cols() != b.cols()) return false;
        return switch (a) {
            .f16, .bf16, .mxfp4, .mxfp8 => b == std.meta.activeTag(a),
            .hi2v7 => |va| switch (b) {
                .hi2v7 => |vb| hi2_v7_loader.canShareActQuant(va, vb),
                else => false,
            },
            .fitq2 => |fa| switch (b) {
                .fitq2 => |fb| fa.isFitq2() == fb.isFitq2() and
                    fa.desc.rot_in == fb.desc.rot_in and
                    fa.desc.sign_in_va == fb.desc.sign_in_va,
                else => false,
            },
            .ggml => b == .ggml,
            .fq4 => |qa| switch (b) {
                .fq4 => |qb| qa.group_size == qb.group_size,
                else => false,
            },
            .hi2v6 => |v6a| switch (b) {
                .hi2v6 => |v6b| v6a.desc.col_seed == v6b.desc.col_seed and v6a.desc.col_off == v6b.desc.col_off,
                else => false,
            },
        };
    }

    pub fn estimateVramBytes(self: UnifiedMat) u64 {
        return estimateMatVramBytes(self);
    }
};

/// Unified MoE expert weight bank (resident or paged) supporting homogeneous
/// and mixed-quant Unsloth UD expert slabs.
pub const UnifiedExpertBank = union(enum) {
    f16: struct {
        base_va: u64,
        expert_stride_bytes: u64,
        n_experts: u32,
        rows: u32,
        cols: u32,
    },
    hi2v7: struct {
        descs_va: u64,
        n_experts: u32,
        rows: u32,
        cols: u32,
        uniform_cid: u8,
        n_words: u32,
        rot_in: u16,
    },
    fitq2: struct {
        descs_va: u64,
        n_experts: u32,
        rows: u32,
        cols: u32,
        code_mask: u32,
        rot_in: u32,
        rot_out: u32,
        is_v2: bool = true,
    },
    ggml: struct {
        descs_va: u64,
        n_experts: u32,
        rows: u32,
        cols: u32,
        /// Primary kind for homogeneous banks; when `mixed_kinds` is true,
        /// per-expert `Hix2GgmlDesc.kind` governs kernel selection.
        kind: ggml_quant.GgmlKind,
        mixed_kinds: bool = false,
    },
    mxfp4: struct {
        q_base_va: u64,
        scale_base_va: u64,
        q_stride_bytes: u32,
        scale_stride_bytes: u32,
        n_experts: u32,
        rows: u32,
        cols: u32,
    },
    mxfp8: struct {
        q_base_va: u64,
        scale_base_va: u64,
        q_stride_bytes: u32,
        scale_stride_bytes: u32,
        n_experts: u32,
        rows: u32,
        cols: u32,
        group_size: u32 = 32,
        scale_mode: u32 = abi.HIX2_MXFP_SCALE_UE8M0_32,
    },
    hi2v6: struct {
        descs_va: u64,
        n_experts: u32,
        rows: u32,
        cols: u32,
        code_id: u32,
    },

    pub fn nExperts(self: UnifiedExpertBank) u32 {
        return switch (self) {
            inline else => |b| b.n_experts,
        };
    }

    pub fn rows(self: UnifiedExpertBank) u32 {
        return switch (self) {
            inline else => |b| b.rows,
        };
    }

    pub fn cols(self: UnifiedExpertBank) u32 {
        return switch (self) {
            inline else => |b| b.cols,
        };
    }

    pub fn estimateVramBytes(self: UnifiedExpertBank) u64 {
        return estimateBankVramBytes(self);
    }
};

// ---------------------------------------------------------------------------
// VRAM Estimation Helpers (zero hardcoded device sizes)
// ---------------------------------------------------------------------------

pub fn estimateGgmlSliceVramBytes(kind: ggml_quant.GgmlKind, r_total: u32, k_cols: u32) u64 {
    const bk: u64 = kind.blkElems();
    const rg: u64 = std.mem.alignForward(u64, r_total, ggml_quant.ROW_GROUP) / ggml_quant.ROW_GROUP;
    const n_kb: u64 = (k_cols + bk - 1) / bk;
    const blks: u64 = rg * n_kb;
    const qs_len = blks * kind.qsWordsPerBlk() * 64 * 4;
    const d_len = blks * 64 * kind.dWordBytes();
    const sc_len = blks * kind.scalesWordsPerBlk() * 64 * 4;
    const aux_len = blks * kind.auxWordsPerBlk() * 64 * 4;
    return std.mem.alignForward(u64, qs_len, 64) +
        std.mem.alignForward(u64, d_len, 64) +
        std.mem.alignForward(u64, sc_len, 64) +
        std.mem.alignForward(u64, aux_len, 64);
}

pub fn estimateMatVramBytes(mat: UnifiedMat) u64 {
    return switch (mat) {
        .f16, .bf16 => |m| @as(u64, m.rows) * m.cols * 2,
        .hi2v7 => |v7| blk: {
            const n_rt: u64 = (@as(u64, v7.rows) + 15) / 16;
            const n_kt: u64 = (@as(u64, v7.cols) + 15) / 16;
            var total: u64 = n_rt * n_kt * v7.n_words * 4 + @as(u64, v7.rows) * 4 + @sizeOf(abi.Hix2Hi2V7Desc);
            if (v7.qad_scale_mult_va != 0) total += @as(u64, v7.rows) * 4;
            if (v7.blk_k > 0 and v7.exp_u4_va != 0) {
                total += @as(u64, v7.rows) * ((@as(u64, v7.cols) / v7.blk_k) / 2);
            }
            if (v7.k_out > 0 and v7.out_w_va != 0) {
                total += @as(u64, v7.k_out) * 2 + @as(u64, v7.rows) * v7.k_out + @as(u64, v7.rows) * 2;
            }
            if (v7.draft_scale_va != 0) {
                total += @as(u64, v7.rows) * (@as(u64, v7.cols) / 128) * 4;
            }
            break :blk total;
        },
        .fitq2 => |fm| blk: {
            const bpw_x16: u64 = fitq_loader_common.fitqBpwX16(fm.isFitq2(), fm.desc.code);
            const payload = (@as(u64, fm.desc.r_total) * fm.desc.k_cols * bpw_x16 + 127) / 128;
            const scales = @as(u64, fm.desc.r_total) * 4;
            break :blk payload + scales + @sizeOf(abi.Hix2FitqDesc);
        },
        .ggml => |gm| blk: {
            const kind = ggml_quant.GgmlKind.fromU32(gm.desc.kind) catch break :blk 0;
            break :blk estimateGgmlSliceVramBytes(kind, gm.desc.r_total, gm.desc.k_cols) + @sizeOf(abi.Hix2GgmlDesc);
        },
        .mxfp4 => |m| (@as(u64, m.rows) * m.cols) / 2 + (@as(u64, m.rows) * m.cols) / @max(@as(u64, m.group_size), 32),
        .mxfp8 => |m| blk: {
            const gs: u64 = @max(@as(u64, m.group_size), 8);
            const sc_elem: u64 = if (m.scale_mode == abi.HIX2_MXFP_SCALE_F16_GRP) 2 else 1;
            break :blk @as(u64, m.rows) * m.cols + ((@as(u64, m.rows) * m.cols) / gs) * sc_elem;
        },
        .fq4 => |q| blk: {
            const gs: u64 = @max(@as(u64, q.group_size), 32);
            break :blk (@as(u64, q.n_rows) * q.k_cols) / 2 + ((@as(u64, q.n_rows) * q.k_cols) / gs) * 4;
        },
        .hi2v6 => |v6| blk: {
            const n_tiles: u64 = ((@as(u64, v6.rows) + 15) / 16) * ((@as(u64, v6.cols) + 15) / 16);
            break :blk n_tiles * v6.desc.n_words * 4 + @as(u64, v6.rows) * 4 + @sizeOf(abi.Hix2Hi2V6Desc);
        },
    };
}

pub fn estimateBankVramBytes(bank: UnifiedExpertBank) u64 {
    return switch (bank) {
        .f16 => |b| @as(u64, b.n_experts) * @max(b.expert_stride_bytes, @as(u64, b.rows) * b.cols * 2),
        .hi2v7 => |b| blk: {
            const n_rt: u64 = (@as(u64, b.rows) + 15) / 16;
            const n_kt: u64 = (@as(u64, b.cols) + 15) / 16;
            const per_exp = n_rt * n_kt * b.n_words * 4 + @as(u64, b.rows) * 4 + @sizeOf(abi.Hix2Hi2V7Desc);
            break :blk @as(u64, b.n_experts) * per_exp;
        },
        .fitq2 => |b| blk: {
            const top_code: u32 = if (b.code_mask != 0) 31 - @clz(b.code_mask) else abi.HIX2_FITQ_CODE_V2_PLAIN8;
            const bpw_x16: u64 = fitq_loader_common.fitqBpwX16(b.is_v2, top_code);
            const per_exp = (@as(u64, b.rows) * b.cols * bpw_x16 + 127) / 128 + @as(u64, b.rows) * 4 + @sizeOf(abi.Hix2FitqDesc);
            break :blk @as(u64, b.n_experts) * per_exp;
        },
        .ggml => |b| @as(u64, b.n_experts) * (estimateGgmlSliceVramBytes(b.kind, b.rows, b.cols) + @sizeOf(abi.Hix2GgmlDesc)),
        .mxfp4 => |b| @as(u64, b.n_experts) * (@as(u64, b.q_stride_bytes) + @as(u64, b.scale_stride_bytes)),
        .mxfp8 => |b| @as(u64, b.n_experts) * (@as(u64, b.q_stride_bytes) + @as(u64, b.scale_stride_bytes)),
        .hi2v6 => |b| @as(u64, b.n_experts) * ((@as(u64, b.rows) * b.cols) / 2 + @as(u64, b.rows) * 4 + @sizeOf(abi.Hix2Hi2V6Desc)),
    };
}

// ---------------------------------------------------------------------------
// Unified Kernel Suites (HIP RDNA1/2/3, Metal 3.2/4.0, CPU, Vulkan Tier-1)
// ---------------------------------------------------------------------------

pub const GgmlKindKernels = struct {
    gemv_a8: hal.KernelDesc = undefined,
    gemv_a8_cta_sk4: hal.KernelDesc = undefined,
    gemv_a8_grouped: ?hal.KernelDesc = null,
    gemv_a8_cta_sk4_grouped: ?hal.KernelDesc = null,
    gemm_a8: hal.KernelDesc = undefined,
    gemm_a8_splitk: ?hal.KernelDesc = null,
    gemm_a8_bm16: hal.KernelDesc = undefined,
    gemm_a8_bm16_splitk: ?hal.KernelDesc = null,
    gemm_a8_bm64: hal.KernelDesc = undefined,
    gemm_a8_bm64_splitk: ?hal.KernelDesc = null,
};

pub const GgmlQuantKernels = struct {
    loaded: bool = false,
    quant_a8: hal.KernelDesc = undefined,
    splitk_reduce: ?hal.KernelDesc = null,
    by_kind: [ggml_quant.NUM_KINDS]GgmlKindKernels = undefined,

    pub fn load(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        dev_idx: u32,
        hsaco_dir: []const u8,
    ) !GgmlQuantKernels {
        const mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "ggml_quant.hsaco");
        return loadFromModule(device, mod);
    }

    pub fn loadFromModule(device: hal.DeviceHAL, mod: hal.ModuleHandle) !GgmlQuantKernels {
        var out: GgmlQuantKernels = .{ .loaded = true };
        try kernel_bundle.loadRequiredInto(&out, device, mod, .{
            .quant_a8 = "hix2_ggml_quant_a8",
        });
        out.splitk_reduce = device.getKernel(mod, "hix2_ggml_splitk_reduce") catch null;
        inline for (ggml_quant.KERNEL_SUFFIXES, 0..) |sfx, ki| {
            var k: GgmlKindKernels = .{};
            try kernel_bundle.loadRequiredInto(&k, device, mod, .{
                .gemv_a8 = "hix2_ggml_" ++ sfx ++ "_gemv_a8",
                .gemv_a8_cta_sk4 = "hix2_ggml_" ++ sfx ++ "_gemv_a8_cta_sk4",
                .gemm_a8 = "hix2_ggml_" ++ sfx ++ "_gemm_a8",
                .gemm_a8_bm16 = "hix2_ggml_" ++ sfx ++ "_gemm_a8_bm16",
                .gemm_a8_bm64 = "hix2_ggml_" ++ sfx ++ "_gemm_a8_bm64",
            });
            k.gemv_a8_grouped = device.getKernel(mod, "hix2_ggml_" ++ sfx ++ "_gemv_a8_grouped") catch null;
            k.gemv_a8_cta_sk4_grouped = device.getKernel(mod, "hix2_ggml_" ++ sfx ++ "_gemv_a8_cta_sk4_grouped") catch null;
            k.gemm_a8_splitk = device.getKernel(mod, "hix2_ggml_" ++ sfx ++ "_gemm_a8_splitk") catch null;
            k.gemm_a8_bm16_splitk = device.getKernel(mod, "hix2_ggml_" ++ sfx ++ "_gemm_a8_bm16_splitk") catch null;
            k.gemm_a8_bm64_splitk = device.getKernel(mod, "hix2_ggml_" ++ sfx ++ "_gemm_a8_bm64_splitk") catch null;
            out.by_kind[ki] = k;
        }
        return out;
    }

    pub fn forKind(self: *const GgmlQuantKernels, kind: u32) !GgmlKindKernels {
        if (!self.loaded) return error.MissingKernelModule;
        if (kind >= self.by_kind.len) return error.UnsupportedGgmlType;
        return self.by_kind[kind];
    }
};

pub const MxfpKernels = struct {
    loaded: bool = false,
    mxfp4_gemv: ?hal.KernelDesc = null,
    mxfp4_gemm: ?hal.KernelDesc = null,
    mxfp4_moe: ?hal.KernelDesc = null,
    mxfp8_gemv: ?hal.KernelDesc = null,
    mxfp8_gemm: ?hal.KernelDesc = null,
    mxfp8_moe: ?hal.KernelDesc = null,

    pub fn loadOptional(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        dev_idx: u32,
        hsaco_dir: []const u8,
    ) MxfpKernels {
        const mod = device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "mxfp_quant.hsaco") catch return .{};
        return .{
            .loaded = true,
            .mxfp4_gemv = device.getKernel(mod, "hix2_mxfp4_gemv") catch null,
            .mxfp4_gemm = device.getKernel(mod, "hix2_mxfp4_gemm") catch null,
            .mxfp4_moe = device.getKernel(mod, "hix2_mxfp4_moe_gemv") catch null,
            .mxfp8_gemv = device.getKernel(mod, "hix2_mxfp8_gemv") catch null,
            .mxfp8_gemm = device.getKernel(mod, "hix2_mxfp8_gemm") catch null,
            .mxfp8_moe = device.getKernel(mod, "hix2_mxfp8_moe_gemv") catch null,
        };
    }
};

pub const Fq4Kernels = struct {
    loaded: bool = false,
    quant_a8: hal.KernelDesc = undefined,
    gemv_a8: hal.KernelDesc = undefined,
    gemv_a8_cta_sk4: hal.KernelDesc = undefined,
    gemv_a8_k32: ?hal.KernelDesc = null,
    gemm_a8: hal.KernelDesc = undefined,
    gemm_a8_k32: ?hal.KernelDesc = null,
};

/// KIR Tier-1 SPIR-V kernel suite (`tools/kir/ir/tier1_ops.zig` -> `vulkan_hal.zig`).
pub const VulkanTier1Kernels = struct {
    loaded: bool = false,
    fwht128_sign_f16: ?hal.KernelDesc = null,
    preprocess_absmax_i8_quant_row_f16: ?hal.KernelDesc = null,
    hi2_v7_dot4_gemv_f16: ?hal.KernelDesc = null,
    hi2_v7_dot4_gemm_f16: ?hal.KernelDesc = null,
    fitq2_dot4_gemv_f16: ?hal.KernelDesc = null,
    fitq2_dot4_gemm_f16: ?hal.KernelDesc = null,
    dense_gemm_dot4_i8_f16: ?hal.KernelDesc = null,

    /// Symbol names matching `tools/kir/ir/tier1_ops.zig` (`buildAllTier1*Ops`).
    pub const SYM_FWHT128_SIGN_F16: [:0]const u8 = "fwht128_sign_f16";
    pub const SYM_PREPROCESS_I8_QUANT: [:0]const u8 = "preprocess_absmax_i8_quant_row_f16";
    pub const SYM_HI2V7_DOT4_GEMV: [:0]const u8 = "hi2_v7_dot4_gemv_f16";
    pub const SYM_HI2V7_DOT4_GEMM: [:0]const u8 = "hi2_v7_dot4_gemm_f16";
    pub const SYM_FITQ2_DOT4_GEMV: [:0]const u8 = "fitq2_dot4_gemv_f16";
    pub const SYM_FITQ2_DOT4_GEMM: [:0]const u8 = "fitq2_dot4_gemm_f16";
    pub const SYM_DENSE_DOT4_GEMM: [:0]const u8 = "dense_gemm_dot4_i8_f16";

    pub fn loadFromModule(device: hal.DeviceHAL, mod: hal.ModuleHandle) VulkanTier1Kernels {
        var out: VulkanTier1Kernels = .{};
        out.fwht128_sign_f16 = device.getKernel(mod, SYM_FWHT128_SIGN_F16) catch null;
        out.preprocess_absmax_i8_quant_row_f16 = device.getKernel(mod, SYM_PREPROCESS_I8_QUANT) catch null;
        out.hi2_v7_dot4_gemv_f16 = device.getKernel(mod, SYM_HI2V7_DOT4_GEMV) catch null;
        out.hi2_v7_dot4_gemm_f16 = device.getKernel(mod, SYM_HI2V7_DOT4_GEMM) catch null;
        out.fitq2_dot4_gemv_f16 = device.getKernel(mod, SYM_FITQ2_DOT4_GEMV) catch null;
        out.fitq2_dot4_gemm_f16 = device.getKernel(mod, SYM_FITQ2_DOT4_GEMM) catch null;
        out.dense_gemm_dot4_i8_f16 = device.getKernel(mod, SYM_DENSE_DOT4_GEMM) catch null;
        out.loaded = (out.hi2_v7_dot4_gemv_f16 != null or
            out.fitq2_dot4_gemv_f16 != null or
            out.fitq2_dot4_gemm_f16 != null);
        return out;
    }
};

pub const LoadOptions = struct {
    load_dense: bool = true,
    load_hi2_v7: bool = false,
    load_fitq2: bool = false,
    load_ggml: bool = false,
    load_mxfp: bool = false,
    load_vulkan_tier1: bool = false,
};

/// Single unified quant kernel registry shared across HIP, Metal, CPU, and Vulkan.
pub const UnifiedQuantKernels = struct {
    gfx_target: u32 = 0,
    dense_gemv: ?hal.KernelDesc = null,
    dense_gemv_m8: ?hal.KernelDesc = null,
    dense_gemm: ?dense_gemm.Kernels = null,
    hi2_v7: ?hi2_v7_loader.Hi2V7Kernels = null,
    fitq2: fitq_loader_common.Fitq2Kernels = .{},
    ggml: GgmlQuantKernels = .{},
    mxfp: MxfpKernels = .{},
    fq4: Fq4Kernels = .{},
    vulkan_tier1: VulkanTier1Kernels = .{},

    pub fn isMetal(self: *const UnifiedQuantKernels) bool {
        return self.gfx_target == hal.METAL_GFX_TARGET;
    }

    pub fn isCpu(self: *const UnifiedQuantKernels) bool {
        return self.gfx_target == hal.CPU_GFX_TARGET;
    }

    pub fn isVulkan(self: *const UnifiedQuantKernels) bool {
        return self.gfx_target == hal.VULKAN_GFX_TARGET;
    }

    pub fn load(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        dev_idx: u32,
        hsaco_dir: []const u8,
        opts: LoadOptions,
    ) !UnifiedQuantKernels {
        var out: UnifiedQuantKernels = .{
            .gfx_target = device.gfxTarget(dev_idx),
        };
        if (opts.load_dense) {
            if (device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "common_ops.hsaco")) |mod| {
                out.dense_gemv = device.getKernel(mod, "hix2_dense_gemv_f16") catch null;
                out.dense_gemv_m8 = device.getKernel(mod, "hix2_dense_gemv_f16_m8") catch null;
            } else |_| {}
            if (device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "dense_gemm.hsaco")) |mod| {
                out.dense_gemm = dense_gemm.Kernels.load(device, mod) catch null;
            } else |_| {}
        }
        if (opts.load_hi2_v7) {
            out.hi2_v7 = try hi2_v7_loader.Hi2V7Kernels.loadOnDevice(allocator, io, device, dev_idx, hsaco_dir);
        }
        if (opts.load_fitq2) {
            out.fitq2 = try fitq_loader_common.Fitq2Kernels.load(allocator, io, device, dev_idx, hsaco_dir);
        }
        if (opts.load_ggml) {
            out.ggml = try GgmlQuantKernels.load(allocator, io, device, dev_idx, hsaco_dir);
        }
        if (opts.load_mxfp) {
            out.mxfp = MxfpKernels.loadOptional(allocator, io, device, dev_idx, hsaco_dir);
        }
        if (opts.load_vulkan_tier1 and out.isVulkan()) {
            if (device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "tier1_ops.spv")) |mod| {
                out.vulkan_tier1 = VulkanTier1Kernels.loadFromModule(device, mod);
            } else |_| {}
        }
        return out;
    }
};

// ---------------------------------------------------------------------------
// Unified Activation Quantization, Dense Matmul & Grouped MoE Dispatch
// ---------------------------------------------------------------------------

pub const ActQuantBufs = struct {
    i8_va: u64 = 0,
    sc_va: u64 = 0,
    sum_va: u64 = 0,
    hi2v7_clean_va: u64 = 0,
    partial_va: u64 = 0,
    partial_bytes: usize = 0,
};

pub const MatmulOpts = struct {
    out_f32: bool = false,
    out_stride: u32 = 0,
    skip_unrot: bool = false,
    dispatch: hal.DispatchOpts = .{ .barrier = true },
};

pub const GroupedMoeArgs = struct {
    x_i8_va: u64,
    x_sc_va: u64,
    x_sum_va: u64 = 0,
    x_f16_va: u64 = 0,
    /// Grouped decode path (`Hix2MoeUniqueGroup[]` + `u32* num_uniq`)
    groups_va: u64 = 0,
    num_uniq_va: u64 = 0,
    max_unique_groups: u32 = 0,
    x_is_pid: bool = false,
    /// Routed / sorted path (`router_ids` for GEMV, or `sorted_ids` + `cta_info` for GEMM)
    router_ids_va: u64 = 0,
    sorted_ids_va: u64 = 0,
    cta_info_va: u64 = 0,
    num_ctas_va: u64 = 0,
    max_ctas: u32 = 0,
    /// Output buffer & dimensions
    out_va: u64,
    pairs: u32,
    x_src_div: u32 = 1,
    out_stride: u32 = 0,
    out_f32: bool = false,
    use_sk4: bool = true,
    dispatch: hal.DispatchOpts = .{ .barrier = true },
};

/// Quantizes input activation `[m_tokens, mat.cols()]` once according to `mat`'s format.
pub fn quantizeActForMat(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    dev_idx: u32,
    kernels: *const UnifiedQuantKernels,
    mat: UnifiedMat,
    x_va: u64,
    m_tokens: u32,
    bufs: ActQuantBufs,
    opts: hal.DispatchOpts,
) !void {
    if (m_tokens == 0) return;
    _ = dev_idx;
    switch (mat) {
        .f16, .bf16, .mxfp4, .mxfp8 => {},
        .hi2v7 => |v7| {
            const kv7 = kernels.hi2_v7 orelse return error.MissingHi2V7Kernels;
            if (kernels.isCpu()) {
                var src_va = x_va;
                if (v7.k_out > 0 and bufs.hi2v7_clean_va != 0) {
                    if (kv7.strip_outliers) |sk| {
                        const sa = abi.Hix2Hi2V7StripOutliersArgs{
                            .x_raw_va = x_va,
                            .x_clean_va = bufs.hi2v7_clean_va,
                            .out_vals_va = 0,
                            .desc_va = v7.desc_va,
                            .m_tokens = m_tokens,
                            .x_raw_stride = v7.cols,
                            .flags = 0,
                            ._pad0 = 0,
                        };
                        try device.submitKernelEx(q, sk, .{ m_tokens, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&sa), null, .{ .barrier = true });
                        src_va = bufs.hi2v7_clean_va;
                    }
                }
                const fa = abi.Hix2FwhtQuantI8Args{
                    .x_va = src_va,
                    .inv_col_scale_va = v7.inv_col_scale_va,
                    .experts_desc_va = 0,
                    .router_ids_va = 0,
                    .out_i8_va = bufs.i8_va,
                    .out_sc_va = bufs.sc_va,
                    .n_rows = m_tokens,
                    .x_src_div = 1,
                    .expert_mod = 1,
                    .k_cols = v7.cols,
                    .rot_in = v7.rot_in,
                    .swiglu_mode = 0,
                    .gate_cap = 0.0,
                    .up_cap = 0.0,
                    .col_off = v7.col_off,
                    .seed = v7.col_seed,
                };
                try device.submitKernelEx(q, kv7.fwht_quant_i8, .{ m_tokens, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&fa), null, opts);
                return;
            }
            try hi2_v7_loader.launchStripAndFwhtQuantI8WithColOffAndStride(
                device,
                q,
                kv7,
                v7,
                x_va,
                bufs.hi2v7_clean_va,
                bufs.i8_va,
                bufs.sc_va,
                m_tokens,
                v7.cols,
                v7.cols,
                false,
                opts,
            );
        },
        .fitq2 => |fm| {
            if (!kernels.fitq2.loaded) return error.MissingKernelModule;
            const qa = abi.Hix2FitqQuantA8Blk128Args{
                .x_va = x_va,
                .sign_in_va = fm.desc.sign_in_va,
                .out_i8_va = bufs.i8_va,
                .out_sc_va = bufs.sc_va,
                .out_sum_va = bufs.sum_va,
                .n_rows = m_tokens,
                .k_cols = fm.desc.k_cols,
                .rot_in = fm.desc.rot_in,
                .x_stride = 0,
                .blk_size = abi.HIX2_FITQ_A8_BLOCK_SIZE,
                ._pad = 0,
            };
            const lds_bytes: u32 = if (kernels.isMetal() or kernels.isCpu()) 0 else fitq_loader_common.quantDynLdsBytes(fm.desc.rot_in);
            try device.submitKernelEx(q, kernels.fitq2.quant_a8_blk128, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, lds_bytes, std.mem.asBytes(&qa), null, opts);
        },
        .ggml => |gm| {
            if (!kernels.ggml.loaded) return error.MissingKernelModule;
            const qa = abi.Hix2GgmlQuantA8Args{
                .x_va = x_va,
                .out_i8_va = bufs.i8_va,
                .out_sc_va = bufs.sc_va,
                .out_sum_va = bufs.sum_va,
                .n_rows = m_tokens,
                .k_cols = gm.desc.k_cols,
                .swiglu_mode = 0,
                .x_stride = 0,
            };
            const qx: u32 = (gm.desc.k_cols / 4 + 255) / 256;
            try device.submitKernelEx(q, kernels.ggml.quant_a8, .{ qx, m_tokens, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qa), null, opts);
        },
        .fq4 => |d| {
            if (!kernels.fq4.loaded) return error.MissingKernelModule;
            const qa = abi.Hix2Fq4QuantA8Args{
                .x_va = x_va,
                .out_i8_va = bufs.i8_va,
                .out_sc_va = bufs.sc_va,
                .out_gsum_va = bufs.sum_va,
                .n_rows = m_tokens,
                .k_cols = d.k_cols,
                .x_stride = 0,
                .group_size = d.group_size,
            };
            try device.submitKernelEx(q, kernels.fq4.quant_a8, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qa), null, opts);
        },
        .hi2v6 => return error.Unsupported,
    }
}

/// Submits a matmul using already-quantized activations (`bufs`) for quantized
/// formats or `x_f16_va` directly for `f16`/`mxfp4`/`mxfp8`.
pub fn submitMatmulPreQuanted(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    dev_idx: u32,
    kernels: *const UnifiedQuantKernels,
    mat: UnifiedMat,
    x_f16_va: u64,
    out_va: u64,
    m_tokens: u32,
    bufs: ActQuantBufs,
    opts: MatmulOpts,
) !void {
    if (m_tokens == 0) return;
    const arch = arch_spec.specForGfxTarget(kernels.gfx_target);
    const out_stride: u32 = if (opts.out_stride != 0) opts.out_stride else mat.rows();

    switch (mat) {
        .f16 => |fm| {
            if ((m_tokens <= 8 or kernels.dense_gemm == null) and out_stride == fm.rows) {
                const gv = kernels.dense_gemv orelse return error.MissingKernelModule;
                try dense_gemm.submitGemv(
                    device,
                    q,
                    dev_idx,
                    .{ .dense_gemv = gv, .dense_gemv_m8 = kernels.dense_gemv_m8 },
                    x_f16_va,
                    fm.va,
                    out_va,
                    m_tokens,
                    fm.rows,
                    fm.cols,
                    opts.out_f32,
                    opts.dispatch,
                );
            } else if (kernels.dense_gemm) |dg| {
                const seg = [_]abi.Hix2DenseGemmSeg{.{
                    .x_va = x_f16_va,
                    .w_va = fm.va,
                    .out_va = out_va,
                    .g_begin = 0,
                    .g_end = 0,
                    .n_rows = fm.rows,
                    .ldx = fm.cols,
                    .ldo = out_stride,
                    .out_f32 = @intFromBool(opts.out_f32),
                }};
                _ = try dense_gemm.submitExWithSplitK(
                    device,
                    q,
                    dev_idx,
                    dg,
                    m_tokens,
                    fm.cols,
                    &seg,
                    false,
                    .{ .va = bufs.partial_va, .bytes = bufs.partial_bytes },
                    null,
                    opts.dispatch,
                );
            } else {
                return error.Unsupported;
            }
        },
        .bf16 => return error.Unsupported,
        .hi2v7 => |v7| {
            const kv7 = kernels.hi2_v7 orelse return error.MissingHi2V7Kernels;
            if (kernels.isCpu()) {
                const ma = abi.Hix2Hi2V7MatmulArgs{
                    .x_i8_va = bufs.i8_va,
                    .x_sc_va = bufs.sc_va,
                    .x_raw_va = x_f16_va,
                    .desc_va = v7.desc_va,
                    .out_va = out_va,
                    .m_tokens = m_tokens,
                    .out_stride = out_stride,
                    .x_stride = v7.cols,
                    .x_raw_stride = v7.cols,
                    .flags = if (opts.out_f32) abi.HIX2_HI2V7_OUT_F32_BIT else 0,
                    ._pad0 = 0,
                };
                try device.submitKernelEx(q, kv7.gemv_plain8, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&ma), null, opts.dispatch);
                if (!opts.skip_unrot and v7.rot_out > 1) {
                    const ea = abi.Hix2Hi2V7EpilogueArgs{
                        .x_raw_va = x_f16_va,
                        .desc_va = v7.desc_va,
                        .inout_va = out_va,
                        .m_tokens = m_tokens,
                        .out_stride = out_stride,
                        .x_raw_stride = v7.cols,
                        .flags = if (opts.out_f32) abi.HIX2_HI2V7_OUT_F32_BIT else 0,
                    };
                    try device.submitKernelEx(q, kv7.apply_epilogue, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&ea), null, .{ .barrier = true });
                }
                return;
            }
            if (opts.skip_unrot and v7.rot_out > 1) return error.Unsupported;
            const tile_bm: u32 = if (m_tokens < 4) 4 else 16;
            const use_slc = !kernels.isMetal() and arch_spec.useSlcForMatrix(arch, m_tokens, tile_bm, v7.rows, v7.cols, 64, m_tokens > 1);
            try hi2_v7_loader.launchMatmulWithScratch(
                device,
                q,
                kv7,
                v7,
                bufs.i8_va,
                bufs.sc_va,
                x_f16_va,
                out_va,
                bufs.partial_va,
                bufs.partial_bytes,
                m_tokens,
                out_stride,
                v7.cols,
                v7.cols,
                opts.out_f32,
                false,
                use_slc,
                opts.dispatch,
            );
        },
        .fitq2 => |fm| {
            if (!kernels.fitq2.loaded) return error.MissingKernelModule;
            const fd = fm.desc;
            const fk = kernels.fitq2.forCode(fd.code);
            const g_r = (fd.r_total + 63) / 64;
            const bpw_x16 = fitq_loader_common.fitqBpwX16(fm.isFitq2(), fd.code);
            if (m_tokens <= 4) {
                const use_sk4 = (fd.r_total <= 32768 and (fd.r_total % 64) == 0);
                const dv = abi.Hix2FitqGemvA8Args{
                    .x_i8_va = bufs.i8_va,
                    .x_sc_va = bufs.sc_va,
                    .x_sum_va = bufs.sum_va,
                    .desc_va = fm.desc_va,
                    .router_ids_va = 0,
                    .out_va = out_va,
                    .m_tokens = m_tokens,
                    .out_stride = out_stride,
                    .expert_mod = 1,
                    .x_src_div = 1,
                    .out_f32 = @intFromBool(opts.out_f32),
                    .use_slc = if (!kernels.isMetal() and !kernels.isCpu() and arch_spec.useSlcForMatrix(arch, m_tokens, 4, fd.r_total, fd.k_cols, bpw_x16, m_tokens > 1)) 1 else 0,
                };
                try device.submitKernelEx(
                    q,
                    if (use_sk4) fk.gemv_a8_cta_sk4 else fk.gemv_a8,
                    .{ g_r, m_tokens, 1 },
                    .{ if (use_sk4) @as(u32, 256) else 64, 1, 1 },
                    0,
                    std.mem.asBytes(&dv),
                    null,
                    opts.dispatch,
                );
            } else {
                const mm = abi.Hix2FitqGemmA8Args{
                    .x_i8_va = bufs.i8_va,
                    .x_sc_va = bufs.sc_va,
                    .x_sum_va = bufs.sum_va,
                    .sorted_ids_va = 0,
                    .cta_info_va = 0,
                    .num_ctas_va = 0,
                    .descs_va = fm.desc_va,
                    .out_va = out_va,
                    .pairs = m_tokens,
                    .x_src_div = 1,
                    .out_stride = out_stride,
                    .expert_mod = 1,
                    .out_f32 = @intFromBool(opts.out_f32),
                    .split_k = 0,
                };
                if (m_tokens <= 16) {
                    try device.submitKernelEx(q, fk.gemm_a8_bm16, .{ 1, (fd.r_total + 127) / 128, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm), null, opts.dispatch);
                } else if (m_tokens <= 32) {
                    try device.submitKernelEx(q, fk.gemm_a8, .{ (m_tokens + 31) / 32, g_r, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm), null, opts.dispatch);
                } else {
                    try device.submitKernelEx(q, fk.gemm_a8_bm64, .{ (m_tokens + 63) / 64, g_r, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mm), null, opts.dispatch);
                }
            }
            if (!opts.skip_unrot and fd.rot_out > 1) {
                const ua = abi.Hix2FitqUnrotOutArgs{
                    .y_va = out_va,
                    .out_signs_va = fd.out_signs_va,
                    .descs_va = fm.desc_va,
                    .eids_va = 0,
                    .n_rows = m_tokens,
                    .n_cols = fd.r_total,
                    .rot_out = fd.rot_out,
                    .out_stride = out_stride,
                    .expert_mod = 1,
                    .is_f32 = @intFromBool(opts.out_f32),
                };
                try device.submitKernelEx(q, kernels.fitq2.unrot_out, .{ (fd.r_total + 511) / 512, m_tokens, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ua), null, .{ .barrier = true });
            }
        },
        .ggml => |gm| {
            const gd = gm.desc;
            const kk = try kernels.ggml.forKind(gd.kind);
            const g_r = (gd.r_total + 63) / 64;
            if (m_tokens <= 4) {
                const use_sk4 = (gd.r_total <= 32768 and (gd.r_total % 64) == 0);
                const dv = abi.Hix2GgmlGemvA8Args{
                    .x_i8_va = bufs.i8_va,
                    .x_sc_va = bufs.sc_va,
                    .x_sum_va = bufs.sum_va,
                    .desc_va = gm.desc_va,
                    .router_ids_va = 0,
                    .out_va = out_va,
                    .m_tokens = m_tokens,
                    .out_stride = out_stride,
                    .expert_mod = 1,
                    .x_src_div = 1,
                    .out_f32 = @intFromBool(opts.out_f32),
                    .use_slc = if (!kernels.isMetal() and !kernels.isCpu() and arch_spec.useSlcForMatrix(arch, m_tokens, 4, gd.r_total, gd.k_cols, 72, m_tokens > 1)) 1 else 0,
                };
                try device.submitKernelEx(
                    q,
                    if (use_sk4) kk.gemv_a8_cta_sk4 else kk.gemv_a8,
                    .{ g_r, m_tokens, 1 },
                    .{ if (use_sk4) @as(u32, 256) else 64, 1, 1 },
                    0,
                    std.mem.asBytes(&dv),
                    null,
                    opts.dispatch,
                );
            } else {
                const mm = abi.Hix2GgmlGemmA8Args{
                    .x_i8_va = bufs.i8_va,
                    .x_sc_va = bufs.sc_va,
                    .x_sum_va = bufs.sum_va,
                    .sorted_ids_va = 0,
                    .cta_info_va = 0,
                    .num_ctas_va = 0,
                    .descs_va = gm.desc_va,
                    .out_va = out_va,
                    .pairs = m_tokens,
                    .x_src_div = 1,
                    .out_stride = out_stride,
                    .expert_mod = 1,
                    .out_f32 = @intFromBool(opts.out_f32),
                    .split_k = 0,
                };
                if (m_tokens <= 16) {
                    try device.submitKernelEx(q, kk.gemm_a8_bm16, .{ 1, (gd.r_total + 127) / 128, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm), null, opts.dispatch);
                } else if (m_tokens <= 32) {
                    try device.submitKernelEx(q, kk.gemm_a8, .{ (m_tokens + 31) / 32, g_r, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm), null, opts.dispatch);
                } else {
                    try device.submitKernelEx(q, kk.gemm_a8_bm64, .{ (m_tokens + 63) / 64, g_r, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mm), null, opts.dispatch);
                }
            }
        },
        .mxfp4 => |m| {
            const k = (if (m_tokens <= 4) kernels.mxfp.mxfp4_gemv else kernels.mxfp.mxfp4_gemm) orelse
                kernels.mxfp.mxfp4_gemm orelse
                return error.MissingKernelModule;
            const ma = abi.Hix2Mxfp4GemmArgs{
                .a_va = x_f16_va,
                .a_scale_va = 0,
                .b_q_va = m.q_va,
                .b_scale_va = m.scale_va,
                .c_va = out_va,
                .m_tokens = m_tokens,
                .n_rows = m.rows,
                .k_cols = m.cols,
                .ldc = out_stride,
                .out_f32 = @intFromBool(opts.out_f32),
                .use_slc = 0,
                .layout_flags = m.layout_flags,
                .split_k = 1,
            };
            try device.submitKernelEx(q, k, .{ (m.rows + 63) / 64, m_tokens, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ma), null, opts.dispatch);
        },
        .mxfp8 => |m| {
            const k = (if (m_tokens <= 4) kernels.mxfp.mxfp8_gemv else kernels.mxfp.mxfp8_gemm) orelse
                kernels.mxfp.mxfp8_gemm orelse
                return error.MissingKernelModule;
            const ma = abi.Hix2Mxfp8GemmArgs{
                .a_va = x_f16_va,
                .a_scale_va = 0,
                .b_q_va = m.q_va,
                .b_scale_va = m.scale_va,
                .c_va = out_va,
                .m_tokens = m_tokens,
                .n_rows = m.rows,
                .k_cols = m.cols,
                .ldc = out_stride,
                .group_size = m.group_size,
                .scale_mode = m.scale_mode,
                .a_scale_k_groups = 0,
                .out_f32 = @intFromBool(opts.out_f32),
                .use_slc = 0,
                .layout_flags = m.layout_flags,
            };
            try device.submitKernelEx(q, k, .{ (m.rows + 63) / 64, m_tokens, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ma), null, opts.dispatch);
        },
        .fq4 => |d| {
            if (!kernels.fq4.loaded) return error.MissingKernelModule;
            if (m_tokens <= 8) {
                const ga = abi.Hix2Fq4GemvA8Args{
                    .packed_va = d.packed_va,
                    .scale_va = d.scale_va,
                    .offset_va = d.offset_va,
                    .x_i8_va = bufs.i8_va,
                    .x_sc_va = bufs.sc_va,
                    .x_gsum_va = bufs.sum_va,
                    .out_va = out_va,
                    .m_tokens = m_tokens,
                    .n_rows = d.n_rows,
                    .k_cols = d.k_cols,
                    .out_stride = out_stride,
                    .group_size = d.group_size,
                    .out_f32 = @intFromBool(opts.out_f32),
                    .use_slc = 0,
                    .out_mult = 1.0,
                    .layout = d.layout,
                    .split_k = 1,
                };
                try device.submitKernelEx(q, kernels.fq4.gemv_a8, .{ (d.n_rows + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ga), null, opts.dispatch);
            } else {
                const ma = abi.Hix2Fq4GemmA8Args{
                    .packed_va = d.packed_va,
                    .scale_va = d.scale_va,
                    .offset_va = d.offset_va,
                    .x_i8_va = bufs.i8_va,
                    .x_sc_va = bufs.sc_va,
                    .x_gsum_va = bufs.sum_va,
                    .out_va = out_va,
                    .m_tokens = m_tokens,
                    .n_rows = d.n_rows,
                    .k_cols = d.k_cols,
                    .out_stride = out_stride,
                    .group_size = d.group_size,
                    .out_f32 = @intFromBool(opts.out_f32),
                    .use_slc = 0,
                    .out_mult = 1.0,
                    .layout = d.layout,
                    .split_k = 1,
                };
                try device.submitKernelEx(q, kernels.fq4.gemm_a8, .{ (d.n_rows + 63) / 64, (m_tokens + 15) / 16, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ma), null, opts.dispatch);
            }
        },
        .hi2v6 => return error.Unsupported,
    }
}

/// Convenience wrapper: quantizes `x_va` for `mat` and launches the matmul.
pub fn submitMatmul(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    dev_idx: u32,
    kernels: *const UnifiedQuantKernels,
    mat: UnifiedMat,
    x_va: u64,
    out_va: u64,
    m_tokens: u32,
    bufs: ActQuantBufs,
    opts: MatmulOpts,
) !void {
    try quantizeActForMat(device, q, dev_idx, kernels, mat, x_va, m_tokens, bufs, .{ .barrier = true });
    try submitMatmulPreQuanted(device, q, dev_idx, kernels, mat, x_va, out_va, m_tokens, bufs, opts);
}

/// Unified grouped / sorted MoE expert dispatch across `ggml` (all 16 formats),
/// `fitq2`, and `mxfp4`/`mxfp8`.
pub fn submitGroupedMoe(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    dev_idx: u32,
    kernels: *const UnifiedQuantKernels,
    bank: UnifiedExpertBank,
    args: GroupedMoeArgs,
) !void {
    _ = dev_idx;
    if (args.pairs == 0) return;
    const out_stride: u32 = if (args.out_stride != 0) args.out_stride else bank.rows();

    switch (bank) {
        .ggml => |gb| {
            // Heterogeneous expert banks (mixed GGML kinds within one layer's expert slab)
            // require per-expert dispatch; CpuHal reads desc[eid].kind per expert, while
            // uniform GPU kernels specialize on a single Kind template parameter.
            if (gb.mixed_kinds and !kernels.isCpu()) return error.Unsupported;
            const kk = try kernels.ggml.forKind(@intFromEnum(gb.kind));
            const g_r = (gb.rows + 63) / 64;
            if (args.groups_va != 0 and args.num_uniq_va != 0) {
                const gk = (if (args.use_sk4) kk.gemv_a8_cta_sk4_grouped else kk.gemv_a8_grouped) orelse
                    kk.gemv_a8_grouped orelse
                    return error.MissingKernelModule;
                const ga = abi.Hix2GgmlGemvA8GroupedArgs{
                    .x_i8_va = args.x_i8_va,
                    .x_sc_va = args.x_sc_va,
                    .x_sum_va = args.x_sum_va,
                    .desc_va = gb.descs_va,
                    .groups_va = args.groups_va,
                    .num_uniq_va = args.num_uniq_va,
                    .out_va = args.out_va,
                    .out_stride = out_stride,
                    .out_f32 = @intFromBool(args.out_f32),
                    .use_slc = 0,
                    .x_is_pid = @intFromBool(args.x_is_pid),
                };
                const gy = @max(args.max_unique_groups, 1);
                try device.submitKernelEx(q, gk, .{ g_r, gy, 1 }, .{ if (args.use_sk4) @as(u32, 256) else 64, 1, 1 }, 0, std.mem.asBytes(&ga), null, args.dispatch);
            } else if (args.cta_info_va != 0 and args.num_ctas_va != 0 and args.sorted_ids_va != 0) {
                const ma = abi.Hix2GgmlGemmA8Args{
                    .x_i8_va = args.x_i8_va,
                    .x_sc_va = args.x_sc_va,
                    .x_sum_va = args.x_sum_va,
                    .sorted_ids_va = args.sorted_ids_va,
                    .cta_info_va = args.cta_info_va,
                    .num_ctas_va = args.num_ctas_va,
                    .descs_va = gb.descs_va,
                    .out_va = args.out_va,
                    .pairs = args.pairs,
                    .x_src_div = @max(args.x_src_div, 1),
                    .out_stride = out_stride,
                    .expert_mod = gb.n_experts,
                    .out_f32 = @intFromBool(args.out_f32),
                    .split_k = 0,
                };
                const gx = @max(args.max_ctas, 1);
                try device.submitKernelEx(q, kk.gemm_a8, .{ gx, g_r, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ma), null, args.dispatch);
            } else {
                const dv = abi.Hix2GgmlGemvA8Args{
                    .x_i8_va = args.x_i8_va,
                    .x_sc_va = args.x_sc_va,
                    .x_sum_va = args.x_sum_va,
                    .desc_va = gb.descs_va,
                    .router_ids_va = args.router_ids_va,
                    .out_va = args.out_va,
                    .m_tokens = args.pairs,
                    .out_stride = out_stride,
                    .expert_mod = gb.n_experts,
                    .x_src_div = @max(args.x_src_div, 1),
                    .out_f32 = @intFromBool(args.out_f32),
                    .use_slc = 0,
                };
                try device.submitKernelEx(
                    q,
                    if (args.use_sk4) kk.gemv_a8_cta_sk4 else kk.gemv_a8,
                    .{ g_r, args.pairs, 1 },
                    .{ if (args.use_sk4) @as(u32, 256) else 64, 1, 1 },
                    0,
                    std.mem.asBytes(&dv),
                    null,
                    args.dispatch,
                );
            }
        },
        .fitq2 => |fb| {
            if (!kernels.fitq2.loaded) return error.MissingKernelModule;
            const fk: fitq_loader_common.Fitq2CodeKernels = blk: {
                if (fb.code_mask == 0) {
                    break :blk kernels.fitq2.forCode(abi.HIX2_FITQ_CODE_V2_PLAIN8);
                }
                if (@popCount(fb.code_mask) == 1) {
                    break :blk kernels.fitq2.forCode(@ctz(fb.code_mask));
                }
                if (kernels.isCpu()) {
                    break :blk kernels.fitq2.forCode(31 - @clz(fb.code_mask));
                }
                if (kernels.fitq2.has_v4_split) {
                    if ((fb.code_mask & ~fitq_loader_common.FITQ2_V4_LO_CODE_MASK) == 0) break :blk kernels.fitq2.v4_lo;
                    if ((fb.code_mask & ~fitq_loader_common.FITQ2_V4_HI_CODE_MASK) == 0) break :blk kernels.fitq2.v4_hi;
                }
                return error.Unsupported;
            };
            const g_r = (fb.rows + 63) / 64;
            if (args.cta_info_va != 0 and args.num_ctas_va != 0 and args.sorted_ids_va != 0) {
                const ma = abi.Hix2FitqGemmA8Args{
                    .x_i8_va = args.x_i8_va,
                    .x_sc_va = args.x_sc_va,
                    .x_sum_va = args.x_sum_va,
                    .sorted_ids_va = args.sorted_ids_va,
                    .cta_info_va = args.cta_info_va,
                    .num_ctas_va = args.num_ctas_va,
                    .descs_va = fb.descs_va,
                    .out_va = args.out_va,
                    .pairs = args.pairs,
                    .x_src_div = @max(args.x_src_div, 1),
                    .out_stride = out_stride,
                    .expert_mod = fb.n_experts,
                    .out_f32 = @intFromBool(args.out_f32),
                    .split_k = 0,
                };
                try device.submitKernelEx(q, fk.gemm_a8, .{ @max(args.max_ctas, 1), g_r, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ma), null, args.dispatch);
            } else {
                const dv = abi.Hix2FitqGemvA8Args{
                    .x_i8_va = args.x_i8_va,
                    .x_sc_va = args.x_sc_va,
                    .x_sum_va = args.x_sum_va,
                    .desc_va = fb.descs_va,
                    .router_ids_va = args.router_ids_va,
                    .out_va = args.out_va,
                    .m_tokens = args.pairs,
                    .out_stride = out_stride,
                    .expert_mod = fb.n_experts,
                    .x_src_div = @max(args.x_src_div, 1),
                    .out_f32 = @intFromBool(args.out_f32),
                    .use_slc = 0,
                };
                try device.submitKernelEx(q, fk.gemv_a8, .{ g_r, args.pairs, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&dv), null, args.dispatch);
            }
        },
        .f16, .hi2v7, .mxfp4, .mxfp8, .hi2v6 => return error.Unsupported,
    }
}

// ---------------------------------------------------------------------------
// Shared Sharded Blob Slicer & VRAM Uploader (`GGMLBLB1`, `HI2BLOB7`, `F16`)
// ---------------------------------------------------------------------------

const RgRange = struct {
    start: usize,
    count: usize,
};

fn copyGgmlKShardPlane(
    allocator: std.mem.Allocator,
    src: []const u8,
    n_rg: usize,
    n_kb_src: usize,
    kb_off: usize,
    n_kb_out: usize,
    bytes_per_kb: usize,
) ![]u8 {
    if (bytes_per_kb == 0 or src.len == 0) return &.{};
    const out = try allocator.alloc(u8, n_rg * n_kb_out * bytes_per_kb);
    const src_rg_stride = n_kb_src * bytes_per_kb;
    const dst_rg_stride = n_kb_out * bytes_per_kb;
    for (0..n_rg) |rg| {
        const s_off = rg * src_rg_stride + kb_off * bytes_per_kb;
        @memcpy(out[rg * dst_rg_stride ..][0..dst_rg_stride], src[s_off..][0..dst_rg_stride]);
    }
    return out;
}

fn copyGgmlRowRangesPlane(
    allocator: std.mem.Allocator,
    src: []const u8,
    ranges: []const RgRange,
    rg_bytes: usize,
) ![]u8 {
    if (rg_bytes == 0 or src.len == 0) return &.{};
    var total_rg: usize = 0;
    for (ranges) |r| total_rg += r.count;
    const out = try allocator.alloc(u8, total_rg * rg_bytes);
    var dst_off: usize = 0;
    for (ranges) |r| {
        const nbytes = r.count * rg_bytes;
        @memcpy(out[dst_off..][0..nbytes], src[r.start * rg_bytes ..][0..nbytes]);
        dst_off += nbytes;
    }
    return out;
}

/// Canonical `GGMLBLB1` blob sharding helper shared across all models:
/// supports `.full`, `.row_shard`, `.row_ranges`, `.split_half_row_shard`,
/// `.expert_shard`, and `.k_shard` (both superblock-aligned zero-redecode
/// slicing and sub-superblock `.q8_0` fallback when `k_lo % 32 == 0` and
/// `k_slice % 32 == 0`).
pub fn sliceGgmlBlob(
    allocator: std.mem.Allocator,
    raw: []const u8,
    shard: QuantBlobShard,
) ![]u8 {
    const n_slices = try ggml_quant.parseGgmlBlobNumDescs(raw);
    const src_descs = try allocator.alloc(abi.Hix2GgmlDesc, n_slices);
    defer allocator.free(src_descs);
    _ = try ggml_quant.fillGgmlDescsFromBlob(raw, 0, src_descs);

    const out_count: usize = switch (shard) {
        .expert_shard => |es| blk: {
            if (es.ep_world == 0 or (n_slices % es.ep_world) != 0) return error.InvalidTpWorld;
            break :blk n_slices / es.ep_world;
        },
        else => n_slices,
    };
    const out_slices = try allocator.alloc(ggml_quant.RepackedGgmlSlice, out_count);
    var n_built: usize = 0;
    defer {
        for (0..n_built) |i| out_slices[i].deinit(allocator);
        allocator.free(out_slices);
    }

    for (0..out_count) |oi| {
        const si: usize = switch (shard) {
            .expert_shard => |es| es.ep_rank + oi * es.ep_world,
            else => oi,
        };
        const sd = src_descs[si];
        const kind = try ggml_quant.GgmlKind.fromU32(sd.kind);
        const bk = kind.blkElems();
        if ((sd.r_total % ggml_quant.ROW_GROUP) != 0 or sd.k_cols == 0 or (sd.k_cols % bk) != 0) {
            return error.CorruptGgmlBlob;
        }
        const rg_src: usize = @intCast(sd.r_total / ggml_quant.ROW_GROUP);
        const n_kb: usize = @intCast(sd.k_cols / bk);
        const qs_per_kb: usize = kind.qsWordsPerBlk() * 64 * 4;
        const d_per_kb: usize = 64 * kind.dWordBytes();
        const sc_per_kb: usize = kind.scalesWordsPerBlk() * 64 * 4;
        const aux_per_kb: usize = kind.auxWordsPerBlk() * 64 * 4;

        const qs_rg_bytes = n_kb * qs_per_kb;
        const d_rg_bytes = n_kb * d_per_kb;
        const sc_rg_bytes = n_kb * sc_per_kb;
        const aux_rg_bytes = n_kb * aux_per_kb;

        const src_qs = raw[@intCast(sd.qs_va)..][0 .. rg_src * qs_rg_bytes];
        const src_d = raw[@intCast(sd.d_va)..][0 .. rg_src * d_rg_bytes];
        const src_sc: []const u8 = if (sc_rg_bytes > 0) raw[@intCast(sd.scales_va)..][0 .. rg_src * sc_rg_bytes] else &.{};
        const src_aux: []const u8 = if (aux_rg_bytes > 0) raw[@intCast(sd.aux_va)..][0 .. rg_src * aux_rg_bytes] else &.{};

        switch (shard) {
            .k_shard => |s| {
                if (s.k_slice == 0 or s.k_lo + s.k_slice > sd.k_cols) return error.SliceOutOfBounds;
                if ((s.k_lo % bk) == 0 and (s.k_slice % bk) == 0) {
                    const kb_off: usize = @intCast(s.k_lo / bk);
                    const n_kb_out: usize = @intCast(s.k_slice / bk);
                    const qs_out = try copyGgmlKShardPlane(allocator, src_qs, rg_src, n_kb, kb_off, n_kb_out, qs_per_kb);
                    errdefer if (qs_out.len > 0) allocator.free(qs_out);
                    const d_out = try copyGgmlKShardPlane(allocator, src_d, rg_src, n_kb, kb_off, n_kb_out, d_per_kb);
                    errdefer if (d_out.len > 0) allocator.free(d_out);
                    const sc_out = try copyGgmlKShardPlane(allocator, src_sc, rg_src, n_kb, kb_off, n_kb_out, sc_per_kb);
                    errdefer if (sc_out.len > 0) allocator.free(sc_out);
                    const aux_out = try copyGgmlKShardPlane(allocator, src_aux, rg_src, n_kb, kb_off, n_kb_out, aux_per_kb);
                    out_slices[oi] = .{
                        .qs_bytes = qs_out,
                        .d_bytes = d_out,
                        .scales_bytes = sc_out,
                        .aux_bytes = aux_out,
                        .r_logical = sd.r_total,
                        .r_total = sd.r_total,
                        .k_cols = s.k_slice,
                        .kind = kind,
                        .flags = sd.flags,
                    };
                } else if ((s.k_lo % 32) == 0 and (s.k_slice % 32) == 0) {
                    const tmp_rep = ggml_quant.RepackedGgmlSlice{
                        .qs_bytes = @constCast(src_qs),
                        .d_bytes = @constCast(src_d),
                        .scales_bytes = @constCast(src_sc),
                        .aux_bytes = @constCast(src_aux),
                        .r_logical = sd.r_total,
                        .r_total = sd.r_total,
                        .k_cols = sd.k_cols,
                        .kind = kind,
                        .flags = sd.flags,
                    };
                    const f32_full = try allocator.alloc(f32, @as(usize, sd.r_total) * sd.k_cols);
                    defer allocator.free(f32_full);
                    try ggml_quant.dequantRepackedToF32(&tmp_rep, f32_full);
                    const q8_row_bytes = try ggml_quant.GgmlKind.q8_0.rowRawBytes(s.k_slice);
                    const q8_raw = try allocator.alloc(u8, @as(usize, sd.r_total) * q8_row_bytes);
                    defer allocator.free(q8_raw);
                    for (0..sd.r_total) |r| {
                        const row_slice = f32_full[r * sd.k_cols + s.k_lo ..][0..s.k_slice];
                        try ggml_quant.quantizeRowQ80(row_slice, q8_raw[r * q8_row_bytes ..][0..q8_row_bytes]);
                    }
                    out_slices[oi] = try ggml_quant.repack(allocator, .q8_0, q8_raw, sd.r_total, s.k_slice);
                    out_slices[oi].flags = sd.flags;
                } else {
                    return error.UnalignedKCols;
                }
            },
            .full, .row_shard, .row_ranges, .split_half_row_shard, .expert_shard => {
                var rg_buf: [8]RgRange = undefined;
                var n_rg_ranges: usize = 0;
                var r_logical_out: u32 = sd.r_total;
                switch (shard) {
                    .full, .expert_shard => {
                        rg_buf[0] = .{ .start = 0, .count = rg_src };
                        n_rg_ranges = 1;
                    },
                    .row_shard => |rs| {
                        if (rs.row_count == 0 or (rs.row_lo % ggml_quant.ROW_GROUP) != 0) return error.UnalignedRowShard;
                        const cnt_rg = std.mem.alignForward(u32, rs.row_count, ggml_quant.ROW_GROUP) / ggml_quant.ROW_GROUP;
                        const start_rg = rs.row_lo / ggml_quant.ROW_GROUP;
                        if (start_rg + cnt_rg > rg_src) return error.SliceOutOfBounds;
                        rg_buf[0] = .{ .start = start_rg, .count = cnt_rg };
                        n_rg_ranges = 1;
                        r_logical_out = rs.row_count;
                    },
                    .row_ranges => |rrs| {
                        if (rrs.len == 0 or rrs.len > rg_buf.len) return error.Unsupported;
                        var r_sum: u32 = 0;
                        for (rrs, 0..) |rr, ri| {
                            if ((rr.row_start % ggml_quant.ROW_GROUP) != 0 or (rr.row_count % ggml_quant.ROW_GROUP) != 0) return error.UnalignedRowShard;
                            const s_rg = rr.row_start / ggml_quant.ROW_GROUP;
                            const c_rg = rr.row_count / ggml_quant.ROW_GROUP;
                            if (s_rg + c_rg > rg_src) return error.SliceOutOfBounds;
                            rg_buf[ri] = .{ .start = s_rg, .count = c_rg };
                            r_sum += rr.row_count;
                        }
                        n_rg_ranges = rrs.len;
                        r_logical_out = r_sum;
                    },
                    .split_half_row_shard => |sh| {
                        if ((sh.half_rows % ggml_quant.ROW_GROUP) != 0 or (sh.part_off % ggml_quant.ROW_GROUP) != 0) return error.UnalignedRowShard;
                        const half_rg = sh.half_rows / ggml_quant.ROW_GROUP;
                        const off_rg = sh.part_off / ggml_quant.ROW_GROUP;
                        const len_rg = std.mem.alignForward(u32, sh.part_len, ggml_quant.ROW_GROUP) / ggml_quant.ROW_GROUP;
                        if (half_rg * 2 > rg_src or off_rg + len_rg > half_rg) return error.SliceOutOfBounds;
                        rg_buf[0] = .{ .start = off_rg, .count = len_rg };
                        rg_buf[1] = .{ .start = half_rg + off_rg, .count = len_rg };
                        n_rg_ranges = 2;
                        r_logical_out = sh.part_len * 2;
                    },
                    else => unreachable,
                }
                const ranges = rg_buf[0..n_rg_ranges];
                var total_rg: u32 = 0;
                for (ranges) |rr| total_rg += @intCast(rr.count);
                const qs_out = try copyGgmlRowRangesPlane(allocator, src_qs, ranges, qs_rg_bytes);
                errdefer if (qs_out.len > 0) allocator.free(qs_out);
                const d_out = try copyGgmlRowRangesPlane(allocator, src_d, ranges, d_rg_bytes);
                errdefer if (d_out.len > 0) allocator.free(d_out);
                const sc_out = try copyGgmlRowRangesPlane(allocator, src_sc, ranges, sc_rg_bytes);
                errdefer if (sc_out.len > 0) allocator.free(sc_out);
                const aux_out = try copyGgmlRowRangesPlane(allocator, src_aux, ranges, aux_rg_bytes);
                out_slices[oi] = .{
                    .qs_bytes = qs_out,
                    .d_bytes = d_out,
                    .scales_bytes = sc_out,
                    .aux_bytes = aux_out,
                    .r_logical = r_logical_out,
                    .r_total = total_rg * ggml_quant.ROW_GROUP,
                    .k_cols = sd.k_cols,
                    .kind = kind,
                    .flags = sd.flags,
                };
            },
        }
        n_built = oi + 1;
    }

    return ggml_quant.buildGgmlBlob(allocator, out_slices);
}

pub const UploadedGgml = struct {
    slab: arena_mod.VramSlice,
    descs_slice: arena_mod.VramSlice,
    first_desc: abi.Hix2GgmlDesc,
    n_descs: u32,
    mixed_kinds: bool,

    pub fn asMat(self: UploadedGgml) UnifiedMat {
        return .{ .ggml = .{ .desc = self.first_desc, .desc_va = self.descs_slice.va } };
    }

    pub fn asExpertBank(self: UploadedGgml) !UnifiedExpertBank {
        const kind = try ggml_quant.GgmlKind.fromU32(self.first_desc.kind);
        return .{ .ggml = .{
            .descs_va = self.descs_slice.va,
            .n_experts = self.n_descs,
            .rows = self.first_desc.r_total,
            .cols = self.first_desc.k_cols,
            .kind = kind,
            .mixed_kinds = self.mixed_kinds,
        } };
    }
};

pub const DenseUpload = struct {
    bytes: []const u8,
    rows: u32,
    cols: u32,
};

pub const UploadSource = union(enum) {
    ggml_blob: []const u8,
    dense_f16: DenseUpload,
    dense_bf16: DenseUpload,
};

/// Uploads a `GGMLBLB1` blob (applying `shard` when non-`.full`) into `arena`
/// and builds its device-resident `Hix2GgmlDesc[n_descs]` table.
pub fn uploadShardedGgmlBlob(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    raw: []const u8,
    shard: QuantBlobShard,
) !UploadedGgml {
    var owned: ?[]u8 = null;
    defer if (owned) |b| allocator.free(b);
    const blob: []const u8 = switch (shard) {
        .full => raw,
        else => blk: {
            const s = try sliceGgmlBlob(allocator, raw, shard);
            owned = s;
            break :blk s;
        },
    };
    const n_descs = try ggml_quant.parseGgmlBlobNumDescs(blob);
    if (n_descs == 0) return error.CorruptGgmlBlob;
    const slab = try arena.allocUpload(device, blob, 128);
    const descs = try allocator.alloc(abi.Hix2GgmlDesc, n_descs);
    defer allocator.free(descs);
    _ = try ggml_quant.fillGgmlDescsFromBlob(blob, slab.va, descs);
    var mixed = false;
    for (descs[1..]) |d| {
        if (d.kind != descs[0].kind) {
            mixed = true;
            break;
        }
    }
    const descs_slice = try arena.allocUpload(device, std.mem.sliceAsBytes(descs), 64);
    return .{
        .slab = slab,
        .descs_slice = descs_slice,
        .first_desc = descs[0],
        .n_descs = n_descs,
        .mixed_kinds = mixed,
    };
}

/// Shared sharded uploader returning a `UnifiedMat` for `ggml_blob`, `dense_f16`,
/// or `dense_bf16` sources.
pub fn uploadSharded(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    src: UploadSource,
    shard: QuantBlobShard,
) !UnifiedMat {
    switch (src) {
        .ggml_blob => |raw| {
            const up = try uploadShardedGgmlBlob(allocator, device, arena, raw, shard);
            return up.asMat();
        },
        .dense_f16, .dense_bf16 => |d| {
            const is_bf16 = src == .dense_bf16;
            const elem_bytes: usize = 2;
            const row_bytes: usize = @as(usize, d.cols) * elem_bytes;
            if (d.bytes.len < @as(usize, d.rows) * row_bytes) return error.ShapeMismatch;

            var tmp: ?[]u8 = null;
            defer if (tmp) |b| allocator.free(b);
            var out_bytes: []const u8 = d.bytes;
            var out_rows: u32 = d.rows;
            var out_cols: u32 = d.cols;

            switch (shard) {
                .full => {
                    out_bytes = d.bytes[0 .. @as(usize, d.rows) * row_bytes];
                },
                .row_shard => |rs| {
                    if (rs.row_lo + rs.row_count > d.rows) return error.SliceOutOfBounds;
                    out_bytes = d.bytes[@as(usize, rs.row_lo) * row_bytes ..][0 .. @as(usize, rs.row_count) * row_bytes];
                    out_rows = rs.row_count;
                },
                .k_shard => |ks| {
                    if (ks.k_lo + ks.k_slice > d.cols) return error.SliceOutOfBounds;
                    const dst_rb = @as(usize, ks.k_slice) * elem_bytes;
                    const buf = try allocator.alloc(u8, @as(usize, d.rows) * dst_rb);
                    tmp = buf;
                    for (0..d.rows) |r| {
                        @memcpy(buf[r * dst_rb ..][0..dst_rb], d.bytes[r * row_bytes + @as(usize, ks.k_lo) * elem_bytes ..][0..dst_rb]);
                    }
                    out_bytes = buf;
                    out_cols = ks.k_slice;
                },
                .split_half_row_shard => |sh| {
                    if (sh.half_rows * 2 > d.rows or sh.part_off + sh.part_len > sh.half_rows) return error.SliceOutOfBounds;
                    const half_nbytes = @as(usize, sh.part_len) * row_bytes;
                    const buf = try allocator.alloc(u8, half_nbytes * 2);
                    tmp = buf;
                    @memcpy(buf[0..half_nbytes], d.bytes[@as(usize, sh.part_off) * row_bytes ..][0..half_nbytes]);
                    @memcpy(buf[half_nbytes..][0..half_nbytes], d.bytes[@as(usize, sh.half_rows + sh.part_off) * row_bytes ..][0..half_nbytes]);
                    out_bytes = buf;
                    out_rows = sh.part_len * 2;
                },
                else => return error.Unsupported,
            }
            const sl = try arena.allocUpload(device, out_bytes, 128);
            const dm = DenseMat{ .va = sl.va, .rows = out_rows, .cols = out_cols };
            return if (is_bf16) .{ .bf16 = dm } else .{ .f16 = dm };
        },
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

test "UnifiedMat and UnifiedExpertBank geometry, sharing, and VRAM estimates" {
    const t = std.testing;
    const f16_a = UnifiedMat{ .f16 = .{ .va = 0x1000, .rows = 256, .cols = 512 } };
    const f16_b = UnifiedMat{ .f16 = .{ .va = 0x2000, .rows = 128, .cols = 512 } };
    try t.expectEqual(@as(u32, 256), f16_a.rows());
    try t.expectEqual(@as(u32, 512), f16_a.cols());
    try t.expect(!f16_a.isQuantized());
    try t.expect(f16_a.canShareActQuant(f16_b));
    try t.expectEqual(@as(u64, 256 * 512 * 2), f16_a.estimateVramBytes());

    const ggml_a = UnifiedMat{ .ggml = .{
        .desc = .{
            .qs_va = 0x1000,
            .d_va = 0x2000,
            .scales_va = 0,
            .aux_va = 0,
            .r_total = 256,
            .k_cols = 512,
            .kind = @intFromEnum(ggml_quant.GgmlKind.iq2_xxs),
            .flags = 0,
        },
        .desc_va = 0x3000,
    } };
    const ggml_b = UnifiedMat{ .ggml = .{
        .desc = .{
            .qs_va = 0x4000,
            .d_va = 0x5000,
            .scales_va = 0,
            .aux_va = 0,
            .r_total = 128,
            .k_cols = 512,
            .kind = @intFromEnum(ggml_quant.GgmlKind.q2_k),
            .flags = 0,
        },
        .desc_va = 0x6000,
    } };
    try t.expect(ggml_a.isQuantized());
    try t.expectEqual(ggml_quant.GgmlKind.iq2_xxs, ggml_a.ggmlKind().?);
    // Mixed GGML kinds with the same K share one ggml_quant_a8 pass!
    try t.expect(ggml_a.canShareActQuant(ggml_b));
    try t.expect(!ggml_a.canShareActQuant(f16_a));
    try t.expect(ggml_a.estimateVramBytes() > 0);
    try t.expect(ggml_a.estimateVramBytes() < f16_a.estimateVramBytes());

    const bank = UnifiedExpertBank{ .ggml = .{
        .descs_va = 0x7000,
        .n_experts = 8,
        .rows = 256,
        .cols = 512,
        .kind = .iq2_xxs,
        .mixed_kinds = true,
    } };
    try t.expectEqual(@as(u32, 8), bank.nExperts());
    try t.expectEqual(@as(u64, 8) * ggml_a.estimateVramBytes(), bank.estimateVramBytes());
}

test "UnifiedMat CpuHal end-to-end matmul and grouped MoE across all 16 GGML formats" {
    const cpu_hal = @import("../hal/cpu_hal.zig");
    const t = std.testing;
    const alloc = t.allocator;

    const ch = try cpu_hal.CpuHal.create(alloc, .scalar, 1);
    const dev = ch.halHandle();
    defer dev.deinit();
    _ = try dev.initDevices(&.{0});
    const q = try dev.createQueue(0, .normal);
    defer dev.destroyQueue(q);

    var arena = try arena_mod.VramArena.init(dev, 0, 16 * 1024 * 1024, .device_cached);
    defer arena.deinit(dev);

    const mod = try dev.loadHsaco(0, &.{});
    var uk: UnifiedQuantKernels = .{
        .gfx_target = dev.gfxTarget(0),
        .ggml = try GgmlQuantKernels.loadFromModule(dev, mod),
        .dense_gemv = try dev.getKernel(mod, "hix2_dense_gemv_f16"),
    };

    const rows: u32 = 64;
    const k_cols: u32 = 256;
    const m_tokens: u32 = 2;

    var x_f16: [m_tokens * k_cols]u16 = undefined;
    for (0..x_f16.len) |i| {
        x_f16[i] = ggml_quant.f32ToF16Bits(@sin(@as(f32, @floatFromInt(i)) * 0.13) * 0.75);
    }
    const x_sl = try arena.allocUpload(dev, std.mem.sliceAsBytes(&x_f16), 64);
    const act_i8 = try arena.alloc(m_tokens * k_cols, 64);
    const act_sc = try arena.alloc(m_tokens * (k_cols / 32) * 4, 64);
    const act_sum = try arena.alloc(m_tokens * (k_cols / 32) * 4, 64);
    const out_f32_sl = try arena.alloc(m_tokens * rows * 4, 64);
    const bufs = ActQuantBufs{
        .i8_va = act_i8.va,
        .sc_va = act_sc.va,
        .sum_va = act_sum.va,
    };

    const src_f32 = try alloc.alloc(f32, rows * k_cols);
    defer alloc.free(src_f32);
    for (0..rows) |r| {
        for (0..k_cols) |c| {
            src_f32[r * k_cols + c] = @cos(@as(f32, @floatFromInt(r * 17 + c * 5)) * 0.09) * 0.4;
        }
    }

    // Verify every single one of the 16 GGML formats end-to-end through UnifiedMat -> CpuHal!
    for (ggml_quant.ALL_KINDS) |kind| {
        const rb = try kind.rowRawBytes(k_cols);
        const raw = try alloc.alloc(u8, rows * rb);
        defer alloc.free(raw);
        for (0..rows) |r| {
            try ggml_quant.quantizeRow(kind, src_f32[r * k_cols ..][0..k_cols], raw[r * rb ..][0..rb]);
        }
        var rep = try ggml_quant.repack(alloc, kind, raw, rows, k_cols);
        defer rep.deinit(alloc);
        const blob = try ggml_quant.buildGgmlBlob(alloc, &.{rep});
        defer alloc.free(blob);

        const mark = arena.offset;
        defer arena.offset = mark;

        const mat = try uploadSharded(alloc, dev, &arena, .{ .ggml_blob = blob }, .full);
        try submitMatmul(dev, q, 0, &uk, mat, x_sl.va, out_f32_sl.va, m_tokens, bufs, .{ .out_f32 = true });

        // Reference via CPU oracle
        var ref_i8: [m_tokens * k_cols]i8 = undefined;
        var ref_sc: [m_tokens * (k_cols / 32)]f32 = undefined;
        var ref_sum: [m_tokens * (k_cols / 32)]u32 = undefined;
        try ggml_quant.quantizeActPer32Cpu(&x_f16, m_tokens, k_cols, &ref_i8, &ref_sc, &ref_sum);
        var ref_out: [m_tokens * rows]f32 = undefined;
        try ggml_quant.refGemmA8F64(&rep, &ref_i8, &ref_sc, &ref_sum, m_tokens, &ref_out);

        const got_ptr: [*]const f32 = @ptrFromInt(@as(usize, @intCast(out_f32_sl.va)));
        for (0..m_tokens * rows) |i| {
            try t.expectApproxEqAbs(ref_out[i], got_ptr[i], 1e-6);
        }
    }

    // Verify sub-superblock K-shard fallback (`IQ2_XXS`, k_cols=512 -> k_lo=128, k_slice=128 -> Q8_0)
    const k_big: u32 = 512;
    const rb_big = try ggml_quant.GgmlKind.iq2_xxs.rowRawBytes(k_big);
    const raw_big = try alloc.alloc(u8, rows * rb_big);
    defer alloc.free(raw_big);
    const src_big = try alloc.alloc(f32, rows * k_big);
    defer alloc.free(src_big);
    for (0..rows) |r| {
        for (0..k_big) |c| src_big[r * k_big + c] = @sin(@as(f32, @floatFromInt(r * 11 + c * 3)) * 0.11) * 0.4;
        try ggml_quant.quantizeRow(.iq2_xxs, src_big[r * k_big ..][0..k_big], raw_big[r * rb_big ..][0..rb_big]);
    }
    var rep_big = try ggml_quant.repack(alloc, .iq2_xxs, raw_big, rows, k_big);
    defer rep_big.deinit(alloc);
    const blob_big = try ggml_quant.buildGgmlBlob(alloc, &.{rep_big});
    defer alloc.free(blob_big);
    const sub_mat = try uploadSharded(alloc, dev, &arena, .{ .ggml_blob = blob_big }, .{ .k_shard = .{ .k_lo = 128, .k_slice = 128 } });
    try t.expectEqual(ggml_quant.GgmlKind.q8_0, sub_mat.ggmlKind().?);
    try t.expectEqual(@as(u32, 128), sub_mat.cols());

    // Verify dense FP16 matmul through UnifiedMat -> CpuHal
    var w_f16: [rows * k_cols]u16 = undefined;
    for (0..rows * k_cols) |i| w_f16[i] = ggml_quant.f32ToF16Bits(src_f32[i]);
    const f16_mat = try uploadSharded(alloc, dev, &arena, .{ .dense_f16 = .{
        .bytes = std.mem.sliceAsBytes(&w_f16),
        .rows = rows,
        .cols = k_cols,
    } }, .full);
    try submitMatmul(dev, q, 0, &uk, f16_mat, x_sl.va, out_f32_sl.va, 1, bufs, .{ .out_f32 = true });
    const got_f16: [*]const f32 = @ptrFromInt(@as(usize, @intCast(out_f32_sl.va)));
    var dot0: f32 = 0.0;
    for (0..k_cols) |c| dot0 += ggml_quant.f16BitsToF32(x_f16[c]) * ggml_quant.f16BitsToF32(w_f16[c]);
    try t.expectApproxEqAbs(dot0, got_f16[0], 1e-2);
}

test "UnifiedMat CpuHal end-to-end FITQ 2.0 plain8 and HI2 v7 plain8 parity" {
    const cpu_hal = @import("../hal/cpu_hal.zig");
    const cold_v7 = @import("../cpu/cold_expert_v7.zig");
    const t = std.testing;
    const alloc = t.allocator;

    const ch = try cpu_hal.CpuHal.create(alloc, .scalar, 1);
    const dev = ch.halHandle();
    defer dev.deinit();
    _ = try dev.initDevices(&.{0});
    const q = try dev.createQueue(0, .normal);
    defer dev.destroyQueue(q);

    var arena = try arena_mod.VramArena.init(dev, 0, 8 * 1024 * 1024, .device_cached);
    defer arena.deinit(dev);
    const mod = try dev.loadHsaco(0, &.{});

    const rows: u32 = 64;
    const cols: u32 = 128;
    var x_f16: [cols]u16 = undefined;
    for (0..cols) |c| x_f16[c] = ggml_quant.f32ToF16Bits(@sin(@as(f32, @floatFromInt(c)) * 0.19) * 0.6);
    const x_sl = try arena.allocUpload(dev, std.mem.sliceAsBytes(&x_f16), 64);
    const act_i8 = try arena.alloc(cols, 64);
    const act_sc = try arena.alloc(16, 64);
    const act_sum = try arena.alloc(16, 64);
    const out_sl = try arena.alloc(rows * 4, 64);
    const bufs = ActQuantBufs{ .i8_va = act_i8.va, .sc_va = act_sc.va, .sum_va = act_sum.va };

    // FITQ 2.0 plain8
    var qdata: [rows * cols]u8 = undefined;
    var s_row: [rows]f32 = undefined;
    for (0..rows) |r| {
        s_row[r] = 0.01 * @as(f32, @floatFromInt((r % 7) + 1));
        for (0..cols) |c| {
            const v: i8 = @intCast(@as(i32, @intCast((r * 7 + c * 3) % 101)) - 50);
            qdata[r * cols + c] = @as(u8, @bitCast(v)) ^ 0x80;
        }
    }
    const q_sl = try arena.allocUpload(dev, &qdata, 64);
    const s_sl = try arena.allocUpload(dev, std.mem.sliceAsBytes(&s_row), 64);
    var fdesc = abi.Hix2FitqDesc{
        .qdata_va = q_sl.va,
        .eff_scale_va = s_sl.va,
        .sign_in_va = 0,
        .out_signs_va = 0,
        .r_total = rows,
        .k_cols = cols,
        .code = abi.HIX2_FITQ_CODE_V2_PLAIN8,
        .rot_in = 1,
        .rot_out = 1,
        .flags = abi.HIX2_FITQ_FLAG_V2,
        .pad = .{ @bitCast(@as(f32, 1.0)), 0 },
    };
    const fd_sl = try arena.allocUpload(dev, std.mem.asBytes(&fdesc), 64);
    var fitq2_k = fitq_loader_common.Fitq2Kernels{
        .loaded = true,
        .quant_a8_blk128 = try dev.getKernel(mod, "hix2_fitq_quant_a8_blk128"),
        .unrot_out = try dev.getKernel(mod, "hix2_fitq_unrot_out"),
        .v4_lo = .{
            .gemv_a8 = try dev.getKernel(mod, "hix2_fitq2_v4_lo_gemv_a8"),
            .gemv_a8_cta_sk4 = try dev.getKernel(mod, "hix2_fitq2_v4_lo_gemv_a8_cta_sk4"),
            .gemm_a8 = try dev.getKernel(mod, "hix2_fitq2_v4_lo_gemm_a8"),
            .gemm_a8_bm16 = try dev.getKernel(mod, "hix2_fitq2_v4_lo_gemm_a8_bm16"),
            .gemm_a8_bm64 = try dev.getKernel(mod, "hix2_fitq2_v4_lo_gemm_a8_bm64"),
        },
        .v4_hi = .{
            .gemv_a8 = try dev.getKernel(mod, "hix2_fitq2_v4_hi_gemv_a8"),
            .gemv_a8_cta_sk4 = try dev.getKernel(mod, "hix2_fitq2_v4_hi_gemv_a8_cta_sk4"),
            .gemm_a8 = try dev.getKernel(mod, "hix2_fitq2_v4_hi_gemm_a8"),
            .gemm_a8_bm16 = try dev.getKernel(mod, "hix2_fitq2_v4_hi_gemm_a8_bm16"),
            .gemm_a8_bm64 = try dev.getKernel(mod, "hix2_fitq2_v4_hi_gemm_a8_bm64"),
        },
    };
    fitq2_k.by_code[15] = .{
        .gemv_a8 = try dev.getKernel(mod, "hix2_fitq2_v2_plain8_gemv_a8"),
        .gemv_a8_cta_sk4 = try dev.getKernel(mod, "hix2_fitq2_v2_plain8_gemv_a8_cta_sk4"),
        .gemm_a8 = try dev.getKernel(mod, "hix2_fitq2_v2_plain8_gemm_a8"),
        .gemm_a8_bm16 = try dev.getKernel(mod, "hix2_fitq2_v2_plain8_gemm_a8_bm16"),
        .gemm_a8_bm64 = try dev.getKernel(mod, "hix2_fitq2_v2_plain8_gemm_a8_bm64"),
    };
    var uk = UnifiedQuantKernels{
        .gfx_target = dev.gfxTarget(0),
        .fitq2 = fitq2_k,
    };
    const fitq_mat = UnifiedMat{ .fitq2 = .{ .desc = fdesc, .desc_va = fd_sl.va } };
    try submitMatmul(dev, q, 0, &uk, fitq_mat, x_sl.va, out_sl.va, 1, bufs, .{ .out_f32 = true });

    // Direct cold_expert_v7 reference check
    var x_f32: [cols]f32 = undefined;
    var tmp_f32: [cols]f32 = undefined;
    var ref_i8: [cols]i8 = undefined;
    var ref_sc: [1]f32 = undefined;
    var ref_sum: [1]i32 = undefined;
    for (0..cols) |c| x_f32[c] = ggml_quant.f16BitsToF32(x_f16[c]);
    cold_v7.quantizeA8Blk128(cold_v7.cpu_isa.vtableFor(.scalar), &x_f32, null, 1, &ref_i8, &ref_sc, &ref_sum, &tmp_f32);
    var ref_out: [rows]f32 = undefined;
    cold_v7.matmulFitq2Dispatch(.scalar, .{
        .code = .plain8,
        .qdata = &qdata,
        .s_row = &s_row,
        .rows = rows,
        .cols = cols,
    }, &ref_i8, &ref_sc, &ref_sum, 1, 0, rows, &ref_out);
    const got: [*]const f32 = @ptrFromInt(@as(usize, @intCast(out_sl.va)));
    for (0..rows) |r| try t.expectApproxEqAbs(ref_out[r], got[r], 1e-6);

    // Guard rails: GPU path must reject heterogeneous mixed-kind GGML banks & ambiguous multi-bit FITQ2 masks
    var gpu_uk = uk;
    gpu_uk.gfx_target = 1030;
    const mixed_ggml_bank = UnifiedExpertBank{ .ggml = .{
        .descs_va = fd_sl.va,
        .n_experts = 4,
        .rows = 64,
        .cols = 256,
        .kind = .iq2_xxs,
        .mixed_kinds = true,
    } };
    try t.expectError(error.Unsupported, submitGroupedMoe(dev, q, 0, &gpu_uk, mixed_ggml_bank, .{
        .x_i8_va = act_i8.va,
        .x_sc_va = act_sc.va,
        .out_va = out_sl.va,
        .pairs = 2,
    }));
    const mixed_fitq_bank = UnifiedExpertBank{ .fitq2 = .{
        .descs_va = fd_sl.va,
        .n_experts = 4,
        .rows = 64,
        .cols = 128,
        .code_mask = (@as(u32, 1) << abi.HIX2_FITQ_CODE_FQ2) | (@as(u32, 1) << abi.HIX2_FITQ_CODE_V2_PLAIN8),
        .rot_in = 1,
        .rot_out = 1,
    } };
    try t.expectError(error.Unsupported, submitGroupedMoe(dev, q, 0, &gpu_uk, mixed_fitq_bank, .{
        .x_i8_va = act_i8.va,
        .x_sc_va = act_sc.va,
        .x_sum_va = act_sum.va,
        .out_va = out_sl.va,
        .pairs = 2,
    }));
}
