//! Shared launcher for the tiled prefill dense GEMM (`kernels/hip/dense_gemm.hip`):
//! out[M, N_i] = x[M, K] * W_i[N_i, K]^T for up to `abi.HIX2_PREFILL_MAX_GEMM_SEG` segments in one launch.
const std = @import("std");
const abi = @import("abi");
const hal = @import("../hal/hal.zig");

pub const Kernels = struct {
    g128: hal.KernelDesc,
    g64: hal.KernelDesc,

    pub fn load(device: hal.DeviceHAL, module: hal.ModuleHandle) !Kernels {
        return .{
            .g128 = try device.getKernel(module, "hix2_dense_gemm_128x128"),
            .g64 = try device.getKernel(module, "hix2_dense_gemm_64x128"),
        };
    }
};

comptime {
    if (@sizeOf(abi.Hix2DenseGemmSeg) != 48) @compileError("Hix2DenseGemmSeg size mismatch");
    if (@sizeOf(abi.Hix2DenseGemmArgs) != 304) @compileError("Hix2DenseGemmArgs size mismatch");
}

/// `segs_in[i].g_begin/g_end` are filled here. K must be a multiple of 8; x/W rows 16-byte aligned.
pub fn submit(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: Kernels,
    m_tokens: u32,
    k_cols: u32,
    segs_in: []const abi.Hix2DenseGemmSeg,
    force_64x128: bool,
) !void {
    return submitEx(device, q, k, m_tokens, k_cols, segs_in, force_64x128, .{});
}

pub fn submitEx(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: Kernels,
    m_tokens: u32,
    k_cols: u32,
    segs_in: []const abi.Hix2DenseGemmSeg,
    force_64x128: bool,
    opts: hal.DispatchOpts,
) !void {
    const use_64 = force_64x128 or (m_tokens < 128);
    const bm: u32 = if (use_64) 64 else 128;
    const bn: u32 = 128;
    const ntm: u32 = (m_tokens + bm - 1) / bm;

    var args: abi.Hix2DenseGemmArgs = std.mem.zeroes(abi.Hix2DenseGemmArgs);
    args.m_tokens = m_tokens;
    args.k_cols = k_cols;
    args.n_seg = @intCast(segs_in.len);

    var g_cur: u32 = 0;
    for (segs_in, 0..) |sg, i| {
        const tiles = ntm * ((sg.n_rows + bn - 1) / bn);
        args.seg[i] = sg;
        args.seg[i].g_begin = g_cur;
        args.seg[i].g_end = g_cur + tiles;
        g_cur += tiles;
    }
    if (g_cur == 0) return;
    try device.submitKernelEx(q, if (use_64) k.g64 else k.g128, .{ g_cur, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
}
