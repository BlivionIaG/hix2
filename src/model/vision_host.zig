const std = @import("std");
const linux = std.os.linux;
const abi = @import("abi");
const hal = @import("../hal/hal.zig");
const vcn = @import("../hal/vcn.zig");
const ArenaMod = @import("../mem/arena.zig");
const hix2pack = @import("../loader/hix2pack.zig");
const layer0 = @import("inkling2_layer0.zig");
const mm = @import("../server/multimodal_decode.zig");

comptime {
    if (@sizeOf(abi.Hix2VitGatherArgs) != 32) @compileError("Hix2VitGatherArgs size mismatch");
    if (@sizeOf(abi.Hix2VitGemmArgs) != 80) @compileError("Hix2VitGemmArgs size mismatch");
    if (@sizeOf(abi.Hix2VitEmbedArgs) != 80) @compileError("Hix2VitEmbedArgs size mismatch");
    if (@sizeOf(abi.Hix2VitLayerNormArgs) != 48) @compileError("Hix2VitLayerNormArgs size mismatch");
    if (@sizeOf(abi.Hix2VitRopeTablesArgs) != 32) @compileError("Hix2VitRopeTablesArgs size mismatch");
    if (@sizeOf(abi.Hix2VitRopeQkArgs) != 24) @compileError("Hix2VitRopeQkArgs size mismatch");
    if (@sizeOf(abi.Hix2VitAttnArgs) != 48) @compileError("Hix2VitAttnArgs size mismatch");
    if (@sizeOf(abi.Hix2VitPoolArgs) != 40) @compileError("Hix2VitPoolArgs size mismatch");
    if (@sizeOf(abi.Hix2VitInjectArgs) != 40) @compileError("Hix2VitInjectArgs size mismatch");
    if (@sizeOf(abi.Hix2VitRgbToCellsArgs) != 40) @compileError("Hix2VitRgbToCellsArgs size mismatch");
    if (@sizeOf(abi.Hix2VitNv12ToCellsArgs) != 64) @compileError("Hix2VitNv12ToCellsArgs size mismatch");
}

pub const VisionKernels = struct {
    gather_patches: hal.KernelDesc,
    gemm: hal.KernelDesc,
    embed: hal.KernelDesc,
    layernorm: hal.KernelDesc,
    rope_tables: hal.KernelDesc,
    rope_qk: hal.KernelDesc,
    pool: hal.KernelDesc,
    attention: hal.KernelDesc,
    inject_embeds: hal.KernelDesc,
    rgb_to_cells: ?hal.KernelDesc = null,
    nv12_to_cells: ?hal.KernelDesc = null,
};

pub const VisionConfig = struct {
    dim: u32 = abi.HIX2_VIT_WIDTH,
    mlp_dim: u32 = abi.HIX2_VIT_MLP_DIM,
    proj_dim: u32 = abi.HIX2_VIT_PROJ_DIM,
    out_dim: u32 = 2304,
    num_layers: u32 = abi.HIX2_VIT_LAYERS,
    pos_grid: u32 = abi.HIX2_VIT_POS_GRID,
    eps: f32 = 1.0e-6,
    pixel_norm: u32 = abi.HIX2_VIT_PIXEL_CLIP_BF16,
};

pub const VisionPlan = struct {
    allocator: std.mem.Allocator,
    meta: [][4]i32,
    blk_prefix: []i32,
    num_tokens: u32,
    num_patches: u32,
    num_cells: u32,

    pub fn build(allocator: std.mem.Allocator, grids: []const [2]u32) !VisionPlan {
        const meta = try allocator.alloc([4]i32, grids.len);
        errdefer allocator.free(meta);
        const blk = try allocator.alloc(i32, grids.len + 1);
        errdefer allocator.free(blk);
        blk[0] = 0;

        var tok: u32 = 0;
        var patch: u32 = 0;
        for (grids, 0..) |g, i| {
            const rows = g[0];
            const cols = g[1];
            if (rows == 0 or cols == 0) return error.InvalidVisionGrid;
            meta[i] = .{ @intCast(rows), @intCast(cols), @intCast(tok), @intCast(patch) };
            const n_tok = 4 * rows * cols + 1;
            blk[i + 1] = blk[i] + @as(i32, @intCast((n_tok + 63) / 64));
            tok += n_tok;
            patch += 4 * rows * cols;
        }
        return .{
            .allocator = allocator,
            .meta = meta,
            .blk_prefix = blk,
            .num_tokens = tok,
            .num_patches = patch,
            .num_cells = patch / 4,
        };
    }

    pub fn deinit(self: *VisionPlan) void {
        self.allocator.free(self.meta);
        self.allocator.free(self.blk_prefix);
    }
};

const VitLayerHost = struct {
    ln1_w: []f32,
    ln1_b: []f32,
    qkv_w: []u16,
    qkv_b: []f32,
    o_w: []u16,
    o_b: []f32,
    ls1_gamma: []f32,
    ln2_w: []f32,
    ln2_b: []f32,
    fc_w: []u16,
    fc_b: []f32,
    proj_w: []u16,
    proj_b: []f32,
    ls2_gamma: []f32,
};

const VitLayerDevice = struct {
    ln1_w: u64,
    ln1_b: u64,
    qkv_w: u64,
    qkv_b: u64,
    o_w: u64,
    o_b: u64,
    ls1_gamma: u64,
    ln2_w: u64,
    ln2_b: u64,
    fc_w: u64,
    fc_b: u64,
    proj_w: u64,
    proj_b: u64,
    ls2_gamma: u64,
};

pub const VisionModel = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    cfg: VisionConfig,
    arena: ArenaMod.VramArena,
    layers_host: []VitLayerHost,
    layers_dev: []VitLayerDevice,

    patch_w_host: []u16,
    pos_emb_host: []f32,
    cls_host: []f32,
    ln_pre_w_host: []f32,
    ln_pre_b_host: []f32,
    proj_in_w_host: []u16,
    proj_out_w_host: []u16,
    inv_freq_host: [16]f32,

    patch_w_va: u64,
    pos_emb_va: u64,
    cls_va: u64,
    ln_pre_w_va: u64,
    ln_pre_b_va: u64,
    proj_in_w_va: u64,
    proj_out_w_va: u64,
    inv_freq_va: u64,

    // Scratch workspace resized for max_tokens
    max_cells: u32,
    max_images: u32,
    max_tokens: u32,
    cells_va: u64,
    patches_va: u64,
    emb_va: u64,
    h_va: u64,
    cs_va: u64,
    a_va: u64,
    qkv_va: u64,
    pooled_va: u64,
    z_va: u64,
    out_va: u64,
    meta_va: u64,
    blk_va: u64,

    pub fn initSynthetic(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        mem_kind: hal.MemKind,
        vcfg: VisionConfig,
        max_cells: u32,
        max_images: u32,
    ) !VisionModel {
        const d: usize = vcfg.dim;
        const m: usize = vcfg.mlp_dim;
        const pr: usize = vcfg.proj_dim;
        const od: usize = vcfg.out_dim;
        const g: usize = vcfg.pos_grid;
        const max_patches: usize = 4 * @as(usize, max_cells);
        const max_tok: usize = max_patches + max_images;

        const w_bytes: usize = d * abi.HIX2_VIT_PATCH_K_PAD * 2 +
            g * g * d * 4 + d * 4 * 3 +
            vcfg.num_layers * (3 * d * d * 2 + d * d * 2 + m * d * 2 * 2 + (7 * d + 3 * d + m) * 4) +
            pr * (4 * d) * 2 + od * pr * 2 + 128 * 1024;
        const act_bytes: usize =
            @as(usize, max_cells) * abi.HIX2_VIT_CELL * abi.HIX2_VIT_CELL * 3 * 2 +
            max_patches * abi.HIX2_VIT_PATCH_K_PAD * 2 +
            max_patches * d * 4 +
            max_tok * d * 4 +
            max_tok * 32 * 2 * 4 +
            max_tok * d * 2 +
            max_tok * @max(m, 3 * d) * 2 +
            max_patches * d * 2 +
            @as(usize, max_cells) * pr * 2 +
            @as(usize, max_cells) * od * 2 +
            16 * 1024 * 1024;

        var arena = try ArenaMod.VramArena.init(device, 0, w_bytes + act_bytes, mem_kind);
        errdefer arena.deinit(device);

        const patch_w_host = try allocator.alloc(u16, d * abi.HIX2_VIT_PATCH_K_PAD);
        errdefer allocator.free(patch_w_host);
        @memset(patch_w_host, 0);
        for (0..d) |r| {
            for (0..abi.HIX2_VIT_PATCH_K) |k| {
                const v = @sin(@as(f64, @floatFromInt(r * 13 + k * 7)) * 0.017) * 0.03;
                patch_w_host[r * abi.HIX2_VIT_PATCH_K_PAD + k] = layer0.f64ToF16Bits(v);
            }
        }
        const pos_emb_host = try allocator.alloc(f32, g * g * d);
        errdefer allocator.free(pos_emb_host);
        for (pos_emb_host, 0..) |*dst, idx| dst.* = @floatCast(@cos(@as(f64, @floatFromInt(idx)) * 0.011) * 0.05);

        const cls_host = try allocator.alloc(f32, d);
        errdefer allocator.free(cls_host);
        const ln_pre_w_host = try allocator.alloc(f32, d);
        errdefer allocator.free(ln_pre_w_host);
        const ln_pre_b_host = try allocator.alloc(f32, d);
        errdefer allocator.free(ln_pre_b_host);
        for (0..d) |i| {
            cls_host[i] = @floatCast(@sin(@as(f64, @floatFromInt(i)) * 0.13) * 0.05);
            ln_pre_w_host[i] = 1.0 + @as(f32, @floatCast(@sin(@as(f64, @floatFromInt(i)) * 0.07) * 0.04));
            ln_pre_b_host[i] = @floatCast(@cos(@as(f64, @floatFromInt(i)) * 0.09) * 0.01);
        }

        const proj_in_w_host = try allocator.alloc(u16, pr * (4 * d));
        errdefer allocator.free(proj_in_w_host);
        for (proj_in_w_host, 0..) |*dst, i| dst.* = layer0.f64ToF16Bits(@sin(@as(f64, @floatFromInt(i % 4099)) * 0.013) * 0.025);

        const proj_out_w_host = try allocator.alloc(u16, od * pr);
        errdefer allocator.free(proj_out_w_host);
        for (proj_out_w_host, 0..) |*dst, i| dst.* = layer0.f64ToF16Bits(@cos(@as(f64, @floatFromInt(i % 4099)) * 0.017) * 0.025);

        var inv_freq_host: [16]f32 = undefined;
        for (0..16) |q| {
            inv_freq_host[q] = @floatCast(std.math.pow(f64, 10000.0, -@as(f64, @floatFromInt(q)) / 16.0));
        }

        const patch_w_sl = try arena.allocUpload(device, std.mem.sliceAsBytes(patch_w_host), 128);
        const pos_sl = try arena.allocUpload(device, std.mem.sliceAsBytes(pos_emb_host), 128);
        const cls_sl = try arena.allocUpload(device, std.mem.sliceAsBytes(cls_host), 128);
        const lnp_w_sl = try arena.allocUpload(device, std.mem.sliceAsBytes(ln_pre_w_host), 128);
        const lnp_b_sl = try arena.allocUpload(device, std.mem.sliceAsBytes(ln_pre_b_host), 128);
        const pin_sl = try arena.allocUpload(device, std.mem.sliceAsBytes(proj_in_w_host), 128);
        const pout_sl = try arena.allocUpload(device, std.mem.sliceAsBytes(proj_out_w_host), 128);
        const inv_sl = try arena.allocUpload(device, std.mem.sliceAsBytes(&inv_freq_host), 128);

        const layers_host = try allocator.alloc(VitLayerHost, vcfg.num_layers);
        errdefer allocator.free(layers_host);
        const layers_dev = try allocator.alloc(VitLayerDevice, vcfg.num_layers);
        errdefer allocator.free(layers_dev);

        for (0..vcfg.num_layers) |l| {
            const mix = @as(f64, @floatFromInt(l + 1)) * 0.031;
            const lh = VitLayerHost{
                .ln1_w = try allocator.alloc(f32, d),
                .ln1_b = try allocator.alloc(f32, d),
                .qkv_w = try allocator.alloc(u16, 3 * d * d),
                .qkv_b = try allocator.alloc(f32, 3 * d),
                .o_w = try allocator.alloc(u16, d * d),
                .o_b = try allocator.alloc(f32, d),
                .ls1_gamma = try allocator.alloc(f32, d),
                .ln2_w = try allocator.alloc(f32, d),
                .ln2_b = try allocator.alloc(f32, d),
                .fc_w = try allocator.alloc(u16, m * d),
                .fc_b = try allocator.alloc(f32, m),
                .proj_w = try allocator.alloc(u16, d * m),
                .proj_b = try allocator.alloc(f32, d),
                .ls2_gamma = try allocator.alloc(f32, d),
            };
            for (0..d) |i| {
                const fi: f64 = @floatFromInt(i);
                lh.ln1_w[i] = 1.0 + @as(f32, @floatCast(@sin(fi * 0.03 + mix) * 0.03));
                lh.ln1_b[i] = @floatCast(@cos(fi * 0.05 + mix) * 0.01);
                lh.o_b[i] = @floatCast(@sin(fi * 0.07 + mix) * 0.01);
                lh.ls1_gamma[i] = 0.2;
                lh.ln2_w[i] = 1.0 + @as(f32, @floatCast(@cos(fi * 0.04 + mix) * 0.03));
                lh.ln2_b[i] = @floatCast(@sin(fi * 0.06 + mix) * 0.01);
                lh.proj_b[i] = @floatCast(@cos(fi * 0.08 + mix) * 0.01);
                lh.ls2_gamma[i] = 0.2;
            }
            for (lh.qkv_b, 0..) |*dst, i| dst.* = @floatCast(@sin(@as(f64, @floatFromInt(i)) * 0.02 + mix) * 0.01);
            for (lh.fc_b, 0..) |*dst, i| dst.* = @floatCast(@cos(@as(f64, @floatFromInt(i)) * 0.02 + mix) * 0.01);
            for (lh.qkv_w, 0..) |*dst, i| dst.* = layer0.f64ToF16Bits(@sin(@as(f64, @floatFromInt(i % 2049)) * 0.019 + mix) * 0.03);
            for (lh.o_w, 0..) |*dst, i| dst.* = layer0.f64ToF16Bits(@cos(@as(f64, @floatFromInt(i % 2049)) * 0.023 + mix) * 0.03);
            for (lh.fc_w, 0..) |*dst, i| dst.* = layer0.f64ToF16Bits(@sin(@as(f64, @floatFromInt(i % 3071)) * 0.017 + mix) * 0.025);
            for (lh.proj_w, 0..) |*dst, i| dst.* = layer0.f64ToF16Bits(@cos(@as(f64, @floatFromInt(i % 3071)) * 0.021 + mix) * 0.025);

            layers_host[l] = lh;
            layers_dev[l] = .{
                .ln1_w = (try arena.allocUpload(device, std.mem.sliceAsBytes(lh.ln1_w), 128)).va,
                .ln1_b = (try arena.allocUpload(device, std.mem.sliceAsBytes(lh.ln1_b), 128)).va,
                .qkv_w = (try arena.allocUpload(device, std.mem.sliceAsBytes(lh.qkv_w), 128)).va,
                .qkv_b = (try arena.allocUpload(device, std.mem.sliceAsBytes(lh.qkv_b), 128)).va,
                .o_w = (try arena.allocUpload(device, std.mem.sliceAsBytes(lh.o_w), 128)).va,
                .o_b = (try arena.allocUpload(device, std.mem.sliceAsBytes(lh.o_b), 128)).va,
                .ls1_gamma = (try arena.allocUpload(device, std.mem.sliceAsBytes(lh.ls1_gamma), 128)).va,
                .ln2_w = (try arena.allocUpload(device, std.mem.sliceAsBytes(lh.ln2_w), 128)).va,
                .ln2_b = (try arena.allocUpload(device, std.mem.sliceAsBytes(lh.ln2_b), 128)).va,
                .fc_w = (try arena.allocUpload(device, std.mem.sliceAsBytes(lh.fc_w), 128)).va,
                .fc_b = (try arena.allocUpload(device, std.mem.sliceAsBytes(lh.fc_b), 128)).va,
                .proj_w = (try arena.allocUpload(device, std.mem.sliceAsBytes(lh.proj_w), 128)).va,
                .proj_b = (try arena.allocUpload(device, std.mem.sliceAsBytes(lh.proj_b), 128)).va,
                .ls2_gamma = (try arena.allocUpload(device, std.mem.sliceAsBytes(lh.ls2_gamma), 128)).va,
            };
        }

        const cells_sl = try arena.alloc(@as(usize, max_cells) * abi.HIX2_VIT_CELL * abi.HIX2_VIT_CELL * 3 * 2, 128);
        const patches_sl = try arena.alloc(max_patches * abi.HIX2_VIT_PATCH_K_PAD * 2, 128);
        const emb_sl = try arena.alloc(max_patches * d * 4, 128);
        const h_sl = try arena.alloc(max_tok * d * 4, 128);
        const cs_sl = try arena.alloc(max_tok * 32 * 2 * 4, 128);
        const a_sl = try arena.alloc(max_tok * d * 2, 128);
        const qkv_sl = try arena.alloc(max_tok * @max(m, 3 * d) * 2, 128);
        const pooled_sl = try arena.alloc(max_patches * d * 2, 128);
        const z_sl = try arena.alloc(@as(usize, max_cells) * pr * 2, 128);
        const out_sl = try arena.alloc(@as(usize, max_cells) * od * 2, 128);
        const meta_sl = try arena.alloc(@as(usize, max_images) * 4 * 4, 128);
        const blk_sl = try arena.alloc((@as(usize, max_images) + 1) * 4, 128);

        return .{
            .allocator = allocator,
            .device = device,
            .cfg = vcfg,
            .arena = arena,
            .layers_host = layers_host,
            .layers_dev = layers_dev,
            .patch_w_host = patch_w_host,
            .pos_emb_host = pos_emb_host,
            .cls_host = cls_host,
            .ln_pre_w_host = ln_pre_w_host,
            .ln_pre_b_host = ln_pre_b_host,
            .proj_in_w_host = proj_in_w_host,
            .proj_out_w_host = proj_out_w_host,
            .inv_freq_host = inv_freq_host,
            .patch_w_va = patch_w_sl.va,
            .pos_emb_va = pos_sl.va,
            .cls_va = cls_sl.va,
            .ln_pre_w_va = lnp_w_sl.va,
            .ln_pre_b_va = lnp_b_sl.va,
            .proj_in_w_va = pin_sl.va,
            .proj_out_w_va = pout_sl.va,
            .inv_freq_va = inv_sl.va,
            .max_cells = max_cells,
            .max_images = max_images,
            .max_tokens = @intCast(max_tok),
            .cells_va = cells_sl.va,
            .patches_va = patches_sl.va,
            .emb_va = emb_sl.va,
            .h_va = h_sl.va,
            .cs_va = cs_sl.va,
            .a_va = a_sl.va,
            .qkv_va = qkv_sl.va,
            .pooled_va = pooled_sl.va,
            .z_va = z_sl.va,
            .out_va = out_sl.va,
            .meta_va = meta_sl.va,
            .blk_va = blk_sl.va,
        };
    }

    /// Loads real 23-layer Inkling-2-Mini ViT weights from `.hix2pack` (`pos_grid = 32`, `eps = 1e-5`)
    /// and frees host staging buffers immediately after upload.
    pub fn initFromPack(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        mem_kind: hal.MemKind,
        stream: *hix2pack.Hix2PackStream,
        max_cells: u32,
        max_images: u32,
    ) !VisionModel {
        const vcfg = VisionConfig{
            .dim = 1024,
            .mlp_dim = 4096,
            .proj_dim = 4096,
            .out_dim = 2304,
            .num_layers = 23,
            .pos_grid = 32,
            .eps = 1.0e-5,
            .pixel_norm = abi.HIX2_VIT_PIXEL_EXACT,
        };
        const d: usize = vcfg.dim;
        const m: usize = vcfg.mlp_dim;
        const pr: usize = vcfg.proj_dim;
        const od: usize = vcfg.out_dim;
        const max_patches: usize = 4 * @as(usize, max_cells);
        const max_tok: usize = max_patches + max_images;

        var w_bytes: usize = 128 * 1024;
        for (stream.entries) |e| {
            if (std.mem.startsWith(u8, e.name, "vis.")) {
                w_bytes += std.mem.alignForward(usize, @intCast(e.byte_len), 128) + 256;
            }
        }
        const act_bytes: usize =
            @as(usize, max_cells) * abi.HIX2_VIT_CELL * abi.HIX2_VIT_CELL * 3 * 2 +
            max_patches * abi.HIX2_VIT_PATCH_K_PAD * 2 +
            max_patches * d * 4 +
            max_tok * d * 4 +
            max_tok * 32 * 2 * 4 +
            max_tok * d * 2 +
            max_tok * @max(m, 3 * d) * 2 +
            max_patches * d * 2 +
            @as(usize, max_cells) * pr * 2 +
            @as(usize, max_cells) * od * 2 +
            16 * 1024 * 1024;

        var arena = try ArenaMod.VramArena.init(device, 0, w_bytes + act_bytes, mem_kind);
        errdefer arena.deinit(device);

        const uploadVisEntry = struct {
            fn go(al: std.mem.Allocator, dev: hal.DeviceHAL, ar: *ArenaMod.VramArena, strm: *hix2pack.Hix2PackStream, name: []const u8) !u64 {
                const b = try strm.readEntryAlloc(al, name);
                defer al.free(b);
                return (try ar.allocUpload(dev, b, 128)).va;
            }
        }.go;

        var inv_freq_host: [16]f32 = undefined;
        for (0..16) |q| {
            inv_freq_host[q] = @floatCast(std.math.pow(f64, 10000.0, -@as(f64, @floatFromInt(q)) / 16.0));
        }

        const patch_w_va = try uploadVisEntry(allocator, device, &arena, stream, "vis.patch_w");
        const pos_emb_va = try uploadVisEntry(allocator, device, &arena, stream, "vis.pos_emb");
        const cls_va = try uploadVisEntry(allocator, device, &arena, stream, "vis.cls");
        const ln_pre_w_va = try uploadVisEntry(allocator, device, &arena, stream, "vis.ln_pre_w");
        const ln_pre_b_va = try uploadVisEntry(allocator, device, &arena, stream, "vis.ln_pre_b");
        const proj_in_w_va = try uploadVisEntry(allocator, device, &arena, stream, "vis.proj_in_w");
        const proj_out_w_va = try uploadVisEntry(allocator, device, &arena, stream, "vis.proj_out_w");
        const inv_sl = try arena.allocUpload(device, std.mem.sliceAsBytes(&inv_freq_host), 128);

        const layers_dev = try allocator.alloc(VitLayerDevice, vcfg.num_layers);
        errdefer allocator.free(layers_dev);
        var kbuf: [96]u8 = undefined;
        for (0..vcfg.num_layers) |l| {
            layers_dev[l] = .{
                .ln1_w = try uploadVisEntry(allocator, device, &arena, stream, try std.fmt.bufPrint(&kbuf, "vis.L{d}.ln1_w", .{l})),
                .ln1_b = try uploadVisEntry(allocator, device, &arena, stream, try std.fmt.bufPrint(&kbuf, "vis.L{d}.ln1_b", .{l})),
                .qkv_w = try uploadVisEntry(allocator, device, &arena, stream, try std.fmt.bufPrint(&kbuf, "vis.L{d}.qkv_w", .{l})),
                .qkv_b = try uploadVisEntry(allocator, device, &arena, stream, try std.fmt.bufPrint(&kbuf, "vis.L{d}.qkv_b", .{l})),
                .o_w = try uploadVisEntry(allocator, device, &arena, stream, try std.fmt.bufPrint(&kbuf, "vis.L{d}.o_w", .{l})),
                .o_b = try uploadVisEntry(allocator, device, &arena, stream, try std.fmt.bufPrint(&kbuf, "vis.L{d}.o_b", .{l})),
                .ls1_gamma = try uploadVisEntry(allocator, device, &arena, stream, try std.fmt.bufPrint(&kbuf, "vis.L{d}.ls1_gamma", .{l})),
                .ln2_w = try uploadVisEntry(allocator, device, &arena, stream, try std.fmt.bufPrint(&kbuf, "vis.L{d}.ln2_w", .{l})),
                .ln2_b = try uploadVisEntry(allocator, device, &arena, stream, try std.fmt.bufPrint(&kbuf, "vis.L{d}.ln2_b", .{l})),
                .fc_w = try uploadVisEntry(allocator, device, &arena, stream, try std.fmt.bufPrint(&kbuf, "vis.L{d}.fc_w", .{l})),
                .fc_b = try uploadVisEntry(allocator, device, &arena, stream, try std.fmt.bufPrint(&kbuf, "vis.L{d}.fc_b", .{l})),
                .proj_w = try uploadVisEntry(allocator, device, &arena, stream, try std.fmt.bufPrint(&kbuf, "vis.L{d}.proj_w", .{l})),
                .proj_b = try uploadVisEntry(allocator, device, &arena, stream, try std.fmt.bufPrint(&kbuf, "vis.L{d}.proj_b", .{l})),
                .ls2_gamma = try uploadVisEntry(allocator, device, &arena, stream, try std.fmt.bufPrint(&kbuf, "vis.L{d}.ls2_gamma", .{l})),
            };
        }

        const cells_sl = try arena.alloc(@as(usize, max_cells) * abi.HIX2_VIT_CELL * abi.HIX2_VIT_CELL * 3 * 2, 128);
        const patches_sl = try arena.alloc(max_patches * abi.HIX2_VIT_PATCH_K_PAD * 2, 128);
        const emb_sl = try arena.alloc(max_patches * d * 4, 128);
        const h_sl = try arena.alloc(max_tok * d * 4, 128);
        const cs_sl = try arena.alloc(max_tok * 32 * 2 * 4, 128);
        const a_sl = try arena.alloc(max_tok * d * 2, 128);
        const qkv_sl = try arena.alloc(max_tok * @max(m, 3 * d) * 2, 128);
        const pooled_sl = try arena.alloc(max_patches * d * 2, 128);
        const z_sl = try arena.alloc(@as(usize, max_cells) * pr * 2, 128);
        const out_sl = try arena.alloc(@as(usize, max_cells) * od * 2, 128);
        const meta_sl = try arena.alloc(@as(usize, max_images) * 4 * 4, 128);
        const blk_sl = try arena.alloc((@as(usize, max_images) + 1) * 4, 128);

        return .{
            .allocator = allocator,
            .device = device,
            .cfg = vcfg,
            .arena = arena,
            .layers_host = &.{},
            .layers_dev = layers_dev,
            .patch_w_host = &.{},
            .pos_emb_host = &.{},
            .cls_host = &.{},
            .ln_pre_w_host = &.{},
            .ln_pre_b_host = &.{},
            .proj_in_w_host = &.{},
            .proj_out_w_host = &.{},
            .inv_freq_host = inv_freq_host,
            .patch_w_va = patch_w_va,
            .pos_emb_va = pos_emb_va,
            .cls_va = cls_va,
            .ln_pre_w_va = ln_pre_w_va,
            .ln_pre_b_va = ln_pre_b_va,
            .proj_in_w_va = proj_in_w_va,
            .proj_out_w_va = proj_out_w_va,
            .inv_freq_va = inv_sl.va,
            .max_cells = max_cells,
            .max_images = max_images,
            .max_tokens = @intCast(max_tok),
            .cells_va = cells_sl.va,
            .patches_va = patches_sl.va,
            .emb_va = emb_sl.va,
            .h_va = h_sl.va,
            .cs_va = cs_sl.va,
            .a_va = a_sl.va,
            .qkv_va = qkv_sl.va,
            .pooled_va = pooled_sl.va,
            .z_va = z_sl.va,
            .out_va = out_sl.va,
            .meta_va = meta_sl.va,
            .blk_va = blk_sl.va,
        };
    }

    pub fn deinit(self: *VisionModel) void {
        for (self.layers_host) |lh| {
            self.allocator.free(lh.ln1_w);
            self.allocator.free(lh.ln1_b);
            self.allocator.free(lh.qkv_w);
            self.allocator.free(lh.qkv_b);
            self.allocator.free(lh.o_w);
            self.allocator.free(lh.o_b);
            self.allocator.free(lh.ls1_gamma);
            self.allocator.free(lh.ln2_w);
            self.allocator.free(lh.ln2_b);
            self.allocator.free(lh.fc_w);
            self.allocator.free(lh.fc_b);
            self.allocator.free(lh.proj_w);
            self.allocator.free(lh.proj_b);
            self.allocator.free(lh.ls2_gamma);
        }
        if (self.layers_host.len > 0) self.allocator.free(self.layers_host);
        if (self.layers_dev.len > 0) self.allocator.free(self.layers_dev);
        if (self.patch_w_host.len > 0) self.allocator.free(self.patch_w_host);
        if (self.pos_emb_host.len > 0) self.allocator.free(self.pos_emb_host);
        if (self.cls_host.len > 0) self.allocator.free(self.cls_host);
        if (self.ln_pre_w_host.len > 0) self.allocator.free(self.ln_pre_w_host);
        if (self.ln_pre_b_host.len > 0) self.allocator.free(self.ln_pre_b_host);
        if (self.proj_in_w_host.len > 0) self.allocator.free(self.proj_in_w_host);
        if (self.proj_out_w_host.len > 0) self.allocator.free(self.proj_out_w_host);
        self.arena.deinit(self.device);
    }

    pub fn uploadSliceAt(self: *const VisionModel, va: u64, bytes: []const u8) !void {
        const off: usize = @intCast(va - self.arena.buf.va);
        try self.device.copyH2D(self.arena.buf, off, bytes);
    }

    pub fn downloadSliceAt(self: *const VisionModel, dst: []u8, va: u64) !void {
        const off: usize = @intCast(va - self.arena.buf.va);
        try self.device.copyD2H(dst, self.arena.buf, off);
    }

    fn launchGemm(
        self: *const VisionModel,
        q: hal.QueueHandle,
        k: hal.KernelDesc,
        a_va: u64,
        w_va: u64,
        c_va: u64,
        bias_va: u64,
        gamma_va: u64,
        res_va: u64,
        m_rows: u32,
        n_cols: u32,
        k_cols: u32,
        epi: u32,
    ) !void {
        const ntm = (m_rows + 63) / 64;
        const ntn = (n_cols + 127) / 128;
        const args = abi.Hix2VitGemmArgs{
            .a_va = a_va,
            .w_va = w_va,
            .c_va = c_va,
            .bias_va = bias_va,
            .gamma_va = gamma_va,
            .res_va = res_va,
            .m = m_rows,
            .n = n_cols,
            .k = k_cols,
            .lda = k_cols,
            .ldw = k_cols,
            .ldc = n_cols,
            .epilogue = epi,
            .pad = 0,
        };
        try self.device.submitKernel(q, k, .{ ntm * ntn, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null);
    }

    pub fn uploadPlanTables(self: *const VisionModel, plan: *const VisionPlan) !void {
        try self.uploadSliceAt(self.meta_va, std.mem.sliceAsBytes(plan.meta));
        try self.uploadSliceAt(self.blk_va, std.mem.sliceAsBytes(plan.blk_prefix));
    }

    pub fn uploadInputs(
        self: *const VisionModel,
        pixels_f16: []const u16,
        plan: *const VisionPlan,
    ) !void {
        try self.uploadSliceAt(self.cells_va, std.mem.sliceAsBytes(pixels_f16));
        try self.uploadPlanTables(plan);
    }

    pub fn packRgbToCellsAsync(
        self: *const VisionModel,
        vit_q: hal.QueueHandle,
        k: VisionKernels,
        rgb_va: u64,
        width: u32,
        height: u32,
        stride_px: u32,
        cell_base: u32,
        rows: u32,
        cols: u32,
        done_sig: ?*hal.Signal,
    ) !void {
        const kern = k.rgb_to_cells orelse return error.KernelNotFound;
        const args = abi.Hix2VitRgbToCellsArgs{
            .rgb_va = rgb_va,
            .cells_va = self.cells_va,
            .width = width,
            .height = height,
            .stride_px = stride_px,
            .cell_base = cell_base,
            .rows = rows,
            .cols = cols,
        };
        try self.device.submitKernel(vit_q, kern, .{ rows * cols, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), done_sig);
    }

    pub fn packNv12ToCellsAsync(
        self: *const VisionModel,
        vit_q: hal.QueueHandle,
        k: VisionKernels,
        y_va: u64,
        uv_va: u64,
        width: u32,
        height: u32,
        y_pitch: u32,
        uv_pitch: u32,
        is_gray: bool,
        cell_base: u32,
        rows: u32,
        cols: u32,
        done_sig: ?*hal.Signal,
    ) !void {
        const kern = k.nv12_to_cells orelse return error.KernelNotFound;
        const args = abi.Hix2VitNv12ToCellsArgs{
            .y_va = y_va,
            .uv_va = uv_va,
            .cells_va = self.cells_va,
            .width = width,
            .height = height,
            .y_pitch = y_pitch,
            .uv_pitch = uv_pitch,
            .cell_base = cell_base,
            .rows = rows,
            .cols = cols,
            .is_gray = if (is_gray) 1 else 0,
            .pad = 0,
        };
        try self.device.submitKernel(vit_q, kern, .{ rows * cols, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), done_sig);
    }

    /// Launches the entire 23-block ViT pipeline on `vit_q` (Async MEC Queue 1),
    /// assuming inputs were already uploaded via `uploadInputs`.
    pub fn encodeDeviceAsync(
        self: *const VisionModel,
        vit_q: hal.QueueHandle,
        k: VisionKernels,
        plan: *const VisionPlan,
        done_sig: ?*hal.Signal,
    ) !void {

        const t_tok = plan.num_tokens;
        const p_patches = plan.num_patches;
        const c_cells = plan.num_cells;
        const d = self.cfg.dim;
        const heads = d / abi.HIX2_VIT_HEAD_DIM;
        const kLog2e: f32 = 1.4426950408889634;
        const attn_scale: f32 = kLog2e / 8.0;

        // 1. Gather patches
        const n_vec: u64 = @as(u64, p_patches) * (abi.HIX2_VIT_PATCH_K_PAD / 4);
        const g_args = abi.Hix2VitGatherArgs{
            .raw_va = self.cells_va,
            .out_va = self.patches_va,
            .n_vec = n_vec,
            .kpad = abi.HIX2_VIT_PATCH_K_PAD,
            .mode = self.cfg.pixel_norm,
        };
        try self.device.submitKernel(vit_q, k.gather_patches, .{ @intCast((n_vec + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&g_args), null);

        // 2. Patch embedding GEMM (EP=F32)
        try self.launchGemm(vit_q, k.gemm, self.patches_va, self.patch_w_va, self.emb_va, 0, 0, 0, p_patches, d, abi.HIX2_VIT_PATCH_K_PAD, abi.HIX2_VIT_EPI_F32);

        // 3. Bilinear pos emb + CLS + ln_pre
        const e_args = abi.Hix2VitEmbedArgs{
            .emb_va = self.emb_va,
            .pos_va = self.pos_emb_va,
            .cls_va = self.cls_va,
            .ln_w_va = self.ln_pre_w_va,
            .ln_b_va = self.ln_pre_b_va,
            .meta_va = self.meta_va,
            .h_va = self.h_va,
            .n_img = @intCast(plan.meta.len),
            .t_tokens = t_tok,
            .dim = d,
            .grid = self.cfg.pos_grid,
            .eps = self.cfg.eps,
            .pad = 0,
        };
        try self.device.submitKernel(vit_q, k.embed, .{ (t_tok + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&e_args), null);

        // 4. Axial 2-D RoPE tables
        const r_args = abi.Hix2VitRopeTablesArgs{
            .meta_va = self.meta_va,
            .inv_freq_va = self.inv_freq_va,
            .cs_va = self.cs_va,
            .n_img = @intCast(plan.meta.len),
            .t_tokens = t_tok,
        };
        try self.device.submitKernel(vit_q, k.rope_tables, .{ (t_tok * 32 + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&r_args), null);

        const nq_total: u32 = @intCast(plan.blk_prefix[plan.meta.len]);
        const rope_pairs: u32 = t_tok * (d / 2);

        // 5. Transformer blocks
        for (self.layers_dev) |ld| {
            const ln1_args = abi.Hix2VitLayerNormArgs{
                .h_va = self.h_va,
                .w_va = ld.ln1_w,
                .b_va = ld.ln1_b,
                .out_va = self.a_va,
                .rows = t_tok,
                .dim = d,
                .eps = self.cfg.eps,
                .pad = 0,
            };
            try self.device.submitKernel(vit_q, k.layernorm, .{ (t_tok + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ln1_args), null);

            try self.launchGemm(vit_q, k.gemm, self.a_va, ld.qkv_w, self.qkv_va, ld.qkv_b, 0, 0, t_tok, 3 * d, d, abi.HIX2_VIT_EPI_F16_BIAS);

            const rq_args = abi.Hix2VitRopeQkArgs{
                .qkv_va = self.qkv_va,
                .cs_va = self.cs_va,
                .t_tokens = t_tok,
                .dim = d,
            };
            try self.device.submitKernel(vit_q, k.rope_qk, .{ (rope_pairs + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&rq_args), null);

            const attn_args = abi.Hix2VitAttnArgs{
                .qkv_va = self.qkv_va,
                .out_va = self.a_va,
                .meta_va = self.meta_va,
                .blk_prefix_va = self.blk_va,
                .n_img = @intCast(plan.meta.len),
                .nq_total = nq_total,
                .dim = d,
                .scale = attn_scale,
            };
            try self.device.submitKernel(vit_q, k.attention, .{ heads * nq_total, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&attn_args), null);

            try self.launchGemm(vit_q, k.gemm, self.a_va, ld.o_w, self.h_va, ld.o_b, ld.ls1_gamma, self.h_va, t_tok, d, d, abi.HIX2_VIT_EPI_RESIDUAL);

            const ln2_args = abi.Hix2VitLayerNormArgs{
                .h_va = self.h_va,
                .w_va = ld.ln2_w,
                .b_va = ld.ln2_b,
                .out_va = self.a_va,
                .rows = t_tok,
                .dim = d,
                .eps = self.cfg.eps,
                .pad = 0,
            };
            try self.device.submitKernel(vit_q, k.layernorm, .{ (t_tok + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ln2_args), null);

            try self.launchGemm(vit_q, k.gemm, self.a_va, ld.fc_w, self.qkv_va, ld.fc_b, 0, 0, t_tok, self.cfg.mlp_dim, d, abi.HIX2_VIT_EPI_F16_BIAS_GELU);
            try self.launchGemm(vit_q, k.gemm, self.qkv_va, ld.proj_w, self.h_va, ld.proj_b, ld.ls2_gamma, self.h_va, t_tok, d, self.cfg.mlp_dim, abi.HIX2_VIT_EPI_RESIDUAL);
        }

        // 6. Pool (strip CLS) -> 2x2 merger -> projector
        const p_args = abi.Hix2VitPoolArgs{
            .h_va = self.h_va,
            .meta_va = self.meta_va,
            .out_va = self.pooled_va,
            .n_img = @intCast(plan.meta.len),
            .t_tokens = t_tok,
            .dim = d,
            .pad = 0,
        };
        try self.device.submitKernel(vit_q, k.pool, .{ (t_tok + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&p_args), null);

        try self.launchGemm(vit_q, k.gemm, self.pooled_va, self.proj_in_w_va, self.z_va, 0, 0, 0, c_cells, self.cfg.proj_dim, 4 * d, abi.HIX2_VIT_EPI_F16_GELU);

        // Final kernel signals done_sig on vit_q!
        const ntm = (c_cells + 63) / 64;
        const ntn = (self.cfg.out_dim + 127) / 128;
        const final_args = abi.Hix2VitGemmArgs{
            .a_va = self.z_va,
            .w_va = self.proj_out_w_va,
            .c_va = self.out_va,
            .bias_va = 0,
            .gamma_va = 0,
            .res_va = 0,
            .m = c_cells,
            .n = self.cfg.out_dim,
            .k = self.cfg.proj_dim,
            .lda = self.cfg.proj_dim,
            .ldw = self.cfg.proj_dim,
            .ldc = self.cfg.out_dim,
            .epilogue = abi.HIX2_VIT_EPI_F16,
            .pad = 0,
        };
        try self.device.submitKernel(vit_q, k.gemm, .{ ntm * ntn, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&final_args), done_sig);
    }

    pub fn encodeAsync(
        self: *const VisionModel,
        vit_q: hal.QueueHandle,
        k: VisionKernels,
        pixels_f16: []const u16,
        plan: *const VisionPlan,
        done_sig: ?*hal.Signal,
    ) !void {
        try self.uploadInputs(pixels_f16, plan);
        try self.encodeDeviceAsync(vit_q, k, plan, done_sig);
    }
};

// ---------------------------------------------------------------------------
// CPU FP64 Reference Oracle (exact pixel norms + ViT blocks + merger + projector)
// ---------------------------------------------------------------------------

fn roundBf16F64(x_in: f32) f64 {
    var u: u32 = @bitCast(x_in);
    u +%= 0x7fff +% ((u >> 16) & 1);
    const f: f32 = @bitCast(u & 0xffff_0000);
    return @floatCast(f);
}

fn evalLayerNormF64(row: []const f64, w: []const f32, b: []const f32, eps: f64, out: []f64) void {
    var sum: f64 = 0.0;
    for (row) |v| sum += v;
    const mean = sum / @as(f64, @floatFromInt(row.len));
    var var_sum: f64 = 0.0;
    for (row) |v| {
        const d = v - mean;
        var_sum += d * d;
    }
    const rstd = 1.0 / @sqrt(var_sum / @as(f64, @floatFromInt(row.len)) + eps);
    for (0..row.len) |i| {
        out[i] = (row[i] - mean) * rstd * @as(f64, w[i]) + @as(f64, b[i]);
    }
}

fn evalGemmF64(a: []const f64, w_f16: []const u16, bias: ?[]const f32, m_rows: usize, n_cols: usize, k_cols: usize, out: []f64) void {
    for (0..m_rows) |r| {
        for (0..n_cols) |c| {
            var acc: f64 = if (bias) |b| b[c] else 0.0;
            for (0..k_cols) |k| {
                const wv: f64 = @floatCast(@as(f16, @bitCast(w_f16[c * k_cols + k])));
                acc += a[r * k_cols + k] * wv;
            }
            out[r * n_cols + c] = acc;
        }
    }
}

fn geluF64(x: f64) f64 {
    return 0.5 * x * (1.0 + std.math.tanh(@sqrt(2.0 / std.math.pi) * (x + 0.044715 * x * x * x)));
}

fn erfApproxF64(x_in: f64) f64 {
    // Abramowitz & Stegun 7.1.26 (< 1.5e-7 max error)
    const sign: f64 = if (x_in < 0) -1.0 else 1.0;
    const x = @abs(x_in);
    const t = 1.0 / (1.0 + 0.3275911 * x);
    const poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    return sign * (1.0 - poly * @exp(-x * x));
}

fn geluErfF64(x: f64) f64 {
    _ = geluF64(0.0);
    return 0.5 * x * (1.0 + erfApproxF64(x * 0.70710678118654752440));
}

pub fn evalVisionCpuF64(
    allocator: std.mem.Allocator,
    vm: *const VisionModel,
    pixels_f16: []const u16,
    plan: *const VisionPlan,
    out_f16: []u16,
) !void {
    const d: usize = vm.cfg.dim;
    const m: usize = vm.cfg.mlp_dim;
    const pr: usize = vm.cfg.proj_dim;
    const od: usize = vm.cfg.out_dim;
    const g: usize = vm.cfg.pos_grid;
    const p_patches: usize = plan.num_patches;
    const t_tok: usize = plan.num_tokens;
    const c_cells: usize = plan.num_cells;
    const heads = d / abi.HIX2_VIT_HEAD_DIM;

    const mean_tbl = [3]f32{ 0.48145466, 0.4578275, 0.40821073 };
    const std_tbl = [3]f32{ 0.26862954, 0.26130258, 0.27577711 };

    const patches = try allocator.alloc(f64, p_patches * abi.HIX2_VIT_PATCH_K_PAD);
    defer allocator.free(patches);
    @memset(patches, 0.0);

    for (0..p_patches) |row| {
        const cell = row >> 2;
        const sub = row & 3;
        for (0..abi.HIX2_VIT_PATCH_K) |k| {
            const r = k / 60;
            const kk = k - r * 60;
            const py = (sub >> 1) * 20 + r;
            const px_base = (sub & 1) * 20;
            const px = px_base + kk / 3;
            const ch = kk % 3;
            const raw: f32 = @floatCast(@as(f16, @bitCast(pixels_f16[(cell * 40 + py) * 120 + px * 3 + ch])));
            const val: f64 = if (vm.cfg.pixel_norm == abi.HIX2_VIT_PIXEL_EXACT)
                @as(f64, @as(f16, @floatCast((2.0 * raw - 255.0) / 255.0)))
            else blk: {
                const clip = roundBf16F64((raw / 255.0 - mean_tbl[ch]) / std_tbl[ch]);
                const pe = @as(f32, @floatCast(2.0 * (clip * @as(f64, std_tbl[ch]) + @as(f64, mean_tbl[ch])) - 1.0));
                break :blk roundBf16F64(pe);
            };
            patches[row * abi.HIX2_VIT_PATCH_K_PAD + k] = val;
        }
    }

    const emb = try allocator.alloc(f64, p_patches * d);
    defer allocator.free(emb);
    evalGemmF64(patches, vm.patch_w_host, null, p_patches, d, abi.HIX2_VIT_PATCH_K_PAD, emb);

    const h = try allocator.alloc(f64, t_tok * d);
    defer allocator.free(h);
    const tmp_row = try allocator.alloc(f64, d);
    defer allocator.free(tmp_row);

    for (plan.meta) |meta_img| {
        const rows: usize = @intCast(meta_img[0]);
        const cols: usize = @intCast(meta_img[1]);
        const tok0: usize = @intCast(meta_img[2]);
        const patch0: usize = @intCast(meta_img[3]);
        const l_img = 4 * rows * cols + 1;
        for (0..l_img) |j| {
            if (j == 0) {
                for (0..d) |c| tmp_row[c] = vm.cls_host[c];
            } else {
                const jp = j - 1;
                const cell = jp >> 2;
                const sub = jp & 3;
                const py = 2 * (cell / cols) + (sub >> 1);
                const px = 2 * (cell % cols) + (sub & 1);
                const sy = @max((@as(f64, @floatFromInt(py)) + 0.5) * (@as(f64, @floatFromInt(g)) / @as(f64, @floatFromInt(2 * rows))) - 0.5, 0.0);
                const sx = @max((@as(f64, @floatFromInt(px)) + 0.5) * (@as(f64, @floatFromInt(g)) / @as(f64, @floatFromInt(2 * cols))) - 0.5, 0.0);
                const y0 = @min(@as(usize, @intFromFloat(@floor(sy))), g - 1);
                const x0 = @min(@as(usize, @intFromFloat(@floor(sx))), g - 1);
                const y1 = @min(y0 + 1, g - 1);
                const x1 = @min(x0 + 1, g - 1);
                const ly = sy - @as(f64, @floatFromInt(y0));
                const lx = sx - @as(f64, @floatFromInt(x0));
                const hy = 1.0 - ly;
                const hx = 1.0 - lx;
                for (0..d) |c| {
                    const p00 = vm.pos_emb_host[(y0 * g + x0) * d + c];
                    const p01 = vm.pos_emb_host[(y0 * g + x1) * d + c];
                    const p10 = vm.pos_emb_host[(y1 * g + x0) * d + c];
                    const p11 = vm.pos_emb_host[(y1 * g + x1) * d + c];
                    tmp_row[c] = emb[(patch0 + jp) * d + c] + (hy * (hx * p00 + lx * p01) + ly * (hx * p10 + lx * p11));
                }
            }
            evalLayerNormF64(tmp_row, vm.ln_pre_w_host, vm.ln_pre_b_host, vm.cfg.eps, h[(tok0 + j) * d ..][0..d]);
        }
    }

    const a = try allocator.alloc(f64, t_tok * d);
    defer allocator.free(a);
    const qkv = try allocator.alloc(f64, t_tok * @max(m, 3 * d));
    defer allocator.free(qkv);
    const attn_tmp = try allocator.alloc(f64, t_tok * d);
    defer allocator.free(attn_tmp);
    const cos_tbl = try allocator.alloc(f64, t_tok * 32);
    defer allocator.free(cos_tbl);
    const sin_tbl = try allocator.alloc(f64, t_tok * 32);
    defer allocator.free(sin_tbl);

    for (plan.meta) |meta_img| {
        const rows: usize = @intCast(meta_img[0]);
        const cols: usize = @intCast(meta_img[1]);
        const tok0: usize = @intCast(meta_img[2]);
        const l_img = 4 * rows * cols + 1;
        for (0..l_img) |j| {
            var yv: f64 = 0.0;
            var xv: f64 = 0.0;
            if (j > 0) {
                const jp = j - 1;
                const cell = jp >> 2;
                const sub = jp & 3;
                yv = @floatFromInt(2 * (cell / cols) + (sub >> 1) + 1);
                xv = @floatFromInt(2 * (cell % cols) + (sub & 1) + 1);
            }
            for (0..32) |p| {
                const ang = (if (p < 16) xv else yv) * @as(f64, vm.inv_freq_host[p & 15]);
                cos_tbl[(tok0 + j) * 32 + p] = @cos(ang);
                sin_tbl[(tok0 + j) * 32 + p] = @sin(ang);
            }
        }
    }

    for (vm.layers_host) |lh| {
        for (0..t_tok) |t| {
            evalLayerNormF64(h[t * d ..][0..d], lh.ln1_w, lh.ln1_b, vm.cfg.eps, a[t * d ..][0..d]);
        }
        evalGemmF64(a, lh.qkv_w, lh.qkv_b, t_tok, 3 * d, d, qkv);
        // Apply axial RoPE
        for (0..t_tok) |t| {
            for (0..heads) |hd| {
                for (0..32) |p| {
                    const c = cos_tbl[t * 32 + p];
                    const s = sin_tbl[t * 32 + p];
                    const q_off = t * 3 * d + hd * 64 + 2 * p;
                    const k_off = t * 3 * d + d + hd * 64 + 2 * p;
                    const qe = qkv[q_off];
                    const qo = qkv[q_off + 1];
                    const ke = qkv[k_off];
                    const ko = qkv[k_off + 1];
                    qkv[q_off] = qe * c - qo * s;
                    qkv[q_off + 1] = qo * c + qe * s;
                    qkv[k_off] = ke * c - ko * s;
                    qkv[k_off + 1] = ko * c + ke * s;
                }
            }
        }
        // Bidirectional image-wise attention
        for (plan.meta) |meta_img| {
            const rows: usize = @intCast(meta_img[0]);
            const cols: usize = @intCast(meta_img[1]);
            const tok0: usize = @intCast(meta_img[2]);
            const l_img = 4 * rows * cols + 1;
            const scores = try allocator.alloc(f64, l_img);
            defer allocator.free(scores);

            for (0..heads) |hd| {
                for (0..l_img) |qi| {
                    var mx: f64 = -std.math.inf(f64);
                    for (0..l_img) |ki| {
                        var dot: f64 = 0.0;
                        for (0..64) |e| {
                            dot += qkv[(tok0 + qi) * 3 * d + hd * 64 + e] * qkv[(tok0 + ki) * 3 * d + d + hd * 64 + e];
                        }
                        scores[ki] = dot * 0.125;
                        if (scores[ki] > mx) mx = scores[ki];
                    }
                    var denom: f64 = 0.0;
                    for (0..l_img) |ki| {
                        scores[ki] = @exp(scores[ki] - mx);
                        denom += scores[ki];
                    }
                    for (0..64) |e| {
                        var acc: f64 = 0.0;
                        for (0..l_img) |ki| {
                            acc += scores[ki] * qkv[(tok0 + ki) * 3 * d + 2 * d + hd * 64 + e];
                        }
                        a[(tok0 + qi) * d + hd * 64 + e] = acc / denom;
                    }
                }
            }
        }
        evalGemmF64(a, lh.o_w, lh.o_b, t_tok, d, d, attn_tmp);
        for (0..t_tok) |t| {
            for (0..d) |c| h[t * d + c] += @as(f64, lh.ls1_gamma[c]) * attn_tmp[t * d + c];
        }

        for (0..t_tok) |t| {
            evalLayerNormF64(h[t * d ..][0..d], lh.ln2_w, lh.ln2_b, vm.cfg.eps, a[t * d ..][0..d]);
        }
        evalGemmF64(a, lh.fc_w, lh.fc_b, t_tok, m, d, qkv);
        for (0..(t_tok * m)) |i| qkv[i] = geluErfF64(qkv[i]);
        evalGemmF64(qkv[0 .. t_tok * m], lh.proj_w, lh.proj_b, t_tok, d, m, attn_tmp);
        for (0..t_tok) |t| {
            for (0..d) |c| h[t * d + c] += @as(f64, lh.ls2_gamma[c]) * attn_tmp[t * d + c];
        }
    }

    const pooled = try allocator.alloc(f64, p_patches * d);
    defer allocator.free(pooled);
    var p_idx: usize = 0;
    for (plan.meta) |meta_img| {
        const rows: usize = @intCast(meta_img[0]);
        const cols: usize = @intCast(meta_img[1]);
        const tok0: usize = @intCast(meta_img[2]);
        const l_img = 4 * rows * cols + 1;
        for (1..l_img) |j| {
            @memcpy(pooled[p_idx * d ..][0..d], h[(tok0 + j) * d ..][0..d]);
            p_idx += 1;
        }
    }

    const z = try allocator.alloc(f64, c_cells * pr);
    defer allocator.free(z);
    evalGemmF64(pooled, vm.proj_in_w_host, null, c_cells, pr, 4 * d, z);
    for (z) |*v| v.* = geluErfF64(v.*);

    const final_f64 = try allocator.alloc(f64, c_cells * od);
    defer allocator.free(final_f64);
    evalGemmF64(z, vm.proj_out_w_host, null, c_cells, od, pr, final_f64);
    for (0..(c_cells * od)) |i| {
        out_f16[i] = layer0.f64ToF16Bits(final_f64[i]);
    }
}

fn fillSyntheticCells(cells_f16: []u16, num_cells: usize) void {
    const cell_elems = abi.HIX2_VIT_CELL * abi.HIX2_VIT_CELL * 3;
    for (0..num_cells) |c| {
        for (0..cell_elems) |e| {
            const raw: i32 = if (e > cell_elems - 60 and (c & 1) == 1) -1 else @intCast((c * 37 + e * 13) % 256);
            cells_f16[c * cell_elems + e] = @bitCast(@as(f16, @floatFromInt(raw)));
        }
    }
}

pub const VcnVisionPool = struct {
    pub const NUM_SLOTS: usize = 2;

    device: hal.DeviceHAL,
    dev_idx: u32,
    vcn_slots: [NUM_SLOTS]vcn.VcnSlot = .{ .{}, .{} },
    kfd_bufs: [NUM_SLOTS]?hal.GpuBuf = .{ null, null },
    kfd_gens: [NUM_SLOTS]u64 = .{ 0, 0 },
    q1_sigs: [NUM_SLOTS]hal.Signal,
    q1_pending: [NUM_SLOTS]bool = .{ false, false },
    rgb_stage: ?hal.GpuBuf = null,
    rgb_sig: hal.Signal,
    rgb_pending: bool = false,

    pub fn init(device: hal.DeviceHAL, dev_idx: u32) !VcnVisionPool {
        const sig0 = try device.allocSignal(dev_idx);
        errdefer device.freeSignal(dev_idx, sig0);
        const sig1 = try device.allocSignal(dev_idx);
        errdefer device.freeSignal(dev_idx, sig1);
        const rsig = try device.allocSignal(dev_idx);
        return .{
            .device = device,
            .dev_idx = dev_idx,
            .q1_sigs = .{ sig0, sig1 },
            .rgb_sig = rsig,
        };
    }

    pub fn waitPending(self: *VcnVisionPool, q1: hal.QueueHandle) !void {
        for (0..NUM_SLOTS) |s| {
            if (self.q1_pending[s]) {
                try self.device.waitSignal(q1, &self.q1_sigs[s], 5_000_000_000);
                self.q1_pending[s] = false;
            }
        }
        if (self.rgb_pending) {
            try self.device.waitSignal(q1, &self.rgb_sig, 5_000_000_000);
            self.rgb_pending = false;
        }
    }

    pub fn deinit(self: *VcnVisionPool, vctx: ?*vcn.VcnContext, q1: ?hal.QueueHandle) void {
        if (q1) |queue| {
            self.waitPending(queue) catch {};
        }
        for (0..NUM_SLOTS) |s| {
            if (self.kfd_bufs[s]) |buf| {
                self.device.freeMem(buf);
                self.kfd_bufs[s] = null;
            }
            if (vctx) |vc| {
                vc.deinitSlot(&self.vcn_slots[s]);
            }
            self.device.freeSignal(self.dev_idx, self.q1_sigs[s]);
        }
        if (self.rgb_stage) |st| {
            self.device.freeMem(st);
            self.rgb_stage = null;
        }
        self.device.freeSignal(self.dev_idx, self.rgb_sig);
    }

    fn ensureKfdImport(self: *VcnVisionPool, s: usize, view: vcn.DecodedFrameView) !hal.GpuBuf {
        if (self.kfd_bufs[s]) |buf| {
            if (self.kfd_gens[s] == view.dst_generation) return buf;
            self.device.freeMem(buf);
            self.kfd_bufs[s] = null;
        }
        const imported = try self.device.importDmabuf(self.dev_idx, view.dmabuf_fd, view.bo_size);
        self.kfd_bufs[s] = imported;
        self.kfd_gens[s] = view.dst_generation;
        return imported;
    }

    fn ensureRgbStage(self: *VcnVisionPool, need: usize) !hal.GpuBuf {
        if (self.rgb_stage) |st| {
            if (st.size >= need) return st;
            self.device.freeMem(st);
            self.rgb_stage = null;
        }
        const alloc_sz = @max(need, 4 * 1024 * 1024);
        const st = try self.device.allocMem(self.dev_idx, alloc_sz, .host_pinned);
        self.rgb_stage = st;
        return st;
    }

    /// Double-buffered VCN JPEG -> PRIME dma-buf -> KFD NV12 cell packing + pooled RGB ingest.
    /// Leaves final Queue 1 dispatches asynchronous so callers can chain `vm.encodeDeviceAsync`.
    pub fn ingestImagesAsync(
        self: *VcnVisionPool,
        vctx_opt: ?*vcn.VcnContext,
        vm: *const VisionModel,
        q1: hal.QueueHandle,
        vk: VisionKernels,
        images: []const mm.DecodedImage,
        grids: []const [2]u32,
    ) !usize {
        var cell_base: u32 = 0;
        var vcn_count: usize = 0;
        var i: usize = 0;
        while (i < images.len) {
            if (images[i].jpeg_bytes != null) {
                const vctx = vctx_opt orelse return error.Unsupported;
                if (!vctx.probe.hasHardwareJpeg()) return error.Unsupported;

                var run_end: usize = i + 1;
                while (run_end < images.len and images[run_end].jpeg_bytes != null) : (run_end += 1) {}
                const run_len = run_end - i;

                if (self.q1_pending[0]) {
                    try self.device.waitSignal(q1, &self.q1_sigs[0], 5_000_000_000);
                    self.q1_pending[0] = false;
                }
                var cur_view = try vctx.submitJpegToSlot(&self.vcn_slots[0], images[i].jpeg_bytes.?);

                for (0..run_len) |k| {
                    const cur = k & 1;
                    const img_idx = i + k;
                    const rows = grids[img_idx][0];
                    const cols = grids[img_idx][1];

                    var next_view: vcn.DecodedFrameView = undefined;
                    if (k + 1 < run_len) {
                        const nxt = (k + 1) & 1;
                        if (self.q1_pending[nxt]) {
                            try self.device.waitSignal(q1, &self.q1_sigs[nxt], 5_000_000_000);
                            self.q1_pending[nxt] = false;
                        }
                        next_view = try vctx.submitJpegToSlot(&self.vcn_slots[nxt], images[img_idx + 1].jpeg_bytes.?);
                    }

                    try vctx.waitSlot(&self.vcn_slots[cur]);
                    const kfd_buf = try self.ensureKfdImport(cur, cur_view);
                    try vm.packNv12ToCellsAsync(
                        q1,
                        vk,
                        kfd_buf.va,
                        kfd_buf.va + cur_view.uv_offset,
                        cur_view.width,
                        cur_view.height,
                        cur_view.y_pitch,
                        cur_view.uv_pitch,
                        cur_view.is_gray,
                        cell_base,
                        rows,
                        cols,
                        &self.q1_sigs[cur],
                    );
                    self.q1_pending[cur] = true;
                    vcn_count += 1;
                    cell_base += rows * cols;
                    if (k + 1 < run_len) cur_view = next_view;
                }
                i = run_end;
            } else {
                const img = images[i];
                const rows = grids[i][0];
                const cols = grids[i][1];
                if (img.rgb.len > 0) {
                    if (self.rgb_pending) {
                        try self.device.waitSignal(q1, &self.rgb_sig, 5_000_000_000);
                        self.rgb_pending = false;
                    }
                    const stage = try self.ensureRgbStage(img.rgb.len);
                    try self.device.copyH2D(stage, 0, img.rgb);
                    try vm.packRgbToCellsAsync(q1, vk, stage.va, img.width, img.height, img.width, cell_base, rows, cols, &self.rgb_sig);
                    self.rgb_pending = true;
                }
                cell_base += rows * cols;
                i += 1;
            }
        }
        return vcn_count;
    }
};

pub fn runVisionSuite(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q0: hal.QueueHandle,
    topo: hal.TopologyInfo,
    vk: VisionKernels,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    // Gate V0: Zero-ROCm DRM /dev/dri/renderD* VCN 3.0 / 4.0 Probe
    var vctx = try vcn.VcnContext.openForRenderMinor(allocator, topo.gpus[0].drm_render_minor);
    defer vctx.deinit();
    try out.print("[PASS] vcn_drm_probe (/dev/dri/renderD{d}): vcn_dec={d}.{d} rings=0x{x} vcn_enc={d}.{d} rings=0x{x} unified={} vcn_jpeg={d}.{d} rings=0x{x} ip_count={d}\n", .{
        vctx.probe.drm_render_minor,
        vctx.probe.vcn_dec_major,
        vctx.probe.vcn_dec_minor,
        vctx.probe.vcn_dec_rings,
        vctx.probe.vcn_enc_major,
        vctx.probe.vcn_enc_minor,
        vctx.probe.vcn_enc_rings,
        vctx.probe.isUnifiedQueue(),
        vctx.probe.vcn_jpeg_major,
        vctx.probe.vcn_jpeg_minor,
        vctx.probe.vcn_jpeg_rings,
        vctx.probe.vcn_jpeg_ip_count,
    });

    // Dedicated Async MEC Queue 1 for concurrent ViT execution
    const q1 = try device.createQueue(0, .normal);
    defer device.destroyQueue(q1);
    var vit_sig = try device.allocSignal(0);
    defer device.freeSignal(0, vit_sig);
    var q0_sig = try device.allocSignal(0);
    defer device.freeSignal(0, q0_sig);

    // Gate V1: CPU FP64 Parity for both clip_bf16 and exact pixel norms (2 images, 2 layers)
    {
        const grids = [_][2]u32{ .{ 2, 2 }, .{ 1, 3 } };
        var plan = try VisionPlan.build(allocator, &grids);
        defer plan.deinit();

        const cells_f16 = try allocator.alloc(u16, plan.num_cells * abi.HIX2_VIT_CELL * abi.HIX2_VIT_CELL * 3);
        defer allocator.free(cells_f16);
        fillSyntheticCells(cells_f16, plan.num_cells);

        for ([_]struct { name: []const u8, norm: u32 }{
            .{ .name = "clip_bf16", .norm = abi.HIX2_VIT_PIXEL_CLIP_BF16 },
            .{ .name = "exact", .norm = abi.HIX2_VIT_PIXEL_EXACT },
        }) |mode_case| {
            const vcfg = VisionConfig{
                .dim = 128,
                .mlp_dim = 256,
                .proj_dim = 256,
                .out_dim = 256,
                .num_layers = 2,
                .pixel_norm = mode_case.norm,
            };
            var vm = try VisionModel.initSynthetic(allocator, device, mem_kind, vcfg, plan.num_cells, 2);
            defer vm.deinit();

            try vm.encodeAsync(q1, vk, cells_f16, &plan, &vit_sig);
            try device.submitBarrier(q0, &.{vit_sig}, &q0_sig);
            try device.waitSignal(q0, &q0_sig, 10_000_000_000);

            const got = try allocator.alloc(u16, plan.num_cells * vcfg.out_dim);
            defer allocator.free(got);
            try vm.downloadSliceAt(std.mem.sliceAsBytes(got), vm.out_va);

            const ref = try allocator.alloc(u16, plan.num_cells * vcfg.out_dim);
            defer allocator.free(ref);
            try evalVisionCpuF64(allocator, &vm, cells_f16, &plan, ref);

            const st = layer0.compareF16(got, ref);
            const ok = st.rel_l2 <= 5.0e-3;
            try out.print("[{s}] vision_cpu_parity ({s}, 2-img 2-layer q1->q0): rel_l2={e:.3} max_abs={e:.3}\n", .{
                if (ok) "PASS" else "FAIL", mode_case.name, st.rel_l2, st.max_abs,
            });
            if (!ok) return error.VerificationFailed;
        }
    }

    // Gate V2: Full 23-block Inkling-2-Mini ViT (1024w, 4096 mlp/proj, 2304 out) + inject_embeds
    {
        const grids = [_][2]u32{.{ 16, 16 }}; // 256 cells -> 1025 ViT tokens (640x640 image)
        var plan = try VisionPlan.build(allocator, &grids);
        defer plan.deinit();

        const cells_f16 = try allocator.alloc(u16, plan.num_cells * abi.HIX2_VIT_CELL * abi.HIX2_VIT_CELL * 3);
        defer allocator.free(cells_f16);
        fillSyntheticCells(cells_f16, plan.num_cells);

        const full_cfg = VisionConfig{};
        var vm = try VisionModel.initSynthetic(allocator, device, mem_kind, full_cfg, plan.num_cells, 1);
        defer vm.deinit();

        // Warmup + Queue 1 device-only & E2E benchmark + Queue 0 barrier + O(1) inject_embeds
        try vm.encodeAsync(q1, vk, cells_f16, &plan, &vit_sig);
        try device.waitSignal(q1, &vit_sig, 10_000_000_000);

        var e2e_ns: [5]i64 = undefined;
        var dev_ns: [5]i64 = undefined;
        for (0..5) |it| {
            var ts0: linux.timespec = undefined;
            _ = linux.clock_gettime(.MONOTONIC, &ts0);
            try vm.encodeAsync(q1, vk, cells_f16, &plan, &vit_sig);
            try device.submitBarrier(q0, &.{vit_sig}, &q0_sig);
            try device.waitSignal(q0, &q0_sig, 10_000_000_000);
            var ts1: linux.timespec = undefined;
            _ = linux.clock_gettime(.MONOTONIC, &ts1);
            e2e_ns[it] = @intCast((@as(i128, ts1.sec) * 1_000_000_000 + ts1.nsec) - (@as(i128, ts0.sec) * 1_000_000_000 + ts0.nsec));

            var ds0: linux.timespec = undefined;
            _ = linux.clock_gettime(.MONOTONIC, &ds0);
            try vm.encodeDeviceAsync(q1, vk, &plan, &vit_sig);
            try device.submitBarrier(q0, &.{vit_sig}, &q0_sig);
            try device.waitSignal(q0, &q0_sig, 10_000_000_000);
            var ds1: linux.timespec = undefined;
            _ = linux.clock_gettime(.MONOTONIC, &ds1);
            dev_ns[it] = @intCast((@as(i128, ds1.sec) * 1_000_000_000 + ds1.nsec) - (@as(i128, ds0.sec) * 1_000_000_000 + ds0.nsec));
        }
        std.mem.sort(i64, &e2e_ns, {}, std.sort.asc(i64));
        std.mem.sort(i64, &dev_ns, {}, std.sort.asc(i64));
        const e2e_p50_ms = @as(f64, @floatFromInt(e2e_ns[2])) / 1.0e6;
        const dev_p50_ms = @as(f64, @floatFromInt(dev_ns[2])) / 1.0e6;

        // Verify O(1) vectorized hix2_vit_inject_embeds replaces image token slots cleanly
        const seq_len: u32 = plan.num_cells + 8;
        const vis_pos = try allocator.alloc(u32, plan.num_cells);
        defer allocator.free(vis_pos);
        for (0..plan.num_cells) |i| vis_pos[i] = @intCast(4 + i);
        const text_emb = try allocator.alloc(u16, seq_len * full_cfg.out_dim);
        defer allocator.free(text_emb);
        @memset(text_emb, @bitCast(@as(f16, 1.0)));

        const pos_sl = try vm.arena.allocUpload(device, std.mem.sliceAsBytes(vis_pos), 128);
        const text_sl = try vm.arena.allocUpload(device, std.mem.sliceAsBytes(text_emb), 128);

        const inj_args = abi.Hix2VitInjectArgs{
            .vis_pos_va = pos_sl.va,
            .text_emb_va = text_sl.va,
            .vis_emb_va = vm.out_va,
            .num_vis_tokens = plan.num_cells,
            .hidden_dim = full_cfg.out_dim,
            .seq_len = seq_len,
            .dst_is_f32 = 0,
        };
        try device.submitKernel(q0, vk.inject_embeds, .{ plan.num_cells, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&inj_args), &q0_sig);
        try device.waitSignal(q0, &q0_sig, 10_000_000_000);

        const vis_out = try allocator.alloc(u16, plan.num_cells * full_cfg.out_dim);
        defer allocator.free(vis_out);
        try vm.downloadSliceAt(std.mem.sliceAsBytes(vis_out), vm.out_va);

        const inj_out = try allocator.alloc(u16, seq_len * full_cfg.out_dim);
        defer allocator.free(inj_out);
        try vm.downloadSliceAt(std.mem.sliceAsBytes(inj_out), text_sl.va);

        const slice_vis = inj_out[4 * full_cfg.out_dim ..][0 .. plan.num_cells * full_cfg.out_dim];
        if (!std.mem.eql(u16, slice_vis, vis_out)) return error.VerificationFailed;
        if (inj_out[0] != @as(u16, @bitCast(@as(f16, 1.0)))) return error.VerificationFailed;

        try out.print("[PASS] vision_vit_23L (cells=16x16 tok=1025 q1->q0_barrier + inject_embeds): dev_p50={d:.2} ms e2e_p50={d:.2} ms parity=exact\n", .{ dev_p50_ms, e2e_p50_ms });
    }

    // Gate V3: Wave32 RGB->Cells bit-exact parity + Zero-Copy VCN JPEG -> PRIME dma-buf -> KFD VA -> nv12_to_cells -> ViT
    if (vk.rgb_to_cells != null) {
        const w: u32 = 53;
        const h: u32 = 47;
        const rows: u32 = (h + 39) / 40;
        const cols: u32 = (w + 39) / 40;
        const rgb = try allocator.alloc(u8, @as(usize, w) * h * 3);
        defer allocator.free(rgb);
        for (rgb, 0..) |*dst, i| dst.* = @intCast((i * 73 + 19) % 256);

        var vm = try VisionModel.initSynthetic(allocator, device, mem_kind, .{
            .dim = 128,
            .mlp_dim = 256,
            .proj_dim = 256,
            .out_dim = 256,
            .num_layers = 2,
        }, rows * cols, 1);
        defer vm.deinit();

        const stage = try device.allocMem(0, rgb.len, .host_pinned);
        defer device.freeMem(stage);
        try device.copyH2D(stage, 0, rgb);

        try vm.packRgbToCellsAsync(q1, vk, stage.va, w, h, w, 0, rows, cols, &vit_sig);
        try device.waitSignal(q1, &vit_sig, 5_000_000_000);

        const cell_elems = abi.HIX2_VIT_CELL * abi.HIX2_VIT_CELL * 3;
        const gpu_cells = try allocator.alloc(u16, @as(usize, rows * cols) * cell_elems);
        defer allocator.free(gpu_cells);
        try vm.downloadSliceAt(std.mem.sliceAsBytes(gpu_cells), vm.cells_va);

        const cpu_cells = try allocator.alloc(u16, @as(usize, rows * cols) * cell_elems);
        defer allocator.free(cpu_cells);
        const neg_one_f16: u16 = @bitCast(@as(f16, -1.0));
        @memset(cpu_cells, neg_one_f16);
        for (0..h) |py| {
            const cr = py / abi.HIX2_VIT_CELL;
            const ly = py % abi.HIX2_VIT_CELL;
            for (0..w) |px| {
                const cc = px / abi.HIX2_VIT_CELL;
                const lx = px % abi.HIX2_VIT_CELL;
                const dst = (((cr * cols + cc) * abi.HIX2_VIT_CELL + ly) * abi.HIX2_VIT_CELL + lx) * 3;
                const src = (py * w + px) * 3;
                cpu_cells[dst + 0] = @bitCast(@as(f16, @floatFromInt(rgb[src + 0])));
                cpu_cells[dst + 1] = @bitCast(@as(f16, @floatFromInt(rgb[src + 1])));
                cpu_cells[dst + 2] = @bitCast(@as(f16, @floatFromInt(rgb[src + 2])));
            }
        }
        if (!std.mem.eql(u16, gpu_cells, cpu_cells)) return error.VerificationFailed;
        try out.print("[PASS] vision_rgb_to_cells_gpu ({d}x{d} -> {d} cells, -1.0f16 OOB pad): parity=bit_exact\n", .{ w, h, rows * cols });
    }

    if (vctx.probe.hasHardwareJpeg() and vk.nv12_to_cells != null) {
        var dbuf = try vctx.decodeJpegToDmabuf(&vcn.TEST_JPEG_64X64);
        defer dbuf.deinit(&vctx);

        const kfd_buf = try device.importDmabuf(0, dbuf.dmabuf_fd, dbuf.bo_size);
        defer device.freeMem(kfd_buf);

        const rows: u32 = (dbuf.height + 39) / 40;
        const cols: u32 = (dbuf.width + 39) / 40;
        var plan = try VisionPlan.build(allocator, &.{.{ rows, cols }});
        defer plan.deinit();

        var vm = try VisionModel.initSynthetic(allocator, device, mem_kind, .{
            .dim = 128,
            .mlp_dim = 256,
            .proj_dim = 256,
            .out_dim = 256,
            .num_layers = 2,
        }, plan.num_cells, 1);
        defer vm.deinit();

        try vm.uploadPlanTables(&plan);
        try vm.packNv12ToCellsAsync(
            q1,
            vk,
            kfd_buf.va,
            kfd_buf.va + dbuf.uv_offset,
            dbuf.width,
            dbuf.height,
            dbuf.y_pitch,
            dbuf.uv_pitch,
            dbuf.is_gray,
            0,
            rows,
            cols,
            null,
        );
        try vm.encodeDeviceAsync(q1, vk, &plan, &vit_sig);
        try device.submitBarrier(q0, &.{vit_sig}, &q0_sig);
        try device.waitSignal(q0, &q0_sig, 5_000_000_000);

        const cell_elems = abi.HIX2_VIT_CELL * abi.HIX2_VIT_CELL * 3;
        const cells = try allocator.alloc(u16, @as(usize, plan.num_cells) * cell_elems);
        defer allocator.free(cells);
        try vm.downloadSliceAt(std.mem.sliceAsBytes(cells), vm.cells_va);

        const readPx = struct {
            fn f(cs: []const u16, px: usize, py: usize, col_count: usize) [3]f32 {
                const cr = py / abi.HIX2_VIT_CELL;
                const cc = px / abi.HIX2_VIT_CELL;
                const ly = py % abi.HIX2_VIT_CELL;
                const lx = px % abi.HIX2_VIT_CELL;
                const base = (((cr * col_count + cc) * abi.HIX2_VIT_CELL + ly) * abi.HIX2_VIT_CELL + lx) * 3;
                return .{
                    @floatCast(@as(f16, @bitCast(cs[base + 0]))),
                    @floatCast(@as(f16, @bitCast(cs[base + 1]))),
                    @floatCast(@as(f16, @bitCast(cs[base + 2]))),
                };
            }
        }.f;

        const q_tl = readPx(cells, 8, 8, cols); // Red (255, 0, 0)
        const q_tr = readPx(cells, 48, 8, cols); // Green (0, 255, 0)
        const q_bl = readPx(cells, 8, 48, cols); // Blue (0, 0, 255)
        const q_br = readPx(cells, 48, 48, cols); // White (255, 255, 255)
        const q_oob = readPx(cells, 64, 0, cols); // OOB pad (-1, -1, -1)

        const ok = (q_tl[0] > 235 and q_tl[1] < 20 and q_tl[2] < 20) and
            (q_tr[0] < 20 and q_tr[1] > 235 and q_tr[2] < 20) and
            (q_bl[0] < 20 and q_bl[1] < 20 and q_bl[2] > 235) and
            (q_br[0] > 235 and q_br[1] > 235 and q_br[2] > 235) and
            (q_oob[0] == -1.0 and q_oob[1] == -1.0 and q_oob[2] == -1.0);
        if (!ok) {
            try out.print("FAIL vcn_jpeg_dmabuf_vit: tl={any} tr={any} bl={any} br={any} oob={any}\n", .{ q_tl, q_tr, q_bl, q_br, q_oob });
            return error.VerificationFailed;
        }
        try out.print("[PASS] vcn_jpeg_dmabuf_vit (64x64 4:2:0 VCN{d}.{d} -> PRIME dmabuf fd={d} -> KFD VA=0x{x} -> nv12_to_cells -> ViT q1->q0): quadrants=exact oob_pad=-1.0\n", .{
            vctx.probe.vcn_jpeg_major, vctx.probe.vcn_jpeg_minor, dbuf.dmabuf_fd, kfd_buf.va,
        });
    }

    // Gate V4: VCN Pooled Double-Buffered Parity & Head-to-Head VCN vs CPU Vision Ingest Benchmarks
    if (vctx.probe.hasHardwareJpeg() and vk.nv12_to_cells != null and vk.rgb_to_cells != null) {
        const Timer = struct {
            fn nowNs() i128 {
                var ts: linux.timespec = undefined;
                _ = linux.clock_gettime(.MONOTONIC, &ts);
                return @as(i128, ts.sec) * 1_000_000_000 + ts.nsec;
            }
            fn sortP50Ms(ns: *[5]i64) f64 {
                std.mem.sort(i64, ns, {}, std.sort.asc(i64));
                return @as(f64, @floatFromInt(ns[2])) / 1.0e6;
            }
        };
        const readPxF = struct {
            fn f(cs: []const u16, px: usize, py: usize, col_count: usize) [3]f32 {
                const cr = py / abi.HIX2_VIT_CELL;
                const cc = px / abi.HIX2_VIT_CELL;
                const ly = py % abi.HIX2_VIT_CELL;
                const lx = px % abi.HIX2_VIT_CELL;
                const base = (((cr * col_count + cc) * abi.HIX2_VIT_CELL + ly) * abi.HIX2_VIT_CELL + lx) * 3;
                return .{
                    @floatCast(@as(f16, @bitCast(cs[base + 0]))),
                    @floatCast(@as(f16, @bitCast(cs[base + 1]))),
                    @floatCast(@as(f16, @bitCast(cs[base + 2]))),
                };
            }
            fn matches(px: [3]f32, exp: [3]u8) bool {
                for (0..3) |c| {
                    if (exp[c] > 128) {
                        if (!(px[c] > 235.0)) return false;
                    } else {
                        if (!(px[c] < 20.0)) return false;
                    }
                }
                return true;
            }
        };

        // Gate V4a: 4-frame slot-reuse cache coherency across 2 double-buffered VCN+KFD slots (624x624 -> 16x16 cells + OOB pad)
        {
            const w: u32 = 624;
            const h: u32 = 624;
            const rows: u32 = (h + 39) / 40;
            const cols: u32 = (w + 39) / 40;
            const cells_per_f: usize = rows * cols;
            var jpegs: [4][]u8 = undefined;
            var imgs: [4]mm.DecodedImage = undefined;
            var grids: [4][2]u32 = undefined;
            for (0..4) |f| {
                jpegs[f] = try vcn.generateTestJpeg420(allocator, w, h, @intCast(f));
                imgs[f] = .{ .allocator = allocator, .width = w, .height = h, .rgb = &.{}, .jpeg_bytes = jpegs[f] };
                grids[f] = .{ rows, cols };
            }
            defer for (0..4) |f| allocator.free(jpegs[f]);

            var vm_a = try VisionModel.initSynthetic(allocator, device, mem_kind, .{
                .dim = 64,
                .mlp_dim = 128,
                .proj_dim = 128,
                .out_dim = 128,
                .num_layers = 1,
            }, @intCast(cells_per_f * 4), 4);
            defer vm_a.deinit();

            var pool_a = try VcnVisionPool.init(device, 0);
            defer pool_a.deinit(&vctx, q1);

            const n_dec = try pool_a.ingestImagesAsync(&vctx, &vm_a, q1, vk, &imgs, &grids);
            try pool_a.waitPending(q1);
            if (n_dec != 4) return error.VerificationFailed;

            const cell_elems = abi.HIX2_VIT_CELL * abi.HIX2_VIT_CELL * 3;
            const all_cells = try allocator.alloc(u16, cells_per_f * 4 * cell_elems);
            defer allocator.free(all_cells);
            try vm_a.downloadSliceAt(std.mem.sliceAsBytes(all_cells), vm_a.cells_va);

            for (0..4) |f| {
                const fc = all_cells[f * cells_per_f * cell_elems ..][0 .. cells_per_f * cell_elems];
                const v_idx: u8 = @intCast(f);
                const tl = readPxF.f(fc, 8, 8, cols);
                const tr = readPxF.f(fc, w - 8, 8, cols);
                const bl = readPxF.f(fc, 8, h - 8, cols);
                const br = readPxF.f(fc, w - 8, h - 8, cols);
                const oob = readPxF.f(fc, w, 0, cols);
                const e_tl = vcn.QUADRANT_PALETTE[vcn.quadrantColorIndex(v_idx, false, false)].rgb;
                const e_tr = vcn.QUADRANT_PALETTE[vcn.quadrantColorIndex(v_idx, true, false)].rgb;
                const e_bl = vcn.QUADRANT_PALETTE[vcn.quadrantColorIndex(v_idx, false, true)].rgb;
                const e_br = vcn.QUADRANT_PALETTE[vcn.quadrantColorIndex(v_idx, true, true)].rgb;
                if (!readPxF.matches(tl, e_tl) or !readPxF.matches(tr, e_tr) or !readPxF.matches(bl, e_bl) or !readPxF.matches(br, e_br) or
                    oob[0] != -1.0 or oob[1] != -1.0 or oob[2] != -1.0)
                {
                    try out.print("FAIL vcn_pool_slot_reuse_4f frame={d}: tl={any} tr={any} bl={any} br={any} oob={any}\n", .{ f, tl, tr, bl, br, oob });
                    return error.VerificationFailed;
                }
            }
            try out.print("[PASS] vcn_pool_slot_reuse_4f (4x624x624 variants=0..3 across 2 VCN+KFD slots): quadrants=exact oob_pad=-1.0\n", .{});
        }

        // Gate V4b: Head-to-head VCN vs CPU ingest benchmarks (640x640, 1080p, 16x640x640 MJPEG, 8x1080p MJPEG) + 23L E2E
        {
            const jpg_640 = try vcn.generateTestJpeg420(allocator, 640, 640, 0);
            defer allocator.free(jpg_640);
            const rgb_640 = try vcn.generateTestRgbQuadrants(allocator, 640, 640, 0);
            defer allocator.free(rgb_640);
            const png_640 = try mm.encodeStoredRgbPng(allocator, rgb_640, 640, 640);
            defer allocator.free(png_640);

            const jpg_1080 = try vcn.generateTestJpeg420(allocator, 1920, 1080, 1);
            defer allocator.free(jpg_1080);
            const rgb_1080 = try vcn.generateTestRgbQuadrants(allocator, 1920, 1080, 1);
            defer allocator.free(rgb_1080);
            const png_1080 = try mm.encodeStoredRgbPng(allocator, rgb_1080, 1920, 1080);
            defer allocator.free(png_1080);

            // Concatenated MJPEG streams (16 frames @ 640x640, 8 frames @ 1920x1080)
            var mjpeg_640_list = std.ArrayList(u8).empty;
            defer mjpeg_640_list.deinit(allocator);
            for (0..16) |k| {
                const jf = try vcn.generateTestJpeg420(allocator, 640, 640, @intCast(k & 3));
                defer allocator.free(jf);
                try mjpeg_640_list.appendSlice(allocator, jf);
            }
            const mjpeg_640_16f = mjpeg_640_list.items;

            var mjpeg_1080_list = std.ArrayList(u8).empty;
            defer mjpeg_1080_list.deinit(allocator);
            for (0..8) |k| {
                const jf = try vcn.generateTestJpeg420(allocator, 1920, 1080, @intCast(k & 3));
                defer allocator.free(jf);
                try mjpeg_1080_list.appendSlice(allocator, jf);
            }
            const mjpeg_1080_8f = mjpeg_1080_list.items;

            var vm_b = try VisionModel.initSynthetic(allocator, device, mem_kind, .{
                .dim = 64,
                .mlp_dim = 128,
                .proj_dim = 128,
                .out_dim = 128,
                .num_layers = 1,
            }, 10368, 16);
            defer vm_b.deinit();

            var pool_b = try VcnVisionPool.init(device, 0);
            defer pool_b.deinit(&vctx, q1);

            const RunCase = struct {
                fn cpuPngMulti(
                    alloc: std.mem.Allocator,
                    dev: hal.DeviceHAL,
                    queue: hal.QueueHandle,
                    sig: *hal.Signal,
                    vm: *const VisionModel,
                    kernels: VisionKernels,
                    png_bytes: []const u8,
                    frames: usize,
                    rows: u32,
                    cols: u32,
                ) !f64 {
                    var times: [5]i64 = undefined;
                    for (0..6) |it| {
                        const t0 = Timer.nowNs();
                        var cb: u32 = 0;
                        for (0..frames) |_| {
                            var img = try mm.decodeImageBytes(alloc, png_bytes);
                            defer img.deinit();
                            const st = try dev.allocMem(0, img.rgb.len, .host_pinned);
                            defer dev.freeMem(st);
                            try dev.copyH2D(st, 0, img.rgb);
                            try vm.packRgbToCellsAsync(queue, kernels, st.va, img.width, img.height, img.width, cb, rows, cols, sig);
                            try dev.waitSignal(queue, sig, 5_000_000_000);
                            cb += rows * cols;
                        }
                        const t1 = Timer.nowNs();
                        if (it > 0) times[it - 1] = @intCast(t1 - t0);
                    }
                    return Timer.sortP50Ms(&times);
                }

                fn cpuRgbPoolMulti(
                    pool: *VcnVisionPool,
                    queue: hal.QueueHandle,
                    vm: *const VisionModel,
                    kernels: VisionKernels,
                    rgb_bytes: []u8,
                    w: u32,
                    h: u32,
                    frames: usize,
                    rows: u32,
                    cols: u32,
                    alloc: std.mem.Allocator,
                ) !f64 {
                    var imgs: [16]mm.DecodedImage = undefined;
                    var grids: [16][2]u32 = undefined;
                    for (0..frames) |f| {
                        imgs[f] = .{ .allocator = alloc, .width = w, .height = h, .rgb = rgb_bytes };
                        grids[f] = .{ rows, cols };
                    }
                    var times: [5]i64 = undefined;
                    for (0..6) |it| {
                        const t0 = Timer.nowNs();
                        _ = try pool.ingestImagesAsync(null, vm, queue, kernels, imgs[0..frames], grids[0..frames]);
                        try pool.waitPending(queue);
                        const t1 = Timer.nowNs();
                        if (it > 0) times[it - 1] = @intCast(t1 - t0);
                    }
                    return Timer.sortP50Ms(&times);
                }

                fn vcnUnpoolMulti(
                    alloc: std.mem.Allocator,
                    vc: *vcn.VcnContext,
                    dev: hal.DeviceHAL,
                    queue: hal.QueueHandle,
                    sig: *hal.Signal,
                    vm: *const VisionModel,
                    kernels: VisionKernels,
                    stream_or_jpg: []const u8,
                    is_mjpeg: bool,
                    frames_expected: usize,
                    rows: u32,
                    cols: u32,
                ) !f64 {
                    var times: [5]i64 = undefined;
                    for (0..6) |it| {
                        const t0 = Timer.nowNs();
                        if (is_mjpeg) {
                            const frms = try vcn.splitMjpegFrames(alloc, stream_or_jpg, frames_expected);
                            defer alloc.free(frms);
                            var cb: u32 = 0;
                            for (frms) |jb| {
                                var db = try vc.decodeJpegToDmabuf(jb);
                                defer db.deinit(vc);
                                const kb = try dev.importDmabuf(0, db.dmabuf_fd, db.bo_size);
                                defer dev.freeMem(kb);
                                try vm.packNv12ToCellsAsync(queue, kernels, kb.va, kb.va + db.uv_offset, db.width, db.height, db.y_pitch, db.uv_pitch, db.is_gray, cb, rows, cols, sig);
                                try dev.waitSignal(queue, sig, 5_000_000_000);
                                cb += rows * cols;
                            }
                        } else {
                            var db = try vc.decodeJpegToDmabuf(stream_or_jpg);
                            defer db.deinit(vc);
                            const kb = try dev.importDmabuf(0, db.dmabuf_fd, db.bo_size);
                            defer dev.freeMem(kb);
                            try vm.packNv12ToCellsAsync(queue, kernels, kb.va, kb.va + db.uv_offset, db.width, db.height, db.y_pitch, db.uv_pitch, db.is_gray, 0, rows, cols, sig);
                            try dev.waitSignal(queue, sig, 5_000_000_000);
                        }
                        const t1 = Timer.nowNs();
                        if (it > 0) times[it - 1] = @intCast(t1 - t0);
                    }
                    return Timer.sortP50Ms(&times);
                }

                fn vcnPoolMulti(
                    alloc: std.mem.Allocator,
                    vc: *vcn.VcnContext,
                    pool: *VcnVisionPool,
                    queue: hal.QueueHandle,
                    vm: *const VisionModel,
                    kernels: VisionKernels,
                    stream_or_jpg: []const u8,
                    is_mjpeg: bool,
                    frames_expected: usize,
                ) !f64 {
                    var times: [5]i64 = undefined;
                    for (0..6) |it| {
                        const t0 = Timer.nowNs();
                        if (is_mjpeg) {
                            const frms = try vcn.splitMjpegFrames(alloc, stream_or_jpg, frames_expected);
                            defer alloc.free(frms);
                            var imgs: [16]mm.DecodedImage = undefined;
                            var grids: [16][2]u32 = undefined;
                            for (frms, 0..) |jb, idx| {
                                const ji = try vcn.parseJpegHeader(jb);
                                imgs[idx] = .{ .allocator = alloc, .width = ji.width, .height = ji.height, .rgb = &.{}, .jpeg_bytes = @constCast(jb) };
                                grids[idx] = .{ (ji.height + 39) / 40, (ji.width + 39) / 40 };
                            }
                            _ = try pool.ingestImagesAsync(vc, vm, queue, kernels, imgs[0..frms.len], grids[0..frms.len]);
                            try pool.waitPending(queue);
                        } else {
                            const ji = try vcn.parseJpegHeader(stream_or_jpg);
                            const img = mm.DecodedImage{ .allocator = alloc, .width = ji.width, .height = ji.height, .rgb = &.{}, .jpeg_bytes = @constCast(stream_or_jpg) };
                            _ = try pool.ingestImagesAsync(vc, vm, queue, kernels, &.{img}, &.{.{ (ji.height + 39) / 40, (ji.width + 39) / 40 }});
                            try pool.waitPending(queue);
                        }
                        const t1 = Timer.nowNs();
                        if (it > 0) times[it - 1] = @intCast(t1 - t0);
                    }
                    return Timer.sortP50Ms(&times);
                }
            };

            const s640_png = try RunCase.cpuPngMulti(allocator, device, q1, &vit_sig, &vm_b, vk, png_640, 1, 16, 16);
            const s640_rgb_p = try RunCase.cpuRgbPoolMulti(&pool_b, q1, &vm_b, vk, rgb_640, 640, 640, 1, 16, 16, allocator);
            const s640_vcn_u = try RunCase.vcnUnpoolMulti(allocator, &vctx, device, q1, &vit_sig, &vm_b, vk, jpg_640, false, 1, 16, 16);
            const s640_vcn_p = try RunCase.vcnPoolMulti(allocator, &vctx, &pool_b, q1, &vm_b, vk, jpg_640, false, 1);
            try out.print("[BENCH] vision_ingest_640x640 (256 cells): cpu_png={d:.2} ms cpu_rgb_pool={d:.2} ms vcn_unpool={d:.2} ms vcn_pool={d:.2} ms (vs_png={d:.2}x vs_unpool={d:.2}x)\n", .{
                s640_png, s640_rgb_p, s640_vcn_u, s640_vcn_p, s640_png / s640_vcn_p, s640_vcn_u / s640_vcn_p,
            });

            const s1080_png = try RunCase.cpuPngMulti(allocator, device, q1, &vit_sig, &vm_b, vk, png_1080, 1, 27, 48);
            const s1080_rgb_p = try RunCase.cpuRgbPoolMulti(&pool_b, q1, &vm_b, vk, rgb_1080, 1920, 1080, 1, 27, 48, allocator);
            const s1080_vcn_u = try RunCase.vcnUnpoolMulti(allocator, &vctx, device, q1, &vit_sig, &vm_b, vk, jpg_1080, false, 1, 27, 48);
            const s1080_vcn_p = try RunCase.vcnPoolMulti(allocator, &vctx, &pool_b, q1, &vm_b, vk, jpg_1080, false, 1);
            try out.print("[BENCH] vision_ingest_1080p (1296 cells): cpu_png={d:.2} ms cpu_rgb_pool={d:.2} ms vcn_unpool={d:.2} ms vcn_pool={d:.2} ms (vs_png={d:.2}x vs_unpool={d:.2}x)\n", .{
                s1080_png, s1080_rgb_p, s1080_vcn_u, s1080_vcn_p, s1080_png / s1080_vcn_p, s1080_vcn_u / s1080_vcn_p,
            });

            const m640_png = try RunCase.cpuPngMulti(allocator, device, q1, &vit_sig, &vm_b, vk, png_640, 16, 16, 16);
            const m640_rgb_p = try RunCase.cpuRgbPoolMulti(&pool_b, q1, &vm_b, vk, rgb_640, 640, 640, 16, 16, 16, allocator);
            const m640_vcn_u = try RunCase.vcnUnpoolMulti(allocator, &vctx, device, q1, &vit_sig, &vm_b, vk, mjpeg_640_16f, true, 16, 16, 16);
            const m640_vcn_p = try RunCase.vcnPoolMulti(allocator, &vctx, &pool_b, q1, &vm_b, vk, mjpeg_640_16f, true, 16);
            try out.print("[BENCH] vision_mjpeg_640x640_16f (4096 cells): cpu_png={d:.2} ms cpu_rgb_pool={d:.2} ms vcn_unpool={d:.2} ms vcn_pipe={d:.2} ms (vs_png={d:.2}x vs_unpool={d:.2}x)\n", .{
                m640_png, m640_rgb_p, m640_vcn_u, m640_vcn_p, m640_png / m640_vcn_p, m640_vcn_u / m640_vcn_p,
            });

            const m1080_png = try RunCase.cpuPngMulti(allocator, device, q1, &vit_sig, &vm_b, vk, png_1080, 8, 27, 48);
            const m1080_rgb_p = try RunCase.cpuRgbPoolMulti(&pool_b, q1, &vm_b, vk, rgb_1080, 1920, 1080, 8, 27, 48, allocator);
            const m1080_vcn_u = try RunCase.vcnUnpoolMulti(allocator, &vctx, device, q1, &vit_sig, &vm_b, vk, mjpeg_1080_8f, true, 8, 27, 48);
            const m1080_vcn_p = try RunCase.vcnPoolMulti(allocator, &vctx, &pool_b, q1, &vm_b, vk, mjpeg_1080_8f, true, 8);
            try out.print("[BENCH] vision_mjpeg_1080p_8f (10368 cells): cpu_png={d:.2} ms cpu_rgb_pool={d:.2} ms vcn_unpool={d:.2} ms vcn_pipe={d:.2} ms (vs_png={d:.2}x vs_unpool={d:.2}x)\n", .{
                m1080_png, m1080_rgb_p, m1080_vcn_u, m1080_vcn_p, m1080_png / m1080_vcn_p, m1080_vcn_u / m1080_vcn_p,
            });
        }

        // Full 23-block ViT 640x640 E2E: CPU PNG unpooled vs VCN pooled
        {
            const jpg_640 = try vcn.generateTestJpeg420(allocator, 640, 640, 0);
            defer allocator.free(jpg_640);
            const rgb_640 = try vcn.generateTestRgbQuadrants(allocator, 640, 640, 0);
            defer allocator.free(rgb_640);
            const png_640 = try mm.encodeStoredRgbPng(allocator, rgb_640, 640, 640);
            defer allocator.free(png_640);

            var plan = try VisionPlan.build(allocator, &.{.{ 16, 16 }});
            defer plan.deinit();
            var vm_e2e = try VisionModel.initSynthetic(allocator, device, mem_kind, .{}, plan.num_cells, 1);
            defer vm_e2e.deinit();
            try vm_e2e.uploadPlanTables(&plan);

            var pool_e2e = try VcnVisionPool.init(device, 0);
            defer pool_e2e.deinit(&vctx, q1);

            var png_ns: [5]i64 = undefined;
            for (0..6) |it| {
                const t0 = Timer.nowNs();
                var img = try mm.decodeImageBytes(allocator, png_640);
                defer img.deinit();
                const st = try device.allocMem(0, img.rgb.len, .host_pinned);
                defer device.freeMem(st);
                try device.copyH2D(st, 0, img.rgb);
                try vm_e2e.packRgbToCellsAsync(q1, vk, st.va, img.width, img.height, img.width, 0, 16, 16, null);
                try vm_e2e.encodeDeviceAsync(q1, vk, &plan, &vit_sig);
                try device.submitBarrier(q0, &.{vit_sig}, &q0_sig);
                try device.waitSignal(q0, &q0_sig, 10_000_000_000);
                const t1 = Timer.nowNs();
                if (it > 0) png_ns[it - 1] = @intCast(t1 - t0);
            }
            const e2e_png = Timer.sortP50Ms(&png_ns);

            var vcn_ns: [5]i64 = undefined;
            for (0..6) |it| {
                const t0 = Timer.nowNs();
                const ji = try vcn.parseJpegHeader(jpg_640);
                const img = mm.DecodedImage{ .allocator = allocator, .width = ji.width, .height = ji.height, .rgb = &.{}, .jpeg_bytes = jpg_640 };
                _ = try pool_e2e.ingestImagesAsync(&vctx, &vm_e2e, q1, vk, &.{img}, &.{.{ 16, 16 }});
                try vm_e2e.encodeDeviceAsync(q1, vk, &plan, &vit_sig);
                try device.submitBarrier(q0, &.{vit_sig}, &q0_sig);
                try device.waitSignal(q0, &q0_sig, 10_000_000_000);
                const t1 = Timer.nowNs();
                if (it > 0) vcn_ns[it - 1] = @intCast(t1 - t0);
            }
            const e2e_vcn = Timer.sortP50Ms(&vcn_ns);
            try out.print("[BENCH] vision_e2e_640x640 (ingest+23L_vit, 1025 tok): cpu_png={d:.2} ms vcn_pool={d:.2} ms (speedup={d:.2}x)\n", .{
                e2e_png, e2e_vcn, e2e_png / e2e_vcn,
            });
        }
    }
}

test "VisionPlan geometry calculation" {
    const allocator = std.testing.allocator;
    var plan = try VisionPlan.build(allocator, &.{ .{ 2, 2 }, .{ 1, 3 } });
    defer plan.deinit();
    try std.testing.expectEqual(@as(u32, 7), plan.num_cells);
    try std.testing.expectEqual(@as(u32, 28), plan.num_patches);
    try std.testing.expectEqual(@as(u32, 30), plan.num_tokens);
    try std.testing.expectEqual([4]i32{ 1, 3, 17, 16 }, plan.meta[1]);
    try std.testing.expectEqualSlices(i32, &.{ 0, 1, 2 }, plan.blk_prefix);
}
