//! Zero-ROCm Vulkan Tier 1 `hix2-kir` SPIR-V bundle registry & manifest emitter.
//!
//! Catalogs every Tier 1 kernel across:
//!   - `ops.zig` (5 shared core ops)
//!   - `tier1_ops.zig` (22 Wave K3a/K3b/K3c core & tiled GEMM ops)
//!   - `model_blocks.zig` (16 Wave K4a/K4b/K4c portable model blocks)
//! Total: 43 validated Wave32 / SIMD32 / Subgroup32 kernels.
//!
//! Zero runtime dependencies: consumed at build/test/bring-up time to emit the
//! combined SPIR-V 1.6 bundle and JSON manifest for `src/hal/vulkan_hal.zig`.

const std = @import("std");
const ast = @import("ast.zig");
const ops = @import("ops.zig");
const tier1_ops = @import("tier1_ops.zig");
const model_blocks = @import("model_blocks.zig");
const emit_spirv = @import("emit_spirv.zig");

pub const total_tier1_kernels: usize = 5 + 7 + 8 + 7 + 6 + 6 + 4;

pub const KernelGroup = enum {
    shared_ops,
    tier1_k3a,
    tier1_k3b,
    tier1_k3c,
    model_qwen4,
    model_dsv41_mistral5,
    model_other,

    pub fn label(self: KernelGroup) []const u8 {
        return switch (self) {
            .shared_ops => "shared_ops",
            .tier1_k3a => "tier1_k3a",
            .tier1_k3b => "tier1_k3b",
            .tier1_k3c => "tier1_k3c",
            .model_qwen4 => "model_qwen4",
            .model_dsv41_mistral5 => "model_dsv41_mistral5",
            .model_other => "model_other",
        };
    }
};

pub const KernelEntry = struct {
    name: []const u8,
    group: KernelGroup,
    block_threads: u32,
    lds_bytes: u32,
    num_params: u32,
    num_buffer_params: u32,
    push_const_bytes: u32,
};

pub fn groupForIndex(idx: usize) KernelGroup {
    if (idx < 5) return .shared_ops;
    if (idx < 12) return .tier1_k3a;
    if (idx < 20) return .tier1_k3b;
    if (idx < 27) return .tier1_k3c;
    if (idx < 33) return .model_qwen4;
    if (idx < 39) return .model_dsv41_mistral5;
    return .model_other;
}

/// Computes scalar push-constant struct size matching `emit_spirv.zig` (4-byte slots).
pub fn kernelPushConstBytes(k: *const ast.Kernel) u32 {
    var bytes: u32 = 0;
    for (k.params) |p| {
        if (p.kind == .scalar) {
            bytes += 4;
        }
    }
    return bytes;
}

pub fn kernelBufferCount(k: *const ast.Kernel) u32 {
    var count: u32 = 0;
    for (k.params) |p| {
        if (p.kind != .scalar) count += 1;
    }
    return count;
}

pub fn deinitAllTier1Kernels(kernels: *[total_tier1_kernels]ast.Kernel, allocator: std.mem.Allocator) void {
    for (kernels) |*k| k.deinit(allocator);
}

/// Builds and validates all 43 Tier 1 `hix2-kir` kernels in fixed deterministic order.
pub fn buildAllTier1Kernels(allocator: std.mem.Allocator) ![total_tier1_kernels]ast.Kernel {
    var out: [total_tier1_kernels]ast.Kernel = undefined;
    var filled: usize = 0;
    errdefer for (out[0..filled]) |*k| k.deinit(allocator);

    var s0 = try ops.buildAllSharedOps(allocator);
    for (&s0) |*k| {
        out[filled] = k.*;
        filled += 1;
    }
    var s1 = try tier1_ops.buildAllTier1Ops(allocator);
    for (&s1) |*k| {
        out[filled] = k.*;
        filled += 1;
    }
    var s2 = try tier1_ops.buildAllTier1K3bOps(allocator);
    for (&s2) |*k| {
        out[filled] = k.*;
        filled += 1;
    }
    var s3 = try tier1_ops.buildAllTier1K3cOps(allocator);
    for (&s3) |*k| {
        out[filled] = k.*;
        filled += 1;
    }
    var s4 = try model_blocks.buildAllQwen4Tier1Blocks(allocator);
    for (&s4) |*k| {
        out[filled] = k.*;
        filled += 1;
    }
    var s5 = try model_blocks.buildAllDsv41Mistral5Tier1Blocks(allocator);
    for (&s5) |*k| {
        out[filled] = k.*;
        filled += 1;
    }
    var s6 = try model_blocks.buildAllRemainingTier1Blocks(allocator);
    for (&s6) |*k| {
        out[filled] = k.*;
        filled += 1;
    }

    for (&out) |*k| try k.validate();
    return out;
}

/// Builds the deterministic manifest table for all 43 Tier 1 kernels.
pub fn buildManifest(kernels: *const [total_tier1_kernels]ast.Kernel) [total_tier1_kernels]KernelEntry {
    var entries: [total_tier1_kernels]KernelEntry = undefined;
    for (kernels, 0..) |*k, i| {
        entries[i] = .{
            .name = k.name,
            .group = groupForIndex(i),
            .block_threads = k.block_threads,
            .lds_bytes = k.ldsBytes(),
            .num_params = @intCast(k.params.len),
            .num_buffer_params = kernelBufferCount(k),
            .push_const_bytes = kernelPushConstBytes(k),
        };
    }
    return entries;
}

pub fn findManifestEntry(entries: []const KernelEntry, name: []const u8) ?KernelEntry {
    for (entries) |e| {
        if (std.mem.eql(u8, e.name, name)) return e;
    }
    return null;
}

/// Emits a deterministic JSON manifest describing every kernel in the Vulkan Tier 1 bundle.
pub fn emitManifestJson(entries: []const KernelEntry, allocator: std.mem.Allocator) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(allocator);

    try buf.print(allocator, "{{\"format\":\"hix2-kir-vulkan-bundle/1\",\"wave_size\":{d},\"kernel_count\":{d},\"kernels\":[", .{ ast.wave_size, entries.len });
    for (entries, 0..) |e, i| {
        if (i != 0) try buf.append(allocator, ',');
        try buf.print(
            allocator,
            "{{\"name\":\"{s}\",\"group\":\"{s}\",\"block_threads\":{d},\"lds_bytes\":{d},\"num_params\":{d},\"buffer_bindings\":{d},\"push_const_bytes\":{d}}}",
            .{ e.name, e.group.label(), e.block_threads, e.lds_bytes, e.num_params, e.num_buffer_params, e.push_const_bytes },
        );
    }
    try buf.appendSlice(allocator, "]}\n");
    return buf.toOwnedSlice(allocator);
}

/// Emits the complete combined zero-ROCm SPIR-V 1.6 bundle for all 43 Tier 1 kernels.
pub fn emitCombinedSpirvBundle(allocator: std.mem.Allocator) ![]u8 {
    var kernels = try buildAllTier1Kernels(allocator);
    defer deinitAllTier1Kernels(&kernels, allocator);
    return try emit_spirv.emitModule(&kernels, allocator);
}
