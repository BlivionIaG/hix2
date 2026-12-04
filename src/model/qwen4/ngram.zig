const std = @import("std");

pub const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
pub const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
pub const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
pub const PLE_LAYER_PRIME: u64 = 10007;

pub fn splitmix64(v_in: u64) u64 {
    var v = v_in +% SPLITMIX_GAMMA;
    v = (v ^ (v >> 30)) *% SPLITMIX_M1;
    v = (v ^ (v >> 27)) *% SPLITMIX_M2;
    return v ^ (v >> 31);
}

pub fn isPrimeU64(n: u64) bool {
    if (n < 2) return false;
    if (n == 2 or n == 3) return true;
    if ((n & 1) == 0 or (n % 3) == 0) return false;
    var d: u64 = 5;
    while (d <= n / d) : (d += 6) {
        if ((n % d) == 0 or (n % (d + 2)) == 0) return false;
    }
    return true;
}

pub fn computeLayerMultipliers(
    allocator: std.mem.Allocator,
    ngram_size: u32,
    vocab_size: u32,
    seed: u64,
    ple_dense_layer_id: u32,
) ![]i64 {
    const out = try allocator.alloc(i64, ngram_size);
    const max_mult: u64 = (@as(u64, std.math.maxInt(i64))) / @max(@as(u64, 1), @as(u64, vocab_size));
    const half_bound: u64 = @max(@as(u64, 1), max_mult / 2);
    const base_seed: u64 = seed +% PLE_LAYER_PRIME *% @as(u64, ple_dense_layer_id);
    for (0..ngram_size) |i| {
        const s = splitmix64(base_seed +% SPLITMIX_GAMMA *% @as(u64, i + 1));
        out[i] = @intCast(2 * (s % half_bound) + 1);
    }
    return out;
}

pub fn computeNgramVocabSizes(
    allocator: std.mem.Allocator,
    total_heads: usize,
    base_vocab_size: u64,
    ple_dense_layer_id: u32,
) ![]i64 {
    const start_rank = @as(usize, ple_dense_layer_id) * total_heads;
    const out = try allocator.alloc(i64, total_heads);
    var cand: u64 = if (base_vocab_size < 2) 2 else base_vocab_size;
    var rank: usize = 0;
    var filled: usize = 0;
    while (filled < total_heads) : (cand += 1) {
        if (isPrimeU64(cand)) {
            if (rank >= start_rank) {
                out[filled] = @intCast(cand);
                filled += 1;
            }
            rank += 1;
        }
    }
    return out;
}

pub fn computeNgramOffsets(allocator: std.mem.Allocator, sizes: []const i64) !struct {
    offsets: []i64,
    total_vocab: u64,
} {
    const offsets = try allocator.alloc(i64, sizes.len);
    var acc: i64 = 0;
    for (sizes, 0..) |sz, i| {
        offsets[i] = acc;
        acc += sz;
    }
    return .{
        .offsets = offsets,
        .total_vocab = @intCast(acc),
    };
}

/// Computes `total_heads = (ngram_size - 1) * heads_per_ngram` row IDs per token
/// for `history[start_pos .. start_pos + count]` into `out_row_ids` (`[count * total_heads]`),
/// matching Qwen4Exp exact hash & EOS rules across chunk boundaries.
pub fn computeNgramRowIdsFromHistory(
    history: []const u32,
    start_pos: usize,
    count: usize,
    eos_token_id: u32,
    ngram_size: u32,
    heads_per_ngram: u32,
    multipliers: []const i64,
    head_vocab_sizes: []const i64,
    head_offsets: []const i64,
    out_row_ids: []u64,
) !void {
    if (ngram_size < 2 or heads_per_ngram == 0) return error.UnsupportedDimensions;
    if (start_pos > history.len or count > history.len - start_pos) return error.OutOfBounds;
    const total_heads: usize = @as(usize, ngram_size - 1) * @as(usize, heads_per_ngram);
    if (multipliers.len != ngram_size or head_vocab_sizes.len != total_heads or head_offsets.len != total_heads) {
        return error.LengthMismatch;
    }
    if (out_row_ids.len != count * total_heads) return error.LengthMismatch;

    var ctx_toks: [16]i64 = undefined;
    if (ngram_size > ctx_toks.len) return error.UnsupportedDimensions;

    for (0..count) |rel_t| {
        const abs_t = start_pos + rel_t;
        ctx_toks[0] = @intCast(history[abs_t]);
        var crossed = false;
        var shift: usize = 1;
        while (shift < ngram_size) : (shift += 1) {
            if (crossed or abs_t < shift) {
                ctx_toks[shift] = @intCast(eos_token_id);
                if (abs_t < shift) crossed = true;
            } else {
                const prev_tok = history[abs_t - shift];
                if (prev_tok == eos_token_id) crossed = true;
                ctx_toks[shift] = @intCast(prev_tok);
            }
        }

        const base = rel_t * total_heads;
        for (0..total_heads) |g| {
            const order: usize = (g / @as(usize, heads_per_ngram)) + 2;
            var mixed: i64 = ctx_toks[0] *% multipliers[0];
            var k: usize = 1;
            while (k < order) : (k += 1) {
                mixed ^= ctx_toks[k] *% multipliers[k];
            }
            const sz = head_vocab_sizes[g];
            var rem = @rem(mixed, sz);
            if (rem < 0) rem += sz;
            out_row_ids[base + g] = @intCast(rem + head_offsets[g]);
        }
    }
}

/// Computes `total_heads = (ngram_size - 1) * heads_per_ngram` row IDs per token
/// into `out_row_ids` (`[tokens.len * total_heads]`), matching Qwen4Exp exact hash & EOS rules.
pub fn computeTokenNgramRowIds(
    tokens: []const u32,
    eos_token_id: u32,
    ngram_size: u32,
    heads_per_ngram: u32,
    multipliers: []const i64,
    head_vocab_sizes: []const i64,
    head_offsets: []const i64,
    out_row_ids: []u64,
) !void {
    return computeNgramRowIdsFromHistory(
        tokens,
        0,
        tokens.len,
        eos_token_id,
        ngram_size,
        heads_per_ngram,
        multipliers,
        head_vocab_sizes,
        head_offsets,
        out_row_ids,
    );
}

pub fn shardIndexAndLocalRow(row_id: u64, shard_rows: u64) struct { shard_idx: usize, local_row: usize } {
    return .{
        .shard_idx = @intCast(row_id / shard_rows),
        .local_row = @intCast(row_id % shard_rows),
    };
}

pub const NgramTableSpec = struct {
    total_vocab: u64,
    padded_vocab: u64,
    shard_rows: u64,
    split_parts: u32,
    head_dim: u32,
};

pub fn computeTableSpec(
    head_vocab_sizes: []const i64,
    split_parts: u32,
    divisible_by: u32,
    head_dim: u32,
) NgramTableSpec {
    var total_vocab: u64 = 0;
    for (head_vocab_sizes) |s| total_vocab += @intCast(s);
    const div: u64 = @max(@as(u64, 1), @as(u64, divisible_by));
    const padded_vocab = ((total_vocab + div - 1) / div) * div;
    const parts: u64 = @max(@as(u64, 1), @as(u64, split_parts));
    const shard_rows = (padded_vocab + parts - 1) / parts;
    return .{
        .total_vocab = total_vocab,
        .padded_vocab = padded_vocab,
        .shard_rows = shard_rows,
        .split_parts = split_parts,
        .head_dim = head_dim,
    };
}

pub const ShardInt8View = struct {
    rows: usize,
    row_i8: []const i8,
    row_scale_f16: []const u16,
};

/// Gathers `E[t, 0..total_heads * head_dim]` in f16 from unrotated `int8row` shards.
pub fn gatherInt8ShardsToF16(
    row_ids: []const u64,
    shards: []const ShardInt8View,
    spec: NgramTableSpec,
    out_f16: []u16,
) !void {
    const hd: usize = @intCast(spec.head_dim);
    if (out_f16.len != row_ids.len * hd) return error.LengthMismatch;
    for (row_ids, 0..) |rid, idx| {
        const loc = shardIndexAndLocalRow(rid, spec.shard_rows);
        if (loc.shard_idx >= shards.len) return error.InvalidShardIndex;
        const sh = shards[loc.shard_idx];
        if (loc.local_row >= sh.rows) return error.InvalidRowIndex;
        const sc: f32 = @floatCast(@as(f16, @bitCast(sh.row_scale_f16[loc.local_row])));
        const src_row = sh.row_i8[loc.local_row * hd .. (loc.local_row + 1) * hd];
        const dst_row = out_f16[idx * hd .. (idx + 1) * hd];
        for (src_row, dst_row) |qv, *dst| {
            dst.* = @bitCast(@as(f16, @floatCast(@as(f32, @floatFromInt(qv)) * sc)));
        }
    }
}

test "splitmix64 multipliers, prime sizes, EOS masking, and int8row gather" {
    const mults = try computeLayerMultipliers(std.testing.allocator, 3, 248_320, 1234, 0);
    defer std.testing.allocator.free(mults);
    try std.testing.expectEqual(@as(usize, 3), mults.len);
    for (mults) |m| try std.testing.expect((m & 1) == 1);

    const sizes = try computeNgramVocabSizes(std.testing.allocator, 16, 10_000_000, 0);
    defer std.testing.allocator.free(sizes);
    // First prime >= 10_000_000 is 10_000_019.
    try std.testing.expectEqual(@as(i64, 10_000_019), sizes[0]);
    try std.testing.expectEqual(@as(i64, 10_000_079), sizes[1]);

    const off_res = try computeNgramOffsets(std.testing.allocator, sizes);
    defer std.testing.allocator.free(off_res.offsets);

    // Check EOS predecessor masking: in [100, eos, 200], t=2 sees tok_1 = eos AND tok_2 = eos
    // identically to [999, eos, 200] at t=2!
    const eos: u32 = 248_044;
    const seq_a = [_]u32{ 100, eos, 200 };
    const seq_b = [_]u32{ 999, eos, 200 };
    var ids_a: [3 * 16]u64 = undefined;
    var ids_b: [3 * 16]u64 = undefined;
    try computeTokenNgramRowIds(&seq_a, eos, 3, 8, mults, sizes, off_res.offsets, &ids_a);
    try computeTokenNgramRowIds(&seq_b, eos, 3, 8, mults, sizes, off_res.offsets, &ids_b);
    try std.testing.expectEqualSlices(u64, ids_a[32..48], ids_b[32..48]);

    // Incremental history lookup [0..2], [2..3], [3..4] must match full [0..4] across EOS.
    const seq_full = [_]u32{ 100, eos, 200, 300 };
    var ids_full: [4 * 16]u64 = undefined;
    try computeTokenNgramRowIds(&seq_full, eos, 3, 8, mults, sizes, off_res.offsets, &ids_full);
    var ids_chunked: [4 * 16]u64 = undefined;
    try computeNgramRowIdsFromHistory(&seq_full, 0, 2, eos, 3, 8, mults, sizes, off_res.offsets, ids_chunked[0 .. 2 * 16]);
    try computeNgramRowIdsFromHistory(&seq_full, 2, 1, eos, 3, 8, mults, sizes, off_res.offsets, ids_chunked[2 * 16 .. 3 * 16]);
    try computeNgramRowIdsFromHistory(&seq_full, 3, 1, eos, 3, 8, mults, sizes, off_res.offsets, ids_chunked[3 * 16 .. 4 * 16]);
    try std.testing.expectEqualSlices(u64, &ids_full, &ids_chunked);

    // Check synthetic int8row shard lookup
    const tiny_sizes = [_]i64{ 7, 11 };
    const tiny_offs = try computeNgramOffsets(std.testing.allocator, &tiny_sizes);
    defer std.testing.allocator.free(tiny_offs.offsets);
    const spec = computeTableSpec(&tiny_sizes, 2, 4, 4);
    try std.testing.expectEqual(@as(u64, 20), spec.padded_vocab);
    try std.testing.expectEqual(@as(u64, 10), spec.shard_rows);

    var s0_i8: [10 * 4]i8 = @splat(0);
    var s0_sc: [10]u16 = @splat(@bitCast(@as(f16, 1.0)));
    var s1_i8: [10 * 4]i8 = @splat(0);
    var s1_sc: [10]u16 = @splat(@bitCast(@as(f16, 1.0)));
    s0_i8[3 * 4 ..][0..4].* = .{ 2, -4, 6, -8 };
    s0_sc[3] = @bitCast(@as(f16, 0.25));
    s1_i8[2 * 4 ..][0..4].* = .{ 1, 2, 3, 4 };
    s1_sc[2] = @bitCast(@as(f16, 0.5));

    const views = [_]ShardInt8View{
        .{ .rows = 10, .row_i8 = &s0_i8, .row_scale_f16 = &s0_sc },
        .{ .rows = 10, .row_i8 = &s1_i8, .row_scale_f16 = &s1_sc },
    };
    const q_rids = [_]u64{ 3, 12 };
    var gathered: [2 * 4]u16 = undefined;
    try gatherInt8ShardsToF16(&q_rids, &views, spec, &gathered);
    try std.testing.expectEqual(@as(f16, 0.5), @as(f16, @bitCast(gathered[0])));
    try std.testing.expectEqual(@as(f16, -2.0), @as(f16, @bitCast(gathered[3])));
    try std.testing.expectEqual(@as(f16, 0.5), @as(f16, @bitCast(gathered[4])));
    try std.testing.expectEqual(@as(f16, 2.0), @as(f16, @bitCast(gathered[7])));
}
