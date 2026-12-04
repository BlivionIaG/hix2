const std = @import("std");
const linux = std.os.linux;

pub fn nowNs() i128 {
    var ts: linux.timespec = undefined;
    _ = linux.clock_gettime(.MONOTONIC, &ts);
    return @as(i128, ts.sec) * 1_000_000_000 + ts.nsec;
}

pub fn f16BitsToF32(b: u16) f32 {
    return @floatCast(@as(f16, @bitCast(b)));
}

pub fn f16BitsToF64(b: u16) f64 {
    return @floatCast(@as(f16, @bitCast(b)));
}

pub fn bf16BitsToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub fn bf16BitsToF64(b: u16) f64 {
    return @floatCast(bf16BitsToF32(b));
}

pub fn bf16BitsToF16Bits(b: u16) u16 {
    return @bitCast(@as(f16, @floatCast(bf16BitsToF32(b))));
}

pub fn bf16BytesToF16(allocator: std.mem.Allocator, src_bytes: []const u8) ![]u16 {
    if ((src_bytes.len & 1) != 0) return error.LengthMismatch;
    const n = src_bytes.len / 2;
    const out = try allocator.alloc(u16, n);
    for (0..n) |i| {
        const b = std.mem.readInt(u16, src_bytes[i * 2 ..][0..2], .little);
        out[i] = bf16BitsToF16Bits(b);
    }
    return out;
}

pub fn bf16BytesToF32(allocator: std.mem.Allocator, src_bytes: []const u8) ![]f32 {
    if ((src_bytes.len & 1) != 0) return error.LengthMismatch;
    const n = src_bytes.len / 2;
    const out = try allocator.alloc(f32, n);
    for (0..n) |i| {
        const b = std.mem.readInt(u16, src_bytes[i * 2 ..][0..2], .little);
        out[i] = bf16BitsToF32(b);
    }
    return out;
}

pub fn cosineSimilarityF32(a: []const f32, b: []const f32) f64 {
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |x, y| {
        const fx: f64 = @floatCast(x);
        const fy: f64 = @floatCast(y);
        dot += fx * fy;
        na += fx * fx;
        nb += fy * fy;
    }
    const denom = @sqrt(na) * @sqrt(nb);
    return if (denom > 0.0) (dot / denom) else 0.0;
}

pub fn cosineSimilarityBf16(a: []const u16, b: []const u16) f64 {
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |xb, yb| {
        const fx: f64 = bf16BitsToF64(xb);
        const fy: f64 = bf16BitsToF64(yb);
        dot += fx * fy;
        na += fx * fx;
        nb += fy * fy;
    }
    const denom = @sqrt(na) * @sqrt(nb);
    return if (denom > 0.0) (dot / denom) else 0.0;
}

pub fn rankInLogits(logits: []const f32, tok: u32) usize {
    if (tok >= logits.len) return logits.len + 1;
    const tv = logits[tok];
    var rank: usize = 1;
    for (logits) |v| {
        if (v > tv) rank += 1;
    }
    return rank;
}

pub fn writeAllFd(fd: linux.fd_t, data: []const u8) !void {
    var off: usize = 0;
    while (off < data.len) {
        const w = linux.write(fd, data[off..].ptr, data.len - off);
        const err = linux.errno(w);
        if (err != .SUCCESS) {
            if (err == .INTR or err == .AGAIN) continue;
            return error.WriteFailed;
        }
        if (w == 0) return error.WriteFailed;
        off += w;
    }
}
