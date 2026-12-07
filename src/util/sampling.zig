const std = @import("std");
const common = @import("common.zig");

pub const SamplingParams = struct {
    max_tokens: u32 = 32,
    temperature: f32 = 0.0,
    top_p: f32 = 1.0,
    top_k: u32 = 0,
    seed: u64 = 0,
    stream: bool = false,
    /// Speech output (LFM3-Omni): 0 = text only, 1 = interleaved text + audio, 2 = audio only (TTS).
    speech: u8 = 0,
};

pub fn randU01FromSeed(seed: u64, step: u64) f32 {
    const z = common.splitmix64Mix(seed ^ (step *% common.SPLITMIX_GAMMA));
    const mant: u32 = @truncate((z >> 40) & 0x00FF_FFFF);
    const u = (@as(f32, @floatFromInt(mant)) + 0.5) / 16777216.0;
    return @min(0.9999999, @max(1.0e-7, u));
}

pub fn nextPrngU01(prng_state: *u64, seed: u64) f64 {
    var x = if (seed != 0) seed ^ prng_state.* else prng_state.*;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    prng_state.* = x *% 0x2545F4914F6CDD1D;
    return @as(f64, @floatFromInt(prng_state.* >> 11)) / @as(f64, 1 << 53);
}

pub inline fn applySoftcap(raw: f32, softcap: f32) f32 {
    if (softcap <= 0.0) return raw;
    return @floatCast(std.math.tanh(@as(f64, raw) / @as(f64, softcap)) * @as(f64, softcap));
}

pub fn sampleFromLogits(logits: []const f32, sp: SamplingParams, softcap: f32, rand_u: f64) u32 {
    const n = logits.len;
    if (n == 0) return 0;

    if (sp.temperature <= 0.0) {
        var best_idx: u32 = 0;
        var best_v: f32 = logits[0];
        for (logits[1..], 1..) |v, idx| {
            if (v > best_v) {
                best_v = v;
                best_idx = @intCast(idx);
            }
        }
        return best_idx;
    }

    var g_max: f32 = -1.0e30;
    var g_min: f32 = 1.0e30;
    var argmax_i: u32 = 0;
    for (logits, 0..) |raw, idx| {
        const v = applySoftcap(raw, softcap);
        if (v > g_max) {
            g_max = v;
            argmax_i = @intCast(idx);
        }
        if (v < g_min) g_min = v;
    }

    var l_thr: f32 = g_min;
    if (sp.top_k > 0 and sp.top_k < n) {
        var lo: f32 = g_min;
        var hi: f32 = g_max;
        for (0..24) |_| {
            const mid = 0.5 * (lo + hi);
            var cnt: usize = 0;
            for (logits) |raw| {
                if (applySoftcap(raw, softcap) >= mid) cnt += 1;
            }
            if (cnt >= sp.top_k) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        l_thr = lo;
    }

    const inv_t: f64 = 1.0 / @as(f64, sp.temperature);
    const g_max_64: f64 = g_max;
    var tot_k: f64 = 0.0;
    for (logits) |raw| {
        const v = applySoftcap(raw, softcap);
        if (v >= l_thr) {
            tot_k += @exp((@as(f64, v) - g_max_64) * inv_t);
        }
    }

    if (sp.top_p > 0.0 and sp.top_p < 1.0 and tot_k > 0.0) {
        var lo: f32 = l_thr;
        var hi: f32 = g_max;
        const target_sum: f64 = @as(f64, sp.top_p) * tot_k;
        for (0..24) |_| {
            const mid = 0.5 * (lo + hi);
            var partial: f64 = 0.0;
            for (logits) |raw| {
                const v = applySoftcap(raw, softcap);
                if (v >= mid) {
                    partial += @exp((@as(f64, v) - g_max_64) * inv_t);
                }
            }
            if (partial >= target_sum) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        l_thr = lo;
    }

    var tot_f: f64 = 0.0;
    for (logits) |raw| {
        const v = applySoftcap(raw, softcap);
        if (v >= l_thr) {
            tot_f += @exp((@as(f64, v) - g_max_64) * inv_t);
        }
    }
    if (!(tot_f > 0.0)) return argmax_i;

    const tgt: f64 = rand_u * tot_f;
    var cdf: f64 = 0.0;
    var picked: u32 = argmax_i;
    for (logits, 0..) |raw, idx| {
        const v = applySoftcap(raw, softcap);
        if (v >= l_thr) {
            cdf += @exp((@as(f64, v) - g_max_64) * inv_t);
            picked = @intCast(idx);
            if (cdf >= tgt) break;
        }
    }
    return picked;
}

test "greedy argmax and softcap sampling basics" {
    const logits = [_]f32{ 1.0, 4.0, 2.5, -1.0 };
    try std.testing.expectEqual(@as(u32, 1), sampleFromLogits(&logits, .{}, 30.0, 0.5));
    try std.testing.expectEqual(@as(u32, 1), sampleFromLogits(&logits, .{ .temperature = 0.8, .top_k = 1 }, 30.0, 0.25));
}
