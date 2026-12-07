const std = @import("std");

/// C-ABI vtable of CPU SIMD kernels parameterized by vector width `W` (4=scalar, 8=AVX2, 16=AVX-512).
pub const KernelVTable = struct {
    dot_f16_f32: *const fn (a: [*]const u16, b: [*]const u16, n: usize) callconv(.c) f32,
    dot_f32_f16: *const fn (a: [*]const f32, b: [*]const u16, n: usize) callconv(.c) f32,
    dot_f32_f32: *const fn (a: [*]const f32, b: [*]const f32, n: usize) callconv(.c) f32,
    axpy_f32: *const fn (dst: [*]f32, src: [*]const f32, scale: f32, n: usize) callconv(.c) void,
    axpy_f16_to_f32: *const fn (dst: [*]f32, src: [*]const u16, scale: f32, n: usize) callconv(.c) void,
    gemm_f16_row_range: *const fn (
        x: [*]const u16,
        w: [*]const u16,
        out_f16: ?[*]u16,
        out_f32: ?[*]f32,
        m: usize,
        k: usize,
        ldx: usize,
        ldo: usize,
        n_start: usize,
        n_end: usize,
    ) callconv(.c) void,
    gemm_f32_f16w_row_range: *const fn (
        x: [*]const f32,
        w: [*]const u16,
        bias: ?[*]const f32,
        out: [*]f32,
        m: usize,
        k: usize,
        ldx: usize,
        ldo: usize,
        n_start: usize,
        n_end: usize,
    ) callconv(.c) void,
    rmsnorm_f16_row: *const fn (x: [*]const u16, w: [*]const u16, resid: ?[*]const u16, out: [*]u16, n: usize, eps: f32) callconv(.c) void,
    layernorm_f16_row: *const fn (x: [*]const u16, w: [*]const u16, b: ?[*]const u16, out: [*]u16, n: usize, eps: f32) callconv(.c) void,
    layernorm_f32_row: *const fn (x: [*]const f32, w: [*]const f32, b: ?[*]const f32, out: [*]f32, n: usize, eps: f32) callconv(.c) void,
    swiglu_f16: *const fn (a: [*]const u16, b: [*]const u16, out: [*]u16, n: usize) callconv(.c) void,
    swiglu_f32: *const fn (a: [*]const f32, b: [*]const f32, out: [*]f32, n: usize) callconv(.c) void,
    swiglu_softcap_f16: *const fn (gate: [*]const f32, up: [*]const f32, out: [*]u16, n: usize, gate_cap: f32, up_cap: f32) callconv(.c) void,
    add_f16: *const fn (a: [*]const u16, b: [*]const u16, out: [*]u16, n: usize) callconv(.c) void,
    fwht128_f32: *const fn (buf: [*]f32, scale: f32) callconv(.c) void,
    hi2_v4_gemv_rows: *const fn (
        x_f16: [*]const u16,
        packed_w: [*]const u8,
        scales_f16: [*]const u16,
        out_f32: [*]f32,
        k: usize,
        bpw: u32,
        row_start: usize,
        row_end: usize,
    ) callconv(.c) void,
    hi2_v5_gemv_i8_rows: *const fn (
        x_i8: [*]const i8,
        x_scales: [*]const f32,
        packed_w: [*]const u8,
        w_scales: [*]const u16,
        out_f32: [*]f32,
        k: usize,
        row_start: usize,
        row_end: usize,
    ) callconv(.c) void,
};

/// Normative HI2 v4.1 Lloyd-Max unit Gaussian FP16 levels (matches `src/loader/hi2_repack.zig`).
pub const GAUSS_LM_2 = [4]u16{ 0xbe0b, 0xb73f, 0x373f, 0x3e0b };
pub const GAUSS_LM_3 = [8]u16{ 0xc04e, 0xbd60, 0xba0c, 0xb3d8, 0x33d8, 0x3a0c, 0x3d60, 0x404e };
pub const GAUSS_LM_4 = [16]u16{
    0xc177, 0xc023, 0xbe78, 0xbd06, 0xbb89, 0xb940, 0xb635, 0xb01b,
    0x301b, 0x3635, 0x3940, 0x3b89, 0x3d06, 0x3e78, 0x4023, 0x4177,
};

/// Normative HI2 v5.0 signed int8 Lloyd-Max N(0,1) 4-bit codebook (matches `src/loader/hi2_v5.zig`).
pub const GAUSS_LM_I8_4 = [16]i8{
    -127, -99, -77, -60, -45, -32, -19, -6,
    6,    19,  32,  45,  60,  77,  99,  127,
};

fn buildF32Table(comptime N: usize, comptime cb: [N]u16) [N]f32 {
    var out: [N]f32 = undefined;
    for (0..N) |i| {
        out[i] = @floatCast(@as(f16, @bitCast(cb[i])));
    }
    return out;
}

const CB2_F32 = buildF32Table(4, GAUSS_LM_2);
const CB3_F32 = buildF32Table(8, GAUSS_LM_3);
const CB4_F32 = buildF32Table(16, GAUSS_LM_4);

inline fn f16BitsToF32(b: u16) f32 {
    return @floatCast(@as(f16, @bitCast(b)));
}

inline fn f32ToF16Bits(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

/// Generic SIMD kernel implementation parameterized by lane width `W` (4=scalar, 8=AVX2, 16=AVX-512).
pub fn Impl(comptime W: comptime_int) type {
    comptime {
        if (W != 4 and W != 8 and W != 16) {
            @compileError("kernels_isa.Impl requires W in {4, 8, 16}");
        }
    }

    const VecF32 = @Vector(W, f32);
    const VecF16 = @Vector(W, f16);
    const VecU16 = @Vector(W, u16);
    const VecI8 = @Vector(W, i8);
    const VecI32 = @Vector(W, i32);

    return struct {
        inline fn loadF16AsF32(ptr: [*]const u16) VecF32 {
            const raw: VecU16 = @as(*align(1) const VecU16, @ptrCast(ptr)).*;
            const h: VecF16 = @bitCast(raw);
            return @floatCast(h);
        }

        inline fn storeF32AsF16(ptr: [*]u16, v: VecF32) void {
            const h: VecF16 = @floatCast(v);
            const raw: VecU16 = @bitCast(h);
            @as(*align(1) VecU16, @ptrCast(ptr)).* = raw;
        }

        inline fn loadF32(ptr: [*]const f32) VecF32 {
            return @as(*align(1) const VecF32, @ptrCast(ptr)).*;
        }

        inline fn storeF32(ptr: [*]f32, v: VecF32) void {
            @as(*align(1) VecF32, @ptrCast(ptr)).* = v;
        }

        inline fn loadI8AsI32(ptr: [*]const i8) VecI32 {
            const v: VecI8 = @as(*align(1) const VecI8, @ptrCast(ptr)).*;
            return @intCast(v);
        }

        inline fn roundF16Vec(v: VecF32) VecF32 {
            const h: VecF16 = @floatCast(v);
            return @floatCast(h);
        }

        inline fn tanhVec(x: VecF32) VecF32 {
            const lo: VecF32 = @splat(-10.0);
            const hi: VecF32 = @splat(10.0);
            const two: VecF32 = @splat(2.0);
            const one: VecF32 = @splat(1.0);
            const cx = @min(@max(x, lo), hi);
            const e2 = @exp(cx * two);
            return (e2 - one) / (e2 + one);
        }

        inline fn siluVec(x: VecF32) VecF32 {
            const one: VecF32 = @splat(1.0);
            return x / (one + @exp(-x));
        }

        inline fn dotF16Slice(a: [*]const u16, b: [*]const u16, n: usize) f32 {
            var acc: VecF32 = @splat(0.0);
            var i: usize = 0;
            while (i + W <= n) : (i += W) {
                const va = loadF16AsF32(a + i);
                const vb = loadF16AsF32(b + i);
                acc = @mulAdd(VecF32, va, vb, acc);
            }
            var sum: f32 = @reduce(.Add, acc);
            while (i < n) : (i += 1) {
                sum = @mulAdd(f32, f16BitsToF32(a[i]), f16BitsToF32(b[i]), sum);
            }
            return sum;
        }

        inline fn dotF32F16Slice(a: [*]const f32, b: [*]const u16, n: usize) f32 {
            var acc: VecF32 = @splat(0.0);
            var i: usize = 0;
            while (i + W <= n) : (i += W) {
                const va = loadF32(a + i);
                const vb = loadF16AsF32(b + i);
                acc = @mulAdd(VecF32, va, vb, acc);
            }
            var sum: f32 = @reduce(.Add, acc);
            while (i < n) : (i += 1) {
                sum = @mulAdd(f32, a[i], f16BitsToF32(b[i]), sum);
            }
            return sum;
        }

        pub fn dot_f16_f32(a: [*]const u16, b: [*]const u16, n: usize) callconv(.c) f32 {
            return dotF16Slice(a, b, n);
        }

        pub fn dot_f32_f16(a: [*]const f32, b: [*]const u16, n: usize) callconv(.c) f32 {
            return dotF32F16Slice(a, b, n);
        }

        pub fn dot_f32_f32(a: [*]const f32, b: [*]const f32, n: usize) callconv(.c) f32 {
            var acc: VecF32 = @splat(0.0);
            var i: usize = 0;
            while (i + W <= n) : (i += W) {
                const va = loadF32(a + i);
                const vb = loadF32(b + i);
                acc = @mulAdd(VecF32, va, vb, acc);
            }
            var sum: f32 = @reduce(.Add, acc);
            while (i < n) : (i += 1) {
                sum = @mulAdd(f32, a[i], b[i], sum);
            }
            return sum;
        }

        pub fn axpy_f32(dst: [*]f32, src: [*]const f32, scale: f32, n: usize) callconv(.c) void {
            const vscale: VecF32 = @splat(scale);
            var i: usize = 0;
            while (i + W <= n) : (i += W) {
                const vd = loadF32(dst + i);
                const vs = loadF32(src + i);
                storeF32(dst + i, @mulAdd(VecF32, vscale, vs, vd));
            }
            while (i < n) : (i += 1) {
                dst[i] = @mulAdd(f32, scale, src[i], dst[i]);
            }
        }

        pub fn axpy_f16_to_f32(dst: [*]f32, src: [*]const u16, scale: f32, n: usize) callconv(.c) void {
            const vscale: VecF32 = @splat(scale);
            var i: usize = 0;
            while (i + W <= n) : (i += W) {
                const vd = loadF32(dst + i);
                const vs = loadF16AsF32(src + i);
                storeF32(dst + i, @mulAdd(VecF32, vscale, vs, vd));
            }
            while (i < n) : (i += 1) {
                dst[i] = @mulAdd(f32, scale, f16BitsToF32(src[i]), dst[i]);
            }
        }

        inline fn storeGemmResult(
            out_f16: ?[*]u16,
            out_f32: ?[*]f32,
            idx: usize,
            val: f32,
        ) void {
            if (out_f16) |o16| o16[idx] = f32ToF16Bits(val);
            if (out_f32) |o32| o32[idx] = val;
        }

        pub fn gemm_f16_row_range(
            x: [*]const u16,
            w: [*]const u16,
            out_f16: ?[*]u16,
            out_f32: ?[*]f32,
            m: usize,
            k: usize,
            ldx: usize,
            ldo: usize,
            n_start: usize,
            n_end: usize,
        ) callconv(.c) void {
            if (m == 0 or n_start >= n_end) return;
            var n: usize = n_start;

            // 4-row-unrolled SIMD FMA micro-kernel
            while (n + 4 <= n_end) : (n += 4) {
                const w0 = w + (n + 0) * k;
                const w1 = w + (n + 1) * k;
                const w2 = w + (n + 2) * k;
                const w3 = w + (n + 3) * k;

                var t: usize = 0;
                while (t + 2 <= m) : (t += 2) {
                    const xt0 = x + (t + 0) * ldx;
                    const xt1 = x + (t + 1) * ldx;
                    var a00: VecF32 = @splat(0.0);
                    var a10: VecF32 = @splat(0.0);
                    var a20: VecF32 = @splat(0.0);
                    var a30: VecF32 = @splat(0.0);
                    var a01: VecF32 = @splat(0.0);
                    var a11: VecF32 = @splat(0.0);
                    var a21: VecF32 = @splat(0.0);
                    var a31: VecF32 = @splat(0.0);

                    var j: usize = 0;
                    while (j + W <= k) : (j += W) {
                        const vx0 = loadF16AsF32(xt0 + j);
                        const vx1 = loadF16AsF32(xt1 + j);
                        const vw0 = loadF16AsF32(w0 + j);
                        const vw1 = loadF16AsF32(w1 + j);
                        const vw2 = loadF16AsF32(w2 + j);
                        const vw3 = loadF16AsF32(w3 + j);
                        a00 = @mulAdd(VecF32, vx0, vw0, a00);
                        a10 = @mulAdd(VecF32, vx0, vw1, a10);
                        a20 = @mulAdd(VecF32, vx0, vw2, a20);
                        a30 = @mulAdd(VecF32, vx0, vw3, a30);
                        a01 = @mulAdd(VecF32, vx1, vw0, a01);
                        a11 = @mulAdd(VecF32, vx1, vw1, a11);
                        a21 = @mulAdd(VecF32, vx1, vw2, a21);
                        a31 = @mulAdd(VecF32, vx1, vw3, a31);
                    }
                    var s00: f32 = @reduce(.Add, a00);
                    var s10: f32 = @reduce(.Add, a10);
                    var s20: f32 = @reduce(.Add, a20);
                    var s30: f32 = @reduce(.Add, a30);
                    var s01: f32 = @reduce(.Add, a01);
                    var s11: f32 = @reduce(.Add, a11);
                    var s21: f32 = @reduce(.Add, a21);
                    var s31: f32 = @reduce(.Add, a31);
                    while (j < k) : (j += 1) {
                        const x0 = f16BitsToF32(xt0[j]);
                        const x1 = f16BitsToF32(xt1[j]);
                        const fw0 = f16BitsToF32(w0[j]);
                        const fw1 = f16BitsToF32(w1[j]);
                        const fw2 = f16BitsToF32(w2[j]);
                        const fw3 = f16BitsToF32(w3[j]);
                        s00 = @mulAdd(f32, x0, fw0, s00);
                        s10 = @mulAdd(f32, x0, fw1, s10);
                        s20 = @mulAdd(f32, x0, fw2, s20);
                        s30 = @mulAdd(f32, x0, fw3, s30);
                        s01 = @mulAdd(f32, x1, fw0, s01);
                        s11 = @mulAdd(f32, x1, fw1, s11);
                        s21 = @mulAdd(f32, x1, fw2, s21);
                        s31 = @mulAdd(f32, x1, fw3, s31);
                    }
                    const o0 = (t + 0) * ldo + n;
                    const o1 = (t + 1) * ldo + n;
                    storeGemmResult(out_f16, out_f32, o0 + 0, s00);
                    storeGemmResult(out_f16, out_f32, o0 + 1, s10);
                    storeGemmResult(out_f16, out_f32, o0 + 2, s20);
                    storeGemmResult(out_f16, out_f32, o0 + 3, s30);
                    storeGemmResult(out_f16, out_f32, o1 + 0, s01);
                    storeGemmResult(out_f16, out_f32, o1 + 1, s11);
                    storeGemmResult(out_f16, out_f32, o1 + 2, s21);
                    storeGemmResult(out_f16, out_f32, o1 + 3, s31);
                }

                if (t < m) {
                    const xt = x + t * ldx;
                    var a0: VecF32 = @splat(0.0);
                    var a1: VecF32 = @splat(0.0);
                    var a2: VecF32 = @splat(0.0);
                    var a3: VecF32 = @splat(0.0);
                    var j: usize = 0;
                    while (j + W <= k) : (j += W) {
                        const vx = loadF16AsF32(xt + j);
                        a0 = @mulAdd(VecF32, vx, loadF16AsF32(w0 + j), a0);
                        a1 = @mulAdd(VecF32, vx, loadF16AsF32(w1 + j), a1);
                        a2 = @mulAdd(VecF32, vx, loadF16AsF32(w2 + j), a2);
                        a3 = @mulAdd(VecF32, vx, loadF16AsF32(w3 + j), a3);
                    }
                    var s0: f32 = @reduce(.Add, a0);
                    var s1: f32 = @reduce(.Add, a1);
                    var s2: f32 = @reduce(.Add, a2);
                    var s3: f32 = @reduce(.Add, a3);
                    while (j < k) : (j += 1) {
                        const xv = f16BitsToF32(xt[j]);
                        s0 = @mulAdd(f32, xv, f16BitsToF32(w0[j]), s0);
                        s1 = @mulAdd(f32, xv, f16BitsToF32(w1[j]), s1);
                        s2 = @mulAdd(f32, xv, f16BitsToF32(w2[j]), s2);
                        s3 = @mulAdd(f32, xv, f16BitsToF32(w3[j]), s3);
                    }
                    const o = t * ldo + n;
                    storeGemmResult(out_f16, out_f32, o + 0, s0);
                    storeGemmResult(out_f16, out_f32, o + 1, s1);
                    storeGemmResult(out_f16, out_f32, o + 2, s2);
                    storeGemmResult(out_f16, out_f32, o + 3, s3);
                }
            }

            while (n < n_end) : (n += 1) {
                const wn = w + n * k;
                for (0..m) |t| {
                    const s = dotF16Slice(x + t * ldx, wn, k);
                    storeGemmResult(out_f16, out_f32, t * ldo + n, s);
                }
            }
        }

        pub fn gemm_f32_f16w_row_range(
            x: [*]const f32,
            w: [*]const u16,
            bias: ?[*]const f32,
            out: [*]f32,
            m: usize,
            k: usize,
            ldx: usize,
            ldo: usize,
            n_start: usize,
            n_end: usize,
        ) callconv(.c) void {
            if (m == 0 or n_start >= n_end) return;
            var n: usize = n_start;

            while (n + 4 <= n_end) : (n += 4) {
                const w0 = w + (n + 0) * k;
                const w1 = w + (n + 1) * k;
                const w2 = w + (n + 2) * k;
                const w3 = w + (n + 3) * k;
                const b0: f32 = if (bias) |bp| bp[n + 0] else 0.0;
                const b1: f32 = if (bias) |bp| bp[n + 1] else 0.0;
                const b2: f32 = if (bias) |bp| bp[n + 2] else 0.0;
                const b3: f32 = if (bias) |bp| bp[n + 3] else 0.0;

                var t: usize = 0;
                while (t + 2 <= m) : (t += 2) {
                    const xt0 = x + (t + 0) * ldx;
                    const xt1 = x + (t + 1) * ldx;
                    var a00: VecF32 = @splat(0.0);
                    var a10: VecF32 = @splat(0.0);
                    var a20: VecF32 = @splat(0.0);
                    var a30: VecF32 = @splat(0.0);
                    var a01: VecF32 = @splat(0.0);
                    var a11: VecF32 = @splat(0.0);
                    var a21: VecF32 = @splat(0.0);
                    var a31: VecF32 = @splat(0.0);

                    var j: usize = 0;
                    while (j + W <= k) : (j += W) {
                        const vx0 = loadF32(xt0 + j);
                        const vx1 = loadF32(xt1 + j);
                        const vw0 = loadF16AsF32(w0 + j);
                        const vw1 = loadF16AsF32(w1 + j);
                        const vw2 = loadF16AsF32(w2 + j);
                        const vw3 = loadF16AsF32(w3 + j);
                        a00 = @mulAdd(VecF32, vx0, vw0, a00);
                        a10 = @mulAdd(VecF32, vx0, vw1, a10);
                        a20 = @mulAdd(VecF32, vx0, vw2, a20);
                        a30 = @mulAdd(VecF32, vx0, vw3, a30);
                        a01 = @mulAdd(VecF32, vx1, vw0, a01);
                        a11 = @mulAdd(VecF32, vx1, vw1, a11);
                        a21 = @mulAdd(VecF32, vx1, vw2, a21);
                        a31 = @mulAdd(VecF32, vx1, vw3, a31);
                    }
                    var s00: f32 = @reduce(.Add, a00) + b0;
                    var s10: f32 = @reduce(.Add, a10) + b1;
                    var s20: f32 = @reduce(.Add, a20) + b2;
                    var s30: f32 = @reduce(.Add, a30) + b3;
                    var s01: f32 = @reduce(.Add, a01) + b0;
                    var s11: f32 = @reduce(.Add, a11) + b1;
                    var s21: f32 = @reduce(.Add, a21) + b2;
                    var s31: f32 = @reduce(.Add, a31) + b3;
                    while (j < k) : (j += 1) {
                        const x0 = xt0[j];
                        const x1 = xt1[j];
                        const fw0 = f16BitsToF32(w0[j]);
                        const fw1 = f16BitsToF32(w1[j]);
                        const fw2 = f16BitsToF32(w2[j]);
                        const fw3 = f16BitsToF32(w3[j]);
                        s00 = @mulAdd(f32, x0, fw0, s00);
                        s10 = @mulAdd(f32, x0, fw1, s10);
                        s20 = @mulAdd(f32, x0, fw2, s20);
                        s30 = @mulAdd(f32, x0, fw3, s30);
                        s01 = @mulAdd(f32, x1, fw0, s01);
                        s11 = @mulAdd(f32, x1, fw1, s11);
                        s21 = @mulAdd(f32, x1, fw2, s21);
                        s31 = @mulAdd(f32, x1, fw3, s31);
                    }
                    const o0 = (t + 0) * ldo + n;
                    const o1 = (t + 1) * ldo + n;
                    out[o0 + 0] = s00;
                    out[o0 + 1] = s10;
                    out[o0 + 2] = s20;
                    out[o0 + 3] = s30;
                    out[o1 + 0] = s01;
                    out[o1 + 1] = s11;
                    out[o1 + 2] = s21;
                    out[o1 + 3] = s31;
                }

                if (t < m) {
                    const xt = x + t * ldx;
                    var a0: VecF32 = @splat(0.0);
                    var a1: VecF32 = @splat(0.0);
                    var a2: VecF32 = @splat(0.0);
                    var a3: VecF32 = @splat(0.0);
                    var j: usize = 0;
                    while (j + W <= k) : (j += W) {
                        const vx = loadF32(xt + j);
                        a0 = @mulAdd(VecF32, vx, loadF16AsF32(w0 + j), a0);
                        a1 = @mulAdd(VecF32, vx, loadF16AsF32(w1 + j), a1);
                        a2 = @mulAdd(VecF32, vx, loadF16AsF32(w2 + j), a2);
                        a3 = @mulAdd(VecF32, vx, loadF16AsF32(w3 + j), a3);
                    }
                    var s0: f32 = @reduce(.Add, a0) + b0;
                    var s1: f32 = @reduce(.Add, a1) + b1;
                    var s2: f32 = @reduce(.Add, a2) + b2;
                    var s3: f32 = @reduce(.Add, a3) + b3;
                    while (j < k) : (j += 1) {
                        const xv = xt[j];
                        s0 = @mulAdd(f32, xv, f16BitsToF32(w0[j]), s0);
                        s1 = @mulAdd(f32, xv, f16BitsToF32(w1[j]), s1);
                        s2 = @mulAdd(f32, xv, f16BitsToF32(w2[j]), s2);
                        s3 = @mulAdd(f32, xv, f16BitsToF32(w3[j]), s3);
                    }
                    const o = t * ldo + n;
                    out[o + 0] = s0;
                    out[o + 1] = s1;
                    out[o + 2] = s2;
                    out[o + 3] = s3;
                }
            }

            while (n < n_end) : (n += 1) {
                const wn = w + n * k;
                const bn: f32 = if (bias) |bp| bp[n] else 0.0;
                for (0..m) |t| {
                    out[t * ldo + n] = dotF32F16Slice(x + t * ldx, wn, k) + bn;
                }
            }
        }

        pub fn rmsnorm_f16_row(
            x: [*]const u16,
            w: [*]const u16,
            resid: ?[*]const u16,
            out: [*]u16,
            n: usize,
            eps: f32,
        ) callconv(.c) void {
            if (n == 0) return;
            var sq_acc: VecF32 = @splat(0.0);
            var i: usize = 0;
            while (i + W <= n) : (i += W) {
                const vx = loadF16AsF32(x + i);
                sq_acc = @mulAdd(VecF32, vx, vx, sq_acc);
            }
            var sq: f32 = @reduce(.Add, sq_acc);
            while (i < n) : (i += 1) {
                const xv = f16BitsToF32(x[i]);
                sq = @mulAdd(f32, xv, xv, sq);
            }
            const inv: f32 = 1.0 / @sqrt(sq / @as(f32, @floatFromInt(n)) + eps);
            const vinv: VecF32 = @splat(inv);

            i = 0;
            while (i + W <= n) : (i += W) {
                const vx = loadF16AsF32(x + i);
                const vw = loadF16AsF32(w + i);
                // Matches hix2_lfm3_rmsnorm_f16: normalize in fp32, round to fp16, scale by weight.
                var y = roundF16Vec(vx * vinv) * vw;
                if (resid) |rp| {
                    y = roundF16Vec(y) + loadF16AsF32(rp + i);
                }
                storeF32AsF16(out + i, y);
            }
            while (i < n) : (i += 1) {
                const norm_r: f32 = f16BitsToF32(f32ToF16Bits(f16BitsToF32(x[i]) * inv));
                var y = norm_r * f16BitsToF32(w[i]);
                if (resid) |rp| {
                    y = f16BitsToF32(f32ToF16Bits(y)) + f16BitsToF32(rp[i]);
                }
                out[i] = f32ToF16Bits(y);
            }
        }

        pub fn layernorm_f16_row(
            x: [*]const u16,
            w: [*]const u16,
            b: ?[*]const u16,
            out: [*]u16,
            n: usize,
            eps: f32,
        ) callconv(.c) void {
            if (n == 0) return;
            const n_f: f32 = @floatFromInt(n);
            var sum_v: VecF32 = @splat(0.0);
            var i: usize = 0;
            while (i + W <= n) : (i += W) {
                sum_v += loadF16AsF32(x + i);
            }
            var sum: f32 = @reduce(.Add, sum_v);
            while (i < n) : (i += 1) {
                sum += f16BitsToF32(x[i]);
            }
            const mean: f32 = sum / n_f;
            const vmean: VecF32 = @splat(mean);

            var sq_v: VecF32 = @splat(0.0);
            i = 0;
            while (i + W <= n) : (i += W) {
                const d = loadF16AsF32(x + i) - vmean;
                sq_v = @mulAdd(VecF32, d, d, sq_v);
            }
            var sq: f32 = @reduce(.Add, sq_v);
            while (i < n) : (i += 1) {
                const d = f16BitsToF32(x[i]) - mean;
                sq = @mulAdd(f32, d, d, sq);
            }
            const inv: f32 = 1.0 / @sqrt(sq / n_f + eps);
            const vinv: VecF32 = @splat(inv);

            i = 0;
            while (i + W <= n) : (i += W) {
                const d = (loadF16AsF32(x + i) - vmean) * vinv;
                const vw = loadF16AsF32(w + i);
                const vb: VecF32 = if (b) |bp| loadF16AsF32(bp + i) else @splat(0.0);
                storeF32AsF16(out + i, @mulAdd(VecF32, d, vw, vb));
            }
            while (i < n) : (i += 1) {
                const d = (f16BitsToF32(x[i]) - mean) * inv;
                const bv: f32 = if (b) |bp| f16BitsToF32(bp[i]) else 0.0;
                out[i] = f32ToF16Bits(@mulAdd(f32, d, f16BitsToF32(w[i]), bv));
            }
        }

        pub fn layernorm_f32_row(
            x: [*]const f32,
            w: [*]const f32,
            b: ?[*]const f32,
            out: [*]f32,
            n: usize,
            eps: f32,
        ) callconv(.c) void {
            if (n == 0) return;
            const n_f: f32 = @floatFromInt(n);
            var sum_v: VecF32 = @splat(0.0);
            var i: usize = 0;
            while (i + W <= n) : (i += W) {
                sum_v += loadF32(x + i);
            }
            var sum: f32 = @reduce(.Add, sum_v);
            while (i < n) : (i += 1) {
                sum += x[i];
            }
            const mean: f32 = sum / n_f;
            const vmean: VecF32 = @splat(mean);

            var sq_v: VecF32 = @splat(0.0);
            i = 0;
            while (i + W <= n) : (i += W) {
                const d = loadF32(x + i) - vmean;
                sq_v = @mulAdd(VecF32, d, d, sq_v);
            }
            var sq: f32 = @reduce(.Add, sq_v);
            while (i < n) : (i += 1) {
                const d = x[i] - mean;
                sq = @mulAdd(f32, d, d, sq);
            }
            const inv: f32 = 1.0 / @sqrt(sq / n_f + eps);
            const vinv: VecF32 = @splat(inv);

            i = 0;
            while (i + W <= n) : (i += W) {
                const d = (loadF32(x + i) - vmean) * vinv;
                const vw = loadF32(w + i);
                const vb: VecF32 = if (b) |bp| loadF32(bp + i) else @splat(0.0);
                storeF32(out + i, @mulAdd(VecF32, d, vw, vb));
            }
            while (i < n) : (i += 1) {
                const d = (x[i] - mean) * inv;
                const bv: f32 = if (b) |bp| bp[i] else 0.0;
                out[i] = @mulAdd(f32, d, w[i], bv);
            }
        }

        pub fn swiglu_f16(a: [*]const u16, b: [*]const u16, out: [*]u16, n: usize) callconv(.c) void {
            var i: usize = 0;
            while (i + W <= n) : (i += W) {
                const va = loadF16AsF32(a + i);
                const vb = loadF16AsF32(b + i);
                storeF32AsF16(out + i, siluVec(va) * vb);
            }
            while (i < n) : (i += 1) {
                const g = f16BitsToF32(a[i]);
                const u = f16BitsToF32(b[i]);
                out[i] = f32ToF16Bits((g / (1.0 + @exp(-g))) * u);
            }
        }

        pub fn swiglu_f32(a: [*]const f32, b: [*]const f32, out: [*]f32, n: usize) callconv(.c) void {
            var i: usize = 0;
            while (i + W <= n) : (i += W) {
                const va = loadF32(a + i);
                const vb = loadF32(b + i);
                storeF32(out + i, siluVec(va) * vb);
            }
            while (i < n) : (i += 1) {
                const g = a[i];
                out[i] = (g / (1.0 + @exp(-g))) * b[i];
            }
        }

        pub fn swiglu_softcap_f16(
            gate: [*]const f32,
            up: [*]const f32,
            out: [*]u16,
            n: usize,
            gate_cap: f32,
            up_cap: f32,
        ) callconv(.c) void {
            const has_gcap = gate_cap > 0.0;
            const has_ucap = up_cap > 0.0;
            const vgcap: VecF32 = @splat(gate_cap);
            const vucap: VecF32 = @splat(up_cap);
            const inv_gcap: VecF32 = @splat(if (has_gcap) (1.0 / gate_cap) else 0.0);
            const inv_ucap: VecF32 = @splat(if (has_ucap) (1.0 / up_cap) else 0.0);

            var i: usize = 0;
            while (i + W <= n) : (i += W) {
                var vg = loadF32(gate + i);
                var vu = loadF32(up + i);
                if (has_gcap) vg = tanhVec(vg * inv_gcap) * vgcap;
                if (has_ucap) vu = tanhVec(vu * inv_ucap) * vucap;
                storeF32AsF16(out + i, siluVec(vg) * vu);
            }
            while (i < n) : (i += 1) {
                var g = gate[i];
                var u = up[i];
                if (has_gcap) g = std.math.tanh(g / gate_cap) * gate_cap;
                if (has_ucap) u = std.math.tanh(u / up_cap) * up_cap;
                out[i] = f32ToF16Bits((g / (1.0 + @exp(-g))) * u);
            }
        }

        pub fn add_f16(a: [*]const u16, b: [*]const u16, out: [*]u16, n: usize) callconv(.c) void {
            var i: usize = 0;
            while (i + W <= n) : (i += W) {
                const va = loadF16AsF32(a + i);
                const vb = loadF16AsF32(b + i);
                storeF32AsF16(out + i, va + vb);
            }
            while (i < n) : (i += 1) {
                out[i] = f32ToF16Bits(f16BitsToF32(a[i]) + f16BitsToF32(b[i]));
            }
        }

        fn bflyPartnerMask(comptime step: comptime_int) [W]i32 {
            var mask: [W]i32 = undefined;
            for (0..W) |lane| {
                mask[lane] = @intCast(lane ^ step);
            }
            return mask;
        }

        fn bflySignVec(comptime step: comptime_int) VecF32 {
            var signs: [W]f32 = undefined;
            for (0..W) |lane| {
                signs[lane] = if ((lane & step) == 0) 1.0 else -1.0;
            }
            return signs;
        }

        pub fn fwht128_f32(buf: [*]f32, scale: f32) callconv(.c) void {
            const n_vecs = 128 / W;
            var vecs: [n_vecs]VecF32 = undefined;
            for (0..n_vecs) |vi| {
                vecs[vi] = loadF32(buf + vi * W);
            }

            inline for ([_]comptime_int{ 1, 2, 4, 8, 16, 32, 64 }) |step| {
                if (step < W) {
                    const pmask = comptime bflyPartnerMask(step);
                    const svec = comptime bflySignVec(step);
                    for (0..n_vecs) |vi| {
                        const partner = @shuffle(f32, vecs[vi], undefined, pmask);
                        vecs[vi] = @mulAdd(VecF32, vecs[vi], svec, partner);
                    }
                } else {
                    const vstep = step / W;
                    var base: usize = 0;
                    while (base < n_vecs) : (base += vstep * 2) {
                        for (0..vstep) |k_off| {
                            const a = vecs[base + k_off];
                            const b = vecs[base + k_off + vstep];
                            vecs[base + k_off] = a + b;
                            vecs[base + k_off + vstep] = a - b;
                        }
                    }
                }
            }

            const inv_sqrt128: f32 = 0.08838834764831845;
            const vscale: VecF32 = @splat(scale * inv_sqrt128);
            for (0..n_vecs) |vi| {
                storeF32(buf + vi * W, vecs[vi] * vscale);
            }
        }

        pub fn hi2_v4_gemv_rows(
            x_f16: [*]const u16,
            packed_w: [*]const u8,
            scales_f16: [*]const u16,
            out_f32: [*]f32,
            k: usize,
            bpw: u32,
            row_start: usize,
            row_end: usize,
        ) callconv(.c) void {
            if (row_start >= row_end) return;
            if (bpw != 2 and bpw != 3 and bpw != 4) {
                for (row_start..row_end) |r| out_f32[r] = 0.0;
                return;
            }
            const row_bytes: usize = (k * bpw) / 8;

            for (row_start..row_end) |row| {
                const rp = packed_w + row * row_bytes;
                var acc: VecF32 = @splat(0.0);
                var scalar_tail: f32 = 0.0;

                switch (bpw) {
                    2 => {
                        const nw = k / 16;
                        for (0..nw) |wi| {
                            const w = std.mem.readInt(u32, rp[wi * 4 ..][0..4], .little);
                            var dw: [16]f32 = undefined;
                            inline for (0..16) |i| {
                                dw[i] = CB2_F32[(w >> @intCast(i * 2)) & 3];
                            }
                            const j = wi * 16;
                            inline for (0..(16 / W)) |c| {
                                const vw: VecF32 = dw[c * W ..][0..W].*;
                                const vx = loadF16AsF32(x_f16 + j + c * W);
                                acc = @mulAdd(VecF32, vw, vx, acc);
                            }
                        }
                    },
                    3 => {
                        const ng = k / 32;
                        for (0..ng) |g| {
                            const gptr = rp + g * 12;
                            const w0 = std.mem.readInt(u32, gptr[0..4], .little);
                            const w1 = std.mem.readInt(u32, gptr[4..8], .little);
                            const w2 = std.mem.readInt(u32, gptr[8..12], .little);
                            var dw: [32]f32 = undefined;
                            inline for (0..16) |i| {
                                const mag: u32 = (w0 >> @intCast(2 * i)) & 3;
                                const sign = ((w2 >> @intCast(i)) & 1) != 0;
                                const code: usize = if (sign) (3 - mag) else (4 + mag);
                                dw[i] = CB3_F32[code];
                            }
                            inline for (16..32) |i| {
                                const mag: u32 = (w1 >> @intCast(2 * (i - 16))) & 3;
                                const sign = ((w2 >> @intCast(i)) & 1) != 0;
                                const code: usize = if (sign) (3 - mag) else (4 + mag);
                                dw[i] = CB3_F32[code];
                            }
                            const j = g * 32;
                            inline for (0..(32 / W)) |c| {
                                const vw: VecF32 = dw[c * W ..][0..W].*;
                                const vx = loadF16AsF32(x_f16 + j + c * W);
                                acc = @mulAdd(VecF32, vw, vx, acc);
                            }
                        }
                    },
                    4 => {
                        const nw = k / 8;
                        var wi: usize = 0;
                        while (wi + 2 <= nw) : (wi += 2) {
                            const w0 = std.mem.readInt(u32, rp[wi * 4 ..][0..4], .little);
                            const w1 = std.mem.readInt(u32, rp[(wi + 1) * 4 ..][0..4], .little);
                            var dw: [16]f32 = undefined;
                            inline for (0..8) |i| {
                                dw[i] = CB4_F32[(w0 >> @intCast(4 * i)) & 0xF];
                                dw[8 + i] = CB4_F32[(w1 >> @intCast(4 * i)) & 0xF];
                            }
                            const j = wi * 8;
                            inline for (0..(16 / W)) |c| {
                                const vw: VecF32 = dw[c * W ..][0..W].*;
                                const vx = loadF16AsF32(x_f16 + j + c * W);
                                acc = @mulAdd(VecF32, vw, vx, acc);
                            }
                        }
                        if (wi < nw) {
                            const w = std.mem.readInt(u32, rp[wi * 4 ..][0..4], .little);
                            const j = wi * 8;
                            inline for (0..8) |i| {
                                const wv = CB4_F32[(w >> @intCast(4 * i)) & 0xF];
                                scalar_tail = @mulAdd(f32, wv, f16BitsToF32(x_f16[j + i]), scalar_tail);
                            }
                        }
                    },
                    else => unreachable,
                }

                const dot = @reduce(.Add, acc) + scalar_tail;
                out_f32[row] = dot * f16BitsToF32(scales_f16[row]);
            }
        }

        pub fn hi2_v5_gemv_i8_rows(
            x_i8: [*]const i8,
            x_scales: [*]const f32,
            packed_w: [*]const u8,
            w_scales: [*]const u16,
            out_f32: [*]f32,
            k: usize,
            row_start: usize,
            row_end: usize,
        ) callconv(.c) void {
            if (row_start >= row_end) return;
            const row_bytes: usize = k / 2; // 4-bit HI2 v5.0: 2 weights per byte (byte-lane interleaved)
            const num_tiles: usize = (k + 127) / 128;

            for (row_start..row_end) |row| {
                const rp = packed_w + row * row_bytes;
                var row_acc: f32 = 0.0;

                for (0..num_tiles) |tile| {
                    const t_start = tile * 128;
                    const t_end = @min(t_start + 128, k);
                    var tile_acc: VecI32 = @splat(0);
                    var tile_scalar: i32 = 0;

                    var j: usize = t_start;
                    while (j + 16 <= t_end) : (j += 16) {
                        const byte_off = j / 2;
                        const w0 = std.mem.readInt(u32, rp[byte_off..][0..4], .little);
                        const w1 = std.mem.readInt(u32, rp[byte_off + 4 ..][0..4], .little);
                        var dw: [16]i32 = undefined;
                        inline for (0..4) |b| {
                            const bv0 = (w0 >> @intCast(b * 8)) & 0xFF;
                            dw[b] = GAUSS_LM_I8_4[bv0 & 0xF];
                            dw[4 + b] = GAUSS_LM_I8_4[bv0 >> 4];
                            const bv1 = (w1 >> @intCast(b * 8)) & 0xFF;
                            dw[8 + b] = GAUSS_LM_I8_4[bv1 & 0xF];
                            dw[12 + b] = GAUSS_LM_I8_4[bv1 >> 4];
                        }
                        inline for (0..(16 / W)) |c| {
                            const vw: VecI32 = dw[c * W ..][0..W].*;
                            const vx = loadI8AsI32(x_i8 + j + c * W);
                            tile_acc += vw * vx;
                        }
                    }

                    while (j + 8 <= t_end) : (j += 8) {
                        const byte_off = j / 2;
                        const w = std.mem.readInt(u32, rp[byte_off..][0..4], .little);
                        inline for (0..4) |b| {
                            const bv = (w >> @intCast(b * 8)) & 0xFF;
                            tile_scalar += @as(i32, GAUSS_LM_I8_4[bv & 0xF]) * @as(i32, x_i8[j + b]);
                            tile_scalar += @as(i32, GAUSS_LM_I8_4[bv >> 4]) * @as(i32, x_i8[j + 4 + b]);
                        }
                    }

                    const tile_sum_f32: f32 = @floatFromInt(@reduce(.Add, tile_acc) + tile_scalar);
                    row_acc = @mulAdd(f32, tile_sum_f32, x_scales[tile], row_acc);
                }

                out_f32[row] = row_acc * f16BitsToF32(w_scales[row]);
            }
        }
    };
}

/// Build an in-tree `KernelVTable` for vector width `W`.
pub fn makeVtable(comptime W: comptime_int) KernelVTable {
    const I = Impl(W);
    return .{
        .dot_f16_f32 = I.dot_f16_f32,
        .dot_f32_f16 = I.dot_f32_f16,
        .dot_f32_f32 = I.dot_f32_f32,
        .axpy_f32 = I.axpy_f32,
        .axpy_f16_to_f32 = I.axpy_f16_to_f32,
        .gemm_f16_row_range = I.gemm_f16_row_range,
        .gemm_f32_f16w_row_range = I.gemm_f32_f16w_row_range,
        .rmsnorm_f16_row = I.rmsnorm_f16_row,
        .layernorm_f16_row = I.layernorm_f16_row,
        .layernorm_f32_row = I.layernorm_f32_row,
        .swiglu_f16 = I.swiglu_f16,
        .swiglu_f32 = I.swiglu_f32,
        .swiglu_softcap_f16 = I.swiglu_softcap_f16,
        .add_f16 = I.add_f16,
        .fwht128_f32 = I.fwht128_f32,
        .hi2_v4_gemv_rows = I.hi2_v4_gemv_rows,
        .hi2_v5_gemv_i8_rows = I.hi2_v5_gemv_i8_rows,
    };
}

/// Export all 17 C-ABI kernel symbols `hix2_cpu_<name><suffix>` for target object compilation.
pub fn exportAll(comptime suffix: []const u8, comptime W: comptime_int) void {
    const I = Impl(W);
    inline for (@typeInfo(KernelVTable).@"struct".field_names) |fname| {
        const fn_val = @field(I, fname);
        @export(&fn_val, .{ .name = "hix2_cpu_" ++ fname ++ suffix });
    }
}
