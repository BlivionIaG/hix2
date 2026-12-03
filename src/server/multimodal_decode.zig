const std = @import("std");
const abi = @import("abi");
const vcn = @import("../hal/vcn.zig");

pub const DecodedImage = struct {
    allocator: std.mem.Allocator,
    width: u32,
    height: u32,
    rgb: []u8, // [height * width * 3], empty when `jpeg_bytes != null` (decoded on VCN hardware)
    jpeg_bytes: ?[]u8 = null,

    pub fn deinit(self: *DecodedImage) void {
        if (self.rgb.len > 0) self.allocator.free(self.rgb);
        if (self.jpeg_bytes) |jb| self.allocator.free(jb);
    }

    pub fn cellCount(self: *const DecodedImage) usize {
        const cell_sz: usize = abi.HIX2_VIT_CELL;
        const rows: usize = (self.height + cell_sz - 1) / cell_sz;
        const cols: usize = (self.width + cell_sz - 1) / cell_sz;
        return rows * cols;
    }
};

pub const PreprocessedVision = struct {
    allocator: std.mem.Allocator,
    pixels_f16: []u16, // [total_cells * 40 * 40 * 3]
    grid_thw: [][3]i32, // [n_images][3] = {1, rows, cols}

    pub fn deinit(self: *PreprocessedVision) void {
        self.allocator.free(self.pixels_f16);
        self.allocator.free(self.grid_thw);
    }
};

pub fn decodeBase64(allocator: std.mem.Allocator, input: []const u8) ![]u8 {
    var clean = std.ArrayList(u8).empty;
    defer clean.deinit(allocator);
    for (input) |c| {
        if (c == ' ' or c == '\r' or c == '\n' or c == '\t') continue;
        try clean.append(allocator, c);
    }
    const dec_len = try std.base64.standard.Decoder.calcSizeForSlice(clean.items);
    const out = try allocator.alloc(u8, dec_len);
    errdefer allocator.free(out);
    try std.base64.standard.Decoder.decode(out, clean.items);
    return out;
}

pub fn parseDataUri(allocator: std.mem.Allocator, uri: []const u8) ![]u8 {
    const comma = std.mem.indexOfScalar(u8, uri, ',') orelse return error.InvalidDataUri;
    const header = uri[0..comma];
    if (!std.mem.startsWith(u8, header, "data:")) return error.InvalidDataUri;
    if (std.mem.indexOf(u8, header, ";base64") != null) {
        return try decodeBase64(allocator, uri[comma + 1 ..]);
    }
    return try allocator.dupe(u8, uri[comma + 1 ..]);
}

/// Exact 8x8 checkerboard composite matching `vllm/models/inkling2_loop/amd/processing.py`.
pub fn compositeRgbaCheckerboard(allocator: std.mem.Allocator, rgba: []const u8, width: u32, height: u32) ![]u8 {
    const w: usize = width;
    const h: usize = height;
    if (rgba.len != w * h * 4) return error.InvalidImageDimensions;
    const out = try allocator.alloc(u8, w * h * 3);
    for (0..h) |y| {
        const y_blk = y / 8;
        for (0..w) |x| {
            const bg: u16 = if (((x / 8 + y_blk) & 1) == 0) 204 else 153;
            const si = (y * w + x) * 4;
            const di = (y * w + x) * 3;
            const a: u16 = rgba[si + 3];
            const inv_a: u16 = 255 - a;
            for (0..3) |c| {
                const blended = (@as(u16, rgba[si + c]) * a + bg * inv_a + 127) / 255;
                out[di + c] = @intCast(blended);
            }
        }
    }
    return out;
}

pub fn decodeImageBytes(allocator: std.mem.Allocator, data: []const u8) !DecodedImage {
    if (data.len >= 4 and data[0] == 0xFF and data[1] == 0xD8) {
        const jinfo = try vcn.parseJpegHeader(data);
        if (!jinfo.is_baseline_yuv420 and !jinfo.is_baseline_gray) return error.UnsupportedJpeg;
        return .{
            .allocator = allocator,
            .width = jinfo.width,
            .height = jinfo.height,
            .rgb = &.{},
            .jpeg_bytes = try allocator.dupe(u8, data),
        };
    }
    if (data.len >= 8 and std.mem.eql(u8, data[0..8], "\x89PNG\r\n\x1a\n")) {
        return try decodePng(allocator, data);
    }
    if (data.len >= 2 and data[0] == 'P' and data[1] == '6') {
        return try decodePpm(allocator, data);
    }
    if (data.len >= 54 and data[0] == 'B' and data[1] == 'M') {
        return try decodeBmp(allocator, data);
    }
    return error.UnsupportedImageFormat;
}

fn decodePpm(allocator: std.mem.Allocator, data: []const u8) !DecodedImage {
    var pos: usize = 2;
    const w = try nextPpmInt(data, &pos);
    const h = try nextPpmInt(data, &pos);
    const maxv = try nextPpmInt(data, &pos);
    if (maxv != 255 or w == 0 or h == 0) return error.UnsupportedPpm;
    if (pos >= data.len) return error.TruncatedImage;
    pos += 1; // single whitespace separator after maxval
    const need = @as(usize, w) * @as(usize, h) * 3;
    if (pos + need > data.len) return error.TruncatedImage;
    return .{
        .allocator = allocator,
        .width = w,
        .height = h,
        .rgb = try allocator.dupe(u8, data[pos..][0..need]),
    };
}

fn nextPpmInt(data: []const u8, pos: *usize) !u32 {
    while (pos.* < data.len) {
        const c = data[pos.*];
        if (c == '#') {
            while (pos.* < data.len and data[pos.*] != '\n') pos.* += 1;
        } else if (c == ' ' or c == '\t' or c == '\r' or c == '\n') {
            pos.* += 1;
        } else break;
    }
    const s = pos.*;
    while (pos.* < data.len and data[pos.*] >= '0' and data[pos.*] <= '9') pos.* += 1;
    if (pos.* == s) return error.InvalidPpmHeader;
    return try std.fmt.parseInt(u32, data[s..pos.*], 10);
}

fn decodeBmp(allocator: std.mem.Allocator, data: []const u8) !DecodedImage {
    const pixel_off = std.mem.readInt(u32, data[10..14], .little);
    const hdr_size = std.mem.readInt(u32, data[14..18], .little);
    if (hdr_size < 40 or pixel_off > data.len) return error.InvalidBmp;
    const w_i = std.mem.readInt(i32, data[18..22], .little);
    const h_i = std.mem.readInt(i32, data[22..26], .little);
    const bpp = std.mem.readInt(u16, data[28..30], .little);
    const comp = std.mem.readInt(u32, data[30..34], .little);
    if (w_i <= 0 or h_i == 0 or comp != 0 or (bpp != 24 and bpp != 32)) return error.UnsupportedBmp;
    const w: usize = @intCast(w_i);
    const top_down = h_i < 0;
    const h: usize = @intCast(if (top_down) -h_i else h_i);
    const row_bytes_raw = w * (bpp / 8);
    const row_stride = (row_bytes_raw + 3) & ~@as(usize, 3);
    if (@as(usize, pixel_off) + row_stride * h > data.len) return error.TruncatedImage;

    if (bpp == 24) {
        const rgb = try allocator.alloc(u8, w * h * 3);
        for (0..h) |y| {
            const sy = if (top_down) y else (h - 1 - y);
            const src_row = data[pixel_off + sy * row_stride ..][0..row_stride];
            for (0..w) |x| {
                const di = (y * w + x) * 3;
                rgb[di + 0] = src_row[x * 3 + 2];
                rgb[di + 1] = src_row[x * 3 + 1];
                rgb[di + 2] = src_row[x * 3 + 0];
            }
        }
        return .{ .allocator = allocator, .width = @intCast(w), .height = @intCast(h), .rgb = rgb };
    }

    const rgba = try allocator.alloc(u8, w * h * 4);
    defer allocator.free(rgba);
    for (0..h) |y| {
        const sy = if (top_down) y else (h - 1 - y);
        const src_row = data[pixel_off + sy * row_stride ..][0..row_stride];
        for (0..w) |x| {
            const di = (y * w + x) * 4;
            rgba[di + 0] = src_row[x * 4 + 2];
            rgba[di + 1] = src_row[x * 4 + 1];
            rgba[di + 2] = src_row[x * 4 + 0];
            rgba[di + 3] = src_row[x * 4 + 3];
        }
    }
    return .{
        .allocator = allocator,
        .width = @intCast(w),
        .height = @intCast(h),
        .rgb = try compositeRgbaCheckerboard(allocator, rgba, @intCast(w), @intCast(h)),
    };
}

fn paethPredictor(a: u8, b: u8, c: u8) u8 {
    const ai: i32 = a;
    const bi: i32 = b;
    const ci: i32 = c;
    const p = ai + bi - ci;
    const pa = @abs(p - ai);
    const pb = @abs(p - bi);
    const pc = @abs(p - ci);
    if (pa <= pb and pa <= pc) return a;
    if (pb <= pc) return b;
    return c;
}

fn decodePng(allocator: std.mem.Allocator, data: []const u8) !DecodedImage {
    var pos: usize = 8;
    var w: u32 = 0;
    var h: u32 = 0;
    var bit_depth: u8 = 0;
    var color_type: u8 = 0;
    var idat = std.ArrayList(u8).empty;
    defer idat.deinit(allocator);
    var palette: [256 * 3]u8 = @splat(0);
    var palette_len: usize = 0;
    var trns: [256]u8 = @splat(255);
    var has_trns = false;

    while (pos + 12 <= data.len) {
        const len = std.mem.readInt(u32, data[pos..][0..4], .big);
        const ctype = data[pos + 4 ..][0..4];
        const body_start = pos + 8;
        if (body_start + len + 4 > data.len) return error.TruncatedImage;
        const body = data[body_start..][0..len];

        if (std.mem.eql(u8, ctype, "IHDR")) {
            if (len < 13) return error.InvalidPng;
            w = std.mem.readInt(u32, body[0..4], .big);
            h = std.mem.readInt(u32, body[4..8], .big);
            bit_depth = body[8];
            color_type = body[9];
            if (body[10] != 0 or body[11] != 0 or body[12] != 0 or bit_depth != 8) return error.UnsupportedPng;
        } else if (std.mem.eql(u8, ctype, "PLTE")) {
            palette_len = @min(body.len, palette.len);
            @memcpy(palette[0..palette_len], body[0..palette_len]);
        } else if (std.mem.eql(u8, ctype, "tRNS")) {
            const n = @min(body.len, trns.len);
            @memcpy(trns[0..n], body[0..n]);
            has_trns = true;
        } else if (std.mem.eql(u8, ctype, "IDAT")) {
            try idat.appendSlice(allocator, body);
        } else if (std.mem.eql(u8, ctype, "IEND")) {
            break;
        }
        pos = body_start + len + 4;
    }

    if (w == 0 or h == 0 or idat.items.len == 0) return error.InvalidPng;
    const channels: usize = switch (color_type) {
        0, 3 => 1,
        2 => 3,
        4 => 2,
        6 => 4,
        else => return error.UnsupportedPng,
    };

    const win_buf = try allocator.alloc(u8, std.compress.flate.max_window_len);
    defer allocator.free(win_buf);
    var in_r = std.Io.Reader.fixed(idat.items);
    var decomp = std.compress.flate.Decompress.init(&in_r, .zlib, win_buf);
    const raw_scan = try decomp.reader.allocRemaining(allocator, .limited(128 * 1024 * 1024));
    defer allocator.free(raw_scan);

    const row_bytes = @as(usize, w) * channels;
    const stride = 1 + row_bytes;
    if (raw_scan.len < stride * @as(usize, h)) return error.InvalidPng;

    const recon = try allocator.alloc(u8, row_bytes * @as(usize, h));
    errdefer allocator.free(recon);

    for (0..h) |y| {
        const ftype = raw_scan[y * stride];
        const src = raw_scan[y * stride + 1 ..][0..row_bytes];
        const dst = recon[y * row_bytes ..][0..row_bytes];
        const prev = if (y > 0) recon[(y - 1) * row_bytes ..][0..row_bytes] else dst;

        switch (ftype) {
            0 => @memcpy(dst, src),
            1 => {
                const c0 = @min(channels, row_bytes);
                @memcpy(dst[0..c0], src[0..c0]);
                for (c0..row_bytes) |x| {
                    dst[x] = src[x] +% dst[x - channels];
                }
            },
            2 => {
                if (y == 0) {
                    @memcpy(dst, src);
                } else {
                    for (0..row_bytes) |x| dst[x] = src[x] +% prev[x];
                }
            },
            3 => {
                const c0 = @min(channels, row_bytes);
                if (y == 0) {
                    @memcpy(dst[0..c0], src[0..c0]);
                    for (c0..row_bytes) |x| {
                        dst[x] = src[x] +% (dst[x - channels] >> 1);
                    }
                } else {
                    for (0..c0) |x| {
                        dst[x] = src[x] +% (prev[x] >> 1);
                    }
                    for (c0..row_bytes) |x| {
                        dst[x] = src[x] +% @as(u8, @intCast((@as(u16, dst[x - channels]) + @as(u16, prev[x])) >> 1));
                    }
                }
            },
            4 => {
                const c0 = @min(channels, row_bytes);
                if (y == 0) {
                    @memcpy(dst[0..c0], src[0..c0]);
                    for (c0..row_bytes) |x| {
                        dst[x] = src[x] +% dst[x - channels];
                    }
                } else {
                    for (0..c0) |x| {
                        dst[x] = src[x] +% prev[x];
                    }
                    for (c0..row_bytes) |x| {
                        dst[x] = src[x] +% paethPredictor(dst[x - channels], prev[x], prev[x - channels]);
                    }
                }
            },
            else => return error.UnsupportedPng,
        }
    }

    const pixels = @as(usize, w) * @as(usize, h);
    if (color_type == 2) {
        return .{ .allocator = allocator, .width = w, .height = h, .rgb = recon };
    }
    if (color_type == 0) {
        defer allocator.free(recon);
        const rgb = try allocator.alloc(u8, pixels * 3);
        for (0..pixels) |i| {
            rgb[i * 3 + 0] = recon[i];
            rgb[i * 3 + 1] = recon[i];
            rgb[i * 3 + 2] = recon[i];
        }
        return .{ .allocator = allocator, .width = w, .height = h, .rgb = rgb };
    }
    if (color_type == 6) {
        defer allocator.free(recon);
        return .{
            .allocator = allocator,
            .width = w,
            .height = h,
            .rgb = try compositeRgbaCheckerboard(allocator, recon, w, h),
        };
    }

    // Color types 3 (palette) or 4 (gray+alpha) -> expand to RGBA and checkerboard composite if alpha present
    defer allocator.free(recon);
    const rgba = try allocator.alloc(u8, pixels * 4);
    defer allocator.free(rgba);
    if (color_type == 4) {
        for (0..pixels) |i| {
            rgba[i * 4 + 0] = recon[i * 2];
            rgba[i * 4 + 1] = recon[i * 2];
            rgba[i * 4 + 2] = recon[i * 2];
            rgba[i * 4 + 3] = recon[i * 2 + 1];
        }
    } else {
        for (0..pixels) |i| {
            const idx: usize = recon[i];
            rgba[i * 4 + 0] = palette[idx * 3 + 0];
            rgba[i * 4 + 1] = palette[idx * 3 + 1];
            rgba[i * 4 + 2] = palette[idx * 3 + 2];
            rgba[i * 4 + 3] = if (has_trns) trns[idx] else 255;
        }
    }
    return .{
        .allocator = allocator,
        .width = w,
        .height = h,
        .rgb = try compositeRgbaCheckerboard(allocator, rgba, w, h),
    };
}

/// Tiles decoded RGB images into Inkling-2-Mini `[sum(rows * cols), 40, 40, 3]` fp16 cells
/// padded with `-1.0` (`0xBC00`), matching `Inkling2ImageProcessor`.
pub fn preprocessImages(allocator: std.mem.Allocator, images: []const DecodedImage) !PreprocessedVision {
    const cell_sz: usize = abi.HIX2_VIT_CELL;
    const grid_thw = try allocator.alloc([3]i32, images.len);
    errdefer allocator.free(grid_thw);

    var total_cells: usize = 0;
    for (images, 0..) |img, i| {
        const rows: usize = (img.height + cell_sz - 1) / cell_sz;
        const cols: usize = (img.width + cell_sz - 1) / cell_sz;
        grid_thw[i] = .{ 1, @intCast(rows), @intCast(cols) };
        total_cells += rows * cols;
    }

    const neg_one_f16: u16 = @bitCast(@as(f16, -1.0));
    const pixels_f16 = try allocator.alloc(u16, total_cells * cell_sz * cell_sz * 3);
    @memset(pixels_f16, neg_one_f16);

    var u8_to_f16: [256]u16 = undefined;
    for (0..256) |v| {
        u8_to_f16[v] = @bitCast(@as(f16, @floatFromInt(v)));
    }

    var cell_base: usize = 0;
    for (images, 0..) |img, i| {
        const rows: usize = @intCast(grid_thw[i][1]);
        const cols: usize = @intCast(grid_thw[i][2]);
        if (img.rgb.len == 0) {
            cell_base += rows * cols;
            continue;
        }
        for (0..img.height) |py| {
            const cr = py / cell_sz;
            const ly = py % cell_sz;
            for (0..img.width) |px| {
                const cc = px / cell_sz;
                const lx = px % cell_sz;
                const cidx = cell_base + cr * cols + cc;
                const dst = ((cidx * cell_sz + ly) * cell_sz + lx) * 3;
                const src = (py * img.width + px) * 3;
                pixels_f16[dst + 0] = u8_to_f16[img.rgb[src + 0]];
                pixels_f16[dst + 1] = u8_to_f16[img.rgb[src + 1]];
                pixels_f16[dst + 2] = u8_to_f16[img.rgb[src + 2]];
            }
        }
        cell_base += rows * cols;
    }

    return .{
        .allocator = allocator,
        .pixels_f16 = pixels_f16,
        .grid_thw = grid_thw,
    };
}

fn writePngChunk(out: *std.ArrayList(u8), allocator: std.mem.Allocator, tag: *const [4]u8, body: []const u8) !void {
    var len_be: [4]u8 = undefined;
    std.mem.writeInt(u32, &len_be, @intCast(body.len), .big);
    try out.appendSlice(allocator, &len_be);
    const crc_start = out.items.len;
    try out.appendSlice(allocator, tag);
    try out.appendSlice(allocator, body);
    var crc = std.hash.Crc32.init();
    crc.update(out.items[crc_start..]);
    var crc_be: [4]u8 = undefined;
    std.mem.writeInt(u32, &crc_be, crc.final(), .big);
    try out.appendSlice(allocator, &crc_be);
}

/// Encodes an RGB24 buffer as a standard compliant 8-bit PNG (zlib stored blocks).
pub fn encodeStoredRgbPng(allocator: std.mem.Allocator, rgb: []const u8, width: u32, height: u32) ![]u8 {
    if (width == 0 or height == 0) return error.InvalidImageDimensions;
    const row_bytes = @as(usize, width) * 3;
    if (rgb.len != row_bytes * @as(usize, height)) return error.InvalidImageDimensions;

    const stride = 1 + row_bytes;
    const raw = try allocator.alloc(u8, stride * @as(usize, height));
    defer allocator.free(raw);
    for (0..height) |y| {
        raw[y * stride] = 0;
        @memcpy(raw[y * stride + 1 ..][0..row_bytes], rgb[y * row_bytes ..][0..row_bytes]);
    }

    var s1: u32 = 1;
    var s2: u32 = 0;
    var ai: usize = 0;
    while (ai < raw.len) {
        const chunk_end = @min(raw.len, ai + 5552);
        for (raw[ai..chunk_end]) |b| {
            s1 += b;
            s2 += s1;
        }
        s1 %= 65521;
        s2 %= 65521;
        ai = chunk_end;
    }
    const adler = (s2 << 16) | s1;

    const num_blocks = @max((raw.len + 65534) / 65535, 1);
    const idat_len = 2 + raw.len + num_blocks * 5 + 4;
    const idat = try allocator.alloc(u8, idat_len);
    defer allocator.free(idat);
    idat[0] = 0x78;
    idat[1] = 0x01;
    var pos: usize = 2;
    var off: usize = 0;
    while (off < raw.len or pos == 2) {
        const rem = raw.len - off;
        const blk_len: u16 = @intCast(@min(rem, 65535));
        const is_final: u8 = if (off + blk_len >= raw.len) 1 else 0;
        idat[pos] = is_final;
        std.mem.writeInt(u16, idat[pos + 1 ..][0..2], blk_len, .little);
        std.mem.writeInt(u16, idat[pos + 3 ..][0..2], ~blk_len, .little);
        pos += 5;
        if (blk_len > 0) {
            @memcpy(idat[pos..][0..blk_len], raw[off..][0..blk_len]);
            pos += blk_len;
            off += blk_len;
        } else break;
    }
    std.mem.writeInt(u32, idat[pos..][0..4], adler, .big);

    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "\x89PNG\r\n\x1a\n");

    var ihdr: [13]u8 = @splat(0);
    std.mem.writeInt(u32, ihdr[0..4], width, .big);
    std.mem.writeInt(u32, ihdr[4..8], height, .big);
    ihdr[8] = 8;
    ihdr[9] = 2; // RGB24
    try writePngChunk(&out, allocator, "IHDR", &ihdr);
    try writePngChunk(&out, allocator, "IDAT", idat);
    try writePngChunk(&out, allocator, "IEND", &.{});
    return try out.toOwnedSlice(allocator);
}

test "base64, checkerboard alpha, PPM decode, and 40x40 -1 cell padding" {
    const allocator = std.testing.allocator;
    const dec = try parseDataUri(allocator, "data:image/png;base64,SGVsbG8=");
    defer allocator.free(dec);
    try std.testing.expectEqualStrings("Hello", dec);

    // 1x1 transparent white pixel at (0,0) -> over checkerboard 204
    const rgba = [_]u8{ 255, 255, 255, 0 };
    const comp = try compositeRgbaCheckerboard(allocator, &rgba, 1, 1);
    defer allocator.free(comp);
    try std.testing.expectEqualSlices(u8, &.{ 204, 204, 204 }, comp);

    // 2x1 PPM image -> padded to 1 cell (40x40x3) with -1.0 outside [0..2, 0..1]
    const ppm = "P6\n2 1\n255\n" ++ [_]u8{ 10, 20, 30, 40, 50, 60 };
    var img = try decodeImageBytes(allocator, ppm);
    defer img.deinit();
    var prep = try preprocessImages(allocator, &.{img});
    defer prep.deinit();
    try std.testing.expectEqual([3]i32{ 1, 1, 1 }, prep.grid_thw[0]);
    try std.testing.expectEqual(@as(u16, @bitCast(@as(f16, 10.0))), prep.pixels_f16[0]);
    try std.testing.expectEqual(@as(u16, @bitCast(@as(f16, 60.0))), prep.pixels_f16[5]);
    try std.testing.expectEqual(@as(u16, @bitCast(@as(f16, -1.0))), prep.pixels_f16[6]);

    // Hardware-deferred baseline JPEG detection
    var jimg = try decodeImageBytes(allocator, &vcn.TEST_JPEG_64X64);
    defer jimg.deinit();
    try std.testing.expectEqual(@as(u32, 64), jimg.width);
    try std.testing.expectEqual(@as(u32, 64), jimg.height);
    try std.testing.expectEqual(@as(usize, 4), jimg.cellCount());
    try std.testing.expect(jimg.jpeg_bytes != null);

    // Multi-block PNG round-trip (RGB24 -> stored PNG -> decodeImageBytes)
    const src_rgb = try vcn.generateTestRgbQuadrants(allocator, 320, 240, 2);
    defer allocator.free(src_rgb);
    const png = try encodeStoredRgbPng(allocator, src_rgb, 320, 240);
    defer allocator.free(png);
    var pimg = try decodeImageBytes(allocator, png);
    defer pimg.deinit();
    try std.testing.expectEqual(@as(u32, 320), pimg.width);
    try std.testing.expectEqual(@as(u32, 240), pimg.height);
    try std.testing.expectEqualSlices(u8, src_rgb, pimg.rgb);
}
