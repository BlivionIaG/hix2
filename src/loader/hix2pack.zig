const std = @import("std");
const linux = std.os.linux;
const abi = @import("abi");
const util = @import("util");
const st = @import("safetensors.zig");
const hi2 = @import("hi2_repack.zig");
const model_config = @import("model_config.zig");

pub const PACK_MAGIC: [8]u8 = "HIX2PACK".*;
pub const PACK_VERSION: u32 = 1;
pub const PACK_FLAG_SINGLE_COPY_MOE: u32 = 8;
pub const HEADER_SIZE: usize = 104;
pub const TOC_FIXED_SIZE: usize = 88;
pub const PAYLOAD_START_ALIGN: usize = 4096;
pub const ENTRY_PAYLOAD_ALIGN: usize = 128;

pub const ModelMeta = struct {
    tp_world: u32 = 1,
    tp_rank: u32 = 0,
    hidden_size: u32 = 2304,
    num_layers: u32 = 24,
    vocab_size: u32 = 200_058,
    n_experts: u32 = 128,
    intermediate_size: u32 = 1152,
    flags: u32 = 0,
};

pub const Hix2PackHeader = struct {
    magic: [8]u8,
    version: u32,
    meta: ModelMeta,
    num_entries: u32,
    toc_offset: u64,
    payload_offset: u64,
    payload_bytes: u64,
    sha256: [32]u8,

    pub fn encode(self: *const Hix2PackHeader, out: *[HEADER_SIZE]u8) void {
        @memcpy(out[0..8], &self.magic);
        std.mem.writeInt(u32, out[8..12], self.version, .little);
        std.mem.writeInt(u32, out[12..16], self.meta.tp_world, .little);
        std.mem.writeInt(u32, out[16..20], self.meta.tp_rank, .little);
        std.mem.writeInt(u32, out[20..24], self.meta.hidden_size, .little);
        std.mem.writeInt(u32, out[24..28], self.meta.num_layers, .little);
        std.mem.writeInt(u32, out[28..32], self.meta.vocab_size, .little);
        std.mem.writeInt(u32, out[32..36], self.meta.n_experts, .little);
        std.mem.writeInt(u32, out[36..40], self.meta.intermediate_size, .little);
        std.mem.writeInt(u32, out[40..44], self.num_entries, .little);
        std.mem.writeInt(u32, out[44..48], self.meta.flags, .little);
        std.mem.writeInt(u64, out[48..56], self.toc_offset, .little);
        std.mem.writeInt(u64, out[56..64], self.payload_offset, .little);
        std.mem.writeInt(u64, out[64..72], self.payload_bytes, .little);
        @memcpy(out[72..104], &self.sha256);
    }

    pub fn decode(raw: *const [HEADER_SIZE]u8) !Hix2PackHeader {
        if (!std.mem.eql(u8, raw[0..8], &PACK_MAGIC)) return error.InvalidPackMagic;
        const ver = std.mem.readInt(u32, raw[8..12], .little);
        if (ver != PACK_VERSION) return error.UnsupportedPackVersion;
        var sha: [32]u8 = undefined;
        @memcpy(&sha, raw[72..104]);
        return .{
            .magic = PACK_MAGIC,
            .version = ver,
            .meta = .{
                .tp_world = std.mem.readInt(u32, raw[12..16], .little),
                .tp_rank = std.mem.readInt(u32, raw[16..20], .little),
                .hidden_size = std.mem.readInt(u32, raw[20..24], .little),
                .num_layers = std.mem.readInt(u32, raw[24..28], .little),
                .vocab_size = std.mem.readInt(u32, raw[28..32], .little),
                .n_experts = std.mem.readInt(u32, raw[32..36], .little),
                .intermediate_size = std.mem.readInt(u32, raw[36..40], .little),
                .flags = std.mem.readInt(u32, raw[44..48], .little),
            },
            .num_entries = std.mem.readInt(u32, raw[40..44], .little),
            .toc_offset = std.mem.readInt(u64, raw[48..56], .little),
            .payload_offset = std.mem.readInt(u64, raw[56..64], .little),
            .payload_bytes = std.mem.readInt(u64, raw[64..72], .little),
            .sha256 = sha,
        };
    }
};

pub const Hix2PackEntry = struct {
    name: []u8,
    dtype: st.DType,
    ndim: u8,
    shape: [8]usize,
    data_offset: u64,
    byte_len: u64,

    pub fn shapeSlice(self: *const Hix2PackEntry) []const usize {
        return self.shape[0..self.ndim];
    }
};

pub const PackWriteItem = struct {
    name: []const u8,
    dtype: st.DType,
    shape: []const usize,
    data: []const u8,
};

fn alignUp(val: usize, alignment: usize) usize {
    return (val + alignment - 1) & ~(alignment - 1);
}

fn dtypeToU8(dt: st.DType) u8 {
    return @intFromEnum(dt);
}

fn u8ToDtype(v: u8) !st.DType {
    return switch (v) {
        0 => .f16,
        1 => .bf16,
        2 => .f32,
        3 => .f64,
        4 => .i8,
        5 => .u8,
        6 => .i16,
        7 => .u16,
        8 => .i32,
        9 => .u32,
        10 => .i64,
        11 => .u64,
        12 => .bool_t,
        else => error.UnsupportedDType,
    };
}

const writeAllFd = util.common.writeAllFd;

fn preadExactFd(fd: linux.fd_t, dst: []u8, offset: u64) !void {
    var off: usize = 0;
    while (off < dst.len) {
        const rc = linux.pread(fd, dst[off..].ptr, dst.len - off, @intCast(offset + off));
        if (linux.errno(rc) != .SUCCESS) return error.ReadFailed;
        const n: usize = rc;
        if (n == 0) return error.UnexpectedEof;
        off += n;
    }
}

/// Writes an aligned `.hix2pack` file with SHA256 verification over TOC + aligned payload.
pub fn writePackFile(
    allocator: std.mem.Allocator,
    path: []const u8,
    meta: ModelMeta,
    items: []const PackWriteItem,
) !Hix2PackHeader {
    var toc_len: usize = 0;
    var payload_cursor: usize = 0;
    for (items) |it| {
        if (it.shape.len > 8) return error.UnsupportedShapeRank;
        toc_len += TOC_FIXED_SIZE + it.name.len;
        payload_cursor = alignUp(payload_cursor, ENTRY_PAYLOAD_ALIGN);
        payload_cursor += it.data.len;
    }
    const total_payload_bytes = alignUp(payload_cursor, ENTRY_PAYLOAD_ALIGN);
    const toc_offset: usize = HEADER_SIZE;
    const payload_offset: usize = alignUp(toc_offset + toc_len, PAYLOAD_START_ALIGN);
    const pad_between: usize = payload_offset - (toc_offset + toc_len);

    const toc_buf = try allocator.alloc(u8, toc_len);
    defer allocator.free(toc_buf);

    var toc_pos: usize = 0;
    payload_cursor = 0;
    for (items) |it| {
        payload_cursor = alignUp(payload_cursor, ENTRY_PAYLOAD_ALIGN);
        const rec = toc_buf[toc_pos..][0..TOC_FIXED_SIZE];
        @memset(rec, 0);
        std.mem.writeInt(u32, rec[0..4], @intCast(it.name.len), .little);
        rec[4] = dtypeToU8(it.dtype);
        rec[5] = @intCast(it.shape.len);
        for (it.shape, 0..) |d, si| {
            std.mem.writeInt(u64, rec[8 + si * 8 ..][0..8], @intCast(d), .little);
        }
        std.mem.writeInt(u64, rec[72..80], @intCast(payload_cursor), .little);
        std.mem.writeInt(u64, rec[80..88], @intCast(it.data.len), .little);
        toc_pos += TOC_FIXED_SIZE;
        @memcpy(toc_buf[toc_pos..][0..it.name.len], it.name);
        toc_pos += it.name.len;
        payload_cursor += it.data.len;
    }

    var zeros: [4096]u8 = @splat(0);
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    hasher.update(toc_buf);
    var rem_pad = pad_between;
    while (rem_pad > 0) {
        const chunk = @min(rem_pad, zeros.len);
        hasher.update(zeros[0..chunk]);
        rem_pad -= chunk;
    }

    var hash_cursor: usize = 0;
    for (items) |it| {
        const next_off = alignUp(hash_cursor, ENTRY_PAYLOAD_ALIGN);
        if (next_off > hash_cursor) {
            hasher.update(zeros[0..(next_off - hash_cursor)]);
        }
        hasher.update(it.data);
        hash_cursor = next_off + it.data.len;
    }
    if (total_payload_bytes > hash_cursor) {
        hasher.update(zeros[0..(total_payload_bytes - hash_cursor)]);
    }

    var digest: [32]u8 = undefined;
    hasher.final(&digest);

    const hdr = Hix2PackHeader{
        .magic = PACK_MAGIC,
        .version = PACK_VERSION,
        .meta = meta,
        .num_entries = @intCast(items.len),
        .toc_offset = toc_offset,
        .payload_offset = payload_offset,
        .payload_bytes = total_payload_bytes,
        .sha256 = digest,
    };

    var hdr_bytes: [HEADER_SIZE]u8 = undefined;
    hdr.encode(&hdr_bytes);

    const path_z = try allocator.allocSentinel(u8, path.len, 0);
    defer allocator.free(path_z);
    @memcpy(path_z, path);

    const open_rc = linux.open(path_z.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .CLOEXEC = true }, 0o644);
    if (linux.errno(open_rc) != .SUCCESS) return error.OpenFailed;
    const fd: linux.fd_t = @intCast(open_rc);
    defer _ = linux.close(fd);

    try writeAllFd(fd, &hdr_bytes);
    try writeAllFd(fd, toc_buf);
    rem_pad = pad_between;
    while (rem_pad > 0) {
        const chunk = @min(rem_pad, zeros.len);
        try writeAllFd(fd, zeros[0..chunk]);
        rem_pad -= chunk;
    }

    var w_cursor: usize = 0;
    for (items) |it| {
        const next_off = alignUp(w_cursor, ENTRY_PAYLOAD_ALIGN);
        if (next_off > w_cursor) {
            try writeAllFd(fd, zeros[0..(next_off - w_cursor)]);
        }
        try writeAllFd(fd, it.data);
        w_cursor = next_off + it.data.len;
    }
    if (total_payload_bytes > w_cursor) {
        try writeAllFd(fd, zeros[0..(total_payload_bytes - w_cursor)]);
    }

    return hdr;
}

pub const PackPlanItem = struct {
    name: []const u8,
    dtype: st.DType,
    shape: []const usize,
    byte_len: u64,
};

pub const PackStreamWriter = struct {
    allocator: std.mem.Allocator,
    fd: linux.fd_t,
    meta: ModelMeta,
    items: []PackPlanItem,
    names_owned: [][]u8,
    shapes_owned: [][8]usize,
    toc_offset: u64,
    payload_offset: u64,
    total_payload_bytes: u64,
    w_cursor: u64 = 0,
    next_idx: usize = 0,
    hasher: std.crypto.hash.sha2.Sha256,

    pub fn begin(
        allocator: std.mem.Allocator,
        path: []const u8,
        meta: ModelMeta,
        plan: []const PackPlanItem,
    ) !PackStreamWriter {
        var toc_len: usize = 0;
        var payload_cursor: u64 = 0;
        const items = try allocator.alloc(PackPlanItem, plan.len);
        errdefer allocator.free(items);
        const names_owned = try allocator.alloc([]u8, plan.len);
        var inited_n: usize = 0;
        errdefer {
            for (0..inited_n) |i| allocator.free(names_owned[i]);
            allocator.free(names_owned);
        }
        const shapes_owned = try allocator.alloc([8]usize, plan.len);
        errdefer allocator.free(shapes_owned);

        for (plan, 0..) |it, i| {
            if (it.shape.len > 8) return error.UnsupportedShapeRank;
            names_owned[i] = try allocator.dupe(u8, it.name);
            inited_n = i + 1;
            @memset(&shapes_owned[i], 0);
            @memcpy(shapes_owned[i][0..it.shape.len], it.shape);
            const blen: u64 = it.byte_len;
            toc_len += TOC_FIXED_SIZE + it.name.len;
            payload_cursor = alignUpU64(payload_cursor, ENTRY_PAYLOAD_ALIGN);
            payload_cursor += blen;
            items[i] = .{
                .name = names_owned[i],
                .dtype = it.dtype,
                .shape = shapes_owned[i][0..it.shape.len],
                .byte_len = blen,
            };
        }
        const total_payload_bytes = alignUpU64(payload_cursor, ENTRY_PAYLOAD_ALIGN);
        const toc_offset: u64 = HEADER_SIZE;
        const payload_offset: u64 = alignUpU64(toc_offset + toc_len, PAYLOAD_START_ALIGN);
        const pad_between: usize = @intCast(payload_offset - (toc_offset + toc_len));

        const toc_buf = try allocator.alloc(u8, toc_len);
        defer allocator.free(toc_buf);

        var toc_pos: usize = 0;
        payload_cursor = 0;
        for (items) |it| {
            payload_cursor = alignUpU64(payload_cursor, ENTRY_PAYLOAD_ALIGN);
            const rec = toc_buf[toc_pos..][0..TOC_FIXED_SIZE];
            @memset(rec, 0);
            std.mem.writeInt(u32, rec[0..4], @intCast(it.name.len), .little);
            rec[4] = dtypeToU8(it.dtype);
            rec[5] = @intCast(it.shape.len);
            for (it.shape, 0..) |d, si| {
                std.mem.writeInt(u64, rec[8 + si * 8 ..][0..8], @intCast(d), .little);
            }
            std.mem.writeInt(u64, rec[72..80], payload_cursor, .little);
            std.mem.writeInt(u64, rec[80..88], it.byte_len, .little);
            toc_pos += TOC_FIXED_SIZE;
            @memcpy(toc_buf[toc_pos..][0..it.name.len], it.name);
            toc_pos += it.name.len;
            payload_cursor += it.byte_len;
        }

        const path_z = try allocator.allocSentinel(u8, path.len, 0);
        defer allocator.free(path_z);
        @memcpy(path_z, path);

        const open_rc = linux.open(path_z.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .CLOEXEC = true }, 0o644);
        if (linux.errno(open_rc) != .SUCCESS) return error.OpenFailed;
        const fd: linux.fd_t = @intCast(open_rc);
        errdefer _ = linux.close(fd);

        var zeros: [4096]u8 = @splat(0);
        try writeAllFd(fd, zeros[0..HEADER_SIZE]);
        try writeAllFd(fd, toc_buf);

        var hasher = std.crypto.hash.sha2.Sha256.init(.{});
        hasher.update(toc_buf);
        var rem_pad = pad_between;
        while (rem_pad > 0) {
            const chunk = @min(rem_pad, zeros.len);
            try writeAllFd(fd, zeros[0..chunk]);
            hasher.update(zeros[0..chunk]);
            rem_pad -= chunk;
        }

        return .{
            .allocator = allocator,
            .fd = fd,
            .meta = meta,
            .items = items,
            .names_owned = names_owned,
            .shapes_owned = shapes_owned,
            .toc_offset = toc_offset,
            .payload_offset = payload_offset,
            .total_payload_bytes = total_payload_bytes,
            .hasher = hasher,
        };
    }

    pub fn writeNextEntry(self: *PackStreamWriter, name: []const u8, data: []const u8) !void {
        if (self.next_idx >= self.items.len) return error.TooManyEntries;
        const expected = &self.items[self.next_idx];
        if (!std.mem.eql(u8, expected.name, name) or data.len != expected.byte_len) {
            return error.StreamPlanMismatch;
        }
        const next_off = alignUpU64(self.w_cursor, ENTRY_PAYLOAD_ALIGN);
        if (next_off > self.w_cursor) {
            var zeros: [ENTRY_PAYLOAD_ALIGN]u8 = @splat(0);
            const pad_n: usize = @intCast(next_off - self.w_cursor);
            try writeAllFd(self.fd, zeros[0..pad_n]);
            self.hasher.update(zeros[0..pad_n]);
        }
        try writeAllFd(self.fd, data);
        self.hasher.update(data);
        self.w_cursor = next_off + data.len;
        self.next_idx += 1;
    }

    pub fn finish(self: *PackStreamWriter) !Hix2PackHeader {
        if (self.next_idx != self.items.len) return error.IncompleteStreamPack;
        if (self.total_payload_bytes > self.w_cursor) {
            var zeros: [ENTRY_PAYLOAD_ALIGN]u8 = @splat(0);
            const pad_n: usize = @intCast(self.total_payload_bytes - self.w_cursor);
            try writeAllFd(self.fd, zeros[0..pad_n]);
            self.hasher.update(zeros[0..pad_n]);
        }
        var digest: [32]u8 = undefined;
        self.hasher.final(&digest);
        const hdr = Hix2PackHeader{
            .magic = PACK_MAGIC,
            .version = PACK_VERSION,
            .meta = self.meta,
            .num_entries = @intCast(self.items.len),
            .toc_offset = self.toc_offset,
            .payload_offset = self.payload_offset,
            .payload_bytes = self.total_payload_bytes,
            .sha256 = digest,
        };
        var hdr_bytes: [HEADER_SIZE]u8 = undefined;
        hdr.encode(&hdr_bytes);
        if (linux.errno(linux.lseek(self.fd, 0, linux.SEEK.SET)) != .SUCCESS) return error.SeekFailed;
        try writeAllFd(self.fd, &hdr_bytes);
        return hdr;
    }

    pub fn deinit(self: *PackStreamWriter) void {
        _ = linux.close(self.fd);
        for (self.names_owned) |n| self.allocator.free(n);
        self.allocator.free(self.names_owned);
        self.allocator.free(self.shapes_owned);
        self.allocator.free(self.items);
    }
};

fn alignUpU64(val: u64, alignment: u64) u64 {
    return (val + alignment - 1) & ~(alignment - 1);
}

pub const Hix2PackFile = struct {
    allocator: std.mem.Allocator,
    header: Hix2PackHeader,
    entries: []Hix2PackEntry,
    payload: []align(ENTRY_PAYLOAD_ALIGN) u8,
    used_io_uring: bool,

    pub fn open(allocator: std.mem.Allocator, path: []const u8, use_io_uring: bool) !Hix2PackFile {
        const path_z = try allocator.allocSentinel(u8, path.len, 0);
        defer allocator.free(path_z);
        @memcpy(path_z, path);

        const open_rc = linux.open(path_z.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
        if (linux.errno(open_rc) != .SUCCESS) return error.OpenFailed;
        const fd: linux.fd_t = @intCast(open_rc);
        defer _ = linux.close(fd);

        var hdr_bytes: [HEADER_SIZE]u8 = undefined;
        try preadExactFd(fd, &hdr_bytes, 0);
        const hdr = try Hix2PackHeader.decode(&hdr_bytes);

        if (hdr.payload_offset < hdr.toc_offset) return error.InvalidPackLayout;
        const meta_region_len: usize = @intCast(hdr.payload_offset - hdr.toc_offset);
        if (meta_region_len > 256 * 1024 * 1024) return error.InvalidPackLayout;

        const meta_region = try allocator.alloc(u8, meta_region_len);
        defer allocator.free(meta_region);
        try preadExactFd(fd, meta_region, hdr.toc_offset);

        var entries = try allocator.alloc(Hix2PackEntry, hdr.num_entries);
        var inited_entries: usize = 0;
        errdefer {
            for (0..inited_entries) |i| allocator.free(entries[i].name);
            allocator.free(entries);
        }

        var pos: usize = 0;
        for (0..hdr.num_entries) |i| {
            if (pos + TOC_FIXED_SIZE > meta_region_len) return error.InvalidPackLayout;
            const rec = meta_region[pos..][0..TOC_FIXED_SIZE];
            const name_len: usize = std.mem.readInt(u32, rec[0..4], .little);
            const dtype = try u8ToDtype(rec[4]);
            const ndim = rec[5];
            if (ndim > 8) return error.UnsupportedShapeRank;
            var shape: [8]usize = @splat(0);
            for (0..ndim) |si| {
                shape[si] = @intCast(std.mem.readInt(u64, rec[8 + si * 8 ..][0..8], .little));
            }
            const data_off = std.mem.readInt(u64, rec[72..80], .little);
            const byte_len = std.mem.readInt(u64, rec[80..88], .little);
            pos += TOC_FIXED_SIZE;
            if (pos + name_len > meta_region_len) return error.InvalidPackLayout;
            if (data_off > hdr.payload_bytes or byte_len > hdr.payload_bytes - data_off) {
                return error.InvalidPackLayout;
            }
            const name_dup = try allocator.dupe(u8, meta_region[pos..][0..name_len]);
            entries[i] = .{
                .name = name_dup,
                .dtype = dtype,
                .ndim = ndim,
                .shape = shape,
                .data_offset = data_off,
                .byte_len = byte_len,
            };
            pos += name_len;
            inited_entries += 1;
        }

        const payload_len: usize = @intCast(hdr.payload_bytes);
        const payload = try allocator.alignedAlloc(u8, .fromByteUnits(ENTRY_PAYLOAD_ALIGN), payload_len);
        errdefer allocator.free(payload);

        var io_uring_used = false;
        if (use_io_uring and payload_len > 0) {
            io_uring_used = try readPayloadViaIoUring(fd, payload, hdr.payload_offset);
        }
        if (!io_uring_used and payload_len > 0) {
            try preadExactFd(fd, payload, hdr.payload_offset);
        }

        var hasher = std.crypto.hash.sha2.Sha256.init(.{});
        hasher.update(meta_region);
        hasher.update(payload);
        var digest: [32]u8 = undefined;
        hasher.final(&digest);
        if (!std.mem.eql(u8, &digest, &hdr.sha256)) {
            return error.ChecksumMismatch;
        }

        return .{
            .allocator = allocator,
            .header = hdr,
            .entries = entries,
            .payload = payload,
            .used_io_uring = io_uring_used,
        };
    }

    pub fn deinit(self: *Hix2PackFile) void {
        for (self.entries) |e| self.allocator.free(e.name);
        self.allocator.free(self.entries);
        self.allocator.free(self.payload);
    }

    pub fn getEntry(self: *const Hix2PackFile, name: []const u8) ?*const Hix2PackEntry {
        for (self.entries) |*e| {
            if (std.mem.eql(u8, e.name, name)) return e;
        }
        return null;
    }

    pub fn entryBytes(self: *const Hix2PackFile, e: *const Hix2PackEntry) []const u8 {
        const s: usize = @intCast(e.data_offset);
        const n: usize = @intCast(e.byte_len);
        return self.payload[s..][0..n];
    }
};

/// Streaming reader keeping `< 350 MiB` host RAM by reading individual `.hix2pack`
/// entries via `io_uring` directly on demand instead of buffering all payload in RAM.
pub const Hix2PackStream = struct {
    allocator: std.mem.Allocator,
    fd: linux.fd_t,
    header: Hix2PackHeader,
    entries: []Hix2PackEntry,
    name_map: std.StringHashMap(usize),
    use_io_uring: bool,

    pub fn open(allocator: std.mem.Allocator, path: []const u8, use_io_uring: bool, verify_sha256: bool) !Hix2PackStream {
        const path_z = try allocator.allocSentinel(u8, path.len, 0);
        defer allocator.free(path_z);
        @memcpy(path_z, path);

        const open_rc = linux.open(path_z.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
        if (linux.errno(open_rc) != .SUCCESS) return error.OpenFailed;
        const fd: linux.fd_t = @intCast(open_rc);
        errdefer _ = linux.close(fd);

        var hdr_bytes: [HEADER_SIZE]u8 = undefined;
        try preadExactFd(fd, &hdr_bytes, 0);
        const hdr = try Hix2PackHeader.decode(&hdr_bytes);

        if (hdr.payload_offset < hdr.toc_offset) return error.InvalidPackLayout;
        const meta_region_len: usize = @intCast(hdr.payload_offset - hdr.toc_offset);
        if (meta_region_len > 256 * 1024 * 1024) return error.InvalidPackLayout;

        const meta_region = try allocator.alloc(u8, meta_region_len);
        defer allocator.free(meta_region);
        try preadExactFd(fd, meta_region, hdr.toc_offset);

        if (verify_sha256) {
            var hasher = std.crypto.hash.sha2.Sha256.init(.{});
            hasher.update(meta_region);
            const chunk_sz: usize = 16 * 1024 * 1024;
            const buf = try allocator.alloc(u8, chunk_sz);
            defer allocator.free(buf);
            var rem: u64 = hdr.payload_bytes;
            var off: u64 = hdr.payload_offset;
            while (rem > 0) {
                const take: usize = @intCast(@min(rem, @as(u64, chunk_sz)));
                try preadExactFd(fd, buf[0..take], off);
                hasher.update(buf[0..take]);
                off += take;
                rem -= take;
            }
            var digest: [32]u8 = undefined;
            hasher.final(&digest);
            if (!std.mem.eql(u8, &digest, &hdr.sha256)) return error.ChecksumMismatch;
        }

        var entries = try allocator.alloc(Hix2PackEntry, hdr.num_entries);
        var inited_entries: usize = 0;
        errdefer {
            for (0..inited_entries) |i| allocator.free(entries[i].name);
            allocator.free(entries);
        }
        var name_map = std.StringHashMap(usize).init(allocator);
        errdefer name_map.deinit();

        var pos: usize = 0;
        for (0..hdr.num_entries) |i| {
            if (pos + TOC_FIXED_SIZE > meta_region_len) return error.InvalidPackLayout;
            const rec = meta_region[pos..][0..TOC_FIXED_SIZE];
            const name_len: usize = std.mem.readInt(u32, rec[0..4], .little);
            const dtype = try u8ToDtype(rec[4]);
            const ndim = rec[5];
            if (ndim > 8) return error.UnsupportedShapeRank;
            var shape: [8]usize = @splat(0);
            for (0..ndim) |si| {
                shape[si] = @intCast(std.mem.readInt(u64, rec[8 + si * 8 ..][0..8], .little));
            }
            const data_off = std.mem.readInt(u64, rec[72..80], .little);
            const byte_len = std.mem.readInt(u64, rec[80..88], .little);
            pos += TOC_FIXED_SIZE;
            if (pos + name_len > meta_region_len) return error.InvalidPackLayout;
            if (data_off > hdr.payload_bytes or byte_len > hdr.payload_bytes - data_off) {
                return error.InvalidPackLayout;
            }
            const name_dup = try allocator.dupe(u8, meta_region[pos..][0..name_len]);
            entries[i] = .{
                .name = name_dup,
                .dtype = dtype,
                .ndim = ndim,
                .shape = shape,
                .data_offset = data_off,
                .byte_len = byte_len,
            };
            try name_map.put(name_dup, i);
            pos += name_len;
            inited_entries += 1;
        }

        return .{
            .allocator = allocator,
            .fd = fd,
            .header = hdr,
            .entries = entries,
            .name_map = name_map,
            .use_io_uring = use_io_uring,
        };
    }

    pub fn deinit(self: *Hix2PackStream) void {
        _ = linux.close(self.fd);
        self.name_map.deinit();
        for (self.entries) |e| self.allocator.free(e.name);
        self.allocator.free(self.entries);
    }

    pub fn getEntry(self: *const Hix2PackStream, name: []const u8) ?*const Hix2PackEntry {
        const idx = self.name_map.get(name) orelse return null;
        return &self.entries[idx];
    }

    pub fn readEntryInto(self: *const Hix2PackStream, e: *const Hix2PackEntry, dst: []u8) !void {
        if (dst.len != e.byte_len) return error.LengthMismatch;
        if (dst.len == 0) return;
        const abs_off = self.header.payload_offset + e.data_offset;
        if (self.use_io_uring and dst.len >= 64 * 1024) {
            if (try readPayloadViaIoUring(self.fd, dst, abs_off)) return;
        }
        try preadExactFd(self.fd, dst, abs_off);
    }

    pub fn readEntryAlloc(self: *const Hix2PackStream, allocator: std.mem.Allocator, name: []const u8) ![]align(64) u8 {
        const e = self.getEntry(name) orelse return error.MissingEntry;
        const len: usize = @intCast(e.byte_len);
        const buf = try allocator.alignedAlloc(u8, .fromByteUnits(64), len);
        errdefer allocator.free(buf);
        try self.readEntryInto(e, buf);
        return buf;
    }

    pub fn readEntryOptAlloc(self: *const Hix2PackStream, allocator: std.mem.Allocator, name: []const u8) !?[]align(64) u8 {
        const e = self.getEntry(name) orelse return null;
        const len: usize = @intCast(e.byte_len);
        const buf = try allocator.alignedAlloc(u8, .fromByteUnits(64), len);
        errdefer allocator.free(buf);
        try self.readEntryInto(e, buf);
        return buf;
    }
};

fn readPayloadViaIoUring(fd: linux.fd_t, dst: []u8, base_offset: u64) !bool {
    var ring = linux.IoUring.init(64, 0) catch return false;
    defer ring.deinit();

    const chunk_size: usize = 2 * 1024 * 1024;
    const max_inflight: usize = 32;
    var next_off: usize = 0;

    while (next_off < dst.len) {
        var submitted_chunks: usize = 0;
        var chunk_offs: [max_inflight]usize = undefined;
        var chunk_lens: [max_inflight]usize = undefined;

        while (submitted_chunks < max_inflight and next_off < dst.len) {
            const take = @min(chunk_size, dst.len - next_off);
            chunk_offs[submitted_chunks] = next_off;
            chunk_lens[submitted_chunks] = take;
            _ = try ring.read(@intCast(submitted_chunks), fd, .{ .buffer = dst[next_off..][0..take] }, base_offset + next_off);
            next_off += take;
            submitted_chunks += 1;
        }

        _ = try ring.submit_and_wait(@intCast(submitted_chunks));
        var done_count: usize = 0;
        var cqes: [64]linux.io_uring_cqe = undefined;
        while (done_count < submitted_chunks) {
            const got = try ring.copy_cqes(&cqes, 1);
            for (cqes[0..got]) |cqe| {
                if (cqe.res < 0) return error.ReadFailed;
                const idx: usize = @intCast(cqe.user_data);
                const got_bytes: usize = @intCast(cqe.res);
                if (got_bytes < chunk_lens[idx]) {
                    try preadExactFd(
                        fd,
                        dst[chunk_offs[idx] + got_bytes .. chunk_offs[idx] + chunk_lens[idx]],
                        base_offset + chunk_offs[idx] + got_bytes,
                    );
                }
                done_count += 1;
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Multi-Shard Safetensors Directory + Inkling-2-Mini Key Mapping & Conversion
// ---------------------------------------------------------------------------

pub const SafetensorsDir = struct {
    allocator: std.mem.Allocator,
    dir_path: []u8,
    shard_names: std.ArrayList([]u8),
    shard_files: std.ArrayList(?st.SafetensorsFile),
    key_to_shard: std.StringHashMap(usize),
    mtp_file: ?st.SafetensorsFile,

    pub fn open(allocator: std.mem.Allocator, dir_path: []const u8) !SafetensorsDir {
        var self = SafetensorsDir{
            .allocator = allocator,
            .dir_path = try allocator.dupe(u8, dir_path),
            .shard_names = std.ArrayList([]u8).empty,
            .shard_files = std.ArrayList(?st.SafetensorsFile).empty,
            .key_to_shard = std.StringHashMap(usize).init(allocator),
            .mtp_file = null,
        };
        errdefer self.deinit();

        var shard_map = std.StringHashMap(usize).init(allocator);
        defer shard_map.deinit();

        const index_path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors.index.json", .{dir_path});
        defer allocator.free(index_path);

        if (readFileMalloc(allocator, index_path, 64 * 1024 * 1024)) |idx_bytes| {
            defer allocator.free(idx_bytes);
            const parsed = try std.json.parseFromSlice(std.json.Value, allocator, idx_bytes, .{});
            defer parsed.deinit();
            const root = switch (parsed.value) {
                .object => |o| o,
                else => return error.InvalidSafetensorsIndex,
            };
            const wm_val = root.get("weight_map") orelse return error.InvalidSafetensorsIndex;
            const wm = switch (wm_val) {
                .object => |o| o,
                else => return error.InvalidSafetensorsIndex,
            };
            var it = wm.iterator();
            while (it.next()) |entry| {
                const shard_rel = switch (entry.value_ptr.*) {
                    .string => |s| s,
                    else => return error.InvalidSafetensorsIndex,
                };
                const s_idx = if (shard_map.get(shard_rel)) |existing|
                    existing
                else blk: {
                    const dup = try allocator.dupe(u8, shard_rel);
                    errdefer allocator.free(dup);
                    const ni = self.shard_names.items.len;
                    try self.shard_names.append(allocator, dup);
                    try self.shard_files.append(allocator, null);
                    try shard_map.put(dup, ni);
                    break :blk ni;
                };
                const k_dup = try allocator.dupe(u8, entry.key_ptr.*);
                errdefer allocator.free(k_dup);
                try self.key_to_shard.put(k_dup, s_idx);
            }
        } else |_| {
            const single_name = "model.safetensors";
            const single_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir_path, single_name });
            defer allocator.free(single_path);
            var sf = try st.SafetensorsFile.open(allocator, single_path);
            errdefer sf.deinit();

            const s_dup = try allocator.dupe(u8, single_name);
            errdefer allocator.free(s_dup);
            try self.shard_names.append(allocator, s_dup);
            try self.shard_files.append(allocator, sf);
            for (sf.tensors) |tm| {
                const k_dup = try allocator.dupe(u8, tm.name);
                errdefer allocator.free(k_dup);
                try self.key_to_shard.put(k_dup, 0);
            }
        }

        const mtp_path = try std.fmt.allocPrint(allocator, "{s}/mtp.safetensors", .{dir_path});
        defer allocator.free(mtp_path);
        if (st.SafetensorsFile.open(allocator, mtp_path)) |mtp_sf| {
            self.mtp_file = mtp_sf;
        } else |_| {}

        return self;
    }

    pub fn deinit(self: *SafetensorsDir) void {
        var it = self.key_to_shard.keyIterator();
        while (it.next()) |kp| self.allocator.free(kp.*);
        self.key_to_shard.deinit();
        for (self.shard_files.items) |*opt_sf| {
            if (opt_sf.*) |*sf| sf.deinit();
        }
        self.shard_files.deinit(self.allocator);
        for (self.shard_names.items) |sn| self.allocator.free(sn);
        self.shard_names.deinit(self.allocator);
        if (self.mtp_file) |*mf| mf.deinit();
        self.allocator.free(self.dir_path);
    }

    pub fn totalKeys(self: *const SafetensorsDir) usize {
        return self.key_to_shard.count() + if (self.mtp_file) |m| m.tensors.len else 0;
    }

    pub fn shardCount(self: *const SafetensorsDir) usize {
        return self.shard_names.items.len;
    }

    pub fn openShard(self: *SafetensorsDir, shard_idx: usize) !*const st.SafetensorsFile {
        if (shard_idx >= self.shard_files.items.len) return error.InvalidShard;
        if (self.shard_files.items[shard_idx] == null) {
            const full_path = try std.fmt.allocPrint(self.allocator, "{s}/{s}", .{
                self.dir_path,
                self.shard_names.items[shard_idx],
            });
            defer self.allocator.free(full_path);
            self.shard_files.items[shard_idx] = try st.SafetensorsFile.open(self.allocator, full_path);
        }
        return &self.shard_files.items[shard_idx].?;
    }

    pub const LookupResult = struct {
        meta: *const st.TensorMeta,
        bytes: []const u8,
    };

    pub fn getTensor(self: *SafetensorsDir, name: []const u8) !?LookupResult {
        if (self.key_to_shard.get(name)) |shard_idx| {
            const sf = try self.openShard(shard_idx);
            if (sf.getTensor(name)) |tm| {
                return .{ .meta = tm, .bytes = sf.tensorBytes(tm) };
            }
        }
        if (self.mtp_file) |*mf| {
            if (mf.getTensor(name)) |tm| {
                return .{ .meta = tm, .bytes = mf.tensorBytes(tm) };
            }
        }
        return null;
    }
};

fn readFileMalloc(allocator: std.mem.Allocator, path: []const u8, max_bytes: usize) ![]u8 {
    const path_z = try allocator.allocSentinel(u8, path.len, 0);
    defer allocator.free(path_z);
    @memcpy(path_z, path);

    const open_rc = linux.open(path_z.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    if (linux.errno(open_rc) != .SUCCESS) return error.OpenFailed;
    const fd: linux.fd_t = @intCast(open_rc);
    defer _ = linux.close(fd);

    const size_rc = linux.lseek(fd, 0, linux.SEEK.END);
    if (linux.errno(size_rc) != .SUCCESS) return error.SeekFailed;
    const file_size: usize = @intCast(size_rc);
    if (file_size > max_bytes) return error.FileTooBig;

    const out = try allocator.alloc(u8, file_size);
    errdefer allocator.free(out);
    try preadExactFd(fd, out, 0);
    return out;
}

pub const InklingKeyPair = struct {
    ckpt_suffix: []const u8,
    param_suffix: []const u8,
};

/// Exact per-layer key mapping matching `vllm/models/inkling2_loop/amd/model.py`.
pub const INKLING2_LAYER_KEY_MAP = [_]InklingKeyPair{
    .{ .ckpt_suffix = "attn_norm.weight", .param_suffix = "input_layernorm.weight" },
    .{ .ckpt_suffix = "q_input_norm.weight", .param_suffix = "q_input_layernorm.weight" },
    .{ .ckpt_suffix = "k_input_norm.weight", .param_suffix = "k_input_layernorm.weight" },
    .{ .ckpt_suffix = "v_input_norm.weight", .param_suffix = "v_input_layernorm.weight" },
    .{ .ckpt_suffix = "mlp_norm.weight", .param_suffix = "post_attention_layernorm.weight" },
    .{ .ckpt_suffix = "attn_sconv.weight", .param_suffix = "post_attention_convolution.conv1d.weight" },
    .{ .ckpt_suffix = "mlp_sconv.weight", .param_suffix = "post_mlp_convolution.conv1d.weight" },
    .{ .ckpt_suffix = "attn.wq_du.weight", .param_suffix = "self_attn.q_proj.linear.weight" },
    .{ .ckpt_suffix = "attn.q_l2_clip.scale", .param_suffix = "self_attn.q_proj.norm.scale" },
    .{ .ckpt_suffix = "attn.wk_dv.weight", .param_suffix = "self_attn.k_proj.linear.weight" },
    .{ .ckpt_suffix = "attn.wv_dv.weight", .param_suffix = "self_attn.v_proj.linear.weight" },
    .{ .ckpt_suffix = "attn.wo_ud.weight", .param_suffix = "self_attn.o_proj.linear.weight" },
    .{ .ckpt_suffix = "attn.gate_attn.weight", .param_suffix = "self_attn.o_proj.gate_proj.weight" },
    .{ .ckpt_suffix = "attn.attn_sink_proj.weight", .param_suffix = "self_attn.sink_proj.weight" },
    .{ .ckpt_suffix = "attn.wr_du.weight", .param_suffix = "self_attn.relative_position_bias.linear.weight" },
    .{ .ckpt_suffix = "attn.rel_l2_clip.scale", .param_suffix = "self_attn.relative_position_bias.norm.scale" },
    .{ .ckpt_suffix = "attn.rel_logits_proj.proj", .param_suffix = "self_attn.relative_position_bias.proj" },
    .{ .ckpt_suffix = "attn.k_sconv.weight", .param_suffix = "self_attn.k_proj.sconv.conv1d.weight" },
    .{ .ckpt_suffix = "attn.v_sconv.weight", .param_suffix = "self_attn.v_proj.sconv.conv1d.weight" },
    .{ .ckpt_suffix = "attn.k_sconv.static_w", .param_suffix = "self_attn.k_proj.sconv.static_weight" },
    .{ .ckpt_suffix = "attn.v_sconv.static_w", .param_suffix = "self_attn.v_proj.sconv.static_weight" },
    .{ .ckpt_suffix = "attn.k_sconv.weight_proj", .param_suffix = "self_attn.k_proj.sconv.weight_proj.weight" },
    .{ .ckpt_suffix = "attn.v_sconv.weight_proj", .param_suffix = "self_attn.v_proj.sconv.weight_proj.weight" },
    .{ .ckpt_suffix = "mlp.gate.weight", .param_suffix = "mlp.gate.weight" },
    .{ .ckpt_suffix = "mlp.gate.bias", .param_suffix = "mlp.gate.e_score_correction_bias" },
    .{ .ckpt_suffix = "attn_res.attn_query", .param_suffix = "attn_res.attn_query" },
    .{ .ckpt_suffix = "attn_res.mlp_query", .param_suffix = "attn_res.mlp_query" },
};

pub fn canonicalizeInklingKey(ckpt_name: []const u8, out_buf: []u8) ![]const u8 {
    if (std.mem.eql(u8, ckpt_name, "model.llm.embed.weight")) return "embed_tokens.weight";
    if (std.mem.eql(u8, ckpt_name, "model.llm.embed_norm.weight")) return "embed_norm.weight";
    if (std.mem.eql(u8, ckpt_name, "model.llm.norm.weight")) return "norm.weight";
    if (std.mem.eql(u8, ckpt_name, "model.llm.unembed.weight")) return "lm_head.weight";
    if (std.mem.eql(u8, ckpt_name, "model.llm.attn_res.output_query")) return "attn_res.output_query";
    if (std.mem.eql(u8, ckpt_name, "model.llm.middle_cycle_cross_pass_queries")) return "middle_cycle_cross_pass_queries";
    if (std.mem.eql(u8, ckpt_name, "model.llm.middle_cycle_cross_pass_kv_queries")) return "middle_cycle_cross_pass_kv_queries";

    const layer_prefix = "model.llm.layers.";
    if (std.mem.startsWith(u8, ckpt_name, layer_prefix)) {
        const rest = ckpt_name[layer_prefix.len..];
        if (std.mem.indexOfScalar(u8, rest, '.')) |dot| {
            const layer_str = rest[0..dot];
            const tail = rest[dot + 1 ..];
            for (INKLING2_LAYER_KEY_MAP) |pair| {
                if (std.mem.eql(u8, tail, pair.ckpt_suffix)) {
                    return try std.fmt.bufPrint(out_buf, "model.layers.{s}.{s}", .{ layer_str, pair.param_suffix });
                }
            }
            return try std.fmt.bufPrint(out_buf, "model.layers.{s}.{s}", .{ layer_str, tail });
        }
    }
    return ckpt_name;
}

pub const bf16BitsToF32 = util.common.bf16BitsToF32;
pub const bf16BitsToF16Bits = util.common.bf16BitsToF16Bits;
pub const bf16BytesToF16 = util.common.bf16BytesToF16;
pub const bf16BytesToF32 = util.common.bf16BytesToF32;

/// Reads an HI2 v4.1 tensor group (`<prefix>.hi2v4_*`) from a SafetensorsDir and
/// runs `hi2_repack.repackHi2Slice` for direct GPU consumption.
pub fn repackHi2ExpertFromSafetensors(
    allocator: std.mem.Allocator,
    dir: *SafetensorsDir,
    prefix: []const u8,
    k_pad: u32,
) !hi2.RepackedSlice {
    var name_buf: [256]u8 = undefined;

    const codes_k = try std.fmt.bufPrint(&name_buf, "{s}.hi2v4_codes", .{prefix});
    const codes_res = (try dir.getTensor(codes_k)) orelse return error.MissingHi2Tensor;
    const code_off_k = try std.fmt.bufPrint(&name_buf, "{s}.hi2v4_code_off", .{prefix});
    const code_off_res = (try dir.getTensor(code_off_k)) orelse return error.MissingHi2Tensor;
    const rs_k = try std.fmt.bufPrint(&name_buf, "{s}.hi2v4_row_scale", .{prefix});
    const rs_res = (try dir.getTensor(rs_k)) orelse return error.MissingHi2Tensor;
    const rnb_k = try std.fmt.bufPrint(&name_buf, "{s}.hi2v4_row_nbits", .{prefix});
    const rnb_res = (try dir.getTensor(rnb_k)) orelse return error.MissingHi2Tensor;

    const r_total: u32 = @intCast(rs_res.meta.numel());
    if (rnb_res.meta.numel() != r_total or code_off_res.meta.numel() != r_total + 1) {
        return error.LengthMismatch;
    }

    const codes = try allocator.alloc(u32, codes_res.meta.numel());
    defer allocator.free(codes);
    for (0..codes.len) |i| codes[i] = std.mem.readInt(u32, codes_res.bytes[i * 4 ..][0..4], .little);

    const code_off = try allocator.alloc(u32, code_off_res.meta.numel());
    defer allocator.free(code_off);
    for (0..code_off.len) |i| code_off[i] = std.mem.readInt(u32, code_off_res.bytes[i * 4 ..][0..4], .little);

    const row_scale = try allocator.alloc(u16, r_total);
    defer allocator.free(row_scale);
    for (0..r_total) |i| row_scale[i] = std.mem.readInt(u16, rs_res.bytes[i * 2 ..][0..2], .little);

    var col_scale_opt: ?[]u16 = null;
    defer if (col_scale_opt) |cs| allocator.free(cs);
    const cs_k = try std.fmt.bufPrint(&name_buf, "{s}.hi2v4_col_scale", .{prefix});
    if (try dir.getTensor(cs_k)) |cs_res| {
        const cs = try allocator.alloc(u16, cs_res.meta.numel());
        for (0..cs.len) |i| cs[i] = std.mem.readInt(u16, cs_res.bytes[i * 2 ..][0..2], .little);
        col_scale_opt = cs;
    }

    var cb2_opt: ?[4]u16 = null;
    const cb2_k = try std.fmt.bufPrint(&name_buf, "{s}.hi2v4_cb2", .{prefix});
    if (try dir.getTensor(cb2_k)) |cb2_res| {
        if (cb2_res.bytes.len >= 8) {
            var arr: [4]u16 = undefined;
            for (0..4) |i| arr[i] = std.mem.readInt(u16, cb2_res.bytes[i * 2 ..][0..2], .little);
            cb2_opt = arr;
        }
    }

    var cb3_opt: ?[8]u16 = null;
    const cb3_k = try std.fmt.bufPrint(&name_buf, "{s}.hi2v4_cb3", .{prefix});
    if (try dir.getTensor(cb3_k)) |cb3_res| {
        if (cb3_res.bytes.len >= 16) {
            var arr: [8]u16 = undefined;
            for (0..8) |i| arr[i] = std.mem.readInt(u16, cb3_res.bytes[i * 2 ..][0..2], .little);
            cb3_opt = arr;
        }
    }

    var cb4_opt: ?[16]u16 = null;
    const cb4_k = try std.fmt.bufPrint(&name_buf, "{s}.hi2v4_cb4", .{prefix});
    if (try dir.getTensor(cb4_k)) |cb4_res| {
        if (cb4_res.bytes.len >= 32) {
            var arr: [16]u16 = undefined;
            for (0..16) |i| arr[i] = std.mem.readInt(u16, cb4_res.bytes[i * 2 ..][0..2], .little);
            cb4_opt = arr;
        }
    }

    return try hi2.repackHi2Slice(allocator, .{
        .r_total = r_total,
        .k_pad = k_pad,
        .codes = codes,
        .code_off = code_off,
        .row_scale = row_scale,
        .row_nbits = rnb_res.bytes,
        .col_scale = col_scale_opt,
        .cb2 = cb2_opt,
        .cb3 = cb3_opt,
        .cb4 = cb4_opt,
    });
}

// ---------------------------------------------------------------------------
// Compact Layer HI2 Expert Blob Container (128 experts/part -> single io_uring blob)
// ---------------------------------------------------------------------------

pub const HI2_BLOB_MAGIC: [8]u8 = "HI2BLOB1".*;

pub const Hi2BlobHeader = extern struct {
    magic: [8]u8 = HI2_BLOB_MAGIC,
    num_experts: u32,
    pad0: u32 = 0,
};

pub const Hi2BlobExpertRecord = extern struct {
    w_i3_off: u64,
    w_i4_off: u64,
    w_i2_off: u64,
    row_scale_off: u64,
    row_id_off: u64,
    inv_col_scale_off: u64,
    cb2_off: u64,
    cb4_off: u64,
    w_i3_i8_off: u64,
    w_i4_i8_off: u64,
    w_i2_i8_off: u64,
    row_scale_i8_off: u64,
    cb3_pack: [4]u32,
    cb2_i8: u32,
    cb3_i8: [2]u32,
    cb4_i8: [4]u32,
    r_total: u32,
    c3: u32,
    c4: u32,
    c2: u32,
    k_pad: u32,
    has_inv_col_scale: u32,
};

const BlobExpertSizes = struct {
    r_total: u32,
    c3: u32,
    c4: u32,
    c2: u32,
    w_i3_bytes: u64,
    w_i4_bytes: u64,
    w_i2_bytes: u64,
    row_scale_bytes: u64,
    row_id_bytes: u64,
    inv_col_scale_bytes: u64,
    cb2_bytes: u64,
    cb4_bytes: u64,
    w_i3_i8_bytes: u64,
    w_i4_i8_bytes: u64,
    w_i2_i8_bytes: u64,
    row_scale_i8_bytes: u64,
    total_aligned_bytes: u64,
};

fn computeBlobExpertSizes(r_total: u32, k_pad: u32, row_nbits: []const u8, has_col_scale: bool) !BlobExpertSizes {
    var c3: u32 = 0;
    var c4: u32 = 0;
    var c2: u32 = 0;
    for (row_nbits) |nb| {
        switch (nb) {
            3 => c3 += 1,
            4 => c4 += 1,
            2 => c2 += 1,
            else => return error.UnsupportedNbits,
        }
    }
    const c3_p: u64 = (c3 + 3) & ~@as(u32, 3);
    const c4_p: u64 = (c4 + 3) & ~@as(u32, 3);
    const c2_p: u64 = (c2 + 3) & ~@as(u32, 3);
    const nw3: u64 = (k_pad / 32) * 3;
    const nw4: u64 = k_pad / 8;
    const nw2: u64 = k_pad / 16;

    const w3_b = nw3 * c3_p * 4;
    const w4_b = nw4 * c4_p * 4;
    const w2_b = nw2 * c2_p * 4;
    const rs_b: u64 = @as(u64, r_total) * 2;
    const rid_b: u64 = @as(u64, r_total) * 2;
    const ics_b: u64 = if (has_col_scale) @as(u64, k_pad) * 2 else 0;
    const cb2_b: u64 = 8;
    const cb4_b: u64 = 32;
    const w3_i8_b: u64 = 0;
    const w4_i8_b: u64 = 0;
    const w2_i8_b: u64 = 0;
    const rsi8_b: u64 = @as(u64, r_total) * 4;

    var tot: u64 = 0;
    inline for (.{ w3_b, w4_b, w2_b, rs_b, rid_b, ics_b, cb2_b, cb4_b, w3_i8_b, w4_i8_b, w2_i8_b, rsi8_b }) |sz| {
        if (sz > 0) tot += alignUpU64(sz, 64);
    }
    return .{
        .r_total = r_total,
        .c3 = c3,
        .c4 = c4,
        .c2 = c2,
        .w_i3_bytes = w3_b,
        .w_i4_bytes = w4_b,
        .w_i2_bytes = w2_b,
        .row_scale_bytes = rs_b,
        .row_id_bytes = rid_b,
        .inv_col_scale_bytes = ics_b,
        .cb2_bytes = cb2_b,
        .cb4_bytes = cb4_b,
        .w_i3_i8_bytes = w3_i8_b,
        .w_i4_i8_bytes = w4_i8_b,
        .w_i2_i8_bytes = w2_i8_b,
        .row_scale_i8_bytes = rsi8_b,
        .total_aligned_bytes = tot,
    };
}

fn measureStackedHi2BlobBytes(
    dir: *SafetensorsDir,
    prefix: []const u8,
    num_experts: usize,
    num_parts: usize,
    part_idx: usize,
    k_pad: u32,
) !u64 {
    var name_buf: [256]u8 = undefined;
    const po_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v4_part_off", .{prefix}))) orelse return error.MissingHi2Tensor;
    const rnb_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v4_row_nbits", .{prefix}))) orelse return error.MissingHi2Tensor;
    const cs_opt = try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v4_col_scale", .{prefix}));
    const has_cs = cs_opt != null;
    if (po_res.meta.numel() != num_experts * num_parts + 1) return error.LengthMismatch;

    var cursor: u64 = alignUpU64(@sizeOf(Hi2BlobHeader) + num_experts * @sizeOf(Hi2BlobExpertRecord), 128);
    for (0..num_experts) |e| {
        const idx = e * num_parts + part_idx;
        const r0: usize = @intCast(std.mem.readInt(i32, po_res.bytes[idx * 4 ..][0..4], .little));
        const r1: usize = @intCast(std.mem.readInt(i32, po_res.bytes[(idx + 1) * 4 ..][0..4], .little));
        const r_part: u32 = @intCast(r1 - r0);
        const sz = try computeBlobExpertSizes(r_part, k_pad, rnb_res.bytes[r0..r1], has_cs);
        cursor += sz.total_aligned_bytes;
    }
    return alignUpU64(cursor, 128);
}

fn appendBlobBytes(dst_blob: []u8, cur: *u64, bytes: []const u8) u64 {
    if (bytes.len == 0) return 0;
    const off = cur.*;
    @memcpy(dst_blob[@intCast(off)..][0..bytes.len], bytes);
    cur.* += alignUpU64(@intCast(bytes.len), 64);
    return off;
}

fn writeRepackedRecordToBlob(blob: []u8, cursor: *u64, rep: *const hi2.RepackedSlice) Hi2BlobExpertRecord {
    return .{
        .w_i3_off = appendBlobBytes(blob, cursor, std.mem.sliceAsBytes(rep.w_i3)),
        .w_i4_off = appendBlobBytes(blob, cursor, std.mem.sliceAsBytes(rep.w_i4)),
        .w_i2_off = appendBlobBytes(blob, cursor, std.mem.sliceAsBytes(rep.w_i2)),
        .row_scale_off = appendBlobBytes(blob, cursor, std.mem.sliceAsBytes(rep.row_scale_sorted)),
        .row_id_off = appendBlobBytes(blob, cursor, std.mem.sliceAsBytes(rep.row_id)),
        .inv_col_scale_off = if (rep.inv_col_scale) |ics| appendBlobBytes(blob, cursor, std.mem.sliceAsBytes(ics)) else 0,
        .cb2_off = appendBlobBytes(blob, cursor, std.mem.sliceAsBytes(&rep.cb2)),
        .cb4_off = appendBlobBytes(blob, cursor, std.mem.sliceAsBytes(&rep.cb4)),
        .w_i3_i8_off = 0,
        .w_i4_i8_off = 0,
        .w_i2_i8_off = 0,
        .row_scale_i8_off = appendBlobBytes(blob, cursor, std.mem.sliceAsBytes(rep.row_scale_i8)),
        .cb3_pack = rep.cb3_pack,
        .cb2_i8 = rep.cb2_i8,
        .cb3_i8 = rep.cb3_i8,
        .cb4_i8 = rep.cb4_i8,
        .r_total = rep.r_total,
        .c3 = rep.c3,
        .c4 = rep.c4,
        .c2 = rep.c2,
        .k_pad = rep.k_pad,
        .has_inv_col_scale = if (rep.inv_col_scale != null) 1 else 0,
    };
}

pub fn buildSingleExpertHi2Blob(allocator: std.mem.Allocator, rep: *const hi2.RepackedSlice) ![]align(64) u8 {
    const hdr_total: u64 = alignUpU64(@sizeOf(Hi2BlobHeader) + @sizeOf(Hi2BlobExpertRecord), 128);
    const lens = [_]usize{
        std.mem.sliceAsBytes(rep.w_i3).len,
        std.mem.sliceAsBytes(rep.w_i4).len,
        std.mem.sliceAsBytes(rep.w_i2).len,
        std.mem.sliceAsBytes(rep.row_scale_sorted).len,
        std.mem.sliceAsBytes(rep.row_id).len,
        if (rep.inv_col_scale) |ics| std.mem.sliceAsBytes(ics).len else 0,
        std.mem.sliceAsBytes(&rep.cb2).len,
        std.mem.sliceAsBytes(&rep.cb4).len,
        std.mem.sliceAsBytes(rep.row_scale_i8).len,
    };
    var tot: u64 = hdr_total;
    for (lens) |ln| {
        if (ln > 0) tot += alignUpU64(@intCast(ln), 64);
    }
    tot = alignUpU64(tot, 128);
    const blob = try allocator.alignedAlloc(u8, .fromByteUnits(64), @intCast(tot));
    errdefer allocator.free(blob);
    @memset(blob, 0);
    const hdr: *Hi2BlobHeader = @ptrCast(blob.ptr);
    hdr.* = .{ .num_experts = 1 };
    const rec: *Hi2BlobExpertRecord = @ptrCast(@alignCast(blob.ptr + @sizeOf(Hi2BlobHeader)));
    var cursor: u64 = hdr_total;
    rec.* = writeRepackedRecordToBlob(blob, &cursor, rep);
    return blob;
}

fn buildStackedHi2Blob(
    allocator: std.mem.Allocator,
    dir: *SafetensorsDir,
    prefix: []const u8,
    num_experts: usize,
    num_parts: usize,
    part_idx: usize,
    k_pad: u32,
    row_id_offset: u16,
) ![]align(64) u8 {
    var name_buf: [256]u8 = undefined;
    const codes_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v4_codes", .{prefix}))) orelse return error.MissingHi2Tensor;
    const co_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v4_code_off", .{prefix}))) orelse return error.MissingHi2Tensor;
    const rs_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v4_row_scale", .{prefix}))) orelse return error.MissingHi2Tensor;
    const rnb_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v4_row_nbits", .{prefix}))) orelse return error.MissingHi2Tensor;
    const po_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v4_part_off", .{prefix}))) orelse return error.MissingHi2Tensor;
    const cs_opt = try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v4_col_scale", .{prefix}));
    const cb2_opt = try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v4_cb2", .{prefix}));
    const cb3_opt = try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v4_cb3", .{prefix}));
    const cb4_opt = try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v4_cb4", .{prefix}));

    const total_len: usize = @intCast(try measureStackedHi2BlobBytes(dir, prefix, num_experts, num_parts, part_idx, k_pad));
    const blob = try allocator.alignedAlloc(u8, .fromByteUnits(64), total_len);
    errdefer allocator.free(blob);
    @memset(blob, 0);

    const hdr_ptr: *Hi2BlobHeader = @ptrCast(blob.ptr);
    hdr_ptr.* = .{ .magic = HI2_BLOB_MAGIC, .num_experts = @intCast(num_experts), .pad0 = 0 };
    const recs: [*]Hi2BlobExpertRecord = @ptrCast(@alignCast(blob.ptr + @sizeOf(Hi2BlobHeader)));
    var cursor: u64 = alignUpU64(@sizeOf(Hi2BlobHeader) + num_experts * @sizeOf(Hi2BlobExpertRecord), 128);

    var tmp_codes = std.ArrayList(u32).empty;
    defer tmp_codes.deinit(allocator);
    var tmp_co = std.ArrayList(u32).empty;
    defer tmp_co.deinit(allocator);
    var tmp_rs = std.ArrayList(u16).empty;
    defer tmp_rs.deinit(allocator);
    var tmp_cs = std.ArrayList(u16).empty;
    defer tmp_cs.deinit(allocator);

    for (0..num_experts) |e| {
        const idx = e * num_parts + part_idx;
        const r0: usize = @intCast(std.mem.readInt(i32, po_res.bytes[idx * 4 ..][0..4], .little));
        const r1: usize = @intCast(std.mem.readInt(i32, po_res.bytes[(idx + 1) * 4 ..][0..4], .little));
        const r_part: u32 = @intCast(r1 - r0);

        const c_start: usize = @intCast(std.mem.readInt(i32, co_res.bytes[r0 * 4 ..][0..4], .little));
        const c_end: usize = @intCast(std.mem.readInt(i32, co_res.bytes[r1 * 4 ..][0..4], .little));
        try tmp_codes.resize(allocator, c_end - c_start);
        for (c_start..c_end, 0..) |ci, k| {
            tmp_codes.items[k] = std.mem.readInt(u32, codes_res.bytes[ci * 4 ..][0..4], .little);
        }
        try tmp_co.resize(allocator, r_part + 1);
        for (r0 .. r1 + 1, 0..) |ri, k| {
            const abs_c: usize = @intCast(std.mem.readInt(i32, co_res.bytes[ri * 4 ..][0..4], .little));
            tmp_co.items[k] = @intCast(abs_c - c_start);
        }
        try tmp_rs.resize(allocator, r_part);
        for (r0..r1, 0..) |ri, k| {
            tmp_rs.items[k] = std.mem.readInt(u16, rs_res.bytes[ri * 2 ..][0..2], .little);
        }

        var cs_slice: ?[]const u16 = null;
        if (cs_opt) |cs_res| {
            try tmp_cs.resize(allocator, k_pad);
            const cs_base = e * k_pad * 2;
            for (0..k_pad) |k| {
                tmp_cs.items[k] = std.mem.readInt(u16, cs_res.bytes[cs_base + k * 2 ..][0..2], .little);
            }
            cs_slice = tmp_cs.items;
        }

        var cb2_arr_opt: ?[4]u16 = null;
        if (cb2_opt) |cb2_res| {
            var arr: [4]u16 = undefined;
            const row_off = if (cb2_res.meta.ndim == 2) idx * 4 else 0;
            for (0..4) |j| arr[j] = std.mem.readInt(u16, cb2_res.bytes[(row_off + j) * 2 ..][0..2], .little);
            cb2_arr_opt = arr;
        }
        var cb3_arr_opt: ?[8]u16 = null;
        if (cb3_opt) |cb3_res| {
            var arr: [8]u16 = undefined;
            const row_off = if (cb3_res.meta.ndim == 2) idx * 8 else 0;
            for (0..8) |j| arr[j] = std.mem.readInt(u16, cb3_res.bytes[(row_off + j) * 2 ..][0..2], .little);
            cb3_arr_opt = arr;
        }
        var cb4_arr_opt: ?[16]u16 = null;
        if (cb4_opt) |cb4_res| {
            var arr: [16]u16 = undefined;
            const row_off = if (cb4_res.meta.ndim == 2) idx * 16 else 0;
            for (0..16) |j| arr[j] = std.mem.readInt(u16, cb4_res.bytes[(row_off + j) * 2 ..][0..2], .little);
            cb4_arr_opt = arr;
        }

        var rep = try hi2.repackHi2Slice(allocator, .{
            .r_total = r_part,
            .k_pad = k_pad,
            .codes = tmp_codes.items,
            .code_off = tmp_co.items,
            .row_scale = tmp_rs.items,
            .row_nbits = rnb_res.bytes[r0..r1],
            .col_scale = cs_slice,
            .cb2 = cb2_arr_opt,
            .cb3 = cb3_arr_opt,
            .cb4 = cb4_arr_opt,
            .row_id_offset = row_id_offset,
        });
        defer rep.deinit();

        recs[e] = writeRepackedRecordToBlob(blob, &cursor, &rep);
    }
    return blob;
}

pub fn fillExpertDescsFromBlob(
    blob_bytes: []const u8,
    base_va: u64,
    out_descs: []abi.Hix2Hi2ExpertDesc,
    max_tiles_dec_out: ?*u32,
    max_tiles_a8_out: ?*u32,
) !void {
    if (blob_bytes.len < @sizeOf(Hi2BlobHeader)) return error.InvalidBlob;
    const hdr: *const Hi2BlobHeader = @ptrCast(@alignCast(blob_bytes.ptr));
    if (!std.mem.eql(u8, &hdr.magic, &HI2_BLOB_MAGIC)) return error.InvalidBlobMagic;
    if (hdr.num_experts != out_descs.len) return error.LengthMismatch;
    const recs: [*]const Hi2BlobExpertRecord = @ptrCast(@alignCast(blob_bytes.ptr + @sizeOf(Hi2BlobHeader)));
    var max_t_dec: u32 = 1;
    var max_t_a8: u32 = 1;
    for (0..out_descs.len) |e| {
        const r = recs[e];
        const t_dec = ((r.c3 + 63) / 64) + ((r.c4 + 63) / 64) + ((r.c2 + 63) / 64);
        const t_a8 = ((r.c3 + 511) / 512) + ((r.c4 + 511) / 512) + ((r.c2 + 511) / 512);
        max_t_dec = @max(max_t_dec, t_dec);
        max_t_a8 = @max(max_t_a8, t_a8);
        out_descs[e] = .{
            .w_i3_va = if (r.w_i3_off != 0) base_va + r.w_i3_off else 0,
            .w_i4_va = if (r.w_i4_off != 0) base_va + r.w_i4_off else 0,
            .w_i2_va = if (r.w_i2_off != 0) base_va + r.w_i2_off else 0,
            .row_scale_va = base_va + r.row_scale_off,
            .row_id_va = base_va + r.row_id_off,
            .inv_col_scale_va = if (r.inv_col_scale_off != 0) base_va + r.inv_col_scale_off else 0,
            .cb2_va = base_va + r.cb2_off,
            .cb4_va = base_va + r.cb4_off,
            .w_i3_i8_va = if (r.w_i3_i8_off != 0) base_va + r.w_i3_i8_off else 0,
            .w_i4_i8_va = if (r.w_i4_i8_off != 0) base_va + r.w_i4_i8_off else 0,
            .w_i2_i8_va = if (r.w_i2_i8_off != 0) base_va + r.w_i2_i8_off else 0,
            .row_scale_i8_va = if (r.row_scale_i8_off != 0) base_va + r.row_scale_i8_off else 0,
            .cb3_pack = r.cb3_pack,
            .cb2_i8 = r.cb2_i8,
            .cb3_i8 = r.cb3_i8,
            .cb4_i8 = r.cb4_i8,
            .r_total = r.r_total,
            .c3 = r.c3,
            .c4 = r.c4,
            .c2 = r.c2,
            .k_pad = r.k_pad,
        };
    }
    if (max_tiles_dec_out) |p| p.* = @max(p.*, max_t_dec);
    if (max_tiles_a8_out) |p| p.* = @max(p.*, max_t_a8);
}

fn appendBlobAligned64(dst_blob: []u8, cur: *u64, bytes: []const u8) u64 {
    if (bytes.len == 0) return 0;
    const off = cur.*;
    @memcpy(dst_blob[@intCast(off)..][0..bytes.len], bytes);
    cur.* += alignUpU64(@intCast(bytes.len), 64);
    return off;
}

fn allocBlobAligned64(dst_blob: []u8, cur: *u64, byte_len: usize) ?u64 {
    if (byte_len == 0) return null;
    const off = cur.*;
    @memset(dst_blob[@intCast(off)..][0..byte_len], 0);
    cur.* += alignUpU64(@intCast(byte_len), 64);
    return off;
}

pub fn hi2BlobHasI8(blob_bytes: []const u8) bool {
    if (blob_bytes.len < @sizeOf(Hi2BlobHeader)) return false;
    const hdr: *const Hi2BlobHeader = @ptrCast(@alignCast(blob_bytes.ptr));
    if (!std.mem.eql(u8, &hdr.magic, &HI2_BLOB_MAGIC)) return false;
    const n_exp: usize = hdr.num_experts;
    if (blob_bytes.len < @sizeOf(Hi2BlobHeader) + n_exp * @sizeOf(Hi2BlobExpertRecord)) return false;
    const recs: [*]const Hi2BlobExpertRecord = @ptrCast(@alignCast(blob_bytes.ptr + @sizeOf(Hi2BlobHeader)));
    for (0..n_exp) |e| {
        const r = recs[e];
        if (r.w_i3_i8_off != 0 or r.w_i4_i8_off != 0 or r.w_i2_i8_off != 0) return true;
    }
    return false;
}

/// Strips legacy duplicate INT8-activation weight slabs (`w_i3_i8`, `w_i4_i8`, `w_i2_i8`)
/// from an older dual-copy `.hi2blob`, keeping the single K-first SoA weight copy AND
/// `row_scale_i8` used by both INT8 and FP16 prefill as well as FP16 decode.
pub fn stripI8FromHi2Blob(
    allocator: std.mem.Allocator,
    blob_bytes: []const u8,
) ![]align(64) u8 {
    if (blob_bytes.len < @sizeOf(Hi2BlobHeader)) return error.InvalidBlob;
    const hdr: *const Hi2BlobHeader = @ptrCast(@alignCast(blob_bytes.ptr));
    if (!std.mem.eql(u8, &hdr.magic, &HI2_BLOB_MAGIC)) return error.InvalidBlobMagic;
    const n_exp: usize = hdr.num_experts;
    const recs_bytes = n_exp * @sizeOf(Hi2BlobExpertRecord);
    if (blob_bytes.len < @sizeOf(Hi2BlobHeader) + recs_bytes) return error.InvalidBlob;
    const recs: [*]const Hi2BlobExpertRecord = @ptrCast(@alignCast(blob_bytes.ptr + @sizeOf(Hi2BlobHeader)));

    const hdr_total = alignUp(@sizeOf(Hi2BlobHeader) + recs_bytes, 128);
    var total_payload: u64 = 0;

    const ExpertKeep = struct {
        w3_b: usize,
        w4_b: usize,
        w2_b: usize,
        rs_b: usize,
        rsi8_b: usize,
        rid_b: usize,
        ics_b: usize,
        cb2_b: usize,
        cb4_b: usize,
    };
    var keeps = try allocator.alloc(ExpertKeep, n_exp);
    defer allocator.free(keeps);

    for (0..n_exp) |e| {
        const r = recs[e];
        if ((r.k_pad % abi.HIX2_TILE) != 0) return error.InvalidKAlignment;
        const c3_p: usize = (r.c3 + 3) & ~@as(usize, 3);
        const c4_p: usize = (r.c4 + 3) & ~@as(usize, 3);
        const c2_p: usize = (r.c2 + 3) & ~@as(usize, 3);
        const k_pad: usize = r.k_pad;
        const kp = ExpertKeep{
            .w3_b = if (r.w_i3_off != 0) (k_pad / 32) * 3 * c3_p * 4 else 0,
            .w4_b = if (r.w_i4_off != 0) (k_pad / 8) * c4_p * 4 else 0,
            .w2_b = if (r.w_i2_off != 0) (k_pad / 16) * c2_p * 4 else 0,
            .rs_b = @as(usize, r.r_total) * @sizeOf(u16),
            .rsi8_b = if (r.row_scale_i8_off != 0) @as(usize, r.r_total) * @sizeOf(f32) else 0,
            .rid_b = @as(usize, r.r_total) * @sizeOf(u16),
            .ics_b = if (r.inv_col_scale_off != 0 and r.has_inv_col_scale != 0) k_pad * @sizeOf(u16) else 0,
            .cb2_b = 4 * @sizeOf(u16),
            .cb4_b = 16 * @sizeOf(u16),
        };
        keeps[e] = kp;
        total_payload +=
            alignUpU64(@intCast(kp.w3_b), 64) +
            alignUpU64(@intCast(kp.w4_b), 64) +
            alignUpU64(@intCast(kp.w2_b), 64) +
            alignUpU64(@intCast(kp.rs_b), 64) +
            alignUpU64(@intCast(kp.rsi8_b), 64) +
            alignUpU64(@intCast(kp.rid_b), 64) +
            alignUpU64(@intCast(kp.ics_b), 64) +
            alignUpU64(@intCast(kp.cb2_b), 64) +
            alignUpU64(@intCast(kp.cb4_b), 64);
    }

    const out = try allocator.alignedAlloc(u8, .fromByteUnits(64), @intCast(hdr_total + total_payload));
    errdefer allocator.free(out);
    @memset(out, 0);

    const out_hdr: *Hi2BlobHeader = @ptrCast(out.ptr);
    out_hdr.* = .{ .num_experts = hdr.num_experts };
    const out_recs: [*]Hi2BlobExpertRecord = @ptrCast(@alignCast(out.ptr + @sizeOf(Hi2BlobHeader)));
    var cursor: u64 = hdr_total;

    const copySlice = struct {
        fn go(dst_blob: []u8, cur: *u64, src_blob: []const u8, off_u64: u64, byte_len: usize) !u64 {
            if (byte_len == 0 or off_u64 == 0) return 0;
            const off: usize = @intCast(off_u64);
            if (off + byte_len > src_blob.len) return error.InvalidBlob;
            return appendBlobAligned64(dst_blob, cur, src_blob[off..][0..byte_len]);
        }
    }.go;

    for (0..n_exp) |e| {
        const r = recs[e];
        const kp = keeps[e];
        out_recs[e] = .{
            .w_i3_off = try copySlice(out, &cursor, blob_bytes, r.w_i3_off, kp.w3_b),
            .w_i4_off = try copySlice(out, &cursor, blob_bytes, r.w_i4_off, kp.w4_b),
            .w_i2_off = try copySlice(out, &cursor, blob_bytes, r.w_i2_off, kp.w2_b),
            .row_scale_off = try copySlice(out, &cursor, blob_bytes, r.row_scale_off, kp.rs_b),
            .row_id_off = try copySlice(out, &cursor, blob_bytes, r.row_id_off, kp.rid_b),
            .inv_col_scale_off = try copySlice(out, &cursor, blob_bytes, r.inv_col_scale_off, kp.ics_b),
            .cb2_off = try copySlice(out, &cursor, blob_bytes, r.cb2_off, kp.cb2_b),
            .cb4_off = try copySlice(out, &cursor, blob_bytes, r.cb4_off, kp.cb4_b),
            .w_i3_i8_off = 0,
            .w_i4_i8_off = 0,
            .w_i2_i8_off = 0,
            .row_scale_i8_off = try copySlice(out, &cursor, blob_bytes, r.row_scale_i8_off, kp.rsi8_b),
            .cb3_pack = r.cb3_pack,
            .cb2_i8 = r.cb2_i8,
            .cb3_i8 = r.cb3_i8,
            .cb4_i8 = r.cb4_i8,
            .r_total = r.r_total,
            .c3 = r.c3,
            .c4 = r.c4,
            .c2 = r.c2,
            .k_pad = r.k_pad,
            .has_inv_col_scale = r.has_inv_col_scale,
        };
    }
    return out;
}

/// Slices a packed multi-expert `.hi2blob` along its output-row dimension (e.g. `w1`, `w3`, `w13`)
/// keeping rows where `src_row_lo <= orig_r < src_row_hi` and rebasing `row_id` to
/// `dst_row_base + (orig_r - src_row_lo)` directly in K-first layout without unpack/repack.
pub fn sliceRowShardedHi2Blob(
    allocator: std.mem.Allocator,
    blob_bytes: []const u8,
    src_row_lo: u16,
    src_row_hi: u16,
    dst_row_base: u16,
) ![]align(64) u8 {
    if (blob_bytes.len < @sizeOf(Hi2BlobHeader)) return error.InvalidBlob;
    const hdr: *const Hi2BlobHeader = @ptrCast(@alignCast(blob_bytes.ptr));
    if (!std.mem.eql(u8, &hdr.magic, &HI2_BLOB_MAGIC)) return error.InvalidBlobMagic;
    const num_experts: usize = @intCast(hdr.num_experts);
    const hdr_total = alignUp(@sizeOf(Hi2BlobHeader) + num_experts * @sizeOf(Hi2BlobExpertRecord), 128);
    if (blob_bytes.len < hdr_total) return error.InvalidBlob;
    const src_recs: [*]const Hi2BlobExpertRecord = @ptrCast(@alignCast(blob_bytes.ptr + @sizeOf(Hi2BlobHeader)));

    var total_bytes: u64 = hdr_total;
    for (0..num_experts) |e| {
        const sr = src_recs[e];
        const src_rid: [*]const u16 = @ptrCast(@alignCast(blob_bytes.ptr + @as(usize, @intCast(sr.row_id_off))));
        var dc3: u32 = 0;
        var dc4: u32 = 0;
        var dc2: u32 = 0;
        for (0..sr.c3) |j| {
            const rid = src_rid[j];
            if (rid >= src_row_lo and rid < src_row_hi) dc3 += 1;
        }
        for (0..sr.c4) |j| {
            const rid = src_rid[sr.c3 + j];
            if (rid >= src_row_lo and rid < src_row_hi) dc4 += 1;
        }
        for (0..sr.c2) |j| {
            const rid = src_rid[sr.c3 + sr.c4 + j];
            if (rid >= src_row_lo and rid < src_row_hi) dc2 += 1;
        }
        const dr: u32 = dc3 + dc4 + dc2;
        const c3_p: u64 = (dc3 + 3) & ~@as(u32, 3);
        const c4_p: u64 = (dc4 + 3) & ~@as(u32, 3);
        const c2_p: u64 = (dc2 + 3) & ~@as(u32, 3);
        const nw3: u64 = (sr.k_pad / 32) * 3;
        const nw4: u64 = sr.k_pad / 8;
        const nw2: u64 = sr.k_pad / 16;
        const w3_b = nw3 * c3_p * 4;
        const w4_b = nw4 * c4_p * 4;
        const w2_b = nw2 * c2_p * 4;
        const rs_b: u64 = @as(u64, dr) * 2;
        const rid_b: u64 = @as(u64, dr) * 2;
        const ics_b: u64 = if (sr.has_inv_col_scale != 0) @as(u64, sr.k_pad) * 2 else 0;
        const rsi8_b: u64 = if (sr.row_scale_i8_off != 0) @as(u64, dr) * 4 else 0;
        inline for (.{ w3_b, w4_b, w2_b, rs_b, rid_b, ics_b, @as(u64, 8), @as(u64, 32), rsi8_b }) |sz| {
            if (sz > 0) total_bytes += alignUpU64(sz, 64);
        }
    }
    total_bytes = alignUpU64(total_bytes, 128);

    const out = try allocator.alignedAlloc(u8, .fromByteUnits(64), @intCast(total_bytes));
    errdefer allocator.free(out);
    @memset(out, 0);

    const out_hdr: *Hi2BlobHeader = @ptrCast(out.ptr);
    out_hdr.* = .{ .magic = HI2_BLOB_MAGIC, .num_experts = hdr.num_experts, .pad0 = 0 };
    const dst_recs: [*]Hi2BlobExpertRecord = @ptrCast(@alignCast(out.ptr + @sizeOf(Hi2BlobHeader)));
    var cursor: u64 = hdr_total;

    var kept_c3 = std.ArrayList(u32).empty;
    defer kept_c3.deinit(allocator);
    var kept_c4 = std.ArrayList(u32).empty;
    defer kept_c4.deinit(allocator);
    var kept_c2 = std.ArrayList(u32).empty;
    defer kept_c2.deinit(allocator);

    for (0..num_experts) |e| {
        const sr = src_recs[e];
        const src_rid: [*]const u16 = @ptrCast(@alignCast(blob_bytes.ptr + @as(usize, @intCast(sr.row_id_off))));
        const src_rs: [*]const u16 = @ptrCast(@alignCast(blob_bytes.ptr + @as(usize, @intCast(sr.row_scale_off))));
        const src_rsi8: ?[*]const f32 = if (sr.row_scale_i8_off != 0)
            @ptrCast(@alignCast(blob_bytes.ptr + @as(usize, @intCast(sr.row_scale_i8_off))))
        else
            null;

        kept_c3.clearRetainingCapacity();
        kept_c4.clearRetainingCapacity();
        kept_c2.clearRetainingCapacity();
        for (0..sr.c3) |j| {
            const rid = src_rid[j];
            if (rid >= src_row_lo and rid < src_row_hi) try kept_c3.append(allocator, @intCast(j));
        }
        for (0..sr.c4) |j| {
            const rid = src_rid[sr.c3 + j];
            if (rid >= src_row_lo and rid < src_row_hi) try kept_c4.append(allocator, @intCast(j));
        }
        for (0..sr.c2) |j| {
            const rid = src_rid[sr.c3 + sr.c4 + j];
            if (rid >= src_row_lo and rid < src_row_hi) try kept_c2.append(allocator, @intCast(j));
        }

        const dc3: u32 = @intCast(kept_c3.items.len);
        const dc4: u32 = @intCast(kept_c4.items.len);
        const dc2: u32 = @intCast(kept_c2.items.len);
        const dr: u32 = dc3 + dc4 + dc2;
        const sc3_p: usize = @intCast((sr.c3 + 3) & ~@as(u32, 3));
        const sc4_p: usize = @intCast((sr.c4 + 3) & ~@as(u32, 3));
        const sc2_p: usize = @intCast((sr.c2 + 3) & ~@as(u32, 3));
        const dc3_p: usize = @intCast((dc3 + 3) & ~@as(u32, 3));
        const dc4_p: usize = @intCast((dc4 + 3) & ~@as(u32, 3));
        const dc2_p: usize = @intCast((dc2 + 3) & ~@as(u32, 3));
        const nw3: usize = @intCast((sr.k_pad / 32) * 3);
        const nw4: usize = @intCast(sr.k_pad / 8);
        const nw2: usize = @intCast(sr.k_pad / 16);

        const copyBucket = struct {
            fn copy(dst_blob: []u8, dst_off_opt: ?u64, src_bytes: []const u8, src_off: u64, nw: usize, sp: usize, dp: usize, kept: []const u32) void {
                const dst_off = dst_off_opt orelse return;
                if (src_off == 0) return;
                const s: [*]const u32 = @ptrCast(@alignCast(src_bytes.ptr + @as(usize, @intCast(src_off))));
                const d: [*]u32 = @ptrCast(@alignCast(dst_blob.ptr + @as(usize, @intCast(dst_off))));
                for (0..nw) |wi| {
                    const s_row = s + wi * sp;
                    const d_row = d + wi * dp;
                    for (kept, 0..) |src_col, dj| {
                        d_row[dj] = s_row[src_col];
                    }
                }
            }
        }.copy;

        const w3_off = allocBlobAligned64(out, &cursor, nw3 * dc3_p * 4) orelse 0;
        copyBucket(out, if (w3_off != 0) w3_off else null, blob_bytes, sr.w_i3_off, nw3, sc3_p, dc3_p, kept_c3.items);
        const w4_off = allocBlobAligned64(out, &cursor, nw4 * dc4_p * 4) orelse 0;
        copyBucket(out, if (w4_off != 0) w4_off else null, blob_bytes, sr.w_i4_off, nw4, sc4_p, dc4_p, kept_c4.items);
        const w2_off = allocBlobAligned64(out, &cursor, nw2 * dc2_p * 4) orelse 0;
        copyBucket(out, if (w2_off != 0) w2_off else null, blob_bytes, sr.w_i2_off, nw2, sc2_p, dc2_p, kept_c2.items);

        const rs_off = allocBlobAligned64(out, &cursor, @as(usize, dr) * 2) orelse 0;
        const rid_off = allocBlobAligned64(out, &cursor, @as(usize, dr) * 2) orelse 0;
        const ics_off = if (sr.has_inv_col_scale != 0 and sr.inv_col_scale_off != 0)
            appendBlobAligned64(out, &cursor, blob_bytes[@intCast(sr.inv_col_scale_off)..][0 .. @as(usize, sr.k_pad) * 2])
        else
            0;
        const cb2_off = appendBlobAligned64(out, &cursor, blob_bytes[@intCast(sr.cb2_off)..][0..8]);
        const cb4_off = appendBlobAligned64(out, &cursor, blob_bytes[@intCast(sr.cb4_off)..][0..32]);
        const rsi8_off = if (sr.row_scale_i8_off != 0) (allocBlobAligned64(out, &cursor, @as(usize, dr) * 4) orelse 0) else 0;

        if (dr > 0) {
            const d_rs: [*]u16 = @ptrCast(@alignCast(out.ptr + @as(usize, @intCast(rs_off))));
            const d_rid: [*]u16 = @ptrCast(@alignCast(out.ptr + @as(usize, @intCast(rid_off))));
            const d_rsi8: ?[*]f32 = if (rsi8_off != 0) @ptrCast(@alignCast(out.ptr + @as(usize, @intCast(rsi8_off)))) else null;
            var pos: usize = 0;
            for (kept_c3.items) |j| {
                d_rs[pos] = src_rs[j];
                d_rid[pos] = dst_row_base + (src_rid[j] - src_row_lo);
                if (d_rsi8) |dr8| if (src_rsi8) |sr8| {
                    dr8[pos] = sr8[j];
                };
                pos += 1;
            }
            for (kept_c4.items) |j| {
                const idx = @as(usize, sr.c3) + j;
                d_rs[pos] = src_rs[idx];
                d_rid[pos] = dst_row_base + (src_rid[idx] - src_row_lo);
                if (d_rsi8) |dr8| if (src_rsi8) |sr8| {
                    dr8[pos] = sr8[idx];
                };
                pos += 1;
            }
            for (kept_c2.items) |j| {
                const idx = @as(usize, sr.c3) + sr.c4 + j;
                d_rs[pos] = src_rs[idx];
                d_rid[pos] = dst_row_base + (src_rid[idx] - src_row_lo);
                if (d_rsi8) |dr8| if (src_rsi8) |sr8| {
                    dr8[pos] = sr8[idx];
                };
                pos += 1;
            }
        }

        dst_recs[e] = .{
            .w_i3_off = w3_off,
            .w_i4_off = w4_off,
            .w_i2_off = w2_off,
            .row_scale_off = rs_off,
            .row_id_off = rid_off,
            .inv_col_scale_off = ics_off,
            .cb2_off = cb2_off,
            .cb4_off = cb4_off,
            .w_i3_i8_off = 0,
            .w_i4_i8_off = 0,
            .w_i2_i8_off = 0,
            .row_scale_i8_off = rsi8_off,
            .cb3_pack = sr.cb3_pack,
            .cb2_i8 = sr.cb2_i8,
            .cb3_i8 = sr.cb3_i8,
            .cb4_i8 = sr.cb4_i8,
            .r_total = dr,
            .c3 = dc3,
            .c4 = dc4,
            .c2 = dc2,
            .k_pad = sr.k_pad,
            .has_inv_col_scale = sr.has_inv_col_scale,
        };
    }
    return out;
}

/// Slices a K-sharded `.hi2blob` (e.g. `w2` / `down_proj`) using `computeTpSliceParams`,
/// copying contiguous K-word bands `[tile_lo .. tile_lo + k_pad)` in K-first layout without unpack/repack.
pub fn sliceKShardedHi2Blob(
    allocator: std.mem.Allocator,
    blob_bytes: []const u8,
    k_global: u32,
    tp_world: u32,
    tp_rank: u32,
) ![]align(64) u8 {
    if (blob_bytes.len < @sizeOf(Hi2BlobHeader)) return error.InvalidBlob;
    const hdr: *const Hi2BlobHeader = @ptrCast(@alignCast(blob_bytes.ptr));
    if (!std.mem.eql(u8, &hdr.magic, &HI2_BLOB_MAGIC)) return error.InvalidBlobMagic;
    const tp = try hi2.computeTpSliceParams(k_global, tp_world, tp_rank);
    const num_experts: usize = @intCast(hdr.num_experts);
    const hdr_total = alignUp(@sizeOf(Hi2BlobHeader) + num_experts * @sizeOf(Hi2BlobExpertRecord), 128);
    if (blob_bytes.len < hdr_total) return error.InvalidBlob;
    const src_recs: [*]const Hi2BlobExpertRecord = @ptrCast(@alignCast(blob_bytes.ptr + @sizeOf(Hi2BlobHeader)));

    const nw3_new: u64 = (tp.k_pad / 32) * 3;
    const nw4_new: u64 = tp.k_pad / 8;
    const nw2_new: u64 = tp.k_pad / 16;

    var total_bytes: u64 = hdr_total;
    for (0..num_experts) |e| {
        const sr = src_recs[e];
        if (sr.k_pad < tp.tile_hi) return error.InvalidBlob;
        const c3_p: u64 = (sr.c3 + 3) & ~@as(u32, 3);
        const c4_p: u64 = (sr.c4 + 3) & ~@as(u32, 3);
        const c2_p: u64 = (sr.c2 + 3) & ~@as(u32, 3);
        const w3_b = nw3_new * c3_p * 4;
        const w4_b = nw4_new * c4_p * 4;
        const w2_b = nw2_new * c2_p * 4;
        const rs_b: u64 = @as(u64, sr.r_total) * 2;
        const rid_b: u64 = @as(u64, sr.r_total) * 2;
        const ics_b: u64 = if (sr.has_inv_col_scale != 0) @as(u64, tp.k_pad) * 2 else 0;
        const rsi8_b: u64 = if (sr.row_scale_i8_off != 0) @as(u64, sr.r_total) * 4 else 0;
        inline for (.{ w3_b, w4_b, w2_b, rs_b, rid_b, ics_b, @as(u64, 8), @as(u64, 32), rsi8_b }) |sz| {
            if (sz > 0) total_bytes += alignUpU64(sz, 64);
        }
    }
    total_bytes = alignUpU64(total_bytes, 128);

    const out = try allocator.alignedAlloc(u8, .fromByteUnits(64), @intCast(total_bytes));
    errdefer allocator.free(out);
    @memset(out, 0);

    const out_hdr: *Hi2BlobHeader = @ptrCast(out.ptr);
    out_hdr.* = .{ .magic = HI2_BLOB_MAGIC, .num_experts = hdr.num_experts, .pad0 = 0 };
    const dst_recs: [*]Hi2BlobExpertRecord = @ptrCast(@alignCast(out.ptr + @sizeOf(Hi2BlobHeader)));
    var cursor: u64 = hdr_total;

    const wi3_lo: usize = @intCast((tp.tile_lo / 32) * 3);
    const wi4_lo: usize = @intCast(tp.tile_lo / 8);
    const wi2_lo: usize = @intCast(tp.tile_lo / 16);

    for (0..num_experts) |e| {
        const sr = src_recs[e];
        const c3_p: usize = @intCast((sr.c3 + 3) & ~@as(u32, 3));
        const c4_p: usize = @intCast((sr.c4 + 3) & ~@as(u32, 3));
        const c2_p: usize = @intCast((sr.c2 + 3) & ~@as(u32, 3));

        const sliceBand = struct {
            fn cp(dst_blob: []u8, cur: *u64, src_bytes: []const u8, src_off: u64, wi_lo: usize, nw_new: usize, c_p: usize) u64 {
                const nbytes = nw_new * c_p * 4;
                if (nbytes == 0 or src_off == 0) return 0;
                const byte_off: usize = @intCast(src_off + wi_lo * c_p * 4);
                return appendBlobAligned64(dst_blob, cur, src_bytes[byte_off..][0..nbytes]);
            }
        }.cp;

        const w3_off = sliceBand(out, &cursor, blob_bytes, sr.w_i3_off, wi3_lo, @intCast(nw3_new), c3_p);
        const w4_off = sliceBand(out, &cursor, blob_bytes, sr.w_i4_off, wi4_lo, @intCast(nw4_new), c4_p);
        const w2_off = sliceBand(out, &cursor, blob_bytes, sr.w_i2_off, wi2_lo, @intCast(nw2_new), c2_p);
        const rs_off = appendBlobAligned64(out, &cursor, blob_bytes[@intCast(sr.row_scale_off)..][0 .. @as(usize, sr.r_total) * 2]);
        const rid_off = appendBlobAligned64(out, &cursor, blob_bytes[@intCast(sr.row_id_off)..][0 .. @as(usize, sr.r_total) * 2]);
        const ics_off = if (sr.has_inv_col_scale != 0 and sr.inv_col_scale_off != 0)
            appendBlobAligned64(out, &cursor, blob_bytes[@intCast(sr.inv_col_scale_off + @as(u64, tp.tile_lo) * 2)..][0 .. @as(usize, tp.k_pad) * 2])
        else
            0;
        const cb2_off = appendBlobAligned64(out, &cursor, blob_bytes[@intCast(sr.cb2_off)..][0..8]);
        const cb4_off = appendBlobAligned64(out, &cursor, blob_bytes[@intCast(sr.cb4_off)..][0..32]);
        const rsi8_off = if (sr.row_scale_i8_off != 0)
            appendBlobAligned64(out, &cursor, blob_bytes[@intCast(sr.row_scale_i8_off)..][0 .. @as(usize, sr.r_total) * 4])
        else
            0;

        dst_recs[e] = .{
            .w_i3_off = w3_off,
            .w_i4_off = w4_off,
            .w_i2_off = w2_off,
            .row_scale_off = rs_off,
            .row_id_off = rid_off,
            .inv_col_scale_off = ics_off,
            .cb2_off = cb2_off,
            .cb4_off = cb4_off,
            .w_i3_i8_off = 0,
            .w_i4_i8_off = 0,
            .w_i2_i8_off = 0,
            .row_scale_i8_off = rsi8_off,
            .cb3_pack = sr.cb3_pack,
            .cb2_i8 = sr.cb2_i8,
            .cb3_i8 = sr.cb3_i8,
            .cb4_i8 = sr.cb4_i8,
            .r_total = sr.r_total,
            .c3 = sr.c3,
            .c4 = sr.c4,
            .c2 = sr.c2,
            .k_pad = tp.k_pad,
            .has_inv_col_scale = sr.has_inv_col_scale,
        };
    }
    return out;
}

fn tensorBytesConverted(
    allocator: std.mem.Allocator,
    res: SafetensorsDir.LookupResult,
    want_dtype: st.DType,
) ![]align(64) u8 {
    if (res.meta.dtype == want_dtype) {
        const out = try allocator.alignedAlloc(u8, .fromByteUnits(64), res.bytes.len);
        @memcpy(out, res.bytes);
        return out;
    }
    if (res.meta.dtype == .bf16 and want_dtype == .f16) {
        const n = res.meta.numel();
        const out = try allocator.alignedAlloc(u8, .fromByteUnits(64), n * 2);
        for (0..n) |i| {
            const b = std.mem.readInt(u16, res.bytes[i * 2 ..][0..2], .little);
            std.mem.writeInt(u16, out[i * 2 ..][0..2], bf16BitsToF16Bits(b), .little);
        }
        return out;
    }
    if (res.meta.dtype == .bf16 and want_dtype == .f32) {
        const n = res.meta.numel();
        const out = try allocator.alignedAlloc(u8, .fromByteUnits(64), n * 4);
        for (0..n) |i| {
            const b = std.mem.readInt(u16, res.bytes[i * 2 ..][0..2], .little);
            const f: f32 = bf16BitsToF32(b);
            std.mem.writeInt(u32, out[i * 4 ..][0..4], @bitCast(f), .little);
        }
        return out;
    }
    return error.UnsupportedDTypeConversion;
}

fn getTensorReq(dir: *SafetensorsDir, name: []const u8) !SafetensorsDir.LookupResult {
    return (try dir.getTensor(name)) orelse {
        std.debug.print("Missing required tensor in safetensors: {s}\n", .{name});
        return error.MissingTensor;
    };
}

/// Streams a complete Inkling-2-Mini HI2 v4.1 checkpoint (LLM + 24x128 split gate/up+down HI2 blobs + 23L ViT + 3L DSpark)
/// into an aligned SHA256-verified `.hix2pack` file using `< 400 MiB` peak host RAM.
pub const DEFAULT_DRAFT_VOCAB_SIZE: usize = 32_768;

fn loadTensorAsF16U16(allocator: std.mem.Allocator, dir: *SafetensorsDir, name: []const u8) ![]u16 {
    const res = (try dir.getTensor(name)) orelse return error.MissingRequiredTensor;
    return switch (res.meta.dtype) {
        .f16 => blk: {
            if (res.bytes.len % 2 != 0) return error.InvalidTensorSize;
            const out = try allocator.alloc(u16, res.bytes.len / 2);
            @memcpy(std.mem.sliceAsBytes(out), res.bytes);
            break :blk out;
        },
        .bf16 => try bf16BytesToF16(allocator, res.bytes),
        else => error.UnsupportedDType,
    };
}

/// Ranks `0..min(vocab_size, rows)` tokens by row L2 norm of `mtp.w1` (`markov_w1`)
/// and returns up to `max_hot` unique token IDs sorted ascending.
pub fn computeHotVocabIdsFromMarkovW1(
    allocator: std.mem.Allocator,
    w1_f16: []const u16,
    cols: usize,
    vocab_size: u32,
    max_hot: usize,
) ![]u32 {
    if (cols == 0 or max_hot == 0) return error.InvalidArgument;
    const total_rows = w1_f16.len / cols;
    const n_rows = @min(total_rows, @as(usize, vocab_size));
    if (n_rows == 0) return error.InvalidArgument;
    const keep_n = @min(n_rows, max_hot);

    const ScoreIdx = struct {
        score: f64,
        tok: u32,
    };
    const scores = try allocator.alloc(ScoreIdx, n_rows);
    defer allocator.free(scores);

    for (0..n_rows) |r| {
        const row = w1_f16[r * cols ..][0..cols];
        var sum_sq: f64 = 0.0;
        for (row) |bits| {
            const fv: f32 = @floatCast(@as(f16, @bitCast(bits)));
            const fd: f64 = @floatCast(fv);
            sum_sq += fd * fd;
        }
        scores[r] = .{ .score = sum_sq, .tok = @intCast(r) };
    }

    std.mem.sort(ScoreIdx, scores, {}, struct {
        fn lessThan(_: void, a: ScoreIdx, b: ScoreIdx) bool {
            if (a.score != b.score) return a.score > b.score;
            return a.tok < b.tok;
        }
    }.lessThan);

    const out = try allocator.alloc(u32, keep_n);
    errdefer allocator.free(out);
    for (0..keep_n) |i| {
        out[i] = scores[i].tok;
    }
    std.mem.sort(u32, out, {}, std.sort.asc(u32));
    return out;
}

/// Locks `{out_pack_path}.lock`, packs into `{out_pack_path}.tmp.{pid}`, and
/// atomically renames onto `out_pack_path` so concurrent launches never see half-written packs.
pub fn packInkling2CheckpointAtomic(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    out_pack_path: []const u8,
    out: anytype,
) !Hix2PackHeader {
    const lock_path_z = try std.fmt.allocPrintSentinel(allocator, "{s}.lock", .{out_pack_path}, 0);
    defer allocator.free(lock_path_z);

    const lock_rc = linux.open(lock_path_z.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .CLOEXEC = true }, 0o644);
    if (linux.errno(lock_rc) != .SUCCESS) return error.OpenFailed;
    const lock_fd: linux.fd_t = @intCast(lock_rc);
    defer _ = linux.close(lock_fd);

    const LOCK_EX: usize = 2;
    const LOCK_UN: usize = 8;
    while (true) {
        const frc = linux.syscall2(.flock, @as(usize, @bitCast(@as(isize, lock_fd))), LOCK_EX);
        const ferr = linux.errno(frc);
        if (ferr == .SUCCESS) break;
        if (ferr == .INTR) continue;
        return error.LockFailed;
    }
    defer _ = linux.syscall2(.flock, @as(usize, @bitCast(@as(isize, lock_fd))), LOCK_UN);

    if (Hix2PackStream.open(allocator, out_pack_path, false, false)) |existing_const| {
        var existing = existing_const;
        const hdr = existing.header;
        existing.deinit();
        return hdr;
    } else |_| {}

    const pid = linux.getpid();
    const tmp_path_z = try std.fmt.allocPrintSentinel(allocator, "{s}.tmp.{d}", .{ out_pack_path, pid }, 0);
    defer allocator.free(tmp_path_z);
    errdefer _ = linux.unlink(tmp_path_z.ptr);

    const out_path_z = try allocator.allocSentinel(u8, out_pack_path.len, 0);
    defer allocator.free(out_path_z);
    @memcpy(out_path_z, out_pack_path);

    const hdr = try packInkling2Checkpoint(allocator, model_dir, tmp_path_z, out);
    const rrc = linux.rename(tmp_path_z.ptr, out_path_z.ptr);
    if (linux.errno(rrc) != .SUCCESS) return error.RenameFailed;
    return hdr;
}

/// Reads `meta.config_json` (and optional `meta.generation_config_json`) embedded inside `.hix2pack`.
pub fn loadModelConfigFromPack(allocator: std.mem.Allocator, pack: *const Hix2PackStream) !?model_config.ModelConfig {
    const cfg_bytes = (try pack.readEntryOptAlloc(allocator, "meta.config_json")) orelse return null;
    defer allocator.free(cfg_bytes);
    var mc = try model_config.parseConfigJson(allocator, cfg_bytes);
    if (try pack.readEntryOptAlloc(allocator, "meta.generation_config_json")) |gen_bytes| {
        defer allocator.free(gen_bytes);
        mc.applyGenerationConfigJson(allocator, gen_bytes);
    }
    return mc;
}

pub fn packInkling2Checkpoint(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    out_pack_path: []const u8,
    out: anytype,
) !Hix2PackHeader {
    const cfg_json_path = try std.fmt.allocPrint(allocator, "{s}/config.json", .{model_dir});
    defer allocator.free(cfg_json_path);
    const cfg_json_bytes = try model_config.readSmallFilePosix(allocator, cfg_json_path, 4 * 1024 * 1024);
    defer if (cfg_json_bytes) |b| allocator.free(b);

    const gen_json_path = try std.fmt.allocPrint(allocator, "{s}/generation_config.json", .{model_dir});
    defer allocator.free(gen_json_path);
    const gen_json_bytes = try model_config.readSmallFilePosix(allocator, gen_json_path, 1024 * 1024);
    defer if (gen_json_bytes) |b| allocator.free(b);

    var mc: model_config.ModelConfig = if (cfg_json_bytes) |b| try model_config.parseConfigJson(allocator, b) else .{};
    if (gen_json_bytes) |gb| mc.applyGenerationConfigJson(allocator, gb);
    try mc.validateKernelSupport();

    var dir = try SafetensorsDir.open(allocator, model_dir);
    defer dir.deinit();

    const H: usize = @intCast(mc.hidden_size);
    const nh: usize = @intCast(mc.num_attention_heads);
    const nkv: usize = @intCast(mc.num_key_value_heads);
    const D: usize = @intCast(mc.head_dim);
    const d_rel: usize = @intCast(mc.d_rel);
    const rel_extent: usize = @intCast(mc.rel_extent);
    const q_ch: usize = nh * D;
    const kv_ch: usize = nkv * D;
    const inter: usize = @intCast(mc.intermediate_size);
    const n_exp: usize = @intCast(mc.n_routed_experts);
    const gate_rank: usize = @intCast(mc.loop_gate_rank);
    const num_layers: usize = @intCast(mc.num_hidden_layers);
    const msg_span: usize = @intCast(mc.loop_end - mc.loop_start);
    const sconv_k: usize = @intCast(mc.sconv_kernel_size);
    const padded_vocab: usize = @intCast(mc.padded_vocab_size);
    const vocab_size: usize = @intCast(mc.vocab_size);

    const PlanSpec = struct {
        name: []u8,
        dtype: st.DType,
        shape: [4]usize,
        ndim: u8,
        byte_len: u64,
    };
    var specs = std.ArrayList(PlanSpec).empty;
    defer {
        for (specs.items) |sp| allocator.free(sp.name);
        specs.deinit(allocator);
    }

    const addPlan = struct {
        fn push(al: std.mem.Allocator, list: *std.ArrayList(PlanSpec), name: []const u8, dt: st.DType, shp: []const usize) !void {
            var el: u64 = 1;
            var s_arr: [4]usize = .{ 0, 0, 0, 0 };
            for (shp, 0..) |d, i| {
                el *= @intCast(d);
                s_arr[i] = d;
            }
            const eb: u64 = switch (dt) {
                .f16 => 2,
                .f32 => 4,
                .u8 => 1,
                .u32 => 4,
                else => return error.UnsupportedDType,
            };
            try list.append(al, .{
                .name = try al.dupe(u8, name),
                .dtype = dt,
                .shape = s_arr,
                .ndim = @intCast(shp.len),
                .byte_len = el * eb,
            });
        }
    }.push;

    // 1. LLM globals
    try addPlan(allocator, &specs, "embed_tokens.weight", .f16, &.{ padded_vocab, H });
    try addPlan(allocator, &specs, "embed_norm.weight", .f32, &.{H});
    try addPlan(allocator, &specs, "norm.weight", .f32, &.{H});
    try addPlan(allocator, &specs, "final_ar_q", .f32, &.{H});
    try addPlan(allocator, &specs, "msg_queries", .f32, &.{ msg_span, 4, H });
    try addPlan(allocator, &specs, "lm_head.weight", .f16, &.{ vocab_size, H });

    var nbuf: [256]u8 = undefined;
    var kbuf: [256]u8 = undefined;
    for (0..num_layers) |l| {
        const is_sliding = mc.isSlidingLayer(@intCast(l));
        const g_ar: usize = if (is_sliding) 1 else 3;
        const is_loop = mc.isLoopLayer(@intCast(l));

        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.attn_ar_q", .{l}), .f32, &.{ g_ar, H });
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.mlp_ar_q", .{l}), .f32, &.{H});
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.attn_norm_w", .{l}), .f32, &.{ g_ar, H });
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.post_attn_norm_w", .{l}), .f32, &.{H});
        if (is_loop) {
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.qkv_msg_wd", .{l}), .f16, &.{ 3, gate_rank, 2 * H });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.qkv_msg_wf", .{l}), .f32, &.{ 3, H, gate_rank });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.qkv_msg_wg", .{l}), .f32, &.{ 3, H, gate_rank });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.mlp_msg_wd", .{l}), .f16, &.{ gate_rank, 2 * H });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.mlp_msg_wf", .{l}), .f32, &.{ H, gate_rank });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.mlp_msg_wg", .{l}), .f32, &.{ H, gate_rank });
        }
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.w_q", .{l}), .f16, &.{ q_ch, H });
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.w_k", .{l}), .f16, &.{ kv_ch, H });
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.w_v", .{l}), .f16, &.{ kv_ch, H });
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.w_gate", .{l}), .f16, &.{ q_ch, H });
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.w_rel", .{l}), .f16, &.{ nh * d_rel, H });
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.w_sink", .{l}), .f16, &.{ nh, H });
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.w_o", .{l}), .f16, &.{ H, q_ch });
        if (!is_sliding) {
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.w_dyn_k", .{l}), .f16, &.{ nkv * 4, H });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.w_dyn_v", .{l}), .f16, &.{ nkv * 4, H });
        }
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.q_scale", .{l}), .f32, &.{q_ch});
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.rel_scale", .{l}), .f32, &.{nh * d_rel});
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.rel_proj_t", .{l}), .f16, &.{ rel_extent, d_rel });
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.k_conv_w", .{l}), .f32, &.{sconv_k * kv_ch});
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.v_conv_w", .{l}), .f32, &.{sconv_k * kv_ch});
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.post_attn_conv_w", .{l}), .f32, &.{sconv_k * H});
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.post_mlp_conv_w", .{l}), .f32, &.{sconv_k * H});
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.w_router", .{l}), .f32, &.{ n_exp, H });
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.router_bias", .{l}), .f32, &.{n_exp});

        const gu_pref = try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.experts.gate_up", .{l});
        const w1_b = try measureStackedHi2BlobBytes(&dir, gu_pref, mc.n_routed_experts, 2, 0, mc.hidden_size);
        const w3_b = try measureStackedHi2BlobBytes(&dir, gu_pref, mc.n_routed_experts, 2, 1, mc.hidden_size);
        const dn_pref = try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.experts.down", .{l});
        const w2_b = try measureStackedHi2BlobBytes(&dir, dn_pref, mc.n_routed_experts, 1, 0, mc.intermediate_size);

        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.w1.hi2blob", .{l}), .u8, &.{@intCast(w1_b)});
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.w3.hi2blob", .{l}), .u8, &.{@intCast(w3_b)});
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.w2.hi2blob", .{l}), .u8, &.{@intCast(w2_b)});
    }

    // 2. ViT encoder plan
    const vd: usize = @intCast(mc.vis_hidden_size);
    const vm: usize = @intCast(mc.vis_projection_hidden_dim);
    const vis_layers: usize = @intCast(mc.vis_num_hidden_layers);
    const vis_pos_len: usize = @as(usize, mc.vis_posemb_grid_size) * @as(usize, mc.vis_posemb_grid_size);
    const vis_merge_sq: usize = @as(usize, mc.vis_adapter_merge_size) * @as(usize, mc.vis_adapter_merge_size);
    const vis_patch_raw: usize = 3 * @as(usize, mc.vis_native_patch_size) * @as(usize, mc.vis_native_patch_size);
    const vis_patch_cols: usize = ((vis_patch_raw + 63) / 64) * 64;
    const has_vis = (try dir.getTensor("model.visual.backbone.embeddings.patch_embedding.weight")) != null;
    if (has_vis) {
        try addPlan(allocator, &specs, "vis.patch_w", .f16, &.{ vd, vis_patch_cols });
        try addPlan(allocator, &specs, "vis.pos_emb", .f32, &.{ vis_pos_len, vd });
        try addPlan(allocator, &specs, "vis.cls", .f32, &.{vd});
        try addPlan(allocator, &specs, "vis.ln_pre_w", .f32, &.{vd});
        try addPlan(allocator, &specs, "vis.ln_pre_b", .f32, &.{vd});
        try addPlan(allocator, &specs, "vis.proj_in_w", .f16, &.{ vm, vis_merge_sq * vd });
        try addPlan(allocator, &specs, "vis.proj_out_w", .f16, &.{ H, vm });
        for (0..vis_layers) |vl| {
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.ln1_w", .{vl}), .f32, &.{vd});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.ln1_b", .{vl}), .f32, &.{vd});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.qkv_w", .{vl}), .f16, &.{ 3 * vd, vd });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.qkv_b", .{vl}), .f32, &.{3 * vd});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.o_w", .{vl}), .f16, &.{ vd, vd });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.o_b", .{vl}), .f32, &.{vd});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.ls1_gamma", .{vl}), .f32, &.{vd});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.ln2_w", .{vl}), .f32, &.{vd});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.ln2_b", .{vl}), .f32, &.{vd});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.fc_w", .{vl}), .f16, &.{ vm, vd });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.fc_b", .{vl}), .f32, &.{vm});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.proj_w", .{vl}), .f16, &.{ vd, vm });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.proj_b", .{vl}), .f32, &.{vd});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.ls2_gamma", .{vl}), .f32, &.{vd});
        }
    }

    // 3. DSpark plan
    const mr: usize = @intCast(mc.mtp_markov_rank);
    const mi: usize = @intCast(mc.mtp_intermediate_size);
    const mtp_layers: usize = @intCast(mc.mtp_num_hidden_layers);
    const mtp_d: usize = @intCast(mc.mtp_head_dim);
    const mtp_q_ch: usize = @as(usize, mc.mtp_num_attention_heads) * mtp_d;
    const mtp_kv_ch: usize = @as(usize, mc.mtp_num_key_value_heads) * mtp_d;
    const mtp_h: usize = @intCast(mc.mtp_hidden_size);
    const has_mtp = (dir.mtp_file != null);
    if (has_mtp) {
        try addPlan(allocator, &specs, "mtp.fuse_weight", .f32, &.{ 4, 4 });
        try addPlan(allocator, &specs, "mtp.dflare_backbone_w", .f16, &.{ mtp_layers, mtp_h });
        try addPlan(allocator, &specs, "mtp.dflare_markov_w", .f16, &.{mtp_h});
        try addPlan(allocator, &specs, "mtp.mask_embed", .f16, &.{mtp_h});
        try addPlan(allocator, &specs, "mtp.norm_w", .f16, &.{mtp_h});
        try addPlan(allocator, &specs, "mtp.w1", .f16, &.{ padded_vocab, mr });
        const draft_k: usize = @min(vocab_size, DEFAULT_DRAFT_VOCAB_SIZE);
        try addPlan(allocator, &specs, "mtp.draft_vocab_ids", .u32, &.{draft_k});
        try addPlan(allocator, &specs, "mtp.rnn_wt", .f16, &.{ 2 * mr, 3 * mr });
        try addPlan(allocator, &specs, "mtp.rnn_wh", .f16, &.{ 3 * mr, mtp_h });
        try addPlan(allocator, &specs, "mtp.rnn_wf", .f16, &.{ 3 * mr, mtp_h });
        try addPlan(allocator, &specs, "mtp.rnn_bias", .f32, &.{3 * mr});
        try addPlan(allocator, &specs, "mtp.hidden_out_w", .f16, &.{ mtp_h, mr });
        try addPlan(allocator, &specs, "mtp.hidden_out_b", .f32, &.{mtp_h});
        for (0..mtp_layers) |dl| {
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "mtp.L{d}.input_ln_w", .{dl}), .f16, &.{mtp_h});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "mtp.L{d}.post_ln_w", .{dl}), .f16, &.{mtp_h});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "mtp.L{d}.qkv_w", .{dl}), .f16, &.{ mtp_q_ch + 2 * mtp_kv_ch, mtp_h });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "mtp.L{d}.kvctx_w", .{dl}), .f16, &.{ 2 * mtp_kv_ch, mtp_h });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "mtp.L{d}.o_w", .{dl}), .f16, &.{ mtp_h, mtp_q_ch });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "mtp.L{d}.q_norm_w", .{dl}), .f16, &.{mtp_d});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "mtp.L{d}.k_norm_w", .{dl}), .f16, &.{mtp_d});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "mtp.L{d}.kctx_norm_w", .{dl}), .f16, &.{mtp_d});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "mtp.L{d}.gate_up_w", .{dl}), .f16, &.{ 2 * mi, mtp_h });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "mtp.L{d}.down_w", .{dl}), .f16, &.{ mtp_h, mi });
        }
    }

    if (cfg_json_bytes) |b| try addPlan(allocator, &specs, "meta.config_json", .u8, &.{b.len});
    if (gen_json_bytes) |gb| try addPlan(allocator, &specs, "meta.generation_config_json", .u8, &.{gb.len});

    // Build PackPlanItem slice with exact byte lengths for PackStreamWriter.begin.
    var plan_items = try allocator.alloc(PackPlanItem, specs.items.len);
    defer allocator.free(plan_items);
    for (specs.items, 0..) |*sp, i| {
        plan_items[i] = .{
            .name = sp.name,
            .dtype = sp.dtype,
            .shape = sp.shape[0..sp.ndim],
            .byte_len = sp.byte_len,
        };
    }

    const meta = ModelMeta{
        .tp_world = 1,
        .tp_rank = 0,
        .hidden_size = @intCast(H),
        .num_layers = @intCast(num_layers),
        .vocab_size = @intCast(vocab_size),
        .n_experts = @intCast(n_exp),
        .intermediate_size = @intCast(inter),
        .flags = (@as(u32, if (has_vis) 1 else 0)) | (@as(u32, if (has_mtp) 2 else 0)) | 4 | PACK_FLAG_SINGLE_COPY_MOE, // bit2=split_w13, bit3=single_copy_moe
    };

    var sw = try PackStreamWriter.begin(allocator, out_pack_path, meta, plan_items);
    defer sw.deinit();

    const writeConv = struct {
        fn go(al: std.mem.Allocator, writer: *PackStreamWriter, sd: *SafetensorsDir, src_k: []const u8, dst_k: []const u8, dt: st.DType) !void {
            const b = try tensorBytesConverted(al, try getTensorReq(sd, src_k), dt);
            defer al.free(b);
            try writer.writeNextEntry(dst_k, b);
        }
    }.go;

    const writeStacked = struct {
        fn go(al: std.mem.Allocator, writer: *PackStreamWriter, sd: *SafetensorsDir, src_keys: []const []const u8, dst_k: []const u8, dt: st.DType) !void {
            var chunks = try al.alloc([]align(64) u8, src_keys.len);
            var inited: usize = 0;
            defer {
                for (0..inited) |i| al.free(chunks[i]);
                al.free(chunks);
            }
            var tot: usize = 0;
            for (src_keys, 0..) |sk, i| {
                chunks[i] = try tensorBytesConverted(al, try getTensorReq(sd, sk), dt);
                inited = i + 1;
                tot += chunks[i].len;
            }
            const joined = try al.alloc(u8, tot);
            defer al.free(joined);
            var off: usize = 0;
            for (chunks) |c| {
                @memcpy(joined[off..][0..c.len], c);
                off += c.len;
            }
            try writer.writeNextEntry(dst_k, joined);
        }
    }.go;

    try out.print("[pack] writing {d} entries to {s}...\n", .{ specs.items.len, out_pack_path });
    try out.flush();

    try writeConv(allocator, &sw, &dir, "model.language_model.embed_tokens.weight", "embed_tokens.weight", .f16);
    try writeConv(allocator, &sw, &dir, "model.language_model.embed_tokens.embed_norm.weight", "embed_norm.weight", .f32);
    try writeConv(allocator, &sw, &dir, "model.language_model.norm.weight", "norm.weight", .f32);
    try writeConv(allocator, &sw, &dir, "model.language_model.final_input.query", "final_ar_q", .f32);
    try writeConv(allocator, &sw, &dir, "model.language_model.message_input.query", "msg_queries", .f32);
    try writeConv(allocator, &sw, &dir, "lm_head.weight", "lm_head.weight", .f16);

    var sbuf0: [256]u8 = undefined;
    var sbuf1: [256]u8 = undefined;
    var sbuf2: [256]u8 = undefined;
    for (0..num_layers) |l| {
        const is_sliding = mc.isSlidingLayer(@intCast(l));
        const is_loop = mc.isLoopLayer(@intCast(l));

        if (l == 0) {
            const z = try allocator.alloc(u8, H * 4);
            defer allocator.free(z);
            @memset(z, 0);
            try sw.writeNextEntry("L0.attn_ar_q", z);
        } else {
            try writeConv(
                allocator,
                &sw,
                &dir,
                try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.attention_input.query", .{l}),
                try std.fmt.bufPrint(&nbuf, "L{d}.attn_ar_q", .{l}),
                .f32,
            );
        }
        try writeConv(
            allocator,
            &sw,
            &dir,
            try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.mlp_input.query", .{l}),
            try std.fmt.bufPrint(&nbuf, "L{d}.mlp_ar_q", .{l}),
            .f32,
        );
        if (is_sliding) {
            try writeConv(
                allocator,
                &sw,
                &dir,
                try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.input_layernorm.weight", .{l}),
                try std.fmt.bufPrint(&nbuf, "L{d}.attn_norm_w", .{l}),
                .f32,
            );
        } else {
            const ks = [_][]const u8{
                try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.q_input_layernorm.weight", .{l}),
                try std.fmt.bufPrint(&sbuf1, "model.language_model.layers.{d}.k_input_layernorm.weight", .{l}),
                try std.fmt.bufPrint(&sbuf2, "model.language_model.layers.{d}.v_input_layernorm.weight", .{l}),
            };
            try writeStacked(allocator, &sw, &dir, &ks, try std.fmt.bufPrint(&nbuf, "L{d}.attn_norm_w", .{l}), .f32);
        }
        try writeConv(
            allocator,
            &sw,
            &dir,
            try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.post_attention_layernorm.weight", .{l}),
            try std.fmt.bufPrint(&nbuf, "L{d}.post_attn_norm_w", .{l}),
            .f32,
        );
        if (is_loop) {
            inline for (.{
                .{ "down_proj.weight", "qkv_msg_wd", st.DType.f16 },
                .{ "forget_gate_proj.weight", "qkv_msg_wf", st.DType.f32 },
                .{ "message_gate_proj.weight", "qkv_msg_wg", st.DType.f32 },
            }) |pair| {
                const ks = [_][]const u8{
                    try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.q_message_gate.{s}", .{ l, pair[0] }),
                    try std.fmt.bufPrint(&sbuf1, "model.language_model.layers.{d}.k_message_gate.{s}", .{ l, pair[0] }),
                    try std.fmt.bufPrint(&sbuf2, "model.language_model.layers.{d}.v_message_gate.{s}", .{ l, pair[0] }),
                };
                try writeStacked(allocator, &sw, &dir, &ks, try std.fmt.bufPrint(&nbuf, "L{d}.{s}", .{ l, pair[1] }), pair[2]);
            }
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.mlp_message_gate.down_proj.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.mlp_msg_wd", .{l}), .f16);
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.mlp_message_gate.forget_gate_proj.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.mlp_msg_wf", .{l}), .f32);
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.mlp_message_gate.message_gate_proj.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.mlp_msg_wg", .{l}), .f32);
        }

        try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.self_attn.q_proj.linear.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.w_q", .{l}), .f16);
        try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.self_attn.k_proj.linear.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.w_k", .{l}), .f16);
        try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.self_attn.v_proj.linear.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.w_v", .{l}), .f16);
        try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.self_attn.o_proj.gate_proj.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.w_gate", .{l}), .f16);
        try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.self_attn.relative_position_bias.linear.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.w_rel", .{l}), .f16);
        try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.self_attn.sink_proj.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.w_sink", .{l}), .f16);
        try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.self_attn.o_proj.linear.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.w_o", .{l}), .f16);
        if (!is_sliding) {
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.self_attn.k_proj.sconv.weight_proj.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.w_dyn_k", .{l}), .f16);
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.self_attn.v_proj.sconv.weight_proj.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.w_dyn_v", .{l}), .f16);
        }
        try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.self_attn.q_proj.norm.scale", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.q_scale", .{l}), .f32);
        try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.self_attn.relative_position_bias.norm.scale", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.rel_scale", .{l}), .f32);

        // Transpose relative_position_bias.proj [d_rel=16, rel_extent=1024] -> [1024, 16] F16
        {
            const rp_raw = try tensorBytesConverted(allocator, try getTensorReq(&dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.self_attn.relative_position_bias.proj", .{l})), .f16);
            defer allocator.free(rp_raw);
            const rp_t = try allocator.alloc(u16, rel_extent * d_rel);
            defer allocator.free(rp_t);
            const rp_src = std.mem.bytesAsSlice(u16, rp_raw);
            for (0..d_rel) |r_i| {
                for (0..rel_extent) |c_i| {
                    rp_t[c_i * d_rel + r_i] = rp_src[r_i * rel_extent + c_i];
                }
            }
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.rel_proj_t", .{l}), std.mem.sliceAsBytes(rp_t));
        }

        if (is_sliding) {
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.self_attn.k_proj.sconv.conv1d.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.k_conv_w", .{l}), .f32);
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.self_attn.v_proj.sconv.conv1d.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.v_conv_w", .{l}), .f32);
        } else {
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.self_attn.k_proj.sconv.static_weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.k_conv_w", .{l}), .f32);
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.self_attn.v_proj.sconv.static_weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.v_conv_w", .{l}), .f32);
        }
        try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.post_attention_convolution.conv1d.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.post_attn_conv_w", .{l}), .f32);
        try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.post_mlp_convolution.conv1d.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.post_mlp_conv_w", .{l}), .f32);
        try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.mlp.gate.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.w_router", .{l}), .f32);
        try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.mlp.gate.e_score_correction_bias", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.router_bias", .{l}), .f32);

        const gu_pref = try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.experts.gate_up", .{l});
        {
            const b1 = try buildStackedHi2Blob(allocator, &dir, gu_pref, mc.n_routed_experts, 2, 0, mc.hidden_size, 0);
            defer allocator.free(b1);
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.w1.hi2blob", .{l}), b1);
        }
        {
            const b3 = try buildStackedHi2Blob(allocator, &dir, gu_pref, mc.n_routed_experts, 2, 1, mc.hidden_size, @intCast(mc.intermediate_size));
            defer allocator.free(b3);
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.w3.hi2blob", .{l}), b3);
        }
        const dn_pref = try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.experts.down", .{l});
        {
            const b2 = try buildStackedHi2Blob(allocator, &dir, dn_pref, mc.n_routed_experts, 1, 0, mc.intermediate_size, 0);
            defer allocator.free(b2);
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.w2.hi2blob", .{l}), b2);
        }
        try out.print("[pack] layer {d}/{d} done\n", .{ l + 1, num_layers });
        try out.flush();
    }

    if (has_vis) {
        {
            const pw_raw = try tensorBytesConverted(allocator, try getTensorReq(&dir, "model.visual.backbone.embeddings.patch_embedding.weight"), .f16);
            defer allocator.free(pw_raw);
            const pw_src = std.mem.bytesAsSlice(u16, pw_raw);
            const pw_pad = try allocator.alloc(u16, vd * vis_patch_cols);
            defer allocator.free(pw_pad);
            @memset(pw_pad, 0);
            for (0..vd) |r_i| {
                @memcpy(pw_pad[r_i * vis_patch_cols ..][0..vis_patch_raw], pw_src[r_i * vis_patch_raw ..][0..vis_patch_raw]);
            }
            try sw.writeNextEntry("vis.patch_w", std.mem.sliceAsBytes(pw_pad));
        }
        try writeConv(allocator, &sw, &dir, "model.visual.backbone.embeddings.position_embedding", "vis.pos_emb", .f32);
        {
            const ce_raw = try tensorBytesConverted(allocator, try getTensorReq(&dir, "model.visual.backbone.embeddings.class_embedding"), .f32);
            defer allocator.free(ce_raw);
            const cp_raw = try tensorBytesConverted(allocator, try getTensorReq(&dir, "model.visual.backbone.embeddings.cls_position_embedding"), .f32);
            defer allocator.free(cp_raw);
            const ce = std.mem.bytesAsSlice(f32, ce_raw);
            const cp = std.mem.bytesAsSlice(f32, cp_raw);
            const cls_out = try allocator.alloc(f32, vd);
            defer allocator.free(cls_out);
            for (0..vd) |i| cls_out[i] = ce[i] + cp[i];
            try sw.writeNextEntry("vis.cls", std.mem.sliceAsBytes(cls_out));
        }
        try writeConv(allocator, &sw, &dir, "model.visual.backbone.ln_pre.weight", "vis.ln_pre_w", .f32);
        try writeConv(allocator, &sw, &dir, "model.visual.backbone.ln_pre.bias", "vis.ln_pre_b", .f32);
        try writeConv(allocator, &sw, &dir, "model.visual.proj_in.weight", "vis.proj_in_w", .f16);
        try writeConv(allocator, &sw, &dir, "model.visual.proj_out.weight", "vis.proj_out_w", .f16);
        for (0..vis_layers) |vl| {
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.ln_1.weight", .{vl}), try std.fmt.bufPrint(&nbuf, "vis.L{d}.ln1_w", .{vl}), .f32);
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.ln_1.bias", .{vl}), try std.fmt.bufPrint(&nbuf, "vis.L{d}.ln1_b", .{vl}), .f32);
            {
                const ks = [_][]const u8{
                    try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.self_attn.q_proj.weight", .{vl}),
                    try std.fmt.bufPrint(&sbuf1, "model.visual.backbone.layers.{d}.self_attn.k_proj.weight", .{vl}),
                    try std.fmt.bufPrint(&sbuf2, "model.visual.backbone.layers.{d}.self_attn.v_proj.weight", .{vl}),
                };
                try writeStacked(allocator, &sw, &dir, &ks, try std.fmt.bufPrint(&nbuf, "vis.L{d}.qkv_w", .{vl}), .f16);
            }
            {
                const ks = [_][]const u8{
                    try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.self_attn.q_proj.bias", .{vl}),
                    try std.fmt.bufPrint(&sbuf1, "model.visual.backbone.layers.{d}.self_attn.k_proj.bias", .{vl}),
                    try std.fmt.bufPrint(&sbuf2, "model.visual.backbone.layers.{d}.self_attn.v_proj.bias", .{vl}),
                };
                try writeStacked(allocator, &sw, &dir, &ks, try std.fmt.bufPrint(&nbuf, "vis.L{d}.qkv_b", .{vl}), .f32);
            }
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.self_attn.out_proj.weight", .{vl}), try std.fmt.bufPrint(&nbuf, "vis.L{d}.o_w", .{vl}), .f16);
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.self_attn.out_proj.bias", .{vl}), try std.fmt.bufPrint(&nbuf, "vis.L{d}.o_b", .{vl}), .f32);
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.ls_1.gamma", .{vl}), try std.fmt.bufPrint(&nbuf, "vis.L{d}.ls1_gamma", .{vl}), .f32);
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.ln_2.weight", .{vl}), try std.fmt.bufPrint(&nbuf, "vis.L{d}.ln2_w", .{vl}), .f32);
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.ln_2.bias", .{vl}), try std.fmt.bufPrint(&nbuf, "vis.L{d}.ln2_b", .{vl}), .f32);
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.mlp.c_fc.weight", .{vl}), try std.fmt.bufPrint(&nbuf, "vis.L{d}.fc_w", .{vl}), .f16);
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.mlp.c_fc.bias", .{vl}), try std.fmt.bufPrint(&nbuf, "vis.L{d}.fc_b", .{vl}), .f32);
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.mlp.c_proj.weight", .{vl}), try std.fmt.bufPrint(&nbuf, "vis.L{d}.proj_w", .{vl}), .f16);
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.mlp.c_proj.bias", .{vl}), try std.fmt.bufPrint(&nbuf, "vis.L{d}.proj_b", .{vl}), .f32);
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.ls_2.gamma", .{vl}), try std.fmt.bufPrint(&nbuf, "vis.L{d}.ls2_gamma", .{vl}), .f32);
        }
        try out.print("[pack] ViT {d}L done\n", .{vis_layers});
        try out.flush();
    }

    if (has_mtp) {
        try writeConv(allocator, &sw, &dir, "fuse_weight", "mtp.fuse_weight", .f32);
        {
            var dks = try allocator.alloc([]const u8, mtp_layers);
            defer allocator.free(dks);
            var dks_buf = try allocator.alloc([]u8, mtp_layers);
            defer {
                for (dks_buf) |b| allocator.free(b);
                allocator.free(dks_buf);
            }
            for (0..mtp_layers) |dl| {
                dks_buf[dl] = try std.fmt.allocPrint(allocator, "layers.{d}.dflare_norm.weight", .{dl});
                dks[dl] = dks_buf[dl];
            }
            try writeStacked(allocator, &sw, &dir, dks, "mtp.dflare_backbone_w", .f16);
        }
        try writeConv(allocator, &sw, &dir, "markov_head.dflare_norm.weight", "mtp.dflare_markov_w", .f16);
        try writeConv(allocator, &sw, &dir, "mask_embed", "mtp.mask_embed", .f16);
        try writeConv(allocator, &sw, &dir, "norm.weight", "mtp.norm_w", .f16);
        {
            const w1_u16 = try loadTensorAsF16U16(allocator, &dir, "markov_head.markov_w1.weight");
            defer allocator.free(w1_u16);
            try sw.writeNextEntry("mtp.w1", std.mem.sliceAsBytes(w1_u16));
            const w1_res = (try dir.getTensor("markov_head.markov_w1.weight")).?;
            const w1_cols: usize = if (w1_res.meta.ndim >= 2) @intCast(w1_res.meta.shape[1]) else 256;
            const draft_ids = try computeHotVocabIdsFromMarkovW1(
                allocator,
                w1_u16,
                w1_cols,
                @intCast(vocab_size),
                DEFAULT_DRAFT_VOCAB_SIZE,
            );
            defer allocator.free(draft_ids);
            try sw.writeNextEntry("mtp.draft_vocab_ids", std.mem.sliceAsBytes(draft_ids));
        }

        // Split markov_head.rnn_proj.weight [3R, 2R+2H] -> rnn_wt [2R, 3R], rnn_wh [3R, H], rnn_wf [3R, H]
        {
            const rp_raw = try tensorBytesConverted(allocator, try getTensorReq(&dir, "markov_head.rnn_proj.weight"), .f16);
            defer allocator.free(rp_raw);
            const rp = std.mem.bytesAsSlice(u16, rp_raw);
            const cols_tot = 2 * mr + 2 * mtp_h;

            const wt = try allocator.alloc(u16, (2 * mr) * (3 * mr));
            defer allocator.free(wt);
            for (0..(3 * mr)) |r_i| {
                for (0..(2 * mr)) |c_i| {
                    wt[c_i * (3 * mr) + r_i] = rp[r_i * cols_tot + c_i];
                }
            }
            try sw.writeNextEntry("mtp.rnn_wt", std.mem.sliceAsBytes(wt));

            const wh = try allocator.alloc(u16, (3 * mr) * mtp_h);
            defer allocator.free(wh);
            const wf = try allocator.alloc(u16, (3 * mr) * mtp_h);
            defer allocator.free(wf);
            for (0..(3 * mr)) |r_i| {
                @memcpy(wh[r_i * mtp_h ..][0..mtp_h], rp[r_i * cols_tot + 2 * mr ..][0..mtp_h]);
                @memcpy(wf[r_i * mtp_h ..][0..mtp_h], rp[r_i * cols_tot + 2 * mr + mtp_h ..][0..mtp_h]);
            }
            try sw.writeNextEntry("mtp.rnn_wh", std.mem.sliceAsBytes(wh));
            try sw.writeNextEntry("mtp.rnn_wf", std.mem.sliceAsBytes(wf));
        }

        try writeConv(allocator, &sw, &dir, "markov_head.rnn_proj.bias", "mtp.rnn_bias", .f32);
        try writeConv(allocator, &sw, &dir, "markov_head.hidden_out.weight", "mtp.hidden_out_w", .f16);
        try writeConv(allocator, &sw, &dir, "markov_head.hidden_out.bias", "mtp.hidden_out_b", .f32);

        for (0..mtp_layers) |dl| {
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "layers.{d}.input_layernorm.weight", .{dl}), try std.fmt.bufPrint(&nbuf, "mtp.L{d}.input_ln_w", .{dl}), .f16);
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "layers.{d}.post_attention_layernorm.weight", .{dl}), try std.fmt.bufPrint(&nbuf, "mtp.L{d}.post_ln_w", .{dl}), .f16);
            {
                const ks = [_][]const u8{
                    try std.fmt.bufPrint(&sbuf0, "layers.{d}.self_attn.q_proj.weight", .{dl}),
                    try std.fmt.bufPrint(&sbuf1, "layers.{d}.self_attn.k_proj.weight", .{dl}),
                    try std.fmt.bufPrint(&sbuf2, "layers.{d}.self_attn.v_proj.weight", .{dl}),
                };
                try writeStacked(allocator, &sw, &dir, &ks, try std.fmt.bufPrint(&nbuf, "mtp.L{d}.qkv_w", .{dl}), .f16);
            }
            {
                const ks = [_][]const u8{
                    try std.fmt.bufPrint(&sbuf0, "layers.{d}.self_attn.k_proj_ctx.weight", .{dl}),
                    try std.fmt.bufPrint(&sbuf1, "layers.{d}.self_attn.v_proj_ctx.weight", .{dl}),
                };
                try writeStacked(allocator, &sw, &dir, &ks, try std.fmt.bufPrint(&nbuf, "mtp.L{d}.kvctx_w", .{dl}), .f16);
            }
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "layers.{d}.self_attn.o_proj.weight", .{dl}), try std.fmt.bufPrint(&nbuf, "mtp.L{d}.o_w", .{dl}), .f16);
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "layers.{d}.self_attn.q_norm.weight", .{dl}), try std.fmt.bufPrint(&nbuf, "mtp.L{d}.q_norm_w", .{dl}), .f16);
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "layers.{d}.self_attn.k_norm.weight", .{dl}), try std.fmt.bufPrint(&nbuf, "mtp.L{d}.k_norm_w", .{dl}), .f16);
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "layers.{d}.self_attn.k_norm_ctx.weight", .{dl}), try std.fmt.bufPrint(&nbuf, "mtp.L{d}.kctx_norm_w", .{dl}), .f16);

            // Interleaved gate_up [2*mi, H]: row 2*r = gate[r], row 2*r+1 = up[r]
            {
                const g_raw = try tensorBytesConverted(allocator, try getTensorReq(&dir, try std.fmt.bufPrint(&sbuf0, "layers.{d}.mlp.gate_proj.weight", .{dl})), .f16);
                defer allocator.free(g_raw);
                const u_raw = try tensorBytesConverted(allocator, try getTensorReq(&dir, try std.fmt.bufPrint(&sbuf1, "layers.{d}.mlp.up_proj.weight", .{dl})), .f16);
                defer allocator.free(u_raw);
                const g16 = std.mem.bytesAsSlice(u16, g_raw);
                const u16s = std.mem.bytesAsSlice(u16, u_raw);
                const gu = try allocator.alloc(u16, 2 * mi * mtp_h);
                defer allocator.free(gu);
                for (0..mi) |r_i| {
                    @memcpy(gu[(2 * r_i) * mtp_h ..][0..mtp_h], g16[r_i * mtp_h ..][0..mtp_h]);
                    @memcpy(gu[(2 * r_i + 1) * mtp_h ..][0..mtp_h], u16s[r_i * mtp_h ..][0..mtp_h]);
                }
                try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "mtp.L{d}.gate_up_w", .{dl}), std.mem.sliceAsBytes(gu));
            }
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "layers.{d}.mlp.down_proj.weight", .{dl}), try std.fmt.bufPrint(&nbuf, "mtp.L{d}.down_w", .{dl}), .f16);
        }
        try out.print("[pack] DSpark {d}L done\n", .{mtp_layers});
        try out.flush();
    }

    if (cfg_json_bytes) |b| try sw.writeNextEntry("meta.config_json", b);
    if (gen_json_bytes) |gb| try sw.writeNextEntry("meta.generation_config_json", gb);

    const hdr = try sw.finish();
    try out.print("[PASS] pack_inkling2_checkpoint ({s}): entries={d} payload={d:.2} GiB sha256_ok=true\n", .{
        out_pack_path,
        hdr.num_entries,
        @as(f64, @floatFromInt(hdr.payload_bytes)) / (1024.0 * 1024.0 * 1024.0),
    });
    try out.flush();
    return hdr;
}

/// Packs tensors discovered in a multi-shard `SafetensorsDir` into `.hix2pack` using canonical key names.
pub fn packFromSafetensorsDir(
    allocator: std.mem.Allocator,
    dir: *SafetensorsDir,
    out_pack_path: []const u8,
    meta: ModelMeta,
) !Hix2PackHeader {
    var key_list = std.ArrayList([]const u8).empty;
    defer key_list.deinit(allocator);
    var it = dir.key_to_shard.keyIterator();
    while (it.next()) |kp| try key_list.append(allocator, kp.*);
    if (dir.mtp_file) |mf| {
        for (mf.tensors) |tm| try key_list.append(allocator, tm.name);
    }

    std.mem.sort([]const u8, key_list.items, {}, struct {
        fn lessThan(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lessThan);

    var items = try allocator.alloc(PackWriteItem, key_list.items.len);
    var names_alloc = try allocator.alloc([]u8, key_list.items.len);
    var conv_allocs = try allocator.alloc(?[]u8, key_list.items.len);
    @memset(conv_allocs, null);
    defer {
        for (names_alloc) |n| allocator.free(n);
        allocator.free(names_alloc);
        for (conv_allocs) |opt_c| {
            if (opt_c) |c| allocator.free(c);
        }
        allocator.free(conv_allocs);
        allocator.free(items);
    }

    var canon_buf: [256]u8 = undefined;
    for (key_list.items, 0..) |orig_key, i| {
        const res = (try dir.getTensor(orig_key)).?;
        const canon = try canonicalizeInklingKey(orig_key, &canon_buf);
        names_alloc[i] = try allocator.dupe(u8, canon);
        if (res.meta.dtype == .bf16) {
            const f16_sl = try bf16BytesToF16(allocator, res.bytes);
            const raw_b: []u8 = @ptrCast(f16_sl);
            conv_allocs[i] = raw_b;
            items[i] = .{
                .name = names_alloc[i],
                .dtype = .f16,
                .shape = res.meta.shapeSlice(),
                .data = raw_b,
            };
        } else {
            items[i] = .{
                .name = names_alloc[i],
                .dtype = res.meta.dtype,
                .shape = res.meta.shapeSlice(),
                .data = res.bytes,
            };
        }
    }

    return try writePackFile(allocator, out_pack_path, meta, items);
}

// ---------------------------------------------------------------------------
// Synthetic Multi-Shard Fixture + Self-Test (Phase 3C)
// ---------------------------------------------------------------------------

const SynthTensorSpec = struct {
    name: []const u8,
    dtype_str: []const u8,
    shape: []const usize,
    data: []const u8,
};

fn writeSafetensorsFile(allocator: std.mem.Allocator, path: []const u8, specs: []const SynthTensorSpec) !void {
    var hdr = std.ArrayList(u8).empty;
    defer hdr.deinit(allocator);
    try hdr.appendSlice(allocator, "{\"__metadata__\":{\"quant_method\":\"hi2\"}");

    var off: usize = 0;
    for (specs) |sp| {
        try hdr.appendSlice(allocator, ",\"");
        try hdr.appendSlice(allocator, sp.name);
        try hdr.appendSlice(allocator, "\":{\"dtype\":\"");
        try hdr.appendSlice(allocator, sp.dtype_str);
        try hdr.appendSlice(allocator, "\",\"shape\":[");
        for (sp.shape, 0..) |d, si| {
            if (si > 0) try hdr.append(allocator, ',');
            var num_buf: [32]u8 = undefined;
            const ns = try std.fmt.bufPrint(&num_buf, "{d}", .{d});
            try hdr.appendSlice(allocator, ns);
        }
        try hdr.appendSlice(allocator, "],\"data_offsets\":[");
        var o0_buf: [32]u8 = undefined;
        var o1_buf: [32]u8 = undefined;
        try hdr.appendSlice(allocator, try std.fmt.bufPrint(&o0_buf, "{d}", .{off}));
        try hdr.append(allocator, ',');
        off += sp.data.len;
        try hdr.appendSlice(allocator, try std.fmt.bufPrint(&o1_buf, "{d}", .{off}));
        try hdr.appendSlice(allocator, "]}");
    }
    try hdr.append(allocator, '}');

    const path_z = try allocator.allocSentinel(u8, path.len, 0);
    defer allocator.free(path_z);
    @memcpy(path_z, path);
    const open_rc = linux.open(path_z.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .CLOEXEC = true }, 0o644);
    if (linux.errno(open_rc) != .SUCCESS) return error.OpenFailed;
    const fd: linux.fd_t = @intCast(open_rc);
    defer _ = linux.close(fd);

    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, @intCast(hdr.items.len), .little);
    try writeAllFd(fd, &len_buf);
    try writeAllFd(fd, hdr.items);
    for (specs) |sp| try writeAllFd(fd, sp.data);
}

fn unlinkPath(allocator: std.mem.Allocator, path: []const u8) void {
    const z = allocator.allocSentinel(u8, path.len, 0) catch return;
    defer allocator.free(z);
    @memcpy(z, path);
    _ = linux.unlink(z.ptr);
}

pub fn runLoaderSelfTest(
    allocator: std.mem.Allocator,
    model_dir_opt: ?[]const u8,
    out: anytype,
) !void {
    const pid: u32 = @intCast(linux.getpid());
    const tmp_dir = try std.fmt.allocPrint(allocator, "/tmp/hix2_p3c_{d}", .{pid});
    defer allocator.free(tmp_dir);
    const tmp_dir_z = try allocator.allocSentinel(u8, tmp_dir.len, 0);
    defer allocator.free(tmp_dir_z);
    @memcpy(tmp_dir_z, tmp_dir);
    _ = linux.mkdir(tmp_dir_z.ptr, 0o755);
    defer _ = linux.rmdir(tmp_dir_z.ptr);

    const shard1_path = try std.fmt.allocPrint(allocator, "{s}/model-00001-of-00002.safetensors", .{tmp_dir});
    defer allocator.free(shard1_path);
    const shard2_path = try std.fmt.allocPrint(allocator, "{s}/model-00002-of-00002.safetensors", .{tmp_dir});
    defer allocator.free(shard2_path);
    const idx_path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors.index.json", .{tmp_dir});
    defer allocator.free(idx_path);
    const pack_path = try std.fmt.allocPrint(allocator, "{s}/inkling2_test.hix2pack", .{tmp_dir});
    defer allocator.free(pack_path);

    defer {
        unlinkPath(allocator, pack_path);
        unlinkPath(allocator, idx_path);
        unlinkPath(allocator, shard1_path);
        unlinkPath(allocator, shard2_path);
    }

    // Build small realistic Inkling-2-Mini bf16 + HI2 v4.1 shards
    var embed_bf16: [256]u8 = undefined;
    for (0..128) |i| {
        const f: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 64)) * 0.03125;
        const u: u32 = @bitCast(f);
        const bf: u16 = @truncate(u >> 16);
        std.mem.writeInt(u16, embed_bf16[i * 2 ..][0..2], bf, .little);
    }
    var attn_norm_bf16: [64]u8 = undefined;
    for (0..32) |i| {
        const f: f32 = 1.0 + @as(f32, @floatFromInt(i)) * 0.01;
        const u: u32 = @bitCast(f);
        std.mem.writeInt(u16, attn_norm_bf16[i * 2 ..][0..2], @truncate(u >> 16), .little);
    }

    // HI2 v4.1 expert: r_total=8, k_pad=128
    const r_tot: usize = 8;
    const k_pad: u32 = 128;
    var row_nbits = [_]u8{ 3, 4, 2, 3, 3, 4, 2, 3 };
    var row_scale_bytes: [r_tot * 2]u8 = undefined;
    var code_off_bytes: [(r_tot + 1) * 4]u8 = undefined;
    var codes_bytes: [4096]u8 = undefined;
    var code_words: usize = 0;
    var row_codes: [128]u8 = undefined;
    var tmp_words: [16]u32 = undefined;
    for (0..r_tot) |r| {
        std.mem.writeInt(u32, code_off_bytes[r * 4 ..][0..4], @intCast(code_words), .little);
        const h_s: f16 = @floatCast(0.25 + @as(f64, @floatFromInt(r)) * 0.05);
        std.mem.writeInt(u16, row_scale_bytes[r * 2 ..][0..2], @bitCast(h_s), .little);
        const nb = row_nbits[r];
        const mod_v: u8 = @as(u8, 1) << @intCast(nb);
        for (0..128) |k| row_codes[k] = @intCast((r * 7 + k * 3) % mod_v);
        const nw = try hi2.rowWordsV4(k_pad, nb);
        try hi2.packCodesV4(&row_codes, nb, tmp_words[0..nw]);
        for (0..nw) |wi| {
            std.mem.writeInt(u32, codes_bytes[(code_words + wi) * 4 ..][0..4], tmp_words[wi], .little);
        }
        code_words += nw;
    }
    std.mem.writeInt(u32, code_off_bytes[r_tot * 4 ..][0..4], @intCast(code_words), .little);

    try writeSafetensorsFile(allocator, shard1_path, &.{
        .{ .name = "model.llm.embed.weight", .dtype_str = "BF16", .shape = &.{ 4, 32 }, .data = &embed_bf16 },
        .{ .name = "model.llm.layers.0.attn_norm.weight", .dtype_str = "BF16", .shape = &.{32}, .data = &attn_norm_bf16 },
    });
    try writeSafetensorsFile(allocator, shard2_path, &.{
        .{ .name = "model.llm.layers.0.mlp.experts.gate_up.hi2v4_codes", .dtype_str = "I32", .shape = &.{code_words}, .data = codes_bytes[0 .. code_words * 4] },
        .{ .name = "model.llm.layers.0.mlp.experts.gate_up.hi2v4_code_off", .dtype_str = "I32", .shape = &.{r_tot + 1}, .data = &code_off_bytes },
        .{ .name = "model.llm.layers.0.mlp.experts.gate_up.hi2v4_row_scale", .dtype_str = "F16", .shape = &.{r_tot}, .data = &row_scale_bytes },
        .{ .name = "model.llm.layers.0.mlp.experts.gate_up.hi2v4_row_nbits", .dtype_str = "U8", .shape = &.{r_tot}, .data = &row_nbits },
    });

    const idx_json =
        \\{"metadata":{"total_size":1},"weight_map":{
        \\"model.llm.embed.weight":"model-00001-of-00002.safetensors",
        \\"model.llm.layers.0.attn_norm.weight":"model-00001-of-00002.safetensors",
        \\"model.llm.layers.0.mlp.experts.gate_up.hi2v4_codes":"model-00002-of-00002.safetensors",
        \\"model.llm.layers.0.mlp.experts.gate_up.hi2v4_code_off":"model-00002-of-00002.safetensors",
        \\"model.llm.layers.0.mlp.experts.gate_up.hi2v4_row_scale":"model-00002-of-00002.safetensors",
        \\"model.llm.layers.0.mlp.experts.gate_up.hi2v4_row_nbits":"model-00002-of-00002.safetensors"
        \\}}
    ;
    {
        const iz = try allocator.allocSentinel(u8, idx_path.len, 0);
        defer allocator.free(iz);
        @memcpy(iz, idx_path);
        const rc = linux.open(iz.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .CLOEXEC = true }, 0o644);
        if (linux.errno(rc) != .SUCCESS) return error.OpenFailed;
        const fd: linux.fd_t = @intCast(rc);
        defer _ = linux.close(fd);
        try writeAllFd(fd, idx_json);
    }

    var st_dir = try SafetensorsDir.open(allocator, tmp_dir);
    defer st_dir.deinit();

    var rep = try repackHi2ExpertFromSafetensors(allocator, &st_dir, "model.llm.layers.0.mlp.experts.gate_up", k_pad);
    defer rep.deinit();
    if (rep.c3 != 4 or rep.c4 != 2 or rep.c2 != 2) return error.VerificationFailed;

    const meta = ModelMeta{ .hidden_size = 32, .num_layers = 1, .vocab_size = 4, .n_experts = 1, .intermediate_size = 8 };
    const hdr = try packFromSafetensorsDir(allocator, &st_dir, pack_path, meta);

    var pf = try Hix2PackFile.open(allocator, pack_path, true);
    defer pf.deinit();

    const emb_e = pf.getEntry("embed_tokens.weight") orelse return error.MissingEntry;
    const ref_emb = try bf16BytesToF16(allocator, (try st_dir.getTensor("model.llm.embed.weight")).?.bytes);
    defer allocator.free(ref_emb);
    if (!std.mem.eql(u8, pf.entryBytes(emb_e), std.mem.sliceAsBytes(ref_emb))) {
        return error.VerificationFailed;
    }

    const norm_e = pf.getEntry("model.layers.0.input_layernorm.weight") orelse return error.MissingEntry;
    if (norm_e.dtype != .f16 or norm_e.byte_len != 64) return error.VerificationFailed;

    try out.print(
        "[PASS] hix2pack_roundtrip: shards={d} entries={d} payload={d}B io_uring={} repack=(i3={d},i4={d},i2={d}) sha256_ok=true\n",
        .{ st_dir.shardCount(), hdr.num_entries, hdr.payload_bytes, pf.used_io_uring, rep.c3, rep.c4, rep.c2 },
    );

    if (model_dir_opt) |mdir| {
        var real_dir = try SafetensorsDir.open(allocator, mdir);
        defer real_dir.deinit();
        var hi2_codes_n: usize = 0;
        var sample_hi2: []const u8 = "<none>";
        var kit = real_dir.key_to_shard.keyIterator();
        while (kit.next()) |kp| {
            if (std.mem.indexOf(u8, kp.*, "hi2v4_codes") != null) {
                hi2_codes_n += 1;
                if (std.mem.eql(u8, sample_hi2, "<none>")) sample_hi2 = kp.*;
            }
        }
        var sample_meta_desc: []const u8 = "absent";
        var sample_bytes: usize = 0;
        if (!std.mem.eql(u8, sample_hi2, "<none>")) {
            if (try real_dir.getTensor(sample_hi2)) |lres| {
                sample_meta_desc = @tagName(lres.meta.dtype);
                sample_bytes = lres.bytes.len;
            }
        }
        try out.print(
            "[PASS] model_dir ({s}): shards={d} keys={d} hi2_experts={d} sample={s} ({s}, {d}B)\n",
            .{ mdir, real_dir.shardCount(), real_dir.totalKeys(), hi2_codes_n, sample_hi2, sample_meta_desc, sample_bytes },
        );
    }
}

test "hix2pack write, read, and SHA256 tamper detection" {
    const allocator = std.testing.allocator;
    const pid: u32 = @intCast(linux.getpid());
    const p = try std.fmt.allocPrint(allocator, "/tmp/hix2_unit_{d}.hix2pack", .{pid});
    defer allocator.free(p);
    defer unlinkPath(allocator, p);

    var a_data = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    var b_data = [_]u8{ 0xAA, 0xBB, 0xCC, 0xDD };
    const hdr = try writePackFile(allocator, p, .{}, &.{
        .{ .name = "embed_tokens.weight", .dtype = .f16, .shape = &.{ 2, 2 }, .data = &a_data },
        .{ .name = "norm.weight", .dtype = .u8, .shape = &.{4}, .data = &b_data },
    });
    try std.testing.expectEqual(@as(u32, 2), hdr.num_entries);

    var pf = try Hix2PackFile.open(allocator, p, false);
    defer pf.deinit();
    const ea = pf.getEntry("embed_tokens.weight").?;
    try std.testing.expectEqualSlices(u8, &a_data, pf.entryBytes(ea));
    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(pf.entryBytes(ea).ptr) % ENTRY_PAYLOAD_ALIGN);

    const eb = pf.getEntry("norm.weight").?;
    try std.testing.expectEqualSlices(u8, &b_data, pf.entryBytes(eb));
    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(pf.entryBytes(eb).ptr) % ENTRY_PAYLOAD_ALIGN);

    // Corrupt one payload byte on disk and verify ChecksumMismatch.
    const pz = try allocator.allocSentinel(u8, p.len, 0);
    defer allocator.free(pz);
    @memcpy(pz, p);
    const rc = linux.open(pz.ptr, .{ .ACCMODE = .RDWR }, 0);
    try std.testing.expectEqual(linux.E.SUCCESS, linux.errno(rc));
    const fd: linux.fd_t = @intCast(rc);
    defer _ = linux.close(fd);
    _ = linux.lseek(fd, @intCast(hdr.payload_offset), linux.SEEK.SET);
    var bad = [_]u8{0xFF};
    try writeAllFd(fd, &bad);

    try std.testing.expectError(error.ChecksumMismatch, Hix2PackFile.open(allocator, p, false));
}

test "inkling2 canonical key map and bf16 conversion" {
    const allocator = std.testing.allocator;
    var buf: [256]u8 = undefined;
    try std.testing.expectEqualStrings("embed_tokens.weight", try canonicalizeInklingKey("model.llm.embed.weight", &buf));
    try std.testing.expectEqualStrings(
        "model.layers.11.self_attn.q_proj.linear.weight",
        try canonicalizeInklingKey("model.llm.layers.11.attn.wq_du.weight", &buf),
    );
    try std.testing.expectEqualStrings(
        "model.layers.5.post_attention_convolution.conv1d.weight",
        try canonicalizeInklingKey("model.llm.layers.5.attn_sconv.weight", &buf),
    );

    const one_bf16: u16 = 0x3F80;
    var raw: [2]u8 = undefined;
    std.mem.writeInt(u16, &raw, one_bf16, .little);
    const f16s = try bf16BytesToF16(allocator, &raw);
    defer allocator.free(f16s);
    try std.testing.expectEqual(@as(u16, 0x3C00), f16s[0]);
}

test "PackStreamWriter and Hix2PackStream round-trip with SHA256 verify" {
    const allocator = std.testing.allocator;
    const pid: u32 = @intCast(linux.getpid());
    const p = try std.fmt.allocPrint(allocator, "/tmp/hix2_stream_{d}.hix2pack", .{pid});
    defer allocator.free(p);
    defer unlinkPath(allocator, p);

    const buf_a = [_]u8{ 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80 };
    const buf_b = [_]u8{ 0xFE, 0xED, 0xFA, 0xCE, 0xCA, 0xFE };
    const plan = [_]PackPlanItem{
        .{ .name = "first.tensor", .dtype = .f16, .shape = &.{ 2, 2 }, .byte_len = buf_a.len },
        .{ .name = "second.tensor", .dtype = .u8, .shape = &.{buf_b.len}, .byte_len = buf_b.len },
    };
    var sw = try PackStreamWriter.begin(allocator, p, .{ .hidden_size = 2304, .flags = 7 }, &plan);
    defer sw.deinit();
    try sw.writeNextEntry("first.tensor", &buf_a);
    try sw.writeNextEntry("second.tensor", &buf_b);
    const hdr = try sw.finish();
    try std.testing.expectEqual(@as(u32, 2), hdr.num_entries);
    try std.testing.expectEqual(@as(u32, 7), hdr.meta.flags);

    var ps = try Hix2PackStream.open(allocator, p, false, true);
    defer ps.deinit();
    const got_a = try ps.readEntryAlloc(allocator, "first.tensor");
    defer allocator.free(got_a);
    const got_b = try ps.readEntryAlloc(allocator, "second.tensor");
    defer allocator.free(got_b);
    try std.testing.expectEqualSlices(u8, &buf_a, got_a);
    try std.testing.expectEqualSlices(u8, &buf_b, got_b);
    try std.testing.expect((try ps.readEntryOptAlloc(allocator, "missing.tensor")) == null);
}

test "fillExpertDescsFromBlob populates aligned VA offsets" {
    const allocator = std.testing.allocator;
    const rec = Hi2BlobExpertRecord{
        .w_i3_off = 128,
        .w_i4_off = 256,
        .w_i2_off = 384,
        .row_scale_off = 512,
        .row_id_off = 576,
        .inv_col_scale_off = 640,
        .cb2_off = 704,
        .cb4_off = 768,
        .w_i3_i8_off = 832,
        .w_i4_i8_off = 896,
        .w_i2_i8_off = 960,
        .row_scale_i8_off = 1024,
        .cb3_pack = .{ 1, 2, 3, 4 },
        .cb2_i8 = 5,
        .cb3_i8 = .{ 6, 7 },
        .cb4_i8 = .{ 8, 9, 10, 11 },
        .r_total = 1152,
        .c3 = 129, // 3 tiles dec, 1 tile a8
        .c4 = 129, // 3 tiles dec, 1 tile a8
        .c2 = 65, // 2 tiles dec, 1 tile a8 -> total 8 dec, 3 a8
        .k_pad = 2304,
        .has_inv_col_scale = 1,
    };
    const hdr = Hi2BlobHeader{
        .num_experts = 1,
    };
    const hdr_bytes = alignUp(@sizeOf(Hi2BlobHeader) + @sizeOf(Hi2BlobExpertRecord), 64);
    const blob = try allocator.alignedAlloc(u8, .fromByteUnits(64), hdr_bytes + 1152);
    defer allocator.free(blob);
    @memset(blob, 0);
    @memcpy(blob[0..@sizeOf(Hi2BlobHeader)], std.mem.asBytes(&hdr));
    @memcpy(blob[@sizeOf(Hi2BlobHeader) .. @sizeOf(Hi2BlobHeader) + @sizeOf(Hi2BlobExpertRecord)], std.mem.asBytes(&rec));

    var descs: [1]abi.Hix2Hi2ExpertDesc = undefined;
    var max_dec: u32 = 1;
    var max_a8: u32 = 1;
    try fillExpertDescsFromBlob(blob, 0x1000_0000, &descs, &max_dec, &max_a8);
    try std.testing.expectEqual(@as(u32, 8), max_dec);
    try std.testing.expectEqual(@as(u32, 3), max_a8);
    try std.testing.expectEqual(@as(u64, 0x1000_0000 + 128), descs[0].w_i3_va);
    try std.testing.expectEqual(@as(u64, 0x1000_0000 + 832), descs[0].w_i3_i8_va);
    try std.testing.expectEqual(@as(u64, 0x1000_0000 + 640), descs[0].inv_col_scale_va);
}

test "sliceRowShardedHi2Blob and sliceKShardedHi2Blob preserve K-first layout and TP geometry" {
    const allocator = std.testing.allocator;
    const r_total: u32 = 8;
    const k_pad: u32 = 1152;
    const row_nbits = [_]u8{ 3, 4, 2, 3, 4, 2, 3, 4 };
    var row_scales: [r_total]u16 = undefined;
    var col_scales: [k_pad]u16 = undefined;
    for (0..r_total) |r| {
        const rs_f: f16 = @floatFromInt(r + 1);
        row_scales[r] = @bitCast(rs_f);
    }
    for (0..k_pad) |k| {
        const cs_f: f16 = 1.0;
        col_scales[k] = @bitCast(cs_f);
    }
    var co: [r_total + 1]u32 = @splat(0);
    var total_words: usize = 0;
    for (row_nbits, 0..) |nb, r| {
        co[r] = @intCast(total_words);
        total_words += (k_pad * nb) / 32;
    }
    co[r_total] = @intCast(total_words);
    const codes = try allocator.alloc(u32, total_words);
    defer allocator.free(codes);
    for (codes, 0..) |*w, i| w.* = @as(u32, @truncate(i *% 0x0101_0001 +% 0x1234_5678));

    var rep = try hi2.repackHi2Slice(allocator, .{
        .r_total = r_total,
        .k_pad = k_pad,
        .codes = codes,
        .code_off = &co,
        .row_scale = &row_scales,
        .row_nbits = &row_nbits,
        .col_scale = &col_scales,
        .row_id_offset = 1152,
    });
    defer rep.deinit();

    const sz = try computeBlobExpertSizes(r_total, k_pad, &row_nbits, true);
    const hdr_total = alignUp(@sizeOf(Hi2BlobHeader) + @sizeOf(Hi2BlobExpertRecord), 128);
    const fake_i8_w3 = (k_pad / 32) * 3 * rep.c3_p * 4;
    const blob = try allocator.alignedAlloc(u8, .fromByteUnits(64), @intCast(hdr_total + sz.total_aligned_bytes + fake_i8_w3));
    defer allocator.free(blob);
    @memset(blob, 0);
    const hp: *Hi2BlobHeader = @ptrCast(blob.ptr);
    hp.* = .{ .num_experts = 1 };
    const rp: *Hi2BlobExpertRecord = @ptrCast(@alignCast(blob.ptr + @sizeOf(Hi2BlobHeader)));
    var cur: u64 = hdr_total;
    const legacy_w3_i8_off = cur;
    cur += alignUpU64(@intCast(fake_i8_w3), 64);
    rp.* = .{
        .w_i3_off = appendBlobAligned64(blob, &cur, std.mem.sliceAsBytes(rep.w_i3)),
        .w_i4_off = appendBlobAligned64(blob, &cur, std.mem.sliceAsBytes(rep.w_i4)),
        .w_i2_off = appendBlobAligned64(blob, &cur, std.mem.sliceAsBytes(rep.w_i2)),
        .row_scale_off = appendBlobAligned64(blob, &cur, std.mem.sliceAsBytes(rep.row_scale_sorted)),
        .row_id_off = appendBlobAligned64(blob, &cur, std.mem.sliceAsBytes(rep.row_id)),
        .inv_col_scale_off = appendBlobAligned64(blob, &cur, std.mem.sliceAsBytes(rep.inv_col_scale.?)),
        .cb2_off = appendBlobAligned64(blob, &cur, std.mem.sliceAsBytes(&rep.cb2)),
        .cb4_off = appendBlobAligned64(blob, &cur, std.mem.sliceAsBytes(&rep.cb4)),
        .w_i3_i8_off = legacy_w3_i8_off,
        .w_i4_i8_off = 0,
        .w_i2_i8_off = 0,
        .row_scale_i8_off = appendBlobAligned64(blob, &cur, std.mem.sliceAsBytes(rep.row_scale_i8)),
        .cb3_pack = rep.cb3_pack,
        .cb2_i8 = rep.cb2_i8,
        .cb3_i8 = rep.cb3_i8,
        .cb4_i8 = rep.cb4_i8,
        .r_total = rep.r_total,
        .c3 = rep.c3,
        .c4 = rep.c4,
        .c2 = rep.c2,
        .k_pad = rep.k_pad,
        .has_inv_col_scale = 1,
    };

    // Row-sharded check (TP=2 upper half of w3: src_row_lo=1156, dst_row_base=4)
    const row_sl = try sliceRowShardedHi2Blob(allocator, blob, 1156, 1160, 4);
    defer allocator.free(row_sl);
    const row_rec: *const Hi2BlobExpertRecord = @ptrCast(@alignCast(row_sl.ptr + @sizeOf(Hi2BlobHeader)));
    try std.testing.expectEqual(@as(u32, 4), row_rec.r_total);
    try std.testing.expectEqual(@as(u32, 1), row_rec.c3); // row 6
    try std.testing.expectEqual(@as(u32, 2), row_rec.c4); // rows 4, 7
    try std.testing.expectEqual(@as(u32, 1), row_rec.c2); // row 5
    const rids: [*]const u16 = @ptrCast(@alignCast(row_sl.ptr + @as(usize, @intCast(row_rec.row_id_off))));
    try std.testing.expectEqual(@as(u16, 6), rids[0]);
    try std.testing.expectEqual(@as(u16, 4), rids[1]);
    try std.testing.expectEqual(@as(u16, 7), rids[2]);
    try std.testing.expectEqual(@as(u16, 5), rids[3]);
    // Verify K-first word copy for bucket i4 row 7 (which was original col 2 in sr's c4 bucket, now col 1 in dst's c4 bucket)
    const sc4_p: usize = (rep.c4 + 3) & ~@as(u32, 3);
    const dc4_p: usize = (row_rec.c4 + 3) & ~@as(u32, 3);
    const sw4: [*]const u32 = @ptrCast(@alignCast(blob.ptr + @as(usize, @intCast(rp.w_i4_off))));
    const dw4: [*]const u32 = @ptrCast(@alignCast(row_sl.ptr + @as(usize, @intCast(row_rec.w_i4_off))));
    const nw4: usize = k_pad / 8;
    for (0..nw4) |wi| {
        try std.testing.expectEqual(sw4[wi * sc4_p + 2], dw4[wi * dc4_p + 1]);
    }

    // K-sharded check (TP=4 rank 3 -> k_pad=384, tile_lo=768)
    const k_sl = try sliceKShardedHi2Blob(allocator, blob, 1152, 4, 3);
    defer allocator.free(k_sl);
    const k_rec: *const Hi2BlobExpertRecord = @ptrCast(@alignCast(k_sl.ptr + @sizeOf(Hi2BlobHeader)));
    try std.testing.expectEqual(@as(u32, 384), k_rec.k_pad);
    try std.testing.expectEqual(rep.r_total, k_rec.r_total);
    const kw4: [*]const u32 = @ptrCast(@alignCast(k_sl.ptr + @as(usize, @intCast(k_rec.w_i4_off))));
    const wi4_lo = 768 / 8;
    for (0..384 / 8) |wi| {
        for (0..rep.c4) |j| {
            try std.testing.expectEqual(sw4[(wi4_lo + wi) * sc4_p + j], kw4[wi * sc4_p + j]);
        }
    }

    // Single-copy strip check: drops legacy _i8 weight buffers, zeroes weight i8 VAs,
    // preserves row_scale_i8 and single-copy SoA weights.
    const single_b = try stripI8FromHi2Blob(allocator, blob);
    defer allocator.free(single_b);
    try std.testing.expect(single_b.len + fake_i8_w3 <= blob.len);
    var s_descs: [1]abi.Hix2Hi2ExpertDesc = undefined;
    try fillExpertDescsFromBlob(single_b, 0x2000_0000, &s_descs, null, null);
    try std.testing.expectEqual(@as(u64, 0), s_descs[0].w_i3_i8_va);
    try std.testing.expectEqual(@as(u64, 0), s_descs[0].w_i4_i8_va);
    try std.testing.expectEqual(@as(u64, 0), s_descs[0].w_i2_i8_va);
    try std.testing.expect(s_descs[0].row_scale_i8_va != 0);
    const s_rec: *const Hi2BlobExpertRecord = @ptrCast(@alignCast(single_b.ptr + @sizeOf(Hi2BlobHeader)));
    const s_rsi8: [*]const f32 = @ptrCast(@alignCast(single_b.ptr + @as(usize, @intCast(s_rec.row_scale_i8_off))));
    try std.testing.expectEqualSlices(f32, rep.row_scale_i8, s_rsi8[0..r_total]);
    const sw4_single: [*]const u32 = @ptrCast(@alignCast(single_b.ptr + @as(usize, @intCast(s_rec.w_i4_off))));
    for (0..nw4 * sc4_p) |idx| {
        try std.testing.expectEqual(sw4[idx], sw4_single[idx]);
    }
    try std.testing.expect(!hi2BlobHasI8(single_b));
    try std.testing.expect(hi2BlobHasI8(blob));

    // Verify TP row-sharding and K-sharding always produce single-copy blobs with row_scale_i8 preserved.
    const row_single = try sliceRowShardedHi2Blob(allocator, blob, 1156, 1160, 4);
    defer allocator.free(row_single);
    try std.testing.expect(!hi2BlobHasI8(row_single));
    var rs_descs: [1]abi.Hix2Hi2ExpertDesc = undefined;
    try fillExpertDescsFromBlob(row_single, 0x3000_0000, &rs_descs, null, null);
    try std.testing.expectEqual(@as(u64, 0), rs_descs[0].w_i3_i8_va);
    try std.testing.expect(rs_descs[0].row_scale_i8_va != 0);

    const k_single = try sliceKShardedHi2Blob(allocator, blob, 1152, 4, 3);
    defer allocator.free(k_single);
    try std.testing.expect(!hi2BlobHasI8(k_single));
    try fillExpertDescsFromBlob(k_single, 0x4000_0000, &rs_descs, null, null);
    try std.testing.expectEqual(@as(u64, 0), rs_descs[0].w_i4_i8_va);
    try std.testing.expect(rs_descs[0].row_scale_i8_va != 0);
}

test "computeHotVocabIdsFromMarkovW1 ranks rows within vocab_size and excludes padding" {
    const allocator = std.testing.allocator;
    // 6 total rows (padded=6, vocab_size=5), cols=2.
    // Row 5 (padding) has huge weights and MUST be ignored; top-3 in 0..5 are {1, 3, 4} -> sorted ascending.
    const vals = [_]f16{
        0.1, 0.1, // row 0: 0.02
        2.0, 1.0, // row 1: 5.0
        0.2, 0.2, // row 2: 0.08
        1.5, 1.5, // row 3: 4.5
        3.0, 0.0, // row 4: 9.0
        99.0, 99.0, // row 5: padding >= vocab_size
    };
    var bits: [vals.len]u16 = undefined;
    for (vals, 0..) |v, i| bits[i] = @bitCast(v);

    const hot = try computeHotVocabIdsFromMarkovW1(allocator, &bits, 2, 5, 3);
    defer allocator.free(hot);
    try std.testing.expectEqualSlices(u32, &.{ 1, 3, 4 }, hot);
}
