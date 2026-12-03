const std = @import("std");
const linux = std.os.linux;
const abi = @import("abi");
const st = @import("safetensors.zig");
const hi2 = @import("hi2_repack.zig");

pub const PACK_MAGIC: [8]u8 = "HIX2PACK".*;
pub const PACK_VERSION: u32 = 1;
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

fn writeAllFd(fd: linux.fd_t, buf: []const u8) !void {
    var off: usize = 0;
    while (off < buf.len) {
        const rc = linux.write(fd, buf[off..].ptr, buf.len - off);
        if (linux.errno(rc) != .SUCCESS) return error.WriteFailed;
        const wrote: usize = rc;
        if (wrote == 0) return error.WriteFailed;
        off += wrote;
    }
}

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

pub fn bf16BitsToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub fn bf16BitsToF16Bits(b: u16) u16 {
    const f: f32 = bf16BitsToF32(b);
    const h: f16 = @floatCast(f);
    return @bitCast(h);
}

pub fn bf16BytesToF16(allocator: std.mem.Allocator, src_bytes: []const u8) ![]u16 {
    if ((src_bytes.len % 2) != 0) return error.LengthMismatch;
    const n = src_bytes.len / 2;
    const out = try allocator.alloc(u16, n);
    for (0..n) |i| {
        const b = std.mem.readInt(u16, src_bytes[i * 2 ..][0..2], .little);
        out[i] = bf16BitsToF16Bits(b);
    }
    return out;
}

pub fn bf16BytesToF32(allocator: std.mem.Allocator, src_bytes: []const u8) ![]f32 {
    if ((src_bytes.len % 2) != 0) return error.LengthMismatch;
    const n = src_bytes.len / 2;
    const out = try allocator.alloc(f32, n);
    for (0..n) |i| {
        const b = std.mem.readInt(u16, src_bytes[i * 2 ..][0..2], .little);
        out[i] = bf16BitsToF32(b);
    }
    return out;
}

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
