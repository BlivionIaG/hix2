const std = @import("std");
const linux = std.os.linux;
const abi = @import("abi");
const util = @import("util");
const hal = @import("../hal/hal.zig");
const hi2 = @import("../loader/hi2_repack.zig");
const hi2_blob = @import("../loader/hi2_blob.zig");
const vpage = @import("vpage.zig");

pub const Inkling2OffloadConfig = struct {
    dev_idx: u32 = 0,
    vram_kind: hal.MemKind = .device_cached,
    vram_budget_mb: usize = 0,
    ram_budget_mb: usize = 0,
    vram_slots_per_layer: usize = 0,
    ram_slots_per_layer: usize = 0,
    disk_path: ?[]const u8 = null,
    layer_weights: ?[]const f32 = null,
    min_slots_per_layer: usize = 8,
};

pub const Inkling2OffloadStats = struct {
    hits_vram: u64 = 0,
    misses_h2d: u64 = 0,
    prefetches_issued: u64 = 0,
    lookahead_hits: u64 = 0,
    evictions_clean: u64 = 0,
    evictions_dirty_d2h: u64 = 0,
    bytes_h2d: u64 = 0,
    bytes_disk_read: u64 = 0,
};

const SliceRelMeta = struct {
    w_i3_copy_len: usize,
    w_i4_copy_len: usize,
    w_i2_copy_len: usize,
    row_scale_copy_len: usize,
    row_id_copy_len: usize,
    inv_col_scale_copy_len: usize,
    cb2_copy_len: usize,
    cb4_copy_len: usize,
    row_scale_i8_copy_len: usize,

    w_i3_rel: u64,
    w_i4_rel: u64,
    w_i2_rel: u64,
    row_scale_rel: u64,
    row_id_rel: u64,
    inv_col_scale_rel: u64,
    cb2_rel: u64,
    cb4_rel: u64,
    row_scale_i8_rel: u64,
    total_bytes: usize,

    w_i3_src_off: usize,
    w_i4_src_off: usize,
    w_i2_src_off: usize,
    row_scale_src_off: usize,
    row_id_src_off: usize,
    inv_col_scale_src_off: usize,
    cb2_src_off: usize,
    cb4_src_off: usize,
    row_scale_i8_src_off: usize,

    cb3_pack: [4]u32,
    cb2_i8: u32,
    cb3_i8: [2]u32,
    cb4_i8: [4]u32,
    r_total: u32,
    c3: u32,
    c4: u32,
    c2: u32,
    k_pad: u32,

    fn checkSlice(blob_len: usize, off: u64, len: usize) !usize {
        if (len == 0) return 0;
        if (off == 0) return error.InvalidBlob;
        const off_u: usize = std.math.cast(usize, off) orelse return error.InvalidBlob;
        if (off_u + len > blob_len) return error.InvalidBlob;
        return off_u;
    }

    fn parse(blob_bytes: []const u8, rec: hi2_blob.Hi2BlobExpertRecord, base_rel: u64) !SliceRelMeta {
        if (rec.k_pad == 0 or (rec.k_pad % abi.HIX2_TILE) != 0) return error.InvalidKAlignment;
        const k_pad: usize = rec.k_pad;
        const c3_p: usize = (rec.c3 + 3) & ~@as(usize, 3);
        const c4_p: usize = (rec.c4 + 3) & ~@as(usize, 3);
        const c2_p: usize = (rec.c2 + 3) & ~@as(usize, 3);

        const w3_len: usize = if (rec.w_i3_off != 0 and rec.c3 > 0) (k_pad / 32) * 3 * c3_p * 4 else 0;
        const w4_len: usize = if (rec.w_i4_off != 0 and rec.c4 > 0) (k_pad / 8) * c4_p * 4 else 0;
        const w2_len: usize = if (rec.w_i2_off != 0 and rec.c2 > 0) (k_pad / 16) * c2_p * 4 else 0;
        const rs_len: usize = if (rec.row_scale_off != 0 and rec.r_total > 0) @as(usize, rec.r_total) * @sizeOf(u16) else 0;
        const rid_len: usize = if (rec.row_id_off != 0 and rec.r_total > 0) @as(usize, rec.r_total) * @sizeOf(u16) else 0;
        const ics_len: usize = if (rec.has_inv_col_scale != 0 and rec.inv_col_scale_off != 0) k_pad * @sizeOf(u16) else 0;
        const cb2_len: usize = if (rec.cb2_off != 0) 4 * @sizeOf(u16) else 0;
        const cb4_len: usize = if (rec.cb4_off != 0) 16 * @sizeOf(u16) else 0;
        const rsi8_len: usize = if (rec.row_scale_i8_off != 0 and rec.r_total > 0) @as(usize, rec.r_total) * @sizeOf(f32) else 0;

        const w3_src = try checkSlice(blob_bytes.len, rec.w_i3_off, w3_len);
        const w4_src = try checkSlice(blob_bytes.len, rec.w_i4_off, w4_len);
        const w2_src = try checkSlice(blob_bytes.len, rec.w_i2_off, w2_len);
        const rs_src = try checkSlice(blob_bytes.len, rec.row_scale_off, rs_len);
        const rid_src = try checkSlice(blob_bytes.len, rec.row_id_off, rid_len);
        const ics_src = try checkSlice(blob_bytes.len, rec.inv_col_scale_off, ics_len);
        const cb2_src = try checkSlice(blob_bytes.len, rec.cb2_off, cb2_len);
        const cb4_src = try checkSlice(blob_bytes.len, rec.cb4_off, cb4_len);
        const rsi8_src = try checkSlice(blob_bytes.len, rec.row_scale_i8_off, rsi8_len);

        var cur: u64 = 0;
        const allocRel = struct {
            fn go(base: u64, c: *u64, len: usize) u64 {
                if (len == 0) return 0;
                const rel = base + c.*;
                c.* += std.mem.alignForward(u64, @intCast(len), 64);
                return rel;
            }
        }.go;

        const w3_rel = allocRel(base_rel, &cur, w3_len);
        const w4_rel = allocRel(base_rel, &cur, w4_len);
        const w2_rel = allocRel(base_rel, &cur, w2_len);
        const rs_rel = allocRel(base_rel, &cur, rs_len);
        const rid_rel = allocRel(base_rel, &cur, rid_len);
        const ics_rel = allocRel(base_rel, &cur, ics_len);
        const cb2_rel = allocRel(base_rel, &cur, cb2_len);
        const cb4_rel = allocRel(base_rel, &cur, cb4_len);
        const rsi8_rel = allocRel(base_rel, &cur, rsi8_len);

        return .{
            .w_i3_copy_len = w3_len,
            .w_i4_copy_len = w4_len,
            .w_i2_copy_len = w2_len,
            .row_scale_copy_len = rs_len,
            .row_id_copy_len = rid_len,
            .inv_col_scale_copy_len = ics_len,
            .cb2_copy_len = cb2_len,
            .cb4_copy_len = cb4_len,
            .row_scale_i8_copy_len = rsi8_len,
            .w_i3_rel = w3_rel,
            .w_i4_rel = w4_rel,
            .w_i2_rel = w2_rel,
            .row_scale_rel = rs_rel,
            .row_id_rel = rid_rel,
            .inv_col_scale_rel = ics_rel,
            .cb2_rel = cb2_rel,
            .cb4_rel = cb4_rel,
            .row_scale_i8_rel = rsi8_rel,
            .total_bytes = @intCast(cur),
            .w_i3_src_off = w3_src,
            .w_i4_src_off = w4_src,
            .w_i2_src_off = w2_src,
            .row_scale_src_off = rs_src,
            .row_id_src_off = rid_src,
            .inv_col_scale_src_off = ics_src,
            .cb2_src_off = cb2_src,
            .cb4_src_off = cb4_src,
            .row_scale_i8_src_off = rsi8_src,
            .cb3_pack = rec.cb3_pack,
            .cb2_i8 = rec.cb2_i8,
            .cb3_i8 = rec.cb3_i8,
            .cb4_i8 = rec.cb4_i8,
            .r_total = rec.r_total,
            .c3 = rec.c3,
            .c4 = rec.c4,
            .c2 = rec.c2,
            .k_pad = rec.k_pad,
        };
    }

    fn copyIntoSlab(self: *const SliceRelMeta, dst_slab: []u8, blob_bytes: []const u8) void {
        const cp = struct {
            fn go(dst: []u8, rel: u64, src: []const u8, src_off: usize, len: usize) void {
                if (len == 0) return;
                @memcpy(dst[@intCast(rel)..][0..len], src[src_off..][0..len]);
            }
        }.go;
        cp(dst_slab, self.w_i3_rel, blob_bytes, self.w_i3_src_off, self.w_i3_copy_len);
        cp(dst_slab, self.w_i4_rel, blob_bytes, self.w_i4_src_off, self.w_i4_copy_len);
        cp(dst_slab, self.w_i2_rel, blob_bytes, self.w_i2_src_off, self.w_i2_copy_len);
        cp(dst_slab, self.row_scale_rel, blob_bytes, self.row_scale_src_off, self.row_scale_copy_len);
        cp(dst_slab, self.row_id_rel, blob_bytes, self.row_id_src_off, self.row_id_copy_len);
        cp(dst_slab, self.inv_col_scale_rel, blob_bytes, self.inv_col_scale_src_off, self.inv_col_scale_copy_len);
        cp(dst_slab, self.cb2_rel, blob_bytes, self.cb2_src_off, self.cb2_copy_len);
        cp(dst_slab, self.cb4_rel, blob_bytes, self.cb4_src_off, self.cb4_copy_len);
        cp(dst_slab, self.row_scale_i8_rel, blob_bytes, self.row_scale_i8_src_off, self.row_scale_i8_copy_len);
    }

    fn toDesc(self: *const SliceRelMeta, slot_va: u64) abi.Hix2Hi2ExpertDesc {
        return .{
            .w_i3_va = if (self.w_i3_copy_len > 0) slot_va + self.w_i3_rel else 0,
            .w_i4_va = if (self.w_i4_copy_len > 0) slot_va + self.w_i4_rel else 0,
            .w_i2_va = if (self.w_i2_copy_len > 0) slot_va + self.w_i2_rel else 0,
            .row_scale_va = if (self.row_scale_copy_len > 0) slot_va + self.row_scale_rel else 0,
            .row_id_va = if (self.row_id_copy_len > 0) slot_va + self.row_id_rel else 0,
            .inv_col_scale_va = if (self.inv_col_scale_copy_len > 0) slot_va + self.inv_col_scale_rel else 0,
            .cb2_va = if (self.cb2_copy_len > 0) slot_va + self.cb2_rel else 0,
            .cb4_va = if (self.cb4_copy_len > 0) slot_va + self.cb4_rel else 0,
            .w_i3_i8_va = 0,
            .w_i4_i8_va = 0,
            .w_i2_i8_va = 0,
            .row_scale_i8_va = if (self.row_scale_i8_copy_len > 0) slot_va + self.row_scale_i8_rel else 0,
            .cb3_pack = self.cb3_pack,
            .cb2_i8 = self.cb2_i8,
            .cb3_i8 = self.cb3_i8,
            .cb4_i8 = self.cb4_i8,
            .r_total = self.r_total,
            .c3 = self.c3,
            .c4 = self.c4,
            .c2 = self.c2,
            .k_pad = self.k_pad,
        };
    }
};

pub const ExpertRelMeta = struct {
    w13: SliceRelMeta,
    w3: ?SliceRelMeta,
    w2: SliceRelMeta,

    pub fn makeDescW13(self: *const ExpertRelMeta, slot_va: u64) abi.Hix2Hi2ExpertDesc {
        return self.w13.toDesc(slot_va);
    }

    pub fn makeDescW3(self: *const ExpertRelMeta, slot_va: u64) ?abi.Hix2Hi2ExpertDesc {
        return if (self.w3) |*m3| m3.toDesc(slot_va) else null;
    }

    pub fn makeDescW2(self: *const ExpertRelMeta, slot_va: u64) abi.Hix2Hi2ExpertDesc {
        return self.w2.toDesc(slot_va);
    }
};

pub const LayerExpertPool = struct {
    pool: vpage.VirtualPagePool,
    metas: []ExpertRelMeta,
    cached_slot_va: []u64,
    descs_w13_buf: ?hal.GpuBuf = null,
    descs_w13_offset: usize = 0,
    descs_w3_buf: ?hal.GpuBuf = null,
    descs_w3_offset: usize = 0,
    descs_w2_buf: ?hal.GpuBuf = null,
    descs_w2_offset: usize = 0,
    emu_descs_w13: ?[]abi.Hix2Hi2ExpertDesc = null,
    emu_descs_w3: ?[]abi.Hix2Hi2ExpertDesc = null,
    emu_descs_w2: ?[]abi.Hix2Hi2ExpertDesc = null,
    pinned_eids: std.ArrayList(u32) = .empty,
    prefetched_eids: std.ArrayList(u32) = .empty,
};

var inkling2_tmp_seq: std.atomic.Value(u32) = std.atomic.Value(u32).init(0);

/// 3-tier MoE Expert Weight Pager (VRAM slot pool <-> Pinned Host RAM <-> Disk)
/// for Inkling-2-Mini HI2 v4.1 experts (`HI2BLOB1`), built on `VirtualPagePool`
/// + `allocateLayerSlots` knapsack allocation.
/// Patches device `Hix2Hi2ExpertDesc` descriptor tables (`w1/w13`, optional `w3`, `w2`)
/// on slot moves so compute kernels require zero ABI changes and stay bit-exact.
pub const Inkling2ExpertPager = struct {
    allocator: std.mem.Allocator,
    device: ?hal.DeviceHAL,
    q_copy: ?hal.QueueHandle,
    dev_idx: u32,
    num_layers: usize,
    num_experts: usize,
    has_split_w3: bool,
    layers: []LayerExpertPool,
    disk_fd: ?linux.fd_t = null,
    owns_disk_fd: bool = false,
    owned_disk_path_z: ?[:0]u8 = null,
    disk_next_off: u64 = 0,
    lookahead_hits: u64 = 0,
    lookahead_prefetches: u64 = 0,

    fn validateBlobHeader(blob_bytes: []const u8) !*const hi2_blob.Hi2BlobHeader {
        if (blob_bytes.len < @sizeOf(hi2_blob.Hi2BlobHeader)) return error.InvalidBlob;
        const hdr: *const hi2_blob.Hi2BlobHeader = @ptrCast(@alignCast(blob_bytes.ptr));
        if (!std.mem.eql(u8, &hdr.magic, &hi2_blob.HI2_BLOB_MAGIC) or hdr.num_experts == 0) {
            return error.InvalidBlobMagic;
        }
        const recs_end = @sizeOf(hi2_blob.Hi2BlobHeader) + @as(usize, hdr.num_experts) * @sizeOf(hi2_blob.Hi2BlobExpertRecord);
        if (blob_bytes.len < recs_end) return error.InvalidBlob;
        return hdr;
    }

    pub fn initFromBlobs(
        allocator: std.mem.Allocator,
        device: ?hal.DeviceHAL,
        q_copy: ?hal.QueueHandle,
        w13_blobs: []const []const u8,
        w3_blobs: ?[]const []const u8,
        w2_blobs: []const []const u8,
        cfg: Inkling2OffloadConfig,
    ) !Inkling2ExpertPager {
        if (w13_blobs.len == 0 or w13_blobs.len != w2_blobs.len) return error.InvalidArgs;
        if (w3_blobs) |b3s| {
            if (b3s.len != w13_blobs.len) return error.LengthMismatch;
        }
        if (device != null and q_copy == null) return error.InvalidGpu;

        const n_layers = w13_blobs.len;
        const has_split_w3 = (w3_blobs != null);
        var n_exp: usize = 0;

        const all_metas = try allocator.alloc([]ExpertRelMeta, n_layers);
        defer {
            for (all_metas) |m| allocator.free(m);
            allocator.free(all_metas);
        }
        @memset(all_metas, &.{});

        const page_bytes_per_layer = try allocator.alloc(usize, n_layers);
        defer allocator.free(page_bytes_per_layer);

        for (0..n_layers) |l| {
            const b13 = w13_blobs[l];
            const b2 = w2_blobs[l];
            const h13 = try validateBlobHeader(b13);
            const h2 = try validateBlobHeader(b2);
            if (h13.num_experts != h2.num_experts) return error.InvalidBlobMagic;
            if (w3_blobs) |b3s| {
                const h3 = try validateBlobHeader(b3s[l]);
                if (h3.num_experts != h13.num_experts) return error.InvalidBlobMagic;
            }
            if (l == 0) {
                n_exp = h13.num_experts;
            } else if (h13.num_experts != n_exp) {
                return error.LengthMismatch;
            }

            const recs13: [*]const hi2_blob.Hi2BlobExpertRecord = @ptrCast(@alignCast(b13.ptr + @sizeOf(hi2_blob.Hi2BlobHeader)));
            const recs2: [*]const hi2_blob.Hi2BlobExpertRecord = @ptrCast(@alignCast(b2.ptr + @sizeOf(hi2_blob.Hi2BlobHeader)));
            const recs3_opt: ?[*]const hi2_blob.Hi2BlobExpertRecord = if (w3_blobs) |b3s|
                @ptrCast(@alignCast(b3s[l].ptr + @sizeOf(hi2_blob.Hi2BlobHeader)))
            else
                null;

            const metas_l = try allocator.alloc(ExpertRelMeta, n_exp);
            all_metas[l] = metas_l;

            var max_slab_l: usize = 256;
            for (0..n_exp) |e| {
                const m13 = try SliceRelMeta.parse(b13, recs13[e], 0);
                var cursor: u64 = std.mem.alignForward(u64, m13.total_bytes, 64);
                var m3_opt: ?SliceRelMeta = null;
                if (recs3_opt) |recs3| {
                    const m3 = try SliceRelMeta.parse(w3_blobs.?[l], recs3[e], cursor);
                    m3_opt = m3;
                    cursor = std.mem.alignForward(u64, cursor + m3.total_bytes, 64);
                }
                const m2 = try SliceRelMeta.parse(b2, recs2[e], cursor);
                metas_l[e] = .{ .w13 = m13, .w3 = m3_opt, .w2 = m2 };
                max_slab_l = @max(max_slab_l, @as(usize, @intCast(cursor)) + m2.total_bytes);
            }
            page_bytes_per_layer[l] = std.mem.alignForward(usize, max_slab_l, 256);
        }

        // Compute non-uniform VRAM slot allocation via `vpage.allocateLayerSlots`.
        const min_floor = @min(n_exp, @max(@as(usize, 1), cfg.min_slots_per_layer));
        const vram_slots_per_layer = try allocator.alloc(usize, n_layers);
        defer allocator.free(vram_slots_per_layer);
        if (cfg.vram_slots_per_layer > 0) {
            @memset(vram_slots_per_layer, @min(n_exp, @max(min_floor, cfg.vram_slots_per_layer)));
        } else {
            var pb_sum: usize = 0;
            for (page_bytes_per_layer) |pb| pb_sum += pb;
            const avg_pb = @max(@as(usize, 256), pb_sum / n_layers);
            const budget_bytes = cfg.vram_budget_mb * 1024 * 1024;
            const raw_total_slots = @max(n_layers * min_floor, budget_bytes / avg_pb);
            const bonus_budget = raw_total_slots -| (n_layers * min_floor);

            const bonus_caps = try allocator.alloc(usize, n_layers);
            defer allocator.free(bonus_caps);
            const bonus_out = try allocator.alloc(usize, n_layers);
            defer allocator.free(bonus_out);
            const default_weights = try allocator.alloc(f32, n_layers);
            defer allocator.free(default_weights);
            for (0..n_layers) |l| {
                bonus_caps[l] = n_exp - min_floor;
                default_weights[l] = 1.0;
            }
            const weights = if (cfg.layer_weights) |lw| blk: {
                if (lw.len != n_layers) return error.LengthMismatch;
                break :blk lw;
            } else default_weights;

            vpage.allocateLayerSlots(bonus_budget, weights, bonus_caps, bonus_out);
            for (0..n_layers) |l| {
                vram_slots_per_layer[l] = min_floor + bonus_out[l];
            }
        }

        // Determine per-layer RAM slots & whether 3-tier Disk backing is needed.
        const ram_slots_per_layer = try allocator.alloc(usize, n_layers);
        defer allocator.free(ram_slots_per_layer);
        var need_disk = false;
        if (cfg.ram_slots_per_layer > 0) {
            for (0..n_layers) |l| {
                ram_slots_per_layer[l] = @min(n_exp, cfg.ram_slots_per_layer);
                if (ram_slots_per_layer[l] < n_exp) need_disk = true;
            }
        } else if (cfg.ram_budget_mb > 0) {
            var total_exp_bytes: usize = 0;
            for (page_bytes_per_layer) |pb| total_exp_bytes += pb * n_exp;
            const ram_budget_bytes = cfg.ram_budget_mb * 1024 * 1024;
            if (ram_budget_bytes < total_exp_bytes) {
                need_disk = true;
                var pb_sum: usize = 0;
                for (page_bytes_per_layer) |pb| pb_sum += pb;
                const avg_pb = @max(@as(usize, 256), pb_sum / n_layers);
                const per_l = @max(@as(usize, 1), (ram_budget_bytes / avg_pb) / n_layers);
                for (0..n_layers) |l| {
                    ram_slots_per_layer[l] = @min(n_exp, @max(per_l, @min(n_exp, vram_slots_per_layer[l])));
                }
            } else {
                @memset(ram_slots_per_layer, n_exp);
            }
        } else {
            @memset(ram_slots_per_layer, n_exp);
        }

        var disk_fd_opt: ?linux.fd_t = null;
        var owns_disk_fd = false;
        var path_z_opt: ?[:0]u8 = null;
        errdefer {
            if (owns_disk_fd) {
                if (disk_fd_opt) |fd| _ = linux.close(fd);
            }
            if (path_z_opt) |pz| {
                _ = linux.unlink(pz.ptr);
                allocator.free(pz);
            }
        }
        if (need_disk or cfg.disk_path != null) {
            const pz = if (cfg.disk_path) |dp|
                try allocator.allocSentinel(u8, dp.len, 0)
            else blk: {
                const pid: u32 = @intCast(linux.getpid());
                const seq = inkling2_tmp_seq.fetchAdd(1, .monotonic);
                break :blk try std.fmt.allocPrintSentinel(allocator, "/tmp/hix2_i2_moe_spill_{d}_{d}.bin", .{ pid, seq }, 0);
            };
            path_z_opt = pz;
            if (cfg.disk_path) |dp| @memcpy(pz, dp);
            const rc = linux.open(pz.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true, .CLOEXEC = true }, 0o600);
            if (linux.errno(rc) != .SUCCESS) return error.OpenFailed;
            disk_fd_opt = @intCast(rc);
            owns_disk_fd = true;
        }

        const layers = try allocator.alloc(LayerExpertPool, n_layers);
        errdefer allocator.free(layers);

        var inited_layers: usize = 0;
        errdefer {
            for (0..inited_layers) |li| {
                layers[li].pinned_eids.deinit(allocator);
                layers[li].prefetched_eids.deinit(allocator);
                allocator.free(layers[li].cached_slot_va);
                allocator.free(layers[li].metas);
                layers[li].pool.deinit();
            }
        }

        var disk_next_off: u64 = 0;
        for (0..n_layers) |l| {
            var pool = try vpage.VirtualPagePool.init(allocator, device, q_copy, .{
                .dev_idx = cfg.dev_idx,
                .page_bytes = page_bytes_per_layer[l],
                .num_pages = n_exp,
                .num_vram_slots = vram_slots_per_layer[l],
                .num_ram_slots = ram_slots_per_layer[l],
                .disk_fd = disk_fd_opt,
                .vram_kind = cfg.vram_kind,
            });
            errdefer pool.deinit();

            const owned_metas = try allocator.dupe(ExpertRelMeta, all_metas[l]);
            errdefer allocator.free(owned_metas);
            const cached_va = try allocator.alloc(u64, n_exp);
            errdefer allocator.free(cached_va);
            @memset(cached_va, 0);

            const stage_slab = if (disk_fd_opt != null) blk: {
                const sb = try allocator.alloc(u8, page_bytes_per_layer[l]);
                break :blk sb;
            } else null;
            defer if (stage_slab) |sb| allocator.free(sb);

            for (0..n_exp) |e| {
                const em = &owned_metas[e];
                if (disk_fd_opt) |dfd| {
                    const sb = stage_slab.?;
                    @memset(sb, 0);
                    em.w13.copyIntoSlab(sb, w13_blobs[l]);
                    if (em.w3) |*m3| m3.copyIntoSlab(sb, w3_blobs.?[l]);
                    em.w2.copyIntoSlab(sb, w2_blobs[l]);
                    try vpage.pwriteExactFd(dfd, sb, disk_next_off);
                    pool.bindDiskPage(@intCast(e), disk_next_off);
                    disk_next_off += page_bytes_per_layer[l];
                    if (pool.ram_free_len > 0) {
                        const rs = try pool.allocRamSlot();
                        @memcpy(pool.ramSlotSlice(rs).?, sb);
                        pool.bindRamPage(@intCast(e), rs, false);
                    }
                } else {
                    const rs = try pool.allocRamSlot();
                    const dst = pool.ramSlotSlice(rs).?;
                    @memset(dst, 0);
                    em.w13.copyIntoSlab(dst, w13_blobs[l]);
                    if (em.w3) |*m3| m3.copyIntoSlab(dst, w3_blobs.?[l]);
                    em.w2.copyIntoSlab(dst, w2_blobs[l]);
                    pool.bindRamPage(@intCast(e), rs, false);
                }
            }

            layers[l] = .{
                .pool = pool,
                .metas = owned_metas,
                .cached_slot_va = cached_va,
            };
            inited_layers = l + 1;
        }

        return .{
            .allocator = allocator,
            .device = device,
            .q_copy = q_copy,
            .dev_idx = cfg.dev_idx,
            .num_layers = n_layers,
            .num_experts = n_exp,
            .has_split_w3 = has_split_w3,
            .layers = layers,
            .disk_fd = disk_fd_opt,
            .owns_disk_fd = owns_disk_fd,
            .owned_disk_path_z = path_z_opt,
            .disk_next_off = disk_next_off,
        };
    }

    pub fn deinit(self: *Inkling2ExpertPager) void {
        for (self.layers) |*lp| {
            lp.pinned_eids.deinit(self.allocator);
            lp.prefetched_eids.deinit(self.allocator);
            self.allocator.free(lp.cached_slot_va);
            self.allocator.free(lp.metas);
            lp.pool.deinit();
        }
        self.allocator.free(self.layers);
        if (self.owns_disk_fd) {
            if (self.disk_fd) |fd| _ = linux.close(fd);
        }
        if (self.owned_disk_path_z) |pz| {
            _ = linux.unlink(pz.ptr);
            self.allocator.free(pz);
        }
    }

    pub fn attachLayerDescTables(
        self: *Inkling2ExpertPager,
        layer_idx: usize,
        w13_buf: hal.GpuBuf,
        w13_off: usize,
        w3_buf: ?hal.GpuBuf,
        w3_off: usize,
        w2_buf: hal.GpuBuf,
        w2_off: usize,
    ) void {
        const lp = &self.layers[layer_idx];
        lp.descs_w13_buf = w13_buf;
        lp.descs_w13_offset = w13_off;
        lp.descs_w3_buf = w3_buf;
        lp.descs_w3_offset = w3_off;
        lp.descs_w2_buf = w2_buf;
        lp.descs_w2_offset = w2_off;
    }

    pub fn attachHostEmuDescs(
        self: *Inkling2ExpertPager,
        layer_idx: usize,
        w13_descs: []abi.Hix2Hi2ExpertDesc,
        w3_descs: ?[]abi.Hix2Hi2ExpertDesc,
        w2_descs: []abi.Hix2Hi2ExpertDesc,
    ) void {
        const lp = &self.layers[layer_idx];
        lp.emu_descs_w13 = w13_descs;
        lp.emu_descs_w3 = w3_descs;
        lp.emu_descs_w2 = w2_descs;
    }

    pub fn layerVramSlots(self: *const Inkling2ExpertPager, layer_idx: usize) usize {
        return self.layers[layer_idx].pool.cfg.num_vram_slots;
    }

    pub fn unpinLayer(self: *Inkling2ExpertPager, layer_idx: usize) void {
        const lp = &self.layers[layer_idx];
        for (lp.pinned_eids.items) |eid| {
            lp.pool.unpin(eid);
        }
        lp.pinned_eids.clearRetainingCapacity();
    }

    pub fn unpinAllLayers(self: *Inkling2ExpertPager) void {
        for (0..self.num_layers) |l| self.unpinLayer(l);
    }

    fn containsU32(haystack: []const u32, needle: u32) bool {
        for (haystack) |v| {
            if (v == needle) return true;
        }
        return false;
    }

    const LastDescWrite = struct {
        buf: hal.GpuBuf,
        off: usize,
        word: [4]u8,
    };

    fn writeDescTable(
        dev: hal.DeviceHAL,
        buf: hal.GpuBuf,
        off: usize,
        bytes: []const u8,
        last_write: *?LastDescWrite,
    ) !void {
        if (buf.host_ptr) |hp| {
            @memcpy(hp[off .. off + bytes.len], bytes);
            if (bytes.len >= 4) {
                last_write.* = .{ .buf = buf, .off = off, .word = bytes[0..4].* };
            } else {
                try dev.copyH2D(buf, off, bytes);
            }
        } else {
            try dev.copyH2D(buf, off, bytes);
        }
    }

    fn flushDescBar(dev_opt: ?hal.DeviceHAL, last_write: ?LastDescWrite) !void {
        if (last_write) |lw| {
            if (dev_opt) |dev| {
                // Single trailing 4-byte copyH2D emits sfence + BAR readback AND bumps
                // KfdAql.host_write_gen so the next compute dispatch acquires .system (L2 inv).
                try dev.copyH2D(lw.buf, lw.off, &lw.word);
            }
        }
    }

    /// Guarantees every deduplicated expert in `expert_ids` is pinned in VRAM for `layer_idx`,
    /// synchronized via a hardware cross-queue barrier on `q_compute`, with device `descs` patched.
    pub fn prepareLayerExperts(
        self: *Inkling2ExpertPager,
        layer_idx: usize,
        expert_ids: []const u32,
        q_compute: ?hal.QueueHandle,
    ) !void {
        const lp = &self.layers[layer_idx];
        self.unpinLayer(layer_idx);
        errdefer self.unpinLayer(layer_idx);

        for (expert_ids) |eid| {
            if (eid >= self.num_experts) return error.InvalidExpertId;
            if (containsU32(lp.pinned_eids.items, eid)) continue;
            if (lp.pinned_eids.items.len >= lp.pool.cfg.num_vram_slots) return error.TooManyActiveExperts;
            lp.pool.pin(eid);
            try lp.pinned_eids.append(self.allocator, eid);
            if (containsU32(lp.prefetched_eids.items, eid)) {
                self.lookahead_hits += 1;
            }
        }
        lp.prefetched_eids.clearRetainingCapacity();

        const n_pin = lp.pinned_eids.items.len;
        if (n_pin == 0) return;

        var stack_vas: [128]u64 = undefined;
        const heap_vas: ?[]u64 = if (n_pin > stack_vas.len) try self.allocator.alloc(u64, n_pin) else null;
        defer if (heap_vas) |hv| self.allocator.free(hv);
        const slot_vas = if (heap_vas) |hv| hv else stack_vas[0..n_pin];

        try lp.pool.ensureManyResident(lp.pinned_eids.items, q_compute, slot_vas);

        const desc_sz = @sizeOf(abi.Hix2Hi2ExpertDesc);
        var last_write: ?LastDescWrite = null;
        for (lp.pinned_eids.items, 0..) |eid, i| {
            const slot_va = slot_vas[i];
            if (lp.cached_slot_va[eid] == slot_va) continue;
            const d13 = lp.metas[eid].makeDescW13(slot_va);
            const d3_opt = lp.metas[eid].makeDescW3(slot_va);
            const d2 = lp.metas[eid].makeDescW2(slot_va);
            if (self.device) |dev| {
                if (lp.descs_w13_buf) |b13| {
                    const off = lp.descs_w13_offset + @as(usize, eid) * desc_sz;
                    try writeDescTable(dev, b13, off, std.mem.asBytes(&d13), &last_write);
                }
                if (d3_opt) |d3| {
                    if (lp.descs_w3_buf) |b3| {
                        const off = lp.descs_w3_offset + @as(usize, eid) * desc_sz;
                        try writeDescTable(dev, b3, off, std.mem.asBytes(&d3), &last_write);
                    }
                }
                if (lp.descs_w2_buf) |b2| {
                    const off = lp.descs_w2_offset + @as(usize, eid) * desc_sz;
                    try writeDescTable(dev, b2, off, std.mem.asBytes(&d2), &last_write);
                }
            } else {
                if (lp.emu_descs_w13) |e13| e13[eid] = d13;
                if (d3_opt) |d3| {
                    if (lp.emu_descs_w3) |e3| e3[eid] = d3;
                }
                if (lp.emu_descs_w2) |e2| e2[eid] = d2;
            }
            lp.cached_slot_va[eid] = slot_va;
        }
        try flushDescBar(self.device, last_write);
    }

    /// Advisory lookahead H2D prefetch for predicted `layer_idx` experts on `q_copy`.
    /// Never pins or alters computation results.
    pub fn prefetchLayerExperts(
        self: *Inkling2ExpertPager,
        layer_idx: usize,
        pred_ids: []const u32,
    ) !void {
        const lp = &self.layers[layer_idx];
        self.unpinLayer(layer_idx);
        lp.prefetched_eids.clearRetainingCapacity();

        for (pred_ids) |eid| {
            if (eid >= self.num_experts) continue;
            if (containsU32(lp.prefetched_eids.items, eid)) continue;
            if (lp.prefetched_eids.items.len >= lp.pool.cfg.num_vram_slots) break;
            try lp.prefetched_eids.append(self.allocator, eid);
        }
        const started_n = try lp.pool.prefetchManyH2D(lp.prefetched_eids.items);
        self.lookahead_prefetches += started_n;
    }

    pub fn snapshotStats(self: *const Inkling2ExpertPager) Inkling2OffloadStats {
        var s = Inkling2OffloadStats{ .lookahead_hits = self.lookahead_hits };
        for (self.layers) |lp| {
            s.hits_vram += lp.pool.stats.hits_vram;
            s.misses_h2d += lp.pool.stats.misses_h2d;
            s.prefetches_issued += lp.pool.stats.prefetches_issued;
            s.evictions_clean += lp.pool.stats.evictions_clean;
            s.evictions_dirty_d2h += lp.pool.stats.evictions_dirty_d2h;
            s.bytes_h2d += lp.pool.stats.bytes_h2d;
            s.bytes_disk_read += lp.pool.stats.bytes_disk_read;
        }
        return s;
    }
};

fn buildTestHi2Blob(
    allocator: std.mem.Allocator,
    n_exp: usize,
    r_total: u32,
    k_pad: u32,
    tag: u32,
    with_legacy_i8: bool,
) ![]align(64) u8 {
    const reps = try allocator.alloc(hi2.RepackedSlice, n_exp);
    var inited: usize = 0;
    defer {
        for (reps[0..inited]) |*rp| rp.deinit();
        allocator.free(reps);
    }

    const row_nbits = try allocator.alloc(u8, r_total);
    defer allocator.free(row_nbits);
    for (row_nbits, 0..) |*nb, r| {
        nb.* = switch (r % 3) {
            0 => 3,
            1 => 4,
            else => 2,
        };
    }

    const co = try allocator.alloc(u32, r_total + 1);
    defer allocator.free(co);
    var tot_w: usize = 0;
    for (row_nbits, 0..) |nb, r| {
        co[r] = @intCast(tot_w);
        tot_w += try hi2.rowWordsV4(k_pad, nb);
    }
    co[r_total] = @intCast(tot_w);

    const codes = try allocator.alloc(u32, tot_w);
    defer allocator.free(codes);
    const rs = try allocator.alloc(u16, r_total);
    defer allocator.free(rs);
    const cs = try allocator.alloc(u16, k_pad);
    defer allocator.free(cs);
    for (cs) |*v| v.* = @bitCast(@as(f16, 1.0));

    for (0..n_exp) |e| {
        for (codes, 0..) |*cw, i| {
            const x = (@as(u32, @intCast(i)) +% @as(u32, @intCast(e * 41)) +% tag) *% 0x9E37_79B9;
            cw.* = x & 0x7777_7777;
        }
        for (rs, 0..) |*rv, r| {
            const val: f32 = @as(f32, @floatFromInt(r + e * 3 + 1)) * 0.01;
            rv.* = @bitCast(@as(f16, @floatCast(val)));
        }
        reps[e] = try hi2.repackHi2Slice(allocator, .{
            .r_total = r_total,
            .k_pad = k_pad,
            .codes = codes,
            .code_off = co,
            .row_scale = rs,
            .row_nbits = row_nbits,
            .col_scale = cs,
        });
        inited = e + 1;
    }

    const hdr_total = std.mem.alignForward(usize, @sizeOf(hi2_blob.Hi2BlobHeader) + n_exp * @sizeOf(hi2_blob.Hi2BlobExpertRecord), 128);
    var total_bytes: usize = hdr_total;
    for (0..n_exp) |e| {
        const rep = &reps[e];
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
            if (with_legacy_i8) std.mem.sliceAsBytes(rep.w_i4).len else 0,
        };
        for (lens) |ln| {
            if (ln > 0) total_bytes += std.mem.alignForward(usize, ln, 64);
        }
    }
    total_bytes = std.mem.alignForward(usize, total_bytes, 128);

    const blob = try allocator.alignedAlloc(u8, .fromByteUnits(64), total_bytes);
    errdefer allocator.free(blob);
    @memset(blob, 0);

    const hp: *hi2_blob.Hi2BlobHeader = @ptrCast(blob.ptr);
    hp.* = .{ .num_experts = @intCast(n_exp) };
    const recs: [*]hi2_blob.Hi2BlobExpertRecord = @ptrCast(@alignCast(blob.ptr + @sizeOf(hi2_blob.Hi2BlobHeader)));
    var cursor: u64 = hdr_total;

    const append64 = struct {
        fn go(dst: []u8, cur: *u64, src: []const u8) u64 {
            if (src.len == 0) return 0;
            const off = cur.*;
            @memcpy(dst[@intCast(off)..][0..src.len], src);
            cur.* += std.mem.alignForward(u64, @intCast(src.len), 64);
            return off;
        }
    }.go;

    for (0..n_exp) |e| {
        const rep = &reps[e];
        const fake_i8 = if (with_legacy_i8 and rep.w_i4.len > 0)
            append64(blob, &cursor, std.mem.sliceAsBytes(rep.w_i4))
        else
            0;
        recs[e] = .{
            .w_i3_off = append64(blob, &cursor, std.mem.sliceAsBytes(rep.w_i3)),
            .w_i4_off = append64(blob, &cursor, std.mem.sliceAsBytes(rep.w_i4)),
            .w_i2_off = append64(blob, &cursor, std.mem.sliceAsBytes(rep.w_i2)),
            .row_scale_off = append64(blob, &cursor, std.mem.sliceAsBytes(rep.row_scale_sorted)),
            .row_id_off = append64(blob, &cursor, std.mem.sliceAsBytes(rep.row_id)),
            .inv_col_scale_off = if (rep.inv_col_scale) |ics| append64(blob, &cursor, std.mem.sliceAsBytes(ics)) else 0,
            .cb2_off = append64(blob, &cursor, std.mem.sliceAsBytes(&rep.cb2)),
            .cb4_off = append64(blob, &cursor, std.mem.sliceAsBytes(&rep.cb4)),
            .w_i3_i8_off = 0,
            .w_i4_i8_off = fake_i8,
            .w_i2_i8_off = 0,
            .row_scale_i8_off = append64(blob, &cursor, std.mem.sliceAsBytes(rep.row_scale_i8)),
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
    return blob;
}

test "Inkling2ExpertPager 4-layer HI2BLOB1 knapsack slots + split w1/w3/w2 descriptor patching" {
    const allocator = std.testing.allocator;
    const n_layers: usize = 4;
    const n_exp: usize = 16;

    var w1_raw: [n_layers][]align(64) u8 = undefined;
    var w3_raw: [n_layers][]align(64) u8 = undefined;
    var w2_raw: [n_layers][]align(64) u8 = undefined;
    var w1_blobs: [n_layers][]const u8 = undefined;
    var w3_blobs: [n_layers][]const u8 = undefined;
    var w2_blobs: [n_layers][]const u8 = undefined;
    for (0..n_layers) |l| {
        w1_raw[l] = try buildTestHi2Blob(allocator, n_exp, 16, 128, @intCast(0x100 + l * 31), l == 0);
        w3_raw[l] = try buildTestHi2Blob(allocator, n_exp, 16, 128, @intCast(0x300 + l * 31), false);
        w2_raw[l] = try buildTestHi2Blob(allocator, n_exp, 16, 128, @intCast(0x500 + l * 31), false);
        w1_blobs[l] = w1_raw[l];
        w3_blobs[l] = w3_raw[l];
        w2_blobs[l] = w2_raw[l];
    }
    defer for (0..n_layers) |l| {
        allocator.free(w1_raw[l]);
        allocator.free(w3_raw[l]);
        allocator.free(w2_raw[l]);
    };

    const layer_wts = [_]f32{ 4.0, 2.0, 1.0, 1.0 };
    var pager = try Inkling2ExpertPager.initFromBlobs(allocator, null, null, &w1_blobs, &w3_blobs, &w2_blobs, .{
        .vram_slots_per_layer = 0,
        .vram_budget_mb = 0,
        .min_slots_per_layer = 4,
        .layer_weights = &layer_wts,
    });
    defer pager.deinit();

    for (0..n_layers) |l| {
        try std.testing.expectEqual(@as(usize, 4), pager.layerVramSlots(l));
    }

    var d1_emu: [n_layers][n_exp]abi.Hix2Hi2ExpertDesc = undefined;
    var d3_emu: [n_layers][n_exp]abi.Hix2Hi2ExpertDesc = undefined;
    var d2_emu: [n_layers][n_exp]abi.Hix2Hi2ExpertDesc = undefined;
    for (0..n_layers) |l| {
        pager.attachHostEmuDescs(l, &d1_emu[l], &d3_emu[l], &d2_emu[l]);
    }

    const active0 = [_]u32{ 0, 3, 7, 15 };
    try pager.prepareLayerExperts(0, &active0, null);
    for (active0) |eid| {
        const exp_va = pager.layers[0].pool.vramSlotVa(pager.layers[0].pool.entries[eid].vram_slot);
        try std.testing.expectEqual(exp_va, d1_emu[0][eid].w_i3_va);
        try std.testing.expect(d3_emu[0][eid].w_i3_va > d1_emu[0][eid].w_i3_va);
        try std.testing.expect(d2_emu[0][eid].w_i3_va > d3_emu[0][eid].w_i3_va);
        try std.testing.expectEqual(@as(u64, 0), d1_emu[0][eid].w_i4_i8_va);
        try std.testing.expect(d1_emu[0][eid].row_scale_i8_va != 0);
    }

    // SLRU pin guard check: trying to prepare >4 distinct experts in 4-slot layer returns TooManyActiveExperts
    try std.testing.expectError(error.TooManyActiveExperts, pager.prepareLayerExperts(0, &.{ 0, 1, 2, 3, 4 }, null));

    const active1 = [_]u32{ 1, 2, 4, 5 };
    try pager.prepareLayerExperts(0, &active1, null);
    const st = pager.snapshotStats();
    try std.testing.expect(st.misses_h2d >= 8);
    try std.testing.expect(st.evictions_clean >= 4);
    try std.testing.expectEqual(@as(u64, 0), st.evictions_dirty_d2h);
    pager.unpinAllLayers();
}

test "Inkling2ExpertPager 3-tier oversubscribed RAM + disk reload + lookahead hit + SLRU eviction" {
    const allocator = std.testing.allocator;
    const n_layers: usize = 2;
    const n_exp: usize = 16;

    var w13_raw: [n_layers][]align(64) u8 = undefined;
    var w2_raw: [n_layers][]align(64) u8 = undefined;
    var w13_blobs: [n_layers][]const u8 = undefined;
    var w2_blobs: [n_layers][]const u8 = undefined;
    for (0..n_layers) |l| {
        w13_raw[l] = try buildTestHi2Blob(allocator, n_exp, 32, 128, @intCast(0x900 + l * 19), false);
        w2_raw[l] = try buildTestHi2Blob(allocator, n_exp, 16, 128, @intCast(0xC00 + l * 19), false);
        w13_blobs[l] = w13_raw[l];
        w2_blobs[l] = w2_raw[l];
    }
    defer for (0..n_layers) |l| {
        allocator.free(w13_raw[l]);
        allocator.free(w2_raw[l]);
    };

    var pager = try Inkling2ExpertPager.initFromBlobs(allocator, null, null, &w13_blobs, null, &w2_blobs, .{
        .vram_slots_per_layer = 4,
        .ram_slots_per_layer = 6,
        .min_slots_per_layer = 4,
    });
    defer pager.deinit();

    var d13_emu: [n_layers][n_exp]abi.Hix2Hi2ExpertDesc = undefined;
    var d2_emu: [n_layers][n_exp]abi.Hix2Hi2ExpertDesc = undefined;
    for (0..n_layers) |l| pager.attachHostEmuDescs(l, &d13_emu[l], null, &d2_emu[l]);

    // Lookahead prefetch on layer 1 -> 100% hit on prepareLayerExperts(1, ...)
    try pager.prefetchLayerExperts(1, &.{ 12, 13, 14, 15 });
    try pager.prepareLayerExperts(1, &.{ 12, 13, 14, 15 }, null);

    // Touch {0,1,2,3} twice so SLRU promotes them to protected, then scan all remaining experts on layer 0
    try pager.prepareLayerExperts(0, &.{ 0, 1, 2, 3 }, null);
    try pager.prepareLayerExperts(0, &.{ 0, 1, 2, 3 }, null);
    try pager.prepareLayerExperts(0, &.{ 4, 5, 6, 7 }, null);
    try pager.prepareLayerExperts(0, &.{ 8, 9, 10, 11 }, null);
    try pager.prepareLayerExperts(0, &.{ 12, 13, 14, 15 }, null);

    // Verify patched descriptor points to exact packed row_scale + positive row_scale_i8 for layer 0 expert 15!
    const rs_ptr: [*]const u16 = @ptrFromInt(d13_emu[0][15].row_scale_va);
    const rsi8_ptr: [*]const f32 = @ptrFromInt(d13_emu[0][15].row_scale_i8_va);
    const rid_ptr: [*]const u16 = @ptrFromInt(d13_emu[0][15].row_id_va);
    const row0: usize = rid_ptr[0];
    const expected_f16: f16 = @floatCast(@as(f32, @floatFromInt(row0 + 15 * 3 + 1)) * 0.01);
    try std.testing.expectEqual(@as(u16, @bitCast(expected_f16)), rs_ptr[0]);
    try std.testing.expect(rsi8_ptr[row0] > 0.0 and std.math.isFinite(rsi8_ptr[row0]));

    const st = pager.snapshotStats();
    try std.testing.expectEqual(@as(u64, 4), st.lookahead_hits);
    try std.testing.expectEqual(@as(u64, 8), st.hits_vram); // 4 from lookahead prefetch + 4 from repeated layer-0 touch
    try std.testing.expectEqual(@as(u64, 0), st.evictions_dirty_d2h);
    try std.testing.expect(st.bytes_disk_read > 0);
    pager.unpinAllLayers();
}
