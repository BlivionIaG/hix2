const std = @import("std");
const linux = std.os.linux;

pub const DRM_IOCTL_BASE: u32 = 'd';
pub const DRM_COMMAND_BASE: u32 = 0x40;
pub const DRM_AMDGPU_INFO: u32 = 0x05;

pub const AMDGPU_INFO_HW_IP_INFO: u32 = 0x02;
pub const AMDGPU_HW_IP_VCN_DEC: u32 = 6;
pub const AMDGPU_HW_IP_VCN_ENC: u32 = 7;
pub const AMDGPU_HW_IP_VCN_JPEG: u32 = 8;

pub const DrmAmdgpuInfo = extern struct {
    return_pointer: u64,
    return_size: u32,
    query: u32,
    u: extern union {
        query_hw_ip: extern struct {
            type: u32,
            ip_instance: u32,
        },
        pad: [4]u32,
    },
};

pub const DrmAmdgpuInfoHwIp = extern struct {
    hw_ip_version_major: u32,
    hw_ip_version_minor: u32,
    capabilities_flags: u64,
    ib_start_alignment: u32,
    ib_size_alignment: u32,
    available_rings: u32,
    ip_discovery_version: u32,
};

comptime {
    if (@sizeOf(DrmAmdgpuInfo) != 32) @compileError("DrmAmdgpuInfo size mismatch");
    if (@sizeOf(DrmAmdgpuInfoHwIp) != 32) @compileError("DrmAmdgpuInfoHwIp size mismatch");
}

const DRM_IOCTL_AMDGPU_INFO: u32 = (1 << 30) | (@sizeOf(DrmAmdgpuInfo) << 16) | (DRM_IOCTL_BASE << 8) | (DRM_COMMAND_BASE + DRM_AMDGPU_INFO);

pub const VcnProbeInfo = struct {
    drm_render_minor: u32,
    vcn_dec_major: u32,
    vcn_dec_minor: u32,
    vcn_dec_rings: u32,
    vcn_jpeg_major: u32,
    vcn_jpeg_minor: u32,
    vcn_jpeg_rings: u32,
    ip_discovery_version: u32,

    pub fn hasHardwareMedia(self: *const VcnProbeInfo) bool {
        return self.vcn_dec_rings != 0 or self.vcn_jpeg_rings != 0;
    }
};

fn queryHwIp(fd: linux.fd_t, ip_type: u32) !DrmAmdgpuInfoHwIp {
    var out_ip = std.mem.zeroes(DrmAmdgpuInfoHwIp);
    var req = std.mem.zeroes(DrmAmdgpuInfo);
    req.return_pointer = @intFromPtr(&out_ip);
    req.return_size = @sizeOf(DrmAmdgpuInfoHwIp);
    req.query = AMDGPU_INFO_HW_IP_INFO;
    req.u.query_hw_ip = .{
        .type = ip_type,
        .ip_instance = 0,
    };
    const rc = linux.ioctl(fd, DRM_IOCTL_AMDGPU_INFO, @intFromPtr(&req));
    if (linux.errno(rc) != .SUCCESS) return error.IoctlFailed;
    return out_ip;
}

pub const VcnContext = struct {
    probe: VcnProbeInfo,
    fd: ?linux.fd_t,

    pub fn openForRenderMinor(allocator: std.mem.Allocator, drm_render_minor: u32) !VcnContext {
        const path = try std.fmt.allocPrintSentinel(allocator, "/dev/dri/renderD{d}", .{drm_render_minor}, 0);
        defer allocator.free(path);

        const open_rc = linux.open(path.ptr, .{ .ACCMODE = .RDWR, .CLOEXEC = true }, 0);
        if (linux.errno(open_rc) != .SUCCESS) {
            return .{
                .probe = .{
                    .drm_render_minor = drm_render_minor,
                    .vcn_dec_major = 0,
                    .vcn_dec_minor = 0,
                    .vcn_dec_rings = 0,
                    .vcn_jpeg_major = 0,
                    .vcn_jpeg_minor = 0,
                    .vcn_jpeg_rings = 0,
                    .ip_discovery_version = 0,
                },
                .fd = null,
            };
        }
        const fd: linux.fd_t = @intCast(open_rc);
        errdefer _ = linux.close(fd);

        const dec_ip = queryHwIp(fd, AMDGPU_HW_IP_VCN_DEC) catch std.mem.zeroes(DrmAmdgpuInfoHwIp);
        const jpeg_ip = queryHwIp(fd, AMDGPU_HW_IP_VCN_JPEG) catch std.mem.zeroes(DrmAmdgpuInfoHwIp);

        return .{
            .probe = .{
                .drm_render_minor = drm_render_minor,
                .vcn_dec_major = dec_ip.hw_ip_version_major,
                .vcn_dec_minor = dec_ip.hw_ip_version_minor,
                .vcn_dec_rings = dec_ip.available_rings,
                .vcn_jpeg_major = jpeg_ip.hw_ip_version_major,
                .vcn_jpeg_minor = jpeg_ip.hw_ip_version_minor,
                .vcn_jpeg_rings = jpeg_ip.available_rings,
                .ip_discovery_version = if (dec_ip.ip_discovery_version != 0) dec_ip.ip_discovery_version else jpeg_ip.ip_discovery_version,
            },
            .fd = fd,
        };
    }

    pub fn deinit(self: *VcnContext) void {
        if (self.fd) |fd| _ = linux.close(fd);
        self.fd = null;
    }
};

test "DRM AMDGPU VCN ioctl struct sizes" {
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(DrmAmdgpuInfo));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(DrmAmdgpuInfoHwIp));
}
