const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const llvm_bin = b.option([]const u8, "llvm-bin", "Path to ROCm LLVM bin dir") orelse "/opt/rocm/core-7.14/llvm/bin";
    const rocm_path = b.option([]const u8, "rocm-path", "Path to ROCm root for HIP headers") orelse "/opt/rocm/core-7.14";

    const llvm_mc = b.fmt("{s}/llvm-mc", .{llvm_bin});
    const ld_lld = b.fmt("{s}/ld.lld", .{llvm_bin});
    const clang = b.fmt("{s}/clang", .{llvm_bin});

    // -----------------------------------------------------------------------
    // 1. Offline AMDGCN .s -> .hsaco (doorbell_ping.s)
    // -----------------------------------------------------------------------
    const ping_mc = b.addSystemCommand(&.{
        llvm_mc,
        "-triple",
        "amdgcn-amd-amdhsa",
        "-mcpu=gfx1030",
        "-filetype=obj",
    });
    ping_mc.addFileArg(b.path("kernels/asm/doorbell_ping.s"));
    ping_mc.addArg("-o");
    const ping_obj = ping_mc.addOutputFileArg("doorbell_ping.o");

    const ping_ld = b.addSystemCommand(&.{ ld_lld, "-shared" });
    ping_ld.addFileArg(ping_obj);
    ping_ld.addArg("-o");
    const ping_hsaco = ping_ld.addOutputFileArg("doorbell_ping.hsaco");

    const ping_audit = b.addSystemCommand(&.{
        "python3",
        "kernels/check_isa.py",
        "--llvm-bin",
        llvm_bin,
        "--kernel",
        "hix2_doorbell_ping",
        "--max-vgprs",
        "8",
        "--require-insn",
        "global_store_dwordx2",
        "--require-insn",
        "glc slc",
    });
    ping_audit.addArg("--hsaco");
    ping_audit.addFileArg(ping_hsaco);

    // -----------------------------------------------------------------------
    // 2. Offline minimal HIP-C++ -> .s -> .o -> .hsaco (fwht128_dpp.hip)
    // -----------------------------------------------------------------------
    const fwht_s_cmd = b.addSystemCommand(&.{
        clang,
        "-x",
        "hip",
        "--cuda-device-only",
        b.fmt("--rocm-path={s}", .{rocm_path}),
        "-O3",
        "--offload-arch=gfx1030",
        "-S",
    });
    fwht_s_cmd.addArg("-I");
    fwht_s_cmd.addDirectoryArg(b.path("abi"));
    fwht_s_cmd.addFileArg(b.path("kernels/hip/fwht128_dpp.hip"));
    fwht_s_cmd.addArg("-o");
    const fwht_s = fwht_s_cmd.addOutputFileArg("fwht128_dpp.s");

    const fwht_mc = b.addSystemCommand(&.{
        llvm_mc,
        "-triple",
        "amdgcn-amd-amdhsa",
        "-mcpu=gfx1030",
        "-filetype=obj",
    });
    fwht_mc.addFileArg(fwht_s);
    fwht_mc.addArg("-o");
    const fwht_obj = fwht_mc.addOutputFileArg("fwht128_dpp.o");

    const fwht_ld = b.addSystemCommand(&.{ ld_lld, "-shared" });
    fwht_ld.addFileArg(fwht_obj);
    fwht_ld.addArg("-o");
    const fwht_hsaco = fwht_ld.addOutputFileArg("fwht128_dpp.hsaco");

    const fwht_audit = b.addSystemCommand(&.{
        "python3",
        "kernels/check_isa.py",
        "--llvm-bin",
        llvm_bin,
        "--kernel",
        "hix2_fwht128_f16",
        "--max-vgprs",
        "48",
        "--require-insn",
        "ds_bpermute_b32|v_permlanex16_b32|ds_swizzle_b32",
        "--forbid-insn",
        "ds_write|ds_read",
    });
    fwht_audit.addArg("--hsaco");
    fwht_audit.addFileArg(fwht_hsaco);

    const fwht_scale_audit = b.addSystemCommand(&.{
        "python3",
        "kernels/check_isa.py",
        "--llvm-bin",
        llvm_bin,
        "--kernel",
        "hix2_fwht128_scale_f16",
        "--max-vgprs",
        "48",
        "--require-insn",
        "ds_bpermute_b32|v_permlanex16_b32|ds_swizzle_b32",
        "--forbid-insn",
        "ds_write|ds_read",
    });
    fwht_scale_audit.addArg("--hsaco");
    fwht_scale_audit.addFileArg(fwht_hsaco);

    // -----------------------------------------------------------------------
    // 3. Offline HI2 v4.1 RDNA2 GEMV kernel -> .s -> .o -> .hsaco
    // -----------------------------------------------------------------------
    const gemv_s_cmd = b.addSystemCommand(&.{
        clang,
        "-x",
        "hip",
        "--cuda-device-only",
        b.fmt("--rocm-path={s}", .{rocm_path}),
        "-O3",
        "--offload-arch=gfx1030",
        "-S",
    });
    gemv_s_cmd.addArg("-I");
    gemv_s_cmd.addDirectoryArg(b.path("abi"));
    gemv_s_cmd.addFileArg(b.path("kernels/hip/hi2_gemv_rdna2.hip"));
    gemv_s_cmd.addArg("-o");
    const gemv_s = gemv_s_cmd.addOutputFileArg("hi2_gemv_rdna2.s");

    const gemv_mc = b.addSystemCommand(&.{
        llvm_mc,
        "-triple",
        "amdgcn-amd-amdhsa",
        "-mcpu=gfx1030",
        "-filetype=obj",
    });
    gemv_mc.addFileArg(gemv_s);
    gemv_mc.addArg("-o");
    const gemv_obj = gemv_mc.addOutputFileArg("hi2_gemv_rdna2.o");

    const gemv_ld = b.addSystemCommand(&.{ ld_lld, "-shared" });
    gemv_ld.addFileArg(gemv_obj);
    gemv_ld.addArg("-o");
    const gemv_hsaco = gemv_ld.addOutputFileArg("hi2_gemv_rdna2.hsaco");

    const gemv_audit = b.addSystemCommand(&.{
        "python3",
        "kernels/check_isa.py",
        "--llvm-bin",
        llvm_bin,
        "--kernel",
        "hix2_hi2_gemv_f16",
        "--max-vgprs",
        "64",
        "--require-insn",
        "v_perm_b32",
        "--require-insn",
        "v_dot2c_f32_f16|v_dot2_f32_f16",
        "--require-insn",
        "global_load_.*slc",
    });
    gemv_audit.addArg("--hsaco");
    gemv_audit.addFileArg(gemv_hsaco);

    const isa_audit_step = b.step("isa-audit", "Run ISA/VGPR/scratch audit gates on compiled .hsaco objects");
    isa_audit_step.dependOn(&ping_audit.step);
    isa_audit_step.dependOn(&fwht_audit.step);
    isa_audit_step.dependOn(&fwht_scale_audit.step);
    isa_audit_step.dependOn(&gemv_audit.step);

    const install_ping = b.addInstallFileWithDir(ping_hsaco, .{ .custom = "hsaco" }, "doorbell_ping.hsaco");
    const install_fwht = b.addInstallFileWithDir(fwht_hsaco, .{ .custom = "hsaco" }, "fwht128_dpp.hsaco");
    const install_gemv = b.addInstallFileWithDir(gemv_hsaco, .{ .custom = "hsaco" }, "hi2_gemv_rdna2.hsaco");
    install_ping.step.dependOn(&ping_audit.step);
    install_fwht.step.dependOn(&fwht_audit.step);
    install_fwht.step.dependOn(&fwht_scale_audit.step);
    install_gemv.step.dependOn(&gemv_audit.step);

    // -----------------------------------------------------------------------
    // 4. Shared C ABI module & Zig host executable (zero ROCm libs linked)
    // -----------------------------------------------------------------------
    const translate_abi = b.addTranslateC(.{
        .root_source_file = b.path("abi/hix2_abi.h"),
        .target = target,
        .optimize = optimize,
    });
    const abi_mod = translate_abi.createModule();

    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "abi", .module = abi_mod },
        },
    });

    const exe = b.addExecutable(.{
        .name = "hix2-smoke",
        .root_module = exe_mod,
    });
    b.installArtifact(exe);
    b.getInstallStep().dependOn(&install_ping.step);
    b.getInstallStep().dependOn(&install_fwht.step);
    b.getInstallStep().dependOn(&install_gemv.step);

    // -----------------------------------------------------------------------
    // 5. Host unit tests (zig build test)
    // -----------------------------------------------------------------------
    const test_step = b.step("test", "Run host unit tests");
    const main_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "abi", .module = abi_mod },
            },
        }),
    });
    const elf_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/hal/elf_hsaco.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const st_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/loader/safetensors.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    const hi2_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/loader/hi2_repack.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "abi", .module = abi_mod },
            },
        }),
    });
    test_step.dependOn(&b.addRunArtifact(main_tests).step);
    test_step.dependOn(&b.addRunArtifact(elf_tests).step);
    test_step.dependOn(&b.addRunArtifact(st_tests).step);
    test_step.dependOn(&b.addRunArtifact(hi2_tests).step);
}
