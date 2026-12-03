const std = @import("std");

const KernelAuditSpec = struct {
    name: []const u8,
    max_vgprs: []const u8,
    require_insns: []const []const u8 = &.{},
    forbid_insns: []const []const u8 = &.{},
};

fn buildHipHsacoModule(
    b: *std.Build,
    llvm_bin: []const u8,
    rocm_path: []const u8,
    src_rel: []const u8,
    stem: []const u8,
    isa_audit_step: *std.Build.Step,
    audits: []const KernelAuditSpec,
) std.Build.LazyPath {
    const clang = b.fmt("{s}/clang", .{llvm_bin});
    const llvm_mc = b.fmt("{s}/llvm-mc", .{llvm_bin});
    const ld_lld = b.fmt("{s}/ld.lld", .{llvm_bin});

    const s_cmd = b.addSystemCommand(&.{
        clang,
        "-x",
        "hip",
        "--cuda-device-only",
        b.fmt("--rocm-path={s}", .{rocm_path}),
        "-O3",
        "--offload-arch=gfx1030",
        "-S",
    });
    s_cmd.addArg("-I");
    s_cmd.addDirectoryArg(b.path("abi"));
    s_cmd.addFileArg(b.path(src_rel));
    s_cmd.addArg("-o");
    const s_file = s_cmd.addOutputFileArg(b.fmt("{s}.s", .{stem}));

    const mc_cmd = b.addSystemCommand(&.{
        llvm_mc,
        "-triple",
        "amdgcn-amd-amdhsa",
        "-mcpu=gfx1030",
        "-filetype=obj",
    });
    mc_cmd.addFileArg(s_file);
    mc_cmd.addArg("-o");
    const obj_file = mc_cmd.addOutputFileArg(b.fmt("{s}.o", .{stem}));

    const ld_cmd = b.addSystemCommand(&.{ ld_lld, "-shared" });
    ld_cmd.addFileArg(obj_file);
    ld_cmd.addArg("-o");
    const hsaco_file = ld_cmd.addOutputFileArg(b.fmt("{s}.hsaco", .{stem}));

    const install_step = b.addInstallFileWithDir(hsaco_file, .{ .custom = "hsaco" }, b.fmt("{s}.hsaco", .{stem}));
    for (audits) |aud| {
        const audit_cmd = b.addSystemCommand(&.{
            "python3",
            "kernels/check_isa.py",
            "--llvm-bin",
            llvm_bin,
            "--kernel",
            aud.name,
            "--max-vgprs",
            aud.max_vgprs,
        });
        for (aud.require_insns) |pat| {
            audit_cmd.addArgs(&.{ "--require-insn", pat });
        }
        for (aud.forbid_insns) |pat| {
            audit_cmd.addArgs(&.{ "--forbid-insn", pat });
        }
        audit_cmd.addArg("--hsaco");
        audit_cmd.addFileArg(hsaco_file);
        isa_audit_step.dependOn(&audit_cmd.step);
        install_step.step.dependOn(&audit_cmd.step);
    }
    b.getInstallStep().dependOn(&install_step.step);
    return hsaco_file;
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const llvm_bin = b.option([]const u8, "llvm-bin", "Path to ROCm LLVM bin dir") orelse "/opt/rocm/core-7.14/llvm/bin";
    const rocm_path = b.option([]const u8, "rocm-path", "Path to ROCm root for HIP headers") orelse "/opt/rocm/core-7.14";
    const bpf_clang = b.option([]const u8, "bpf-clang", "Host clang binary for eBPF compilation") orelse "/usr/bin/clang";

    const llvm_mc = b.fmt("{s}/llvm-mc", .{llvm_bin});
    const ld_lld = b.fmt("{s}/ld.lld", .{llvm_bin});

    const isa_audit_step = b.step("isa-audit", "Run ISA/VGPR/scratch audit gates on compiled .hsaco objects");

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
    isa_audit_step.dependOn(&ping_audit.step);

    const install_ping = b.addInstallFileWithDir(ping_hsaco, .{ .custom = "hsaco" }, "doorbell_ping.hsaco");
    install_ping.step.dependOn(&ping_audit.step);
    b.getInstallStep().dependOn(&install_ping.step);

    // -----------------------------------------------------------------------
    // 2. Offline minimal HIP-C++ -> .s -> .o -> .hsaco (Phase 0 + 1A + 1B)
    // -----------------------------------------------------------------------
    _ = buildHipHsacoModule(b, llvm_bin, rocm_path, "kernels/hip/fwht128_dpp.hip", "fwht128_dpp", isa_audit_step, &.{
        .{
            .name = "hix2_fwht128_f16",
            .max_vgprs = "48",
            .require_insns = &.{"ds_bpermute_b32|v_permlanex16_b32|ds_swizzle_b32"},
            .forbid_insns = &.{"ds_write|ds_read"},
        },
        .{
            .name = "hix2_fwht128_scale_f16",
            .max_vgprs = "48",
            .require_insns = &.{"ds_bpermute_b32|v_permlanex16_b32|ds_swizzle_b32"},
            .forbid_insns = &.{"ds_write|ds_read"},
        },
    });

    _ = buildHipHsacoModule(b, llvm_bin, rocm_path, "kernels/hip/hi2_gemv_rdna2.hip", "hi2_gemv_rdna2", isa_audit_step, &.{
        .{
            .name = "hix2_hi2_gemv_f16",
            .max_vgprs = "64",
            .require_insns = &.{ "v_perm_b32", "v_dot2c_f32_f16|v_dot2_f32_f16", "global_load_.*slc" },
        },
    });

    _ = buildHipHsacoModule(b, llvm_bin, rocm_path, "kernels/hip/inkling2_glue.hip", "inkling2_glue", isa_audit_step, &.{
        .{ .name = "hix2_rms_norm_f32_to_f16", .max_vgprs = "48" },
        .{ .name = "hix2_attn_res_f32", .max_vgprs = "64" },
        .{ .name = "hix2_msg_gate_down_f32", .max_vgprs = "48", .require_insns = &.{"v_dot2c_f32_f16|v_dot2_f32_f16"} },
        .{ .name = "hix2_msg_gate_mix_f32", .max_vgprs = "48" },
        .{ .name = "hix2_sconv_f32", .max_vgprs = "48" },
    });

    _ = buildHipHsacoModule(b, llvm_bin, rocm_path, "kernels/hip/inkling2_attn.hip", "inkling2_attn", isa_audit_step, &.{
        .{ .name = "hix2_dense_gemv_f16", .max_vgprs = "48", .require_insns = &.{"v_dot2c_f32_f16|v_dot2_f32_f16"} },
        .{ .name = "hix2_kv_prep_f16", .max_vgprs = "64" },
        .{ .name = "hix2_rel_attn_decode_f16", .max_vgprs = "64", .require_insns = &.{"v_dot2c_f32_f16|v_dot2_f32_f16"} },
    });

    _ = buildHipHsacoModule(b, llvm_bin, rocm_path, "kernels/hip/inkling2_moe_ops.hip", "inkling2_moe_ops", isa_audit_step, &.{
        .{ .name = "hix2_moe_router_topk8_f32", .max_vgprs = "48" },
        .{ .name = "hix2_softcapped_swiglu_f16", .max_vgprs = "32" },
        .{ .name = "hix2_moe_weighted_accum_f32", .max_vgprs = "32" },
    });

    _ = buildHipHsacoModule(b, llvm_bin, rocm_path, "kernels/hip/inkling2_paged_attn.hip", "inkling2_paged_attn", isa_audit_step, &.{
        .{ .name = "hix2_kv_prep_paged_f16", .max_vgprs = "64" },
        .{ .name = "hix2_rel_attn_split_paged", .max_vgprs = "64", .require_insns = &.{ "v_dot2c_f32_f16|v_dot2_f32_f16", "v_dot4c_i32_i8|v_dot4_i32_i8" } },
        .{ .name = "hix2_rel_attn_split_reduce", .max_vgprs = "32" },
    });

    _ = buildHipHsacoModule(b, llvm_bin, rocm_path, "kernels/hip/decode_megakernel.hip", "decode_megakernel", isa_audit_step, &.{
        .{ .name = "hix2_decode_megakernel", .max_vgprs = "128", .require_insns = &.{ "v_dot2c_f32_f16|v_dot2_f32_f16", "v_dot4c_i32_i8|v_dot4_i32_i8", "v_perm_b32", "global_atomic_add|flat_atomic_add", "buffer_load_dwordx4" } },
    });

    // Phase 3 Prefill Modules
    _ = buildHipHsacoModule(b, llvm_bin, rocm_path, "kernels/hip/dense_gemm_rdna2.hip", "dense_gemm_rdna2", isa_audit_step, &.{
        .{ .name = "hix2_dense_gemm_128x128", .max_vgprs = "256", .require_insns = &.{"v_dot2c_f32_f16|v_dot2_f32_f16"} },
        .{ .name = "hix2_dense_gemm_64x128", .max_vgprs = "256", .require_insns = &.{"v_dot2c_f32_f16|v_dot2_f32_f16"} },
    });

    _ = buildHipHsacoModule(b, llvm_bin, rocm_path, "kernels/hip/hi2_prefill_a8_rdna2.hip", "hi2_prefill_a8_rdna2", isa_audit_step, &.{
        .{ .name = "hix2_moe_router_topk8_prefill", .max_vgprs = "48" },
        .{ .name = "hix2_moe_sort_tiles_prefill", .max_vgprs = "48" },
        .{ .name = "hix2_moe_fwht_i8_prefill", .max_vgprs = "64" },
        .{ .name = "hix2_moe_prefill_a8_v8", .max_vgprs = "256", .require_insns = &.{ "v_dot4c_i32_i8|v_dot4_i32_i8", "v_perm_b32" } },
    });

    _ = buildHipHsacoModule(b, llvm_bin, rocm_path, "kernels/hip/inkling2_prefill_attn.hip", "inkling2_prefill_attn", isa_audit_step, &.{
        .{ .name = "hix2_prefill_kv_prep_paged", .max_vgprs = "64" },
        .{ .name = "hix2_prefill_kv_state_commit", .max_vgprs = "32" },
        .{ .name = "hix2_prefill_attn_tiled_fp16", .max_vgprs = "256", .require_insns = &.{"v_dot2c_f32_f16|v_dot2_f32_f16"}, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_prefill_attn_tiled_i8", .max_vgprs = "256", .require_insns = &.{"v_dot2c_f32_f16|v_dot2_f32_f16"}, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_prefill_attn_l3_split_fp16", .max_vgprs = "256", .require_insns = &.{"v_dot2c_f32_f16|v_dot2_f32_f16"}, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_prefill_attn_l3_split_i8", .max_vgprs = "256", .require_insns = &.{"v_dot2c_f32_f16|v_dot2_f32_f16"}, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_prefill_attn_l3_combine", .max_vgprs = "48", .require_insns = &.{"global_load_dwordx4"}, .forbid_insns = &.{"flat_load_"} },
    });

    _ = buildHipHsacoModule(b, llvm_bin, rocm_path, "kernels/hip/inkling2_prefill_glue.hip", "inkling2_prefill_glue", isa_audit_step, &.{
        .{ .name = "hix2_embed_norm_prefill", .max_vgprs = "32" },
        .{ .name = "hix2_attn_res_prefill", .max_vgprs = "64" },
        .{ .name = "hix2_msg_gate_prep_prefill", .max_vgprs = "32" },
        .{ .name = "hix2_msg_gate_mix_norm_prefill", .max_vgprs = "48" },
        .{ .name = "hix2_sconv_residual_prefill", .max_vgprs = "48" },
        .{ .name = "hix2_sconv_residual_f32_prefill", .max_vgprs = "48" },
        .{ .name = "hix2_sconv_state_commit_f16", .max_vgprs = "32" },
        .{ .name = "hix2_sconv_state_commit_f32", .max_vgprs = "32" },
        .{ .name = "hix2_moe_accum_prefill", .max_vgprs = "48" },
        .{ .name = "hix2_moe_state_commit", .max_vgprs = "32" },
        .{ .name = "hix2_capture_tap_bf16", .max_vgprs = "16" },
        .{ .name = "hix2_copy_f32", .max_vgprs = "16" },
        .{ .name = "hix2_final_norm_tap_prefill", .max_vgprs = "32" },
        .{ .name = "hix2_softcap_argmax_f32", .max_vgprs = "32" },
        .{ .name = "hix2_softcap_argmax_val_f32", .max_vgprs = "32" },
        .{ .name = "hix2_moe_weighted_sum_f32", .max_vgprs = "32" },
        .{ .name = "hix2_copy_bytes_u32", .max_vgprs = "24" },
        .{ .name = "hix2_sample_logits_f32", .max_vgprs = "64" },
    });

    // Phase 4 Batched Multi-Sequence Decode Module
    _ = buildHipHsacoModule(b, llvm_bin, rocm_path, "kernels/hip/inkling2_batched_decode.hip", "inkling2_batched_decode", isa_audit_step, &.{
        .{ .name = "hix2_batched_dense_multi", .max_vgprs = "96", .require_insns = &.{"v_dot2c_f32_f16|v_dot2_f32_f16"} },
        .{ .name = "hix2_batched_kv_prep_paged", .max_vgprs = "64" },
        .{ .name = "hix2_batched_rel_attn_split", .max_vgprs = "64", .require_insns = &.{ "v_dot2c_f32_f16|v_dot2_f32_f16", "v_dot4c_i32_i8|v_dot4_i32_i8" } },
        .{ .name = "hix2_batched_rel_attn_reduce", .max_vgprs = "32" },
        .{ .name = "hix2_batched_sconv_res", .max_vgprs = "48" },
        .{ .name = "hix2_batched_sconv_res_attn_f32", .max_vgprs = "48" },
        .{ .name = "hix2_batched_sconv_res_f32", .max_vgprs = "48" },
        .{ .name = "hix2_batched_moe_group", .max_vgprs = "48" },
        .{ .name = "hix2_batched_moe_fwht_scale", .max_vgprs = "64", .require_insns = &.{"ds_bpermute_b32|v_permlanex16_b32|ds_swizzle_b32"} },
        .{ .name = "hix2_batched_hi2_moe", .max_vgprs = "128", .require_insns = &.{ "v_perm_b32", "v_dot2c_f32_f16|v_dot2_f32_f16" } },
        .{ .name = "hix2_batched_moe_accum_sconv_res", .max_vgprs = "48" },
        .{ .name = "hix2_batched_softcap_argmax", .max_vgprs = "32" },
        .{ .name = "hix2_decode_l3_mq4_fp16", .max_vgprs = "96", .require_insns = &.{"v_dot2c_f32_f16|v_dot2_f32_f16"}, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_decode_l3_mq4_i8", .max_vgprs = "96", .require_insns = &.{"v_dot4c_i32_i8|v_dot4_i32_i8"}, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_decode_l3_mq8_fp16", .max_vgprs = "128", .require_insns = &.{"v_dot2c_f32_f16|v_dot2_f32_f16"}, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_decode_l3_mq8_i8", .max_vgprs = "128", .require_insns = &.{"v_dot4c_i32_i8|v_dot4_i32_i8"}, .forbid_insns = &.{"flat_load_"} },
    });

    // Phase 3B DSpark / MTP Speculative Drafter Module
    _ = buildHipHsacoModule(b, llvm_bin, rocm_path, "kernels/hip/inkling2_dspark.hip", "inkling2_dspark", isa_audit_step, &.{
        .{ .name = "hix2_dspark_mix_rms", .max_vgprs = "64" },
        .{ .name = "hix2_dspark_embed_block", .max_vgprs = "64" },
        .{ .name = "hix2_dspark_add_rmsnorm", .max_vgprs = "64" },
        .{ .name = "hix2_dspark_silu_mul", .max_vgprs = "48" },
        .{ .name = "hix2_dspark_linear", .max_vgprs = "96", .require_insns = &.{ "v_dot2c_f32_f16|v_dot2_f32_f16", "global_load_.*slc" } },
        .{ .name = "hix2_dspark_qkv_prep", .max_vgprs = "64" },
        .{ .name = "hix2_dspark_attn_split", .max_vgprs = "128", .require_insns = &.{"v_dot2c_f32_f16|v_dot2_f32_f16"}, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_dspark_attn_combine", .max_vgprs = "48" },
        .{ .name = "hix2_dspark_markov_step", .max_vgprs = "64" },
        .{ .name = "hix2_dspark_head_logits", .max_vgprs = "64", .require_insns = &.{"v_dot2c_f32_f16|v_dot2_f32_f16"} },
        .{ .name = "hix2_dspark_argmax", .max_vgprs = "32" },
    });

    _ = buildHipHsacoModule(b, llvm_bin, rocm_path, "kernels/hip/inkling2_vit.hip", "inkling2_vit", isa_audit_step, &.{
        .{ .name = "hix2_vit_gather_patches", .max_vgprs = "48", .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_vit_gemm", .max_vgprs = "256", .require_insns = &.{"v_dot2c_f32_f16|v_dot2_f32_f16"}, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_vit_embed", .max_vgprs = "128", .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_vit_layernorm", .max_vgprs = "128", .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_vit_rope_tables", .max_vgprs = "48", .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_vit_rope_qk", .max_vgprs = "48", .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_vit_pool", .max_vgprs = "48", .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_vit_attention", .max_vgprs = "128", .require_insns = &.{"v_dot2c_f32_f16|v_dot2_f32_f16"}, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_vit_inject_embeds", .max_vgprs = "32", .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_vit_rgb_to_cells", .max_vgprs = "48", .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_vit_nv12_to_cells", .max_vgprs = "48", .forbid_insns = &.{"flat_load_"} },
    });

    // Phase 4 Push-Only P2P Collective Module
    _ = buildHipHsacoModule(b, llvm_bin, rocm_path, "kernels/hip/p2p_allreduce.hip", "p2p_allreduce", isa_audit_step, &.{
        .{ .name = "hix2_p2p_allreduce_f16", .max_vgprs = "64", .require_insns = &.{ "s_waitcnt_vscnt", "s_sleep", "global_store_dwordx4" }, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_p2p_allreduce_f32", .max_vgprs = "64", .require_insns = &.{ "s_waitcnt_vscnt", "s_sleep", "global_store_dwordx4" }, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_p2p_argmax_f32", .max_vgprs = "64", .require_insns = &.{ "s_waitcnt_vscnt", "s_sleep" }, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_p2p_zero_u32", .max_vgprs = "16", .forbid_insns = &.{"flat_load_"} },
    });

    // Phase 4 Non-BTF eBPF Watchdog Object (ebpf/kfd_watch.bpf.c -> zig-out/ebpf/kfd_watch.bpf.o)
    const ebpf_step = b.step("ebpf", "Compile non-BTF eBPF KFD eviction/reclaim watchdog (.bpf.o)");
    const bpf_cc = b.addSystemCommand(&.{
        bpf_clang,
        "-O2",
        "-g",
        "-target",
        "bpf",
        "-D__TARGET_ARCH_x86",
        "-idirafter",
        "/usr/include/x86_64-linux-gnu",
        "-c",
    });
    bpf_cc.addFileArg(b.path("ebpf/kfd_watch.bpf.c"));
    bpf_cc.addArg("-o");
    const bpf_obj = bpf_cc.addOutputFileArg("kfd_watch.bpf.o");
    const install_bpf = b.addInstallFileWithDir(bpf_obj, .{ .custom = "ebpf" }, "kfd_watch.bpf.o");
    ebpf_step.dependOn(&install_bpf.step);
    b.getInstallStep().dependOn(&install_bpf.step);

    // -----------------------------------------------------------------------
    // 3. Shared C ABI module & Zig host executable (zero ROCm libs linked)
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
    const install_engine = b.addInstallBinFile(exe.getEmittedBin(), "hix2");
    b.getInstallStep().dependOn(&install_engine.step);

    // -----------------------------------------------------------------------
    // 4. Host unit tests (zig build test)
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
