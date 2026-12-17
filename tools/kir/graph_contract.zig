//! HIX2-KIR structural zero-eager decode & VCN vision graph contract verifier.
//! Invoked via `kir verify-graph [--root <dir>] [--json]` and wired into CI / `zig build verify-graph`.

const std = @import("std");

pub const ContractCheck = struct {
    name: []const u8,
    path: []const u8,
    passed: bool,
    detail: []const u8,
};

pub const GraphContractReport = struct {
    passed: bool,
    checks: []ContractCheck,

    pub fn deinit(self: *GraphContractReport, allocator: std.mem.Allocator) void {
        for (self.checks) |c| {
            allocator.free(c.detail);
        }
        allocator.free(self.checks);
        self.checks = &.{};
    }
};

pub const KirGraphContract = struct {
    pub const CheckRule = struct {
        name: []const u8,
        rel_path: []const u8,
        required_tokens: []const []const u8,
        forbidden_tokens: []const []const u8 = &.{},
    };

    pub const RULES = [_]CheckRule{
        .{
            .name = "hal_aql_graph_sink_and_vision_patches",
            .rel_path = "src/hal/aql_graph.zig",
            .required_tokens = &.{
                "pub const GraphCaptureMode",
                "pub const ServeDecodePath",
                "pub const GraphCaptureSink",
                "pub const VisionPlaneVas",
                ".y_va_u64",
                ".uv_va_u64",
                "applyVisionPatches",
                "error.EagerDecodeForbidden",
            },
        },
        .{
            .name = "serve_enforces_zero_eager_decode",
            .rel_path = "src/cli/serve.zig",
            .required_tokens = &.{
                ".enforce_zero_eager_decode = true",
            },
            .forbidden_tokens = &.{
                "enable_graphs = false",
                ".enforce_zero_eager_decode = false",
                ".enforce_zero_eager_decode = (offload_plan.moe_offload_vram_mb == 0)",
            },
        },
        .{
            .name = "qwen4_zero_eager_engine_and_forward_sink",
            .rel_path = "src/model/qwen4/types.zig",
            .required_tokens = &.{
                "enforce_zero_eager_decode: bool = false",
            },
            .forbidden_tokens = &.{
                "enable_graphs: bool = false",
            },
        },
        .{
            .name = "qwen4_engine_blocks_no_graphs_under_strict_serve",
            .rel_path = "src/model/qwen4/engine.zig",
            .required_tokens = &.{
                "eff_cfg.enforce_zero_eager_decode",
                "error.EagerDecodeForbidden",
            },
        },
        .{
            .name = "qwen4_forward_uses_graph_capture_sink",
            .rel_path = "src/model/qwen4/forward.zig",
            .required_tokens = &.{
                "aql_graph.GraphCaptureSink.forMegakernel(.strict_zero_eager)",
                "aql_graph.GraphCaptureSink.init(sink_mode, can_use_graph)",
                "self.cfg.enforce_zero_eager_decode",
            },
            .forbidden_tokens = &.{
                "enable_graphs = false",
            },
        },
        .{
            .name = "qwen4_mtp_uses_graph_capture_sink",
            .rel_path = "src/model/qwen4/mtp.zig",
            .required_tokens = &.{
                "aql_graph.GraphCaptureSink.init(sink_mode, can_use_graph)",
                "engine.cfg.enforce_zero_eager_decode",
            },
        },
        .{
            .name = "qwen4_dflash2_uses_graph_capture_sink",
            .rel_path = "src/model/qwen4/dflash2.zig",
            .required_tokens = &.{
                "aql_graph.GraphCaptureSink.init(sink_mode, use_graph)",
                "engine.cfg.enforce_zero_eager_decode",
            },
        },
        .{
            .name = "inkling2_engine_forwards_strict_zero_eager",
            .rel_path = "src/model/inkling2/engine.zig",
            .required_tokens = &.{
                "enforce_zero_eager_decode: bool = false",
                "aql_graph.GraphCaptureSink.forMegakernel(.strict_zero_eager)",
                "error.EagerDecodeForbidden",
            },
            .forbidden_tokens = &.{
                "enable_graphs = false",
            },
        },
        .{
            .name = "inkling2_batched_decode_uses_graph_capture_sink",
            .rel_path = "src/model/inkling2/batched_decode.zig",
            .required_tokens = &.{
                "enforce_zero_eager_decode: bool = false",
                "aql_graph.GraphCaptureSink.init(sink_mode, use_graphs)",
            },
            .forbidden_tokens = &.{
                "enable_graphs = false",
            },
        },
        .{
            .name = "lfm3_engine_forwards_strict_zero_eager",
            .rel_path = "src/model/lfm3/engine.zig",
            .required_tokens = &.{
                "enforce_zero_eager_decode: bool = false",
                "eng.rn.enforce_zero_eager_decode = cfg.enforce_zero_eager_decode",
            },
        },
        .{
            .name = "lfm3_runner_uses_graph_capture_sink",
            .rel_path = "src/model/lfm3/runner.zig",
            .required_tokens = &.{
                "enforce_zero_eager_decode: bool = false",
                "aql_graph.GraphCaptureSink.forMegakernel(.strict_zero_eager)",
                "aql_graph.GraphCaptureSink.init(sink_mode, use_graph)",
            },
        },
        .{
            .name = "kir_shared_vcn_vision_header",
            .rel_path = "kernels/hip/common/hix2_kir_vision.h",
            .required_tokens = &.{
                "hix2_arch_spec.h",
                "hix2_common.h",
                "merge_block_yx",
                "nv12_to_rgb_u8_run",
                "vit_pack_nv12_to_cells_run",
            },
            .forbidden_tokens = &.{
                "flat_load_",
                "flat_store_",
            },
        },
        .{
            .name = "qwen4_vision_hip_uses_kir_vision_header",
            .rel_path = "kernels/hip/qwen4/qwen4_vision.hip",
            .required_tokens = &.{
                "hix2_kir_vision.h",
            },
        },
        .{
            .name = "lfm3_vision_hip_uses_kir_vision_header",
            .rel_path = "kernels/hip/lfm3/lfm3_vision.hip",
            .required_tokens = &.{
                "hix2_kir_vision.h",
                "nv12_to_rgb_u8_run",
            },
        },
        .{
            .name = "inkling2_vit_hip_uses_kir_vision_header",
            .rel_path = "kernels/hip/inkling2/inkling2_vit.hip",
            .required_tokens = &.{
                "hix2_kir_vision.h",
                "vit_pack_nv12_to_cells_run",
            },
        },
        .{
            .name = "qwen4_vit_aql_graph_replay_and_patch",
            .rel_path = "src/model/qwen4/vision.zig",
            .required_tokens = &.{
                "beginGraphCapture",
                "endGraphCapture",
                "replayGraph",
                "applyVisionPatches",
            },
        },
        .{
            .name = "lfm3_vit_aql_graph_replay_and_patch",
            .rel_path = "src/model/lfm3/vision.zig",
            .required_tokens = &.{
                "beginGraphCapture",
                "endGraphCapture",
                "replayGraph",
                "applyVisionPatches",
            },
        },
        .{
            .name = "inkling2_vit_aql_graph_replay_and_patch",
            .rel_path = "src/model/inkling2/vision.zig",
            .required_tokens = &.{
                "beginGraphCapture",
                "endGraphCapture",
                "replayGraph",
                "applyVisionPatches",
            },
        },
    };
};

pub fn checkContentAgainstRule(
    allocator: std.mem.Allocator,
    rule: KirGraphContract.CheckRule,
    content: []const u8,
) !ContractCheck {
    for (rule.required_tokens) |tok| {
        if (std.mem.indexOf(u8, content, tok) == null) {
            return .{
                .name = rule.name,
                .path = rule.rel_path,
                .passed = false,
                .detail = try std.fmt.allocPrint(allocator, "missing required token: {s}", .{tok}),
            };
        }
    }
    for (rule.forbidden_tokens) |tok| {
        if (std.mem.indexOf(u8, content, tok) != null) {
            return .{
                .name = rule.name,
                .path = rule.rel_path,
                .passed = false,
                .detail = try std.fmt.allocPrint(allocator, "found forbidden token: {s}", .{tok}),
            };
        }
    }
    return .{
        .name = rule.name,
        .path = rule.rel_path,
        .passed = true,
        .detail = try allocator.dupe(u8, "ok"),
    };
}

pub fn verifyRepo(
    allocator: std.mem.Allocator,
    io: std.Io,
    root: []const u8,
) !GraphContractReport {
    var checks: std.ArrayList(ContractCheck) = .empty;
    errdefer {
        for (checks.items) |c| allocator.free(c.detail);
        checks.deinit(allocator);
    }

    var all_passed = true;
    const cwd = std.Io.Dir.cwd();
    for (KirGraphContract.RULES) |rule| {
        const full_path = if (std.mem.eql(u8, root, "."))
            try allocator.dupe(u8, rule.rel_path)
        else
            try std.fs.path.join(allocator, &.{ root, rule.rel_path });
        defer allocator.free(full_path);

        const content = cwd.readFileAlloc(io, full_path, allocator, .limited(8 * 1024 * 1024)) catch |err| {
            all_passed = false;
            try checks.append(allocator, .{
                .name = rule.name,
                .path = rule.rel_path,
                .passed = false,
                .detail = try std.fmt.allocPrint(allocator, "failed to read {s}: {s}", .{ full_path, @errorName(err) }),
            });
            continue;
        };
        defer allocator.free(content);

        const res = try checkContentAgainstRule(allocator, rule, content);
        if (!res.passed) all_passed = false;
        try checks.append(allocator, res);
    }

    return .{
        .passed = all_passed,
        .checks = try checks.toOwnedSlice(allocator),
    };
}

test "KirGraphContract accepts compliant snippets and rejects forbidden eager fallback" {
    const rule = KirGraphContract.CheckRule{
        .name = "synthetic_serve_rule",
        .rel_path = "src/cli/serve.zig",
        .required_tokens = &.{"enforce_zero_eager_decode"},
        .forbidden_tokens = &.{"enable_graphs = false"},
    };
    const ok = try checkContentAgainstRule(std.testing.allocator, rule, ".enable_graphs = true, .enforce_zero_eager_decode = true");
    defer std.testing.allocator.free(ok.detail);
    try std.testing.expect(ok.passed);

    const bad_missing = try checkContentAgainstRule(std.testing.allocator, rule, ".enable_graphs = true");
    defer std.testing.allocator.free(bad_missing.detail);
    try std.testing.expect(!bad_missing.passed);

    const bad_eager = try checkContentAgainstRule(std.testing.allocator, rule, ".enable_graphs = false, .enforce_zero_eager_decode = true");
    defer std.testing.allocator.free(bad_eager.detail);
    try std.testing.expect(!bad_eager.passed);
}
