const std = @import("std");
const util = @import("util");
const model_config = @import("../loader/model_config.zig");
const mm = @import("multimodal_decode.zig");
const vcn = @import("../hal/vcn.zig");

pub const SamplingParams = util.sampling.SamplingParams;
pub const ChatTemplate = model_config.ChatTemplateKind;

pub const RouteKind = enum {
    health,
    models,
    metrics,
    completions,
    chat_completions,
    anthropic_messages,
    not_found,
};

pub const EngineMetricsSnapshot = struct {
    active_requests: usize = 0,
    waiting_requests: usize = 0,
    max_active_seqs: usize = 8,
    tp_world: u32 = 1,
    kv_blocks_free: usize = 0,
    kv_blocks_total: usize = 0,
    total_radix_hits: u64 = 0,
    total_prefill_tokens_saved: u64 = 0,
    total_prefill_tokens_computed: u64 = 0,
    total_decode_steps: u64 = 0,
    total_megakernel_steps: u64 = 0,
    total_spec_steps: u64 = 0,
    total_spec_proposed: u64 = 0,
    total_spec_accepted: u64 = 0,
    total_vision_calls: u64 = 0,
    total_vcn_decodes: u64 = 0,
    total_preemptions: u64 = 0,
    total_radix_evictions: u64 = 0,
    total_ragged_steps: u64 = 0,
    total_requests_completed: u64 = 0,
    total_requests_cancelled: u64 = 0,
};

pub const ServerMetricsSnapshot = struct {
    engine: EngineMetricsSnapshot = .{},
    active_connections: usize = 0,
    http_err_400: u64 = 0,
    http_err_413: u64 = 0,
    http_err_422: u64 = 0,
    http_err_500: u64 = 0,
};

pub const ParsedApiRequest = struct {
    allocator: std.mem.Allocator,
    route: RouteKind,
    model_name: []u8,
    prompt_text: []u8,
    images: []mm.DecodedImage,
    sampling: SamplingParams,

    pub fn deinit(self: *ParsedApiRequest) void {
        self.allocator.free(self.model_name);
        self.allocator.free(self.prompt_text);
        for (self.images) |*img| img.deinit();
        self.allocator.free(self.images);
    }
};

pub fn matchRoute(method: []const u8, target: []const u8) RouteKind {
    const q = std.mem.indexOfScalar(u8, target, '?') orelse target.len;
    const path = target[0..q];
    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/health")) return .health;
    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/v1/models")) return .models;
    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/metrics")) return .metrics;
    if (std.mem.eql(u8, method, "POST") and std.mem.eql(u8, path, "/v1/completions")) return .completions;
    if (std.mem.eql(u8, method, "POST") and std.mem.eql(u8, path, "/v1/chat/completions")) return .chat_completions;
    if (std.mem.eql(u8, method, "POST") and std.mem.eql(u8, path, "/v1/messages")) return .anthropic_messages;
    return .not_found;
}

fn jsonFloat(v: std.json.Value) ?f32 {
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

fn appendImageDataUri(
    allocator: std.mem.Allocator,
    uri: []const u8,
    prompt_out: *std.ArrayList(u8),
    imgs_out: *std.ArrayList(mm.DecodedImage),
    opts: ParseOpts,
) !void {
    if (uri.len == 0) return error.InvalidDataUri;
    if (!opts.supports_vision) return error.VisionNotSupportedYet;
    if (std.mem.startsWith(u8, uri, "data:video/x-motion-jpeg") or std.mem.startsWith(u8, uri, "data:video/mjpeg")) {
        const raw = mm.parseDataUri(allocator, uri) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidMediaPayload,
        };
        defer allocator.free(raw);
        const frames = try vcn.splitMjpegFrames(allocator, raw, 32);
        defer allocator.free(frames);
        if (frames.len == 0) return error.InvalidMediaPayload;
        for (frames) |frame| {
            const img = mm.decodeImageBytesOpts(allocator, frame, opts.allow_vcn_defer) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.InvalidMediaPayload,
            };
            try imgs_out.append(allocator, img);
            try prompt_out.appendSlice(allocator, "<|content_image|>");
        }
        return;
    }
    if (std.mem.startsWith(u8, uri, "data:video/")) return error.UnsupportedMediaType;
    const raw = mm.parseDataUri(allocator, uri) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidMediaPayload,
    };
    defer allocator.free(raw);
    const img = mm.decodeImageBytesOpts(allocator, raw, opts.allow_vcn_defer) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.UnsupportedImageFormat,
        error.UnsupportedPpm,
        error.UnsupportedBmp,
        error.UnsupportedPng,
        => return error.InvalidMediaPayload,
        else => return error.InvalidMediaPayload,
    };
    try imgs_out.append(allocator, img);
    try prompt_out.appendSlice(allocator, "<|content_image|>");
}

fn appendMediaFramesFromArray(
    allocator: std.mem.Allocator,
    items: []const std.json.Value,
    prompt_out: *std.ArrayList(u8),
    imgs_out: *std.ArrayList(mm.DecodedImage),
    opts: ParseOpts,
) !void {
    for (items) |fv| {
        const uri: []const u8 = switch (fv) {
            .string => |s| s,
            .object => |fo| if (fo.get("url")) |uv| (if (uv == .string) uv.string else "") else "",
            else => "",
        };
        try appendImageDataUri(allocator, uri, prompt_out, imgs_out, opts);
    }
}

fn appendContentValue(
    allocator: std.mem.Allocator,
    val: std.json.Value,
    prompt_out: *std.ArrayList(u8),
    imgs_out: *std.ArrayList(mm.DecodedImage),
    opts: ParseOpts,
) !void {
    switch (val) {
        .string => |s| try prompt_out.appendSlice(allocator, s),
        .array => |arr| {
            for (arr.items) |part| {
                const obj = switch (part) {
                    .object => |o| o,
                    else => continue,
                };
                const ptype = if (obj.get("type")) |tv| switch (tv) {
                    .string => |s| s,
                    else => "",
                } else "";

                if (std.mem.eql(u8, ptype, "text")) {
                    if (obj.get("text")) |tx| {
                        if (tx == .string) try prompt_out.appendSlice(allocator, tx.string);
                    }
                } else if (std.mem.eql(u8, ptype, "image_url")) {
                    const iu = obj.get("image_url") orelse return error.InvalidDataUri;
                    const url = switch (iu) {
                        .object => |io| if (io.get("url")) |uv| (if (uv == .string) uv.string else "") else "",
                        .string => |s| s,
                        else => "",
                    };
                    try appendImageDataUri(allocator, url, prompt_out, imgs_out, opts);
                } else if (std.mem.eql(u8, ptype, "video_url")) {
                    if (!opts.supports_vision) return error.VisionNotSupportedYet;
                    if (obj.get("video_url")) |vu| {
                        switch (vu) {
                            .string => |s| try appendImageDataUri(allocator, s, prompt_out, imgs_out, opts),
                            .object => |vo| {
                                if (vo.get("frames")) |fv| {
                                    if (fv != .array or fv.array.items.len == 0) return error.InvalidDataUri;
                                    try appendMediaFramesFromArray(allocator, fv.array.items, prompt_out, imgs_out, opts);
                                } else if (vo.get("url")) |uv| {
                                    if (uv != .string) return error.InvalidDataUri;
                                    try appendImageDataUri(allocator, uv.string, prompt_out, imgs_out, opts);
                                } else return error.InvalidDataUri;
                            },
                            else => return error.InvalidDataUri,
                        }
                    } else if (obj.get("frames")) |fv| {
                        if (fv != .array or fv.array.items.len == 0) return error.InvalidDataUri;
                        try appendMediaFramesFromArray(allocator, fv.array.items, prompt_out, imgs_out, opts);
                    } else return error.InvalidDataUri;
                } else if (std.mem.eql(u8, ptype, "video")) {
                    if (!opts.supports_vision) return error.VisionNotSupportedYet;
                    if (obj.get("frames")) |fv| {
                        if (fv != .array or fv.array.items.len == 0) return error.InvalidDataUri;
                        try appendMediaFramesFromArray(allocator, fv.array.items, prompt_out, imgs_out, opts);
                    } else if (obj.get("video")) |vv| {
                        switch (vv) {
                            .string => |s| try appendImageDataUri(allocator, s, prompt_out, imgs_out, opts),
                            .array => |va| try appendMediaFramesFromArray(allocator, va.items, prompt_out, imgs_out, opts),
                            .object => |vo| {
                                if (vo.get("frames")) |fv| {
                                    if (fv != .array or fv.array.items.len == 0) return error.InvalidDataUri;
                                    try appendMediaFramesFromArray(allocator, fv.array.items, prompt_out, imgs_out, opts);
                                } else if (vo.get("url")) |uv| {
                                    if (uv != .string) return error.InvalidDataUri;
                                    try appendImageDataUri(allocator, uv.string, prompt_out, imgs_out, opts);
                                } else return error.InvalidDataUri;
                            },
                            else => return error.InvalidDataUri,
                        }
                    } else return error.InvalidDataUri;
                } else if (std.mem.eql(u8, ptype, "image")) {
                    if (!opts.supports_vision) return error.VisionNotSupportedYet;
                    const src_v = obj.get("source") orelse return error.InvalidDataUri;
                    const src_obj = switch (src_v) {
                        .object => |o| o,
                        else => return error.InvalidDataUri,
                    };
                    if (src_obj.get("type")) |stv| {
                        if (stv != .string or !std.mem.eql(u8, stv.string, "base64")) return error.InvalidDataUri;
                    }
                    const dv = src_obj.get("data") orelse return error.InvalidDataUri;
                    if (dv != .string or dv.string.len == 0) return error.InvalidDataUri;
                    const raw = mm.decodeBase64(allocator, dv.string) catch |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        else => return error.InvalidMediaPayload,
                    };
                    defer allocator.free(raw);
                    const img = mm.decodeImageBytesOpts(allocator, raw, opts.allow_vcn_defer) catch |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        else => return error.InvalidMediaPayload,
                    };
                    try imgs_out.append(allocator, img);
                    try prompt_out.appendSlice(allocator, "<|content_image|>");
                }
            }
        },
        else => {},
    }
}

fn appendChatTurn(
    allocator: std.mem.Allocator,
    prompt: *std.ArrayList(u8),
    role: []const u8,
    content_val: ?std.json.Value,
    images: *std.ArrayList(mm.DecodedImage),
    opts: ParseOpts,
) !void {
    const start_tag = switch (opts.template) {
        .inkling2 => "<|start|>",
        .chatml => "<|im_start|>",
    };
    const end_tag = switch (opts.template) {
        .inkling2 => "<|end|>\n",
        .chatml => "<|im_end|>\n",
    };
    try prompt.appendSlice(allocator, start_tag);
    try prompt.appendSlice(allocator, role);
    try prompt.append(allocator, '\n');
    if (content_val) |cv| {
        try appendContentValue(allocator, cv, prompt, images, opts);
    }
    try prompt.appendSlice(allocator, end_tag);
}

fn appendChatAssistantPrefix(allocator: std.mem.Allocator, prompt: *std.ArrayList(u8), template: ChatTemplate) !void {
    try prompt.appendSlice(allocator, switch (template) {
        .inkling2 => "<|start|>assistant\n",
        .chatml => "<|im_start|>assistant\n",
    });
}

pub const ParseOpts = struct {
    template: ChatTemplate = .inkling2,
    allow_vcn_defer: bool = true,
    supports_vision: bool = true,
};

pub fn parseApiRequest(allocator: std.mem.Allocator, method: []const u8, target: []const u8, body: []const u8) !ParsedApiRequest {
    return parseApiRequestWithOpts(allocator, method, target, body, "inkling-2-mini", .{});
}

pub fn parseApiRequestWithDefault(
    allocator: std.mem.Allocator,
    method: []const u8,
    target: []const u8,
    body: []const u8,
    default_model_name: []const u8,
) !ParsedApiRequest {
    return parseApiRequestWithOpts(allocator, method, target, body, default_model_name, .{});
}

pub fn parseApiRequestWithTemplate(
    allocator: std.mem.Allocator,
    method: []const u8,
    target: []const u8,
    body: []const u8,
    default_model_name: []const u8,
    template: ChatTemplate,
) !ParsedApiRequest {
    return parseApiRequestWithOpts(allocator, method, target, body, default_model_name, .{ .template = template });
}

pub fn parseApiRequestWithOpts(
    allocator: std.mem.Allocator,
    method: []const u8,
    target: []const u8,
    body: []const u8,
    default_model_name: []const u8,
    opts: ParseOpts,
) !ParsedApiRequest {
    const template = opts.template;
    const route = matchRoute(method, target);
    var model_name: []u8 = try allocator.dupe(u8, default_model_name);
    errdefer allocator.free(model_name);

    var prompt = std.ArrayList(u8).empty;
    errdefer prompt.deinit(allocator);
    var images = std.ArrayList(mm.DecodedImage).empty;
    errdefer {
        for (images.items) |*im| im.deinit();
        images.deinit(allocator);
    }

    var sampling = SamplingParams{ .seed = 0x1234_5678_9ABC_DEF0 };
    if (route == .health or route == .models or route == .metrics or route == .not_found or body.len == 0) {
        return .{
            .allocator = allocator,
            .route = route,
            .model_name = model_name,
            .prompt_text = try prompt.toOwnedSlice(allocator),
            .images = try images.toOwnedSlice(allocator),
            .sampling = sampling,
        };
    }

    var parse_arena = std.heap.ArenaAllocator.init(allocator);
    defer parse_arena.deinit();
    const parsed = std.json.parseFromSlice(std.json.Value, parse_arena.allocator(), body, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidJsonBody,
    };
    const root = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidJsonBody,
    };

    if (root.get("model")) |mv| {
        if (mv == .string) {
            allocator.free(model_name);
            model_name = try allocator.dupe(u8, mv.string);
        }
    }
    if (root.get("max_tokens")) |mt| {
        if (mt == .integer and mt.integer > 0) sampling.max_tokens = @intCast(mt.integer);
    } else if (root.get("max_completion_tokens")) |mt2| {
        if (mt2 == .integer and mt2.integer > 0) sampling.max_tokens = @intCast(mt2.integer);
    }
    if (root.get("temperature")) |tv| {
        if (jsonFloat(tv)) |f| sampling.temperature = @max(f, 0.0);
    }
    if (root.get("top_p")) |pv| {
        if (jsonFloat(pv)) |f| sampling.top_p = std.math.clamp(f, 0.0, 1.0);
    }
    if (root.get("top_k")) |kv| {
        if (kv == .integer and kv.integer >= 0) sampling.top_k = @intCast(kv.integer);
    }
    if (root.get("seed")) |sv| {
        if (sv == .integer) sampling.seed = @bitCast(sv.integer);
    }
    if (root.get("stream")) |stv| {
        if (stv == .bool) sampling.stream = stv.bool;
    }

    switch (route) {
        .completions => {
            if (root.get("prompt")) |pv| {
                if (pv == .string) {
                    try prompt.appendSlice(allocator, pv.string);
                } else if (pv == .array and pv.array.items.len > 0) {
                    if (pv.array.items[0] == .string) try prompt.appendSlice(allocator, pv.array.items[0].string);
                }
            }
        },
        .chat_completions => {
            if (root.get("messages")) |msgs_v| {
                if (msgs_v == .array) {
                    for (msgs_v.array.items) |msg_v| {
                        const m_obj = switch (msg_v) {
                            .object => |o| o,
                            else => continue,
                        };
                        const role = if (m_obj.get("role")) |rv| (if (rv == .string) rv.string else "user") else "user";
                        try appendChatTurn(allocator, &prompt, role, m_obj.get("content"), &images, opts);
                    }
                    try appendChatAssistantPrefix(allocator, &prompt, template);
                }
            }
        },
        .anthropic_messages => {
            if (root.get("system")) |sys_v| {
                try appendChatTurn(allocator, &prompt, "system", sys_v, &images, opts);
            }
            if (root.get("messages")) |msgs_v| {
                if (msgs_v == .array) {
                    for (msgs_v.array.items) |msg_v| {
                        const m_obj = switch (msg_v) {
                            .object => |o| o,
                            else => continue,
                        };
                        const role = if (m_obj.get("role")) |rv| (if (rv == .string) rv.string else "user") else "user";
                        try appendChatTurn(allocator, &prompt, role, m_obj.get("content"), &images, opts);
                    }
                    try appendChatAssistantPrefix(allocator, &prompt, template);
                }
            }
        },
        else => {},
    }

    return .{
        .allocator = allocator,
        .route = route,
        .model_name = model_name,
        .prompt_text = try prompt.toOwnedSlice(allocator),
        .images = try images.toOwnedSlice(allocator),
        .sampling = sampling,
    };
}

pub fn appendJsonEscaped(allocator: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(allocator, '"');
    for (s) |c| {
        switch (c) {
            '"' => try out.appendSlice(allocator, "\\\""),
            '\\' => try out.appendSlice(allocator, "\\\\"),
            '\n' => try out.appendSlice(allocator, "\\n"),
            '\r' => try out.appendSlice(allocator, "\\r"),
            '\t' => try out.appendSlice(allocator, "\\t"),
            0x08 => try out.appendSlice(allocator, "\\b"),
            0x0c => try out.appendSlice(allocator, "\\f"),
            else => {
                if (c < 0x20) {
                    var buf: [6]u8 = undefined;
                    const esc = try std.fmt.bufPrint(&buf, "\\u{x:0>4}", .{c});
                    try out.appendSlice(allocator, esc);
                } else {
                    try out.append(allocator, c);
                }
            },
        }
    }
    try out.append(allocator, '"');
}

pub fn formatHealthJson(allocator: std.mem.Allocator) ![]u8 {
    return try allocator.dupe(u8, "{\"status\":\"ok\",\"engine\":\"hix2\",\"backend\":\"kfd_aql\",\"zero_rocm\":true}\n");
}

pub fn formatModelsJson(allocator: std.mem.Allocator, model_id: []const u8) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "{\"object\":\"list\",\"data\":[{\"id\":");
    try appendJsonEscaped(allocator, &out, model_id);
    try out.appendSlice(allocator, ",\"object\":\"model\",\"owned_by\":\"hix2\"}]}\n");
    return try out.toOwnedSlice(allocator);
}

pub fn formatApiErrorJson(allocator: std.mem.Allocator, err_type: []const u8, message: []const u8) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "{\"error\":{\"type\":");
    try appendJsonEscaped(allocator, &out, err_type);
    try out.appendSlice(allocator, ",\"message\":");
    try appendJsonEscaped(allocator, &out, message);
    try out.appendSlice(allocator, "}}\n");
    return try out.toOwnedSlice(allocator);
}

pub fn formatPrometheusMetrics(allocator: std.mem.Allocator, m: ServerMetricsSnapshot) ![]u8 {
    const e = m.engine;
    return try std.fmt.allocPrint(
        allocator,
        \\# TYPE hix2_requests_active gauge
        \\hix2_requests_active {d}
        \\# TYPE hix2_requests_waiting gauge
        \\hix2_requests_waiting {d}
        \\# TYPE hix2_connections_active gauge
        \\hix2_connections_active {d}
        \\# TYPE hix2_tp_world_size gauge
        \\hix2_tp_world_size {d}
        \\# TYPE hix2_kv_blocks_free gauge
        \\hix2_kv_blocks_free {d}
        \\# TYPE hix2_kv_blocks_total gauge
        \\hix2_kv_blocks_total {d}
        \\# TYPE hix2_requests_completed_total counter
        \\hix2_requests_completed_total {d}
        \\# TYPE hix2_requests_cancelled_total counter
        \\hix2_requests_cancelled_total {d}
        \\# TYPE hix2_http_errors_total counter
        \\hix2_http_errors_total{{code="400"}} {d}
        \\hix2_http_errors_total{{code="413"}} {d}
        \\hix2_http_errors_total{{code="422"}} {d}
        \\hix2_http_errors_total{{code="500"}} {d}
        \\# TYPE hix2_radix_hits_total counter
        \\hix2_radix_hits_total {d}
        \\# TYPE hix2_prefill_tokens_saved_total counter
        \\hix2_prefill_tokens_saved_total {d}
        \\# TYPE hix2_prefill_tokens_computed_total counter
        \\hix2_prefill_tokens_computed_total {d}
        \\# TYPE hix2_decode_steps_total counter
        \\hix2_decode_steps_total {d}
        \\# TYPE hix2_megakernel_steps_total counter
        \\hix2_megakernel_steps_total {d}
        \\# TYPE hix2_spec_steps_total counter
        \\hix2_spec_steps_total {d}
        \\# TYPE hix2_spec_proposed_total counter
        \\hix2_spec_proposed_total {d}
        \\# TYPE hix2_spec_accepted_total counter
        \\hix2_spec_accepted_total {d}
        \\# TYPE hix2_vision_calls_total counter
        \\hix2_vision_calls_total {d}
        \\# TYPE hix2_vcn_decodes_total counter
        \\hix2_vcn_decodes_total {d}
        \\# TYPE hix2_requests_preempted_total counter
        \\hix2_requests_preempted_total {d}
        \\# TYPE hix2_radix_blocks_evicted_total counter
        \\hix2_radix_blocks_evicted_total {d}
        \\# TYPE hix2_ragged_steps_total counter
        \\hix2_ragged_steps_total {d}
        \\
    ,
        .{
            e.active_requests,
            e.waiting_requests,
            m.active_connections,
            e.tp_world,
            e.kv_blocks_free,
            e.kv_blocks_total,
            e.total_requests_completed,
            e.total_requests_cancelled,
            m.http_err_400,
            m.http_err_413,
            m.http_err_422,
            m.http_err_500,
            e.total_radix_hits,
            e.total_prefill_tokens_saved,
            e.total_prefill_tokens_computed,
            e.total_decode_steps,
            e.total_megakernel_steps,
            e.total_spec_steps,
            e.total_spec_proposed,
            e.total_spec_accepted,
            e.total_vision_calls,
            e.total_vcn_decodes,
            e.total_preemptions,
            e.total_radix_evictions,
            e.total_ragged_steps,
        },
    );
}

pub fn formatCompletionJson(
    allocator: std.mem.Allocator,
    req_id: u64,
    model_name: []const u8,
    text: []const u8,
    prompt_tokens: usize,
    completion_tokens: usize,
    finish_reason: []const u8,
) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    var buf: [256]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "{{\"id\":\"cmpl-hix2-{d}\",\"object\":\"text_completion\",\"model\":", .{req_id}));
    try appendJsonEscaped(allocator, &out, model_name);
    try out.appendSlice(allocator, ",\"choices\":[{\"index\":0,\"text\":");
    try appendJsonEscaped(allocator, &out, text);
    try out.appendSlice(allocator, try std.fmt.bufPrint(
        &buf,
        ",\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}\n",
        .{ finish_reason, prompt_tokens, completion_tokens, prompt_tokens + completion_tokens },
    ));
    return try out.toOwnedSlice(allocator);
}

pub fn formatChatCompletionJson(
    allocator: std.mem.Allocator,
    req_id: u64,
    model_name: []const u8,
    text: []const u8,
    prompt_tokens: usize,
    completion_tokens: usize,
    finish_reason: []const u8,
) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    var buf: [256]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "{{\"id\":\"chatcmpl-hix2-{d}\",\"object\":\"chat.completion\",\"model\":", .{req_id}));
    try appendJsonEscaped(allocator, &out, model_name);
    try out.appendSlice(allocator, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
    try appendJsonEscaped(allocator, &out, text);
    try out.appendSlice(allocator, try std.fmt.bufPrint(
        &buf,
        "}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}\n",
        .{ finish_reason, prompt_tokens, completion_tokens, prompt_tokens + completion_tokens },
    ));
    return try out.toOwnedSlice(allocator);
}

pub fn formatAnthropicMessageJson(
    allocator: std.mem.Allocator,
    req_id: u64,
    model_name: []const u8,
    text: []const u8,
    input_tokens: usize,
    output_tokens: usize,
    stop_reason: []const u8,
) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    var buf: [256]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "{{\"id\":\"msg_hix2_{d}\",\"type\":\"message\",\"role\":\"assistant\",\"model\":", .{req_id}));
    try appendJsonEscaped(allocator, &out, model_name);
    try out.appendSlice(allocator, ",\"content\":[{\"type\":\"text\",\"text\":");
    try appendJsonEscaped(allocator, &out, text);
    try out.appendSlice(allocator, try std.fmt.bufPrint(
        &buf,
        "}}],\"stop_reason\":\"{s}\",\"usage\":{{\"input_tokens\":{d},\"output_tokens\":{d}}}}}\n",
        .{ stop_reason, input_tokens, output_tokens },
    ));
    return try out.toOwnedSlice(allocator);
}

pub fn formatOpenAiSseDelta(
    allocator: std.mem.Allocator,
    is_chat: bool,
    req_id: u64,
    model_name: []const u8,
    delta_text: []const u8,
    finish_reason: ?[]const u8,
) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    var buf: [256]u8 = undefined;
    if (is_chat) {
        try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "data: {{\"id\":\"chatcmpl-hix2-{d}\",\"object\":\"chat.completion.chunk\",\"model\":", .{req_id}));
        try appendJsonEscaped(allocator, &out, model_name);
        try out.appendSlice(allocator, ",\"choices\":[{\"index\":0,\"delta\":{");
        if (delta_text.len > 0) {
            try out.appendSlice(allocator, "\"content\":");
            try appendJsonEscaped(allocator, &out, delta_text);
        }
        if (finish_reason) |fr| {
            try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "}},\"finish_reason\":\"{s}\"}}]}}\n\n", .{fr}));
        } else {
            try out.appendSlice(allocator, "},\"finish_reason\":null}]}\n\n");
        }
    } else {
        try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "data: {{\"id\":\"cmpl-hix2-{d}\",\"object\":\"text_completion\",\"model\":", .{req_id}));
        try appendJsonEscaped(allocator, &out, model_name);
        try out.appendSlice(allocator, ",\"choices\":[{\"index\":0,\"text\":");
        try appendJsonEscaped(allocator, &out, delta_text);
        if (finish_reason) |fr| {
            try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, ",\"finish_reason\":\"{s}\"}}]}}\n\n", .{fr}));
        } else {
            try out.appendSlice(allocator, ",\"finish_reason\":null}]}\n\n");
        }
    }
    return try out.toOwnedSlice(allocator);
}

pub fn formatAnthropicSseStart(
    allocator: std.mem.Allocator,
    req_id: u64,
    model_name: []const u8,
    input_tokens: usize,
) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    var buf: [256]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(
        &buf,
        "event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"id\":\"msg_hix2_{d}\",\"type\":\"message\",\"role\":\"assistant\",\"model\":",
        .{req_id},
    ));
    try appendJsonEscaped(allocator, &out, model_name);
    try out.appendSlice(allocator, try std.fmt.bufPrint(
        &buf,
        ",\"content\":[],\"usage\":{{\"input_tokens\":{d},\"output_tokens\":0}}}}}}\n\nevent: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}\n\n",
        .{input_tokens},
    ));
    return try out.toOwnedSlice(allocator);
}

pub fn formatAnthropicSseDelta(allocator: std.mem.Allocator, delta_text: []const u8) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":");
    try appendJsonEscaped(allocator, &out, delta_text);
    try out.appendSlice(allocator, "}}\n\n");
    return try out.toOwnedSlice(allocator);
}

pub fn formatAnthropicSseStop(allocator: std.mem.Allocator, output_tokens: usize, stop_reason: []const u8) ![]u8 {
    return try std.fmt.allocPrint(
        allocator,
        "event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":0}}\n\nevent: message_delta\ndata: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"{s}\"}},\"usage\":{{\"output_tokens\":{d}}}}}\n\nevent: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n",
        .{ stop_reason, output_tokens },
    );
}

test "OpenAI chat/completions + multimodal + Anthropic messages parsing & SSE formatting" {
    const allocator = std.testing.allocator;

    // 1x1 PPM base64: "P6\n1 1\n255\n" + {1,2,3}
    const ppm_raw = "P6\n1 1\n255\n\x01\x02\x03";
    const b64_len = std.base64.standard.Encoder.calcSize(ppm_raw.len);
    const b64 = try allocator.alloc(u8, b64_len);
    defer allocator.free(b64);
    _ = std.base64.standard.Encoder.encode(b64, ppm_raw);

    const chat_body = try std.fmt.allocPrint(
        allocator,
        "{{\"model\":\"inkling-2-mini\",\"stream\":true,\"max_tokens\":8,\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"text\",\"text\":\"Describe \"}},{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"data:image/x-portable-pixmap;base64,{s}\"}}}}]}}]}}",
        .{b64},
    );
    defer allocator.free(chat_body);

    var req = try parseApiRequest(allocator, "POST", "/v1/chat/completions", chat_body);
    defer req.deinit();
    try std.testing.expectEqual(RouteKind.chat_completions, req.route);
    try std.testing.expect(req.sampling.stream);
    try std.testing.expectEqual(@as(u32, 8), req.sampling.max_tokens);
    try std.testing.expectEqual(@as(usize, 1), req.images.len);
    try std.testing.expect(std.mem.indexOf(u8, req.prompt_text, "<|content_image|>") != null);

    const sse = try formatOpenAiSseDelta(allocator, true, 7, req.model_name, "hi\n\"you\"", null);
    defer allocator.free(sse);
    try std.testing.expect(std.mem.indexOf(u8, sse, "\"content\":\"hi\\n\\\"you\\\"\"") != null);

    const ant_start = try formatAnthropicSseStart(allocator, 3, "inkling-2-mini", 12);
    defer allocator.free(ant_start);
    try std.testing.expect(std.mem.indexOf(u8, ant_start, "event: message_start") != null);
    const ant_delta = try formatAnthropicSseDelta(allocator, "ok");
    defer allocator.free(ant_delta);
    try std.testing.expect(std.mem.indexOf(u8, ant_delta, "event: content_block_delta") != null);
}

test "Prometheus /metrics, error JSON formatting, and video_url frame-list parsing" {
    const allocator = std.testing.allocator;

    try std.testing.expectEqual(RouteKind.metrics, matchRoute("GET", "/metrics"));
    try std.testing.expectEqual(RouteKind.metrics, matchRoute("GET", "/metrics?format=prom"));

    const prom = try formatPrometheusMetrics(allocator, .{
        .engine = .{
            .active_requests = 2,
            .waiting_requests = 1,
            .tp_world = 4,
            .kv_blocks_free = 100,
            .kv_blocks_total = 128,
            .total_requests_completed = 7,
            .total_requests_cancelled = 1,
            .total_vision_calls = 3,
        },
        .active_connections = 3,
        .http_err_400 = 1,
        .http_err_413 = 2,
        .http_err_422 = 3,
        .http_err_500 = 0,
    });
    defer allocator.free(prom);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_requests_active 2") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_http_errors_total{code=\"413\"} 2") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_requests_cancelled_total 1") != null);

    const err_json = try formatApiErrorJson(allocator, "invalid_request_error", "bad \"json\"\nline");
    defer allocator.free(err_json);
    try std.testing.expect(std.mem.indexOf(u8, err_json, "\"type\":\"invalid_request_error\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, err_json, "\"message\":\"bad \\\"json\\\"\\nline\"") != null);

    // 2-frame video_url list
    const ppm_raw = "P6\n1 1\n255\n\x10\x20\x30";
    const b64_len = std.base64.standard.Encoder.calcSize(ppm_raw.len);
    const b64 = try allocator.alloc(u8, b64_len);
    defer allocator.free(b64);
    _ = std.base64.standard.Encoder.encode(b64, ppm_raw);

    const vid_body = try std.fmt.allocPrint(
        allocator,
        "{{\"model\":\"inkling-2-mini\",\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"video_url\",\"video_url\":{{\"frames\":[\"data:image/x-portable-pixmap;base64,{s}\",\"data:image/x-portable-pixmap;base64,{s}\"]}}}},{{\"type\":\"text\",\"text\":\"Describe clip\"}}]}}]}}",
        .{ b64, b64 },
    );
    defer allocator.free(vid_body);

    var vid_req = try parseApiRequest(allocator, "POST", "/v1/chat/completions", vid_body);
    defer vid_req.deinit();
    try std.testing.expectEqual(@as(usize, 2), vid_req.images.len);
    const first_m = std.mem.indexOf(u8, vid_req.prompt_text, "<|content_image|>") orelse return error.TestUnexpectedResult;
    try std.testing.expect(std.mem.indexOfPos(u8, vid_req.prompt_text, first_m + "<|content_image|>".len, "<|content_image|>") != null);

    // Raw video container URI cleanly returns error.UnsupportedMediaType (mapped to HTTP 422)
    const raw_vid_body = "{\"model\":\"inkling-2-mini\",\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"video_url\",\"video_url\":{\"url\":\"data:video/mp4;base64,AAAA\"}}]}]}";
    try std.testing.expectError(error.UnsupportedMediaType, parseApiRequest(allocator, "POST", "/v1/chat/completions", raw_vid_body));
}

test "formatModelsJson escapes custom served model ids and parseApiRequestWithDefault uses default" {
    const allocator = std.testing.allocator;
    const j = try formatModelsJson(allocator, "BlivionIaG/Inkling-2-Mini-HI2-3.5bpw");
    defer allocator.free(j);
    try std.testing.expect(std.mem.indexOf(u8, j, "\"id\":\"BlivionIaG/Inkling-2-Mini-HI2-3.5bpw\"") != null);

    const no_model = "{\"prompt\":\"hello\"}";
    var req = try parseApiRequestWithDefault(allocator, "POST", "/v1/completions", no_model, "custom/model-1");
    defer req.deinit();
    try std.testing.expectEqualStrings("custom/model-1", req.model_name);
}

test "parseApiRequestWithTemplate formats ChatML for OpenAI and Anthropic routes" {
    const allocator = std.testing.allocator;
    const oai_body = "{\"model\":\"qwen4-35b\",\"messages\":[{\"role\":\"system\",\"content\":\"Be concise.\"},{\"role\":\"user\",\"content\":\"Hi\"}]}";
    var oai_req = try parseApiRequestWithTemplate(allocator, "POST", "/v1/chat/completions", oai_body, "qwen4-35b", .chatml);
    defer oai_req.deinit();
    try std.testing.expectEqualStrings(
        "<|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n",
        oai_req.prompt_text,
    );

    const ant_body = "{\"model\":\"qwen4-35b\",\"system\":\"Sys\",\"messages\":[{\"role\":\"user\",\"content\":\"Ping\"}]}";
    var ant_req = try parseApiRequestWithTemplate(allocator, "POST", "/v1/messages", ant_body, "qwen4-35b", .chatml);
    defer ant_req.deinit();
    try std.testing.expectEqualStrings(
        "<|im_start|>system\nSys<|im_end|>\n<|im_start|>user\nPing<|im_end|>\n<|im_start|>assistant\n",
        ant_req.prompt_text,
    );
}

test "parseApiRequestWithOpts rejects vision when unsupported and decodes JPEG CPU fallback when VCN disabled" {
    const allocator = std.testing.allocator;
    const vcn_mod = @import("../hal/vcn.zig");
    const b64_len = std.base64.standard.Encoder.calcSize(vcn_mod.TEST_JPEG_64X64.len);
    const b64_buf = try allocator.alloc(u8, b64_len);
    defer allocator.free(b64_buf);
    _ = std.base64.standard.Encoder.encode(b64_buf, &vcn_mod.TEST_JPEG_64X64);

    const body = try std.fmt.allocPrint(
        allocator,
        "{{\"model\":\"test\",\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"data:image/jpeg;base64,{s}\"}}}},{{\"type\":\"text\",\"text\":\"describe\"}}]}}]}}",
        .{b64_buf},
    );
    defer allocator.free(body);

    try std.testing.expectError(
        error.VisionNotSupportedYet,
        parseApiRequestWithOpts(allocator, "POST", "/v1/chat/completions", body, "test", .{
            .template = .chatml,
            .allow_vcn_defer = false,
            .supports_vision = false,
        }),
    );

    var cpu_req = try parseApiRequestWithOpts(allocator, "POST", "/v1/chat/completions", body, "test", .{
        .template = .chatml,
        .allow_vcn_defer = false,
        .supports_vision = true,
    });
    defer cpu_req.deinit();
    try std.testing.expectEqual(@as(usize, 1), cpu_req.images.len);
    try std.testing.expect(cpu_req.images[0].jpeg_bytes == null);
    try std.testing.expectEqual(@as(usize, 64 * 64 * 3), cpu_req.images[0].rgb.len);
}
