//! Shared JSON scanning, formatting, validation, and conservative tool-call
//! recovery helpers used across model families (`mistral5`, `qwen_xml`, `dsml`,
//! `muse_atem`, `inkling2`).
//!
//! Recovery is intentionally conservative: it repairs invalid backslash escapes
//! inside strings, raw `\n`/`\r`/`\t` control bytes inside strings, half-quoted
//! bare keys (`ident":`), unterminated quoted digit values when followed by a
//! structural delimiter or explicit family marker, and trailing commas before
//! `}`/`]`. It NEVER closes unterminated strings or unclosed `{`/`[` containers,
//! so truncated `max_tokens` payloads fall back to raw text.

const std = @import("std");

pub const IdStyle = enum {
    /// OpenAI-style deterministic ID: `call_{hex}_{index}`.
    generic,
    /// Mistral-5 fixed 9-char alphanumeric ID: `m5` + 7 hex digits.
    mistral9,
};

pub const StringEscapeMode = enum {
    plain,
    html_safe,
    /// Escapes `[` (`\u005B`) and `<` (`\u003C`) because Tekken added-token
    /// matching is byte-based even inside JSON strings.
    control_introducers,
};

pub fn isJsonWhitespace(c: u8) bool {
    return c == ' ' or c == '\t' or c == '\r' or c == '\n';
}

pub fn isValidToolName(name: []const u8) bool {
    if (name.len == 0) return false;
    for (name) |c| {
        const ok = (c >= 'a' and c <= 'z') or
            (c >= 'A' and c <= 'Z') or
            (c >= '0' and c <= '9') or
            c == '_' or c == '-' or c == '.';
        if (!ok) return false;
    }
    return true;
}

pub fn makeToolCallId(allocator: std.mem.Allocator, req_id: u64, index: usize, style: IdStyle) ![]u8 {
    return switch (style) {
        .generic => std.fmt.allocPrint(allocator, "call_{x}_{d}", .{ req_id, index }),
        .mistral9 => blk: {
            const hex = "0123456789abcdef";
            var value = req_id *% 16 +% @as(u64, @intCast(index));
            var buf: [9]u8 = undefined;
            buf[0] = 'm';
            buf[1] = '5';
            var i: usize = buf.len;
            while (i > 2) {
                i -= 1;
                buf[i] = hex[@intCast(value & 0xf)];
                value >>= 4;
            }
            break :blk allocator.dupe(u8, &buf);
        },
    };
}

pub fn appendJsonStringMode(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    s: []const u8,
    mode: StringEscapeMode,
) !void {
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
            '[' => if (mode == .control_introducers)
                try out.appendSlice(allocator, "\\u005B")
            else
                try out.append(allocator, c),
            '<' => switch (mode) {
                .control_introducers => try out.appendSlice(allocator, "\\u003C"),
                .html_safe => try out.appendSlice(allocator, "\\u003c"),
                .plain => try out.append(allocator, c),
            },
            '&' => if (mode == .html_safe)
                try out.appendSlice(allocator, "\\u0026")
            else
                try out.append(allocator, c),
            '>' => if (mode == .html_safe)
                try out.appendSlice(allocator, "\\u003e")
            else
                try out.append(allocator, c),
            '\'' => if (mode == .html_safe)
                try out.appendSlice(allocator, "\\u0027")
            else
                try out.append(allocator, c),
            else => {
                if (c < 0x20) {
                    var buf: [6]u8 = undefined;
                    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "\\u{x:0>4}", .{c}));
                } else {
                    try out.append(allocator, c);
                }
            },
        }
    }
    try out.append(allocator, '"');
}

/// JSON string serializer with optional HTML-safe escaping.
pub fn appendJsonString(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    s: []const u8,
    html_safe: bool,
) !void {
    return appendJsonStringMode(allocator, out, s, if (html_safe) .html_safe else .plain);
}

pub fn appendJsonValueMode(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    value: std.json.Value,
    mode: StringEscapeMode,
) !void {
    switch (value) {
        .null => try out.appendSlice(allocator, "null"),
        .bool => |b| try out.appendSlice(allocator, if (b) "true" else "false"),
        .integer => |i| {
            var buf: [64]u8 = undefined;
            try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "{d}", .{i}));
        },
        .float => |f| {
            var buf: [128]u8 = undefined;
            try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "{d}", .{f}));
        },
        .number_string => |s| try out.appendSlice(allocator, s),
        .string => |s| try appendJsonStringMode(allocator, out, s, mode),
        .array => |arr| {
            try out.append(allocator, '[');
            for (arr.items, 0..) |item, i| {
                if (i != 0) try out.append(allocator, ',');
                try appendJsonValueMode(allocator, out, item, mode);
            }
            try out.append(allocator, ']');
        },
        .object => |obj| {
            try out.append(allocator, '{');
            var it = obj.iterator();
            var i: usize = 0;
            while (it.next()) |entry| : (i += 1) {
                if (i != 0) try out.append(allocator, ',');
                try appendJsonStringMode(allocator, out, entry.key_ptr.*, mode);
                try out.append(allocator, ':');
                try appendJsonValueMode(allocator, out, entry.value_ptr.*, mode);
            }
            try out.append(allocator, '}');
        },
    }
}

/// Append a `std.json.Value` escaping control-token introducers (`[`, `<`)
/// while retaining object iteration order and exact numeric lexemes.
pub fn appendJsonValue(allocator: std.mem.Allocator, out: *std.ArrayList(u8), value: std.json.Value) !void {
    return appendJsonValueMode(allocator, out, value, .control_introducers);
}

/// Return the end of one JSON object/array, respecting nested values and
/// strings. The returned index is relative to `bytes` and includes the closing
/// bracket.
pub fn jsonValueEnd(bytes: []const u8) ?usize {
    var start: usize = 0;
    while (start < bytes.len and isJsonWhitespace(bytes[start])) start += 1;
    if (start >= bytes.len) return null;
    if (bytes[start] != '{' and bytes[start] != '[') return null;

    var depth: usize = 0;
    var in_string = false;
    var escaped = false;
    var i = start;
    while (i < bytes.len) : (i += 1) {
        const c = bytes[i];
        if (in_string) {
            if (escaped) {
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == '"') {
                in_string = false;
            }
            continue;
        }
        switch (c) {
            '"' => in_string = true,
            '{', '[' => depth += 1,
            '}', ']' => {
                if (depth == 0) return null;
                depth -= 1;
                if (depth == 0) return i + 1;
            },
            else => {},
        }
    }
    return null;
}

pub fn recoverValidJson(allocator: std.mem.Allocator, s: []const u8) !bool {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const parsed = std.json.parseFromSlice(std.json.Value, arena.allocator(), s, .{ .parse_numbers = false }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return false,
    };
    return parsed.value == .object or parsed.value == .array;
}

pub fn isBareKeyStart(c: u8) bool {
    return std.ascii.isAlphabetic(c) or c == '_' or c == '$';
}

pub fn isBareKeyChar(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_' or c == '$';
}

/// Returns the index immediately after `ident":` if `s[pos..]` starts with a
/// half-quoted bare JSON key (missing opening quote, e.g. `limit":`), else null.
pub fn matchHalfQuotedKeyEnd(s: []const u8, pos: usize) ?usize {
    if (pos >= s.len or !isBareKeyStart(s[pos])) return null;
    var j = pos + 1;
    while (j < s.len and isBareKeyChar(s[j])) : (j += 1) {}
    if (j + 1 < s.len and s[j] == '"' and s[j + 1] == ':') return j + 2;
    return null;
}

fn startsWithAnyMarker(slice: []const u8, markers: []const []const u8) bool {
    for (markers) |m| {
        if (m.len > 0 and std.mem.startsWith(u8, slice, m)) return true;
    }
    return false;
}

pub fn isValidJsonEscape(s: []const u8, slash_pos: usize) bool {
    if (slash_pos + 1 >= s.len) return false;
    return switch (s[slash_pos + 1]) {
        '"', '\\', '/', 'b', 'f', 'n', 'r', 't' => true,
        'u' => blk: {
            if (slash_pos + 6 > s.len) break :blk false;
            for (s[slash_pos + 2 .. slash_pos + 6]) |h| {
                const is_hex = (h >= '0' and h <= '9') or
                    (h >= 'a' and h <= 'f') or
                    (h >= 'A' and h <= 'F');
                if (!is_hex) break :blk false;
            }
            break :blk true;
        },
        else => false,
    };
}

/// Returns the index immediately after the digits of an unterminated quoted
/// integer value (e.g. `": "15}` or `": "15,"tail":`), or null. Never triggers
/// at EOF without a delimiter (so truncated max_tokens payloads stay rejected)
/// and guards against valid strings like `"15}"` or `"123,456"`.
pub fn matchUnterminatedDigitQuoteEnd(
    s: []const u8,
    quote_pos: usize,
    trailing_markers: []const []const u8,
) ?usize {
    if (quote_pos >= s.len or s[quote_pos] != '"') return null;
    var p = quote_pos;
    while (p > 0 and isJsonWhitespace(s[p - 1])) p -= 1;
    if (p == 0 or s[p - 1] != ':') return null;

    var j = quote_pos + 1;
    if (j >= s.len or s[j] < '0' or s[j] > '9') return null;
    while (j < s.len and s[j] >= '0' and s[j] <= '9') : (j += 1) {}
    const digit_end = j;
    while (j < s.len and isJsonWhitespace(s[j])) : (j += 1) {}
    if (j >= s.len) return null;

    if (s[j] == '}') {
        var after = j + 1;
        while (after < s.len and (isJsonWhitespace(s[after]) or s[after] == '}' or s[after] == ']')) : (after += 1) {}
        if (after == s.len or startsWithAnyMarker(s[after..], trailing_markers)) {
            return digit_end;
        }
        if (s[after] == ',') {
            var k = after + 1;
            while (k < s.len and isJsonWhitespace(s[k])) : (k += 1) {}
            if (k < s.len and (s[k] == '{' or matchHalfQuotedKeyEnd(s, k) != null)) {
                return digit_end;
            }
            if (k < s.len and s[k] == '"') {
                var m = k + 1;
                if (m < s.len and isBareKeyStart(s[m])) {
                    while (m < s.len and isBareKeyChar(s[m])) : (m += 1) {}
                    if (m < s.len and s[m] == '"') {
                        var colon = m + 1;
                        while (colon < s.len and isJsonWhitespace(s[colon])) : (colon += 1) {}
                        if (colon < s.len and s[colon] == ':') return digit_end;
                    }
                }
            }
        }
        return null;
    }

    if (s[j] == ',') {
        var k = j + 1;
        while (k < s.len and isJsonWhitespace(s[k])) : (k += 1) {}
        if (k >= s.len) return null;
        if (s[k] == '"') {
            var m = k + 1;
            if (m >= s.len or !isBareKeyStart(s[m])) return null;
            while (m < s.len and isBareKeyChar(s[m])) : (m += 1) {}
            if (m < s.len and s[m] == '"') {
                var colon = m + 1;
                while (colon < s.len and isJsonWhitespace(s[colon])) : (colon += 1) {}
                if (colon < s.len and s[colon] == ':') return digit_end;
            }
            return null;
        }
        if (matchHalfQuotedKeyEnd(s, k) != null) return digit_end;
    }
    return null;
}

/// Like `jsonValueEnd`, but recognizes half-quoted bare object keys (`ident":`)
/// and unterminated quoted digit values anywhere inside a `{...}` payload so
/// recovery can locate the true closing brace. Callers should prefer
/// `jsonValueEnd` first so valid strings containing trailing markers are never
/// truncated during recovery. Still rejects unterminated strings and unbalanced
/// containers (truncated payloads).
pub fn jsonValueEndWithHalfQuotedKeys(
    bytes: []const u8,
    trailing_markers: []const []const u8,
) ?usize {
    var start: usize = 0;
    while (start < bytes.len and isJsonWhitespace(bytes[start])) start += 1;
    if (start >= bytes.len or bytes[start] != '{') return null;

    var depth: usize = 0;
    var in_string = false;
    var escaped = false;
    var i = start;
    while (i < bytes.len) : (i += 1) {
        const c = bytes[i];
        if (in_string) {
            if (escaped) {
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == '"') {
                in_string = false;
            }
            continue;
        }
        if (matchHalfQuotedKeyEnd(bytes, i)) |key_end| {
            i = key_end - 1;
            continue;
        }
        switch (c) {
            '"' => {
                if (matchUnterminatedDigitQuoteEnd(bytes, i, trailing_markers)) |val_end| {
                    i = val_end - 1;
                } else {
                    in_string = true;
                }
            },
            '{', '[' => depth += 1,
            '}', ']' => {
                if (depth == 0) return null;
                depth -= 1;
                if (depth == 0) return i + 1;
            },
            else => {},
        }
    }
    return null;
}

fn endsAtBoundary(bytes: []const u8, end: usize, trailing_markers: []const []const u8) bool {
    var after = end;
    while (after < bytes.len and isJsonWhitespace(bytes[after])) : (after += 1) {}
    return after == bytes.len or startsWithAnyMarker(bytes[after..], trailing_markers);
}

/// Locates the end of a JSON object/array starting at `bytes`.
/// Prefers strict `jsonValueEnd` when it stops at EOF or one of
/// `trailing_markers` (so valid strings containing markers like
/// `"15}[TOOL_CALLS]"` are never truncated), and falls back to
/// `jsonValueEndWithHalfQuotedKeys` when strict scanning fails or stops before
/// another delimiter (e.g. a half-quoted key whose value is a nested `{...}`).
pub fn findToolJsonEnd(bytes: []const u8, trailing_markers: []const []const u8) ?usize {
    const strict_end = jsonValueEnd(bytes);
    if (strict_end) |end| {
        if (endsAtBoundary(bytes, end, trailing_markers)) return end;
    }
    if (jsonValueEndWithHalfQuotedKeys(bytes, trailing_markers)) |end| {
        return end;
    }
    return strict_end;
}

pub fn recoverQuoteBareKeys(allocator: std.mem.Allocator, s: []const u8) !?[]u8 {
    var out = std.ArrayList(u8).empty;
    defer out.deinit(allocator);
    var changed = false;
    var in_str = false;
    var esc = false;
    var i: usize = 0;
    while (i < s.len) : (i += 1) {
        const ch = s[i];
        if (in_str) {
            try out.append(allocator, ch);
            if (esc) esc = false else if (ch == '\\') esc = true else if (ch == '"') in_str = false;
            continue;
        }
        if (ch == '"') {
            in_str = true;
            try out.append(allocator, ch);
            continue;
        }
        if (matchHalfQuotedKeyEnd(s, i)) |key_end| {
            try out.append(allocator, '"');
            try out.appendSlice(allocator, s[i .. key_end - 2]);
            try out.appendSlice(allocator, "\":");
            changed = true;
            i = key_end - 1;
            continue;
        }
        if (isBareKeyStart(ch)) {
            var j = i + 1;
            while (j < s.len and isBareKeyChar(s[j])) : (j += 1) {}
            try out.appendSlice(allocator, s[i..j]);
            i = j - 1;
            continue;
        }
        try out.append(allocator, ch);
    }
    if (!changed or in_str or esc) return null;
    return try out.toOwnedSlice(allocator);
}

/// Repairs half-quoted bare keys (`ident":`), invalid backslash escapes inside
/// strings (e.g. `\(` -> `\\(`), raw `\n`/`\r`/`\t` inside strings, and
/// unterminated quoted integer values (e.g. `"wait": "15}` -> `"wait": "15"}`).
/// Returns null on truncated EOF or when no change was needed.
pub fn recoverSanitizeToolJson(
    allocator: std.mem.Allocator,
    s: []const u8,
    trailing_markers: []const []const u8,
) !?[]u8 {
    var out = std.ArrayList(u8).empty;
    defer out.deinit(allocator);
    var changed = false;
    var in_str = false;
    var i: usize = 0;
    while (i < s.len) : (i += 1) {
        const ch = s[i];
        if (in_str) {
            if (ch == '\\') {
                if (i + 1 < s.len and isValidJsonEscape(s, i)) {
                    try out.append(allocator, '\\');
                    try out.append(allocator, s[i + 1]);
                    i += 1;
                } else if (i + 1 < s.len) {
                    try out.appendSlice(allocator, "\\\\");
                    changed = true;
                } else {
                    return null;
                }
                continue;
            }
            if (ch == '\n') {
                try out.appendSlice(allocator, "\\n");
                changed = true;
                continue;
            }
            if (ch == '\r') {
                try out.appendSlice(allocator, "\\r");
                changed = true;
                continue;
            }
            if (ch == '\t') {
                try out.appendSlice(allocator, "\\t");
                changed = true;
                continue;
            }
            if (ch < 0x20) return null;
            try out.append(allocator, ch);
            if (ch == '"') in_str = false;
            continue;
        }
        if (ch == '"') {
            if (matchUnterminatedDigitQuoteEnd(s, i, trailing_markers)) |val_end| {
                try out.appendSlice(allocator, s[i..val_end]);
                try out.append(allocator, '"');
                changed = true;
                i = val_end - 1;
                continue;
            }
            in_str = true;
            try out.append(allocator, ch);
            continue;
        }
        if (matchHalfQuotedKeyEnd(s, i)) |key_end| {
            try out.append(allocator, '"');
            try out.appendSlice(allocator, s[i .. key_end - 2]);
            try out.appendSlice(allocator, "\":");
            changed = true;
            i = key_end - 1;
            continue;
        }
        if (isBareKeyStart(ch)) {
            var j = i + 1;
            while (j < s.len and isBareKeyChar(s[j])) : (j += 1) {}
            try out.appendSlice(allocator, s[i..j]);
            i = j - 1;
            continue;
        }
        try out.append(allocator, ch);
    }
    if (!changed or in_str) return null;
    return try out.toOwnedSlice(allocator);
}

/// Conservatively removes trailing commas immediately before `}` or `]` outside
/// JSON strings. Unlike permissive repair, this NEVER closes unterminated
/// strings or unclosed `{`/`[` containers, and rejects mismatched or excess
/// closing delimiters so truncated `max_tokens` payloads fall back to raw text.
pub fn recoverStripTrailingCommas(allocator: std.mem.Allocator, s: []const u8) !?[]u8 {
    var stack: [64]u8 = undefined;
    var n: usize = 0;
    var in_str = false;
    var esc = false;
    var out = std.ArrayList(u8).empty;
    defer out.deinit(allocator);
    var i: usize = 0;
    while (i < s.len) : (i += 1) {
        const ch = s[i];
        if (in_str) {
            try out.append(allocator, ch);
            if (esc) {
                esc = false;
            } else if (ch == '\\') {
                esc = true;
            } else if (ch == '"') {
                in_str = false;
            }
            continue;
        }
        switch (ch) {
            '"' => {
                in_str = true;
                try out.append(allocator, ch);
            },
            '{', '[' => {
                if (n >= stack.len) return null;
                stack[n] = ch;
                n += 1;
                try out.append(allocator, ch);
            },
            '}', ']' => {
                if (n == 0) return null;
                const top = stack[n - 1];
                if ((top == '{') != (ch == '}')) return null;
                n -= 1;
                try out.append(allocator, ch);
            },
            ',' => {
                var j = i + 1;
                while (j < s.len and isJsonWhitespace(s[j])) : (j += 1) {}
                if (j < s.len and (s[j] == '}' or s[j] == ']')) continue;
                try out.append(allocator, ch);
            },
            else => try out.append(allocator, ch),
        }
    }
    if (esc or in_str or n != 0) return null;
    const candidate = try out.toOwnedSlice(allocator);
    errdefer allocator.free(candidate);
    if (try recoverValidJson(allocator, candidate)) return candidate;
    allocator.free(candidate);
    return null;
}

fn tryRepairContainer(
    allocator: std.mem.Allocator,
    candidate: []const u8,
    trailing_markers: []const []const u8,
) !?[]u8 {
    if (try recoverValidJson(allocator, candidate)) return try allocator.dupe(u8, candidate);
    if (try recoverStripTrailingCommas(allocator, candidate)) |fixed| return fixed;
    if (candidate.len > 0 and candidate[0] == '{') {
        if (try recoverQuoteBareKeys(allocator, candidate)) |quoted| {
            defer allocator.free(quoted);
            if (try recoverValidJson(allocator, quoted)) return try allocator.dupe(u8, quoted);
            if (try recoverStripTrailingCommas(allocator, quoted)) |fixed| return fixed;
        }
    }
    if (try recoverSanitizeToolJson(allocator, candidate, trailing_markers)) |sanitized| {
        defer allocator.free(sanitized);
        if (try recoverValidJson(allocator, sanitized)) return try allocator.dupe(u8, sanitized);
        if (try recoverStripTrailingCommas(allocator, sanitized)) |fixed| return fixed;
    }
    return null;
}

pub fn recoverArgs(
    allocator: std.mem.Allocator,
    args: []const u8,
    trailing_markers: []const []const u8,
) !?[]u8 {
    const trimmed = std.mem.trim(u8, args, " \n\r\t");
    if (trimmed.len == 0) return null;
    if (trimmed[0] == '{' or trimmed[0] == '[') {
        return tryRepairContainer(allocator, trimmed, trailing_markers);
    }

    // Missing opening `{` only (must still end with `}`; never fabricate a
    // missing closing brace on truncated output and never strip arbitrary
    // prose before `{`).
    if (trimmed[trimmed.len - 1] != '}') return null;

    const prefixes = [_][]const u8{ "{", "{\"" };
    for (prefixes) |prefix| {
        var out = std.ArrayList(u8).empty;
        defer out.deinit(allocator);
        try out.appendSlice(allocator, prefix);
        try out.appendSlice(allocator, trimmed);
        if (try tryRepairContainer(allocator, out.items, trailing_markers)) |fixed| return fixed;
    }
    return null;
}

test "tool_json_recovery: escapes, IDs, strings, and container validation" {
    const allocator = std.testing.allocator;

    const generic_id = try makeToolCallId(allocator, 0x2a, 3, .generic);
    defer allocator.free(generic_id);
    try std.testing.expectEqualStrings("call_2a_3", generic_id);

    const m5_id = try makeToolCallId(allocator, 42, 0, .mistral9);
    defer allocator.free(m5_id);
    try std.testing.expectEqual(@as(usize, 9), m5_id.len);
    try std.testing.expect(std.mem.startsWith(u8, m5_id, "m5"));

    try std.testing.expect(isValidToolName("fs.read_file-1"));
    try std.testing.expect(!isValidToolName(""));
    try std.testing.expect(!isValidToolName("bad name"));

    try std.testing.expect(isValidJsonEscape("\\n", 0));
    try std.testing.expect(isValidJsonEscape("\\u0041", 0));
    try std.testing.expect(!isValidJsonEscape("\\u004", 0));
    try std.testing.expect(!isValidJsonEscape("\\(", 0));
    try std.testing.expect(!isValidJsonEscape("\\", 0));

    var out = std.ArrayList(u8).empty;
    defer out.deinit(allocator);
    try appendJsonString(allocator, &out, "<a>&'b'[c]", true);
    try std.testing.expectEqualStrings("\"\\u003ca\\u003e\\u0026\\u0027b\\u0027[c]\"", out.items);

    out.clearRetainingCapacity();
    try appendJsonStringMode(allocator, &out, "[TOOL_CALLS]<s>", .control_introducers);
    try std.testing.expectEqualStrings("\"\\u005BTOOL_CALLS]\\u003Cs>\"", out.items);
}

test "tool_json_recovery: conservative repairs preserve valid strings and reject truncated EOF" {
    const allocator = std.testing.allocator;
    const markers = [_][]const u8{ "</tool_call>", "<|end_message|>" };

    // Valid strings containing `}` or `,` are never altered even when another field needs escape repair.
    const mixed = (try recoverArgs(allocator, "{\"a\":\"15}\",\"b\":\"123,456\",\"c\":\"echo \\(x)\"}", &markers)) orelse return error.TestUnexpectedResult;
    defer allocator.free(mixed);
    try std.testing.expectEqualStrings("{\"a\":\"15}\",\"b\":\"123,456\",\"c\":\"echo \\\\(x)\"}", mixed);

    // Valid string containing a trailing marker is preserved verbatim.
    const valid_marker = "{\"command\":\"15}</tool_call>\"}";
    const kept = (try recoverArgs(allocator, valid_marker, &markers)) orelse return error.TestUnexpectedResult;
    defer allocator.free(kept);
    try std.testing.expectEqualStrings(valid_marker, kept);

    // Trailing comma + valid string containing a marker strips only the comma.
    const comma_marker = (try recoverArgs(allocator, "{\"command\":\"15}</tool_call>\",}", &markers)) orelse return error.TestUnexpectedResult;
    defer allocator.free(comma_marker);
    try std.testing.expectEqualStrings("{\"command\":\"15}</tool_call>\"}", comma_marker);

    // Unterminated quoted digit values recover with spaces around colon, or before custom trailing markers.
    const digit_space = (try recoverArgs(allocator, "{\"wait\": \"15, \"tail\" : \"x\"}", &markers)) orelse return error.TestUnexpectedResult;
    defer allocator.free(digit_space);
    try std.testing.expectEqualStrings("{\"wait\": \"15\", \"tail\" : \"x\"}", digit_space);

    const end_marker_payload = "{\"args\":{\"wait\":\"15}}<|end_message|>";
    const end_idx = jsonValueEndWithHalfQuotedKeys(end_marker_payload, &markers) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("{\"args\":{\"wait\":\"15}}", end_marker_payload[0..end_idx]);

    // Half-quoted key whose value is a nested object must not stop at the inner `}`.
    const nested_half = "{\"name\":\"read\",arguments\":{limit\":20,\"path\":\"a\",}}</tool_call>";
    const nested_end = findToolJsonEnd(nested_half, &markers) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("{\"name\":\"read\",arguments\":{limit\":20,\"path\":\"a\",}}", nested_half[0..nested_end]);

    // Combined half-quoted key, invalid escape, and trailing comma.
    const combo = (try recoverArgs(allocator, "{command\":\"echo \\(hi)\",}", &markers)) orelse return error.TestUnexpectedResult;
    defer allocator.free(combo);
    try std.testing.expectEqualStrings("{\"command\":\"echo \\\\(hi)\"}", combo);

    // Raw newline inside string is escaped; truncated string with raw newline stays rejected.
    const raw_nl = (try recoverArgs(allocator, "{\"cmd\":\"a\nb\"}", &markers)) orelse return error.TestUnexpectedResult;
    defer allocator.free(raw_nl);
    try std.testing.expectEqualStrings("{\"cmd\":\"a\\nb\"}", raw_nl);

    // Truncated EOF payloads must all return null.
    const truncated = [_][]const u8{
        "{\"wait\": \"15",
        "{\"wait\": \"15,",
        "{\"outer\":{\"wait\": \"15}",
        "{\"cmd\":\"a\nb",
        "{\"cmd\":\"abc\\",
        "{\"cmd\":\"ls\",",
        "{\"wait\": \"15,\"tail\": \"x",
        "{\"a\":1}}",
    };
    for (truncated) |bad| {
        try std.testing.expect((try recoverArgs(allocator, bad, &markers)) == null);
    }
}
