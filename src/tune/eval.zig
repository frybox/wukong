//! 固定评测的 Golden Set 解析与指标计算（设计 §5.4）。
//!
//! Golden Set 由调用方提供、wukong 只读：目录（读其中的 `golden.jsonl`）或直接
//! 给 JSONL 文件。每行一条用例：
//!   {"id":"case-1","prompt_tokens":[1,2],"max_new_tokens":64,
//!    "expected_tokens":[3,4]}
//! `prompt_tokens` 必填；`max_new_tokens` 覆盖 CLI 默认；`expected_tokens` 可选，
//! 用于参考精确匹配与 token 准确率（wukong 不实现外部验证器，任务级通过率由调用方
//! 根据输出另行判定）。
//!
//! 指标分三类：任务参考指标（exact_match/ token_accuracy）、生成健康度
//! （empty/truncation/invalid_utf8/repeat）与性能（prefill/decode/总耗时、tok/s）。

const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const Value = std.json.Value;

pub const Case = struct {
    id: []const u8,
    prompt_tokens: []const u32,
    expected_tokens: ?[]const u32 = null,
    max_new_tokens: ?usize = null,
};

pub const Golden = struct {
    path: []const u8,
    sha256: [64]u8,
    cases: []Case,
};

pub const CaseOutcome = struct {
    id: []const u8,
    generated: usize = 0,
    hit_eos: bool = false,
    hit_context_limit: bool = false,
    empty: bool = false,
    truncated: bool = false,
    invalid_utf8: bool = false,
    repeat_rate: f64 = 0,
    exact_match: ?bool = null,
    token_accuracy: ?f64 = null,
    prefill_ms: f64 = 0,
    decode_ms: f64 = 0,
    ms: f64 = 0,
    error_kind: ?[]const u8 = null,
};

pub const Metrics = struct {
    cases: usize = 0,
    failed_cases: usize = 0,
    total_output_tokens: usize = 0,
    avg_output_tokens: f64 = 0,
    empty_rate: f64 = 0,
    truncation_rate: f64 = 0,
    invalid_utf8_rate: f64 = 0,
    repeat_rate: f64 = 0,
    reference_cases: usize = 0,
    exact_match_rate: ?f64 = null,
    token_accuracy: ?f64 = null,
    total_ms: f64 = 0,
    prefill_ms_total: f64 = 0,
    decode_ms_total: f64 = 0,
    decode_tps: f64 = 0,
};

fn getStr(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .string => |s| s,
        else => null,
    };
}

fn getInt(obj: std.json.ObjectMap, key: []const u8) ?i64 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |n| n,
        else => null,
    };
}

fn parseTokens(a: Allocator, v: Value) !?[]u32 {
    if (v != .array) return null;
    const items = v.array.items;
    const out = try a.alloc(u32, items.len);
    for (items, 0..) |it, i| {
        out[i] = switch (it) {
            .integer => |n| if (n >= 0) @intCast(n) else return null,
            else => return null,
        };
    }
    return out;
}

pub fn loadGolden(a: Allocator, io: Io, path: []const u8) !Golden {
    var resolved = path;
    // 目录则读取目录下的 golden.jsonl
    if (std.Io.Dir.cwd().openDir(io, path, .{})) |dir| {
        var d = dir;
        d.close(io);
        resolved = try std.fs.path.join(a, &.{ path, "golden.jsonl" });
    } else |_| {}
    const data = try std.Io.Dir.cwd().readFileAlloc(io, resolved, a, .limited(256 << 20));
    const sha = @import("../adapter_store.zig").sha256Hex(data);
    var cases: std.ArrayList(Case) = .empty;
    var lines = std.mem.splitScalar(u8, data, '\n');
    var idx: usize = 0;
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0) continue;
        const v = try std.json.parseFromSliceLeaky(Value, a, line, .{});
        if (v != .object) return error.InvalidGolden;
        const obj = v.object;
        if (obj.get("schema")) |sv| {
            if (sv != .integer or sv.integer != 1) return error.InvalidGolden;
        }
        const ptv = obj.get("prompt_tokens") orelse return error.InvalidGolden;
        const pt = (try parseTokens(a, ptv)) orelse return error.InvalidGolden;
        if (pt.len == 0) return error.InvalidGolden;
        const id = getStr(obj, "id") orelse try std.fmt.allocPrint(a, "case-{d}", .{idx});
        var expected: ?[]const u32 = null;
        if (obj.get("expected_tokens")) |ev| expected = try parseTokens(a, ev);
        var max_new: ?usize = null;
        if (getInt(obj, "max_new_tokens")) |n| {
            if (n <= 0) return error.InvalidGolden;
            max_new = @intCast(n);
        }
        try cases.append(a, .{ .id = id, .prompt_tokens = pt, .expected_tokens = expected, .max_new_tokens = max_new });
        idx += 1;
    }
    if (cases.items.len == 0) return error.InvalidGolden;
    return .{ .path = resolved, .sha256 = sha, .cases = cases.items };
}

/// 重复率：生成 token 序列中三连（3-gram）重复的比例（0=无重复，越大越重复）。
pub fn repeatRate(tokens: []const u32) f64 {
    if (tokens.len < 4) return 0;
    const total = tokens.len - 2;
    var seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer seen.deinit(std.heap.page_allocator);
    var repeats: usize = 0;
    var i: usize = 0;
    while (i < total) : (i += 1) {
        const key: u64 = (@as(u64, tokens[i]) << 42) ^ (@as(u64, tokens[i + 2]) << 21) ^ @as(u64, tokens[i + 1]);
        const gop = seen.getOrPut(std.heap.page_allocator, key) catch return 0;
        if (gop.found_existing) repeats += 1;
    }
    return @as(f64, @floatFromInt(repeats)) / @as(f64, @floatFromInt(total));
}

/// 参考对齐：精确匹配（逐 token 相等）与按位置 token 准确率（分母为两者较长长度）。
pub fn compareReference(generated: []const u32, expected: []const u32) struct { exact: bool, accuracy: f64 } {
    var match: usize = 0;
    const n = @min(generated.len, expected.len);
    for (0..n) |i| {
        if (generated[i] == expected[i]) match += 1;
    }
    const denom = @max(generated.len, expected.len);
    const acc: f64 = if (denom == 0) 1.0 else @as(f64, @floatFromInt(match)) / @as(f64, @floatFromInt(denom));
    return .{ .exact = generated.len == expected.len and match == expected.len, .accuracy = acc };
}

pub fn aggregate(outcomes: []const CaseOutcome) Metrics {
    var m = Metrics{ .cases = outcomes.len };
    var empty: usize = 0;
    var trunc: usize = 0;
    var invalid: usize = 0;
    var repeat_sum: f64 = 0;
    var ref_cases: usize = 0;
    var exact: usize = 0;
    var acc_sum: f64 = 0;
    for (outcomes) |o| {
        if (o.error_kind != null) {
            m.failed_cases += 1;
            continue;
        }
        m.total_output_tokens += o.generated;
        if (o.empty) empty += 1;
        if (o.truncated) trunc += 1;
        if (o.invalid_utf8) invalid += 1;
        repeat_sum += o.repeat_rate;
        if (o.exact_match) |e| {
            ref_cases += 1;
            if (e) exact += 1;
            acc_sum += o.token_accuracy orelse 0;
        }
        m.total_ms += o.ms;
        m.prefill_ms_total += o.prefill_ms;
        m.decode_ms_total += o.decode_ms;
    }
    const ok = m.cases - m.failed_cases;
    if (ok > 0) {
        const okf: f64 = @floatFromInt(ok);
        m.avg_output_tokens = @as(f64, @floatFromInt(m.total_output_tokens)) / okf;
        m.empty_rate = @as(f64, @floatFromInt(empty)) / okf;
        m.truncation_rate = @as(f64, @floatFromInt(trunc)) / okf;
        m.invalid_utf8_rate = @as(f64, @floatFromInt(invalid)) / okf;
        m.repeat_rate = repeat_sum / okf;
    }
    m.reference_cases = ref_cases;
    if (ref_cases > 0) {
        const rf: f64 = @floatFromInt(ref_cases);
        m.exact_match_rate = @as(f64, @floatFromInt(exact)) / rf;
        m.token_accuracy = acc_sum / rf;
    }
    if (m.decode_ms_total > 0) {
        m.decode_tps = @as(f64, @floatFromInt(m.total_output_tokens)) * 1000.0 / m.decode_ms_total;
    }
    return m;
}

test "eval: Golden 解析、重复率、参考对齐与指标聚合" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(io, &buf);
    const root = buf[0..n];
    const gpath = try std.fs.path.join(a, &.{ root, "golden.jsonl" });
    const content =
        \\{"schema":1,"id":"c1","prompt_tokens":[1,2],"expected_tokens":[3,4],"max_new_tokens":8}
        \\{"id":"c2","prompt_tokens":[5]}
        \\
    ;
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = gpath, .data = content });
    const g = try loadGolden(a, io, root);
    try std.testing.expectEqual(@as(usize, 2), g.cases.len);
    try std.testing.expectEqualStrings("c1", g.cases[0].id);
    try std.testing.expectEqual(@as(usize, 8), g.cases[0].max_new_tokens.?);
    try std.testing.expectEqual(@as(usize, 2), g.cases[0].expected_tokens.?.len);
    try std.testing.expectEqualStrings("c2", g.cases[1].id);
    try std.testing.expect(g.cases[1].expected_tokens == null);

    try std.testing.expectApproxEqAbs(@as(f64, 0), repeatRate(&[_]u32{ 1, 2, 3 }), 0);
    // 1,2,3,1,2,3 -> 3-grams: (1,2,3),(2,3,1),(3,1,2),(1,2,3) -> 1/4 重复
    try std.testing.expectApproxEqAbs(@as(f64, 0.25), repeatRate(&[_]u32{ 1, 2, 3, 1, 2, 3 }), 1e-9);

    const c_exact = compareReference(&[_]u32{ 3, 4 }, &[_]u32{ 3, 4 });
    try std.testing.expect(c_exact.exact);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), c_exact.accuracy, 0);
    const c_part = compareReference(&[_]u32{ 3, 5, 6 }, &[_]u32{ 3, 4 });
    try std.testing.expect(!c_part.exact);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0 / 3.0), c_part.accuracy, 1e-9);

    var outcomes = [_]CaseOutcome{
        .{ .id = "a", .generated = 4, .prefill_ms = 10, .decode_ms = 20, .ms = 30, .repeat_rate = 0.5, .exact_match = true, .token_accuracy = 1.0 },
        .{ .id = "b", .generated = 0, .empty = true, .truncated = true, .invalid_utf8 = true, .prefill_ms = 5, .decode_ms = 5, .ms = 10, .repeat_rate = 0, .exact_match = false, .token_accuracy = 0.25 },
        .{ .id = "c", .error_kind = "OutOfMemory" },
    };
    const m = aggregate(&outcomes);
    try std.testing.expectEqual(@as(usize, 3), m.cases);
    try std.testing.expectEqual(@as(usize, 1), m.failed_cases);
    try std.testing.expectEqual(@as(usize, 4), m.total_output_tokens);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), m.empty_rate, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), m.truncation_rate, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.25), m.repeat_rate, 1e-9);
    try std.testing.expectEqual(@as(usize, 2), m.reference_cases);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), m.exact_match_rate.?, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.625), m.token_accuracy.?, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 40.0), m.total_ms, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 160.0), m.decode_tps, 1e-6);
}
