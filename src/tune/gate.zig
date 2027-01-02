//! 评测门禁（设计 §5.4）：比较 active 与候选 adapter 在同一 Golden Set 上的
//! `wukong eval --json` 报告，按可配置阈值给出 promote/reject 决策与逐项检查。
//!
//! 默认规则：
//!   * Golden Set 哈希与评测配置（贪心、max_new_tokens）必须一致；
//!   * 致命格式错误：candidate invalid_utf8_rate <= max_invalid_utf8_rate（默认 0）；
//!   * 目标指标：exact_match_rate 与 token_accuracy 持平或提升（容差 target_tolerance）；
//!   * 回归健康度：empty/truncation/invalid_utf8/repeat 不超 active + regression_tolerance；
//!   * 失败用例数不增加（可配置放宽）。
//! 未通过任何一项则 decision = "reject"，reasons 列出未通过项名称。

const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const Value = std.json.Value;

pub const Thresholds = struct {
    target_tolerance: f64 = 0.0,
    regression_tolerance: f64 = 0.02,
    max_invalid_utf8_rate: f64 = 0.0,
    require_target_metrics: bool = true,
    allow_failed_cases_increase: bool = false,
};

pub const Summary = struct {
    golden_sha256: []const u8,
    cases: usize,
    failed_cases: usize,
    empty_rate: f64,
    truncation_rate: f64,
    invalid_utf8_rate: f64,
    repeat_rate: f64,
    reference_cases: usize,
    exact_match_rate: ?f64,
    token_accuracy: ?f64,
    max_new_tokens: i64,
    greedy: bool,
};

pub const Check = struct {
    name: []const u8,
    pass: bool,
    active: ?f64 = null,
    candidate: ?f64 = null,
    detail: []const u8 = "",
};

pub const Decision = struct {
    schema: u32 = 1,
    decision: []const u8,
    reasons: []const []const u8,
    checks: []const Check,
    thresholds: Thresholds,
    active_golden_sha256: []const u8,
    candidate_golden_sha256: []const u8,
};

fn jStr(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .string => |s| s,
        else => null,
    };
}

fn jFloat(obj: std.json.ObjectMap, key: []const u8) ?f64 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .float => |f| f,
        .integer => |n| @floatFromInt(n),
        else => null,
    };
}

fn jInt(obj: std.json.ObjectMap, key: []const u8) ?i64 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |n| n,
        .float => |f| @intFromFloat(f),
        else => null,
    };
}

fn jBool(obj: std.json.ObjectMap, key: []const u8) ?bool {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .bool => |b| b,
        else => null,
    };
}

pub fn parseSummary(a: Allocator, json_text: []const u8) !Summary {
    const root = try std.json.parseFromSliceLeaky(Value, a, json_text, .{});
    if (root != .object) return error.InvalidEvalReport;
    const obj = root.object;
    const golden = (obj.get("golden") orelse return error.InvalidEvalReport);
    if (golden != .object) return error.InvalidEvalReport;
    const gsha = jStr(golden.object, "sha256") orelse return error.InvalidEvalReport;
    const config = (obj.get("config") orelse return error.InvalidEvalReport);
    if (config != .object) return error.InvalidEvalReport;
    const metrics = (obj.get("metrics") orelse return error.InvalidEvalReport);
    if (metrics != .object) return error.InvalidEvalReport;
    const mo = metrics.object;
    const cases = jInt(mo, "cases") orelse return error.InvalidEvalReport;
    if (cases < 0) return error.InvalidEvalReport;
    return .{
        .golden_sha256 = gsha,
        .cases = @intCast(cases),
        .failed_cases = @intCast(@max(jInt(mo, "failed_cases") orelse 0, 0)),
        .empty_rate = @max(jFloat(mo, "empty_rate") orelse 0, 0),
        .truncation_rate = @max(jFloat(mo, "truncation_rate") orelse 0, 0),
        .invalid_utf8_rate = @max(jFloat(mo, "invalid_utf8_rate") orelse 0, 0),
        .repeat_rate = @max(jFloat(mo, "repeat_rate") orelse 0, 0),
        .reference_cases = @intCast(@max(jInt(mo, "reference_cases") orelse 0, 0)),
        .exact_match_rate = jFloat(mo, "exact_match_rate"),
        .token_accuracy = jFloat(mo, "token_accuracy"),
        .max_new_tokens = jInt(config.object, "max_new_tokens") orelse -1,
        .greedy = jBool(config.object, "greedy") orelse false,
    };
}

pub fn loadSummary(a: Allocator, io: Io, path: []const u8) !Summary {
    const text = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20));
    return parseSummary(a, text);
}

pub fn evaluate(a: Allocator, active_path: []const u8, candidate_path: []const u8, thr: Thresholds, io: Io) !Decision {
    const act = try loadSummary(a, io, active_path);
    const cand = try loadSummary(a, io, candidate_path);
    return evaluateSummaries(a, act, cand, thr);
}

fn hasReason(reasons: []const []const u8, want: []const u8) bool {
    for (reasons) |r| {
        if (std.mem.eql(u8, r, want)) return true;
    }
    return false;
}

pub fn evaluateSummaries(a: Allocator, act: Summary, cand: Summary, thr: Thresholds) !Decision {
    var checks = std.ArrayList(Check).empty;
    var reasons = std.ArrayList([]const u8).empty;

    // 1. Golden 一致
    const golden_ok = std.ascii.eqlIgnoreCase(act.golden_sha256, cand.golden_sha256);
    try checks.append(a, .{ .name = "golden_match", .pass = golden_ok, .detail = if (golden_ok) "same golden set" else "golden sha256 differs" });
    if (!golden_ok) try reasons.append(a, "golden_mismatch");

    // 2. 评测配置一致
    const config_ok = act.greedy and cand.greedy and act.max_new_tokens == cand.max_new_tokens and act.cases > 0 and cand.cases > 0;
    try checks.append(a, .{ .name = "config_match", .pass = config_ok, .detail = if (config_ok) "greedy & max_new_tokens match" else "greedy/max_new_tokens/cases mismatch" });
    if (!config_ok) try reasons.append(a, "config_mismatch");

    // 3. 致命格式错误
    const fatal_ok = cand.invalid_utf8_rate <= thr.max_invalid_utf8_rate + 1e-12;
    try checks.append(a, .{ .name = "invalid_utf8", .pass = fatal_ok, .active = act.invalid_utf8_rate, .candidate = cand.invalid_utf8_rate, .detail = "candidate <= max_invalid_utf8_rate" });
    if (!fatal_ok) try reasons.append(a, "invalid_utf8_rate_exceeded");

    // 4. 失败用例不增加
    const fail_ok = thr.allow_failed_cases_increase or cand.failed_cases <= act.failed_cases;
    try checks.append(a, .{ .name = "failed_cases", .pass = fail_ok, .active = @floatFromInt(act.failed_cases), .candidate = @floatFromInt(cand.failed_cases), .detail = "candidate <= active" });
    if (!fail_ok) try reasons.append(a, "failed_cases_increased");

    // 5. 目标指标（参考 exact_match / token_accuracy）
    if (thr.require_target_metrics) {
        const has_ref = act.reference_cases > 0 and cand.reference_cases > 0 and act.exact_match_rate != null and cand.exact_match_rate != null and act.token_accuracy != null and cand.token_accuracy != null;
        try checks.append(a, .{ .name = "target_metrics_present", .pass = has_ref, .detail = "both reports need reference metrics" });
        if (!has_ref) {
            try reasons.append(a, "missing_target_metrics");
        } else {
            const em_ok = cand.exact_match_rate.? >= act.exact_match_rate.? - thr.target_tolerance - 1e-12;
            try checks.append(a, .{ .name = "exact_match", .pass = em_ok, .active = act.exact_match_rate.?, .candidate = cand.exact_match_rate.?, .detail = "candidate >= active - target_tolerance" });
            if (!em_ok) try reasons.append(a, "exact_match_regressed");
            const ta_ok = cand.token_accuracy.? >= act.token_accuracy.? - thr.target_tolerance - 1e-12;
            try checks.append(a, .{ .name = "token_accuracy", .pass = ta_ok, .active = act.token_accuracy.?, .candidate = cand.token_accuracy.?, .detail = "candidate >= active - target_tolerance" });
            if (!ta_ok) try reasons.append(a, "token_accuracy_regressed");
        }
    }

    // 6. 回归健康度
    const regr_ok = cand.empty_rate <= act.empty_rate + thr.regression_tolerance + 1e-12;
    try checks.append(a, .{ .name = "empty_rate", .pass = regr_ok, .active = act.empty_rate, .candidate = cand.empty_rate, .detail = "candidate <= active + regression_tolerance" });
    if (!regr_ok) try reasons.append(a, "empty_rate_regressed");
    const trunc_ok = cand.truncation_rate <= act.truncation_rate + thr.regression_tolerance + 1e-12;
    try checks.append(a, .{ .name = "truncation_rate", .pass = trunc_ok, .active = act.truncation_rate, .candidate = cand.truncation_rate, .detail = "candidate <= active + regression_tolerance" });
    if (!trunc_ok) try reasons.append(a, "truncation_rate_regressed");
    const repeat_ok = cand.repeat_rate <= act.repeat_rate + thr.regression_tolerance + 1e-12;
    try checks.append(a, .{ .name = "repeat_rate", .pass = repeat_ok, .active = act.repeat_rate, .candidate = cand.repeat_rate, .detail = "candidate <= active + regression_tolerance" });
    if (!repeat_ok) try reasons.append(a, "repeat_rate_regressed");

    return .{
        .decision = if (reasons.items.len == 0) "promote" else "reject",
        .reasons = reasons.items,
        .checks = checks.items,
        .thresholds = thr,
        .active_golden_sha256 = act.golden_sha256,
        .candidate_golden_sha256 = cand.golden_sha256,
    };
}

test "gate: 达标提升/持平 promote，回归与配置不一致 reject" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const mk = struct {
        fn report(aa: Allocator, sha: []const u8, metrics_json: []const u8) ![]const u8 {
            return std.fmt.allocPrint(aa,
                \\{{"schema":1,"golden":{{"path":"g.jsonl","sha256":"{s}","cases":4}},"config":{{"max_new_tokens":32,"greedy":true,"backend":"cpu"}},"metrics":{s}}}
            , .{ sha, metrics_json });
        }
    }.report;
    const sha = "1111111111111111111111111111111111111111111111111111111111111111";
    const active = try mk(a, sha,
        \\{"cases":4,"failed_cases":0,"empty_rate":0.0,"truncation_rate":0.25,"invalid_utf8_rate":0.0,"repeat_rate":0.1,"reference_cases":4,"exact_match_rate":0.5,"token_accuracy":0.75,"total_ms":100,"decode_tps":100}
    );
    const better = try mk(a, sha,
        \\{"cases":4,"failed_cases":0,"empty_rate":0.0,"truncation_rate":0.25,"invalid_utf8_rate":0.0,"repeat_rate":0.11,"reference_cases":4,"exact_match_rate":0.75,"token_accuracy":0.75,"total_ms":100,"decode_tps":100}
    );
    const regressed = try mk(a, sha,
        \\{"cases":4,"failed_cases":0,"empty_rate":0.0,"truncation_rate":0.5,"invalid_utf8_rate":0.0,"repeat_rate":0.1,"reference_cases":4,"exact_match_rate":0.75,"token_accuracy":0.8,"total_ms":100,"decode_tps":100}
    );
    const bad_fmt = try mk(a, sha,
        \\{"cases":4,"failed_cases":0,"empty_rate":0.0,"truncation_rate":0.25,"invalid_utf8_rate":0.25,"repeat_rate":0.1,"reference_cases":4,"exact_match_rate":0.75,"token_accuracy":0.8,"total_ms":100,"decode_tps":100}
    );
    const other_golden = try mk(a, "2222222222222222222222222222222222222222222222222222222222222222",
        \\{"cases":4,"failed_cases":0,"empty_rate":0.0,"truncation_rate":0.25,"invalid_utf8_rate":0.0,"repeat_rate":0.1,"reference_cases":4,"exact_match_rate":0.75,"token_accuracy":0.8,"total_ms":100,"decode_tps":100}
    );
    const no_ref = try mk(a, sha,
        \\{"cases":4,"failed_cases":0,"empty_rate":0.0,"truncation_rate":0.25,"invalid_utf8_rate":0.0,"repeat_rate":0.1,"reference_cases":0,"total_ms":100,"decode_tps":100}
    );

    const sa = try parseSummary(a, active);
    const d_better = try evaluateSummaries(a, sa, try parseSummary(a, better), .{});
    try std.testing.expectEqualStrings("promote", d_better.decision);
    try std.testing.expectEqual(@as(usize, 0), d_better.reasons.len);

    const d_reg = try evaluateSummaries(a, sa, try parseSummary(a, regressed), .{});
    try std.testing.expectEqualStrings("reject", d_reg.decision);
    try std.testing.expect(hasReason(d_reg.reasons, "truncation_rate_regressed"));

    const d_bad = try evaluateSummaries(a, sa, try parseSummary(a, bad_fmt), .{});
    try std.testing.expectEqualStrings("reject", d_bad.decision);
    try std.testing.expect(hasReason(d_bad.reasons, "invalid_utf8_rate_exceeded"));

    const d_gold = try evaluateSummaries(a, sa, try parseSummary(a, other_golden), .{});
    try std.testing.expectEqualStrings("reject", d_gold.decision);
    try std.testing.expect(hasReason(d_gold.reasons, "golden_mismatch"));

    const d_noref = try evaluateSummaries(a, sa, try parseSummary(a, no_ref), .{});
    try std.testing.expectEqualStrings("reject", d_noref.decision);
    try std.testing.expect(hasReason(d_noref.reasons, "missing_target_metrics"));
}
