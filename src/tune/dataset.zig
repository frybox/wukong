//! 事件 → 数据集流水线（设计 §5.2）。
//!
//! events.jsonl → 解析/校验 → 按 trace_id 关联 request/response/verify →
//! 去重/过滤/分类 → 可选混入锚点 → 固定 train/val 切分 → 写
//! `$root/datasets/<dataset_id>/{train.jsonl,val.jsonl,rejected.json,manifest.json}`。
//!
//! 质量原则（§5.1）：正样本默认要求验证通过（verify result = pass），未验证轨迹
//! 不进训练集；截断/空输出/缺 token/重复均淘汰并记入淘汰报告。切分由
//! sha256(seed, trace_id) 确定性决定，同一输入与参数可复现。

const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const Value = std.json.Value;
const adapter_store = @import("../adapter_store.zig");

pub const spec_version = "1";

pub const Options = struct {
    seed: u64 = 0,
    val_ratio: f64 = 0.1,
    /// 可选锚点 JSONL（每行 `{"prompt_tokens":[...],"output_tokens":[...]}`）。
    anchor_path: ?[]const u8 = null,
    /// 锚点占训练集（含锚点）的目标比例；0 表示不混入。
    anchor_ratio: f64 = 0.2,
    dataset_id: ?[]const u8 = null,
    /// tuning 根目录（缺省用 WUKONG_HOME/平台默认状态目录）。
    root: ?[]const u8 = null,
};

pub const Rejected = struct {
    malformed: usize = 0,
    no_response: usize = 0,
    response_error: usize = 0,
    unverified: usize = 0,
    verify_fail: usize = 0,
    verify_error: usize = 0,
    missing_tokens: usize = 0,
    empty: usize = 0,
    truncated: usize = 0,
    duplicate: usize = 0,
};

pub const Report = struct {
    dataset_id: []const u8,
    dataset_dir: []const u8,
    manifest_path: []const u8,
    raw_events: usize = 0,
    traces: usize = 0,
    train: usize = 0,
    val: usize = 0,
    anchors: usize = 0,
    rejected: Rejected = .{},
};

const ModelInfo = struct {
    base_id: []const u8 = "",
    base_sha256: []const u8 = "",
    adapter_id: ?[]const u8 = null,
    adapter_sha256: ?[]const u8 = null,
};

const VerifyInfo = struct {
    name: []const u8 = "",
    version: []const u8 = "",
    stage: []const u8 = "",
    result: []const u8 = "",
    error_kind: ?[]const u8 = null,
};

const Trace = struct {
    trace_id: []const u8,
    prompt_tokens: ?[]const u32 = null,
    prompt_hash: ?[]const u8 = null,
    output_tokens: ?[]const u32 = null,
    output_hash: ?[]const u8 = null,
    truncated: bool = false,
    has_response: bool = false,
    response_error: bool = false,
    verify: ?VerifyInfo = null,
    model: ModelInfo = .{},
    repair_of: ?[]const u8 = null,
};

const Sample = struct {
    schema: u32 = 1,
    trace_id: []const u8,
    category: []const u8,
    prompt_tokens: []const u32,
    output_tokens: []const u32,
    prompt_hash: []const u8,
    output_hash: []const u8,
    repair_of: ?[]const u8 = null,
    model: ModelInfo = .{},
    verify: ?VerifyInfo = null,
};

pub fn build(a: Allocator, io: Io, events_path: []const u8, opts: Options) !Report {
    const data = try std.Io.Dir.cwd().readFileAlloc(io, events_path, a, .limited(2 << 30));
    const root = try adapter_store.resolveRoot(a, opts.root);
    const dataset_id = if (opts.dataset_id) |id|
        try a.dupe(u8, id)
    else
        try std.fmt.allocPrint(a, "dataset-{d}", .{Io.Timestamp.now(io, .real).toMilliseconds()});
    const datasets_root = try std.fs.path.join(a, &.{ root, "datasets" });
    const dataset_dir = try std.fs.path.join(a, &.{ datasets_root, dataset_id });
    try std.Io.Dir.cwd().createDirPath(io, dataset_dir);

    var traces = std.ArrayList(Trace).empty;
    var by_id: std.StringHashMapUnmanaged(usize) = .empty;
    var rejected = Rejected{};
    var raw_events: usize = 0;

    var lines = std.mem.splitScalar(u8, data, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0) continue;
        raw_events += 1;
        const v = std.json.parseFromSliceLeaky(Value, a, line, .{}) catch {
            rejected.malformed += 1;
            continue;
        };
        if (v != .object) {
            rejected.malformed += 1;
            continue;
        }
        const obj = v.object;
        const schema = getInt(obj.get("schema")) orelse {
            rejected.malformed += 1;
            continue;
        };
        if (schema != 1) {
            rejected.malformed += 1;
            continue;
        }
        const kind = getStr(obj.get("kind")) orelse {
            rejected.malformed += 1;
            continue;
        };
        const trace_id = getStr(obj.get("trace_id")) orelse {
            rejected.malformed += 1;
            continue;
        };
        const idx = blk: {
            if (by_id.get(trace_id)) |i| break :blk i;
            const i = traces.items.len;
            try traces.append(a, .{ .trace_id = trace_id });
            try by_id.put(a, trace_id, i);
            break :blk i;
        };
        const tr = &traces.items[idx];
        if (getStr(obj.get("repair_of"))) |r| tr.repair_of = r;
        if (obj.get("model")) |mv| {
            if (mv == .object) {
                const mo = mv.object;
                if (getStr(mo.get("base_id"))) |s| tr.model.base_id = s;
                if (getStr(mo.get("base_sha256"))) |s| tr.model.base_sha256 = s;
                if (getStr(mo.get("adapter_id"))) |s| tr.model.adapter_id = s;
                if (getStr(mo.get("adapter_sha256"))) |s| tr.model.adapter_sha256 = s;
            }
        }
        if (std.mem.eql(u8, kind, "request")) {
            if (getStr(obj.get("prompt_hash"))) |s| tr.prompt_hash = s;
            if (obj.get("prompt_tokens")) |tv| tr.prompt_tokens = try parseTokens(a, tv);
            if (getBool(obj.get("tokens_truncated"))) |b| tr.truncated = tr.truncated or b;
        } else if (std.mem.eql(u8, kind, "response")) {
            tr.has_response = true;
            if (getStr(obj.get("prompt_hash"))) |s| tr.prompt_hash = s;
            if (getStr(obj.get("output_hash"))) |s| tr.output_hash = s;
            if (obj.get("output_tokens")) |tv| tr.output_tokens = try parseTokens(a, tv);
            if (getBool(obj.get("tokens_truncated"))) |b| tr.truncated = tr.truncated or b;
            if (getStr(obj.get("error_kind")) != null) tr.response_error = true;
            if (getStr(obj.get("stop_reason"))) |s| {
                if (std.mem.eql(u8, s, "error")) tr.response_error = true;
            }
        } else if (std.mem.eql(u8, kind, "verify")) {
            if (obj.get("verifier")) |vv| {
                if (vv == .object) {
                    const vo = vv.object;
                    tr.verify = .{
                        .name = getStr(vo.get("name")) orelse "",
                        .version = getStr(vo.get("version")) orelse "",
                        .stage = getStr(vo.get("stage")) orelse "",
                        .result = getStr(vo.get("result")) orelse "",
                        .error_kind = getStr(vo.get("error_kind")),
                    };
                }
            }
        }
    }

    // 分类与去重
    var kept = std.ArrayList(Sample).empty;
    var seen = std.StringHashMapUnmanaged(void){};
    for (traces.items) |tr| {
        if (!tr.has_response) {
            rejected.no_response += 1;
            continue;
        }
        if (tr.response_error) {
            rejected.response_error += 1;
            continue;
        }
        const verify = tr.verify orelse {
            rejected.unverified += 1;
            continue;
        };
        if (std.mem.eql(u8, verify.result, "fail")) {
            rejected.verify_fail += 1;
            continue;
        }
        if (std.mem.eql(u8, verify.result, "error")) {
            rejected.verify_error += 1;
            continue;
        }
        if (!std.mem.eql(u8, verify.result, "pass")) {
            rejected.unverified += 1;
            continue;
        }
        const pt = tr.prompt_tokens orelse {
            rejected.missing_tokens += 1;
            continue;
        };
        const ot = tr.output_tokens orelse {
            rejected.missing_tokens += 1;
            continue;
        };
        if (pt.len == 0 or ot.len == 0) {
            rejected.empty += 1;
            continue;
        }
        if (tr.truncated) {
            rejected.truncated += 1;
            continue;
        }
        const ph = tr.prompt_hash orelse blk: {
            const h = tokenHash(pt);
            break :blk try a.dupe(u8, &h);
        };
        const oh = tr.output_hash orelse blk: {
            const h = tokenHash(ot);
            break :blk try a.dupe(u8, &h);
        };
        const key = try std.fmt.allocPrint(a, "{s}:{s}", .{ ph, oh });
        if (seen.contains(key)) {
            rejected.duplicate += 1;
            continue;
        }
        try seen.put(a, key, {});
        try kept.append(a, .{
            .trace_id = tr.trace_id,
            .category = if (tr.repair_of != null) "repair" else "pass",
            .prompt_tokens = pt,
            .output_tokens = ot,
            .prompt_hash = ph,
            .output_hash = oh,
            .repair_of = tr.repair_of,
            .model = tr.model,
            .verify = verify,
        });
    }

    // 固定切分（确定性：sha256(seed_le || trace_id)）
    const val_threshold: u64 = @intFromFloat(@min(@max(opts.val_ratio, 0.0), 0.9999) * 10000.0);
    var train = std.ArrayList(Sample).empty;
    var val = std.ArrayList(Sample).empty;
    for (kept.items) |s| {
        const bucket = splitBucket(opts.seed, s.trace_id);
        if (bucket < val_threshold) {
            try val.append(a, s);
        } else {
            try train.append(a, s);
        }
    }

    // 锚点混入（只进训练集；同样去重；按目标比例截断）
    var anchors_added: usize = 0;
    if (opts.anchor_path) |path| {
        if (opts.anchor_ratio > 0 and train.items.len > 0) {
            const max_anchors: usize = if (opts.anchor_ratio >= 1.0)
                train.items.len
            else
                @intFromFloat(@as(f64, @floatFromInt(train.items.len)) * opts.anchor_ratio / (1.0 - opts.anchor_ratio));
            const adata = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(512 << 20));
            var alines = std.mem.splitScalar(u8, adata, '\n');
            while (alines.next()) |raw_line| {
                if (anchors_added >= max_anchors) break;
                const line = std.mem.trim(u8, raw_line, " \t\r");
                if (line.len == 0) continue;
                const v = std.json.parseFromSliceLeaky(Value, a, line, .{}) catch {
                    rejected.malformed += 1;
                    continue;
                };
                if (v != .object) {
                    rejected.malformed += 1;
                    continue;
                }
                const obj = v.object;
                const ptv = obj.get("prompt_tokens") orelse continue;
                const pt = (parseTokens(a, ptv) catch continue) orelse continue;
                const otv = obj.get("output_tokens") orelse continue;
                const ot = (parseTokens(a, otv) catch continue) orelse continue;
                if (pt.len == 0 or ot.len == 0) {
                    rejected.empty += 1;
                    continue;
                }
                const ph = blk: {
                    const h = tokenHash(pt);
                    break :blk try a.dupe(u8, &h);
                };
                const oh = blk: {
                    const h = tokenHash(ot);
                    break :blk try a.dupe(u8, &h);
                };
                const key = try std.fmt.allocPrint(a, "{s}:{s}", .{ ph, oh });
                if (seen.contains(key)) {
                    rejected.duplicate += 1;
                    continue;
                }
                try seen.put(a, key, {});
                const idx = anchors_added;
                try train.append(a, .{
                    .trace_id = try std.fmt.allocPrint(a, "anchor-{d}", .{idx}),
                    .category = "anchor",
                    .prompt_tokens = pt,
                    .output_tokens = ot,
                    .prompt_hash = ph,
                    .output_hash = oh,
                });
                anchors_added += 1;
            }
        }
    }

    // 序列化样本（train/val JSONL）——在 arena 上拼出全文
    const train_text = try renderJsonl(a, train.items);
    const val_text = try renderJsonl(a, val.items);
    const train_file = "train.jsonl";
    const val_file = "val.jsonl";
    try writeAtomic(a, io, dataset_dir, train_file, train_text);
    try writeAtomic(a, io, dataset_dir, val_file, val_text);

    const rejected_json = try std.json.Stringify.valueAlloc(a, .{
        .schema = @as(u32, 1),
        .rejected = .{
            .malformed = rejected.malformed,
            .no_response = rejected.no_response,
            .response_error = rejected.response_error,
            .unverified = rejected.unverified,
            .verify_fail = rejected.verify_fail,
            .verify_error = rejected.verify_error,
            .missing_tokens = rejected.missing_tokens,
            .empty = rejected.empty,
            .truncated = rejected.truncated,
            .duplicate = rejected.duplicate,
        },
    }, .{});
    const rejected_path = try std.fs.path.join(a, &.{ dataset_dir, "rejected.json" });
    try writeAtomicPath(a, io, rejected_path, rejected_json);

    const events_sha = adapter_store.sha256Hex(data);
    const train_sha = adapter_store.sha256Hex(train_text);
    const val_sha = adapter_store.sha256Hex(val_text);
    const manifest = try std.json.Stringify.valueAlloc(a, .{
        .schema = @as(u32, 1),
        .dataset_id = dataset_id,
        .spec_version = spec_version,
        .created_at = Io.Timestamp.now(io, .real).toSeconds(),
        .source = .{
            .events_file = events_path,
            .events_sha256 = events_sha[0..],
            .raw_events = raw_events,
            .traces = traces.items.len,
        },
        .spec = .{
            .seed = opts.seed,
            .val_ratio = opts.val_ratio,
            .anchor_ratio = opts.anchor_ratio,
            .anchor_path = opts.anchor_path,
            .filters = .{
                .require_verified = true,
                .drop_truncated = true,
                .drop_empty = true,
                .dedupe = true,
            },
        },
        .counts = .{
            .train = train.items.len,
            .val = val.items.len,
            .anchors = anchors_added,
            .rejected = .{
                .malformed = rejected.malformed,
                .no_response = rejected.no_response,
                .response_error = rejected.response_error,
                .unverified = rejected.unverified,
                .verify_fail = rejected.verify_fail,
                .verify_error = rejected.verify_error,
                .missing_tokens = rejected.missing_tokens,
                .empty = rejected.empty,
                .truncated = rejected.truncated,
                .duplicate = rejected.duplicate,
            },
        },
        .files = .{
            .train = .{ .file = train_file, .sha256 = train_sha[0..], .count = train.items.len },
            .val = .{ .file = val_file, .sha256 = val_sha[0..], .count = val.items.len },
        },
        .engine = .{ .name = "wukong", .version = "0.0.0" },
    }, .{ .whitespace = .indent_2 });
    const manifest_path = try std.fs.path.join(a, &.{ dataset_dir, "manifest.json" });
    try writeAtomicPath(a, io, manifest_path, manifest);

    return .{
        .dataset_id = dataset_id,
        .dataset_dir = dataset_dir,
        .manifest_path = manifest_path,
        .raw_events = raw_events,
        .traces = traces.items.len,
        .train = train.items.len,
        .val = val.items.len,
        .anchors = anchors_added,
        .rejected = rejected,
    };
}

fn renderJsonl(a: Allocator, samples: []const Sample) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    for (samples) |s| {
        const line = try std.json.Stringify.valueAlloc(a, s, .{ .emit_null_optional_fields = false });
        try out.appendSlice(a, line);
        try out.append(a, '\n');
    }
    return out.items;
}

fn writeAtomic(a: Allocator, io: Io, dir_path: []const u8, name: []const u8, bytes: []const u8) !void {
    const path = try std.fs.path.join(a, &.{ dir_path, name });
    return writeAtomicPath(a, io, path, bytes);
}

fn writeAtomicPath(a: Allocator, io: Io, path: []const u8, bytes: []const u8) !void {
    const tmp = try std.fmt.allocPrint(a, "{s}.tmp", .{path});
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = tmp, .data = bytes });
    try std.Io.Dir.cwd().rename(tmp, std.Io.Dir.cwd(), path, io);
}

fn splitBucket(seed: u64, trace_id: []const u8) u64 {
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var seed_bytes: [8]u8 = undefined;
    std.mem.writeInt(u64, &seed_bytes, seed, .little);
    hasher.update(&seed_bytes);
    hasher.update(trace_id);
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    const n = std.mem.readInt(u64, digest[0..8], .little);
    return n % 10000;
}

fn tokenHash(tokens: []const u32) [64]u8 {
    var digest: [32]u8 = undefined;
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    hasher.update(std.mem.sliceAsBytes(tokens));
    hasher.final(&digest);
    return adapter_store.sha256Hex(digest[0..]);
}

fn getStr(v: ?Value) ?[]const u8 {
    const x = v orelse return null;
    return switch (x) {
        .string => |s| s,
        else => null,
    };
}

fn getInt(v: ?Value) ?i64 {
    const x = v orelse return null;
    return switch (x) {
        .integer => |i| i,
        else => null,
    };
}

fn getBool(v: ?Value) ?bool {
    const x = v orelse return null;
    return switch (x) {
        .bool => |b| b,
        else => null,
    };
}

fn parseTokens(a: Allocator, v: Value) !?[]const u32 {
    if (v != .array) return null;
    const items = v.array.items;
    const out = try a.alloc(u32, items.len);
    for (items, 0..) |it, i| {
        out[i] = switch (it) {
            .integer => |n| @intCast(n),
            else => return null,
        };
    }
    return out;
}

test "dataset: 事件关联/过滤/去重/修复分类/锚点混入与固定切分" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(io, &path_buf);
    const root = path_buf[0..n];
    const events_path = try std.fs.path.join(a, &.{ root, "events.jsonl" });
    const anchors_path = try std.fs.path.join(a, &.{ root, "anchors.jsonl" });

    const event_lines =
        \\{"schema":1,"event_id":"e1","trace_id":"ta","ts":1,"kind":"request","prompt_hash":"ph-a","prompt_tokens":[1,2]}
        \\{"schema":1,"event_id":"e2","trace_id":"ta","ts":2,"kind":"response","prompt_hash":"ph-a","output_hash":"oh-a","output_tokens":[3,4],"stop_reason":"stop"}
        \\{"schema":1,"event_id":"e3","trace_id":"ta","ts":3,"kind":"verify","verifier":{"name":"t","version":"1","stage":"test","result":"pass"}}
        \\{"schema":1,"event_id":"e4","trace_id":"tb","ts":1,"kind":"request","prompt_hash":"ph-a","prompt_tokens":[1,2]}
        \\{"schema":1,"event_id":"e5","trace_id":"tb","ts":2,"kind":"response","prompt_hash":"ph-a","output_hash":"oh-a","output_tokens":[3,4],"stop_reason":"stop"}
        \\{"schema":1,"event_id":"e6","trace_id":"tb","ts":3,"kind":"verify","verifier":{"name":"t","version":"1","stage":"test","result":"pass"}}
        \\{"schema":1,"event_id":"e7","trace_id":"tc","ts":1,"kind":"request","prompt_hash":"ph-c","prompt_tokens":[5]}
        \\{"schema":1,"event_id":"e8","trace_id":"tc","ts":2,"kind":"response","prompt_hash":"ph-c","output_hash":"oh-c","output_tokens":[6],"stop_reason":"stop"}
        \\{"schema":1,"event_id":"e9","trace_id":"tc","ts":3,"kind":"verify","verifier":{"name":"t","version":"1","stage":"compile","result":"fail","error_kind":"compile"}}
        \\{"schema":1,"event_id":"e10","trace_id":"td","ts":1,"kind":"request","prompt_hash":"ph-d","prompt_tokens":[7]}
        \\{"schema":1,"event_id":"e11","trace_id":"td","ts":2,"kind":"response","prompt_hash":"ph-d","output_hash":"oh-d","output_tokens":[8],"stop_reason":"stop"}
        \\{"schema":1,"event_id":"e12","trace_id":"te","ts":1,"kind":"request","prompt_hash":"ph-e","prompt_tokens":[9],"tokens_truncated":true}
        \\{"schema":1,"event_id":"e13","trace_id":"te","ts":2,"kind":"response","prompt_hash":"ph-e","output_hash":"oh-e","output_tokens":[10],"stop_reason":"stop"}
        \\{"schema":1,"event_id":"e14","trace_id":"te","ts":3,"kind":"verify","verifier":{"name":"t","version":"1","stage":"test","result":"pass"}}
        \\{"schema":1,"event_id":"e15","trace_id":"tf","ts":1,"kind":"request","prompt_hash":"ph-f","prompt_tokens":[11]}
        \\{"schema":1,"event_id":"e16","trace_id":"tf","ts":2,"kind":"response","prompt_hash":"ph-f","output_hash":"oh-f","output_tokens":[12],"stop_reason":"stop"}
        \\{"schema":1,"event_id":"e17","trace_id":"tf","ts":3,"kind":"verify","verifier":{"name":"t","version":"1","stage":"test","result":"pass"}}
        \\{"schema":1,"event_id":"e18","trace_id":"tg","ts":1,"kind":"request","prompt_hash":"ph-g","prompt_tokens":[13]}
        \\{"schema":1,"event_id":"e19","trace_id":"tg","ts":2,"kind":"response","prompt_hash":"ph-g","output_hash":"oh-g","output_tokens":[14],"stop_reason":"stop"}
        \\{"schema":1,"event_id":"e20","trace_id":"tg","ts":3,"kind":"verify","verifier":{"name":"t","version":"1","stage":"test","result":"pass"}}
        \\{"schema":1,"event_id":"e21","trace_id":"tg","ts":4,"kind":"request","repair_of":"tf","prompt_hash":"ph-g"}
        \\not-json
        \\{"schema":1,"event_id":"e22","trace_id":"th","ts":1,"kind":"request","prompt_hash":"ph-h"}
        \\{"schema":1,"event_id":"e23","trace_id":"th","ts":2,"kind":"response","prompt_hash":"ph-h","output_hash":"oh-h","output_tokens":[15],"stop_reason":"stop"}
        \\{"schema":1,"event_id":"e24","trace_id":"th","ts":3,"kind":"verify","verifier":{"name":"t","version":"1","stage":"test","result":"pass"}}
        \\
    ;
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = events_path, .data = event_lines });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = anchors_path, .data =
        \\{"prompt_tokens":[100,101],"output_tokens":[102]}
        \\{"prompt_tokens":[200],"output_tokens":[201,202]}
        \\
    });

    const rep = try build(a, io, events_path, .{
        .seed = 42,
        .val_ratio = 0.0,
        .anchor_path = anchors_path,
        .anchor_ratio = 0.5,
        .dataset_id = "ds-test",
        .root = root,
    });
    try std.testing.expectEqualStrings("ds-test", rep.dataset_id);
    // ta/tf/tg 保留（tg 为 repair），tb 重复，tc fail，td unverified，te truncated，
    // th 缺 prompt_tokens；锚点 2 条按 0.5 比例全部混入训练集。
    try std.testing.expectEqual(@as(usize, 1), rep.rejected.malformed);
    try std.testing.expectEqual(@as(usize, 1), rep.rejected.duplicate);
    try std.testing.expectEqual(@as(usize, 1), rep.rejected.verify_fail);
    try std.testing.expectEqual(@as(usize, 1), rep.rejected.unverified);
    try std.testing.expectEqual(@as(usize, 1), rep.rejected.truncated);
    try std.testing.expectEqual(@as(usize, 1), rep.rejected.missing_tokens);
    try std.testing.expectEqual(@as(usize, 2), rep.anchors);
    try std.testing.expectEqual(@as(usize, 5), rep.train);
    try std.testing.expectEqual(@as(usize, 0), rep.val);

    const train_path = try std.fs.path.join(a, &.{ rep.dataset_dir, "train.jsonl" });
    const train_txt = try std.Io.Dir.cwd().readFileAlloc(io, train_path, a, .limited(1 << 20));
    try std.testing.expect(std.mem.indexOf(u8, train_txt, "\"category\":\"repair\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, train_txt, "\"category\":\"anchor\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, train_txt, "\"trace_id\":\"tb\"") == null);
    const manifest_txt = try std.Io.Dir.cwd().readFileAlloc(io, rep.manifest_path, a, .limited(1 << 20));
    try std.testing.expect(std.mem.indexOf(u8, manifest_txt, "\"dataset_id\": \"ds-test\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, manifest_txt, "\"anchors\": 2") != null);

    // 固定切分可复现：相同 seed 两次构建结果文件哈希一致
    const rep2 = try build(a, io, events_path, .{
        .seed = 99,
        .val_ratio = 0.5,
        .dataset_id = "ds-a",
        .root = root,
    });
    const rep3 = try build(a, io, events_path, .{
        .seed = 99,
        .val_ratio = 0.5,
        .dataset_id = "ds-b",
        .root = root,
    });
    try std.testing.expectEqual(rep2.train, rep3.train);
    try std.testing.expectEqual(rep2.val, rep3.val);
    const ta = try std.fs.path.join(a, &.{ rep2.dataset_dir, "train.jsonl" });
    const tb = try std.fs.path.join(a, &.{ rep3.dataset_dir, "train.jsonl" });
    const ca = try std.Io.Dir.cwd().readFileAlloc(io, ta, a, .limited(1 << 20));
    const cb = try std.Io.Dir.cwd().readFileAlloc(io, tb, a, .limited(1 << 20));
    try std.testing.expectEqualStrings(ca, cb);
}
