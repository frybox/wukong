//! 状态目录保留策略（设计 §2.2）：清理过期的数据集、候选 adapter 与训练运行。
//!
//! 默认规则：
//!   * datasets：保留最近 20 份或 90 天（先到先清，按 manifest.created_at）；
//!   * adapters：active 与 previous 永远保留；其余候选保留最近 3 个且超过 14 天清理；
//!   * runs：保留最近 2 份或 7 天（按 `run-<unix_ms>` 时间戳）。
//! 只处理符合命名约定的子目录，不触碰其他文件。

const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const Value = std.json.Value;
const adapter_store = @import("../adapter_store.zig");

pub const Config = struct {
    dataset_keep: usize = 20,
    dataset_max_age_ms: i64 = 90 * 86400 * 1000,
    candidate_keep: usize = 3,
    candidate_max_age_ms: i64 = 14 * 86400 * 1000,
    run_keep: usize = 2,
    run_max_age_ms: i64 = 7 * 86400 * 1000,
};

pub const Report = struct {
    datasets_deleted: usize = 0,
    adapters_deleted: usize = 0,
    runs_deleted: usize = 0,
    datasets_kept: usize = 0,
    adapters_kept: usize = 0,
    runs_kept: usize = 0,
};

const Entry = struct {
    name: []const u8,
    ts_ms: i64,
};

fn sortOldestFirst(items: []Entry) void {
    std.mem.sort(Entry, items, {}, struct {
        fn lt(_: void, a: Entry, b: Entry) bool {
            if (a.ts_ms != b.ts_ms) return a.ts_ms < b.ts_ms;
            return std.mem.lessThan(u8, a.name, b.name);
        }
    }.lt);
}

fn nowMs(io: Io) i64 {
    return Io.Timestamp.now(io, .real).toMilliseconds();
}

fn parseCreatedAtMs(a: Allocator, io: Io, path: []const u8) ?i64 {
    const text = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20)) catch return null;
    const v = std.json.parseFromSliceLeaky(Value, a, text, .{}) catch return null;
    if (v != .object) return null;
    const f = v.object.get("created_at") orelse return null;
    return switch (f) {
        .integer => |n| n * 1000,
        .float => |x| @intFromFloat(x * 1000.0),
        else => null,
    };
}

fn parseRunTsMs(name: []const u8) ?i64 {
    if (!std.mem.startsWith(u8, name, "run-")) return null;
    const rest = name["run-".len..];
    const end = std.mem.indexOfScalar(u8, rest, '-') orelse rest.len;
    return std.fmt.parseInt(i64, rest[0..end], 10) catch null;
}

fn listSubdirs(a: Allocator, io: Io, dir_path: []const u8) !std.ArrayList([]const u8) {
    var list: std.ArrayList([]const u8) = .empty;
    var dir = std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true }) catch |err| switch (err) {
        error.FileNotFound => return list,
        else => return err,
    };
    defer dir.close(io);
    var it = dir.iterate();
    while (try it.next(io)) |e| {
        if (e.kind != .directory) continue;
        if (std.mem.startsWith(u8, e.name, ".")) continue;
        try list.append(a, try a.dupe(u8, e.name));
    }
    return list;
}

/// 执行清理；返回各目录删除/保留数量。调用方在持有训练锁时执行更安全。
pub fn prune(a: Allocator, io: Io, root: []const u8, cfg: Config) !Report {
    var rep = Report{};
    const now = nowMs(io);

    // datasets
    {
        const dir_path = try std.fs.path.join(a, &.{ root, "datasets" });
        var dirs = try listSubdirs(a, io, dir_path);
        defer dirs.deinit(a);
        var items: std.ArrayList(Entry) = .empty;
        for (dirs.items) |name| {
            const mpath = try std.fs.path.join(a, &.{ dir_path, name, "manifest.json" });
            const ts = parseCreatedAtMs(a, io, mpath) orelse 0;
            try items.append(a, .{ .name = name, .ts_ms = ts });
        }
        sortOldestFirst(items.items);
        const n = items.items.len;
        for (items.items, 0..) |e, i| {
            const remaining_newer = n - 1 - i; // 比它新的数量
            const too_old = cfg.dataset_max_age_ms > 0 and now - e.ts_ms > cfg.dataset_max_age_ms;
            const too_many = remaining_newer >= cfg.dataset_keep;
            if (too_old or too_many) {
                const p = try std.fs.path.join(a, &.{ dir_path, e.name });
                std.Io.Dir.cwd().deleteTree(io, p) catch continue;
                rep.datasets_deleted += 1;
            } else {
                rep.datasets_kept += 1;
            }
        }
    }

    // adapters（保护 active 与 previous）
    {
        const dir_path = try std.fs.path.join(a, &.{ root, "adapters" });
        const active_state = adapter_store.readActive(a, io, root) catch adapter_store.ActiveState{};
        var dirs = try listSubdirs(a, io, dir_path);
        defer dirs.deinit(a);
        var items: std.ArrayList(Entry) = .empty;
        for (dirs.items) |name| {
            adapter_store.validateAdapterId(name) catch continue;
            const is_protected = if (active_state.active) |x| std.mem.eql(u8, x, name) else false;
            const is_prev = if (active_state.previous) |x| std.mem.eql(u8, x, name) else false;
            if (is_protected or is_prev) {
                rep.adapters_kept += 1;
                continue;
            }
            const mpath = try std.fs.path.join(a, &.{ dir_path, name, "manifest.json" });
            const ts = parseCreatedAtMs(a, io, mpath) orelse 0;
            try items.append(a, .{ .name = name, .ts_ms = ts });
        }
        sortOldestFirst(items.items);
        const n = items.items.len;
        for (items.items, 0..) |e, i| {
            const remaining_newer = n - 1 - i;
            const too_old = cfg.candidate_max_age_ms > 0 and now - e.ts_ms > cfg.candidate_max_age_ms;
            const too_many = remaining_newer >= cfg.candidate_keep;
            if (too_old or too_many) {
                const p = try std.fs.path.join(a, &.{ dir_path, e.name });
                std.Io.Dir.cwd().deleteTree(io, p) catch continue;
                rep.adapters_deleted += 1;
            } else {
                rep.adapters_kept += 1;
            }
        }
    }

    // runs
    {
        const dir_path = try std.fs.path.join(a, &.{ root, "runs" });
        var dirs = try listSubdirs(a, io, dir_path);
        defer dirs.deinit(a);
        var items: std.ArrayList(Entry) = .empty;
        for (dirs.items) |name| {
            const ts = parseRunTsMs(name) orelse continue;
            try items.append(a, .{ .name = name, .ts_ms = ts });
        }
        sortOldestFirst(items.items);
        const n = items.items.len;
        for (items.items, 0..) |e, i| {
            const remaining_newer = n - 1 - i;
            const too_old = cfg.run_max_age_ms > 0 and now - e.ts_ms > cfg.run_max_age_ms;
            const too_many = remaining_newer >= cfg.run_keep;
            if (too_old or too_many) {
                const p = try std.fs.path.join(a, &.{ dir_path, e.name });
                std.Io.Dir.cwd().deleteTree(io, p) catch continue;
                rep.runs_deleted += 1;
            } else {
                rep.runs_kept += 1;
            }
        }
    }
    return rep;
}

test "retention: 清理过期/超额 datasets、候选 adapter（保护 active/previous）与 runs" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(io, &buf);
    const root = buf[0..n];
    const now_sec = Io.Timestamp.now(io, .real).toSeconds();

    // datasets: 25 个，其中 3 个超 90 天；应保留最新 20 个且删除超龄的
    for (0..25) |i| {
        const name = try std.fmt.allocPrint(a, "dataset-{d:0>3}", .{i});
        const d = try std.fs.path.join(a, &.{ root, "datasets", name });
        try std.Io.Dir.cwd().createDirPath(io, d);
        const created = if (i < 3) now_sec - 100 * 86400 else now_sec - @as(i64, @intCast(25 - i)) * 3600;
        const m = try std.fmt.allocPrint(a, "{{\"created_at\":{d}}}", .{created});
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ d, "manifest.json" }), .data = m });
    }
    // adapters: active=a-active, previous=a-prev；候选中 2 个超 14 天 + 2 个较新（共 6）
    for ([_][]const u8{ "a-active", "a-prev", "cand-old1", "cand-old2", "cand-new1", "cand-new2" }) |id| {
        const d = try std.fs.path.join(a, &.{ root, "adapters", id });
        try std.Io.Dir.cwd().createDirPath(io, d);
        const created = if (std.mem.startsWith(u8, id, "cand-old")) now_sec - 30 * 86400 else now_sec - 60;
        const m = try std.fmt.allocPrint(a, "{{\"created_at\":{d}}}", .{created});
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ d, "manifest.json" }), .data = m });
    }
    const active_txt = try std.fmt.allocPrint(a, "{{\"schema\":1,\"active\":\"a-active\",\"previous\":\"a-prev\"}}", .{});
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ root, "adapters", "active.json" }), .data = active_txt });
    // runs: 4 个旧 run + 1 个超龄 run
    const run_ts = [_]i64{ now_sec * 1000 - 8 * 86400 * 1000, now_sec * 1000 - 3600 * 1000, now_sec * 1000 - 1800 * 1000, now_sec * 1000 - 600 * 1000 };
    for (run_ts, 0..) |ts, i| {
        const name = try std.fmt.allocPrint(a, "run-{d}", .{ts});
        const d = try std.fs.path.join(a, &.{ root, "runs", name });
        try std.Io.Dir.cwd().createDirPath(io, d);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ d, "x" }), .data = "x" });
        _ = i;
    }

    const rep = try prune(a, io, root, .{});
    // 最旧 3 份超龄 + 其余中超出最近 20 份的 2 份 = 删除 5，保留 20。
    try std.testing.expectEqual(@as(usize, 20), rep.datasets_kept);
    try std.testing.expectEqual(@as(usize, 5), rep.datasets_deleted);
    // adapters: 保护 active/prev（2），候选 old1/old2 超龄删除，new1/new2 保留
    try std.testing.expectEqual(@as(usize, 2), rep.adapters_deleted);
    try std.testing.expectEqual(@as(usize, 4), rep.adapters_kept);
    _ = std.Io.Dir.cwd().statFile(io, try std.fs.path.join(a, &.{ root, "adapters", "a-active" }), .{}) catch return error.TestUnexpectedResult;
    _ = std.Io.Dir.cwd().statFile(io, try std.fs.path.join(a, &.{ root, "adapters", "a-prev" }), .{}) catch return error.TestUnexpectedResult;
    // runs: 1 个超龄 + 保留最近 2 → 共删 2
    try std.testing.expectEqual(@as(usize, 2), rep.runs_deleted);
    try std.testing.expectEqual(@as(usize, 2), rep.runs_kept);
}
