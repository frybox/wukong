//! 本地调度状态机（设计 §5.3）：
//!   * `TrainLock`：`locks/train.lock` 单实例训练互斥（排他文件锁，非阻塞）。
//!   * `Store`：`scheduler/state.json` 阶段状态（SERVING/COLLECTING/TRAINING/
//!     EVALUATING/PROMOTE/ROLLBACK）与合法迁移校验，每次迁移追加审计记录到
//!     `scheduler/transitions.jsonl`。
//!   * `preflight`：触发前数据/路径检查，不满足时给出原因（调用方据此回到 SERVING）。
//!   * `publishCandidate`：候选 adapter 先写 `adapters/.tmp-<id>/`，校验
//!     manifest 与 sha256 后原子重命名到 `adapters/<id>/`；已存在则拒绝覆盖。

const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const Value = std.json.Value;
const adapter_store = @import("../adapter_store.zig");
const adapter_mod = @import("../adapter.zig");
const builtin = @import("builtin");

pub const Phase = enum {
    SERVING,
    COLLECTING,
    TRAINING,
    EVALUATING,
    PROMOTE,
    ROLLBACK,

    pub fn name(self: Phase) []const u8 {
        return @tagName(self);
    }

    pub fn parse(s: []const u8) !Phase {
        if (std.mem.eql(u8, s, "SERVING")) return .SERVING;
        if (std.mem.eql(u8, s, "COLLECTING")) return .COLLECTING;
        if (std.mem.eql(u8, s, "TRAINING")) return .TRAINING;
        if (std.mem.eql(u8, s, "EVALUATING")) return .EVALUATING;
        if (std.mem.eql(u8, s, "PROMOTE")) return .PROMOTE;
        if (std.mem.eql(u8, s, "ROLLBACK")) return .ROLLBACK;
        return error.InvalidPhase;
    }
};

/// 合法迁移（设计 §5.3）：SERVING→COLLECTING→TRAINING→EVALUATING→PROMOTE/ROLLBACK，
/// 任一失败/不足可回到 SERVING；PROMOTE/ROLLBACK 完成后回到 SERVING。
pub fn canTransition(from: Phase, to: Phase) bool {
    return switch (from) {
        .SERVING => to == .COLLECTING,
        .COLLECTING => to == .TRAINING or to == .SERVING,
        .TRAINING => to == .EVALUATING or to == .SERVING,
        .EVALUATING => to == .PROMOTE or to == .ROLLBACK or to == .SERVING,
        .PROMOTE, .ROLLBACK => to == .SERVING,
    };
}

pub const State = struct {
    schema: u32 = 1,
    phase: Phase = .SERVING,
    run_id: []const u8 = "",
    updated_at: i64 = 0,
    reason: []const u8 = "",
    dataset_id: ?[]const u8 = null,
    candidate_id: ?[]const u8 = null,
    active_adapter: ?[]const u8 = null,
    last_error: ?[]const u8 = null,
};

fn schedulerDir(a: Allocator, root: []const u8) ![]const u8 {
    return std.fs.path.join(a, &.{ root, "scheduler" });
}

fn statePath(a: Allocator, root: []const u8) ![]const u8 {
    return std.fs.path.join(a, &.{ try schedulerDir(a, root), "state.json" });
}

fn historyPath(a: Allocator, root: []const u8) ![]const u8 {
    return std.fs.path.join(a, &.{ try schedulerDir(a, root), "transitions.jsonl" });
}

pub const Store = struct {
    io: Io,
    root: []const u8,
    state: State,

    pub fn load(a: Allocator, io: Io, root: []const u8) !Store {
        const path = try statePath(a, root);
        const data = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20)) catch |err| switch (err) {
            error.FileNotFound => return .{ .io = io, .root = root, .state = .{ .updated_at = Io.Timestamp.now(io, .real).toSeconds() } },
            else => return err,
        };
        const v = try std.json.parseFromSliceLeaky(Value, a, data, .{});
        if (v != .object) return error.InvalidState;
        const obj = v.object;
        const phase_s = jsonStr(obj, "phase") orelse return error.InvalidState;
        const phase = try Phase.parse(phase_s);
        return .{
            .io = io,
            .root = root,
            .state = .{
                .schema = @intCast(jsonInt(obj, "schema") orelse 1),
                .phase = phase,
                .run_id = jsonStr(obj, "run_id") orelse "",
                .updated_at = jsonInt(obj, "updated_at") orelse 0,
                .reason = jsonStr(obj, "reason") orelse "",
                .dataset_id = jsonStr(obj, "dataset_id"),
                .candidate_id = jsonStr(obj, "candidate_id"),
                .active_adapter = jsonStr(obj, "active_adapter"),
                .last_error = jsonStr(obj, "last_error"),
            },
        };
    }

    /// 迁移到新阶段：非法迁移返回 error.InvalidTransition（不落盘）。
    pub fn transition(self: *Store, a: Allocator, to: Phase, reason: []const u8) !void {
        if (!canTransition(self.state.phase, to)) return error.InvalidTransition;
        const from = self.state.phase;
        self.state.phase = to;
        self.state.reason = try a.dupe(u8, reason);
        self.state.updated_at = Io.Timestamp.now(self.io, .real).toSeconds();
        try self.save(a);
        try self.appendHistory(a, .{
            .schema = @as(u32, 1),
            .from = from.name(),
            .to = to.name(),
            .reason = reason,
            .ts = self.state.updated_at,
            .candidate_id = self.state.candidate_id,
        });
    }

    pub fn save(self: *Store, a: Allocator) !void {
        const dir = try schedulerDir(a, self.root);
        try std.Io.Dir.cwd().createDirPath(self.io, dir);
        const path = try statePath(a, self.root);
        const tmp = try std.fmt.allocPrint(a, "{s}.tmp", .{path});
        const json = try std.json.Stringify.valueAlloc(a, self.state, .{ .whitespace = .indent_2, .emit_null_optional_fields = false });
        try std.Io.Dir.cwd().writeFile(self.io, .{ .sub_path = tmp, .data = json });
        try std.Io.Dir.cwd().rename(tmp, std.Io.Dir.cwd(), path, self.io);
        if (comptime builtin.os.tag != .windows) {
            const f = std.Io.Dir.cwd().openFile(self.io, path, .{ .mode = .read_only }) catch return;
            defer f.close(self.io);
            f.setPermissions(self.io, .fromMode(0o600)) catch {};
        }
    }

    fn appendHistory(self: *Store, a: Allocator, value: anytype) !void {
        const line = try std.json.Stringify.valueAlloc(a, value, .{ .emit_null_optional_fields = false });
        const full = try std.fmt.allocPrint(a, "{s}\n", .{line});
        const path = try historyPath(a, self.root);
        const file = try std.Io.Dir.cwd().createFile(self.io, path, .{ .truncate = false });
        defer file.close(self.io);
        file.lock(self.io, .exclusive) catch {};
        defer file.unlock(self.io);
        const len = file.length(self.io) catch 0;
        try file.writePositionalAll(self.io, full, len);
    }
};

fn jsonStr(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .string => |s| s,
        else => null,
    };
}

fn jsonInt(obj: std.json.ObjectMap, key: []const u8) ?i64 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |n| n,
        .float => |f| @intFromFloat(f),
        else => null,
    };
}

/// 单实例训练锁：`locks/train.lock` 排他文件锁，非阻塞获取。
pub const TrainLock = struct {
    io: Io,
    file: std.Io.File,
    path: []const u8,

    pub fn acquire(a: Allocator, io: Io, root: []const u8) !TrainLock {
        const dir_path = try std.fs.path.join(a, &.{ root, "locks" });
        try std.Io.Dir.cwd().createDirPath(io, dir_path);
        const path = try std.fs.path.join(a, &.{ dir_path, "train.lock" });
        const file = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = false });
        const got = file.tryLock(io, .exclusive) catch |err| {
            file.close(io);
            return err;
        };
        if (!got) {
            file.close(io);
            return error.TrainLocked;
        }
        if (comptime builtin.os.tag != .windows) {
            file.setPermissions(io, .fromMode(0o600)) catch {};
        }
        return .{ .io = io, .file = file, .path = path };
    }

    pub fn release(self: *TrainLock) void {
        self.file.unlock(self.io);
        self.file.close(self.io);
        self.* = undefined;
    }
};

pub const Check = struct {
    name: []const u8,
    pass: bool,
    detail: []const u8 = "",
};

pub const CheckResult = struct {
    ok: bool,
    checks: []Check,
};

pub const PreflightOptions = struct {
    events_path: ?[]const u8 = null,
    golden_path: ?[]const u8 = null,
    model_path: ?[]const u8 = null,
    adapter_path: ?[]const u8 = null,
    min_event_bytes: u64 = 1,
};

/// 触发前检查：数据（事件/数据集）、Golden Set、基座模型、活动 adapter 可读性。
/// 不满足时 ok=false，调用方应将原因写入状态并回到 SERVING。
pub fn preflight(a: Allocator, io: Io, opts: PreflightOptions) !CheckResult {
    var checks: std.ArrayList(Check) = .empty;
    var ok = true;

    if (opts.events_path) |ep| {
        const st = std.Io.Dir.cwd().statFile(io, ep, .{}) catch null;
        const pass = if (st) |s| s.size >= opts.min_event_bytes else false;
        if (!pass) ok = false;
        try checks.append(a, .{ .name = "events_ready", .pass = pass, .detail = if (pass) "events file non-empty" else "events file missing/empty" });
    }
    if (opts.golden_path) |gp| {
        var pass = false;
        // 目录（含 golden.jsonl）或直接文件。
        if (std.Io.Dir.cwd().statFile(io, gp, .{})) |st| {
            if (st.kind == .directory) {
                const jp = try std.fs.path.join(a, &.{ gp, "golden.jsonl" });
                if (std.Io.Dir.cwd().statFile(io, jp, .{})) |gst| {
                    pass = gst.kind == .file and gst.size > 0;
                } else |_| {}
            } else {
                pass = st.kind == .file and st.size > 0;
            }
        } else |_| {}
        if (!pass) ok = false;
        try checks.append(a, .{ .name = "golden_ready", .pass = pass, .detail = if (pass) "golden set readable" else "golden set missing/empty" });
    }
    if (opts.model_path) |mp| {
        const st = std.Io.Dir.cwd().statFile(io, mp, .{}) catch null;
        const pass = if (st) |s| s.kind == .file and s.size > 0 else false;
        if (!pass) ok = false;
        try checks.append(a, .{ .name = "model_ready", .pass = pass, .detail = if (pass) "model file readable" else "model file missing" });
    }
    if (opts.adapter_path) |ap| {
        const st = std.Io.Dir.cwd().statFile(io, ap, .{}) catch null;
        const pass = if (st) |s| s.kind == .file and s.size > 0 else false;
        if (!pass) ok = false;
        try checks.append(a, .{ .name = "adapter_ready", .pass = pass, .detail = if (pass) "adapter file readable" else "adapter file missing" });
    }
    return .{ .ok = ok, .checks = checks.items };
}

/// 候选发布：先写 `adapters/.tmp-<id>/`（adapter.gguf + manifest.json + eval.json），
/// 校验 manifest 中 adapter_id/sha256 与 adapter 文件基础元数据后原子重命名为
/// `adapters/<id>/`。目标已存在或校验失败时返回错误且不留下最终目录。
pub fn publishCandidate(a: Allocator, io: Io, root: []const u8, id: []const u8, adapter_bytes: []const u8, manifest_json: []const u8, eval_json: ?[]const u8) ![]const u8 {
    try adapter_store.validateAdapterId(id);
    // manifest 基本校验
    const mv = try std.json.parseFromSliceLeaky(Value, a, manifest_json, .{});
    if (mv != .object) return error.InvalidManifest;
    const mo = mv.object;
    const mid = jsonStr(mo, "adapter_id") orelse return error.InvalidManifest;
    if (!std.mem.eql(u8, mid, id)) return error.ManifestIdMismatch;
    const file_field = jsonStr(mo, "file") orelse return error.InvalidManifest;
    if (!std.mem.eql(u8, file_field, "adapter.gguf")) return error.InvalidManifest;
    const sha = adapter_store.sha256Hex(adapter_bytes);
    if (jsonStr(mo, "sha256")) |want| {
        if (!std.ascii.eqlIgnoreCase(want, sha[0..])) return error.ManifestHashMismatch;
    }
    // adapter 文件必须是合法 GGUF adapter；base.arch 若声明则必须一致
    var ad = adapter_mod.Adapter.parse(a, adapter_bytes) catch return error.InvalidAdapterFile;
    defer ad.deinit();
    if (mo.get("base")) |bv| {
        if (bv == .object) {
            if (jsonStr(bv.object, "arch")) |arch| {
                if (!std.ascii.eqlIgnoreCase(ad.base_arch, arch)) return error.ManifestMetadataMismatch;
            }
        }
    }

    const adapters_root = try std.fs.path.join(a, &.{ root, "adapters" });
    try std.Io.Dir.cwd().createDirPath(io, adapters_root);
    const final_dir = try std.fs.path.join(a, &.{ adapters_root, id });
    // 已存在则拒绝覆盖
    if (std.Io.Dir.cwd().statFile(io, final_dir, .{})) |_| {
        return error.AdapterAlreadyExists;
    } else |_| {}

    const tmp_dir = try std.fmt.allocPrint(a, "{s}/.tmp-{s}", .{ adapters_root, id });
    std.Io.Dir.cwd().deleteTree(io, tmp_dir) catch {};
    try std.Io.Dir.cwd().createDirPath(io, tmp_dir);
    errdefer std.Io.Dir.cwd().deleteTree(io, tmp_dir) catch {};
    const ad_path = try std.fs.path.join(a, &.{ tmp_dir, "adapter.gguf" });
    const m_path = try std.fs.path.join(a, &.{ tmp_dir, "manifest.json" });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = ad_path, .data = adapter_bytes });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = m_path, .data = manifest_json });
    if (eval_json) |ej| {
        const e_path = try std.fs.path.join(a, &.{ tmp_dir, "eval.json" });
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = e_path, .data = ej });
    }
    // 读回校验 sha256
    const back = try std.Io.Dir.cwd().readFileAlloc(io, ad_path, a, .limited(adapter_mod.max_adapter_bytes));
    const back_sha = adapter_store.sha256Hex(back);
    if (!std.ascii.eqlIgnoreCase(back_sha[0..], sha[0..])) return error.CandidateVerifyFailed;
    // 原子发布（目标不存在时 rename 目录）
    try std.Io.Dir.cwd().rename(tmp_dir, std.Io.Dir.cwd(), final_dir, io);
    return final_dir;
}

test "scheduler: 合法迁移/持久化/非法迁移拒绝" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(io, &buf);
    const root = buf[0..n];

    var st = try Store.load(a, io, root);
    try std.testing.expectEqual(Phase.SERVING, st.state.phase);
    try std.testing.expectError(error.InvalidTransition, st.transition(a, .TRAINING, "skip"));
    try st.transition(a, .COLLECTING, "data enough");
    try std.testing.expectError(error.InvalidTransition, st.transition(a, .PROMOTE, "skip"));
    try st.transition(a, .TRAINING, "start train");
    st.state.candidate_id = "cand-1";
    try st.transition(a, .EVALUATING, "eval candidate");
    try st.transition(a, .PROMOTE, "gate passed");
    try st.transition(a, .SERVING, "next cycle");

    const st2 = try Store.load(a, io, root);
    try std.testing.expectEqual(Phase.SERVING, st2.state.phase);
    try std.testing.expectEqualStrings("cand-1", st2.state.candidate_id.?);
    const hist = try std.Io.Dir.cwd().readFileAlloc(io, try historyPath(a, root), a, .limited(1 << 20));
    var lines: usize = 0;
    var it = std.mem.splitScalar(u8, hist, '\n');
    while (it.next()) |ln| {
        if (ln.len > 0) lines += 1;
    }
    try std.testing.expectEqual(@as(usize, 5), lines);
}

test "scheduler: 单实例训练锁互斥与释放后可重入" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(io, &buf);
    const root = buf[0..n];

    var l1 = try TrainLock.acquire(a, io, root);
    try std.testing.expectError(error.TrainLocked, TrainLock.acquire(a, io, root));
    l1.release();
    var l2 = try TrainLock.acquire(a, io, root);
    l2.release();
}

test "scheduler: preflight 与候选发布（校验/原子/拒绝覆盖）" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(io, &buf);
    const root = buf[0..n];

    const model_path = try std.fs.path.join(a, &.{ root, "model.gguf" });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = model_path, .data = "M" });
    const golden_dir = try std.fs.path.join(a, &.{ root, "golden" });
    try std.Io.Dir.cwd().createDirPath(io, golden_dir);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ golden_dir, "golden.jsonl" }), .data = "{\"prompt_tokens\":[1]}\n" });

    const no_events = try preflight(a, io, .{ .events_path = try std.fs.path.join(a, &.{ root, "missing.jsonl" }), .model_path = model_path, .golden_path = golden_dir });
    try std.testing.expect(!no_events.ok);
    const ok_checks = try preflight(a, io, .{ .model_path = model_path, .golden_path = golden_dir });
    try std.testing.expect(ok_checks.ok);

    // 构造合法 adapter GGUF（经 adapter.writeFile）与 manifest
    const in_dim = 2;
    const out_dim = 2;
    const rank = 1;
    const aval = [_]f32{ 0.5, -0.25 };
    const bval = [_]f32{ 0.25, -0.25 };
    const layer = [_]adapter_mod.Layer{.{ .target = @constCast("blk.0.ffn_gate.weight"), .rank = rank, .alpha = 2, .scale = 2, .in_dim = in_dim, .out_dim = out_dim, .a = @constCast(&aval), .b = @constCast(&bval) }};
    const ad_path = try std.fs.path.join(a, &.{ root, "cand.gguf" });
    try adapter_mod.writeFile(a, io, ad_path, "qwen35", "IQ3_XXS", null, 2, .f32, &layer);
    const ad_bytes = try std.Io.Dir.cwd().readFileAlloc(io, ad_path, a, .limited(16 << 20));
    const ad_sha = adapter_store.sha256Hex(ad_bytes);
    const manifest = try std.fmt.allocPrint(a,
        \\{{"schema":1,"adapter_id":"cand-0001","format":"gguf","method":"lora","file":"adapter.gguf","rank":1,"alpha":2,"sha256":"{s}","base":{{"arch":"qwen35","quant":"IQ3_XXS"}}}}
    , .{ad_sha[0..]});
    const final_dir = try publishCandidate(a, io, root, "cand-0001", ad_bytes, manifest, "{\"metrics\":{}}");
    try std.testing.expect(std.mem.endsWith(u8, final_dir, "/adapters/cand-0001"));
    _ = try std.Io.Dir.cwd().statFile(io, try std.fs.path.join(a, &.{ final_dir, "eval.json" }), .{});
    // 已存在拒绝覆盖
    try std.testing.expectError(error.AdapterAlreadyExists, publishCandidate(a, io, root, "cand-0001", ad_bytes, manifest, null));
    // id 不一致 / 哈希不匹配拒绝，且不留下最终目录
    const bad_id_manifest = try std.fmt.allocPrint(a,
        \\{{"schema":1,"adapter_id":"other","format":"gguf","method":"lora","file":"adapter.gguf"}}
    , .{});
    try std.testing.expectError(error.ManifestIdMismatch, publishCandidate(a, io, root, "cand-0002", ad_bytes, bad_id_manifest, null));
    const bad_sha_manifest =
        \\{"schema":1,"adapter_id":"cand-0003","format":"gguf","method":"lora","file":"adapter.gguf","sha256":"0000000000000000000000000000000000000000000000000000000000000000"}
    ;
    try std.testing.expectError(error.ManifestHashMismatch, publishCandidate(a, io, root, "cand-0003", ad_bytes, bad_sha_manifest, null));
}
