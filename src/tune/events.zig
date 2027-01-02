//! 推理交互事件记录（调推一体 §2.3）：追加写 `$root/events/events.jsonl`。
//!
//! 采集模式（环境变量 `WUKONG_TUNE_EVENTS`）：
//!   * `verified`（默认）：只记录模型/adapter 版本、prompt/output 哈希、token 数、
//!     耗时与停止原因；不保留完整 token 序列（未验证轨迹只留元数据）。
//!   * `all`：额外保留 prompt/output token ids（单字段上限 4096 tokens，截断标记）。
//!   * `none`：关闭记录。
//! 事件均为本地追加写，文件权限 0600；追加时加文件排他锁并顺序原子增长。

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const builtin = @import("builtin");
const process_env = @import("../process_env.zig");
const adapter_store = @import("../adapter_store.zig");

pub const max_field_tokens: usize = 4096;

pub const default_rotate_bytes: u64 = 64 * 1024 * 1024;
pub const default_max_total_bytes: u64 = 2 * 1024 * 1024 * 1024;
pub const default_max_age_days: f64 = 30.0;

/// 保留策略配置（测试可覆写；默认走环境变量或内置默认值）。
pub const Limits = struct {
    rotate_bytes: u64 = default_rotate_bytes,
    max_total_bytes: u64 = default_max_total_bytes,
    max_age_ms: i64 = @intFromFloat(default_max_age_days * 86400.0 * 1000.0),
};

fn envU64(name: []const u8, fallback: u64) u64 {
    const raw = process_env.get(name) orelse return fallback;
    return std.fmt.parseInt(u64, std.mem.trim(u8, raw, " \t\r\n"), 10) catch fallback;
}

fn envLimits() Limits {
    var l = Limits{};
    l.rotate_bytes = envU64("WUKONG_TUNE_EVENTS_ROTATE_BYTES", l.rotate_bytes);
    l.max_total_bytes = envU64("WUKONG_TUNE_EVENTS_MAX_BYTES", l.max_total_bytes);
    if (process_env.get("WUKONG_TUNE_EVENTS_MAX_DAYS")) |raw| {
        if (std.fmt.parseFloat(f64, std.mem.trim(u8, raw, " \t\r\n"))) |days| {
            if (days > 0) l.max_age_ms = @intFromFloat(days * 86400.0 * 1000.0);
        } else |_| {}
    }
    return l;
}

pub const Mode = enum { verified, all, none };

pub fn modeFromEnv() Mode {
    const raw = process_env.get("WUKONG_TUNE_EVENTS") orelse return .verified;
    if (std.mem.eql(u8, raw, "all")) return .all;
    if (std.mem.eql(u8, raw, "none")) return .none;
    return .verified;
}

pub const Timing = struct {
    duration_ms: f64 = 0,
    prefill_ms: f64 = 0,
    decode_ms: f64 = 0,
    stop_reason: []const u8 = "stop",
    error_kind: ?[]const u8 = null,
};

pub const Recorder = struct {
    io: Io,
    mode: Mode = .verified,
    root: []const u8,
    events_dir: []const u8,
    events_path: []const u8,
    limits: Limits = .{},
    base_id: []const u8,
    base_sha256: []const u8,
    adapter_id: ?[]const u8 = null,
    adapter_sha256: ?[]const u8 = null,
    mu: Io.Mutex = .init,
    seq: std.atomic.Value(u64) = .init(0),

    pub fn init(alloc: Allocator, io: Io, base_id: []const u8, model_file: []const u8, adapter_file: ?[]const u8) !Recorder {
        return initMode(alloc, io, base_id, model_file, adapter_file, modeFromEnv());
    }

    pub fn initMode(alloc: Allocator, io: Io, base_id: []const u8, model_file: []const u8, adapter_file: ?[]const u8, mode: Mode) !Recorder {
        return initWithLimits(alloc, io, base_id, model_file, adapter_file, mode, envLimits());
    }

    pub fn initWithLimits(alloc: Allocator, io: Io, base_id: []const u8, model_file: []const u8, adapter_file: ?[]const u8, mode: Mode, limits: Limits) !Recorder {
        const root = try adapter_store.resolveRoot(alloc, null);
        const events_dir = try std.fs.path.join(alloc, &.{ root, "events" });
        try std.Io.Dir.cwd().createDirPath(io, events_dir);
        const events_path = try std.fs.path.join(alloc, &.{ events_dir, "events.jsonl" });
        var rec = Recorder{
            .io = io,
            .mode = mode,
            .root = root,
            .events_dir = events_dir,
            .events_path = events_path,
            .limits = limits,
            .base_id = base_id,
            .base_sha256 = "",
        };
        if (sha256File(io, alloc, model_file)) |h| rec.base_sha256 = h;
        if (adapter_file) |path| {
            rec.adapter_id = std.fs.path.basename(path);
            if (sha256File(io, alloc, path)) |h| rec.adapter_sha256 = h;
        }
        rec.prune(alloc) catch {};
        return rec;
    }

    pub fn nextTraceId(self: *Recorder, a: Allocator) []const u8 {
        const ms = Io.Timestamp.now(self.io, .real).toMilliseconds();
        const n = self.seq.fetchAdd(1, .monotonic);
        return std.fmt.allocPrint(a, "wk-{d}-{d}", .{ ms, n }) catch "wk";
    }

    pub fn logRequest(self: *Recorder, a: Allocator, trace_id: []const u8, prompt: []const u32) void {
        if (self.mode == .none) return;
        const ph = tokenHash(prompt);
        const tokens: ?[]const u32 = if (self.mode == .all) capTokens(prompt) else null;
        var id = self.eventId(a);
        self.append(a, .{
            .schema = @as(u32, 1),
            .event_id = id,
            .trace_id = trace_id,
            .ts = Io.Timestamp.now(self.io, .real).toSeconds(),
            .kind = "request",
            .model = self.modelInfo(),
            .prompt_hash = ph,
            .prompt_tokens = tokens,
            .tokens_truncated = if (self.mode == .all and prompt.len > max_field_tokens) true else null,
        }) catch {};
        _ = &id;
    }

    pub fn logResponse(self: *Recorder, a: Allocator, trace_id: []const u8, prompt: []const u32, output: []const u32, timing: Timing) void {
        if (self.mode == .none) return;
        const ph = tokenHash(prompt);
        const oh = tokenHash(output);
        const tokens: ?[]const u32 = if (self.mode == .all) capTokens(output) else null;
        self.append(a, .{
            .schema = @as(u32, 1),
            .event_id = self.eventId(a),
            .trace_id = trace_id,
            .ts = Io.Timestamp.now(self.io, .real).toSeconds(),
            .kind = "response",
            .model = self.modelInfo(),
            .prompt_hash = ph,
            .output_hash = oh,
            .prompt_tokens_count = prompt.len,
            .output_tokens_count = output.len,
            .output_tokens = tokens,
            .tokens_truncated = if (self.mode == .all and output.len > max_field_tokens) true else null,
            .duration_ms = timing.duration_ms,
            .prefill_ms = timing.prefill_ms,
            .decode_ms = timing.decode_ms,
            .stop_reason = timing.stop_reason,
            .error_kind = timing.error_kind,
        }) catch {};
    }

    fn modelInfo(self: *const Recorder) ModelInfo {
        return .{
            .base_id = self.base_id,
            .base_sha256 = self.base_sha256,
            .adapter_id = self.adapter_id,
            .adapter_sha256 = self.adapter_sha256,
        };
    }

    fn eventId(self: *Recorder, a: Allocator) []const u8 {
        const ms = Io.Timestamp.now(self.io, .real).toMilliseconds();
        const n = self.seq.fetchAdd(1, .monotonic);
        return std.fmt.allocPrint(a, "{d}-{d}", .{ ms, n }) catch "ev";
    }

    const AppendResult = enum { ok, rotated };

    fn appendOnce(self: *Recorder, full: []const u8, allow_rotate: bool) !AppendResult {
        const file = try std.Io.Dir.cwd().createFile(self.io, self.events_path, .{ .truncate = false });
        defer file.close(self.io);
        file.lock(self.io, .exclusive) catch {};
        defer file.unlock(self.io);
        const len = file.length(self.io) catch 0;
        if (allow_rotate and self.limits.rotate_bytes > 0 and len > 0 and len >= self.limits.rotate_bytes) {
            return .rotated;
        }
        if (len == 0) {
            if (comptime builtin.os.tag != .windows) {
                file.setPermissions(self.io, .fromMode(0o600)) catch {};
            }
        }
        try file.writePositionalAll(self.io, full, len);
        return .ok;
    }

    fn append(self: *Recorder, a: Allocator, value: anytype) !void {
        const line = try std.json.Stringify.valueAlloc(a, value, .{ .emit_null_optional_fields = false });
        const full = try std.fmt.allocPrint(a, "{s}\n", .{line});
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        const first = self.appendOnce(full, true) catch return;
        if (first == .rotated) {
            self.rotateActive(a) catch {};
            _ = self.appendOnce(full, false) catch {};
        }
        self.prune(a) catch {};
    }

    fn rotateActive(self: *Recorder, a: Allocator) !void {
        const ms = Io.Timestamp.now(self.io, .real).toMilliseconds();
        const seq = self.seq.fetchAdd(1, .monotonic);
        const name = try std.fmt.allocPrint(a, "events-{d}-{d}.jsonl", .{ ms, seq });
        const archive_path = try std.fs.path.join(a, &.{ self.events_dir, name });
        try std.Io.Dir.cwd().rename(self.events_path, std.Io.Dir.cwd(), archive_path, self.io);
    }

    const Archive = struct { path: []const u8, ts_ms: i64, size: u64 };

    /// 清理过期与超量归档：先删超过 max_age 的，再按最旧优先删到总量不超 max_total；
    /// 活动文件 `events.jsonl` 始终保留。
    pub fn prune(self: *Recorder, a: Allocator) !void {
        const limits = self.limits;
        if (limits.max_age_ms <= 0 and limits.max_total_bytes == 0) return;
        var dir = std.Io.Dir.cwd().openDir(self.io, self.events_dir, .{ .iterate = true }) catch return;
        defer dir.close(self.io);
        var archives: std.ArrayList(Archive) = .empty;
        var it = dir.iterate();
        while (try it.next(self.io)) |e| {
            if (e.kind != .file) continue;
            if (!std.mem.startsWith(u8, e.name, "events-")) continue;
            if (!std.mem.endsWith(u8, e.name, ".jsonl")) continue;
            const rest = e.name["events-".len .. e.name.len - ".jsonl".len];
            const dash = std.mem.indexOfScalar(u8, rest, '-') orelse rest.len;
            const ts = std.fmt.parseInt(i64, rest[0..dash], 10) catch continue;
            const path = try std.fs.path.join(a, &.{ self.events_dir, e.name });
            const st = std.Io.Dir.cwd().statFile(self.io, path, .{}) catch continue;
            try archives.append(a, .{ .path = path, .ts_ms = ts, .size = st.size });
        }
        std.mem.sort(Archive, archives.items, {}, struct {
            fn lt(_: void, x: Archive, y: Archive) bool {
                return x.ts_ms < y.ts_ms;
            }
        }.lt);
        const now_ms = Io.Timestamp.now(self.io, .real).toMilliseconds();
        var kept: std.ArrayList(Archive) = .empty;
        var total_archive_bytes: u64 = 0;
        for (archives.items) |arc| {
            if (limits.max_age_ms > 0 and now_ms - arc.ts_ms > limits.max_age_ms) {
                std.Io.Dir.cwd().deleteFile(self.io, arc.path) catch {};
                continue;
            }
            try kept.append(a, arc);
            total_archive_bytes += arc.size;
        }
        const active_size: u64 = if (std.Io.Dir.cwd().statFile(self.io, self.events_path, .{})) |st| st.size else |_| 0;
        var total = active_size + total_archive_bytes;
        var idx: usize = 0;
        while (limits.max_total_bytes > 0 and total > limits.max_total_bytes and idx < kept.items.len) : (idx += 1) {
            const arc = kept.items[idx];
            std.Io.Dir.cwd().deleteFile(self.io, arc.path) catch continue;
            total -= @min(total, arc.size);
        }
    }
};

const ModelInfo = struct {
    base_id: []const u8,
    base_sha256: []const u8,
    adapter_id: ?[]const u8 = null,
    adapter_sha256: ?[]const u8 = null,
};

fn capTokens(tokens: []const u32) []const u32 {
    return if (tokens.len > max_field_tokens) tokens[0..max_field_tokens] else tokens;
}

fn tokenHash(tokens: []const u32) [64]u8 {
    var digest: [32]u8 = undefined;
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    hasher.update(std.mem.sliceAsBytes(tokens));
    hasher.final(&digest);
    return hex32(digest);
}

fn hex32(digest: [32]u8) [64]u8 {
    const chars = "0123456789abcdef";
    var out: [64]u8 = undefined;
    for (digest, 0..) |b, i| {
        out[i * 2] = chars[b >> 4];
        out[i * 2 + 1] = chars[b & 15];
    }
    return out;
}

fn sha256File(io: Io, a: Allocator, path: []const u8) ?[]const u8 {
    const file = std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only }) catch return null;
    defer file.close(io);
    const len = file.length(io) catch return null;
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var buf: [65536]u8 = undefined;
    var off: u64 = 0;
    while (off < len) {
        const want: usize = @intCast(@min(@as(u64, buf.len), len - off));
        const got = file.readPositionalAll(io, buf[0..want], off) catch return null;
        if (got == 0) break;
        hasher.update(buf[0..got]);
        off += got;
    }
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    const hex = hex32(digest);
    const out = a.dupe(u8, &hex) catch return null;
    return out;
}

test "events: verified 模式只记录哈希与元数据，all 模式保留 tokens，追加不截断" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(io, &path_buf);
    const root = path_buf[0..n];
    const model_path = try std.fs.path.join(a, &.{ root, "model.gguf" });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = model_path, .data = "MODELDATA" });
    const adapter_path = try std.fs.path.join(a, &.{ root, "adapter.gguf" });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = adapter_path, .data = "ADAPTER" });

    // 临时把状态根指到 tmp（通过 WUKONG_TUNING_ROOT 会影响同进程其他测试，
    // 因此这里直接构造 Recorder 字段测试追加写路径）。
    const events_dir = try std.fs.path.join(a, &.{ root, "events" });
    try std.Io.Dir.cwd().createDirPath(io, events_dir);
    var rec = Recorder{
        .io = io,
        .mode = .verified,
        .root = root,
        .events_dir = events_dir,
        .events_path = try std.fs.path.join(a, &.{ events_dir, "events.jsonl" }),
        .base_id = "model.gguf",
        .base_sha256 = "",
    };
    const prompt = [_]u32{ 1, 2, 3 };
    const output = [_]u32{ 4, 5 };
    rec.logRequest(a, "trace-1", &prompt);
    rec.logResponse(a, "trace-1", &prompt, &output, .{ .duration_ms = 12.5, .stop_reason = "stop" });

    var rec_all = rec;
    rec_all.mode = .all;
    rec_all.mu = .init;
    rec_all.logResponse(a, "trace-2", &prompt, &output, .{ .duration_ms = 1.0, .stop_reason = "length" });

    const content = try std.Io.Dir.cwd().readFileAlloc(io, rec.events_path, a, .limited(1 << 20));
    var lines = std.mem.splitScalar(u8, content, '\n');
    var count: usize = 0;
    var saw_output_tokens = false;
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        if (!std.mem.startsWith(u8, line, "{")) return error.BadJsonl;
        count += 1;
        if (std.mem.indexOf(u8, line, "\"output_tokens\"") != null) saw_output_tokens = true;
        if (std.mem.indexOf(u8, line, "trace-1") != null and std.mem.indexOf(u8, line, "\"kind\":\"response\"") != null) {
            // verified 模式不保留 token 序列
            try std.testing.expect(std.mem.indexOf(u8, line, "\"output_tokens\"") == null);
            try std.testing.expect(std.mem.indexOf(u8, line, "\"output_hash\"") != null);
        }
    }
    try std.testing.expectEqual(@as(usize, 3), count);
    try std.testing.expect(saw_output_tokens);
}


test "events: 轮转、按总大小与天数清理归档，保留活动文件" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(io, &buf);
    const root = buf[0..n];
    const events_dir = try std.fs.path.join(a, &.{ root, "events" });
    try std.Io.Dir.cwd().createDirPath(io, events_dir);
    const events_path = try std.fs.path.join(a, &.{ events_dir, "events.jsonl" });

    var rec = Recorder{
        .io = io,
        .mode = .verified,
        .root = root,
        .events_dir = events_dir,
        .events_path = events_path,
        .limits = .{ .rotate_bytes = 400, .max_total_bytes = 2000, .max_age_ms = 1000 * 1000 },
        .base_id = "m",
        .base_sha256 = "",
    };
    // 造一个超龄归档（31 天前）与一个很新的归档，触发 prune 时应删掉超龄的。
    const now_ms = Io.Timestamp.now(io, .real).toMilliseconds();
    const old_path = try std.fmt.allocPrint(a, "{s}/events-{d}-0.jsonl", .{ events_dir, now_ms - 31 * 86400 * 1000 });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = old_path, .data = "old\n" });
    const recent_path = try std.fmt.allocPrint(a, "{s}/events-{d}-1.jsonl", .{ events_dir, now_ms - 1000 });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = recent_path, .data = "recent\n" });

    var payload: [60]u32 = undefined;
    @memset(&payload, 1);
    for (0..8) |i| {
        rec.logRequest(a, try std.fmt.allocPrint(a, "t{d}", .{i}), &payload);
        rec.logResponse(a, try std.fmt.allocPrint(a, "t{d}", .{i}), &payload, &payload, .{ .duration_ms = 1.0, .stop_reason = "stop" });
    }
    // 活动文件保留且可读
    const active_stat = try std.Io.Dir.cwd().statFile(io, events_path, .{});
    try std.testing.expect(active_stat.size > 0);
    // 超龄归档被清理
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().access(io, old_path, .{}));
    // 总量不超过上限（含活动文件），且至少存在归档或仅活动文件
    var dir = try std.Io.Dir.cwd().openDir(io, events_dir, .{ .iterate = true });
    defer dir.close(io);
    var total: u64 = 0;
    var archives: usize = 0;
    var it = dir.iterate();
    while (try it.next(io)) |e| {
        if (e.kind != .file) continue;
        const p = try std.fs.path.join(a, &.{ events_dir, e.name });
        const st = try std.Io.Dir.cwd().statFile(io, p, .{});
        total += st.size;
        if (std.mem.startsWith(u8, e.name, "events-")) archives += 1;
    }
    try std.testing.expect(total <= 2000 + 400); // 活动文件本身可略高于 rotate 阈值边界
    try std.testing.expect(archives >= 1);
}
