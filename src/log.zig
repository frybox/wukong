//! 悟空处理日志：文件 + 控制台实时打印，按时间和大小轮转。
//!
//! 默认目录 `~/.wukong/logs/`，文件名 `wukong-YYYY-MM-DD-HH:MM:SS.log`。
//! 环境变量：
//! - `WUKONG_LOG_DIR`：覆盖默认日志目录。
//! - `WUKONG_LOG_MAX_BYTES`：单文件大小上限（默认 16 MiB），超过后轮转。
//! - `WUKONG_LOG_INTERVAL_HOURS`：时间轮转间隔（默认 24 小时）。
//! - `WUKONG_LOG_QUIET=1`：只写文件，不打印到控制台。
const std = @import("std");
const Io = std.Io;

const default_max_bytes: u64 = 16 * 1024 * 1024;
const default_interval_hours: u64 = 24;

pub const Level = enum { info, warn, err };

/// 进程级单例；未初始化时所有日志调用为空操作。
pub var g_logger: ?*Logger = null;

/// 控制台回显开关；全屏 TUI 运行时关闭，避免日志打断界面。
pub var console_echo: bool = true;

pub const Logger = struct {
    mu: Io.Mutex = .init,
    io: Io,
    dir: Io.Dir,
    quiet: bool,
    max_bytes: u64,
    interval_ns: i96,
    file: ?Io.File = null,
    /// 当前日志文件名（相对日志目录）。
    path: []const u8 = "",
    bytes_written: u64 = 0,
    opened_ns: i96 = 0,
    /// 上次轮转使用的秒级时间戳，防同一秒内多次轮转覆盖同一文件。
    last_stamp: ?[19]u8 = null,
    seq: u64 = 0,
    /// 拼装记录的分配器；进程级单例生命周期与进程相同。
    arena: *std.heap.ArenaAllocator,

    pub fn init(io: Io, arena: *std.heap.ArenaAllocator, allocator: std.mem.Allocator) !*Logger {
        return initWith(io, arena, allocator, .{});
    }

    /// 注入目录与上限的变体，供测试使用；未注入时走环境变量与默认值。
    pub fn initWith(
        io: Io,
        arena: *std.heap.ArenaAllocator,
        allocator: std.mem.Allocator,
        opts: struct { dir_path: ?[]const u8 = null, max_bytes: ?u64 = null, interval_ns: ?i96 = null, quiet: ?bool = null },
    ) !*Logger {
        const dir_path = if (opts.dir_path) |p| p else try resolveDirPath(arena.allocator());
        var self = try allocator.create(Logger);
        self.* = .{
            .io = io,
            .dir = undefined,
            .quiet = opts.quiet orelse envTruthy("WUKONG_LOG_QUIET"),
            .max_bytes = opts.max_bytes orelse envU64("WUKONG_LOG_MAX_BYTES", default_max_bytes),
            .interval_ns = if (opts.interval_ns) |v| v else @as(i96, @intCast(envU64("WUKONG_LOG_INTERVAL_HOURS", default_interval_hours))) * 3_600_000_000_000,
            .arena = arena,
        };
        self.dir = try Io.Dir.cwd().createDirPathOpen(io, dir_path, .{});
        errdefer self.dir.close(io);
        try self.rotate(io, true);
        return self;
    }

    pub fn deinit(self: *Logger) void {
        if (self.file) |f| {
            Io.File.sync(f, self.io) catch {};
            f.close(self.io);
        }
        self.dir.close(self.io);
    }

    /// 写入一条日志：`[时间] [级别] 消息`，文件与控制台同时输出。
    pub fn log(self: *Logger, level: Level, comptime fmt: []const u8, args: anytype) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        const line = self.formatLine(level, fmt, args) catch return;
        self.writeLine(line) catch return;
        if (!self.quiet and console_echo) std.debug.print("{s}\n", .{line});
    }

    fn formatLine(self: *Logger, level: Level, comptime fmt: []const u8, args: anytype) ![]const u8 {
        const now = Io.Clock.Timestamp.now(self.io, .real).raw;
        const stamp = formatStamp(now.toSeconds());
        const tag: []const u8 = switch (level) {
            .info => "INFO",
            .warn => "WARN",
            .err => "ERROR",
        };
        var alloc_w: std.Io.Writer.Allocating = .init(self.arena.allocator());
        try alloc_w.writer.print("[{s}] [{s}] ", .{ &stamp, tag });
        try alloc_w.writer.print(fmt, args);
        return try alloc_w.toOwnedSlice();
    }

    fn writeLine(self: *Logger, line: []const u8) !void {
        const now = Io.Clock.Timestamp.now(self.io, .real).raw.nanoseconds;
        if (self.file == null) try self.rotate(self.io, true);
        if (self.bytes_written + line.len + 1 > self.max_bytes or now - self.opened_ns >= self.interval_ns) {
            try self.rotate(self.io, false);
        }
        const f = self.file.?;
        try Io.File.writeStreamingAll(f, self.io, line);
        try Io.File.writeStreamingAll(f, self.io, "\n");
        try Io.File.sync(f, self.io);
        self.bytes_written += line.len + 1;
    }

    fn rotate(self: *Logger, io: Io, first: bool) !void {
        if (self.file) |f| {
            Io.File.sync(f, io) catch {};
            f.close(io);
            self.file = null;
        }
        const name = try self.nextFileName(io);
        const f = try self.dir.createFile(io, name, .{ .read = false, .truncate = first });
        self.file = f;
        self.path = name;
        self.bytes_written = 0;
        self.opened_ns = Io.Clock.Timestamp.now(io, .real).raw.nanoseconds;
    }

    /// 文件名按秒级时间戳生成；同一秒内再轮转时追加序号，避免覆盖。
    fn nextFileName(self: *Logger, io: Io) ![]const u8 {
        const stamp = formatStamp(Io.Clock.Timestamp.now(io, .real).raw.toSeconds());
        if (self.last_stamp) |prev| {
            if (std.mem.eql(u8, &stamp, &prev)) self.seq += 1 else self.seq = 0;
        } else {
            self.seq = 0;
        }
        self.last_stamp = stamp;
        if (self.seq == 0) {
            return std.fmt.allocPrint(self.arena.allocator(), "wukong-{s}.log", .{&stamp});
        }
        return std.fmt.allocPrint(self.arena.allocator(), "wukong-{s}-{d}.log", .{ &stamp, self.seq });
    }
};

/// `YYYY-MM-DD-HH:MM:SS`（UTC；`std.time` 不提供本地时区偏移）。
fn formatStamp(epoch_seconds: i64) [19]u8 {
    const epoch = std.time.epoch.EpochSeconds{ .secs = @intCast(epoch_seconds) };
    const ymd = epoch.getEpochDay().calculateYearDay();
    const md = ymd.calculateMonthDay();
    const ds = epoch.getDaySeconds();
    var out: [19]u8 = undefined;
    const y: u16 = @intCast(ymd.year);
    const mo: u8 = @intFromEnum(md.month);
    const d: u8 = md.day_index + 1;
    const h: u8 = ds.getHoursIntoDay();
    const mi: u8 = ds.getMinutesIntoHour();
    const s: u8 = ds.getSecondsIntoMinute();
    out[0] = @intCast(y / 1000 + '0');
    out[1] = @intCast(y / 100 % 10 + '0');
    out[2] = @intCast(y / 10 % 10 + '0');
    out[3] = @intCast(y % 10 + '0');
    out[4] = '-';
    out[5] = @intCast(mo / 10 + '0');
    out[6] = @intCast(mo % 10 + '0');
    out[7] = '-';
    out[8] = @intCast(d / 10 + '0');
    out[9] = @intCast(d % 10 + '0');
    out[10] = '-';
    out[11] = @intCast(h / 10 + '0');
    out[12] = @intCast(h % 10 + '0');
    out[13] = ':';
    out[14] = @intCast(mi / 10 + '0');
    out[15] = @intCast(mi % 10 + '0');
    out[16] = ':';
    out[17] = @intCast(s / 10 + '0');
    out[18] = @intCast(s % 10 + '0');
    return out;
}

fn resolveDirPath(arena: std.mem.Allocator) ![]const u8 {
    if (envGet("WUKONG_LOG_DIR")) |v| return arena.dupe(u8, v);
    const home = envGet("WUKONG_HOME") orelse envGet("HOME");
    if (home) |h| return std.fs.path.join(arena, &.{ h, ".wukong", "logs" });
    return error.NoHomeDirectory;
}

fn envGet(name: []const u8) ?[]const u8 {
    const map = @import("process_env.zig").map orelse return null;
    return map.get(name);
}

fn envU64(name: []const u8, fallback: u64) u64 {
    const v = envGet(name) orelse return fallback;
    return std.fmt.parseInt(u64, v, 10) catch fallback;
}

fn envTruthy(name: []const u8) bool {
    const v = envGet(name) orelse return false;
    return std.mem.eql(u8, v, "1") or std.ascii.eqlIgnoreCase(v, "true");
}

pub fn info(comptime fmt: []const u8, args: anytype) void {
    if (g_logger) |l| l.log(.info, fmt, args);
}

pub fn warn(comptime fmt: []const u8, args: anytype) void {
    if (g_logger) |l| l.log(.warn, fmt, args);
}

pub fn errLog(comptime fmt: []const u8, args: anytype) void {
    if (g_logger) |l| l.log(.err, fmt, args);
}

test "日志戳格式" {
    const s = formatStamp(1_700_000_000);
    try std.testing.expectEqualStrings("2023-11-14-22:13:20", &s);
}

test "日志文件按大小轮转" {
    const io = std.testing.io;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const logger = try Logger.initWith(io, &arena, arena.allocator(), .{
        .dir_path = ".zig-cache/wukong-log-test",
        .max_bytes = 64,
        .quiet = true,
    });
    defer logger.deinit();
    defer Io.Dir.cwd().deleteTree(io, ".zig-cache/wukong-log-test") catch {};
    var n: usize = 0;
    while (n < 6) : (n += 1) {
        logger.log(.info, "轮转测试记录 {d}", .{n});
    }
    var log_dir = try Io.Dir.cwd().openDir(io, ".zig-cache/wukong-log-test", .{ .iterate = true });
    defer log_dir.close(io);
    var it = log_dir.iterate();
    var count: usize = 0;
    while (try it.next(io)) |_| count += 1;
    try std.testing.expect(count >= 2);
    try std.testing.expect(std.mem.startsWith(u8, logger.path, "wukong-"));
}
