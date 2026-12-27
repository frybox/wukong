//! 悟空处理日志：文件 + 控制台实时打印，按日期与大小轮转。
//!
//! 默认目录 `~/.wukong/logs/`，文件名 `wukong-YYYY-MM-DD.log`。
//! 单日文件超过 10 MiB 时依次轮转为 `wukong-YYYY-MM-DD-1.log`、
//! `wukong-YYYY-MM-DD-2.log`……；跨日后改用新日期的基础文件。
//! 文件在第一次写日志时才创建，未写过日志的进程不留空文件；
//! 已存在的同日文件以追加方式写入，不截断已有内容。
//! 环境变量：
//! - `WUKONG_LOG_DIR`：覆盖默认日志目录。
//! - `WUKONG_LOG_MAX_BYTES`：单文件大小上限（默认 10 MiB），超过后轮转。
//! - `WUKONG_LOG_QUIET=1`：只写文件，不打印到控制台。
const std = @import("std");
const Io = std.Io;

const default_max_bytes: u64 = 10 * 1024 * 1024;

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
    file: ?Io.File = null,
    /// 当前日志文件名（相对日志目录）。
    path: []const u8 = "",
    /// 当前文件所属日期（`YYYY-MM-DD`）；`file` 为空时无意义。
    current_date: ?[10]u8 = null,
    /// 当前文件序号：0 为基础文件，1、2…… 为同日切分出的后续文件。
    current_index: u64 = 0,
    /// 当前文件已写字节数，也是下一次按位置写入的偏移。
    bytes_written: u64 = 0,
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
        opts: struct { dir_path: ?[]const u8 = null, max_bytes: ?u64 = null, quiet: ?bool = null },
    ) !*Logger {
        const dir_path = if (opts.dir_path) |p| p else try resolveDirPath(arena.allocator());
        var self = try allocator.create(Logger);
        self.* = .{
            .io = io,
            .dir = undefined,
            .quiet = opts.quiet orelse envTruthy("WUKONG_LOG_QUIET"),
            .max_bytes = opts.max_bytes orelse envU64("WUKONG_LOG_MAX_BYTES", default_max_bytes),
            .arena = arena,
        };
        self.dir = try Io.Dir.cwd().createDirPathOpen(io, dir_path, .{});
        // 只建目录、不建日志文件：文件在第一次写日志时按需创建。
        return self;
    }

    pub fn deinit(self: *Logger) void {
        self.closeFile();
        self.dir.close(self.io);
    }

    /// 写入一条日志：`[时间] [级别] [事件] 字段`，文件与控制台同时输出。
    /// 字段为逗号分隔的 `key: value`，带单位的键写成 `queue/ms` 形式。
    /// 文件记录完整消息；控制台回显把 `id:` 后的长 id 缩短展示。
    pub fn log(self: *Logger, level: Level, comptime fmt: []const u8, args: anytype) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        const line = self.formatLine(level, fmt, args) catch return;
        self.writeLine(line) catch return;
        if (!self.quiet and console_echo) {
            const display = shortenConsoleIds(self.arena.allocator(), line) catch line;
            std.debug.print("{s}\n", .{display});
        }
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
        const now = Io.Clock.Timestamp.now(self.io, .real).raw.toSeconds();
        try self.ensureFile(now, line.len + 1);
        const f = self.file.?;
        const offset = self.bytes_written;
        // 按位置写入并以已写字节数计偏移，天然追加到已有文件末尾，
        // 不依赖打开时的顺序位置。
        try Io.File.writePositionalAll(f, self.io, line, offset);
        try Io.File.writePositionalAll(f, self.io, "\n", offset + line.len);
        try Io.File.sync(f, self.io);
        self.bytes_written += line.len + 1;
    }

    /// 确保当前文件可容纳本次写入（`write_len` 含换行）：日期变化或
    /// 写入将超出单文件上限时，先关旧文件再打开合适的新文件。
    fn ensureFile(self: *Logger, epoch_seconds: i64, write_len: usize) !void {
        const date = formatDate(epoch_seconds);
        if (self.file != null) {
            if (self.current_date) |cur| {
                if (std.mem.eql(u8, &date, &cur) and
                    (self.max_bytes == 0 or self.bytes_written == 0 or self.bytes_written + @as(u64, @intCast(write_len)) <= self.max_bytes))
                {
                    return;
                }
            }
        }
        var start_index: u64 = 0;
        if (self.file != null) {
            if (self.current_date) |cur| {
                if (std.mem.eql(u8, &date, &cur)) start_index = self.current_index + 1;
            }
        }
        self.closeFile();
        try self.openDailyFile(date, start_index, write_len);
    }

    /// 从 `start_index` 起逐个候选文件探测：已有文件若再写本次记录会
    /// 超限则跳到下一个序号；空文件或空间够的文件直接以追加方式打开。
    fn openDailyFile(self: *Logger, date: [10]u8, start_index: u64, write_len: usize) !void {
        var index = start_index;
        while (true) {
            const name = try fileName(self.arena.allocator(), date, index);
            const f = try self.dir.createFile(self.io, name, .{ .read = false, .truncate = false });
            errdefer f.close(self.io);
            const size = Io.File.length(f, self.io) catch |err| {
                f.close(self.io);
                return err;
            };
            if (self.max_bytes != 0 and size != 0 and size + @as(u64, @intCast(write_len)) > self.max_bytes) {
                f.close(self.io);
                index += 1;
                continue;
            }
            self.file = f;
            self.path = name;
            self.current_date = date;
            self.current_index = index;
            self.bytes_written = size;
            return;
        }
    }

    fn closeFile(self: *Logger) void {
        if (self.file) |f| {
            Io.File.sync(f, self.io) catch {};
            f.close(self.io);
            self.file = null;
        }
    }
};

/// 把控制台行里的 `id: <长 id>` 压成 `id: <前 2..后 4>`，例如
/// `id: chatcmpl-...d9bb` 显示为 `id: ch..d9bb`；长度不超过 8 的 id
/// 保持原样，其余字段与消息内容不变。无可缩短内容时直接返回原行。
fn shortenConsoleIds(allocator: std.mem.Allocator, line: []const u8) ![]const u8 {
    if (std.mem.indexOf(u8, line, "id: ") == null) return line;
    var alloc_w: std.Io.Writer.Allocating = .init(allocator);
    var i: usize = 0;
    while (i < line.len) {
        // 前一个字节不是字母数字或下划线时才视为字段边界。
        if ((i == 0 or (!std.ascii.isAlphanumeric(line[i - 1]) and line[i - 1] != '_')) and std.mem.startsWith(u8, line[i..], "id: ")) {
            var end = i + 4;
            while (end < line.len and !std.ascii.isWhitespace(line[end]) and line[end] != ',') end += 1;
            const value = line[i + 4 .. end];
            if (value.len > 8) {
                try alloc_w.writer.writeAll("id: ");
                try alloc_w.writer.writeAll(value[0..2]);
                try alloc_w.writer.writeAll("..");
                try alloc_w.writer.writeAll(value[value.len - 4 ..]);
                i = end;
                continue;
            }
        }
        try alloc_w.writer.writeByte(line[i]);
        i += 1;
    }
    return try alloc_w.toOwnedSlice();
}

/// `YYYY-MM-DD`（UTC；`std.time` 不提供本地时区偏移）。
fn formatDate(epoch_seconds: i64) [10]u8 {
    const epoch = std.time.epoch.EpochSeconds{ .secs = @intCast(epoch_seconds) };
    const ymd = epoch.getEpochDay().calculateYearDay();
    const md = ymd.calculateMonthDay();
    var out: [10]u8 = undefined;
    const y: u16 = @intCast(ymd.year);
    const mo: u8 = @intFromEnum(md.month);
    const d: u8 = md.day_index + 1;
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
    return out;
}

/// `YYYY-MM-DD HH:MM:SS`（UTC），用作日志行的时间戳。
fn formatStamp(epoch_seconds: i64) [19]u8 {
    var out: [19]u8 = undefined;
    const date = formatDate(epoch_seconds);
    @memcpy(out[0..10], &date);
    const epoch = std.time.epoch.EpochSeconds{ .secs = @intCast(epoch_seconds) };
    const ds = epoch.getDaySeconds();
    const h: u8 = ds.getHoursIntoDay();
    const mi: u8 = ds.getMinutesIntoHour();
    const s: u8 = ds.getSecondsIntoMinute();
    out[10] = ' ';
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

/// 序号 0 为 `wukong-YYYY-MM-DD.log`，序号 n 为 `wukong-YYYY-MM-DD-n.log`。
fn fileName(allocator: std.mem.Allocator, date: [10]u8, index: u64) ![]const u8 {
    if (index == 0) {
        return std.fmt.allocPrint(allocator, "wukong-{s}.log", .{&date});
    }
    return std.fmt.allocPrint(allocator, "wukong-{s}-{d}.log", .{ &date, index });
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

test "日志日期与时间戳格式" {
    try std.testing.expectEqualStrings("2023-11-14", &formatDate(1_700_000_000));
    const s = formatStamp(1_700_000_000);
    try std.testing.expectEqualStrings("2023-11-14 22:13:20", &s);
}

test "日志文件名按日期与序号生成" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try std.testing.expectEqualStrings("wukong-2023-11-14.log", try fileName(a, "2023-11-14".*, 0));
    try std.testing.expectEqualStrings("wukong-2023-11-14-1.log", try fileName(a, "2023-11-14".*, 1));
    try std.testing.expectEqualStrings("wukong-2023-11-14-2.log", try fileName(a, "2023-11-14".*, 2));
}

test "控制台长 id 缩短为前 2..后 4，文件行保持完整" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const line = "[2026-12-27 12:00:00] [INFO] [生成开始] id: chatcmpl-0123456789abcdef0123456789d9bb, prompt: 3, prefill/ms: 64.1, prefill/tok/s: 9113.0";
    try std.testing.expectEqualStrings(
        "[2026-12-27 12:00:00] [INFO] [生成开始] id: ch..d9bb, prompt: 3, prefill/ms: 64.1, prefill/tok/s: 9113.0",
        try shortenConsoleIds(a, line),
    );
    try std.testing.expectEqualStrings("id: ms..6789", try shortenConsoleIds(a, "id: msg_abcdef0123456789"));
    // 长度不超过 8 的 id 与非 id 字段保持原样。
    try std.testing.expectEqualStrings("id: abc123, key: 0123456789abcdef", try shortenConsoleIds(a, "id: abc123, key: 0123456789abcdef"));
    // 无 id 字段时直接返回原行。
    try std.testing.expectEqualStrings("[服务启动] model: m, addr: 127.0.0.1:8080, context_length: 163840", try shortenConsoleIds(a, "[服务启动] model: m, addr: 127.0.0.1:8080, context_length: 163840"));
}

/// 收集目录下全部文件名（不含子目录），调用方负责释放。
fn listNames(io: Io, dir_path: []const u8) ![]const []const u8 {
    const a = std.testing.allocator;
    var names: std.ArrayList([]const u8) = .empty;
    errdefer {
        for (names.items) |n| a.free(n);
        names.deinit(a);
    }
    var dir = try Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true });
    defer dir.close(io);
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file) continue;
        try names.append(a, try a.dupe(u8, entry.name));
    }
    return names.toOwnedSlice(a);
}

fn todayFileName(io: Io) [10]u8 {
    return formatDate(Io.Clock.Timestamp.now(io, .real).raw.toSeconds());
}

test "未写日志时不创建日志文件，写后按日期建一个文件" {
    const io = std.testing.io;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const logger = try Logger.initWith(io, &arena, arena.allocator(), .{
        .dir_path = ".zig-cache/wukong-log-lazy-test",
        .quiet = true,
    });
    defer logger.deinit();
    defer Io.Dir.cwd().deleteTree(io, ".zig-cache/wukong-log-lazy-test") catch {};
    // 初始化只建目录，不产生文件。
    try std.testing.expectEqual(@as(usize, 0), try countFiles(io, ".zig-cache/wukong-log-lazy-test"));
    logger.log(.info, "第一条记录", .{});
    const names = try listNames(io, ".zig-cache/wukong-log-lazy-test");
    defer {
        for (names) |nm| std.testing.allocator.free(nm);
        std.testing.allocator.free(names);
    }
    try std.testing.expectEqual(@as(usize, 1), names.len);
    var expected: [64]u8 = undefined;
    const want = std.fmt.bufPrint(&expected, "wukong-{s}.log", .{todayFileName(io)}) catch unreachable;
    try std.testing.expectEqualStrings(want, names[0]);
    // 写入的文件非空。
    var dir = try Io.Dir.cwd().openDir(io, ".zig-cache/wukong-log-lazy-test", .{});
    defer dir.close(io);
    var f = try dir.openFile(io, names[0], .{});
    defer f.close(io);
    try std.testing.expect((try f.length(io)) > 0);
}

test "日志文件按大小轮转到 -1、-2 等后缀且文件非空" {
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
    const names = try listNames(io, ".zig-cache/wukong-log-test");
    defer {
        for (names) |nm| std.testing.allocator.free(nm);
        std.testing.allocator.free(names);
    }
    // 每条记录连同时间戳约 53 字节，64 字节上限下各占一个文件。
    try std.testing.expectEqual(@as(usize, 6), names.len);
    var seen: usize = 0;
    var dir = try Io.Dir.cwd().openDir(io, ".zig-cache/wukong-log-test", .{});
    defer dir.close(io);
    for (names) |name| {
        // 文件名只到日期或日期-序号，没有秒级时间戳。
        try std.testing.expect(!std.mem.containsAtLeast(u8, name, 1, ":"));
        try std.testing.expect(std.mem.startsWith(u8, name, "wukong-"));
        if (std.mem.endsWith(u8, name, "-5.log")) seen += 1;
        var f = try dir.openFile(io, name, .{});
        defer f.close(io);
        try std.testing.expect((try f.length(io)) > 0);
    }
    try std.testing.expectEqual(@as(usize, 1), seen);
    try std.testing.expect(std.mem.endsWith(u8, logger.path, "-5.log"));
}

test "已有同日文件时追加而不是截断" {
    const io = std.testing.io;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const date = todayFileName(io);
    const name = try fileName(std.testing.allocator, date, 0);
    defer std.testing.allocator.free(name);
    const dir_path = ".zig-cache/wukong-log-append-test";
    // 先手工种入一条已有内容，再启动日志器写新记录。
    try Io.Dir.cwd().createDirPath(io, dir_path);
    {
        var seed_dir = try Io.Dir.cwd().openDir(io, dir_path, .{});
        defer seed_dir.close(io);
        var f = try seed_dir.createFile(io, name, .{});
        defer f.close(io);
        try Io.File.writeStreamingAll(f, io, "已有内容\n");
    }
    const logger = try Logger.initWith(io, &arena, arena.allocator(), .{
        .dir_path = dir_path,
        .quiet = true,
    });
    defer logger.deinit();
    defer Io.Dir.cwd().deleteTree(io, dir_path) catch {};
    logger.log(.info, "追加记录", .{});
    var dir = try Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);
    var f = try dir.openFile(io, name, .{});
    defer f.close(io);
    var buf: [512]u8 = undefined;
    const got = try f.readPositionalAll(io, &buf, 0);
    try std.testing.expect(std.mem.startsWith(u8, buf[0..got], "已有内容\n"));
    try std.testing.expect(std.mem.containsAtLeast(u8, buf[0..got], 1, "追加记录"));
    try std.testing.expectEqual(@as(usize, 1), try countFiles(io, dir_path));
}

test "已有同日基础文件已超限时写入 -1 文件" {
    const io = std.testing.io;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const date = todayFileName(io);
    const base = try fileName(std.testing.allocator, date, 0);
    defer std.testing.allocator.free(base);
    const dir_path = ".zig-cache/wukong-log-full-test";
    try Io.Dir.cwd().createDirPath(io, dir_path);
    {
        var seed_dir = try Io.Dir.cwd().openDir(io, dir_path, .{});
        defer seed_dir.close(io);
        var f = try seed_dir.createFile(io, base, .{});
        defer f.close(io);
        try Io.File.writeStreamingAll(f, io, "0123456789ABCDEFGHIJ");
    }
    const logger = try Logger.initWith(io, &arena, arena.allocator(), .{
        .dir_path = dir_path,
        .max_bytes = 16,
        .quiet = true,
    });
    defer logger.deinit();
    defer Io.Dir.cwd().deleteTree(io, dir_path) catch {};
    logger.log(.info, "写入后续文件", .{});
    try std.testing.expect(std.mem.endsWith(u8, logger.path, "-1.log"));
    var dir = try Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);
    var base_f = try dir.openFile(io, base, .{});
    defer base_f.close(io);
    try std.testing.expectEqual(@as(u64, 20), try base_f.length(io));
}

fn countFiles(io: Io, dir_path: []const u8) !usize {
    var dir = try Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true });
    defer dir.close(io);
    var count: usize = 0;
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind == .file) count += 1;
    }
    return count;
}
