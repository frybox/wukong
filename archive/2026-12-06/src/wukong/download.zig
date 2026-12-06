// wukong 猴脑（hounao，GGUF 权重）下载器 —— FR-2.1（M3）
//
// 职责：按 models.toml 的 sources（url + sha256 + size）把模型文件下载到
//   ~/.wukong/models/<id>.gguf（WUKONG_MODELS_DIR 可覆盖；WUKONG_HOME 可覆盖主目录）。
// 能力：
//   - 断点续传：已下载的 .part 临时文件 + HTTP `Range: bytes=N-`；
//       206 → 续传追加；200 → 源不支持 Range/文件变了，从头覆盖 .part；
//       416 → 本地 .part 已 ≥ 源文件，删掉重下。
//   - 流式 sha256 校验：整文件读入哈希（.part 完成后校验），不符 → 删 .part 换下一源。
//   - 多源 fallback：按 sources 顺序逐个尝试，全部失败 → error.DownloadFailed。
//   - 原子落盘：.part 校验通过后才 rename 成 <id>.gguf。
//
// 传输层：自包含受限 HTTP/1.1 GET 客户端（裸 socket + 限时读，镜像 houtou.zig），
// 仅支持明文 http://（FR-9.2：TLS 由用户负责，如 SSH tunnel）、单连接、Connection: close。
// 不做重定向（下载 URL 应直接可下；重定向留待办）。
//
// 纯逻辑（parseUrl / rangeHeader / nextAction）与 IO 解耦，单测覆盖；
// 端到端（真实 socket + mock Range server）在 tests/e2e/wukong_download.sh。

const std = @import("std");
const Io = std.Io;
const net = Io.net;

/// 一个下载源。
pub const Source = struct {
    url: []const u8,
    /// 期望 sha256（64 位小写 hex）。null = 跳过校验（不推荐）。
    sha256: ?[]const u8 = null,
    /// 期望字节数（可选，用于进度显示；null = 未知）。
    size: ?usize = null,
};

/// 进度回调：每写一块被调（done_bytes, total_bytes?）。
pub const Progress = struct {
    cb: *const fn (user: ?*anyopaque, done_bytes: usize, total: ?usize) void,
    user: ?*anyopaque = null,
};

/// 解析 http://host:port/path → {host, port, path}。仅支持明文 http，无 TLS/重定向。
/// 返回的切片均指向入参 s（调用方须保证 s 生命周期 ≥ 返回值使用期）。
pub const ParsedUrl = struct {
    host: []const u8,
    port: u16,
    path: []const u8,
};

pub fn parseUrl(s: []const u8) !ParsedUrl {
    if (!std.mem.startsWith(u8, s, "http://")) return error.UnsupportedScheme;
    var rest = s["http://".len..];
    // 拆 authority 与 path
    const slash = std.mem.indexOfScalar(u8, rest, '/') orelse rest.len;
    const authority = rest[0..slash];
    const path = rest[slash..]; // 含前导 '/'
    if (path.len == 0) return error.BadPath;
    // 拆 host 与 port
    const colon = std.mem.lastIndexOfScalar(u8, authority, ':');
    return if (colon) |ci| .{
        .host = authority[0..ci],
        .port = std.fmt.parseInt(u16, authority[ci + 1 ..], 10) catch return error.BadPort,
        .path = path,
    } else .{
        .host = authority,
        .port = 80,
        .path = path,
    };
}

/// 构造 `Range: bytes=N-` 头写入 buf（N 为已下载字节数）。N==0 → null（不发 Range，整文件）。
/// buf 由调用方提供（避免返回栈上悬垂切片）。
pub fn rangeHeader(buf: []u8, already: usize) ?[]const u8 {
    if (already == 0) return null;
    return std.fmt.bufPrint(buf, "Range: bytes={d}-\r\n", .{already}) catch null;
}

/// 依响应状态 + 本地已有字节，决定下载动作（纯函数，供单测）。
pub const Action = enum { append, restart, reset, fail };

/// status: 200/206/416/其余；local: .part 已有字节数。
pub fn nextAction(status: u16, local: usize) Action {
    return switch (status) {
        206 => if (local > 0) .append else .restart,
        200 => .restart, // 源不支持 Range 或文件已变 → 覆盖
        416 => .reset, // 本地 ≥ 源 → 删掉重下
        else => .fail,
    };
}

/// sha256 校验：file_hex（64 位 hex，大小写不敏感）与 digest 是否一致。
pub fn sha256Matches(file_hex: []const u8, digest: []const u8) bool {
    if (file_hex.len != digest.len) return false;
    return std.ascii.eqlIgnoreCase(file_hex, digest);
}

/// 下载一个源到目标 .part 文件（续传），校验后 rename 成 dest。
/// 返回 dest 路径。err 由调用方决定换源。
pub fn downloadOne(
    io: Io,
    a: std.mem.Allocator,
    src: Source,
    dest: []const u8,
    read_timeout: Io.Timeout,
    progress: Progress,
    interrupt: ?*const std.atomic.Value(bool),
) !void {
    const part = try partPath(a, dest);
    defer a.free(part);

    // 本地已有字节数（.part 不存在 → 0）
    var already: usize = 0;
    if (fileSize(part)) |n| {
        already = n;
    }

    const parsed = try parseUrl(src.url);
    const addr = net.IpAddress.parse(parsed.host, parsed.port) catch return error.BadAddress;
    var stream = try addr.connect(io, .{ .mode = .stream });
    defer stream.close(io);

    // 请求头
    var wbuf: [1024]u8 = undefined;
    var fw = net.Stream.Writer.init(stream, io, &wbuf);
    const wout = &fw.interface;
    var hbuf: [512]u8 = undefined;
    var hdr = std.ArrayList(u8).empty;
    defer hdr.deinit(a);
    try hdr.appendSlice(a, std.fmt.bufPrint(&hbuf, "GET {s} HTTP/1.1\r\nHost: {s}:{d}\r\nConnection: close\r\n", .{ parsed.path, parsed.host, parsed.port }) catch return error.Unexpected);
    var rbuf2: [64]u8 = undefined;
    if (rangeHeader(&rbuf2, already)) |rh| {
        try hdr.appendSlice(a, rh);
    }
    try wout.writeAll(hdr.items);
    try wout.writeAll("\r\n");
    try wout.flush();

    // 响应头
    const rbuf = try a.alloc(u8, 16 * 1024);
    defer a.free(rbuf);
    var reader = Reader.init(stream, io, rbuf, read_timeout, interrupt);
    const status_line = (try reader.nextLine(a)) orelse return error.Unexpected;
    const sl = std.mem.trim(u8, status_line, "\r");
    if (!std.mem.startsWith(u8, sl, "HTTP/1.")) return error.BadResponse;
    const sp = std.mem.indexOfScalar(u8, sl, ' ') orelse return error.BadResponse;
    const rest = std.mem.trim(u8, sl[sp + 1 ..], " \t");
    const sp2 = std.mem.indexOfAny(u8, rest, " \t") orelse rest.len;
    const status = std.fmt.parseInt(u16, rest[0..sp2], 10) catch return error.BadResponse;

    const act = nextAction(status, already);
    if (act == .fail) return error.BadStatus;

    // 消费响应头（到空行）；取 content-length / content-range 供字节数校验。
    var content_len: ?usize = null;
    var range_total: ?usize = null;
    while (true) {
        const hl = (try reader.nextLine(a)) orelse return error.Unexpected;
        const lt = std.mem.trim(u8, hl, "\r");
        if (lt.len == 0) break; // 空行 = 头结束
        var low = try a.alloc(u8, lt.len);
        defer a.free(low);
        for (lt, 0..) |c, i| low[i] = if (c >= 'A' and c <= 'Z') c + ('a' - 'A') else c;
        if (std.mem.startsWith(u8, low, "content-length:")) {
            content_len = std.fmt.parseInt(usize, std.mem.trim(u8, low["content-length:".len..], " "), 10) catch null;
        } else if (std.mem.startsWith(u8, low, "content-range:")) {
            // "bytes A-B/TOTAL" 或 "bytes */TOTAL"
            const after = std.mem.trim(u8, low["content-range:".len..], " ");
            const slash = std.mem.indexOfScalar(u8, after, '/') orelse continue;
            range_total = std.fmt.parseInt(usize, std.mem.trim(u8, after[slash + 1 ..], " "), 10) catch null;
        }
    }
    // 期望总字节数（进度与最终校验的基准）
    const expected_total: ?usize = src.size orelse range_total;

    // 打开 .part（续传 append / 重头 create）
    var file = openPart(part, act != .append) catch |e| {
        std.debug.print("download: open part failed: {}\n", .{e});
        return e;
    };
    defer file.close();

    // 读 body 流式写 + 哈希
    var sha = std.crypto.hash.sha2.Sha256.init(.{});
    var done: usize = 0;
    if (act == .append) {
        // 206 续传：先对已有 .part 字节做哈希前缀（整文件 sha = 前缀 + 新段）
        done = try hashFile(part, &sha);
        if (done != already) return error.LocalFileChanged;
        progress.cb(progress.user, done, expected_total);
    }
    var tmp: [64 * 1024]u8 = undefined;
    var body: usize = 0;
    while (true) {
        if (interrupt) |i| if (i.load(.seq_cst)) return error.Interrupted;
        const n = try reader.readRaw(&tmp);
        if (n == 0) break;
        try file.writeAll(tmp[0..n]);
        sha.update(tmp[0..n]);
        done += n;
        body += n;
        progress.cb(progress.user, done, expected_total);
    }
    if (content_len != null and content_len.? != body) return error.BodyTruncated;
    // 字节数校验（catalog size 优先，其次服务端声明的总长）
    if (expected_total) |want_total| {
        if (done != want_total) return error.SizeMismatch;
    }
    // sha256 校验
    const digest = sha.finalResult();
    var hex: [64]u8 = undefined;
    const hexs = std.fmt.bufPrint(&hex, "{x}", .{digest}) catch return error.Unexpected;
    if (src.sha256) |want| {
        if (!sha256Matches(hexs, want)) return error.ChecksumMismatch;
    }

    // 原子落盘：.part → dest
    renameFile(part, dest) catch |e| {
        std.debug.print("download: rename failed: {}\n", .{e});
        return e;
    };
}

/// 多源 fallback：按顺序逐个 downloadOne，成功即返回；全失败 → DownloadFailed。
pub fn download(
    io: Io,
    a: std.mem.Allocator,
    sources: []const Source,
    dest: []const u8,
    read_timeout: Io.Timeout,
    progress: Progress,
    interrupt: ?*const std.atomic.Value(bool),
) !void {
    var last_err: anyerror = error.DownloadFailed;
    for (sources) |src| {
        downloadOne(io, a, src, dest, read_timeout, progress, interrupt) catch |e| {
            last_err = e;
            // 删掉损坏/不完整的 .part，下一源从头
            const pp = partPath(a, dest) catch continue;
            _ = deleteFile(pp) catch {};
            a.free(pp);
            continue;
        };
        return;
    }
    return last_err;
}

// ============================================================
// 文件 IO（原始 syscall，镜像 platform.zig / model.zig 风格）
// ============================================================

fn partPath(a: std.mem.Allocator, dest: []const u8) ![]u8 {
    return std.fmt.allocPrint(a, "{s}.part", .{dest});
}

/// 文件大小（不存在 → null）：statx（AT_FDCWD + 相对/绝对路径）。
fn fileSize(path: []const u8) ?usize {
    var st: std.os.linux.Statx = undefined;
    const rc = std.os.linux.statx(
        std.os.linux.AT.FDCWD,
        zstr(path),
        0,
        .{ .SIZE = true },
        &st,
    );
    if (std.os.linux.errno(rc) != .SUCCESS) return null;
    return @as(usize, @intCast(st.size));
}

// 打开失败返回 -1（调用方按 fd<0 判错）。
fn openO_RDONLY(path: []const u8) i32 {
    const z = zstr(path);
    const raw = std.os.linux.openat(std.os.linux.AT.FDCWD, z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    return switch (std.os.linux.errno(raw)) {
        .SUCCESS => @intCast(raw),
        else => -1,
    };
}
fn openO_WRONLY_CTRUNC(path: []const u8) i32 {
    const z = zstr(path);
    const raw = std.os.linux.openat(std.os.linux.AT.FDCWD, z, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .CLOEXEC = true }, 0o644);
    return switch (std.os.linux.errno(raw)) {
        .SUCCESS => @intCast(raw),
        else => -1,
    };
}
fn openO_WRONLY_APPEND(path: []const u8) i32 {
    const z = zstr(path);
    const raw = std.os.linux.openat(std.os.linux.AT.FDCWD, z, .{ .ACCMODE = .WRONLY, .CREAT = true, .APPEND = true, .CLOEXEC = true }, 0o644);
    return switch (std.os.linux.errno(raw)) {
        .SUCCESS => @intCast(raw),
        else => -1,
    };
}
/// 路径 → NUL 结尾（buf 由调用方提供，保证与 syscall 同生命周期）。
fn zstr(s: []const u8) [:0]const u8 {
    var buf: [std.fs.max_path_bytes + 1]u8 = undefined;
    return zstrBuf(s, &buf).?;
}

fn zstrBuf(s: []const u8, buf: *[std.fs.max_path_bytes + 1]u8) ?[:0]const u8 {
    if (s.len > buf.len - 1) return null;
    @memcpy(buf[0..s.len], s[0..s.len]);
    buf[s.len] = 0;
    return buf[0..s.len :0];
}

/// 打开 .part：create 语义（O_TRUNC，从头）或 append 语义（续传）。
fn openPart(path: []const u8, truncate: bool) !File {
    const fd = if (truncate) openO_WRONLY_CTRUNC(path) else openO_WRONLY_APPEND(path);
    if (fd < 0) return error.OpenFailed;
    return .{ .fd = fd };
}

/// 顺序读 path 整文件算 sha256（返回 64 位 hex；文件不存在/空 → null）。
/// 供 CLI 侧校验"已落盘但可能损坏"的文件。
pub fn sha256File(path: []const u8) ?[64]u8 {
    var sha = std.crypto.hash.sha2.Sha256.init(.{});
    const n = hashFile(path, &sha) catch return null;
    if (n == 0) return null;
    const digest = sha.finalResult();
    var hex: [64]u8 = undefined;
    _ = std.fmt.bufPrint(&hex, "{x}", .{digest}) catch return null; // 32 字节 → 恰好 64 hex 位
    return hex;
}

/// 顺序读 path 整文件喂给 sha（返回字节数；文件不存在 → 0）。
/// 用于 206 续传时给已有 .part 前缀累加哈希。
fn hashFile(path: []const u8, sha: *std.crypto.hash.sha2.Sha256) !usize {
    const fd = openO_RDONLY(path);
    if (fd < 0) return 0;
    defer _ = std.os.linux.close(fd);
    var buf: [64 * 1024]u8 = undefined;
    var total: usize = 0;
    while (true) {
        const n = std.os.linux.read(fd, &buf, buf.len);
        if (std.os.linux.errno(n) != .SUCCESS) return error.ReadFailed;
        if (n == 0) break;
        sha.update(buf[0..n]);
        total += n;
    }
    return total;
}

const File = struct {
    fd: i32,
    fn writeAll(self: File, data: []const u8) !void {
        var off: usize = 0;
        while (off < data.len) {
            const n = std.os.linux.write(self.fd, data.ptr + off, data.len - off);
            if (std.os.linux.errno(n) != .SUCCESS) return error.WriteFailed;
            off += n;
        }
    }
    fn close(self: File) void {
        _ = std.os.linux.close(self.fd);
    }
};

fn renameFile(from: []const u8, to: []const u8) !void {
    // 两个独立栈缓冲（zstr 复用同一栈帧会互相覆盖路径）。
    var fb: [std.fs.max_path_bytes + 1]u8 = undefined;
    var tb: [std.fs.max_path_bytes + 1]u8 = undefined;
    const fz = zstrBuf(from, &fb) orelse return error.NameTooLong;
    const tz = zstrBuf(to, &tb) orelse return error.NameTooLong;
    const rc = std.os.linux.renameat(std.os.linux.AT.FDCWD, fz, std.os.linux.AT.FDCWD, tz);
    if (std.os.linux.errno(rc) != .SUCCESS) return error.RenameFailed;
}

fn deleteFile(path: []const u8) !void {
    var buf: [std.fs.max_path_bytes + 1]u8 = undefined;
    const z = zstrBuf(path, &buf) orelse return error.NameTooLong;
    const rc = std.os.linux.unlinkat(std.os.linux.AT.FDCWD, z, 0);
    if (std.os.linux.errno(rc) != .SUCCESS and std.os.linux.errno(rc) != .NOENT) return error.DeleteFailed;
}

// ============================================================
// 行缓冲 reader（镜像 houtou.zig，去掉 chunked/keep-alive，仅 GET 流读）
// ============================================================

const Reader = struct {
    stream: net.Stream,
    io: Io,
    buf: []u8,
    start: usize = 0,
    end: usize = 0,
    eof: bool = false,
    timeout: Io.Timeout,
    interrupt: ?*const std.atomic.Value(bool),
    line: std.ArrayList(u8),

    pub fn init(stream: net.Stream, io: Io, buf: []u8, timeout: Io.Timeout, interrupt: ?*const std.atomic.Value(bool)) Reader {
        return .{ .stream = stream, .io = io, .buf = buf, .timeout = timeout, .interrupt = interrupt, .line = .empty };
    }
    fn readSome(self: *Reader) !usize {
        if (self.interrupt) |i| if (i.load(.seq_cst)) return error.Interrupted;
        const msg = try self.stream.socket.receiveTimeout(self.io, self.buf, self.timeout);
        const n = msg.data.len;
        if (n == 0) {
            self.eof = true;
            return 0;
        }
        self.start = 0;
        self.end = n;
        return n;
    }
    fn nextLine(self: *Reader, a: std.mem.Allocator) !?[]const u8 {
        self.line.clearRetainingCapacity();
        while (true) {
            if (self.start < self.end) {
                if (std.mem.indexOfScalar(u8, self.buf[self.start..self.end], '\n')) |rel| {
                    try self.line.appendSlice(a, self.buf[self.start .. self.start + rel]);
                    self.start += rel + 1;
                    return self.line.items;
                }
                try self.line.appendSlice(a, self.buf[self.start..self.end]);
                self.start = self.end;
            }
            if (self.eof) return if (self.line.items.len == 0) null else self.line.items;
            if (self.end == self.buf.len) return error.LineTooLong;
            if (try self.readSome() == 0) self.eof = true;
        }
    }
    fn readRaw(self: *Reader, out: []u8) !usize {
        if (self.start < self.end) {
            const n = @min(out.len, self.end - self.start);
            @memcpy(out[0..n], self.buf[self.start .. self.start + n]);
            self.start += n;
            return n;
        }
        if (self.eof) return 0;
        const n = try self.readSome();
        if (n == 0) return 0;
        const c = @min(out.len, n);
        @memcpy(out[0..c], self.buf[0..c]);
        self.start = c;
        return c;
    }
};

// ============================================================
// 单测（纯逻辑；IO 走 e2e）
// ============================================================

const testing = std.testing;

test "parseUrl：host:port/path" {
    const u = try parseUrl("http://127.0.0.1:18999/models/qwen3-4b.gguf");
    try testing.expectEqualStrings("127.0.0.1", u.host);
    try testing.expectEqual(@as(u16, 18999), u.port);
    try testing.expectEqualStrings("/models/qwen3-4b.gguf", u.path);
}

test "parseUrl：无端口 → 80" {
    const u = try parseUrl("http://mirror.local/a/b.gguf");
    try testing.expectEqualStrings("mirror.local", u.host);
    try testing.expectEqual(@as(u16, 80), u.port);
    try testing.expectEqualStrings("/a/b.gguf", u.path);
}

test "parseUrl：非 http → UnsupportedScheme" {
    try testing.expectError(error.UnsupportedScheme, parseUrl("https://x.com/a"));
    try testing.expectError(error.UnsupportedScheme, parseUrl("ftp://x.com/a"));
}

test "rangeHeader：0 → null；N → bytes=N-" {
    var b: [64]u8 = undefined;
    try testing.expect(rangeHeader(&b, 0) == null);
    try testing.expectEqualStrings("Range: bytes=123-\r\n", rangeHeader(&b, 123).?);
}

test "nextAction：206/200/416/其余" {
    try testing.expectEqual(Action.append, nextAction(206, 100));
    try testing.expectEqual(Action.restart, nextAction(206, 0));
    try testing.expectEqual(Action.restart, nextAction(200, 50));
    try testing.expectEqual(Action.reset, nextAction(416, 100));
    try testing.expectEqual(Action.fail, nextAction(500, 0));
    try testing.expectEqual(Action.fail, nextAction(404, 0));
}

test "sha256Matches：大小写不敏感 + 长度" {
    try testing.expect(sha256Matches("deadbeef", "deadbeef"));
    try testing.expect(sha256Matches("DEADBEEF", "deadbeef"));
    try testing.expect(!sha256Matches("deadbeef", "deadbee0"));
    try testing.expect(!sha256Matches("deadbeef", "deadbeef00"));
}
