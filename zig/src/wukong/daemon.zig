// wukong 守护进程——生命周期与 IPC 连接处理（架构设计 §13.2/13.3）
//
// 拓扑：main 线程 = supervisor（启动看门狗 + exit-empty + kill_server 退出）；
// accept 线程阻塞 accept，每连接派生独立 handler 线程（detached）。
// 退出只经 std.process.exit：run 永不返回，run 栈帧中的 State/Server 常驻。
// 关键决策（M2.5 ①）：re-exec 而非 socketpair+double-fork（§13.8 刻意差异，
// 因 Zig 0.16 Threaded Io 引擎先于 main 构造，fork-after-threads 不安全）。

const std = @import("std");
const Io = std.Io;
const posix = std.posix;
const builtin = @import("builtin");
const ipc = @import("ipc.zig");
const platform = @import("platform.zig");
const net = Io.net;

pub const startup_timeout_ms: u64 = 15_000; // 首连看门狗（无任何会话则退）
pub const exit_empty_grace_ms: u64 = 2_000; // exit-empty 空窗宽限（§13.2）
pub const poll_interval_ms: u64 = 100; // supervisor 轮询周期
pub const listen_backlog: u31 = 128; // 内核未 accept 队列上限

const State = struct {
    io: Io,
    gpa: std.mem.Allocator,
    log: *Log,
    paths: platform.Paths,
    /// 已握手（live）连接数：exit-empty 的依据。
    active: std.atomic.Value(u32) = .init(0),
    /// 是否曾有客户端完成握手：启动看门狗与 exit-empty 的分界。
    ever_connected: std.atomic.Value(bool) = .init(false),
    /// kill_server 置位：supervisor 立即退出。
    shutdown: std.atomic.Value(bool) = .init(false),
};

pub fn run(root: *const std.process.Init) u8 {
    const io = root.io;
    const gpa = root.gpa;
    const arena = root.arena.allocator();

    if (builtin.os.tag != .windows) {
        // SIGPIPE 忽略：对端读端关闭后写帧不得致死（与 haomao 同规约）
        const ign: posix.Sigaction = .{
            .handler = .{ .handler = posix.SIG.IGN },
            .mask = posix.sigemptyset(),
            .flags = 0,
        };
        posix.sigaction(posix.SIG.PIPE, &ign, null);
    }
    // 新会话（脱离控制终端）。尽力而为：非 Linux 桩返回 NotSupported。
    platform.detachSession() catch {};

    const paths = platform.computePaths(arena, root.environ_map) catch {
        std.debug.print("wukong: cannot compute runtime paths\n", .{});
        return 3;
    };
    platform.ensureRuntimeDir(paths.dir) catch |e| {
        std.debug.print("wukong: cannot create runtime dir {s}: {s}\n", .{ paths.dir, @errorName(e) });
        return 3;
    };

    const log_path = std.fs.path.join(arena, &.{ paths.dir, "wukong.log" }) catch return 3;
    var log: Log = .{ .gpa = gpa, .io = io, .path = log_path };
    log.log("daemon start pid={d} socket={s}", .{ platform.pid(), paths.socket });

    // 陈旧 socket 清理：bind 前尽力而为的 unlink（陈旧=上次异常退出残留）
    platform.unlinkPath(paths.socket);

    const ua = net.UnixAddress.init(paths.socket) catch {
        log.log("socket path too long", .{});
        return 3;
    };
    var server = ua.listen(io, .{ .kernel_backlog = listen_backlog }) catch |e| {
        log.log("listen {s} failed: {s}", .{ paths.socket, @errorName(e) });
        return 3;
    };

    var state: State = .{ .io = io, .gpa = gpa, .log = &log, .paths = paths };
    log.log("daemon ready pid={d}", .{platform.pid()});

    const acc_th = std.Thread.spawn(.{}, acceptLoop, .{ &state, &server }) catch {
        log.log("accept thread spawn failed", .{});
        server.deinit(io);
        return 3;
    };
    acc_th.detach();

    supervise(io, &state); // 永不返回；std.process.exit 收尾
}

/// supervisor：100ms 轮询三退出条件（§13.2）：
/// (a) shutdown 置位（kill_server）；(b) 15s 内无任何会话（启动看门狗）；
/// (c) 曾有会话后 active==0 持续空窗宽限（exit-empty）。
fn supervise(io: Io, s: *State) noreturn {
    const started = Io.Timestamp.now(io, .awake);
    var last_empty: ?Io.Timestamp = null;

    while (true) {
        if (s.shutdown.load(.acquire)) {
            s.log.log("exit: kill_server", .{});
            std.process.exit(0);
        }
        const now = Io.Timestamp.now(io, .awake);
        if (s.ever_connected.load(.acquire)) {
            if (s.active.load(.acquire) == 0) {
                const base = last_empty orelse now;
                last_empty = base;
                if (msSince(base, now) >= exit_empty_grace_ms) {
                    s.log.log("exit: exit-empty after {d}ms", .{exit_empty_grace_ms});
                    std.process.exit(0);
                }
            } else {
                last_empty = null;
            }
        } else {
            if (msSince(started, now) >= startup_timeout_ms) {
                s.log.log("exit: no client within {d}ms", .{startup_timeout_ms});
                std.process.exit(0);
            }
        }
        Io.sleep(io, .fromMilliseconds(poll_interval_ms), .awake) catch {};
    }
}

/// accept 线程：阻塞 accept，每连接派生 handler 线程（detached）。
/// accept 错误多为瞬时（EMFILE 等）：短睡后继续，不退出。
fn acceptLoop(s: *State, server: *net.Server) void {
    while (true) {
        const stream = server.accept(s.io) catch {
            Io.sleep(s.io, .fromMilliseconds(poll_interval_ms), .awake) catch {};
            continue;
        };
        const th = std.Thread.spawn(.{}, handleConn, .{ s, stream }) catch {
            stream.close(s.io);
            s.log.log("handler thread spawn failed", .{});
            continue;
        };
        th.detach();
    }
}

/// 连接 handler：读首帧（先读后鉴权，见下）→ SO_PEERCRED 同 uid 鉴权（§13.3）
/// → 首帧必须是 hello → 后续帧循环（info/kill_server）。
/// 先读后鉴权：拒绝也走"读首帧→回 error 帧→关连接"，客户端写 hello 不因
/// 对端已关闭而 EPIPE，能收到明确的 permission_denied（旧路径在客户端写
/// hello 时已 EPIPE，见 M2.5 ① 鉴权验证）。active 在握手成功时 +1。
fn handleConn(s: *State, stream: net.Stream) void {
    defer stream.close(s.io);
    // 握手成功才计入 active；连接结束（含 kill_server 路径）必须递减，
    // 否则 exit-empty 永远不触发（supervisor 见 active>0 持续运行）。
    var handshaked = false;
    defer if (handshaked) {
        _ = s.active.fetchSub(1, .acq_rel);
    };

    const rbuf = s.gpa.alloc(u8, ipc.max_line_bytes + 1) catch {
        s.log.log("read buffer alloc failed", .{});
        return;
    };
    defer s.gpa.free(rbuf);
    var wbuf: [8192]u8 = undefined;
    var fr: net.Stream.Reader = .init(stream, s.io, rbuf);
    var fw: net.Stream.Writer = .init(stream, s.io, &wbuf);

    const first_line = readFrame(&fr, &fw, s.gpa) orelse return;
    if (first_line.len == 0) return; // 空首帧：直接关

    // 鉴权：对端 uid 必须与本进程同 uid。失败 → error 帧 + 关连接。
    const uid = platform.peerUid(stream.socket.handle) catch {
        s.log.log("peer_cred failed", .{});
        return;
    };
    if (uid != platform.euid()) {
        sendErr(&fw, s.gpa, null, "permission_denied", "peer uid mismatch");
        s.log.log("auth rejected: peer uid={d} euid={d}", .{ uid, platform.euid() });
        return;
    }

    // 首帧必须是 hello 且协议版本一致；失败一律连接级关闭。
    {
        var arena: std.heap.ArenaAllocator = .init(s.gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const req = ipc.parseRequest(a, first_line) catch |e| switch (e) {
            error.OutOfMemory => {
                s.log.log("parse OOM", .{});
                return;
            },
            error.ParseError => {
                sendErr(&fw, a, null, "parse_error", "invalid JSON or non-object frame");
                return;
            },
            error.UnknownMethod => {
                sendErr(&fw, a, null, "unknown_method", "first frame must be hello");
                return;
            },
            error.InvalidParams => {
                sendErr(&fw, a, null, "invalid_params", "malformed request fields");
                return;
            },
            error.UnsupportedFeature => {
                sendErr(&fw, a, null, "unsupported_feature", "reserved field is set");
                return;
            },
        };
        switch (req) {
            .hello => |h| {
                if (h.protocol_version != ipc.protocol_version) {
                    sendErr(&fw, a, null, "version_mismatch", "unsupported protocol_version");
                    return; // 版本不符：连接级
                }
                s.ever_connected.store(true, .release);
                handshaked = true;
                _ = s.active.fetchAdd(1, .acq_rel);
                const resp = ipc.responseLine(a, .{ .hello_ok = .{
                    .protocol_version = ipc.protocol_version,
                    .server_version = ipc.server_version,
                } }) catch {
                    s.log.log("hello_ok serialize failed", .{});
                    return;
                };
                sendLine(&fw, resp);
            },
            else => {
                sendErr(&fw, a, null, "out_of_order", "hello must be the first frame");
                return;
            },
        }
    }

    // 后续帧：仅 info / kill_server；hello 重发 → out_of_order。
    // 错误语义同 M1：ParseError 连接级，UnknownMethod/InvalidParams/
    // UnsupportedFeature 行级（continue）。
    while (true) {
        const line = readFrame(&fr, &fw, s.gpa) orelse return;
        if (line.len == 0) continue; // 空行忽略

        var arena: std.heap.ArenaAllocator = .init(s.gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const req = ipc.parseRequest(a, line) catch |e| switch (e) {
            error.OutOfMemory => {
                s.log.log("parse OOM", .{});
                return;
            },
            error.ParseError => {
                sendErr(&fw, a, null, "parse_error", "invalid JSON or non-object frame");
                return; // 连接级：关闭
            },
            error.UnknownMethod => {
                sendErr(&fw, a, null, "unknown_method", "unknown request type");
                continue;
            },
            error.InvalidParams => {
                sendErr(&fw, a, null, "invalid_params", "malformed request fields");
                continue;
            },
            error.UnsupportedFeature => {
                sendErr(&fw, a, null, "unsupported_feature", "reserved field is set");
                continue;
            },
        };
        switch (req) {
            .hello => {
                sendErr(&fw, a, null, "out_of_order", "already handshaked");
                continue;
            },
            .info => |i| {
                const resp = ipc.responseLine(a, .{ .info_ok = .{
                    .id = i.id,
                    .pid = platform.pid(),
                    .socket = s.paths.socket,
                    .protocol_version = ipc.protocol_version,
                    .server_version = ipc.server_version,
                } }) catch {
                    s.log.log("info_ok serialize failed", .{});
                    return;
                };
                sendLine(&fw, resp);
            },
            .kill_server => |k| {
                const resp = ipc.responseLine(a, .{ .shutdown_ack = .{ .id = k.id } }) catch {
                    s.log.log("shutdown_ack serialize failed", .{});
                    return;
                };
                sendLine(&fw, resp);
                s.shutdown.store(true, .release); // supervisor 收到即退出
                return; // 关连接
            },
        }
    }
}

/// 读一行帧；EOF/读错/超长 → 关闭路径（超长发 parse_error 后返回 null）。
fn readFrame(fr: *net.Stream.Reader, fw: *net.Stream.Writer, a: std.mem.Allocator) ?[]const u8 {
    return fr.interface.takeDelimiter('\n') catch |e| switch (e) {
        error.StreamTooLong => {
            sendErr(fw, a, null, "parse_error", "line exceeds 1 MiB");
            return null;
        },
        error.ReadFailed => return null,
    } orelse return null;
}

fn sendLine(fw: *net.Stream.Writer, line: []const u8) void {
    fw.interface.writeAll(line) catch return;
    fw.interface.writeAll("\n") catch return;
    fw.interface.flush() catch return;
}

fn sendErr(fw: *net.Stream.Writer, a: std.mem.Allocator, id: ?u64, code: []const u8, message: []const u8) void {
    const line = ipc.responseLine(a, .{ .@"error" = .{ .id = id, .code = code, .message = message } }) catch return;
    sendLine(fw, line);
}

fn msSince(from: Io.Timestamp, to: Io.Timestamp) u64 {
    return @intCast(@max(0, from.durationTo(to).toMilliseconds()));
}

// ============================================================
// 日志（<dir>/wukong.log，原始 openat+write，互斥保护，惰性开 fd）
// ============================================================

const Log = struct {
    gpa: std.mem.Allocator,
    io: Io,
    path: []const u8,
    mutex: Io.Mutex = .init,
    fd: i32 = -1,

    fn log(self: *Log, comptime fmt: []const u8, args: anytype) void {
        const line = std.fmt.allocPrint(self.gpa, fmt, args) catch return;
        defer self.gpa.free(line);
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        const fd = self.openLocked() catch return;
        platform.writeAll(fd, line);
        platform.writeAll(fd, "\n");
    }

    fn openLocked(self: *Log) !i32 {
        if (self.fd >= 0) return self.fd;
        const fd = try platform.openAppend(self.path);
        self.fd = fd;
        return fd;
    }
};

test {
    _ = @import("ipc.zig");
}
