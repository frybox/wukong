// wukong 客户端——client-first 拉起/连接/命令（架构设计 §13.2/13.3）
//
// 流程：探测 → 仲裁锁（flock）→ 竞争窗口复测 → spawn(--internal-daemon)
// → 轮询连接 → 握手 → 命令。退出码：0 成功 / 1 无法触达 daemon /
// 2 协议错误 / 3 内部错误。SIGPIPE 忽略与 daemon 同规约。

const std = @import("std");
const Io = std.Io;
const posix = std.posix;
const builtin = @import("builtin");
const ipc = @import("ipc.zig");
const instance_proto = @import("instance_proto.zig");
const platform = @import("platform.zig");
const net = Io.net;

pub const Command = union(enum) {
    info,
    kill_server,
    task_spawn: struct { name: []const u8, cmd: ?[]const u8 },
    task_list,
    task_events: struct { task_id: u64, since: u64 },
    task_kill: u64, // task_id
};

const spawn_wait_ms: u64 = 5_000; // 拉起后等 daemon 就绪的上限
const poll_interval_ms: u64 = 50; // 轮询连接间隔

pub fn run(root: *const std.process.Init, cmd: Command) u8 {
    const io = root.io;
    const gpa = root.gpa;

    if (builtin.os.tag != .windows) {
        // SIGPIPE 忽略：daemon 提前关读端时写帧不得致死（与 haomao 同规约）
        const ign: posix.Sigaction = .{
            .handler = .{ .handler = posix.SIG.IGN },
            .mask = posix.sigemptyset(),
            .flags = 0,
        };
        posix.sigaction(posix.SIG.PIPE, &ign, null);
    }

    const paths = platform.computePaths(gpa, root.environ_map) catch {
        std.debug.print("wukong: cannot compute runtime paths\n", .{});
        return 3;
    };
    defer paths.deinit(gpa);

    const stream = ensureDaemon(io, gpa, paths) orelse {
        std.debug.print("wukong: cannot reach daemon at {s}\n", .{paths.socket});
        return 1;
    };
    defer stream.close(io);

    const rbuf = gpa.alloc(u8, ipc.max_line_bytes + 1) catch return 3;
    defer gpa.free(rbuf);
    var wbuf: [1024]u8 = undefined;
    var fr: net.Stream.Reader = .init(stream, io, rbuf);
    var fw: net.Stream.Writer = .init(stream, io, &wbuf);

    // 单一持久 stdout Writer：逐条新建会以 pos=0 覆写（stdout 重定向为
    // 文件时先写后写的顺序被破坏，见 Io/File/Writer.zig 位置模式）。
    var out_buf: [1024]u8 = undefined;
    var out: Io.File.Writer = .init(.stdout(), io, &out_buf);

    // 握手：首帧必须 hello，版本必须一致
    switch (hello(&fr, &fw, gpa, &out)) {
        .ok => {},
        .daemon_gone => return 1,
        .protocol => return 2,
        .internal => return 3,
    }

    return dispatch(cmd, &fr, &fw, gpa, &out);
}

const StepResult = enum { ok, daemon_gone, protocol, internal };

fn hello(fr: *net.Stream.Reader, fw: *net.Stream.Writer, gpa: std.mem.Allocator, out: *Io.File.Writer) StepResult {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    const line = ipc.requestLine(a, .{ .hello = .{ .protocol_version = ipc.protocol_version } }) catch
        return .internal;
    if (!sendLine(fw, line)) return .daemon_gone;

    const resp = readResp(fr, a) orelse return .daemon_gone;
    switch (resp) {
        .hello_ok => |h| {
            if (h.protocol_version != ipc.protocol_version) {
                printOut(out, "wukong: protocol version mismatch (server={d}, client={d})\n", .{
                    h.protocol_version,
                    ipc.protocol_version,
                });
                return .protocol;
            }
            return .ok;
        },
        .@"error" => |e| {
            printOut(out, "wukong: handshake rejected: {s}: {s}\n", .{ e.code, e.message });
            return .protocol;
        },
        else => return .protocol, // 非 hello_ok
    }
}

fn dispatch(cmd: Command, fr: *net.Stream.Reader, fw: *net.Stream.Writer, gpa: std.mem.Allocator, out: *Io.File.Writer) u8 {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    const req: ipc.Request = switch (cmd) {
        .info => .{ .info = .{ .id = 1 } },
        .kill_server => .{ .kill_server = .{ .id = 1 } },
        .task_spawn => |t| .{ .task_spawn = .{ .id = 1, .name = t.name, .cmd = t.cmd } },
        .task_list => .{ .task_list = .{ .id = 1 } },
        .task_events => |t| .{ .task_events = .{ .id = 1, .task_id = t.task_id, .since = t.since } },
        .task_kill => |task_id| .{ .task_kill = .{ .id = 1, .task_id = task_id } },
    };
    const line = ipc.requestLine(a, req) catch return 3;
    if (!sendLine(fw, line)) return 1;

    const resp = readResp(fr, a) orelse return 1;
    switch (resp) {
        .info_ok => |r| {
            printOut(out, "pid={d}\n", .{r.pid});
            printOut(out, "socket={s}\n", .{r.socket});
            printOut(out, "server_version={s}\n", .{r.server_version});
            printOut(out, "protocol_version={d}\n", .{r.protocol_version});
            return 0;
        },
        .shutdown_ack => |k| {
            printOut(out, "shutdown_ack id={d}\n", .{k.id});
            return 0;
        },
        .task_spawned => |r| {
            printOut(out, "task_spawned id={d}\n", .{r.task_id});
            return 0;
        },
        .task_list_ok => |r| {
            // 列名简单对齐：task_id/name/state/pid/events/exited/drained
            for (r.tasks) |t| {
                printOut(out, "{d}\t{s}\t{s}\tpid={d}\tevents={d}\texited={s}\tdrained={s}\n", .{
                    t.task_id,
                    t.name,
                    t.state,
                    t.pid,
                    t.events,
                    if (t.exited) "y" else "n",
                    if (t.drained) "y" else "n",
                });
            }
            return 0;
        },
        .task_events_ok => |r| {
            // 事件用 instance_proto.eventDisplay 渲染（跨协议展示层的单一来源）
            for (r.events) |ev| {
                const display = instance_proto.eventDisplay(a, ev.event);
                printOut(out, "#{d} {s}\n", .{ ev.seq, display });
            }
            return 0;
        },
        .task_killed => |r| {
            printOut(out, "task_killed id={d}\n", .{r.task_id});
            return 0;
        },
        .@"error" => |e| {
            printOut(out, "wukong: server error: {s}: {s}\n", .{ e.code, e.message });
            return 2;
        },
        else => {
            printOut(out, "wukong: unexpected response\n", .{});
            return 2;
        },
    }
}

/// 读一行并解析为 Response。读失败/EOF/解析失败 → null（daemon 不可达）。
/// 返回的字符串切片指向调用方 allocator——调用方须保持其存活到用毕。
fn readResp(fr: *net.Stream.Reader, a: std.mem.Allocator) ?ipc.Response {
    const line = fr.interface.takeDelimiter('\n') catch return null;
    const l = line orelse return null;
    return ipc.parseResponse(a, l) catch null;
}

fn sendLine(fw: *net.Stream.Writer, line: []const u8) bool {
    fw.interface.writeAll(line) catch return false;
    fw.interface.writeAll("\n") catch return false;
    fw.interface.flush() catch return false;
    return true;
}

/// 客户端 stdout 输出（复用 run() 里创建的单一持久 Writer，见其注释）。
fn printOut(out: *Io.File.Writer, comptime fmt: []const u8, args: anytype) void {
    out.interface.print(fmt, args) catch {};
    out.interface.flush() catch {};
}

// ============================================================
// 拉起（client-first，§13.2）
// ============================================================

fn ensureDaemon(io: Io, gpa: std.mem.Allocator, paths: platform.Paths) ?net.Stream {
    // 1. 直接探测：daemon 已在跑
    if (connectOnce(io, paths.socket)) |s| return s;

    // 2. 仲裁锁：O_CREAT|O_RDWR|O_CLOEXEC 0600（fd 关闭即释放，防残留）
    const lock_fd = platform.openLock(paths.lock) catch return null;
    defer platform.closeFd(lock_fd);

    if (platform.flockExclusiveNb(lock_fd)) {
        // 3. 拿到锁：复测一次，封住"我方探测与对方 spawn 完成"之间的窗口
        if (connectOnce(io, paths.socket)) |s| return s;
        // 4. 确实无 daemon → 拉起
        const exe = platform.selfExePath(gpa) catch return null;
        defer gpa.free(exe);
        if (spawnDaemon(io, exe)) {
            // 5. 等 daemon 就绪
            return pollConnect(io, paths.socket, spawn_wait_ms, poll_interval_ms);
        } else |_| {
            return null;
        }
    } else |_| {
        // 锁忙：另一客户端正在拉起 → 等 daemon 出现
        return pollConnect(io, paths.socket, spawn_wait_ms, poll_interval_ms);
    }
}

fn spawnDaemon(io: Io, exe: []const u8) !void {
    const argv = [_][]const u8{ exe, "--internal-daemon" };
    const child = try std.process.spawn(io, .{
        .argv = &argv,
        .stdin = .ignore,
        .stdout = .ignore,
        .stderr = .ignore,
    });
    _ = child; // 不 wait：daemon 在客户端退出后被 init 收养（reparent）
}

fn connectOnce(io: Io, socket_path: []const u8) ?net.Stream {
    return platform.connectUnix(io, socket_path);
}

fn pollConnect(io: Io, socket_path: []const u8, timeout_ms: u64, interval_ms: u64) ?net.Stream {
    const start = Io.Timestamp.now(io, .awake);
    while (true) {
        if (connectOnce(io, socket_path)) |s| return s;
        if (msSince(start, Io.Timestamp.now(io, .awake)) >= timeout_ms) return null;
        Io.sleep(io, .fromMilliseconds(@intCast(interval_ms)), .awake) catch {};
    }
}

fn msSince(from: Io.Timestamp, to: Io.Timestamp) u64 {
    return @intCast(@max(0, from.durationTo(to).toMilliseconds()));
}
