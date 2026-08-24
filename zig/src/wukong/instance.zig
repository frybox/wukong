// wukong agent 实例进程（`--internal-instance`，架构设计 §13.4）
//
// 由 daemon 拉起：socketpair 子端随 fork+exec 以非 CLOEXEC fd 继承，
// `--uplink-fd=N` 指定 fd 号。实例在自身进程内跑 agent loop 骨架——
// M2.5 ② 为合成事件序列（thinking/tool_call/output），验证任务对象与
// job 三态；真实 agent loop（思考步/本地脑/工具编排）后续替换本骨架。
// 事件经上行 socketpair 流回 daemon（instance_proto 行帧）。
// 孤儿纪律：本骨架自终止（写失败即退）；读侧 EOF 反应随真实 agent loop。

const std = @import("std");
const Io = std.Io;
const posix = std.posix;
const builtin = @import("builtin");
const ipc = @import("instance_proto.zig");
const platform = @import("platform.zig");
const net = Io.net;

const event_interval_ms = 200; // 事件间睡眠：让 daemon 侧 running 态可观测

pub fn run(root: *const std.process.Init) u8 {
    const io = root.io;
    const gpa = root.gpa;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    const uplink_fd = parseUplinkFd(root.minimal.args, a) orelse return 2;
    _ = parseTaskId(root.minimal.args, a); // 仅日志占位，M2.5 ② 未用

    if (builtin.os.tag != .windows) {
        const ign: posix.Sigaction = .{
            .handler = .{ .handler = posix.SIG.IGN },
            .mask = posix.sigemptyset(),
            .flags = 0,
        };
        posix.sigaction(posix.SIG.PIPE, &ign, null);
    }

    const stream = net.Stream{ .socket = .{ .handle = uplink_fd, .address = .{ .ip4 = .loopback(0) } } };
    defer stream.close(io);

    var wbuf: [4096]u8 = undefined;
    var fw: net.Stream.Writer = .init(stream, io, &wbuf);

    // 合成 agent loop：ready → 思考/工具/输出 → exit
    if (!sendEvent(&fw, a, .{ .instance_ready = .{ .pid = @intCast(platform.pid()) } })) return 1;
    sleep(io);
    if (!sendEvent(&fw, a, .{ .thinking = .{ .text = "理解用户意图" } })) return 1;
    sleep(io);
    if (!sendEvent(&fw, a, .{ .tool_call = .{ .name = "run_shell", .arguments = "{\"cmd\":\"echo hi\"}" } })) return 1;
    sleep(io);
    if (!sendEvent(&fw, a, .{ .output = .{ .text = "hi" } })) return 1;
    sleep(io);
    if (!sendEvent(&fw, a, .{ .thinking = .{ .text = "任务完成，汇总" } })) return 1;
    _ = sendEvent(&fw, a, .{ .instance_exit = .{ .code = 0 } });
    return 0;
}

/// 发送一行事件帧；写失败（daemon 已死等）→ false。
fn sendEvent(fw: *net.Stream.Writer, a: std.mem.Allocator, ev: ipc.Event) bool {
    const line = ipc.eventLine(a, ev) catch return false;
    fw.interface.writeAll(line) catch return false;
    fw.interface.writeAll("\n") catch return false;
    fw.interface.flush() catch return false;
    return true;
}

fn sleep(io: Io) void {
    Io.sleep(io, .fromMilliseconds(event_interval_ms), .awake) catch {};
}

/// 解析 `--uplink-fd=N`；缺省/非法 → null。
fn parseUplinkFd(args: std.process.Args, a: std.mem.Allocator) ?i32 {
    var it = args.iterate();
    _ = it.next(); // argv[0]
    while (it.next()) |arg| {
        const prefix = "--uplink-fd=";
        if (std.mem.startsWith(u8, arg, prefix)) {
            return std.fmt.parseInt(i32, arg[prefix.len..], 10) catch null;
        }
    }
    _ = a;
    return null;
}

/// 解析 `--task-id=M`（M2.5 ② 仅日志占位，返回原样）。
fn parseTaskId(args: std.process.Args, a: std.mem.Allocator) ?u64 {
    var it = args.iterate();
    _ = it.next(); // argv[0]
    while (it.next()) |arg| {
        const prefix = "--task-id=";
        if (std.mem.startsWith(u8, arg, prefix)) {
            return std.fmt.parseInt(u64, arg[prefix.len..], 10) catch null;
        }
    }
    _ = a;
    return null;
}

test {
    _ = @import("instance_proto.zig");
}
