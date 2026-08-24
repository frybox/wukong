// wukong agent 实例进程（`--internal-instance`，架构设计 §13.4）
//
// 由 daemon 拉起：socketpair 子端随 fork+exec 以非 CLOEXEC fd 继承，
// `--uplink-fd=N` 指定 fd 号。实例在自身进程内跑 agent loop 骨架——
// M2.5 ② 为合成事件序列，M2.5 ③ 起工具步真实执行：定位兄弟二进制
// haomao，经 JSONL 驱动 run_shell（bash -lc <cmd>；--cmd 缺省 "echo hi"），
// 输出/退出码流回事件流（instance_exit 携带工具退出码）。真实 agent loop
// （思考步/本地脑/工具编排）后续替换本骨架。
// 事件经上行 socketpair 流回 daemon（instance_proto 行帧）。
// 孤儿纪律：本骨架自终止（写失败即退；工具失败也发 instance_exit 再退）；
// haomao 孤儿由驱动层 defer 兜底（关 stdin → driver_gone 击杀整树）。
// M2.5 ④：SIGTERM 由 handler 置中断标志，工具执行期驱动层向 haomao 发
// signal(TERM, tree) 精确转发并排干收尾（优雅击杀而非死亡级联）。
// M2.5 ⑤：Linux 启动即设 PDEATHSIG=SIGTERM——daemon（父进程）死亡（含
// SIGKILL/崩溃）时内核补发 SIGTERM，走同一中断路径优雅收尾（加速兜底）。

const std = @import("std");
const Io = std.Io;
const posix = std.posix;
const builtin = @import("builtin");
const ipc = @import("instance_proto.zig");
const platform = @import("platform.zig");
const haomao_driver = @import("haomao_driver.zig");
const net = Io.net;

const event_interval_ms = 200; // 事件间睡眠：让 daemon 侧 running 态可观测
const default_cmd = "echo hi"; // --cmd 缺省时的示例命令（M2.5 ③ 默认）
const SO = std.json.Stringify.Options{ .emit_null_optional_fields = false };

/// SIGTERM 中断标志：handler 置位（信号安全：原子 store），主流程/驱动层读取。
/// daemon `task kill` 发 SIGTERM → 置位 → 工具执行期优雅击杀、否则早退。
var g_interrupt = std.atomic.Value(bool).init(false);

/// SIGTERM handler：仅置中断标志（async-signal-safe 子集；不碰 IO/分配）。
fn onSigterm(sig: posix.SIG) callconv(.c) void {
    _ = sig;
    g_interrupt.store(true, .seq_cst);
}

pub fn run(root: *const std.process.Init) u8 {
    const io = root.io;
    const gpa = root.gpa;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    const uplink_fd = parseUplinkFd(root.minimal.args, a) orelse return 2;
    _ = parseTaskId(root.minimal.args, a); // 仅日志占位，M2.5 ② 未用
    const cmd = parseCmd(root.minimal.args, a) orelse default_cmd;

    if (builtin.os.tag != .windows) {
        const ign: posix.Sigaction = .{
            .handler = .{ .handler = posix.SIG.IGN },
            .mask = posix.sigemptyset(),
            .flags = 0,
        };
        posix.sigaction(posix.SIG.PIPE, &ign, null);
        // SIGTERM（daemon task kill / destroy-all / PDEATHSIG 的下发信号）：
        // 置中断标志，不终止进程——优雅收尾由主流程/驱动层负责（M2.5 ④）。
        const term: posix.Sigaction = .{
            .handler = .{ .handler = onSigterm },
            .mask = posix.sigemptyset(),
            .flags = 0,
        };
        posix.sigaction(posix.SIG.TERM, &term, null);
        // Linux PDEATHSIG（M2.5 ⑤）：daemon 死亡 → 内核向本进程发 SIGTERM。
        // 封死 fork→prctl 竞态：prctl 后父进程 pid 已变 → 信号不会补发，手动置中断。
        if (builtin.os.tag == .linux) {
            const parent_pid = platform.ppid();
            platform.setPdeathsig(posix.SIG.TERM) catch {};
            if (platform.ppid() != parent_pid) g_interrupt.store(true, .seq_cst);
        }
    }

    const stream = net.Stream{ .socket = .{ .handle = uplink_fd, .address = .{ .ip4 = .loopback(0) } } };
    defer stream.close(io);

    var wbuf: [4096]u8 = undefined;
    var fw: net.Stream.Writer = .init(stream, io, &wbuf);

    // agent loop 骨架：ready → 思考 → 工具调用 → 真实执行 → 输出 → 汇总 → 退出。
    // 工具执行经 JSONL 驱动兄弟二进制 haomao（架构设计 §13.4，M2.5 ③）。
    // 各事件间检查 SIGTERM：kill 落在非执行窗口 → 早退（M2.5 ④）。
    if (!sendEvent(&fw, a, .{ .instance_ready = .{ .pid = @intCast(platform.pid()) } })) return 1;
    sleep(io);
    if (interrupted()) return exitInterrupted(&fw, a, 143);
    if (!sendEvent(&fw, a, .{ .thinking = .{ .text = "理解用户意图" } })) return 1;
    sleep(io);
    if (interrupted()) return exitInterrupted(&fw, a, 143);

    // 工具调用帧：arguments 为 run_shell 参数 JSON（cmd 经 Stringify 转义）
    const args_json = toolArgs(a, cmd) orelse return 1;
    if (!sendEvent(&fw, a, .{ .tool_call = .{ .name = "run_shell", .arguments = args_json } })) return 1;
    sleep(io);

    const haomao_exe = platform.siblingExePath(a, "haomao") catch {
        if (!sendEvent(&fw, a, .{ .output = .{ .text = "工具执行失败：无法定位 haomao" } })) return 1;
        _ = sendEvent(&fw, a, .{ .instance_exit = .{ .code = 1 } });
        return 1;
    };
    var server_err: ?haomao_driver.ServerError = null;
    const res = haomao_driver.runShell(io, gpa, a, haomao_exe, cmd, haomao_driver.default_timeout_ms, &server_err, .{ .interrupt = &g_interrupt }) catch |e| {
        // 工具失败：输出错误详情（ServerError 带服务端 code/message）+ instance_exit{1}
        const text = if (e == error.ServerError and server_err != null)
            std.fmt.allocPrint(a, "工具执行失败：{s}: {s}", .{ server_err.?.code, server_err.?.message })
        else
            std.fmt.allocPrint(a, "工具执行失败：{s}", .{@errorName(e)});
        const msg = text catch "工具执行失败";
        if (!sendEvent(&fw, a, .{ .output = .{ .text = msg } })) return 1;
        _ = sendEvent(&fw, a, .{ .instance_exit = .{ .code = 1 } });
        return 1;
    };

    // 中断收尾：SIGTERM 已到，工具被 signal 帧击杀（退出码 128+15=143）——
    // 发收尾思考 + instance_exit（工具码），进程以 143 退出（与 daemon reaper 口径一致）。
    if (res.interrupted) {
        if (!sendEvent(&fw, a, .{ .thinking = .{ .text = "任务被中断，收尾清理" } })) return 1;
        _ = sendEvent(&fw, a, .{ .instance_exit = .{ .code = res.code } });
        return @intCast(@min(res.code, 255));
    }
    if (!sendEvent(&fw, a, .{ .output = .{ .text = res.output } })) return 1;
    sleep(io);
    if (interrupted()) return exitInterrupted(&fw, a, 143);
    if (!sendEvent(&fw, a, .{ .thinking = .{ .text = "任务完成，汇总" } })) return 1;
    _ = sendEvent(&fw, a, .{ .instance_exit = .{ .code = res.code } });
    return 0;
}

/// SIGTERM 已收？主流程早退判定（M2.5 ④）。
fn interrupted() bool {
    return g_interrupt.load(.seq_cst);
}

/// kill 落在非执行窗口的早退：发 instance_exit 后以 128+15 退出。
fn exitInterrupted(fw: *net.Stream.Writer, a: std.mem.Allocator, code: u32) u8 {
    _ = sendEvent(fw, a, .{ .instance_exit = .{ .code = code } });
    return @intCast(@min(code, 255));
}

/// run_shell 工具参数 JSON：{"cmd":"<cmd>"}（Stringify 转义引号/换行等）。
fn toolArgs(a: std.mem.Allocator, cmd: []const u8) ?[]const u8 {
    return std.json.Stringify.valueAlloc(a, .{ .cmd = cmd }, SO) catch null;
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

/// 解析 `--cmd=<shell>`；缺省 → null（调用方回落到默认命令）。
fn parseCmd(args: std.process.Args, a: std.mem.Allocator) ?[]const u8 {
    var it = args.iterate();
    _ = it.next(); // argv[0]
    while (it.next()) |arg| {
        const prefix = "--cmd=";
        if (std.mem.startsWith(u8, arg, prefix)) return arg[prefix.len..];
    }
    _ = a;
    return null;
}

test {
    _ = @import("instance_proto.zig");
}
