// wukong 实例 → haomao 的 JSONL 驱动层（架构设计 §13.4；规范：docs/JSONL执行协议.md）
//
// 实例进程内同步驱动兄弟二进制 haomao：spawn（stdin/stdout 管道，stderr 忽略）
// → 握手（hello/hello_ok）→ execute（bash -lc <cmd>）→ 收集 output 帧合并
// stdout+stderr → exited 帧取退出码 → shutdown 收尾 → 关 stdin + wait 收尸。
// 协议帧单一来源 = protocol.zig（requestLine/parseResponse），与 haomao 侧
// 同一套类型映射。
// 孤儿纪律：任何失败路径由本函数的 defer 兜底——关 stdin（haomao 见 EOF 即
// driver_gone 升级击杀整树）先于 wait，不留活树/僵尸。
// 中断纪律（M2.5 ④）：execute 期轮询 stdout fd（100ms 节拍）并检查调用方
// interrupt 标志；置位 → 发 signal(TERM, tree) 精确转发（§8.3），grace 节拍
// 内未收 exited → 升级 signal(KILL)，随后排干输出/收尾——实例被 SIGTERM 时
// 优雅击杀命令树，而非依赖死亡级联（stdin EOF → driver_gone）。

const std = @import("std");
const Io = std.Io;
const protocol = @import("haomao_protocol");

/// run_shell 无显式超时时的兜底超时（haomao 侧 watchdog 击杀）。
pub const default_timeout_ms: u32 = 30_000;

/// 中断后 TERM → KILL 升级的等待节拍（100ms/拍；与 haomao default_grace_ms 同量级）。
const kill_grace_ticks: u32 = 20;

pub const RunError = error{
    SpawnFailed,
    NoPipe,
    OutOfMemory,
    WriteFailed,
    ReadFailed,
    UnexpectedEof,
    BadFrame,
    VersionMismatch,
    ServerError,
    IdMismatch,
    UnexpectedFrame,
};

/// 服务端 error 帧详情（仅 RunError.ServerError 时有意义，回填给调用方）。
pub const ServerError = struct {
    code: []const u8,
    message: []const u8,
};

pub const Result = struct {
    /// 合并后的 stdout+stderr（a 分配；生命周期同调用方 allocator）。
    output: []const u8,
    /// 子进程退出码；被信号杀死 → 128+signo。
    code: u32,
    /// execute 期间收到中断信号（已发 signal TERM→KILL 并排干收尾）。
    interrupted: bool = false,
};

/// runShell 扩展参数（全部可选，保持向后兼容）。
pub const RunOptions = struct {
    /// 中断标志：置位 → execute 期间向 haomao 发 signal(TERM, tree) 精确转发
    /// 并排干收尾（实例被 SIGTERM 时的优雅击杀路径）。null → 阻塞读（无中断能力）。
    interrupt: ?*const std.atomic.Value(bool) = null,
    /// 工作目录（可选；null → 继承实例 cwd）。经 execute 帧 cwd 字段透传。
    cwd: ?[]const u8 = null,
    /// 增量环境变量（可选；保留继承环境、覆盖同键）。经 execute 帧 env 字段透传。
    env: []const protocol.EnvPair = &.{},
};

/// 同步执行一条 shell 命令。haomao_exe 显式传入：实例用
/// platform.siblingExePath 定位兄弟二进制，测试可注入。
pub fn runShell(
    io: Io,
    gpa: std.mem.Allocator,
    a: std.mem.Allocator,
    haomao_exe: []const u8,
    cmd: []const u8,
    timeout_ms: u32,
    server_err: *?ServerError,
    opts: RunOptions,
) RunError!Result {
    var child = std.process.spawn(io, .{
        .argv = &.{haomao_exe, "--internal-haomao"},
        .stdin = .pipe,
        .stdout = .pipe,
        .stderr = .ignore,
    }) catch return error.SpawnFailed;
    // 收尸恰好一次：无论成败都 wait（防僵尸）。defer 逆序执行，
    // 关 stdin（haomao 见 EOF 即 driver_gone）先于 wait。
    defer _ = child.wait(io) catch {};

    const in_file = child.stdin orelse return error.NoPipe; // .pipe 必非空（防御）
    child.stdin = null; // 取走置空：wait 收尾不再重复 close
    defer in_file.close(io);
    const out_file = child.stdout orelse return error.NoPipe;
    child.stdout = null;
    defer out_file.close(io);

    const rbuf = gpa.alloc(u8, protocol.max_request_bytes + 1) catch return error.OutOfMemory;
    defer gpa.free(rbuf);
    var wbuf: [4096]u8 = undefined;
    var fr: Io.File.Reader = .init(out_file, io, rbuf);
    var fw: Io.File.Writer = .init(in_file, io, &wbuf);

    var d = Driver{
        .io = io,
        .gpa = gpa,
        .a = a,
        .fr = &fr,
        .fw = &fw,
        .server_err = server_err,
        .out = .empty,
        .seq = 0,
    };
    defer d.out.deinit(a);

    // 握手
    try d.send(.{ .hello = .{ .protocol_version = protocol.protocol_version } });
    const h = try d.awaitType(.hello_ok);
    if (h.hello_ok.protocol_version != protocol.protocol_version) return error.VersionMismatch;

    // 执行
    const res = try d.execute(cmd, timeout_ms, opts.interrupt, opts.cwd, opts.env);

    // 收尾（尽力而为：结果已到手，shutdown 失败不回滚结果）
    d.shutdown() catch {};

    return res;
}

const Driver = struct {
    io: Io,
    gpa: std.mem.Allocator,
    a: std.mem.Allocator,
    fr: *Io.File.Reader,
    fw: *Io.File.Writer,
    /// 服务端 error 帧详情回填（调用方持有；仅在 ServerError 时置位）。
    server_err: *?ServerError,
    out: std.ArrayList(u8),
    seq: u64,

    fn send(d: *Driver, req: protocol.Request) RunError!void {
        const line = protocol.requestLine(d.a, req) catch return error.OutOfMemory;
        d.fw.interface.writeAll(line) catch return error.WriteFailed;
        d.fw.interface.writeAll("\n") catch return error.WriteFailed;
        d.fw.interface.flush() catch return error.WriteFailed;
    }

    /// 读下一帧；error 帧 → ServerError 并回填详情；空行忽略（§2）。
    fn readFrame(d: *Driver) RunError!protocol.Response {
        while (true) {
            const line = d.fr.interface.takeDelimiter('\n') catch return error.ReadFailed;
            const l = line orelse return error.UnexpectedEof;
            if (l.len == 0) continue;
            const resp = protocol.parseResponse(d.a, l) catch |e| switch (e) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.BadFrame,
            };
            if (resp == .@"error") {
                d.server_err.* = .{ .code = resp.@"error".code, .message = resp.@"error".message };
                return error.ServerError;
            }
            return resp;
        }
    }

    /// 读到指定类型的帧为止（跳过中间帧；如 execute 期间的 started/output）。
    fn awaitType(d: *Driver, comptime tag: std.meta.Tag(protocol.Response)) RunError!protocol.Response {
        while (true) {
            const resp = try d.readFrame();
            if (std.meta.activeTag(resp) == tag) return resp;
        }
    }

    /// execute：收集 output 帧（合并 stdout+stderr）直到 exited，返回退出码。
    /// interrupt 提供时轮询 stdout fd（100ms 节拍）：执行期长时间无输出也能
    /// 及时响应中断——置位即向 haomao 发 signal(TERM, tree) 精确转发（§8.3），
    /// grace 节拍内未收 exited → 升级 signal(KILL)，随后排干至 exited。
    fn execute(
        d: *Driver,
        cmd: []const u8,
        timeout_ms: u32,
        interrupt: ?*const std.atomic.Value(bool),
        cwd: ?[]const u8,
        env: []const protocol.EnvPair,
    ) RunError!Result {
        d.seq += 1;
        const id = d.seq;
        const argv = [_][]const u8{ "/bin/bash", "-lc", cmd };
        try d.send(.{ .execute = .{
            .id = id,
            .argv = &argv,
            .timeout_ms = timeout_ms,
            .cwd = cwd,
            .env = env,
        } });

        var code: u32 = 1;
        var interrupted = false;
        var term_ticks: ?u32 = null; // TERM 后剩余等待节拍；耗尽 → KILL 升级
        while (true) {
            // 中断：TERM 精确转发（只发一次）；KILL 无更强信号，发后不再升级。
            if (interrupt) |iv| {
                if (!interrupted and iv.load(.seq_cst)) {
                    interrupted = true;
                    try d.sendSignal(id, .TERM);
                    term_ticks = kill_grace_ticks;
                }
            }
            if (term_ticks) |*t| {
                if (t.* == 0) {
                    try d.sendSignal(id, .KILL);
                    term_ticks = null;
                } else {
                    t.* -= 1;
                }
            }

            if (!try d.waitReadable(interrupt != null)) continue; // 超时节拍，回中断/升级检查
            const resp = try d.readFrame();
            switch (resp) {
                .started => |st| if (st.id != id) return error.IdMismatch,
                .output => |o| {
                    if (o.id != id) return error.IdMismatch;
                    d.out.appendSlice(d.a, o.data) catch return error.OutOfMemory;
                },
                .signaled => |sg| if (sg.id != id) return error.IdMismatch, // 中断确认回执（kill_reason:driver），忽略
                .exited => |e| {
                    if (e.id != id) return error.IdMismatch;
                    code = exitCodeOf(e.term);
                    break;
                },
                else => return error.UnexpectedFrame,
            }
        }
        return .{ .output = try d.out.toOwnedSlice(d.a), .code = code, .interrupted = interrupted };
    }

    /// 轮询 haomao stdout fd 可读。interrupt 路径用 100ms 节拍（超时返回 false
    /// 让上层查中断/升级）；非 interrupt 路径阻塞等待（timeout -1）。
    fn waitReadable(d: *Driver, tick: bool) RunError!bool {
        var pfd = [_]std.posix.pollfd{.{ .fd = d.fr.file.handle, .events = std.posix.POLL.IN, .revents = 0 }};
        const timeout: i32 = if (tick) 100 else -1;
        const n = std.posix.poll(&pfd, timeout) catch return error.ReadFailed;
        if (n == 0) return false;
        return (pfd[0].revents & (std.posix.POLL.IN | std.posix.POLL.HUP)) != 0;
    }

    /// signal 请求：精确转发（请求侧信号名是裸枚举名，protocol.requestLine 处理）。
    fn sendSignal(d: *Driver, id: u64, sig: protocol.Sig) RunError!void {
        try d.send(.{ .signal = .{ .id = id, .sig = sig } });
    }

    /// shutdown：干净收尾（haomao 回 shutdown_ack 后即退出）。
    fn shutdown(d: *Driver) RunError!void {
        d.seq += 1;
        const id = d.seq;
        try d.send(.{ .shutdown = .{ .id = id } });
        const resp = try d.awaitType(.shutdown_ack);
        if (resp.shutdown_ack.id != id) return error.IdMismatch;
    }
};

/// TermInfo → 退出码：exited 原样；signaled → 128+signo；其余 → 1。
fn exitCodeOf(term: protocol.TermInfo) u32 {
    return switch (term) {
        .exited => |c| c,
        .signaled => |sig_name| 128 + signalNumber(sig_name),
        else => 1,
    };
}

/// "SIGTERM" / "SIG33" → 信号号；无法识别 → 0（回落到 128）。
fn signalNumber(name: []const u8) u8 {
    if (!std.mem.startsWith(u8, name, "SIG")) return 0;
    const rest = name[3..];
    if (protocol.Sig.fromName(rest)) |s| return s.posixNumber();
    if (std.fmt.parseInt(u8, rest, 10)) |n| return n else |_| return 0;
}
