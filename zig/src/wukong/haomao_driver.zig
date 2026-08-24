// wukong 实例 → haomao 的 JSONL 驱动层（架构设计 §13.4；规范：docs/JSONL执行协议.md）
//
// 实例进程内同步驱动兄弟二进制 haomao：spawn（stdin/stdout 管道，stderr 忽略）
// → 握手（hello/hello_ok）→ execute（bash -lc <cmd>）→ 收集 output 帧合并
// stdout+stderr → exited 帧取退出码 → shutdown 收尾 → 关 stdin + wait 收尸。
// 协议帧单一来源 = protocol.zig（requestLine/parseResponse），与 haomao 侧
// 同一套类型映射。
// 孤儿纪律：任何失败路径由本函数的 defer 兜底——关 stdin（haomao 见 EOF 即
// driver_gone 升级击杀整树）先于 wait，不留活树/僵尸。

const std = @import("std");
const Io = std.Io;
const protocol = @import("haomao_protocol");

/// run_shell 无显式超时时的兜底超时（haomao 侧 watchdog 击杀）。
pub const default_timeout_ms: u32 = 30_000;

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
) RunError!Result {
    var child = std.process.spawn(io, .{
        .argv = &.{haomao_exe},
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
    const res = try d.execute(cmd, timeout_ms);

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
    fn execute(d: *Driver, cmd: []const u8, timeout_ms: u32) RunError!Result {
        d.seq += 1;
        const id = d.seq;
        const argv = [_][]const u8{ "/bin/bash", "-lc", cmd };
        try d.send(.{ .execute = .{
            .id = id,
            .argv = &argv,
            .timeout_ms = timeout_ms,
        } });

        var code: u32 = 1;
        while (true) {
            const resp = try d.readFrame();
            switch (resp) {
                .started => |st| if (st.id != id) return error.IdMismatch,
                .output => |o| {
                    if (o.id != id) return error.IdMismatch;
                    d.out.appendSlice(d.a, o.data) catch return error.OutOfMemory;
                },
                .exited => |e| {
                    if (e.id != id) return error.IdMismatch;
                    code = exitCodeOf(e.term);
                    break;
                },
                else => return error.UnexpectedFrame,
            }
        }
        return .{ .output = try d.out.toOwnedSlice(d.a), .code = code };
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
