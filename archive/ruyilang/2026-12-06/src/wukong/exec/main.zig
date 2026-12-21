// haomao（毫毛）——JSONL 执行单元（规范：docs/JSONL执行协议.md）
//
// 三层结构：protocol.zig（纯协议层：解析/序列化）
//        + executor.zig（执行语义层：spawn/流式/击杀/wait）
//        + 本文件（stdin/stdout 循环：握手、分发、串行约束、收尾）。
// 定位见 docs/产品方向.md 第 6 节；体积门槛 NFR-1（strip 后 ≤1MB）。

const std = @import("std");
const Io = std.Io;
const posix = std.posix;
const builtin = @import("builtin");
const protocol = @import("protocol.zig");
const executor = @import("executor.zig");
const tty = @import("pty.zig");

pub fn main(init: std.process.Init) !void {
    const code = run(init);
    std.process.exit(code);
}

/// haomao 角色入口（2026-09-09 起并入 wukong 单一可执行，产品方向 6.8 修订）：
/// 信号装配 + stdout 发射器 + 协议主循环。wukong 二进制经 `--internal-haomao`
/// 分派到本函数（架构设计 §13.4 驱动层）；独立 haomao 产物（zig build haomao）
/// 仅供测试/体积量测，不随安装分发。
pub fn run(init: std.process.Init) u8 {
    const io = init.io;

    if (builtin.os.tag != .windows) {
        // SIGPIPE 忽略：驱动方读端关闭时写帧不得致死——无孤儿保证的前置（§8.4）
        const ign: posix.Sigaction = .{
            .handler = .{ .handler = posix.SIG.IGN },
            .mask = posix.sigemptyset(),
            .flags = 0,
        };
        posix.sigaction(posix.SIG.PIPE, &ign, null);
        // SIGTERM/SIGINT → driver_gone 升级击杀（处理器在 executor.zig）
        const drv: posix.Sigaction = .{
            .handler = .{ .handler = executor.driverSignalHandler },
            .mask = posix.sigemptyset(),
            .flags = 0,
        };
        posix.sigaction(posix.SIG.TERM, &drv, null);
        posix.sigaction(posix.SIG.INT, &drv, null);
    }

    var out_buf: [8192]u8 = undefined;
    var out_fw: Io.File.Writer = .init(.stdout(), io, &out_buf);
    var emitter = executor.Emitter.init(io, &out_fw.interface);

    const code = serve(&init, &emitter);
    return code;
}

const ActiveTask = struct {
    ctrl: *executor.Control,
    task: *executor.Task,
    thread: std.Thread,
};

const Server = struct {
    root: *const std.process.Init,
    io: Io,
    gpa: std.mem.Allocator,
    emitter: *executor.Emitter,
    handshaked: bool = false,
    active: ?*ActiveTask = null,

    fn emitOwned(s: *Server, line: []u8) void {
        defer s.gpa.free(line);
        s.emitter.emit(line);
    }

    fn internalErr(s: *Server) u8 {
        s.emitter.errorf(s.gpa, null, "internal", "resource exhaustion");
        return 3;
    }
};

/// 退出码语义（§9）：0 干净 / 2 协议错误 / 3 内部错误。
/// 所有提前退出路径统一经 finish 收尾——协议错误也不能留下活树。
fn serve(root: *const std.process.Init, emitter: *executor.Emitter) u8 {
    var s = Server{
        .root = root,
        .io = root.io,
        .gpa = root.gpa,
        .emitter = emitter,
    };
    const code = loop(&s);

    // 统一收尾：仍有活动任务 → driver_gone 升级击杀 + 等 exited 发完（§8.4）
    reapIfDone(&s);
    if (s.active) |act| {
        act.ctrl.driver_gone.store(true, .release);
        act.thread.join();
        freeActive(s.gpa, act);
    }
    return code;
}

/// stdin 行循环：takeDelimiter 按行阻塞交付（readSliceShort 是"填满或 EOF"
/// 语义，会把整条输入推迟到驱动方关 stdin 才处理——见 houtou spike 注释）。
/// 缓冲容量 = 1 MiB + 1：恰好容纳最长合法行 + '\n'，超界由 StreamTooLong 报告（§2）。
/// 空行忽略（§2），读错误按 EOF 收尾。
fn loop(s: *Server) u8 {
    const rbuf = s.gpa.alloc(u8, protocol.max_request_bytes + 1) catch return s.internalErr();
    defer s.gpa.free(rbuf);
    var fr: Io.File.Reader = .init(.stdin(), s.io, rbuf);

    while (true) {
        const line = fr.interface.takeDelimiter('\n') catch |e| switch (e) {
            error.StreamTooLong => {
                s.emitter.errorf(s.gpa, null, "parse_error", "request line exceeds 1 MiB");
                return 2;
            },
            error.ReadFailed => break,
        } orelse break; // EOF
        if (line.len == 0) continue; // 空行忽略（§2）
        if (dispatch(s, line)) |code| return code;
    }
    return 0;
}

fn dispatch(s: *Server, buf: []const u8) ?u8 {
    // 行级 arena：解析产物随本行结束回收；execute 分支先深拷贝进任务 arena
    var arena: std.heap.ArenaAllocator = .init(s.gpa);
    defer arena.deinit();

    const req = protocol.parse(arena.allocator(), buf) catch |err| switch (err) {
        error.ParseError => {
            s.emitter.errorf(s.gpa, null, "parse_error", "invalid JSON or non-object frame");
            return 2;
        },
        error.UnknownMethod => {
            s.emitter.errorf(s.gpa, null, "unknown_method", "unknown request type");
            return null;
        },
        error.InvalidParams => {
            s.emitter.errorf(s.gpa, null, "invalid_params", "malformed request fields");
            return null;
        },
        error.UnsupportedFeature => {
            s.emitter.errorf(s.gpa, null, "unsupported_feature", "reserved field is set");
            return null;
        },
        error.OutOfMemory => return s.internalErr(),
    };

    switch (req) {
        .hello => |h| {
            if (s.handshaked) {
                s.emitter.errorf(s.gpa, null, "out_of_order", "already handshaked");
                return null;
            }
            if (h.protocol_version != protocol.protocol_version) {
                s.emitter.errorf(s.gpa, null, "version_mismatch", "unsupported protocol_version");
                return 2;
            }
            const f = protocol.helloOk(s.gpa) catch return s.internalErr();
            s.emitOwned(f);
            s.handshaked = true;
            return null;
        },
        .ping => |p| {
            if (!s.handshaked) return preHandshake(s);
            reapIfDone(s);
            if (s.active != null) {
                s.emitter.errorf(s.gpa, p.id, "out_of_order", "task active (signal is the only legal frame)");
                return null;
            }
            const f = protocol.pong(s.gpa, p.id) catch return s.internalErr();
            s.emitOwned(f);
            return null;
        },
        .execute => |e| {
            if (!s.handshaked) return preHandshake(s);
            reapIfDone(s);
            if (s.active != null) {
                s.emitter.errorf(s.gpa, e.id, "out_of_order", "task active (strict serial, §7)");
                return null;
            }
            return startTask(s, e);
        },
        .signal => |g| {
            if (!s.handshaked) return preHandshake(s);
            reapIfDone(s);
            const act = s.active orelse {
                s.emitter.errorf(s.gpa, g.id, "out_of_order", "no active task");
                return null;
            };
            if (act.task.req.id != g.id) {
                s.emitter.errorf(s.gpa, g.id, "out_of_order", "id does not match active task");
                return null;
            }
            if (builtin.os.tag == .windows) {
                s.emitter.errorf(s.gpa, g.id, "unsupported_feature", "signal forwarding: POSIX only in M1");
                return null;
            }
            act.ctrl.requested_sig.store(g.sig.posixNumber(), .release);
            return null;
        },
        .stdin => |sm| {
            if (!s.handshaked) return preHandshake(s);
            reapIfDone(s);
            const act = s.active orelse {
                s.emitter.errorf(s.gpa, sm.id, "out_of_order", "no active task");
                return null;
            };
            if (act.task.req.id != sm.id) {
                s.emitter.errorf(s.gpa, sm.id, "out_of_order", "id does not match active task");
                return null;
            }
            const p = act.task.pty orelse {
                s.emitter.errorf(s.gpa, sm.id, "unsupported_feature", "stdin streaming requires pty");
                return null;
            };
            // 流式写 master：子进程退出后写失败（EIO/EBADF）——忽略，尽力而为
            var wbuf: [4096]u8 = undefined;
            var fw: Io.File.Writer = .init(.{ .handle = p.master, .flags = .{ .nonblocking = false } }, s.io, &wbuf);
            fw.interface.writeAll(sm.data) catch {};
            fw.interface.flush() catch {};
            return null;
        },
        .resize => |rz| {
            if (!s.handshaked) return preHandshake(s);
            reapIfDone(s);
            const act = s.active orelse {
                s.emitter.errorf(s.gpa, rz.id, "out_of_order", "no active task");
                return null;
            };
            if (act.task.req.id != rz.id) {
                s.emitter.errorf(s.gpa, rz.id, "out_of_order", "id does not match active task");
                return null;
            }
            var p = act.task.pty orelse {
                s.emitter.errorf(s.gpa, rz.id, "unsupported_feature", "resize requires pty");
                return null;
            };
            p.setSize(.{ .cols = rz.cols, .rows = rz.rows }) catch {};
            return null;
        },
        .shutdown => |sd| {
            if (!s.handshaked) return preHandshake(s);
            reapIfDone(s);
            if (s.active != null) {
                // §10：M1 定义为非法时序——先 signal(KILL)/等 exited 再 shutdown
                s.emitter.errorf(s.gpa, sd.id, "out_of_order", "task active");
                return null;
            }
            const f = protocol.shutdownAck(s.gpa, sd.id) catch return s.internalErr();
            s.emitOwned(f);
            return 0;
        },
    }
}

/// 握手前收到其他帧：协议级 out_of_order，退出码 2（§3）。
fn preHandshake(s: *Server) u8 {
    s.emitter.errorf(s.gpa, null, "out_of_order", "hello must be the first frame");
    return 2;
}

fn startTask(s: *Server, e: protocol.Execute) ?u8 {
    const ctrl = s.gpa.create(executor.Control) catch return s.internalErr();
    ctrl.* = .{};
    const task = s.gpa.create(executor.Task) catch {
        s.gpa.destroy(ctrl);
        return s.internalErr();
    };
    task.* = .{
        .io = s.io,
        .gpa = s.gpa,
        .emitter = s.emitter,
        .ctrl = ctrl,
        .req = undefined,
        .env_base = s.root.environ_map,
        .pty = null,
    };
    task.arena = std.heap.ArenaAllocator.init(s.gpa);
    task.req = executor.copyReq(task.arena.allocator(), e) catch {
        task.arena.deinit();
        s.gpa.destroy(task);
        s.gpa.destroy(ctrl);
        return s.internalErr();
    };
    // FR-5.2：execute 带 pty 字段 → 主线程建 PTY。打开失败（无 /dev/ptmx、
    // 平台不支持等）→ 请求级 error，任务不启动；非 pty 保持默认 pipe。
    if (e.pty) |size| {
        task.pty = tty.open(.{ .cols = size.cols, .rows = size.rows }) catch |err| {
            s.emitter.errorf(s.gpa, e.id, "pty_open_failed", @errorName(err));
            task.arena.deinit();
            s.gpa.destroy(task);
            s.gpa.destroy(ctrl);
            return null;
        };
    }
    const th = std.Thread.spawn(.{}, executor.run, .{task}) catch {
        task.arena.deinit(); // worker 未启动，arena 归此处回收
        s.gpa.destroy(task);
        s.gpa.destroy(ctrl);
        return s.internalErr();
    };
    const act = s.gpa.create(ActiveTask) catch {
        th.join(); // worker 已回收 arena（run 的 defer），这里只收结构体
        s.gpa.destroy(task);
        s.gpa.destroy(ctrl);
        return s.internalErr();
    };
    act.* = .{ .ctrl = ctrl, .task = task, .thread = th };
    s.active = act;
    return null;
}

/// 任务已终结（finished）则回收；否则不动。主线程在每条请求前调用。
fn reapIfDone(s: *Server) void {
    const act = s.active orelse return;
    if (!act.ctrl.finished.load(.acquire)) return;
    act.thread.join();
    freeActive(s.gpa, act);
    s.active = null;
}

/// 结构体回收：task.arena 已由 worker 的 defer 回收，此处不得重复。
fn freeActive(gpa: std.mem.Allocator, act: *ActiveTask) void {
    gpa.destroy(act.task);
    gpa.destroy(act.ctrl);
    gpa.destroy(act);
}

test {
    _ = @import("protocol.zig");
    _ = @import("executor.zig");
}
