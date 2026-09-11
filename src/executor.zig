// haomao 执行语义层（规范：docs/JSONL执行协议.md §5 §8）
//
// 职责：单任务的完整生命周期——env 合并、spawn（子进程自立进程组）、
// stdin 注入、双管道流式 output、超时/驱动方触发的树击杀升级、wait 与
// 结构化 exited 帧。协议层（protocol.zig）负责帧格式；本层负责时序与副作用。
//
// 线程模型（M1 严格串行，§7）：
//   主线程   —— stdin 行循环、分发、登记 Control；永不碰子进程句柄
//   worker   —— 每任务一个：spawn → 注入 → 取管道 → 起 drain/watchdog →
//               wait → join → exited 帧（task 唯一回收点）
//   drain ×2 —— 管道读端 → output 帧，EOF 自退
//   watchdog —— 10ms 轮询：驱动方信号精确转发（不升级）、timeout/driver_gone
//               升级击杀（TERM → grace_ms → KILL）
// 帧写全部经 Emitter（行级互斥 + 每帧 flush，§2）。

const std = @import("std");
const Io = std.Io;
const posix = std.posix;
const linux = std.os.linux;
const builtin = @import("builtin");
const protocol = @import("protocol.zig");
const tty = @import("pty.zig");

// ============================================================
// 帧发射器
// ============================================================

/// 多线程共用的帧出口。目标 writer 由调用方装配（main：stdout；
/// 测试：内存 writer）。驱动方读端关闭后置 broken 静默丢弃——
/// 孤儿防护不依赖本路径，由 stdin EOF / SIGTERM 路径兜底（§8.4）。
pub const Emitter = struct {
    io: Io,
    w: *Io.Writer,
    mutex: Io.Mutex = .init,
    broken: std.atomic.Value(bool) = .init(false),

    pub fn init(io: Io, w: *Io.Writer) Emitter {
        return .{ .io = io, .w = w };
    }

    pub fn emit(e: *Emitter, line: []const u8) void {
        if (e.broken.load(.acquire)) return;
        e.mutex.lockUncancelable(e.io);
        defer e.mutex.unlock(e.io);
        e.w.writeAll(line) catch {
            e.broken.store(true, .release);
            return;
        };
        e.w.writeAll("\n") catch {
            e.broken.store(true, .release);
            return;
        };
        e.w.flush() catch {
            e.broken.store(true, .release);
            return;
        };
    }

    /// 序列化帧的惯用法：gpa 分配 → 发射 → 回收。gpa 线程安全。
    pub fn emitOwned(e: *Emitter, gpa: std.mem.Allocator, line: []u8) void {
        defer gpa.free(line);
        e.emit(line);
    }

    pub fn errorf(e: *Emitter, gpa: std.mem.Allocator, id: ?u64, code: []const u8, message: []const u8) void {
        const line = protocol.err(gpa, id, code, message) catch return;
        e.emitOwned(gpa, line);
    }
};

// ============================================================
// 控制面（主线程 ↔ worker/watchdog 共享）
// ============================================================

pub const Control = struct {
    /// 驱动方消失（stdin EOF / SIGTERM / SIGINT）→ 升级击杀（§8.4）
    driver_gone: std.atomic.Value(bool) = .init(false),
    /// SIGTERM 路径：worker 发完 exited 后退出整个进程
    /// （主线程仍阻塞在 stdin 读，无法依赖它收尾）
    exit_process: std.atomic.Value(bool) = .init(false),
    /// 驱动方 signal 请求（posix 信号号），watchdog 轮询取走
    requested_sig: std.atomic.Value(u8) = .init(0),
    /// 击杀原因序号（0 = 自然死亡；@intFromEnum(kr)+1），首个写入者胜出
    kill_reason: std.atomic.Value(u8) = .init(0),
    /// child.wait 已返回——watchdog 退出轮询的依据
    wait_done: std.atomic.Value(bool) = .init(false),
    /// exited 帧已发、任务完全终结——主线程回收 Task 的依据
    finished: std.atomic.Value(bool) = .init(false),

    fn setKillReason(c: *Control, kr: protocol.KillReason) void {
        _ = c.kill_reason.cmpxchgStrong(0, @intFromEnum(kr) + 1, .acq_rel, .acquire);
    }

    pub fn killReason(c: *Control) ?protocol.KillReason {
        const v = c.kill_reason.load(.acquire);
        if (v == 0) return null;
        return @enumFromInt(v - 1);
    }
};

// ============================================================
// SIGTERM/SIGINT：驱动方消失语义（§8.4）
// ============================================================

/// 活动任务登记。处理器只做原子读写 + kill + exit（async-signal-safe 子集）。
/// pgid 语义：0 = 空闲；-1 = spawn 进行中（处理器只标记不击杀，由
/// spawn 后的 watchdog 收口，消除登记前的孤儿窗口）；>0 = 活动树。
var g_ctrl: std.atomic.Value(?*Control) = .init(null);
var g_pgid: std.atomic.Value(i64) = .init(0);

fn registerPending(c: *Control) void {
    g_pgid.store(-1, .release);
    g_ctrl.store(c, .release);
}

fn registerActive(pgid: i64) void {
    g_pgid.store(pgid, .release);
}

fn clearActive() void {
    g_ctrl.store(null, .release);
    g_pgid.store(0, .release);
}

/// SIGTERM/SIGINT 处理器：空闲 → 干净退出；spawn 中 → 仅标记；活动 →
/// 标记 driver_gone 并立即对树发 TERM（不等 watchdog 轮询），升级
/// （grace→KILL）仍由 watchdog 完成，最终 exited 帧与进程退出由 worker 收尾。
pub fn driverSignalHandler(_: posix.SIG) callconv(.c) void {
    const pid = g_pgid.load(.acquire);
    const c = g_ctrl.load(.acquire) orelse std.process.exit(0);
    c.driver_gone.store(true, .release);
    c.exit_process.store(true, .release);
    c.setKillReason(.driver_gone);
    if (pid > 0) {
        posix.kill(@intCast(-pid), posix.SIG.TERM) catch {};
    }
}

// ============================================================
// 任务
// ============================================================

pub const Task = struct {
    io: Io,
    gpa: std.mem.Allocator,
    emitter: *Emitter,
    ctrl: *Control,
    /// 请求副本的存活期容器（argv/env/stdin_data）；worker 返回时回收
    arena: std.heap.ArenaAllocator = undefined,
    req: protocol.Execute,
    /// 增量 env 合并的基底（= init.environ_map；主线程不再触碰）
    env_base: *std.process.Environ.Map,
    /// spawn 之后由 worker 填写；watchdog/drain 经线程创建的
    /// happens-before 读到。Windows 树击杀（M2 Job Object）前用它兜底。
    child: ?*std.process.Child = null,
    pid: i64 = 0,
    start: Io.Timestamp = .zero,
    /// FR-5.2 终端语义：execute 带 pty 字段时由 main 在建任务前打开；
    /// null → 默认 pipe。master 所有权归 run()（defer 关闭），
    /// 主线程 stdin/resize 帧并发写 master。
    pty: ?tty.Pty = null,
};

/// 把解析结果深拷贝进任务自己的 arena——行级 arena 随分发返回即回收，
/// 而 worker 异步存活（argv/env/stdin_data 全部指向任务 arena）。
pub fn copyReq(a: std.mem.Allocator, r: protocol.Execute) std.mem.Allocator.Error!protocol.Execute {
    var out = r;
    var argv = try a.alloc([]const u8, r.argv.len);
    for (r.argv, 0..) |s, i| argv[i] = try a.dupe(u8, s);
    out.argv = argv;
    if (r.cwd) |c| out.cwd = try a.dupe(u8, c);
    if (r.env.len > 0) {
        var env = try a.alloc(protocol.EnvPair, r.env.len);
        for (r.env, 0..) |p, i| env[i] = .{
            .key = try a.dupe(u8, p.key),
            .value = try a.dupe(u8, p.value),
        };
        out.env = env;
    }
    if (r.stdin_data) |d| out.stdin_data = try a.dupe(u8, d);
    return out;
}

/// worker 线程主体。同步调用（测试）同样成立：函数即任务。
pub fn run(t: *Task) void {
    defer t.arena.deinit(); // argv/env/stdin_data 的唯一回收点
    // pty 模式：master 由本函数统一收尾关闭（drainMaster 只读不关），
    // 保证主线程 stdin/resize 帧在整个任务存活期写的是有效 fd
    defer if (t.pty) |*p| {
        _ = linux.close(p.master);
        _ = linux.close(p.slave);
    };

    // ---- env：增量合并（§5：不清空继承环境） ----
    var env_map: ?std.process.Environ.Map = null;
    defer if (env_map) |*m| m.deinit();
    var opts: std.process.SpawnOptions = .{
        .argv = t.req.argv,
        .stdin = undefined,
        .stdout = undefined,
        .stderr = undefined,
        .cwd = if (t.req.cwd) |c| .{ .path = c } else .inherit,
    };
    if (t.pty) |*p| {
        // pty 数据面：slave 作子进程 0/1/2（isatty=true，TIOCGWINSZ 可读），
        // master 桥接 stdin/output/resize（§5 FR-5.2）。无会话首进程/
        // 前台进程组语义（std.process.SpawnOptions 无 ctty），M1 接受。
        const slv: Io.File = .{ .handle = p.slave, .flags = .{ .nonblocking = false } };
        opts.stdin = .{ .file = slv };
        opts.stdout = .{ .file = slv };
        opts.stderr = .{ .file = slv };
    } else {
        opts.stdin = if (t.req.stdin_data != null) .pipe else .ignore;
        opts.stdout = .pipe;
        opts.stderr = .pipe;
    }
    if (t.req.env.len > 0) {
        env_map = std.process.Environ.Map.init(t.gpa);
        const base = t.env_base;
        for (base.keys(), base.values()) |k, v| {
            env_map.?.put(k, v) catch {};
        }
        for (t.req.env) |p| {
            env_map.?.put(p.key, p.value) catch {};
        }
        opts.environ_map = &env_map.?;
    }
    // 子进程自立进程组（§8.3 树击杀前提；Windows 走 Job Object，M2）
    if (builtin.os.tag != .windows) opts.pgid = 0;

    t.start = Io.Timestamp.now(t.io, .awake);

    // spawn 前先登记 pending（哨兵 -1）：期间 SIGTERM 只标记不退出，
    // spawn 成功后 watchdog 立即收口——封住登记竞态里的孤儿窗口（§8.4）
    registerPending(t.ctrl);
    var child = std.process.spawn(t.io, opts) catch |err| {
        clearActive();
        t.emitter.errorf(t.gpa, t.req.id, "spawn_failed", @errorName(err));
        t.ctrl.wait_done.store(true, .release);
        t.ctrl.finished.store(true, .release);
        if (t.ctrl.exit_process.load(.acquire)) std.process.exit(0);
        return;
    };
    t.child = &child;
    t.pid = if (child.id) |id| @intCast(id) else 0;
    registerActive(t.pid);

    // pty 模式：父进程释放 slave 副本——子进程退出（slave 全关）时
    // master 读返回 EIO，drainMaster 自退；master 继续留给主线程 stdin/resize
    if (t.pty) |*p| {
        _ = linux.close(p.slave);
        p.slave = -1;
    }

    {
        const line = protocol.started(t.gpa, t.req.id, @intCast(@max(0, t.pid))) catch null;
        if (line) |l| t.emitter.emitOwned(t.gpa, l);
    }

    // ---- stdin 一次性注入（§5：写完即关）----
    if (t.req.stdin_data) |data| {
        if (t.pty) |*p| {
            var wbuf: [4096]u8 = undefined;
            var fw: Io.File.Writer = .init(.{ .handle = p.master, .flags = .{ .nonblocking = false } }, t.io, &wbuf);
            fw.interface.writeAll(data) catch {}; // 子进程早退：写失败忽略
            fw.interface.flush() catch {};
        } else if (child.stdin) |f| {
            child.stdin = null; // 取走置空：wait() 收尾不再重复 close
            var wbuf: [4096]u8 = undefined;
            var fw: Io.File.Writer = .init(f, t.io, &wbuf);
            fw.interface.writeAll(data) catch {}; // EPIPE：子进程早退，忽略
            fw.interface.flush() catch {};
            f.close(t.io);
        }
    }

    // ---- 输出通道：pty 单 master 流（stdout+stderr 合一，stream 记 stdout）；
    //      pipe 双管道（§4 流式语义） ----
    var out_th: ?std.Thread = null;
    var err_th: ?std.Thread = null;
    if (t.pty) |*p| {
        out_th = std.Thread.spawn(.{}, drainMaster, .{
            t, "stdout", Io.File{ .handle = p.master, .flags = .{ .nonblocking = false } },
        }) catch {
            return abort(t, &child, "thread spawn failed");
        };
    } else {
        const out_file = child.stdout orelse return abort(t, &child, "no stdout pipe");
        child.stdout = null;
        const err_file = child.stderr orelse {
            out_file.close(t.io);
            return abort(t, &child, "no stderr pipe");
        };
        child.stderr = null;

        out_th = std.Thread.spawn(.{}, drain, .{ t, "stdout", out_file }) catch {
            out_file.close(t.io);
            err_file.close(t.io);
            return abort(t, &child, "thread spawn failed");
        };
        err_th = std.Thread.spawn(.{}, drain, .{ t, "stderr", err_file }) catch {
            err_file.close(t.io); // out_th 持有 out_file，等它 EOF 自退
            out_th.?.join();
            return abort(t, &child, "thread spawn failed");
        };
    }
    const wd_th = std.Thread.spawn(.{}, watchdog, .{t}) catch {
        if (err_th) |th| th.join();
        if (out_th) |th| th.join();
        return abort(t, &child, "thread spawn failed");
    };

    // ---- wait（阻塞）----
    const term = child.wait(t.io) catch std.process.Child.Term{ .unknown = 0 };
    t.ctrl.wait_done.store(true, .release);

    // 输出必须先于 exited 排干（EOF 由子进程死亡触发，此处 join 立即返回）
    wd_th.join();
    if (out_th) |th| th.join();
    if (err_th) |th| th.join();

    clearActive();

    const dur_ms = msBetween(t.start, Io.Timestamp.now(t.io, .awake));
    const line = protocol.exited(
        t.gpa,
        t.req.id,
        protocol.termInfo(t.arena.allocator(), term),
        t.ctrl.killReason(),
        dur_ms,
    ) catch null;
    if (line) |l| t.emitter.emitOwned(t.gpa, l);

    t.ctrl.finished.store(true, .release);
    if (t.ctrl.exit_process.load(.acquire)) {
        std.process.exit(0); // SIGTERM 路径：主线程仍在 stdin 读上阻塞
    }
}

/// 线程装配失败等不可恢复路径：树 KILL + 收尸 + internal 帧（§9）。
fn abort(t: *Task, child: *std.process.Child, why: []const u8) void {
    treeKillNumber(t, protocol.Sig.KILL.posixNumber());
    _ = child.wait(t.io) catch {};
    clearActive();
    t.emitter.errorf(t.gpa, t.req.id, "internal", why);
    t.ctrl.wait_done.store(true, .release);
    t.ctrl.finished.store(true, .release);
    if (t.ctrl.exit_process.load(.acquire)) std.process.exit(0);
}

/// 管道读端 → output 帧，EOF 自退。块 ≤ max_chunk_bytes（§2），
/// 非法 UTF-8 块由协议层整块 base64（§6）。
/// readStreaming 直读：读到多少发多少（readSliceShort 会攒满 64 KiB 才返回，
/// 破坏 §4 流式语义——长时间存活的子进程将迟迟收不到 output 帧）。
fn drainLoop(t: *Task, stream: []const u8, file: Io.File) void {
    var chunk: [protocol.max_chunk_bytes]u8 = undefined;
    while (true) {
        const n = file.readStreaming(t.io, &.{&chunk}) catch return; // EOF/读错误：放弃剩余
        if (n == 0) return; // EOF
        if (protocol.output(t.gpa, t.req.id, stream, chunk[0..n])) |line| {
            t.emitter.emitOwned(t.gpa, line);
        } else |_| {} // OOM：丢块保命
    }
}

/// pipe 读端 drain：读端归本线程所有，EOF 即 close。
fn drain(t: *Task, stream: []const u8, file: Io.File) void {
    defer file.close(t.io);
    drainLoop(t, stream, file);
}

/// pty master drain：与 drain 同语义，但不关 master——所有权归 run()
/// 的 defer（主线程 stdin/resize 帧并发写 master，不能抢着关）。
fn drainMaster(t: *Task, stream: []const u8, file: Io.File) void {
    drainLoop(t, stream, file);
}

/// 10ms 轮询：驱动方信号精确转发（不升级）+ timeout/driver_gone 升级击杀。
fn watchdog(t: *Task) void {
    var esc_term_at: ?Io.Timestamp = null; // 升级击杀 TERM 已发
    var esc_killed = false; // KILL 已发

    while (!t.ctrl.wait_done.load(.acquire)) {
        const now = Io.Timestamp.now(t.io, .awake);

        // 驱动方 signal：精确转发（§8.3），不进入升级状态机
        const req_sig = t.ctrl.requested_sig.swap(0, .acq_rel);
        if (req_sig != 0) {
            t.ctrl.setKillReason(.driver);
            treeKillNumber(t, req_sig);
            if (protocol.Sig.sigFromNumber(req_sig)) |s| {
                const line = protocol.signaled(t.gpa, t.req.id, s) catch null;
                if (line) |l| t.emitter.emitOwned(t.gpa, l);
            }
        }

        if (esc_term_at == null) {
            const timeout_due = if (t.req.timeout_ms) |ms|
                msBetween(t.start, now) >= ms
            else
                false;
            if (timeout_due) {
                t.ctrl.setKillReason(.timeout);
                esc_term_at = now;
                treeKillNumber(t, protocol.Sig.TERM.posixNumber());
            } else if (t.ctrl.driver_gone.load(.acquire)) {
                t.ctrl.setKillReason(.driver_gone);
                esc_term_at = now;
                treeKillNumber(t, protocol.Sig.TERM.posixNumber());
            }
        } else if (!esc_killed) {
            const since_term = msBetween(esc_term_at.?, now);
            if (since_term >= t.req.grace_ms) {
                esc_killed = true;
                treeKillNumber(t, protocol.Sig.KILL.posixNumber());
            }
        }

        std.Io.sleep(t.io, .fromMilliseconds(10), .awake) catch {};
    }
}

fn treeKillNumber(t: *Task, num: u8) void {
    if (builtin.os.tag == .windows) {
        // M1：无 Job Object，只能杀头进程；树击杀 M2 实装（§8.3）
        if (t.child) |c| c.kill(t.io);
        return;
    }
    if (t.pid <= 0) return;
    posix.kill(@intCast(-t.pid), @enumFromInt(num)) catch {};
}

fn msBetween(from: Io.Timestamp, to: Io.Timestamp) u64 {
    return @intCast(@max(0, from.durationTo(to).toMilliseconds()));
}

// ============================================================
// 测试：执行语义——黑盒用例（规范 §11）的进程内形态。
// 直跑 run()（worker 主体即任务），帧捕获进内存 writer。
// Windows：信号/树击杀语义 M2 起实装，整组跳过。
// ============================================================

const testing = std.testing;

const Harness = struct {
    aw: std.Io.Writer.Allocating,
    env_map: std.process.Environ.Map,
    emitter: Emitter,
    ctrl: Control = .{},
    task: Task,

    /// 原地装配（emitter/task 借用本结构地址，禁止按值返回后使用）
    fn setup(h: *Harness, a: std.mem.Allocator, io: Io, req: protocol.Execute) void {
        h.* = .{
            .aw = .init(a),
            .env_map = std.process.Environ.Map.init(a),
            .emitter = undefined,
            .task = .{
                .io = io,
                .gpa = a,
                .emitter = undefined,
                .ctrl = undefined,
                .req = req,
                .env_base = undefined,
            },
        };
        h.emitter = Emitter.init(io, &h.aw.writer);
        h.task.emitter = &h.emitter;
        h.task.ctrl = &h.ctrl;
        h.task.env_base = &h.env_map;
        h.task.arena = std.heap.ArenaAllocator.init(a);
    }
};

/// 把捕获的帧文本解析为 json Value 数组（解析分配落在 arena）。
fn parseFrames(a: std.mem.Allocator, text: []const u8) ![]std.json.Value {
    var list: std.ArrayList(std.json.Value) = .empty;
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |line| {
        if (line.len == 0) continue;
        try list.append(a, try std.json.parseFromSliceLeaky(std.json.Value, a, line, .{}));
    }
    return list.items;
}

fn frameType(v: std.json.Value) []const u8 {
    return v.object.get("type").?.string;
}

test "run：echo happy path——started → output → exited" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var h: Harness = undefined;
    h.setup(a, testing.io, .{ .id = 1, .argv = &.{ "sh", "-c", "echo ok" } });
    executor_run(&h);

    const fs = try parseFrames(a, try h.aw.toOwnedSlice());
    try testing.expectEqual(@as(usize, 3), fs.len);
    try testing.expectEqualStrings("started", frameType(fs[0]));
    try testing.expectEqual(@as(i64, 1), fs[0].object.get("id").?.integer);
    try testing.expect(fs[0].object.get("pid").?.integer > 0);
    try testing.expectEqualStrings("output", frameType(fs[1]));
    try testing.expectEqualStrings("stdout", fs[1].object.get("stream").?.string);
    try testing.expectEqualStrings("ok\n", fs[1].object.get("data").?.string);
    try testing.expectEqualStrings("exited", frameType(fs[2]));
    const term = fs[2].object.get("term").?;
    try testing.expectEqualStrings("exited", term.object.get("kind").?.string);
    try testing.expectEqual(@as(i64, 0), term.object.get("code").?.integer);
    try testing.expect(fs[2].object.get("kill_reason") == null);
    try testing.expect(fs[2].object.get("duration_ms").?.integer >= 0);
    try testing.expect(h.ctrl.finished.load(.acquire));
}

test "run：退出码原样返回（exit 3）" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var h: Harness = undefined;
    h.setup(a, testing.io, .{ .id = 2, .argv = &.{ "sh", "-c", "exit 3" } });
    executor_run(&h);

    const fs = try parseFrames(a, try h.aw.toOwnedSlice());
    const last = fs[fs.len - 1];
    try testing.expectEqualStrings("exited", frameType(last));
    try testing.expectEqual(@as(i64, 3), last.object.get("term").?.object.get("code").?.integer);
}

test "run：信号死亡——kill -9 自身 → SIGKILL，无 kill_reason" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var h: Harness = undefined;
    h.setup(a, testing.io, .{ .id = 3, .argv = &.{ "sh", "-c", "kill -9 $$" } });
    executor_run(&h);

    const fs = try parseFrames(a, try h.aw.toOwnedSlice());
    const last = fs[fs.len - 1];
    try testing.expectEqualStrings("exited", frameType(last));
    const term = last.object.get("term").?;
    try testing.expectEqualStrings("signaled", term.object.get("kind").?.string);
    try testing.expectEqualStrings("SIGKILL", term.object.get("signal").?.string);
    try testing.expect(last.object.get("kill_reason") == null);
}

test "run：stdin_data 注入——cat 读到内容后 EOF" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var h: Harness = undefined;
    h.setup(a, testing.io, .{
        .id = 4,
        .argv = &.{"cat"},
        .stdin_data = "injected\n",
    });
    executor_run(&h);

    const fs = try parseFrames(a, try h.aw.toOwnedSlice());
    try testing.expectEqualStrings("injected\n", fs[1].object.get("data").?.string);
    try testing.expectEqual(@as(i64, 0), fs[2].object.get("term").?.object.get("code").?.integer);
}

test "run：pty 模式——slave 作 0/1/2（isatty 成立），stdin_data 经 master 注入（FR-5.2）" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var h: Harness = undefined;
    h.setup(a, testing.io, .{
        .id = 9,
        .argv = &.{ "sh", "-c", "test -t 0 && test -t 1 && test -t 2 && echo tty && read line && echo got:$line" },
        .stdin_data = "hi-pty\n",
        .pty = .{ .cols = 80, .rows = 24 },
    });
    h.task.pty = tty.open(.{ .cols = 80, .rows = 24 }) catch return error.SkipZigTest;
    executor_run(&h);

    const fs = try parseFrames(a, try h.aw.toOwnedSlice());
    var tty_seen = false;
    var got_seen = false;
    for (fs) |f| {
        if (!std.mem.eql(u8, frameType(f), "output")) continue;
        const d = f.object.get("data").?.string;
        // pty 输出 post-processing（ONLCR/echo）会把 \n 变 \r\n，用包含断言
        if (std.mem.indexOf(u8, d, "tty") != null) tty_seen = true;
        if (std.mem.indexOf(u8, d, "got:hi-pty") != null) got_seen = true;
    }
    try testing.expect(tty_seen); // 0/1/2 都是终端
    try testing.expect(got_seen); // stdin 经 master 到达子进程
    const last = fs[fs.len - 1];
    try testing.expectEqualStrings("exited", frameType(last));
    try testing.expectEqual(@as(i64, 0), last.object.get("term").?.object.get("code").?.integer);
}

test "run：pty 初始尺寸——子进程 stty size 读到打开时尺寸（FR-5.2）" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var h: Harness = undefined;
    h.setup(a, testing.io, .{
        .id = 10,
        .argv = &.{ "sh", "-c", "stty size" },
        .pty = .{ .cols = 200, .rows = 50 },
    });
    h.task.pty = tty.open(.{ .cols = 200, .rows = 50 }) catch return error.SkipZigTest;
    executor_run(&h);

    const fs = try parseFrames(a, try h.aw.toOwnedSlice());
    var size_seen = false;
    for (fs) |f| {
        if (!std.mem.eql(u8, frameType(f), "output")) continue;
        if (std.mem.indexOf(u8, f.object.get("data").?.string, "50 200") != null) size_seen = true;
    }
    try testing.expect(size_seen); // stty size 输出 "rows cols"
    const last = fs[fs.len - 1];
    try testing.expectEqual(@as(i64, 0), last.object.get("term").?.object.get("code").?.integer);
}

test "run：env 增量合并——覆盖请求键、保留基底键" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var h: Harness = undefined;
    h.setup(a, testing.io, .{
        .id = 5,
        .argv = &.{ "sh", "-c", "echo $WUKONG_T_A:$WUKONG_T_B" },
        .env = &.{.{ .key = "WUKONG_T_A", .value = "override" }},
    });
    try h.env_map.put("WUKONG_T_A", "base");
    try h.env_map.put("WUKONG_T_B", "kept");
    executor_run(&h);

    const fs = try parseFrames(a, try h.aw.toOwnedSlice());
    try testing.expectEqualStrings("override:kept\n", fs[1].object.get("data").?.string);
}

test "run：cwd 生效" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var h: Harness = undefined;
    h.setup(a, testing.io, .{
        .id = 6,
        .argv = &.{ "sh", "-c", "pwd" },
        .cwd = "/tmp",
    });
    executor_run(&h);

    const fs = try parseFrames(a, try h.aw.toOwnedSlice());
    try testing.expectEqualStrings("/tmp\n", fs[1].object.get("data").?.string);
}

test "run：二进制输出——非法 UTF-8 块整块 base64（§6）" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var h: Harness = undefined;
    h.setup(a, testing.io, .{ .id = 7, .argv = &.{ "sh", "-c", "printf '\\377\\376'" } });
    executor_run(&h);

    const fs = try parseFrames(a, try h.aw.toOwnedSlice());
    const out = fs[1];
    try testing.expectEqualStrings("base64", out.object.get("encoding").?.string);
    const dec = std.base64.standard.Decoder;
    const data = out.object.get("data").?.string;
    const raw = try a.alloc(u8, try dec.calcSizeForSlice(data));
    try dec.decode(raw, data);
    try testing.expectEqualSlices(u8, "\xff\xfe", raw);
}

test "run：超时升级击杀——kill_reason:timeout + SIGTERM（§11-6）" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var h: Harness = undefined;
    h.setup(a, testing.io, .{
        .id = 8,
        .argv = &.{ "sleep", "30" },
        .timeout_ms = 300,
        .grace_ms = 200,
    });
    executor_run(&h);

    const fs = try parseFrames(a, try h.aw.toOwnedSlice());
    const last = fs[fs.len - 1];
    try testing.expectEqualStrings("exited", frameType(last));
    const term = last.object.get("term").?;
    try testing.expectEqualStrings("signaled", term.object.get("kind").?.string);
    try testing.expectEqualStrings("SIGTERM", term.object.get("signal").?.string);
    try testing.expectEqualStrings("timeout", last.object.get("kill_reason").?.string);
    try testing.expect(last.object.get("duration_ms").?.integer >= 300);
}

test "run：驱动方 signal 精确转发——回执 + kill_reason:driver（§11-13）" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var h: Harness = undefined;
    h.setup(a, testing.io, .{ .id = 9, .argv = &.{ "sleep", "30" } });
    const th = try std.Thread.spawn(.{}, executor_run, .{&h});

    // 等 started 再下信号（上限 5s）
    var waited: usize = 0;
    while (std.mem.indexOf(u8, h.aw.written(), "\"type\":\"started\"") == null) {
        try testing.expect(waited < 1000);
        waited += 1;
        std.Io.sleep(testing.io, .fromMilliseconds(5), .awake) catch {};
    }
    h.ctrl.requested_sig.store(protocol.Sig.TERM.posixNumber(), .release);
    th.join();

    const fs = try parseFrames(a, try h.aw.toOwnedSlice());
    var saw_signaled = false;
    for (fs) |f| {
        if (std.mem.eql(u8, frameType(f), "signaled")) {
            saw_signaled = true;
            try testing.expectEqualStrings("SIGTERM", f.object.get("sig").?.string);
        }
    }
    try testing.expect(saw_signaled);
    const last = fs[fs.len - 1];
    try testing.expectEqualStrings("exited", frameType(last));
    const term = last.object.get("term").?;
    try testing.expectEqualStrings("signaled", term.object.get("kind").?.string);
    try testing.expectEqualStrings("SIGTERM", term.object.get("signal").?.string);
    try testing.expectEqualStrings("driver", last.object.get("kill_reason").?.string);
}

test "run：driver_gone 升级击杀 + 树无残留（§11-7/8）" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // 头进程带一个后台孙进程：TERM 杀 shell 后孙进程只能靠 pgid 树击杀收掉
    var h: Harness = undefined;
    h.setup(a, testing.io, .{
        .id = 10,
        .argv = &.{ "sh", "-c", "sleep 30 & sleep 30" },
        .grace_ms = 100,
    });
    const th = try std.Thread.spawn(.{}, executor_run, .{&h});

    var pid: i64 = 0;
    var waited: usize = 0;
    while (pid == 0) {
        try testing.expect(waited < 1000);
        waited += 1;
        const w = h.aw.written();
        if (std.mem.indexOf(u8, w, "\"type\":\"started\"") != null) {
            const fs = try parseFrames(a, w);
            pid = fs[0].object.get("pid").?.integer;
        }
        if (pid == 0) std.Io.sleep(testing.io, .fromMilliseconds(5), .awake) catch {};
    }
    h.ctrl.driver_gone.store(true, .release); // 模拟主线程 EOF 路径
    th.join();

    const fs = try parseFrames(a, try h.aw.toOwnedSlice());
    const last = fs[fs.len - 1];
    try testing.expectEqualStrings("exited", frameType(last));
    try testing.expectEqualStrings("driver_gone", last.object.get("kill_reason").?.string);

    // 无孤儿：整组回收后 kill(-pgid, 0) 必须报 SRCH（容忍收尸延迟，重试 1s）
    var gone = false;
    waited = 0;
    while (waited < 200) : (waited += 1) {
        posix.kill(@intCast(-pid), posix.SIG.INT) catch |err| switch (err) {
            error.ProcessNotFound => {
                gone = true;
                break;
            },
            else => {},
        };
        if (gone) break;
        std.Io.sleep(testing.io, .fromMilliseconds(5), .awake) catch {};
    }
    try testing.expect(gone);
}

test "run：spawn 失败——spawn_failed 错误帧，不发 exited（§9）" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var h: Harness = undefined;
    h.setup(a, testing.io, .{ .id = 11, .argv = &.{"wukong-no-such-bin-xyz"} });
    executor_run(&h);

    const fs = try parseFrames(a, try h.aw.toOwnedSlice());
    try testing.expectEqual(@as(usize, 1), fs.len);
    try testing.expectEqualStrings("error", frameType(fs[0]));
    try testing.expectEqualStrings("spawn_failed", fs[0].object.get("code").?.string);
    try testing.expect(h.ctrl.finished.load(.acquire));
}

/// 测试侧调用入口：与 worker 线程同体。
fn executor_run(h: *Harness) void {
    run(&h.task);
}
