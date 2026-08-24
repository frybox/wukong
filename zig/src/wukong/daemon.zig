// wukong 守护进程——生命周期与 IPC 连接处理（架构设计 §13.2/13.3）
//
// 拓扑：main 线程 = supervisor（启动看门狗 + exit-empty + kill_server 退出）；
// accept 线程阻塞 accept，每连接派生独立 handler 线程（detached）。
// 退出只经 std.process.exit：run 永不返回，run 栈帧中的 State/Server 常驻。
// 关键决策（M2.5 ①）：re-exec 而非 socketpair+double-fork（§13.8 刻意差异，
// 因 Zig 0.16 Threaded Io 引擎先于 main 构造，fork-after-threads 不安全）。
// M2.5 ⑤：shutdown（kill_server / SIGTERM）走 destroy-all 有界排干——向未
// 终结实例发 SIGTERM（实例走中断路径优雅收尾，含 haomao signal 帧击杀）→
// 等待 running_tasks 归零 → 超时强杀残留 → 退出；实例侧 PDEATHSIG 兜底
// daemon 被 SIGKILL/崩溃的死亡路径（§13.6 孤儿纪律收尾）。

const std = @import("std");
const Io = std.Io;
const posix = std.posix;
const builtin = @import("builtin");
const ipc = @import("ipc.zig");
const instance_proto = @import("instance_proto.zig");
const platform = @import("platform.zig");
const net = Io.net;

pub const startup_timeout_ms: u64 = 15_000; // 首连看门狗（无任何会话则退）
pub const exit_empty_grace_ms: u64 = 2_000; // exit-empty 空窗宽限（§13.2）
pub const poll_interval_ms: u64 = 100; // supervisor 轮询周期
pub const listen_backlog: u31 = 128; // 内核未 accept 队列上限
pub const destroy_grace_ms: u64 = 3_000; // destroy-all 等待实例排干的上限（§13.6）

const State = struct {
    io: Io,
    gpa: std.mem.Allocator,
    log: *Log,
    paths: platform.Paths,
    /// 已握手（live）连接数：exit-empty 的依据。
    active: std.atomic.Value(u32) = .init(0),
    /// 是否曾有客户端完成握手：启动看门狗与 exit-empty 的分界。
    ever_connected: std.atomic.Value(bool) = .init(false),
    /// kill_server / SIGTERM 置位：supervisor 走 destroy-all 后退出。
    shutdown: std.atomic.Value(bool) = .init(false),
    /// 任务登记表（Task 指针；daemon 生命周期内不释放）。
    tasks_mutex: Io.Mutex = .init,
    tasks: std.ArrayList(*Task) = .empty,
    /// 任务 id 分配器（单调递增）。
    next_task_id: std.atomic.Value(u64) = .init(1),
    /// 未终结（未 finalize）任务数：exit-empty 的额外闸门（§13.2）。
    running_tasks: std.atomic.Value(u32) = .init(0),
    /// 会话登记表（Session 指针；daemon 生命周期内不释放，§13.3）。
    sessions_mutex: Io.Mutex = .init,
    sessions: std.ArrayList(*Session) = .empty,
    /// 会话 id 分配器（默认会话 id=1，自 2 起分配）。
    next_session_id: std.atomic.Value(u64) = .init(1),
    /// daemon 环境快照：spawnTask 克隆后注入 WUKONG（实例与后代共享）。
    environ: *const std.process.Environ.Map,
};

/// 一个会话（§13.3）：会话级事件台账（跨任务共享）+ 多 client attach 拉取。
/// 生命周期 = daemon 生命周期：会话不随任务终结而释放（idle 会话也不保活
/// daemon——保活仅由 active/running_tasks 决定，见 supervise）。线程归属：
/// uplink 线程在 appendLedger 里追加（ledger_mutex），attach 流尾随读取（同锁，
/// 各自持有本地游标，无共享订阅者列表）。
const Session = struct {
    id: u64,
    /// 会话名，生命周期同 ledger_arena。
    name: []const u8,
    /// 台账 arena：会话事件原始行与 name 的生命周期。
    ledger_arena: std.heap.ArenaAllocator,
    ledger_mutex: Io.Mutex = .init,
    /// 会话级事件台账（seq 单调递增，跨任务，append-only）。
    ledger: std.ArrayList(SessionEvent),
    /// 下一条会话事件 seq（从 1 递增；events 计数 = next_seq - 1）。
    next_seq: std.atomic.Value(u64) = .init(1),
    /// 本会话累计派生任务数（spawnTask 登记后 +1）。
    task_count: std.atomic.Value(u64) = .init(0),

    const SessionEvent = struct {
        seq: u64,
        task_id: u64,
        raw: []const u8, // JSON 行，生命周期同 ledger_arena
    };
};

/// 一个 agent 实例任务（§13.4 任务对象）。
/// 生命周期 = daemon 生命周期：finalize 后仍留在登记表供 task_list/task_events
/// 查询；只回收子进程资源与上行 fd。线程归属：child 归 reaper 线程独占
/// （wait 恰好一次），ledger 归 uplink 线程 append（读方上锁），pid/uplink_fd
/// 在派生后不再改动（避开跨线程读写竞态）。
const Task = struct {
    id: u64,
    name: []const u8, // 快照，生命周期同 ledger_arena
    /// 派生时快照；task_kill / 日志用（不碰 child，避开与 reaper 竞态）
    pid: i64, // 派生时快照；task_kill / 日志用（不碰 child，避开与 reaper 竞态）
    child: std.process.Child,
    /// 所属会话（spawnTask 登记时固定；会话生命周期 ≥ 任务）。
    session: *Session,
    /// 上行 fd（daemon 端 socketpair 读端）。finalize 时关闭并置 -1。
    uplink_fd: i32,
    /// 台账 arena：事件原始行与 name 的生命周期。
    ledger_arena: std.heap.ArenaAllocator,
    /// 事件台账：seq 从 1 递增；uplink 线程 append，读方（task_events）上锁读。
    ledger: std.ArrayList(TaskEvent),
    /// 下一条事件 seq。
    seq: std.atomic.Value(u64) = .init(0),
    /// 三态收敛：exited（reaper 置位）/ drained（uplink EOF 置位）。
    /// 双真 → finalize 恰好一次（atomic exchange）。
    exited: std.atomic.Value(bool) = .init(false),
    drained: std.atomic.Value(bool) = .init(false),
    finalized: std.atomic.Value(bool) = .init(false),

    const TaskEvent = struct {
        seq: u64,
        raw: []const u8, // JSON 行（不含 '\n'），生命周期同 ledger_arena
    };

    /// 派生状态串：exited 且 drained → done，否则 running。
    fn state(self: *const Task) []const u8 {
        return if (self.exited.load(.acquire) and self.drained.load(.acquire)) "done" else "running";
    }
};

/// SIGTERM → shutdown 的全局入口（handler 拿不到栈上 State，用全局指针；
/// run 里 state 创建后立即赋值，封死"信号早于指针就位"的窗口）。
var g_state: ?*State = null;

/// SIGTERM handler（M2.5 ⑤）：置 shutdown，supervisor 收到即走 destroy-all。
/// 仅原子 store，async-signal-safe；不碰 IO/分配。
fn onSigterm(sig: posix.SIG) callconv(.c) void {
    _ = sig;
    if (g_state) |s| s.shutdown.store(true, .release);
}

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

    var state: State = .{ .io = io, .gpa = gpa, .log = &log, .paths = paths, .environ = root.environ_map };
    g_state = &state;
    // 默认会话（id=1）：task_spawn 未显式指定会话时归此（§13.3）。
    // daemon 生命周期内常驻；创建失败为致命路径（后续所有 spawn 都要用）。
    _ = createSession(&state, "default") catch {
        log.log("create default session failed", .{});
        return 3;
    };
    // SIGTERM（kill -TERM daemon）：置 shutdown → supervisor 走 destroy-all
    // 有界排干后退出（M2.5 ⑤）。先赋 g_state 再装 handler，封死信号早到窗口。
    if (builtin.os.tag != .windows) {
        const term: posix.Sigaction = .{
            .handler = .{ .handler = onSigterm },
            .mask = posix.sigemptyset(),
            .flags = 0,
        };
        posix.sigaction(posix.SIG.TERM, &term, null);
    }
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
            s.log.log("exit: shutdown (kill_server / SIGTERM)", .{});
            destroyAll(s);
            s.log.log("exit: destroy-all done", .{});
            std.process.exit(0);
        }
        const now = Io.Timestamp.now(io, .awake);
        if (s.ever_connected.load(.acquire)) {
            // exit-empty：无 live 连接 且 无未终结任务，持续空窗宽限（§13.2）。
            if (s.active.load(.acquire) == 0 and s.running_tasks.load(.acquire) == 0) {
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

/// destroy-all（§13.6，M2.5 ⑤）：shutdown（kill_server / SIGTERM）时的有界
/// 排干——向未终结实例发 SIGTERM（实例走 M2.5 ④ 中断路径优雅收尾：工具经
/// haomao signal 帧击杀并排干）→ 有界等待 running_tasks 归零（reaper/uplink
/// 收敛 finalize）→ 超时对残留强杀 SIGKILL（KILL 不可忽略）→ 返回。
/// 直接子进程（llama-server / 递归实例，阶段 3）届时同款登记/强杀。
fn destroyAll(s: *State) void {
    // 快照未终结任务并逐个 SIGTERM（锁外发信号，不占 tasks_mutex）。
    var targets: std.ArrayList(*Task) = .empty;
    defer targets.deinit(s.gpa);
    s.tasks_mutex.lockUncancelable(s.io);
    for (s.tasks.items) |t| {
        if (!t.finalized.load(.acquire)) targets.append(s.gpa, t) catch {};
    }
    s.tasks_mutex.unlock(s.io);
    for (targets.items) |t| {
        if (!t.exited.load(.acquire)) {
            platform.killPid(t.pid, .TERM) catch {};
            s.log.log("destroy: task {d} SIGTERM", .{t.id});
        }
    }
    // 有界等待：实例收尾（含 haomao 排干）→ 退出 → reaper/uplink 收敛 finalize。
    const started = Io.Timestamp.now(s.io, .awake);
    while (s.running_tasks.load(.acquire) != 0) {
        if (msSince(started, Io.Timestamp.now(s.io, .awake)) >= destroy_grace_ms) break;
        Io.sleep(s.io, .fromMilliseconds(poll_interval_ms), .awake) catch {};
    }
    // 超时强杀残留（KILL 即刻生效；给 reaper 一点收尾时间再返回）。
    var stragglers: usize = 0;
    s.tasks_mutex.lockUncancelable(s.io);
    for (s.tasks.items) |t| {
        if (!t.finalized.load(.acquire)) {
            platform.killPid(t.pid, .KILL) catch {};
            stragglers += 1;
        }
    }
    s.tasks_mutex.unlock(s.io);
    if (stragglers > 0) {
        s.log.log("destroy: force-killed {d} stragglers", .{stragglers});
        Io.sleep(s.io, .fromMilliseconds(200), .awake) catch {};
    }
    s.log.log("destroy: all tasks drained (stragglers={d})", .{stragglers});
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

// ============================================================
// 任务（agent 实例）生命周期（§13.4）
// ============================================================

/// 派生一个 agent 实例任务：socketpair 传上行 fd（子端清 CLOEXEC 随 spawn
/// fork+exec 继承，见 spawnPosix：fork 后仅 dup2 stdio 与 prog_fileno，不关
/// 其他 fd），daemon 端登记并起 uplink/reaper 两线程。cmd 非空时透传给
/// 实例（`--cmd=<shell>`，实例驱动 haomao 真实执行，M2.5 ③）。session 为
/// 目标会话（事件入其台账，WUKONG env 注入会话 id）。返回已登记的 *Task；
/// 任何失败路径回滚登记与 running_tasks，不留 stuck 任务阻塞 exit-empty。
fn spawnTask(s: *State, name: []const u8, cmd: ?[]const u8, session: *Session) !*Task {
    const task = try s.gpa.create(Task);
    errdefer s.gpa.destroy(task);
    task.* = .{
        .id = s.next_task_id.fetchAdd(1, .acq_rel),
        .name = undefined,
        .pid = 0,
        .child = undefined,
        .session = session,
        .uplink_fd = -1,
        .ledger_arena = .init(s.gpa),
        .ledger = .empty,
    };
    errdefer task.ledger_arena.deinit();
    const a = task.ledger_arena.allocator();
    task.name = try a.dupe(u8, name);

    // socketpair：daemon 端（fds[0]）保持 CLOEXEC 不泄入后续实例；子端清
    // CLOEXEC 后随 spawn 继承给实例进程。
    var fds: [2]i32 = undefined;
    try platform.socketpair(&fds);
    var child_closed = false;
    errdefer {
        platform.closeFd(fds[0]);
        if (!child_closed) platform.closeFd(fds[1]);
    }
    try platform.clearCloexec(fds[1]);
    task.uplink_fd = fds[0];

    // 运行时拼接 argv（fork 前全部落账在任务 arena，生命周期随任务）。
    // 路径必须是绝对路径（spawn 的 argv[0] 含 '/' 才不走 PATH）。
    const exe = try platform.selfExePath(a); // 直接落账在任务 arena
    const uplink_arg = try std.fmt.allocPrint(a, "--uplink-fd={d}", .{fds[1]});
    const task_arg = try std.fmt.allocPrint(a, "--task-id={d}", .{task.id});
    const cmd_arg: ?[]const u8 = if (cmd) |c| try std.fmt.allocPrint(a, "--cmd={s}", .{c}) else null;
    const has_cmd: usize = if (cmd_arg != null) 1 else 0;
    const argv = try a.alloc([]const u8, 4 + has_cmd);
    argv[0] = exe;
    argv[1] = "--internal-instance";
    argv[2] = uplink_arg;
    argv[3] = task_arg;
    if (cmd_arg) |ca| argv[4] = ca;

    // WUKONG env：通知实例（及其后代 haomao→bash，因实例不重设 env 而继承）
    // 所在 socket / daemon pid / 会话 id，供 client 侧嵌套识别与任务归属
    // （§13.3）。克隆 daemon 环境 + 注入，spawn 拷贝进子进程后即可释放。
    var env_map = std.process.Environ.Map.clone(s.environ, s.gpa) catch |e| return e;
    defer env_map.deinit();
    const wukong_val = try std.fmt.allocPrint(a, "{s},{d},{d}", .{ s.paths.socket, platform.pid(), session.id });
    try env_map.put("WUKONG", wukong_val);

    const child = std.process.spawn(s.io, .{
        .argv = argv,
        .stdin = .ignore,
        .stdout = .ignore,
        .stderr = .ignore,
        .environ_map = &env_map,
    }) catch |e| return e; // spawn 失败无子进程：errdefer 关双端
    task.child = child;
    task.pid = @intCast(child.id.?);
    platform.closeFd(fds[1]); // 子端已随 exec 继承，daemon 侧释放
    child_closed = true;

    // 登记：此后任务对 task_list/task_events 可见。线程派生失败 = 病态路径：
    // 杀子进程并回滚登记与 running_tasks。
    s.tasks_mutex.lockUncancelable(s.io);
    s.tasks.append(s.gpa, task) catch |e| {
        s.tasks_mutex.unlock(s.io);
        platform.killPid(task.pid, .TERM) catch {};
        return e;
    };
    s.tasks_mutex.unlock(s.io);
    _ = s.running_tasks.fetchAdd(1, .acq_rel);
    _ = session.task_count.fetchAdd(1, .acq_rel);

    const uplink_th = std.Thread.spawn(.{}, uplinkLoop, .{ s, task }) catch |e| {
        s.log.log("task {d}: uplink thread spawn failed", .{task.id});
        platform.killPid(task.pid, .TERM) catch {};
        unregisterTask(s, task);
        _ = s.running_tasks.fetchSub(1, .acq_rel);
        return e;
    };
    uplink_th.detach();
    const reaper_th = std.Thread.spawn(.{}, reaperLoop, .{ s, task }) catch |e| {
        s.log.log("task {d}: reaper thread spawn failed", .{task.id});
        platform.killPid(task.pid, .TERM) catch {};
        unregisterTask(s, task);
        _ = s.running_tasks.fetchSub(1, .acq_rel);
        return e;
    };
    reaper_th.detach();

    s.log.log("task {d} spawned name={s} cmd={s} pid={d} session={d}", .{ task.id, task.name, cmd orelse "", task.pid, session.id });
    return task;
}

fn unregisterTask(s: *State, task: *Task) void {
    s.tasks_mutex.lockUncancelable(s.io);
    for (s.tasks.items, 0..) |t, i| {
        if (t == task) {
            _ = s.tasks.orderedRemove(i);
            break;
        }
    }
    s.tasks_mutex.unlock(s.io);
}

fn findTask(s: *State, task_id: u64) ?*Task {
    s.tasks_mutex.lockUncancelable(s.io);
    defer s.tasks_mutex.unlock(s.io);
    return findTaskLocked(s, task_id);
}

fn findTaskLocked(s: *State, task_id: u64) ?*Task {
    for (s.tasks.items) |t| {
        if (t.id == task_id) return t;
    }
    return null;
}

/// 创建并登记一个会话（id 由 next_session_id 分配；name 抄入会话 arena）。
fn createSession(s: *State, name: []const u8) !*Session {
    const session = try s.gpa.create(Session);
    errdefer s.gpa.destroy(session);
    session.* = .{
        .id = s.next_session_id.fetchAdd(1, .acq_rel),
        .name = undefined,
        .ledger_arena = .init(s.gpa),
        .ledger = .empty,
    };
    errdefer session.ledger_arena.deinit();
    const a = session.ledger_arena.allocator();
    session.name = try a.dupe(u8, name);

    s.sessions_mutex.lockUncancelable(s.io);
    defer s.sessions_mutex.unlock(s.io);
    s.sessions.append(s.gpa, session) catch |e| return e;
    return session;
}

fn findSession(s: *State, session_id: u64) ?*Session {
    s.sessions_mutex.lockUncancelable(s.io);
    defer s.sessions_mutex.unlock(s.io);
    for (s.sessions.items) |sess| {
        if (sess.id == session_id) return sess;
    }
    return null;
}

/// 会话列表快照（应答结构随连接 arena，连接结束即释放）。
fn snapshotSessions(s: *State, a: std.mem.Allocator) ![]ipc.SessionSummary {
    s.sessions_mutex.lockUncancelable(s.io);
    defer s.sessions_mutex.unlock(s.io);
    const sessions = try a.alloc(ipc.SessionSummary, s.sessions.items.len);
    for (s.sessions.items, 0..) |sess, i| {
        sessions[i] = .{
            .session_id = sess.id,
            .name = sess.name,
            .tasks = sess.task_count.load(.acquire),
            .events = sess.next_seq.load(.acquire) - 1,
        };
    }
    return sessions;
}

/// 上行消费线程：读实例上报的 JSONL 事件 → 校验（拒脏帧）→ 抄入台账。
/// EOF/读错误（实例退出或被 kill 后对端关闭）→ 置 drained → 收敛三态。
fn uplinkLoop(s: *State, task: *Task) void {
    const buf = s.gpa.alloc(u8, instance_proto.max_line_bytes + 1) catch {
        s.log.log("task {d}: uplink buffer alloc failed", .{task.id});
        markDrained(s, task);
        return;
    };
    defer s.gpa.free(buf);
    // 校验用 arena：每帧后 reset 收回（不随事件数线性增长）。
    var varena: std.heap.ArenaAllocator = .init(s.gpa);
    defer varena.deinit();
    const va = varena.allocator();

    // fd → net.Stream（地址字段仅占位；Reader 只读 socket.handle）
    const stream = net.Stream{ .socket = .{ .handle = task.uplink_fd, .address = .{ .ip4 = .loopback(0) } } };
    var fr: net.Stream.Reader = .init(stream, s.io, buf);
    while (true) {
        const line = fr.interface.takeDelimiter('\n') catch {
            markDrained(s, task);
            return;
        } orelse {
            markDrained(s, task);
            return;
        };
        if (line.len == 0) continue;
        // 校验并丢弃脏帧（不向实例回帧——实例不读，只能吞掉）。
        _ = instance_proto.parseEvent(va, line) catch continue;
        appendLedger(s, task, line);
        _ = varena.reset(.retain_capacity);
    }
}

/// 抄一条事件入台账；OOM 丢事件（台账尽力而为，不阻塞上行）。
/// 任务台账（tasks_mutex）与会话台账（session.ledger_mutex）双写；
/// 两把锁独立、绝不嵌套（先任务后会话，各自锁完即放）→ 无死锁。
fn appendLedger(s: *State, task: *Task, line: []const u8) void {
    const a = task.ledger_arena.allocator();
    const raw = a.dupe(u8, line) catch return;
    const seq = task.seq.fetchAdd(1, .acq_rel) + 1;
    s.tasks_mutex.lockUncancelable(s.io);
    task.ledger.append(s.gpa, .{ .seq = seq, .raw = raw }) catch {
        s.tasks_mutex.unlock(s.io);
        return;
    };
    s.tasks_mutex.unlock(s.io);

    // 会话台账：raw 抄入会话 arena（任务终结后会话台账独立存活，供回放）。
    const sa = task.session.ledger_arena.allocator();
    const sraw = sa.dupe(u8, line) catch return;
    const sseq = task.session.next_seq.fetchAdd(1, .acq_rel);
    task.session.ledger_mutex.lockUncancelable(s.io);
    task.session.ledger.append(s.gpa, .{ .seq = sseq, .task_id = task.id, .raw = sraw }) catch {
        task.session.ledger_mutex.unlock(s.io);
        return;
    };
    task.session.ledger_mutex.unlock(s.io);
}

fn markDrained(s: *State, task: *Task) void {
    task.drained.store(true, .release);
    checkFinalize(s, task);
}

/// 收割线程：等待实例进程退出 → 置 exited → 收敛三态。wait 只在本线程调用
/// （恰好一次），与 task_kill 的 killPid（只管发信号）互不冲突。
fn reaperLoop(s: *State, task: *Task) void {
    const term = task.child.wait(s.io) catch |e| {
        s.log.log("task {d}: wait failed {s}", .{ task.id, @errorName(e) });
        task.exited.store(true, .release); // 病态：仍视为已退出，避免永久 running
        checkFinalize(s, task);
        return;
    };
    const code: u32 = switch (term) {
        .exited => |c| c,
        .signal => |sig| 128 + @intFromEnum(sig),
        .stopped => |sig| 128 + @intFromEnum(sig),
        .unknown => |c| c,
    };
    s.log.log("task {d} exited pid={d} code={d}", .{ task.id, task.pid, code });
    task.exited.store(true, .release);
    checkFinalize(s, task);
}

/// 三态收敛：exited 与 drained 双真 → finalize 恰好一次（atomic exchange）。
/// finalize：关上行 fd、running_tasks-1。任务/台账保留供后续查询。
fn checkFinalize(s: *State, task: *Task) void {
    if (!(task.exited.load(.acquire) and task.drained.load(.acquire))) return;
    if (task.finalized.swap(true, .acq_rel)) return; // 已 finalize
    platform.closeFd(task.uplink_fd);
    task.uplink_fd = -1;
    _ = s.running_tasks.fetchSub(1, .acq_rel);
    s.log.log("task {d} finalized", .{task.id});
}

/// 任务列表快照（应答结构随连接 arena，连接结束即释放）。
fn snapshotTasks(s: *State, a: std.mem.Allocator) ![]ipc.TaskSummary {
    s.tasks_mutex.lockUncancelable(s.io);
    defer s.tasks_mutex.unlock(s.io);
    const tasks = try a.alloc(ipc.TaskSummary, s.tasks.items.len);
    for (s.tasks.items, 0..) |t, i| {
        tasks[i] = .{
            .task_id = t.id,
            .name = t.name,
            .state = t.state(),
            .session_id = t.session.id,
            .pid = t.pid,
            .events = t.seq.load(.acquire),
            .exited = t.exited.load(.acquire),
            .drained = t.drained.load(.acquire),
        };
    }
    return tasks;
}

/// 事件回放快照：seq > since 的事件（since=0 为全量）。task 不存在 → NotFound。
fn snapshotEvents(s: *State, a: std.mem.Allocator, task_id: u64, since: u64) ![]ipc.EventView {
    s.tasks_mutex.lockUncancelable(s.io);
    defer s.tasks_mutex.unlock(s.io);
    const task = findTaskLocked(s, task_id) orelse return error.NotFound;
    var count: usize = 0;
    for (task.ledger.items) |ev| {
        if (ev.seq > since) count += 1;
    }
    const events = try a.alloc(ipc.EventView, count);
    var idx: usize = 0;
    for (task.ledger.items) |ev| {
        if (ev.seq <= since) continue;
        // 台账原始行已在上行侧校验；此处解析失败仅防御（置空对象占位）。
        const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, ev.raw, .{}) catch std.json.Value{ .object = .{} };
        events[idx] = .{ .seq = ev.seq, .event = parsed };
        idx += 1;
    }
    return events;
}

/// 连接 handler：读首帧（先读后鉴权，见下）→ SO_PEERCRED 同 uid 鉴权（§13.3）
/// → 首帧必须是 hello → 后续帧循环（info/kill_server/task_*）。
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
            .task_spawn => |t| {
                // 目标会话：显式 id → 查表（不存在报错）；缺省 → 默认会话。
                const session: *Session = if (t.session_id) |sid|
                    findSession(s, sid) orelse {
                        sendErr(&fw, a, t.id, "session_not_found", "no such session");
                        continue;
                    }
                else
                    findSession(s, 1) orelse {
                        sendErr(&fw, a, t.id, "session_not_found", "no such session");
                        continue;
                    };
                const task = spawnTask(s, t.name, t.cmd, session) catch |e| {
                    sendErr(&fw, a, t.id, "spawn_failed", @errorName(e));
                    continue;
                };
                const resp = ipc.responseLine(a, .{ .task_spawned = .{ .id = t.id, .task_id = task.id } }) catch {
                    s.log.log("task_spawned serialize failed", .{});
                    return;
                };
                sendLine(&fw, resp);
            },
            .task_list => |t| {
                const tasks = snapshotTasks(s, a) catch {
                    sendErr(&fw, a, t.id, "oom", "cannot build task list");
                    continue;
                };
                const resp = ipc.responseLine(a, .{ .task_list_ok = .{ .id = t.id, .tasks = tasks } }) catch {
                    s.log.log("task_list_ok serialize failed", .{});
                    return;
                };
                sendLine(&fw, resp);
            },
            .task_events => |t| {
                const events = snapshotEvents(s, a, t.task_id, t.since) catch |e| switch (e) {
                    error.NotFound => {
                        sendErr(&fw, a, t.id, "task_not_found", "no such task");
                        continue;
                    },
                    else => {
                        sendErr(&fw, a, t.id, "oom", "cannot build event list");
                        continue;
                    },
                };
                const resp = ipc.responseLine(a, .{ .task_events_ok = .{ .id = t.id, .task_id = t.task_id, .events = events } }) catch {
                    s.log.log("task_events_ok serialize failed", .{});
                    return;
                };
                sendLine(&fw, resp);
            },
            .task_kill => |t| {
                const task = findTask(s, t.task_id) orelse {
                    sendErr(&fw, a, t.id, "task_not_found", "no such task");
                    continue;
                };
                // 只发信号不 wait（收割归 reaper 线程），规避跨线程共享 fd 竞态。
                if (!task.exited.load(.acquire)) {
                    platform.killPid(task.pid, .TERM) catch |e| {
                        sendErr(&fw, a, t.id, "kill_failed", @errorName(e));
                        continue;
                    };
                }
                const resp = ipc.responseLine(a, .{ .task_killed = .{ .id = t.id, .task_id = t.task_id } }) catch {
                    s.log.log("task_killed serialize failed", .{});
                    return;
                };
                sendLine(&fw, resp);
            },
            .session_list => |sl| {
                const sessions = snapshotSessions(s, a) catch {
                    sendErr(&fw, a, sl.id, "oom", "cannot build session list");
                    continue;
                };
                const resp = ipc.responseLine(a, .{ .session_list_ok = .{ .id = sl.id, .sessions = sessions } }) catch {
                    s.log.log("session_list_ok serialize failed", .{});
                    return;
                };
                sendLine(&fw, resp);
            },
            .session_create => |sc| {
                if (sc.name.len == 0) {
                    sendErr(&fw, a, sc.id, "invalid_params", "session name must not be empty");
                    continue;
                }
                const session = createSession(s, sc.name) catch {
                    sendErr(&fw, a, sc.id, "create_failed", "cannot create session");
                    continue;
                };
                s.log.log("session {d} created name={s}", .{ session.id, session.name });
                const resp = ipc.responseLine(a, .{ .session_created = .{ .id = sc.id, .session_id = session.id } }) catch {
                    s.log.log("session_created serialize failed", .{});
                    return;
                };
                sendLine(&fw, resp);
            },
            .attach => |at| {
                const session = findSession(s, at.session_id) orelse {
                    sendErr(&fw, a, at.id, "session_not_found", "no such session");
                    continue;
                };
                const resp = ipc.responseLine(a, .{ .attach_ok = .{ .id = at.id, .session_id = session.id } }) catch {
                    s.log.log("attach_ok serialize failed", .{});
                    return;
                };
                sendLine(&fw, resp);
                // attach 流：回放 seq>since + 实时推送，直到 detach（回到请求
                // 循环）或对端关闭（连接级结束）。期间本连接处于 attach 模式，
                // 只接受 detach 帧。
                if (!attachLoop(s, stream, &fr, &fw, session, at.since)) return;
                continue;
            },
            .detach => |d| {
                // 非 attach 模式下的 detach：无会话可分离，行级报错。
                sendErr(&fw, a, d.id, "not_attached", "detach outside attach mode");
                continue;
            },
        }
    }
}

/// attach 流（§13.3）：先回放 seq>since 的会话事件，再实时尾随推送，直到
/// 收到 detach（返回 true，回到请求循环）或对端关闭/读错（返回 false）。
/// 拉取模型：多 client 各自持有本地游标 next_seq，从共享会话台账拉取 →
/// 无订阅者列表、无跨线程写 socket、天然背压。poll 节拍兼顾 detach 响应
/// 与事件推送；写 socket 不持台账锁（慢客户端不阻塞事件生产者）。
fn attachLoop(
    s: *State,
    stream: net.Stream,
    fr: *net.Stream.Reader,
    fw: *net.Stream.Writer,
    session: *Session,
    since: u64,
) bool {
    var arena: std.heap.ArenaAllocator = .init(s.gpa);
    defer arena.deinit();
    const a = arena.allocator();

    // 回放：锁内快照 seq>since 的事件帧到连接 arena（帧自包含），解锁后
    // 统一发送。回放期间新追加事件 seq 更高，由实时段游标接续 → 无缝无重复。
    var replay: std.ArrayList([]const u8) = .empty;
    defer replay.deinit(a);
    var max_sent: u64 = since;
    {
        session.ledger_mutex.lockUncancelable(s.io);
        for (session.ledger.items) |ev| {
            if (ev.seq <= since) continue;
            const line = eventFrame(a, ev.seq, ev.task_id, ev.raw) catch break;
            replay.append(a, line) catch break;
            max_sent = ev.seq;
        }
        session.ledger_mutex.unlock(s.io);
    }
    for (replay.items) |line| sendLine(fw, line);
    // 回放段结束标记：client 据此从"只读 socket 展示回放"切到实时段（§13.3）。
    const rd = ipc.responseLine(a, .{ .replay_done = .{ .id = 1, .session_id = session.id } }) catch return false;
    sendLine(fw, rd);

    // 实时：本地游标从回放末尾继续；scan_from 记住已扫描到的台账位置，
    // 避免每节拍从头扫（摊销 O(总事件)）。
    var next_seq: u64 = max_sent + 1;
    var scan_from: usize = 0;
    var pfd = [_]posix.pollfd{ .{ .fd = stream.socket.handle, .events = posix.POLL.IN, .revents = 0 } };
    while (true) {
        _ = arena.reset(.retain_capacity);
        // 用户态缓冲残留（如 attach 后紧接的 detach 已被 readFrame 读入
        // fr 缓冲）必须优先处理：poll 只对内核新数据唤醒，残留帧会滞留。
        const buffered = fr.interface.end - fr.interface.seek;
        const rc: usize = if (buffered > 0)
            1
        else
            posix.poll(&pfd, @intCast(poll_interval_ms)) catch return false;
        if (rc > 0) {
            const line = readFrame(fr, fw, a) orelse return false; // EOF/读错
            if (line.len == 0) continue;
            const req = ipc.parseRequest(a, line) catch |e| switch (e) {
                error.ParseError, error.OutOfMemory => return false, // 连接级
                else => {
                    sendErr(fw, a, null, "invalid_params", "malformed frame while attached");
                    continue;
                },
            };
            switch (req) {
                .detach => |d| {
                    const resp = ipc.responseLine(a, .{ .detach_ok = .{ .id = d.id, .session_id = session.id } }) catch return false;
                    sendLine(fw, resp);
                    return true;
                },
                else => {
                    sendErr(fw, a, null, "in_attach", "only detach allowed while attached");
                    continue;
                },
            }
        }
        // 超时：尾随会话台账，推送 seq>=next_seq 的新事件。锁内只读台账并
        // 构建帧，写 socket 在锁外（见函数头注释）。
        session.ledger_mutex.lockUncancelable(s.io);
        var i = scan_from;
        while (i < session.ledger.items.len) : (i += 1) {
            const ev = session.ledger.items[i];
            if (ev.seq < next_seq) continue;
            const line = eventFrame(a, ev.seq, ev.task_id, ev.raw) catch break;
            session.ledger_mutex.unlock(s.io); // 写 socket 不持台账锁
            sendLine(fw, line);
            next_seq = ev.seq + 1;
            session.ledger_mutex.lockUncancelable(s.io);
        }
        session.ledger_mutex.unlock(s.io);
        scan_from = i;
    }
}

/// 会话事件帧：{"type":"event","seq":N,"task_id":M,"event":<原始事件 JSON>}。
/// raw 已在上行侧校验为合法 JSON 对象，直接内嵌即合法帧；格式与
/// ipc.responseLine(.event) 等价（本处避免每帧 parse+re-stringify）。
fn eventFrame(a: std.mem.Allocator, seq: u64, task_id: u64, raw: []const u8) ![]u8 {
    return std.fmt.allocPrint(a, "{{\"type\":\"event\",\"seq\":{d},\"task_id\":{d},\"event\":{s}}}", .{ seq, task_id, raw });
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
    _ = @import("instance_proto.zig");
}
