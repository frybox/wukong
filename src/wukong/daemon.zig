// wukong 守护进程——单线程事件循环（架构设计 §13.2/13.3/13.5）
//
// M2.5 ⑦：从多线程（accept/handler/uplink/reaper 线程 + Io.Mutex/原子）改为
// 单线程、无锁事件循环（§13.5：命令在 I/O 批次之间对一致状态执行，无锁）。
// 每轮：构建 pollfd 集合 → poll 等待 → accept → 连接/任务上行消费 → 收尸 →
// attach 实时推送 → 排空输出 → destroy 步进 → 清理关闭连接 → 退出检查。
// 退出只经 std.process.exit：run 永不返回，run 栈帧中的 State 常驻。
// 关键决策（M2.5 ①）：re-exec 而非 socketpair+double-fork（§13.8 刻意差异，
// 因 Zig 0.16 Threaded Io 引擎先于 main 构造，fork-after-threads 不安全）。
// M2.5 ⑤：shutdown（kill_server / SIGTERM）走 destroy-all 有界排干——向未
// 终结实例发 SIGTERM（实例走中断路径优雅收尾，含 haomao signal 帧击杀）→
// 等待 running_tasks 归零 → 超时强杀残留 → 退出；实例侧 PDEATHSIG 兜底
// daemon 被 SIGKILL/崩溃的死亡路径（§13.6 孤儿纪律收尾）。
// 单线程纪律：唯一跨线程共享是 shutdown 原子（SIGTERM handler 写、事件循环
// 读）；其余状态全部单线程内访问，无锁。io 仅用于派生（spawnPosix 纯
// fork+exec，无事件循环登记）与时钟（Io.Timestamp.now，非阻塞）。

const std = @import("std");
const Io = std.Io;
const posix = std.posix;
const builtin = @import("builtin");
const ipc = @import("ipc.zig");
const hardware = @import("hardware.zig");
const instance_proto = @import("instance_proto.zig");
const platform = @import("platform.zig");
// 命名 houtou_mod：spawnTask 参数名 `houtou`（--houtou=<url> 透传）会遮蔽顶层导入。
const houtou_mod = @import("houtou.zig");
const model_mod = @import("model.zig");

pub const startup_timeout_ms: u64 = 15_000; // 首连看门狗（无任何会话则退）
pub const exit_empty_grace_ms: u64 = 2_000; // exit-empty 空窗宽限（§13.2）
pub const poll_interval_ms: u64 = 100; // 事件循环轮询周期
pub const listen_backlog: u32 = 128; // 内核未 accept 队列上限
pub const destroy_grace_ms: u64 = 3_000; // destroy-all 等待实例排干的上限（§13.6）
pub const destroy_kill_extra_ms: u64 = 200; // 强杀后再宽限 reaper 收尾
/// 猴头监管常量（FR-2，M1c）：健康轮询节流 / 崩溃重启间隔 / 就绪等待预算。
pub const houtou_health_interval_ms: u64 = 1_000;
pub const houtou_restart_backoff_ms: u64 = 200;
pub const houtou_health_timeout_ms: u64 = 1_000;
/// 真实自研猴头后端（FR-2 扩展）：n_ctx 缺省上下文（自研 `houtou` -c）。
pub const real_houtou_default_n_ctx: u64 = 2048;

/// 连接/任务/轮询上限（单线程事件循环的静态配额，pollfd 数组定长）。
pub const max_conns: usize = 256; // 同时在连上限（超出即接受即关）
pub const conn_obuf_cap: usize = 16 * 1024 * 1024; // 单连接输出缓冲上限
pub const read_round_cap: usize = 1024 * 1024; // 每轮每 fd 读限额
pub const max_tasks: usize = 256; // 未终结任务上限（spawn 拒绝）
pub const max_pollfds: usize = max_conns + 1 + max_tasks; // 监听 + 连接 + 任务

/// 连接阶段（§13.3）：first=首帧（必须 hello）/ requests=常规请求 /
/// attached=attach 态（只收 detach，事件由 pushAttaches 实时推送）。
const Phase = enum { first, requests, attached };

/// 一个 client 连接（§13.3）。生命周期 = 连接存续：closeConn 标记 closed，
/// 每轮末尾 reapConns 释放（arena/rbuf/obuf/Conn）。
const Conn = struct {
    fd: i32,
    /// 连接级应答 arena：每轮 reset，行数据 appendSend 抄入 obuf 后即可弃。
    arena: std.heap.ArenaAllocator,
    /// 读缓冲（可增长）+ 已消费偏移 rstart（每轮全量消费并压缩）。
    rbuf: std.ArrayList(u8) = .empty,
    rstart: usize = 0,
    /// 输出缓冲 + 已排空偏移 obuf_start（非阻塞写，EAGAIN 留到下轮 POLL.OUT）。
    obuf: std.ArrayList(u8) = .empty,
    obuf_start: usize = 0,
    phase: Phase = .first,
    /// 本 fd 本轮已读字节（read_round_cap 限额，每轮重置）。
    round_read: usize = 0,
    closed: bool = false,
    /// attach 态：目标会话与本地游标（回放末尾起，pushAttaches 接续）。
    attach_session: ?*Session = null,
    attach_next_seq: u64 = 0,
    attach_scan_from: usize = 0,
};

/// 一个 agent 实例任务（§13.4 任务对象）。
/// 生命周期 = daemon 生命周期：finalize 后仍留在登记表供 task_list/task_events
/// 查询；只回收子进程资源与上行 fd。单线程内：上行读在 taskLoop 消费，收割
/// 在 reaperStep（waitpid W.NOHANG，恰好一次），无跨线程共享。
const Task = struct {
    id: u64,
    name: []const u8, // 快照，生命周期同 ledger_arena
    /// 派生时快照；task_kill / 收割 / 日志用。
    pid: i64,
    /// 所属会话（spawnTask 登记时固定；会话生命周期 ≥ 任务）。
    session: *Session,
    /// 上行 fd（daemon 端 socketpair 读端）。finalize 时关闭并置 -1。
    uplink_fd: i32,
    /// 台账 arena：事件原始行与 name 的生命周期。
    ledger_arena: std.heap.ArenaAllocator,
    /// 事件台账：seq 从 1 递增；taskLoop 消费 append，读方（task_events）同线程。
    ledger: std.ArrayList(TaskEvent),
    /// 上行读缓冲（同 Conn.rbuf 语义）。
    rbuf: std.ArrayList(u8) = .empty,
    rstart: usize = 0,
    round_read: usize = 0,
    /// 下一条事件 seq（也是事件计数）。
    seq: u64 = 0,
    /// 三态收敛：exited（reaperStep 置位）/ drained（上行 EOF 置位）。
    /// 双真 → finalize 恰好一次。
    exited: bool = false,
    drained: bool = false,
    finalized: bool = false,
    /// 嵌套归属（阶段 3 nested wukong）：父任务 id（0 = 独立任务）。
    /// spawn 时由 WUKONG env 携带的 task id 落账；父任务须已存在。
    parent_id: u64 = 0,
    /// 资源记账：直接子任务数 / 子树累计派生数（不含自身）/ 子树当前
    /// 未终结任务数。spawn 时沿祖先链 +1，finalize 时沿祖先链减
    /// subtree_running（descendants/children 为累计只增不减）。
    children: u64 = 0,
    descendants: u64 = 0,
    subtree_running: u64 = 0,
    /// 资源记账（阶段 4 FR-7.4）：启动打点（spawn 成功即记）；reaperStep 用
    /// wait4/rusage 采集 CPU/RSS 与退出码（exit_code），wall_ms 在退出时冻结，
    /// 运行中由 snapshotTasks 实时累计。
    started_at: Io.Timestamp = .zero,
    cpu_ms: u64 = 0,
    rss_kb: u64 = 0,
    wall_ms: u64 = 0,
    exit_code: ?u32 = null,

    const TaskEvent = struct {
        seq: u64,
        raw: []const u8, // JSON 行（不含 '\n'），生命周期同 ledger_arena
    };

    /// 派生状态串：exited 且 drained → done，否则 running。
    fn state(self: *const Task) []const u8 {
        return if (self.exited and self.drained) "done" else "running";
    }
};

/// 一个会话（§13.3）：会话级事件台账（跨任务共享）+ 多 client attach 拉取。
/// 生命周期 = daemon 生命周期：会话不随任务终结而释放。单线程内：taskLoop
/// 在 appendLedger 里追加，attach 连接在 pushAttaches 里从各自游标拉取。
const Session = struct {
    id: u64,
    /// 会话名，生命周期同 ledger_arena。
    name: []const u8,
    /// 台账 arena：会话事件原始行与 name 的生命周期。
    ledger_arena: std.heap.ArenaAllocator,
    /// 会话级事件台账（seq 单调递增，跨任务，append-only）。
    ledger: std.ArrayList(SessionEvent),
    /// 下一条会话事件 seq（从 1 递增；events 计数 = next_seq - 1）。
    next_seq: u64 = 1,
    /// 本会话累计派生任务数（spawnTask 登记后 +1；权威值随会话元数据行持久化，M5）。
    task_count: u64 = 0,

    const SessionEvent = struct {
        seq: u64,
        task_id: u64,
        raw: []const u8, // JSON 行，生命周期同 ledger_arena
    };
};

/// 守护进程状态（单线程事件循环）。唯一原子：shutdown（SIGTERM handler 写、
/// 循环读）。io 仅用于派生与时钟。
const State = struct {
    io: Io,
    gpa: std.mem.Allocator,
    log: *Log,
    paths: platform.Paths,
    listener: i32 = -1,
    /// kill_server / SIGTERM 置位：事件循环走 destroy-all 后退出。
    shutdown: std.atomic.Value(bool) = .init(false),
    /// 已握手（live）连接表。closed 连接每轮末尾 reapConns 清理。
    conns: std.ArrayList(*Conn) = .empty,
    /// 已握手（live）连接数：exit-empty 的依据。
    active: u32 = 0,
    /// 是否曾有客户端完成握手：启动看门狗与 exit-empty 的分界。
    ever_connected: bool = false,
    /// 任务登记表（Task 指针；daemon 生命周期内不释放）。
    tasks: std.ArrayList(*Task) = .empty,
    /// 任务 id 分配器（单调递增）。
    next_task_id: u64 = 1,
    /// 未终结（未 finalize）任务数：exit-empty 的额外闸门（§13.2）。
    running_tasks: u32 = 0,
    /// 会话登记表（Session 指针；daemon 生命周期内不释放，§13.3）。
    sessions: std.ArrayList(*Session) = .empty,
    /// 会话 id 分配器（默认会话 id=1，自 2 起分配）。
    next_session_id: u64 = 1,
    /// daemon 环境快照：spawnTask 克隆后注入 WUKONG（实例与后代共享）。
    environ: *const std.process.Environ.Map,
    /// destroy-all 步进状态（§13.6）。
    destroy_started: bool = false,
    destroy_at: Io.Timestamp = .zero,
    destroy_killed: bool = false,
    destroy_stragglers: usize = 0,
    /// 上行校验用 arena：每帧后 reset 收回（不随事件数线性增长）。
    validate_arena: std.heap.ArenaAllocator,
    /// 启动时刻：首连看门狗基准。
    started_at: Io.Timestamp = .zero,
    /// exit-empty 空窗起点（null = 当前不空）。
    last_empty_at: ?Io.Timestamp = null,
    /// 猴头托管状态（FR-2，M1c）：daemon 直接 fork 的猴头推理引擎监管。
    monkey: Monkey = .{},
    /// 会话台账持久化（M5）：ledger.jsonl 追加写 fd 与路径。事件落账即追加
    /// 一行（写穿）；daemon 重启时 loadLedger 恢复会话与事件供回放。fd=-1 →
    /// 持久化不可用（打不开文件），daemon 照常跑、仅不落盘。
    ledger_path: []u8 = "",
    ledger_fd: i32 = -1,
};

/// 猴头托管状态（FR-2，M1c）。pid 语义：>0 = daemon 派生（监督：崩溃重启 /
/// 阻塞 exit-empty / shutdown 回收）；0 = 无。端口语义：fixed_port =
/// 用户指定；port = 当前已知端口（动态端口从 <dir>/houtou.port 学习）。
/// bin 生命周期 = daemon 生命周期（gpa 所有；重新 serve 时替换释放）。
const Monkey = struct {
    /// 托管目标置位（serve 成功后 true；给起重启 / 失败置 false）。
    want_running: bool = false,
    /// 当前进程 pid（>0 派生 / 0 无）。
    pid: i64 = 0,
    /// 最近健康探测结果（GET /health 200 才置 true）。
    healthy: bool = false,
    /// 累计自动重启次数（> max_restarts 放弃，置 want_running=false）。
    restarts: u64 = 0,
    /// 自动重启上限。
    max_restarts: u64 = 2,
    /// 派生二进制路径（gpa 长生命周期；null = 兄弟 wukong-mock-houtou）。
    bin: ?[]const u8 = null,
    /// 用户指定固定端口（null = 动态端口学习）。
    fixed_port: ?u16 = null,
    /// 当前已知端口（动态端口从端口文件学习；未就绪 = null）。
    port: ?u16 = null,
    /// mock 崩溃注入参数（累计 N 次 chat 后崩溃退出；正常模型无此概念）。
    crash_after: u64 = 0,
    /// 真实自研猴头后端（FR-2 扩展）：true = 以自研 `houtou` argv 派生，
    /// false = mock 测试替身。真实后端无 crash_after 概念。
    real: bool = false,
    /// 真实后端 GGUF 模型路径（gpa 长生命周期；mock → null）。
    model: ?[]const u8 = null,
    /// 真实后端上下文长度（0 → daemon 缺省）。
    n_ctx: u64 = 0,
    /// 重启间隔起点（崩溃后延迟再拉起；null = 无需延迟）。
    restart_after: ?Io.Timestamp = null,
    /// 上次健康探测时刻（throttle：≥ houtou_health_interval_ms 才再探）。
    last_health_at: Io.Timestamp = .zero,
};

/// 每轮轮询集合（定长静态数组，buildPoll 组装，无分配）。
const PollCtx = struct {
    fds: [max_pollfds]posix.pollfd = undefined,
    total: usize = 0,
    /// 槽位布局：0 = 监听；1..=nconns = 连接（↔ s.conns[i]）；其后 = 任务
    /// （1+nconns+k ↔ tasks[k]）。
    nconns: usize = 0,
    ntasks: usize = 0,
    tasks: [max_tasks]*Task = undefined,
};
// ============================================================
// 日志（<dir>/wukong.log，原始 openat+write，惰性开 fd）
// ============================================================

const Log = struct {
    gpa: std.mem.Allocator,
    path: []const u8,
    fd: i32 = -1,

    fn log(self: *Log, comptime fmt: []const u8, args: anytype) void {
        const line = std.fmt.allocPrint(self.gpa, fmt, args) catch return;
        defer self.gpa.free(line);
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

/// SIGTERM → shutdown 的全局入口（handler 拿不到栈上 State，用全局指针；
/// run 里 state 创建后立即赋值，封死"信号早于指针就位"的窗口）。
var g_state: ?*State = null;

/// SIGTERM handler（M2.5 ⑤）：置 shutdown，事件循环收到即走 destroy-all。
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
    var log: Log = .{ .gpa = gpa, .path = log_path };
    log.log("daemon start pid={d} socket={s}", .{ platform.pid(), paths.socket });

    // 陈旧 socket 清理：bind 前尽力而为的 unlink（陈旧=上次异常退出残留）
    platform.unlinkPath(paths.socket);

    const listener = platform.listenUnix(paths.socket, listen_backlog) catch |e| {
        log.log("listen {s} failed: {s}", .{ paths.socket, @errorName(e) });
        return 3;
    };

    var state: State = .{
        .io = io,
        .gpa = gpa,
        .log = &log,
        .paths = paths,
        .listener = listener,
        .environ = root.environ_map,
        .validate_arena = .init(gpa),
    };
    state.started_at = Io.Timestamp.now(io, .awake);
    g_state = &state;
    // 会话台账持久化（M5）：打开 ledger.jsonl 追加 fd + 恢复既有会话/事件。
    // 持久化失败降级（不落盘，daemon 照常跑）；默认会话缺失仍为致命路径
    // （后续所有 spawn 都要用）。
    initLedger(&state);
    if (findSession(&state, 1) == null) {
        const def = createSessionAlloc(&state, 1, "default") catch {
            log.log("create default session failed", .{});
            platform.closeFd(listener);
            return 3;
        };
        persistSessionMeta(&state, def);
    }
    // 首启软硬件探测 → 写 env.toml（架构设计 §14.8）；失败降级不阻塞启动。
    ensureEnvLedger(&state);
    // SIGTERM（kill -TERM daemon）：置 shutdown → 事件循环走 destroy-all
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

    eventLoop(&state); // 永不返回；std.process.exit 收尾
}

/// 主事件循环（§13.5）：单线程、无锁。每轮在 I/O 批次之间对一致状态执行
/// 命令。轮序固定：批内配额/arena 重置 → 构建 pollfd → poll → accept →
/// 连接消费 → 任务上行消费 → 收尸 → attach 推送 → 排空输出 → destroy 步进
/// → 清理关闭连接 → 退出检查。
fn eventLoop(s: *State) noreturn {
    var p: PollCtx = undefined;
    while (true) {
        // 每轮开始：重置批内配额与 arena（应答数据已抄入 obuf，可弃）。
        for (s.conns.items) |c| {
            c.round_read = 0;
            _ = c.arena.reset(.retain_capacity);
        }
        for (s.tasks.items) |t| t.round_read = 0;
        _ = s.validate_arena.reset(.retain_capacity);

        buildPoll(s, &p);
        _ = posix.poll(p.fds[0..p.total], @intCast(poll_interval_ms)) catch 0;

        acceptNew(s);
        connLoop(s, &p);
        taskLoop(s, &p);
        reaperStep(s);
        pushAttaches(s);
        drainConns(s);
        destroyStep(s);
        reapConns(s);
        checkExit(s);
    }
}
// ============================================================
// 轮询集合与连接消费
// ============================================================

/// 组装本轮 pollfd 集合（定长数组，无分配）。不变量：槽 0 = 监听 fd；
/// 槽 1+i = s.conns[i]（i < nconns，均未关闭——reapConns 每轮末尾清理关闭
/// 者）；其后 1+nconns+k = tasks[k]（k < ntasks，非 finalized/drained 任务）。
fn buildPoll(s: *State, p: *PollCtx) void {
    p.total = 1;
    p.fds[0] = .{ .fd = s.listener, .events = posix.POLL.IN, .revents = 0 };
    p.nconns = 0;
    for (s.conns.items) |c| {
        if (c.closed) continue;
        var events: i16 = posix.POLL.IN;
        if (c.obuf_start < c.obuf.items.len) events |= posix.POLL.OUT;
        p.fds[p.total] = .{ .fd = c.fd, .events = events, .revents = 0 };
        p.total += 1;
        p.nconns += 1;
    }
    p.ntasks = 0;
    for (s.tasks.items) |t| {
        if (t.finalized or t.drained) continue;
        if (t.uplink_fd < 0) continue;
        p.fds[p.total] = .{ .fd = t.uplink_fd, .events = posix.POLL.IN, .revents = 0 };
        p.tasks[p.ntasks] = t;
        p.total += 1;
        p.ntasks += 1;
    }
}

/// 本轮接受新连接：accept 直至 EAGAIN（池满则接受即关，让对端尽快失败）。
/// shutdown 期间不接新连接。
fn acceptNew(s: *State) void {
    if (s.shutdown.load(.acquire)) return;
    while (true) {
        const stream = platform.acceptNb(s.listener) orelse break;
        const fd = stream.socket.handle;
        if (s.conns.items.len >= max_conns) {
            s.log.log("accept: conn pool full, drop", .{});
            platform.closeFd(fd);
            continue;
        }
        const conn = s.gpa.create(Conn) catch {
            platform.closeFd(fd);
            s.log.log("accept: oom", .{});
            continue;
        };
        conn.* = .{ .fd = fd, .arena = .init(s.gpa) };
        s.conns.append(s.gpa, conn) catch {
            conn.arena.deinit();
            s.gpa.destroy(conn);
            platform.closeFd(fd);
            s.log.log("accept: oom", .{});
            continue;
        };
        s.log.log("accept: conn fd={d} (total={d})", .{ fd, s.conns.items.len });
    }
}

/// 连接消费（只处理本轮 poll 集合内的连接，槽位 1+i ↔ s.conns[i]；acceptNew
/// 新接受的连接无 poll 槽，下轮再处理）。每轮无论 poll 是否唤醒都跑：读 rbuf
/// 残留 + 排空 obuf（非阻塞写，安全）。
fn connLoop(s: *State, p: *PollCtx) void {
    for (s.conns.items[0..p.nconns], 0..) |c, i| {
        if (c.closed) continue;
        const slot = p.fds[1 + i];
        if (slot.revents != 0) {
            readConn(s, c);
            if (c.closed) continue;
        }
        if (c.obuf_start < c.obuf.items.len) {
            if (!drainObuf(c)) closeConn(s, c);
        }
    }
}

/// 连接可读：非阻塞读满批内配额，逐行消费。EOF/错误 → 关闭。
fn readConn(s: *State, c: *Conn) void {
    if (c.closed) return;
    var buf: [16 * 1024]u8 = undefined;
    while (c.round_read < read_round_cap and !c.closed) {
        const res = platform.readNb(c.fd, &buf);
        switch (res) {
            .again => break,
            .eof, .err => {
                closeConn(s, c);
                return;
            },
            .data => |n| {
                c.rbuf.appendSlice(s.gpa, buf[0..n]) catch {
                    closeConn(s, c);
                    return;
                };
                c.round_read += n;
                if (!processLines(s, c)) return;
            },
        }
    }
}

/// 消费连接 rbuf 中的完整行（行后压缩，不留已消费数据）。超长残留 → 关。
/// 行必须在使用（processLine，含内部 parseRequest 抄串）之后再压缩：
/// Zig 0.16 的 clearRetainingCapacity/shrink 会用 undefined 覆写被丢弃区，
/// 先压缩会抹掉指向 rbuf 的 line 切片内容。
fn processLines(s: *State, c: *Conn) bool {
    while (true) {
        const tl = takeLine(c.rbuf.items, c.rstart) orelse {
            // 无完整行：残留超长 → 关闭（rbuf 上限兜底，见 read_round_cap）
            if (c.rbuf.items.len - c.rstart > ipc.max_line_bytes) {
                appendErr(s, c, null, "parse_error", "line exceeds 1 MiB");
                closeConn(s, c);
                return false;
            }
            return true; // 等更多数据
        };
        if (!processLine(s, c, tl.line)) return false;
        if (c.closed) return false;
        compactRbuf(&c.rbuf, tl.end);
        c.rstart = 0;
    }
}

/// 处理单行请求帧（按连接阶段分派）。返回是否继续（false = 连接已关闭）。
/// 首帧先读后鉴权：数据已入 rbuf 才到此，拒绝也回帧再关（客户端不 EPIPE）。
fn processLine(s: *State, c: *Conn, line: []const u8) bool {
    if (c.phase == .first) {
        if (line.len == 0) {
            closeConn(s, c); // 空首帧：直接关（不鉴权、不发帧）
            return false;
        }
        // 鉴权：对端 uid 必须与本进程同 uid（§13.3）。失败 → error 帧 + 关。
        const uid = platform.peerUid(c.fd) catch {
            s.log.log("conn {d}: peer_cred failed", .{c.fd});
            closeConn(s, c);
            return false;
        };
        if (uid != platform.euid()) {
            appendErr(s, c, null, "permission_denied", "peer uid mismatch");
            s.log.log("conn {d}: auth rejected uid={d} euid={d}", .{ c.fd, uid, platform.euid() });
            closeConn(s, c);
            return false;
        }
        return firstFrame(s, c, line);
    }
    if (line.len == 0) return true; // 非首帧空行忽略
    if (c.phase == .attached) return attachedFrame(s, c, line);
    return requestFrame(s, c, line);
}

/// 首帧处理：必须是 hello 且协议版本一致；失败一律连接级关闭。
fn firstFrame(s: *State, c: *Conn, line: []const u8) bool {
    const a = c.arena.allocator();
    const req = ipc.parseRequest(a, line) catch |e| switch (e) {
        error.OutOfMemory => {
            s.log.log("conn {d}: parse OOM", .{c.fd});
            closeConn(s, c);
            return false;
        },
        error.ParseError => {
            appendErr(s, c, null, "parse_error", "invalid JSON or non-object frame");
            closeConn(s, c);
            return false;
        },
        error.UnknownMethod => {
            appendErr(s, c, null, "unknown_method", "first frame must be hello");
            closeConn(s, c);
            return false;
        },
        error.InvalidParams => {
            appendErr(s, c, null, "invalid_params", "malformed request fields");
            closeConn(s, c);
            return false;
        },
        error.UnsupportedFeature => {
            appendErr(s, c, null, "unsupported_feature", "reserved field is set");
            closeConn(s, c);
            return false;
        },
    };
    switch (req) {
        .hello => |h| {
            if (h.protocol_version != ipc.protocol_version) {
                appendErr(s, c, null, "version_mismatch", "unsupported protocol_version");
                closeConn(s, c);
                return false; // 版本不符：连接级
            }
            s.ever_connected = true;
            c.phase = .requests;
            s.active += 1;
            const resp = ipc.responseLine(a, .{ .hello_ok = .{
                .protocol_version = ipc.protocol_version,
                .server_version = ipc.server_version,
            } }) catch {
                s.log.log("conn {d}: hello_ok serialize failed", .{c.fd});
                closeConn(s, c);
                return false;
            };
            if (!appendSend(s, c, resp)) return false;
            return true;
        },
        else => {
            appendErr(s, c, null, "out_of_order", "hello must be the first frame");
            closeConn(s, c);
            return false;
        },
    }
}
/// 常规请求帧：错误语义同 M1——ParseError/OOM 连接级（关闭），
/// UnknownMethod/InvalidParams/UnsupportedFeature 行级（continue）。
fn requestFrame(s: *State, c: *Conn, line: []const u8) bool {
    const a = c.arena.allocator();
    const req = ipc.parseRequest(a, line) catch |e| switch (e) {
        error.OutOfMemory => {
            s.log.log("conn {d}: parse OOM", .{c.fd});
            closeConn(s, c);
            return false;
        },
        error.ParseError => {
            appendErr(s, c, null, "parse_error", "invalid JSON or non-object frame");
            closeConn(s, c);
            return false; // 连接级：关闭
        },
        error.UnknownMethod => {
            appendErr(s, c, null, "unknown_method", "unknown request type");
            return true;
        },
        error.InvalidParams => {
            appendErr(s, c, null, "invalid_params", "malformed request fields");
            return true;
        },
        error.UnsupportedFeature => {
            appendErr(s, c, null, "unsupported_feature", "reserved field is set");
            return true;
        },
    };
    switch (req) {
        .hello => {
            appendErr(s, c, null, "out_of_order", "already handshaked");
            return true;
        },
        .info => |i| {
            const resp = ipc.responseLine(a, .{ .info_ok = .{
                .id = i.id,
                .pid = platform.pid(),
                .socket = s.paths.socket,
                .protocol_version = ipc.protocol_version,
                .server_version = ipc.server_version,
            } }) catch {
                s.log.log("conn {d}: info_ok serialize failed", .{c.fd});
                closeConn(s, c);
                return false;
            };
            return appendSend(s, c, resp);
        },
        .kill_server => |k| {
            const resp = ipc.responseLine(a, .{ .shutdown_ack = .{ .id = k.id } }) catch {
                s.log.log("conn {d}: shutdown_ack serialize failed", .{c.fd});
                closeConn(s, c);
                return false;
            };
            if (!appendSend(s, c, resp)) return false;
            s.shutdown.store(true, .release); // 事件循环收到即走 destroy-all
            closeConn(s, c); // kill_server 连接结束
            return false;
        },
        .task_spawn => |t| {
            // shutdown 期间拒绝新派生（destroy-all 任务集已冻结）。
            if (s.shutdown.load(.acquire)) {
                appendErr(s, c, t.id, "spawn_failed", "daemon shutting down");
                return true;
            }
            // 目标会话：显式 id → 查表（不存在报错）；缺省 → 默认会话。
            const session: *Session = if (t.session_id) |sid|
                findSession(s, sid) orelse {
                    appendErr(s, c, t.id, "session_not_found", "no such session");
                    return true;
                }
            else
                findSession(s, 1) orelse {
                    appendErr(s, c, t.id, "session_not_found", "no such session");
                    return true;
                };
            const task = spawnTask(s, t.name, t.cmd, t.goal, session, t.parent_task_id, t.mcp, t.houtou, t.houtou_model, t.sandbox, t.mem_limit_mb, t.cpu_limit_secs) catch |e| {
                appendErr(s, c, t.id, "spawn_failed", @errorName(e));
                return true;
            };
            const resp = ipc.responseLine(a, .{ .task_spawned = .{ .id = t.id, .task_id = task.id } }) catch {
                s.log.log("conn {d}: task_spawned serialize failed", .{c.fd});
                closeConn(s, c);
                return false;
            };
            return appendSend(s, c, resp);
        },
        .task_list => |t| {
            const tasks = snapshotTasks(s, a) catch {
                appendErr(s, c, t.id, "oom", "cannot build task list");
                return true;
            };
            const resp = ipc.responseLine(a, .{ .task_list_ok = .{ .id = t.id, .tasks = tasks } }) catch {
                s.log.log("conn {d}: task_list_ok serialize failed", .{c.fd});
                closeConn(s, c);
                return false;
            };
            return appendSend(s, c, resp);
        },
        .task_events => |t| {
            const events = snapshotEvents(s, a, t.task_id, t.since) catch |e| switch (e) {
                error.NotFound => {
                    appendErr(s, c, t.id, "task_not_found", "no such task");
                    return true;
                },
                else => {
                    appendErr(s, c, t.id, "oom", "cannot build event list");
                    return true;
                },
            };
            const resp = ipc.responseLine(a, .{ .task_events_ok = .{ .id = t.id, .task_id = t.task_id, .events = events } }) catch {
                s.log.log("conn {d}: task_events_ok serialize failed", .{c.fd});
                closeConn(s, c);
                return false;
            };
            return appendSend(s, c, resp);
        },
        .task_kill => |t| {
            const task = findTask(s, t.task_id) orelse {
                appendErr(s, c, t.id, "task_not_found", "no such task");
                return true;
            };
            // 级联杀子树：先收集子任务 id，再逐一发 SIGTERM（13.4b 子树随父死）。
            var child_buf: [max_tasks]u64 = undefined;
            const n_children = collectSubtree(s, t.task_id, &child_buf);
            var i: usize = 0;
            while (i < n_children) : (i += 1) {
                const child_id = child_buf[i];
                if (findTask(s, child_id)) |ct| {
                    if (!ct.exited) {
                        platform.killPid(ct.pid, .TERM) catch {};
                    }
                }
            }
            // 杀父任务本身
            if (!task.exited) {
                platform.killPid(task.pid, .TERM) catch |e| {
                    appendErr(s, c, t.id, "kill_failed", @errorName(e));
                    return true;
                };
            }
            const resp = ipc.responseLine(a, .{ .task_killed = .{ .id = t.id, .task_id = t.task_id } }) catch {
                s.log.log("conn {d}: task_killed serialize failed", .{c.fd});
                closeConn(s, c);
                return false;
            };
            return appendSend(s, c, resp);
        },
        .session_list => |sl| {
            const sessions = snapshotSessions(s, a) catch {
                appendErr(s, c, sl.id, "oom", "cannot build session list");
                return true;
            };
            const resp = ipc.responseLine(a, .{ .session_list_ok = .{ .id = sl.id, .sessions = sessions } }) catch {
                s.log.log("conn {d}: session_list_ok serialize failed", .{c.fd});
                closeConn(s, c);
                return false;
            };
            return appendSend(s, c, resp);
        },
        .session_create => |sc| {
            if (sc.name.len == 0) {
                appendErr(s, c, sc.id, "invalid_params", "session name must not be empty");
                return true;
            }
            const session = createSession(s, sc.name) catch {
                appendErr(s, c, sc.id, "create_failed", "cannot create session");
                return true;
            };
            s.log.log("session {d} created name={s}", .{ session.id, session.name });
            const resp = ipc.responseLine(a, .{ .session_created = .{ .id = sc.id, .session_id = session.id } }) catch {
                s.log.log("conn {d}: session_created serialize failed", .{c.fd});
                closeConn(s, c);
                return false;
            };
            return appendSend(s, c, resp);
        },
        .attach => |at| {
            return handleAttach(s, c, at);
        },
        .detach => |d| {
            // 非 attach 模式下的 detach：无会话可分离，行级报错。
            appendErr(s, c, d.id, "not_attached", "detach outside attach mode");
            return true;
        },
        .houtou_serve => |b| {
            // 托管猴头（FR-2）：阻塞等待就绪（动态端口学习 + 健康门）。
            // 失败 → 行级报错（连接保留，client 可查 houtou_status）。
            const ok = serveMonkey(s, c.arena.allocator(), b.id, b.bin, b.port, b.crash_after, b.model, b.n_ctx) catch |e| {
                appendErr(s, c, b.id, "houtou_serve_failed", @errorName(e));
                return true;
            };
            const resp = ipc.responseLine(c.arena.allocator(), .{ .houtou_serve_ok = ok }) catch {
                s.log.log("conn {d}: houtou_serve_ok serialize failed", .{c.fd});
                closeConn(s, c);
                return false;
            };
            return appendSend(s, c, resp);
        },
        .houtou_status => |b| {
            const ok = statusMonkey(s, c.arena.allocator(), b.id);
            const resp = ipc.responseLine(c.arena.allocator(), .{ .houtou_status_ok = ok }) catch {
                s.log.log("conn {d}: houtou_status_ok serialize failed", .{c.fd});
                closeConn(s, c);
                return false;
            };
            return appendSend(s, c, resp);
        },
        .model_list => |m| {
            // 模型目录（FR-2.2）：内置表 → IPC。连接 arena 短生命周期即可
            // （应答序列化后即弃）。
            const models = a.alloc(ipc.ModelSummary, model_mod.catalog.len) catch {
                appendErr(s, c, m.id, "oom", "cannot build model list");
                return true;
            };
            for (&model_mod.catalog, 0..) |cat, i| {
                models[i] = .{
                    .name = cat.name,
                    .family = cat.family,
                    .params = cat.params,
                    .context = cat.context,
                    .size_mb = cat.size_mb,
                };
            }
            const resp = ipc.responseLine(a, .{ .model_list_ok = .{ .id = m.id, .models = models } }) catch {
                s.log.log("conn {d}: model_list_ok serialize failed", .{c.fd});
                closeConn(s, c);
                return false;
            };
            return appendSend(s, c, resp);
        },
        .model_recommend => |m| {
            // 分级配脑（FR-2.2）：daemon 探测硬件 → 推荐模型/量化。
            // 档位口径以 models.toml 的 tiers 为准（tier.name = 事件 tier 字段）；
            // models.toml 不可用时回退内置 Tier 口径（向后兼容）。
            const h = model_mod.detectHardware(a) catch |e| {
                appendErr(s, c, m.id, "hardware_detect_failed", @errorName(e));
                return true;
            };
            const budget = model_mod.tierBudget(h);
            const cat = model_mod.loadModelCatalog(a, s.environ.get("WUKONG_MODELS_TOML")) catch null;
            defer if (cat) |c2| c2.deinit(); // rec 的字符串随 catalog arena 存活，序列化后释放
            const rec = if (cat) |c2| blk: {
                const t = model_mod.tierSpecFor(c2.tiers, budget) orelse break :blk model_mod.recommendFor(h);
                break :blk model_mod.recommendFromTier(c2, t, budget);
            } else model_mod.recommendFor(h);
            const resp = ipc.responseLine(a, .{ .model_recommend_ok = .{
                .id = m.id,
                .tier = rec.tier_label,
                .tier_display = rec.tier_display,
                .ram_mb = h.ram_mb,
                .vram_mb = h.vram_mb,
                .model = rec.model,
                .quant = rec.quant,
                .size_mb = rec.size_mb,
                .reason = rec.reason,
            } }) catch {
                s.log.log("conn {d}: model_recommend_ok serialize failed", .{c.fd});
                closeConn(s, c);
                return false;
            };
            return appendSend(s, c, resp);
        },
        .session_close => |sc| {
            // 关闭指定会话下所有运行中任务（可在 requests 态调用）
            const session = findSession(s, sc.session_id) orelse {
                appendErr(s, c, sc.id, "session_not_found", "no such session");
                return true;
            };
            for (s.tasks.items) |task| {
                if (task.session.id == sc.session_id and !task.exited and !task.finalized) {
                    platform.killPid(task.pid, .TERM) catch {};
                    s.log.log("session_close: task {d} SIGTERM", .{task.id});
                }
            }
            const resp = ipc.responseLine(a, .{ .session_close_ok = .{ .id = sc.id, .session_id = session.id } }) catch {
                s.log.log("conn {d}: session_close_ok serialize failed", .{c.fd});
                closeConn(s, c);
                return false;
            };
            return appendSend(s, c, resp);
        },
    }
}

/// 处理 attach 请求：attach_ok + 回放 seq>since + replay_done → 进入 attach 态。
/// 回放是同步的（append 入 obuf，本轮 drainObuf 写出）；回放期间新追加事件
/// 由 pushAttaches 以 attach_next_seq 接续 → 无缝无重复。
fn handleAttach(s: *State, c: *Conn, at: anytype) bool {
    const a = c.arena.allocator();
    const session = findSession(s, at.session_id) orelse {
        appendErr(s, c, at.id, "session_not_found", "no such session");
        return true;
    };
    const ok = ipc.responseLine(a, .{ .attach_ok = .{ .id = at.id, .session_id = session.id } }) catch {
        s.log.log("conn {d}: attach_ok serialize failed", .{c.fd});
        closeConn(s, c);
        return false;
    };
    if (!appendSend(s, c, ok)) return false;
    // 回放：seq > since（since=0 全量）。游标 = 最后成功追加事件之后；
    // OOM/obuf 失败 break 处由 pushAttaches 从 scan 接续，不丢事件。
    var max_sent: u64 = at.since;
    var scan: usize = 0;
    for (session.ledger.items, 0..) |ev, idx| {
        if (ev.seq <= at.since) continue;
        const line = eventFrame(a, ev.seq, ev.task_id, ev.raw) catch break;
        if (!appendSend(s, c, line)) return false;
        max_sent = ev.seq;
        scan = idx + 1;
    }
    const rd = ipc.responseLine(a, .{ .replay_done = .{ .id = 1, .session_id = session.id } }) catch {
        s.log.log("conn {d}: replay_done serialize failed", .{c.fd});
        closeConn(s, c);
        return false;
    };
    if (!appendSend(s, c, rd)) return false;
    c.phase = .attached;
    c.attach_session = session;
    c.attach_next_seq = max_sent + 1;
    c.attach_scan_from = scan;
    return true;
}

/// attach 态帧：只允许 detach（detach_ok → 回请求态）；其余 in_attach 行级。
fn attachedFrame(s: *State, c: *Conn, line: []const u8) bool {
    const a = c.arena.allocator();
    const session = c.attach_session orelse {
        closeConn(s, c); // 防御：attach 态必有会话指针
        return false;
    };
    const req = ipc.parseRequest(a, line) catch |e| switch (e) {
        error.ParseError, error.OutOfMemory => {
            closeConn(s, c); // 连接级
            return false;
        },
        else => {
            appendErr(s, c, null, "invalid_params", "malformed frame while attached");
            return true;
        },
    };
    switch (req) {
        .detach => |d| {
            const resp = ipc.responseLine(a, .{ .detach_ok = .{ .id = d.id, .session_id = session.id } }) catch {
                s.log.log("conn {d}: detach_ok serialize failed", .{c.fd});
                closeConn(s, c);
                return false;
            };
            if (!appendSend(s, c, resp)) return false;
            c.phase = .requests;
            c.attach_session = null;
            return true;
        },
        .session_close => |sc| {
            // 关闭指定会话下所有运行中任务，触发 agent 实例退出
            for (s.tasks.items) |task| {
                if (task.session.id == sc.session_id and !task.exited and !task.finalized) {
                    platform.killPid(task.pid, .TERM) catch {};
                    s.log.log("session_close: task {d} SIGTERM", .{task.id});
                }
            }
            const resp = ipc.responseLine(a, .{ .session_close_ok = .{ .id = sc.id, .session_id = sc.session_id } }) catch {
                s.log.log("conn {d}: session_close_ok serialize failed", .{c.fd});
                closeConn(s, c);
                return false;
            };
            if (!appendSend(s, c, resp)) return false;
            // 断开连接，触发 client 侧退出
            closeConn(s, c);
            return false;
        },
        else => {
            appendErr(s, c, null, "in_attach", "only detach allowed while attached");
            return true;
        },
    }
}
// ============================================================
// 任务（agent 实例）生命周期（§13.4）
// ============================================================

/// 任务上行消费（只处理本轮 poll 集合内的任务，槽位 1+nconns+k ↔ tasks[k]）。
fn taskLoop(s: *State, p: *PollCtx) void {
    for (0..p.ntasks) |k| {
        const t = p.tasks[k];
        const slot = p.fds[1 + p.nconns + k];
        if (slot.revents == 0) continue;
        readTask(s, t);
    }
}

/// 消费任务上行数据（非阻塞，批内 read_round_cap 限额）。EOF/错误 → 置
/// drained → 收敛三态。
fn readTask(s: *State, t: *Task) void {
    if (t.drained or t.finalized) return;
    var buf: [16 * 1024]u8 = undefined;
    while (t.round_read < read_round_cap) {
        const res = platform.readNb(t.uplink_fd, &buf);
        switch (res) {
            .again => break,
            .eof, .err => {
                markDrained(s, t);
                return;
            },
            .data => |n| {
                t.rbuf.appendSlice(s.gpa, buf[0..n]) catch {
                    markDrained(s, t);
                    return;
                };
                t.round_read += n;
                if (!consumeTaskLines(s, t)) return;
                if (t.drained) return;
            },
        }
    }
}

/// 消费任务 rbuf 中的完整行（校验 → 抄入台账）。超长残留 → 标 drained
/// （丢该任务上行，防病态无限增长；任务本身继续运行）。行在使用（校验）
/// 之后再压缩——压缩会以 undefined 覆写被丢弃区，先压缩会抹掉 line 切片。
fn consumeTaskLines(s: *State, t: *Task) bool {
    while (true) {
        const tl = takeLine(t.rbuf.items, t.rstart) orelse {
            if (t.rbuf.items.len - t.rstart > instance_proto.max_line_bytes) {
                s.log.log("task {d}: uplink line too long, drop uplink", .{t.id});
                markDrained(s, t);
                return false;
            }
            return true; // 等更多数据
        };
        if (tl.line.len != 0) {
            // 校验并丢弃脏帧（不向实例回帧——实例不读，只能吞掉）。
            _ = instance_proto.parseEvent(s.validate_arena.allocator(), tl.line) catch {
                compactRbuf(&t.rbuf, tl.end);
                t.rstart = 0;
                continue;
            };
            appendLedger(s, t, tl.line);
        }
        compactRbuf(&t.rbuf, tl.end);
        t.rstart = 0;
    }
}

/// 抄一条事件入任务台账与会话台账（双写；原始行抄入各自 arena）。
/// 会话台账同时写穿持久化文件（M5）：daemon 重启后回放/attach 仍可用。
fn appendLedger(s: *State, t: *Task, line: []const u8) void {
    const a = t.ledger_arena.allocator();
    const raw = a.dupe(u8, line) catch return;
    t.seq += 1;
    t.ledger.append(s.gpa, .{ .seq = t.seq, .raw = raw }) catch return;
    // 会话台账：独立抄一份（任务终结后会话台账存活，供回放）。
    const sa = t.session.ledger_arena.allocator();
    const sraw = sa.dupe(u8, line) catch return;
    const sseq = t.session.next_seq;
    t.session.ledger.append(s.gpa, .{ .seq = sseq, .task_id = t.id, .raw = sraw }) catch return;
    t.session.next_seq = sseq + 1;
    persistSessionEvent(s, t.session, sseq, t.id, sraw);
}

// ============================================================
// 会话台账持久化（M5）：ledger.jsonl 追加写 + 启动恢复
// ============================================================

const ledger_max_bytes: usize = 256 * 1024 * 1024; // 恢复上限（防御失控增长）

/// 会话元数据行：{"type":"session","id":N,"name":"...","tasks":N}
/// tasks = 会话累计派生任务数（spawnTask 每次登记后重写本行；重启恢复用权威计数，
/// 不依赖事件流推断——并发任务事件交错时按事件去重会超计）。
const LedgerMeta = struct {
    type: []const u8,
    id: u64,
    name: []const u8,
    tasks: u64,
};

/// 任务元数据行：{"type":"task","id":N,"session":S,"name":"..."}
/// 派生时落账（先于该任务任何 event 行）；重启恢复任务对象供 per-task
/// 事件视图（task list / task events）跨重启可见。
const LedgerTaskMeta = struct {
    type: []const u8,
    id: u64,
    session: u64,
    name: []const u8,
};

/// 会话事件行：{"type":"event","session":S,"seq":N,"task":T,"event":<原始事件 JSON>}
/// event 字段为内嵌 JSON 字符串（原始事件行，本身即 JSON 对象）。
const LedgerEvent = struct {
    type: []const u8,
    session: u64,
    seq: u64,
    task: u64,
    event: []const u8,
};

/// 全局状态行：{"type":"state","next_task_id":N}
/// 任务 id 是 daemon 全局单调分配、重启会归 1 复用——把水位持久化进台账，
/// 重启后任务 id 跨重启不复用（会话 task_count 去重计数随之精确）。
const LedgerState = struct {
    type: []const u8,
    next_task_id: u64,
};

/// 追加一行到 ledger 文件（O_APPEND 单次 write，行原子）。fd=-1 → 跳过。
fn writeLedgerLine(s: *State, line: []const u8) void {
    if (s.ledger_fd < 0) return;
    platform.writeAll(s.ledger_fd, line);
    platform.writeAll(s.ledger_fd, "\n");
}

fn persistSessionMeta(s: *State, sess: *Session) void {
    if (s.ledger_fd < 0) return;
    const line = std.json.Stringify.valueAlloc(
        s.gpa,
        LedgerMeta{ .type = "session", .id = sess.id, .name = sess.name, .tasks = sess.task_count },
        .{},
    ) catch return;
    defer s.gpa.free(line);
    writeLedgerLine(s, line);
}

/// 落任务元数据行（M5 扩展）：派生时写任务名，重启恢复任务对象用。
fn persistTaskMeta(s: *State, task: *Task) void {
    if (s.ledger_fd < 0) return;
    const line = std.json.Stringify.valueAlloc(
        s.gpa,
        LedgerTaskMeta{ .type = "task", .id = task.id, .session = task.session.id, .name = task.name },
        .{},
    ) catch return;
    defer s.gpa.free(line);
    writeLedgerLine(s, line);
}

fn persistSessionEvent(s: *State, sess: *Session, seq: u64, task_id: u64, raw: []const u8) void {
    if (s.ledger_fd < 0) return;
    const line = std.json.Stringify.valueAlloc(
        s.gpa,
        LedgerEvent{ .type = "event", .session = sess.id, .seq = seq, .task = task_id, .event = raw },
        .{},
    ) catch return;
    defer s.gpa.free(line);
    writeLedgerLine(s, line);
}

/// 落全局任务 id 水位行（M5）：init 与每次分配新任务 id 后调用，重启恢复用。
fn persistState(s: *State) void {
    if (s.ledger_fd < 0) return;
    const line = std.json.Stringify.valueAlloc(
        s.gpa,
        LedgerState{ .type = "state", .next_task_id = s.next_task_id },
        .{},
    ) catch return;
    defer s.gpa.free(line);
    writeLedgerLine(s, line);
}

/// 从 ledger 文件恢复会话与事件（启动时调用一次）。逐行防御：坏行跳过
/// （崩溃中断写的半行/损坏行不阻塞恢复）。事件 seq 恢复后接续，attach 的
/// --since 游标与回放语义跨重启保持一致。
fn loadLedger(s: *State) void {
    if (s.ledger_path.len == 0) return;
    const data = platform.readFileAlloc(s.gpa, s.ledger_path, ledger_max_bytes) catch return;
    defer s.gpa.free(data);
    var it = std.mem.splitScalar(u8, data, '\n');
    while (it.next()) |line| {
        if (line.len == 0) continue;
        const v = std.json.parseFromSliceLeaky(std.json.Value, s.gpa, line, .{}) catch continue;
        const obj = v.object;
        const t = obj.get("type") orelse continue;
        if (t != .string) continue;
        if (std.mem.eql(u8, t.string, "session")) {
            const id_v = obj.get("id") orelse continue;
            const name_v = obj.get("name") orelse continue;
            if (id_v != .integer or name_v != .string) continue;
            const id: u64 = @intCast(id_v.integer);
            // tasks 可选（旧格式无）：权威计数随会话元数据行持久化，取最大
            // （行按时间追加、计数单调不减）；不为空时按 events 推断超计。
            const tasks: u64 = if (obj.get("tasks")) |tv|
                (if (tv == .integer) @intCast(tv.integer) else 0)
            else
                0;
            const sess = findSession(s, id) orelse (createSessionAlloc(s, id, name_v.string) catch null);
            if (sess) |s2| {
                if (tasks > s2.task_count) s2.task_count = tasks;
            }
        } else if (std.mem.eql(u8, t.string, "task")) {
            // 任务元数据行（M5 扩展）：恢复任务对象（id/name/session），
            // 供 per-task 事件视图（task list / task events）跨重启可见。
            const id_v = obj.get("id") orelse continue;
            const sid_v = obj.get("session") orelse continue;
            const name_v = obj.get("name") orelse continue;
            if (id_v != .integer or sid_v != .integer or name_v != .string) continue;
            const id: u64 = @intCast(id_v.integer);
            const sid: u64 = @intCast(sid_v.integer);
            const sess = findSession(s, sid) orelse continue;
            _ = findTask(s, id) orelse (restoreTask(s, sess, id, name_v.string) catch continue);
        } else if (std.mem.eql(u8, t.string, "state")) {
            const nt_v = obj.get("next_task_id") orelse continue;
            if (nt_v != .integer) continue;
            const nt: u64 = @intCast(nt_v.integer);
            if (nt > s.next_task_id) s.next_task_id = nt;
        } else if (std.mem.eql(u8, t.string, "event")) {
            const sid_v = obj.get("session") orelse continue;
            const seq_v = obj.get("seq") orelse continue;
            const task_v = obj.get("task") orelse continue;
            const ev_v = obj.get("event") orelse continue;
            if (sid_v != .integer or seq_v != .integer or task_v != .integer or ev_v != .string) continue;
            const sid: u64 = @intCast(sid_v.integer);
            const seq: u64 = @intCast(seq_v.integer);
            const task_id: u64 = @intCast(task_v.integer);
            const sess = findSession(s, sid) orelse continue;
            // per-task 事件视图恢复（M5 扩展）：任务对象缺省（元数据行缺失的
            // 旧台账）时按需重建，事件按文件顺序抄入任务台账（单任务内事件
            // 本就有序，per-task seq 按出现次数续号）。
            const task = findTask(s, task_id) orelse (restoreTask(s, sess, task_id, "") catch null);
            if (task) |t2| {
                const ta = t2.ledger_arena.allocator();
                const traw = ta.dupe(u8, ev_v.string) catch break;
                t2.seq += 1;
                t2.ledger.append(s.gpa, .{ .seq = t2.seq, .raw = traw }) catch break;
            }
            const a = sess.ledger_arena.allocator();
            const raw = a.dupe(u8, ev_v.string) catch break;
            sess.ledger.append(s.gpa, .{ .seq = seq, .task_id = task_id, .raw = raw }) catch break;
            if (seq >= sess.next_seq) sess.next_seq = seq + 1;
        }
    }
}

/// 台账初始化：算路径 + 打开追加 fd + 恢复既有会话/事件。持久化不可用 →
/// 静默降级（ledger_path 空 / fd=-1），不阻塞 daemon 启动。
fn initLedger(s: *State) void {
    s.ledger_path = std.fs.path.join(s.gpa, &.{ s.paths.dir, "ledger.jsonl" }) catch return;
    s.ledger_fd = platform.openAppend(s.ledger_path) catch -1;
    loadLedger(s);
    persistState(s); // 恢复后落当前水位，文件始终反映最新 next_task_id
}

fn markDrained(s: *State, t: *Task) void {
    if (t.drained) return;
    t.drained = true;
    checkFinalize(s, t);
}

/// 三态收敛：exited 与 drained 双真 → finalize 恰好一次。finalize：关上行
/// fd、running_tasks-1。任务/台账保留供后续查询。
fn checkFinalize(s: *State, t: *Task) void {
    if (!(t.exited and t.drained)) return;
    if (t.finalized) return;
    t.finalized = true;
    if (t.uplink_fd >= 0) {
        platform.closeFd(t.uplink_fd);
        t.uplink_fd = -1;
    }
    t.rbuf.deinit(s.gpa);
    t.rbuf = .empty;
    s.running_tasks -= 1;
    // 祖先链记账回滚：任务终结 → 沿父链每个祖先 subtree_running -1（descendants
    // 与 children 为累计派生数只增不减，不随终结递减）。任务 id 单调递增保证链
    // 有向无环；防御性下限 0 防欠账。
    var anc = t;
    while (anc.parent_id != 0) {
        anc = findTask(s, anc.parent_id) orelse break;
        if (anc.subtree_running > 0) anc.subtree_running -= 1;
    }
    s.log.log("task {d} finalized", .{t.id});
}

/// 收割步进：waitpid W.NOHANG 收割已退出任务（恰好一次）→ 置 exited → 收敛。
/// 末尾跑 monkeyStep：猴头崩溃检测 / 健康轮询 / 重启（FR-2，M1c）。
fn reaperStep(s: *State) void {
    for (s.tasks.items) |t| {
        if (t.finalized or t.exited) continue;
        // wait4/rusage 恰好一次收割（FR-7.4）：退出码（信号折算 128+n）+ CPU 毫秒
        // + RSS 峰值 KB；wall_ms 在退出时刻冻结。
        const rr = platform.reapNbRusage(t.pid) orelse continue;
        t.exited = true;
        t.exit_code = rr.code;
        t.cpu_ms = rr.cpu_ms;
        t.rss_kb = rr.rss_kb;
        t.wall_ms = msSince(t.started_at, Io.Timestamp.now(s.io, .awake));
        s.log.log("task {d} exited pid={d} code={d} cpu_ms={d} rss_kb={d} wall_ms={d}", .{ t.id, t.pid, rr.code, rr.cpu_ms, rr.rss_kb, t.wall_ms });
        checkFinalize(s, t);
    }
    monkeyStep(s);
}

/// 派生一个 agent 实例任务：socketpair 传上行 fd（daemon 端 CLOEXEC 防泄入
/// 后续实例，子端清 CLOEXEC 随 fork+exec 继承），单线程内登记，无线程派生。
/// cmd 非空时透传给实例（`--cmd=<shell>`，实例驱动 haomao 真实执行，M2.5 ③）。
/// session 为目标会话（事件入其台账，WUKONG env 注入会话 id）。parent_id 为
/// 嵌套归属（阶段 3 nested wukong）：直接父任务 id（无效 → 独立任务），spawn
/// 成功后沿祖先链做资源记账（见下）。mcp 非空时透传 `--mcp=<spec>`（FR-4.3：
/// 实例以 bash -lc 拉起 MCP server 并注册其工具）。houtou 非空时透传
/// `--houtou=<url>`、`--houtou-model=<名>`（FR-2 猴头：实例以 LLM 决策，HTTP+SSE
/// 驱动，参考决策兜底）。sandbox/mem_limit_mb/cpu_limit_secs 非空时透传
/// `--sandbox=`/`--mem-limit-mb=`/`--cpu-limit-secs=`（FR-7 沙箱 + 资源上限：
/// 实例启动即应用，seccomp/rlimit 随 fork/exec 覆盖整棵执行树）。返回已登记的
/// *Task；任何失败路径回滚登记与 running_tasks，不留 stuck 任务阻塞 exit-empty。
fn spawnTask(s: *State, name: []const u8, cmd: ?[]const u8, goal: ?[]const u8, session: *Session, parent_id: ?u64, mcp: ?[]const u8, houtou: ?[]const u8, houtou_model: ?[]const u8, sandbox: ?[]const u8, mem_limit_mb: ?u64, cpu_limit_secs: ?u64) !*Task {
    if (s.running_tasks >= max_tasks) return error.ResourceLimit;
    const task = try s.gpa.create(Task);
    errdefer s.gpa.destroy(task);
    task.* = .{
        .id = s.next_task_id,
        .name = undefined,
        .pid = 0,
        .session = session,
        .uplink_fd = -1,
        .ledger_arena = .init(s.gpa),
        .ledger = .empty,
    };
    s.next_task_id += 1;
    persistState(s); // 水位落台账：任务 id 跨重启单调不复用
    errdefer task.ledger_arena.deinit();
    const a = task.ledger_arena.allocator();
    task.name = try a.dupe(u8, name);
    persistTaskMeta(s, task); // 任务元数据落账：重启恢复 per-task 事件视图（M5 扩展）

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
    try platform.setNonblock(fds[0]); // daemon 读端非阻塞：readTask 不得卡事件循环
    task.uplink_fd = fds[0];

    // 运行时拼接 argv（fork 前全部落账在任务 arena，生命周期随任务）。
    // 路径必须是绝对路径（spawn 的 argv[0] 含 '/' 才不走 PATH）。
    const exe = try platform.selfExePath(a); // 直接落账在任务 arena
    const uplink_arg = try std.fmt.allocPrint(a, "--uplink-fd={d}", .{fds[1]});
    const task_arg = try std.fmt.allocPrint(a, "--task-id={d}", .{task.id});
    const cmd_arg: ?[]const u8 = if (cmd) |c| try std.fmt.allocPrint(a, "--cmd={s}", .{c}) else null;
    const goal_arg: ?[]const u8 = if (goal) |g| try std.fmt.allocPrint(a, "--goal={s}", .{g}) else null;
    const mcp_arg: ?[]const u8 = if (mcp) |m| try std.fmt.allocPrint(a, "--mcp={s}", .{m}) else null;
    const houtou_arg: ?[]const u8 = if (houtou) |b| try std.fmt.allocPrint(a, "--houtou={s}", .{b}) else null;
    const houtou_model_arg: ?[]const u8 = if (houtou_model) |bm| try std.fmt.allocPrint(a, "--houtou-model={s}", .{bm}) else null;
    const sandbox_arg: ?[]const u8 = if (sandbox) |sb| try std.fmt.allocPrint(a, "--sandbox={s}", .{sb}) else null;
    const mem_arg: ?[]const u8 = if (mem_limit_mb) |mb| try std.fmt.allocPrint(a, "--mem-limit-mb={d}", .{mb}) else null;
    const cpu_arg: ?[]const u8 = if (cpu_limit_secs) |cs| try std.fmt.allocPrint(a, "--cpu-limit-secs={d}", .{cs}) else null;
    const has_cmd: usize = if (cmd_arg != null) 1 else 0;
    const has_goal: usize = if (goal_arg != null) 1 else 0;
    const has_mcp: usize = if (mcp_arg != null) 1 else 0;
    const has_houtou: usize = if (houtou_arg != null) 1 else 0;
    const has_houtou_model: usize = if (houtou_model_arg != null) 1 else 0;
    const has_sandbox: usize = if (sandbox_arg != null) 1 else 0;
    const has_mem: usize = if (mem_arg != null) 1 else 0;
    const has_cpu: usize = if (cpu_arg != null) 1 else 0;
    const argv = try a.alloc([]const u8, 4 + has_cmd + has_goal + has_mcp + has_houtou + has_houtou_model + has_sandbox + has_mem + has_cpu);
    argv[0] = exe;
    argv[1] = "--internal-instance";
    argv[2] = uplink_arg;
    argv[3] = task_arg;
    var idx: usize = 4;
    if (cmd_arg) |ca| { argv[idx] = ca; idx += 1; }
    if (goal_arg) |ga| { argv[idx] = ga; idx += 1; }
    if (mcp_arg) |ma| { argv[idx] = ma; idx += 1; }
    if (houtou_arg) |ba| { argv[idx] = ba; idx += 1; }
    if (houtou_model_arg) |bma| { argv[idx] = bma; idx += 1; }
    if (sandbox_arg) |sa| { argv[idx] = sa; idx += 1; }
    if (mem_arg) |ma2| { argv[idx] = ma2; idx += 1; }
    if (cpu_arg) |ca2| { argv[idx] = ca2; idx += 1; }

    // WUKONG env：通知实例（及其后代 haomao→bash，因实例不重设 env 而继承）
    // 所在 socket / daemon pid / 会话 id / 本任务 id（末位供嵌套 client 识别
    // 父任务，阶段 3 nested wukong，§13.3）。克隆 daemon 环境 + 注入，spawn
    // 拷贝进子进程后即可释放。
    var env_map = std.process.Environ.Map.clone(s.environ, s.gpa) catch |e| return e;
    defer env_map.deinit();
    const wukong_val = try std.fmt.allocPrint(a, "{s},{d},{d},{d}", .{ s.paths.socket, platform.pid(), session.id, task.id });
    try env_map.put("WUKONG", wukong_val);

    // 资源记账打点：spawn 前冻结启动时刻（wall_ms 从此算起，FR-7.4）。
    task.started_at = Io.Timestamp.now(s.io, .awake);
    const child = std.process.spawn(s.io, .{
        .argv = argv,
        .stdin = .ignore,
        .stdout = .ignore,
        .stderr = .ignore,
        .environ_map = &env_map,
    }) catch |e| return e; // spawn 失败无子进程：errdefer 关双端
    task.pid = @intCast(child.id.?);
    platform.closeFd(fds[1]); // 子端已随 exec 继承，daemon 侧释放
    child_closed = true;

    // 登记（单线程内无锁）：此后任务对 task_list/task_events 可见。
    s.tasks.append(s.gpa, task) catch |e| {
        platform.killPid(task.pid, .TERM) catch {};
        return e;
    };
    s.running_tasks += 1;
    session.task_count += 1;
    persistSessionMeta(s, session); // 权威任务数随会话元数据行落账（M5）

    // 嵌套归属与祖先链记账（阶段 3 nested wukong）：父任务存在才落账（无效 id
    // → 独立任务）。直接父 children+1；父及其祖先 descendants+1、subtree_running+1。
    // descendants/children 为累计派生数只增不减；subtree_running 随 finalize 递减
    // （见 checkFinalize）。任务 id 单调递增（子 > 父）→ 祖先链有向无环，walk 终止。
    if (parent_id) |pid| {
        if (findTask(s, pid)) |p| {
            task.parent_id = p.id;
            p.children += 1;
            var anc = p;
            while (true) {
                anc.descendants += 1;
                anc.subtree_running += 1;
                if (anc.parent_id == 0) break;
                anc = findTask(s, anc.parent_id) orelse break;
            }
        }
    }

    s.log.log("task {d} spawned name={s} cmd={s} pid={d} session={d}", .{ task.id, task.name, cmd orelse "", task.pid, session.id });
    return task;
}
// ============================================================
// 猴头托管（FR-2，M1c）
// ============================================================

/// 解析真实后端的猴头推理引擎可执行（架构设计 §14.4 符号链接分发）：
/// 优先 env WUKONG_HOUTOU（测试/开发覆盖），其次 ~/.wukong/bin/houtou
/// （符号链接 → 真实文件，WUKONG_HOME 覆盖根目录；daemon 启动只读符号链接），
/// 再退回 wukong 同目录兄弟可执行；均不可得 → HoutouServerMissing。
/// 猴头只有自研 `houtou` 一种后端，不接受 llama-server 之类的外部可执行。
/// 返回路径归调用方（此处 s.gpa）。
fn resolveMonkey(s: *State, a: std.mem.Allocator) ![]u8 {
    if (s.environ.get("WUKONG_HOUTOU")) |p| {
        if (p.len > 0) return a.dupe(u8, p);
    }
    if (s.environ.get("WUKONG_HOUTOU_BIN")) |p| {
        if (p.len > 0) return a.dupe(u8, p);
    }
    const bin_dir = try wukongBinDir(a, s.environ);
    defer a.free(bin_dir);
    // 符号链接 ~/.wukong/bin/houtou（架构设计 §14.4：daemon 只读符号链接）。
    const syml = try std.fs.path.join(a, &.{ bin_dir, "houtou" });
    if (platform.fileExists(syml)) return syml;
    a.free(syml);
    const bundled = try platform.siblingExePath(a, "houtou");
    if (!platform.fileExists(bundled)) {
        a.free(bundled);
        return error.HoutouServerMissing;
    }
    return bundled;
}

/// 猴头落盘目录：$WUKONG_HOME/bin（WUKONG_HOME 非空）或 $HOME/.wukong/bin。
fn wukongBinDir(a: std.mem.Allocator, env: *const std.process.Environ.Map) ![]u8 {
    var parts: [3][]const u8 = .{"", "", ""};
    var n: usize = 0;
    if (env.get("WUKONG_HOME")) |h| {
        if (h.len > 0) {
            parts[0] = h;
            n = 1;
        }
    }
    if (n == 0) {
        const home = env.get("HOME") orelse return error.NoHome;
        if (home.len == 0) return error.NoHome;
        parts[0] = home;
        parts[1] = ".wukong";
        n = 2;
    }
    parts[n] = "bin";
    n += 1;
    return std.fs.path.join(a, parts[0..n]);
}

/// 猴头主目录：$WUKONG_HOME（WUKONG_HOME 非空）或 $HOME/.wukong。
fn wukongHomeDir(a: std.mem.Allocator, env: *const std.process.Environ.Map) ![]u8 {
    if (env.get("WUKONG_HOME")) |h| {
        if (h.len > 0) return a.dupe(u8, h);
    }
    const home = env.get("HOME") orelse return error.NoHome;
    if (home.len == 0) return error.NoHome;
    return std.fs.path.join(a, &.{ home, ".wukong" });
}

/// 首启软硬件探测 → 写 ~/.wukong/env.toml（架构设计 §14.8）。
/// env.toml 已存在则不重写（探测后稳定）；探测/写入失败降级（记日志，
/// daemon 照常跑）——判断不阻塞 daemon 启动。
fn ensureEnvLedger(s: *State) void {
    const a = s.gpa;
    const home = wukongHomeDir(a, s.environ) catch return;
    defer a.free(home);
    const env_path = std.fs.path.join(a, &.{ home, "env.toml" }) catch return;
    defer a.free(env_path);
    if (platform.fileExists(env_path)) return; // 已探测（台账稳定）
    const env = hardware.probe(a);
    const toml = env.toToml(a) catch {
        s.log.log("env: toml 生成失败", .{});
        return;
    };
    defer a.free(toml);
    const fd = platform.openTruncate(env_path) catch {
        s.log.log("env: open {s} 失败", .{env_path});
        return;
    };
    platform.writeAll(fd, toml);
    platform.closeFd(fd);
    s.log.log("env: 首启探测 → {s}（variant={s} tier={s}）", .{ env_path, env.selectVariant(), env.selectModelTier() });
}

/// 托管猴头（houtou_serve）：幂等（已托管 → 等就绪返回当前状态）、自拉（spawn +
/// 就绪等待）。bin 为
/// 连接 arena 切片（随连接结束失效），此处 dupe 进 gpa 长生命周期。
/// model 非空 → 真实自研猴头后端（随包 `houtou` 可执行，daemon 自 wukong 同目录
/// 解析、bin 不接）、GGUF 路径必需、n_ctx 上下文长度（0 → daemon 缺省）、
/// crash_after 须为 null（mock 专属注入概念）、须固定端口（无端口文件机制）。
fn serveMonkey(s: *State, a: std.mem.Allocator, id: u64, bin: ?[]const u8, port: ?u16, crash_after: ?u64, model: ?[]const u8, n_ctx: u64) !ipc.HoutouServeOk {
    const real = model != null;
    // 幂等：已托管 → 等就绪后返回当前状态（重复 serve 不改配置）。
    if (s.monkey.want_running) {
        _ = waitMonkeyReady(s);
        return currentServeOk(s, a, id);
    }
    // 无收养（2026-10 定形）：daemon 只管理自己 spawn 的猴头进程，不支持用户
    // 自管引擎——不收养、不共享、不回收外部进程。端口被无关进程占用时两种
    // 结果都走"不收养"：bind 冲突 → spawn 失败 → want_running=false 返回错误；
    // 或（后端带 SO_REUSEPORT 时）spawn 成功但健康探测失败 → 重启退避 →
    // max_restarts 放弃。两种路径都不杀外部进程、不自动换端口。端口文件只是
    // 本 runtime 的内部状态记录（动态端口学习），不是外部引擎发现机制。
    // 自拉：mock 缺省 → 兄弟 wukong-mock-houtou；真实后端 → 随包自研 `houtou`
    // （env WUKONG_HOUTOU_BIN 覆盖，否则 wukong 同目录兄弟可执行）→ 置托管目标 → spawn。
    const new_bin = if (real) try resolveMonkey(s, s.gpa) else if (bin) |b| try s.gpa.dupe(u8, b) else try platform.siblingExePath(s.gpa, "wukong-mock-houtou");
    if (s.monkey.bin) |old| s.gpa.free(old);
    s.monkey.bin = new_bin;
    // 真实后端：模型路径 dupe 进 gpa 长生命周期。
    if (real) {
        const new_model = try s.gpa.dupe(u8, model orelse return error.HoutouModelMissing);
        if (s.monkey.model) |old| s.gpa.free(old);
        s.monkey.model = new_model;
    } else if (s.monkey.model) |old| {
        s.gpa.free(old);
        s.monkey.model = null;
    }
    s.monkey.real = real;
    s.monkey.fixed_port = port;
    s.monkey.crash_after = crash_after orelse 0;
    s.monkey.n_ctx = n_ctx;
    s.monkey.restarts = 0;
    s.monkey.restart_after = null;
    s.monkey.want_running = true;
    spawnMonkey(s) catch |e| {
        s.monkey.want_running = false;
        return e;
    };
    _ = waitMonkeyReady(s);
    return currentServeOk(s, a, id);
}

/// 派生猴头子进程（argv 现拼现用：spawn 拷贝进子进程后即可释放）。
/// 先清陈旧端口文件；动态端口下子进程写 <dir>/houtou.port 供 waitMonkeyReady
/// 学习。pid 语义 → >0（daemon 派生，纳入监督）。
fn spawnMonkey(s: *State) !void {
    platform.unlinkPath(s.paths.houtou_port); // 陈旧端口文件清掉（spawn 后学习新的）
    const a = s.gpa;
    const bin = s.monkey.bin orelse return error.HoutouBinMissing;
    // 真实自研猴头后端：当前无端口文件机制（固定端口直连）。
    // argv：--host 127.0.0.1 --port <p> -m <model> -c <n_ctx>；就绪判定 =
    // waitMonkeyReady 对固定端口健康探测（spawn 后 port = fixed_port）。
    if (s.monkey.real) {
        const port = s.monkey.fixed_port orelse return error.HoutouPortMissing;
        const n_ctx = if (s.monkey.n_ctx > 0) s.monkey.n_ctx else real_houtou_default_n_ctx;
        const model = s.monkey.model orelse return error.HoutouModelMissing;
        const port_arg = try std.fmt.allocPrint(a, "{d}", .{port});
        defer a.free(port_arg);
        const n_ctx_arg = try std.fmt.allocPrint(a, "{d}", .{n_ctx});
        defer a.free(n_ctx_arg);
        const argv = try a.alloc([]const u8, 9);
        defer a.free(argv);
        argv[0] = bin;
        argv[1] = "--host";
        argv[2] = "127.0.0.1";
        argv[3] = "--port";
        argv[4] = port_arg;
        argv[5] = "-m";
        argv[6] = model;
        argv[7] = "-c";
        argv[8] = n_ctx_arg;
        const child = std.process.spawn(s.io, .{
            .argv = argv,
            .stdin = .ignore,
            .stdout = .ignore,
            .stderr = .ignore,
        }) catch |e| return e; // 无子进程：want_running 由调用方回滚
        s.monkey.pid = @intCast(child.id.?);
        s.monkey.port = s.monkey.fixed_port;
        s.monkey.healthy = false;
        s.monkey.restart_after = null;
        s.log.log("houtou: spawned real 猴头 bin={s} pid={d} port={d} model={s}", .{ bin, s.monkey.pid, port, model });
        return;
    }
    const port_file_arg = try std.fmt.allocPrint(a, "--port-file={s}", .{s.paths.houtou_port});
    defer a.free(port_file_arg);
    const port_arg = if (s.monkey.fixed_port) |p| try std.fmt.allocPrint(a, "--port={d}", .{p}) else null;
    defer if (port_arg) |x| a.free(x);
    const crash_arg = if (s.monkey.crash_after > 0) try std.fmt.allocPrint(a, "--crash-after={d}", .{s.monkey.crash_after}) else null;
    defer if (crash_arg) |x| a.free(x);
    const n_extra: usize = @intFromBool(port_arg != null) + @intFromBool(crash_arg != null);
    const argv = try a.alloc([]const u8, 2 + n_extra);
    defer a.free(argv);
    var idx: usize = 0;
    argv[idx] = bin;
    idx += 1;
    argv[idx] = port_file_arg;
    idx += 1;
    if (port_arg) |p| {
        argv[idx] = p;
        idx += 1;
    }
    if (crash_arg) |c| {
        argv[idx] = c;
        idx += 1;
    }
    const child = std.process.spawn(s.io, .{
        .argv = argv,
        .stdin = .ignore,
        .stdout = .ignore,
        .stderr = .ignore,
    }) catch |e| return e; // 无子进程：want_running 由调用方回滚
    s.monkey.pid = @intCast(child.id.?);
    s.monkey.port = s.monkey.fixed_port;
    s.monkey.healthy = false;
    s.monkey.restart_after = null;
    s.log.log("houtou: spawned bin={s} pid={d}", .{ bin, s.monkey.pid });
}

/// 等猴头就绪：动态端口从端口文件学习；健康探测通过即 true；预算
/// houtou_health_timeout_ms 超时 false。阻塞（一次性请求路径可接受，§13.4）。
fn waitMonkeyReady(s: *State) bool {
    const start = Io.Timestamp.now(s.io, .awake);
    while (true) {
        if (s.shutdown.load(.acquire)) return false;
        if (s.monkey.pid == 0) return false; // 未托管：不健康
        if (s.monkey.port == null and platform.fileExists(s.paths.houtou_port)) {
            s.monkey.port = platform.readPortFile(s.paths.houtou_port) catch null;
        }
        if (s.monkey.port) |p| {
            if (monkeyHealthyAt(s, p)) {
                s.monkey.healthy = true;
                s.monkey.last_health_at = Io.Timestamp.now(s.io, .awake);
                return true;
            }
        }
        if (msSince(start, Io.Timestamp.now(s.io, .awake)) >= houtou_health_timeout_ms) return false;
        Io.sleep(s.io, .fromMilliseconds(@intCast(poll_interval_ms)), .awake) catch return false;
    }
}

/// 单次健康探测：GET /health 200 → true；连接失败/超时/非 200 → false。
/// 用 validate_arena（每轮重置；同步请求内使用安全）。读超时 500ms 兜底
/// 防挂死（mock 应答即时，正常路径微秒级）。
fn monkeyHealthyAt(s: *State, port: u16) bool {
    const a = s.validate_arena.allocator();
    const url = std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{port}) catch return false;
    const client = houtou_mod.Client.init(s.io, a, url, .{ .duration = .{ .raw = Io.Duration.fromMilliseconds(500), .clock = .awake } }) catch return false;
    return client.health(a) catch false;
}

/// 当前托管状态应答（houtou_serve_ok）：url 用连接 arena（应答序列化后即弃）。
fn currentServeOk(s: *State, a: std.mem.Allocator, id: u64) ipc.HoutouServeOk {
    return .{
        .id = id,
        .url = if (s.monkey.port) |p| std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{p}) catch "-" else "-",
        .pid = s.monkey.pid,
        .healthy = s.monkey.healthy,
        .restarts = s.monkey.restarts,
    };
}

/// 状态查询应答（houtou_status_ok）：url 可选（未托管/未就绪 → null）。
fn statusMonkey(s: *State, a: std.mem.Allocator, id: u64) ipc.HoutouStatusOk {
    return .{
        .id = id,
        .want_running = s.monkey.want_running,
        .url = if (s.monkey.port) |p| std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{p}) catch null else null,
        .pid = s.monkey.pid,
        .healthy = s.monkey.healthy,
        .restarts = s.monkey.restarts,
        .model = if (s.monkey.real) s.monkey.model else null,
    };
}

/// 猴头监督步进（reaperStep 末尾，每轮）：崩溃检测 + 健康轮询 + 自动重启。
/// 只监督 daemon 派生（pid>0）。健康轮询 throttle
/// 到 houtou_health_interval_ms；崩溃后延迟 houtou_restart_backoff_ms 再拉起，
/// restarts > max_restarts 放弃（want_running=false，等 exit-empty 收场）。
/// shutdown 期间只收尸不重启（destroyStep 已 SIGTERM，退出回收归它）。
fn monkeyStep(s: *State) void {
    if (!s.monkey.want_running) return;
    const now = Io.Timestamp.now(s.io, .awake);
    if (s.shutdown.load(.acquire)) {
        if (s.monkey.pid > 0) {
            if (platform.reapNb(s.monkey.pid)) |code| {
                s.log.log("houtou: pid={d} exited code={d} (shutdown)", .{ s.monkey.pid, code });
                s.monkey.pid = 0;
            }
        }
        return;
    }
    // 重启延迟已到 → 重拉（restarts 已计）。
    if (s.monkey.restart_after) |at| {
        if (msSince(at, now) < houtou_restart_backoff_ms) return;
        s.monkey.restart_after = null;
        spawnMonkey(s) catch |e| {
            s.log.log("houtou: restart spawn failed: {s}", .{@errorName(e)});
            s.monkey.want_running = false;
            return;
        };
        return;
    }
    if (s.monkey.pid == 0) {
        // 防御：目标置位但无进程（如 spawn 后立即异常）→ 直接重拉。
        spawnMonkey(s) catch |e| {
            s.log.log("houtou: respawn failed: {s}", .{@errorName(e)});
            s.monkey.want_running = false;
        };
        return;
    }
    // 崩溃检测：waitpid 恰好一次（未退出 → null = 存活）。
    if (platform.reapNb(s.monkey.pid)) |code| {
        s.log.log("houtou: pid={d} exited code={d} restarts={d}", .{ s.monkey.pid, code, s.monkey.restarts + 1 });
        s.monkey.pid = 0;
        s.monkey.healthy = false;
        s.monkey.restarts += 1;
        if (s.monkey.restarts > s.monkey.max_restarts) {
            s.log.log("houtou: give up after {d} restarts", .{s.monkey.restarts});
            s.monkey.want_running = false;
            return;
        }
        s.monkey.restart_after = now;
        return;
    }
    // 健康轮询（throttle）：健康状态翻转记录日志。
    if (msSince(s.monkey.last_health_at, now) >= houtou_health_interval_ms) {
        s.monkey.last_health_at = now;
        const was = s.monkey.healthy;
        // 动态端口重启后重新学习端口文件（spawnMonkey 置 port=null，重启路径
        // 不阻塞等就绪；首轮健康轮询即补学）。
        if (s.monkey.port == null and platform.fileExists(s.paths.houtou_port)) {
            s.monkey.port = platform.readPortFile(s.paths.houtou_port) catch null;
        }
        s.monkey.healthy = if (s.monkey.port) |p| monkeyHealthyAt(s, p) else false;
        if (was != s.monkey.healthy) s.log.log("houtou: healthy={} pid={d}", .{ s.monkey.healthy, s.monkey.pid });
    }
}

// ============================================================
// 会话登记与快照
// ============================================================

/// 创建并登记一个会话（id 由 next_session_id 分配；name 抄入会话 arena）。
/// 同时把会话元数据追加进持久化台账（M5），使重启后 session 列表可恢复。
fn createSession(s: *State, name: []const u8) !*Session {
    const session = try createSessionAlloc(s, s.next_session_id, name);
    persistSessionMeta(s, session);
    return session;
}

/// 按显式 id 创建会话（启动台账恢复用）。不写台账——恢复的行本就来自文件。
fn createSessionAlloc(s: *State, id: u64, name: []const u8) !*Session {
    const session = try s.gpa.create(Session);
    errdefer s.gpa.destroy(session);
    session.* = .{
        .id = id,
        .name = undefined,
        .ledger_arena = .init(s.gpa),
        .ledger = .empty,
    };
    if (id >= s.next_session_id) s.next_session_id = id + 1;
    errdefer session.ledger_arena.deinit();
    const a = session.ledger_arena.allocator();
    session.name = try a.dupe(u8, name);
    s.sessions.append(s.gpa, session) catch |e| return e;
    return session;
}

fn findSession(s: *State, session_id: u64) ?*Session {
    for (s.sessions.items) |sess| {
        if (sess.id == session_id) return sess;
    }
    return null;
}

fn findTask(s: *State, task_id: u64) ?*Task {
    for (s.tasks.items) |t| {
        if (t.id == task_id) return t;
    }
    return null;
}

/// 收集以 parent_id 为根的子树中所有未终结任务（BFS，不含 parent_id 自身）。
/// 结果存入 buf，返回实际数量。用于 kill 父时级联杀子。
fn collectSubtree(s: *State, parent_id: u64, buf: []u64) usize {
    var count: usize = 0;
    var queue: [max_tasks]u64 = undefined;
    var head: usize = 0;
    var tail: usize = 0;
    // 初始：父任务入队
    queue[tail] = parent_id;
    tail += 1;
    while (head < tail) : (head += 1) {
        const cur = queue[head];
        // 遍历所有任务，找出 parent_id == cur 的
        for (s.tasks.items) |t| {
            if (t.parent_id == cur and !t.exited) {
                // 加入结果和队列（继续向下搜索）
                if (count < buf.len) {
                    buf[count] = t.id;
                    count += 1;
                }
                if (tail < queue.len) {
                    queue[tail] = t.id;
                    tail += 1;
                }
            }
        }
    }
    return count;
}

/// 从台账恢复一个历史任务对象（M5 扩展：per-task 事件视图跨重启）。
/// 历史任务不占运行资源：pid/uplink_fd 置 -1、exited+drained → finalized，
/// 不再进 taskLoop/reaperStep；name 为空串时是元数据行缺失的兜底。
/// 恢复后任务 id 一并推高全局水位——任务 id 跨重启单调不复用。
fn restoreTask(s: *State, session: *Session, id: u64, name: []const u8) !*Task {
    const task = try s.gpa.create(Task);
    errdefer s.gpa.destroy(task);
    task.* = .{
        .id = id,
        .name = undefined,
        .pid = -1,
        .session = session,
        .uplink_fd = -1,
        .ledger_arena = .init(s.gpa),
        .ledger = .empty,
        .exited = true,
        .drained = true,
        .finalized = true,
    };
    if (id >= s.next_task_id) s.next_task_id = id + 1;
    errdefer task.ledger_arena.deinit();
    const a = task.ledger_arena.allocator();
    task.name = if (name.len > 0) (try a.dupe(u8, name)) else "";
    s.tasks.append(s.gpa, task) catch |e| return e;
    return task;
}

/// 会话列表快照（应答结构随连接 arena，连接结束即释放）。
fn snapshotSessions(s: *State, a: std.mem.Allocator) ![]ipc.SessionSummary {
    const sessions = try a.alloc(ipc.SessionSummary, s.sessions.items.len);
    for (s.sessions.items, 0..) |sess, i| {
        sessions[i] = .{
            .session_id = sess.id,
            .name = sess.name,
            .tasks = sess.task_count,
            .events = sess.next_seq - 1,
        };
    }
    return sessions;
}

/// 任务列表快照（应答结构随连接 arena，连接结束即释放）。
fn snapshotTasks(s: *State, a: std.mem.Allocator) ![]ipc.TaskSummary {
    const now = Io.Timestamp.now(s.io, .awake); // 运行中任务 wall_ms 的统一基准
    const tasks = try a.alloc(ipc.TaskSummary, s.tasks.items.len);
    for (s.tasks.items, 0..) |t, i| {
        tasks[i] = .{
            .task_id = t.id,
            .name = t.name,
            .state = t.state(),
            .session_id = t.session.id,
            .pid = t.pid,
            .events = t.seq,
            .exited = t.exited,
            .drained = t.drained,
            .parent_id = t.parent_id,
            .children = t.children,
            .descendants = t.descendants,
            .subtree_running = t.subtree_running,
            // 资源记账（FR-7.4）：退出后为终结汇总；运行中 wall_ms 实时累计
            .cpu_ms = t.cpu_ms,
            .rss_kb = t.rss_kb,
            .wall_ms = if (t.exited) t.wall_ms else msSince(t.started_at, now),
            .exit_code = t.exit_code,
        };
    }
    return tasks;
}

/// 事件回放快照：seq > since 的事件（since=0 为全量）。task 不存在 → NotFound。
fn snapshotEvents(s: *State, a: std.mem.Allocator, task_id: u64, since: u64) ![]ipc.EventView {
    const task = findTask(s, task_id) orelse return error.NotFound;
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

// ============================================================
// attach 实时推送 / 输出排空
// ============================================================

/// 向 attach 态连接推送会话实时事件。每条连接从其本地游标扫描会话台账，
/// 推送 seq >= attach_next_seq 的事件；失败（OOM / obuf 满）不推进游标 →
/// 下一轮重试，不丢事件。scan_from 记住已扫描位置，避免每轮从头扫。
fn pushAttaches(s: *State) void {
    for (s.conns.items) |c| {
        if (c.closed or c.phase != .attached) continue;
        const session = c.attach_session orelse continue;
        var i = c.attach_scan_from;
        while (i < session.ledger.items.len) : (i += 1) {
            const ev = session.ledger.items[i];
            if (ev.seq < c.attach_next_seq) continue;
            const line = eventFrame(c.arena.allocator(), ev.seq, ev.task_id, ev.raw) catch break;
            if (!appendSend(s, c, line)) break; // 关连接/失败：停，不推进游标
            c.attach_next_seq = ev.seq + 1;
        }
        c.attach_scan_from = i;
    }
}

/// 排空连接输出缓冲（非阻塞写；EAGAIN 留到下一轮由 POLL.OUT 唤醒）。返回
/// false = 写错误（调用方决定关闭）。本函数不调用 closeConn，避免递归。
fn drainObuf(c: *Conn) bool {
    while (c.obuf_start < c.obuf.items.len) {
        const res = platform.writeNb(c.fd, c.obuf.items[c.obuf_start..]);
        switch (res) {
            .written => |n| c.obuf_start += n,
            .again => return true,
            .err => return false,
        }
    }
    c.obuf.clearRetainingCapacity();
    c.obuf_start = 0;
    return true;
}

/// 每轮末尾统一排空所有连接输出缓冲（含无 poll 事件的连接）。
fn drainConns(s: *State) void {
    for (s.conns.items) |c| {
        if (c.closed) continue;
        if (c.obuf_start >= c.obuf.items.len) continue;
        if (!drainObuf(c)) closeConn(s, c);
    }
}

/// 关闭连接（单线程内安全调用）：尽力排空一次输出（不保证成功），关 fd、
/// 标记 closed。phase != .first 才扣 active（未握手不算 live）。
fn closeConn(s: *State, c: *Conn) void {
    if (c.closed) return;
    if (c.obuf_start < c.obuf.items.len) _ = drainObuf(c); // 尽力排空
    platform.closeFd(c.fd);
    c.closed = true;
    if (c.phase != .first) s.active -= 1;
}

/// 追加一行应答到连接输出缓冲；超上限或 OOM → 关连接，返回 false。
fn appendSend(s: *State, c: *Conn, line: []const u8) bool {
    if (c.obuf.items.len + line.len + 1 > conn_obuf_cap) {
        s.log.log("conn {d}: obuf overflow, close", .{c.fd});
        closeConn(s, c);
        return false;
    }
    c.obuf.appendSlice(s.gpa, line) catch {
        closeConn(s, c);
        return false;
    };
    c.obuf.append(s.gpa, '\n') catch {
        closeConn(s, c);
        return false;
    };
    return true;
}

fn appendErr(s: *State, c: *Conn, id: ?u64, code: []const u8, message: []const u8) void {
    const a = c.arena.allocator();
    const line = ipc.responseLine(a, .{ .@"error" = .{ .id = id, .code = code, .message = message } }) catch return;
    _ = appendSend(s, c, line);
}

/// 会话事件帧：{"type":"event","seq":N,"task_id":M,"event":<原始事件 JSON>}。
/// raw 已在上行侧校验为合法 JSON 对象，直接内嵌即合法帧；格式与
/// ipc.responseLine(.event) 等价（本处避免每帧 parse+re-stringify）。
fn eventFrame(a: std.mem.Allocator, seq: u64, task_id: u64, raw: []const u8) ![]u8 {
    return std.fmt.allocPrint(a, "{{\"type\":\"event\",\"seq\":{d},\"task_id\":{d},\"event\":{s}}}", .{ seq, task_id, raw });
}

// ============================================================
// destroy-all / 连接清理 / 退出检查
// ============================================================

/// destroy-all 步进（§13.6，M2.5 ⑤）：shutdown 后每轮推进。首次置 destroy_at
/// 并逐个 SIGTERM 未终结实例（实例走 M2.5 ④ 中断路径优雅收尾：工具经 haomao
/// signal 帧击杀并排干）→ running_tasks 归零则退；destroy_grace_ms 超时对
/// 残留强杀 SIGKILL（KILL 不可忽略）；再宽限 destroy_kill_extra_ms 后退出。
fn destroyStep(s: *State) void {
    if (!s.shutdown.load(.acquire)) return;
    const now = Io.Timestamp.now(s.io, .awake);
    if (!s.destroy_started) {
        s.destroy_started = true;
        s.destroy_at = now;
        s.log.log("exit: shutdown (kill_server / SIGTERM)", .{});
        for (s.tasks.items) |t| {
            if (!t.finalized and !t.exited) {
                platform.killPid(t.pid, .TERM) catch {};
                s.log.log("destroy: task {d} SIGTERM", .{t.id});
            }
        }
        if (s.monkey.pid > 0) {
            platform.killPid(s.monkey.pid, .TERM) catch {};
            s.log.log("destroy: houtou pid={d} SIGTERM", .{s.monkey.pid});
        }
    }
    if (s.running_tasks == 0 and s.monkey.pid <= 0) {
        s.log.log("exit: destroy-all done", .{});
        std.process.exit(0);
    }
    // 有界等待 running_tasks 归零（reaper/uplink 每轮收敛 finalize）。
    if (msSince(s.destroy_at, now) >= destroy_grace_ms and !s.destroy_killed) {
        s.destroy_killed = true;
        s.destroy_stragglers = 0;
        for (s.tasks.items) |t| {
            if (!t.finalized) {
                platform.killPid(t.pid, .KILL) catch {};
                s.destroy_stragglers += 1;
            }
        }
        if (s.monkey.pid > 0) {
            platform.killPid(s.monkey.pid, .KILL) catch {};
            s.destroy_stragglers += 1;
        }
        if (s.destroy_stragglers > 0) {
            s.log.log("destroy: force-killed {d} stragglers", .{s.destroy_stragglers});
        }
    }
    if (msSince(s.destroy_at, now) >= destroy_grace_ms + destroy_kill_extra_ms) {
        s.log.log("destroy: all tasks drained (stragglers={d})", .{s.destroy_stragglers});
        std.process.exit(0);
    }
}

/// 每轮末尾清理已关闭连接（释放 rbuf/obuf/arena/Conn，swapRemove）。不变量：
/// 清理后所有 conns 未关闭，故下轮 buildPoll 槽位 1+i ↔ s.conns[i] 成立。
fn reapConns(s: *State) void {
    var i: usize = 0;
    while (i < s.conns.items.len) {
        const c = s.conns.items[i];
        if (!c.closed) {
            i += 1;
            continue;
        }
        c.rbuf.deinit(s.gpa);
        c.obuf.deinit(s.gpa);
        c.arena.deinit();
        s.gpa.destroy(c);
        _ = s.conns.swapRemove(i); // 不递增 i：重新检查换入的元素
    }
}

/// 退出检查（§13.2）：shutdown 由 destroyStep 负责，这里管启动看门狗与
/// exit-empty。三退出条件：
/// (a) shutdown 置位（kill_server / SIGTERM）；(b) 15s 内无任何会话（启动
/// 看门狗）；(c) 曾有会话后 active==0 且 running_tasks==0 持续空窗宽限
/// （exit-empty）。
fn checkExit(s: *State) void {
    if (s.shutdown.load(.acquire)) return; // destroyStep 负责退出
    const now = Io.Timestamp.now(s.io, .awake);
    if (s.ever_connected) {
        // exit-empty 闸门：active==0 且无运行任务；另有 daemon 派生的猴头
        // （want_running && pid>0）在监管中时不得空窗退出（FR-2：托管期常驻）。
        if (s.active == 0 and s.running_tasks == 0 and !(s.monkey.want_running and s.monkey.pid > 0)) {
            const base = s.last_empty_at orelse now;
            s.last_empty_at = base;
            if (msSince(base, now) >= exit_empty_grace_ms) {
                s.log.log("exit: exit-empty after {d}ms", .{exit_empty_grace_ms});
                std.process.exit(0);
            }
        } else {
            s.last_empty_at = null;
        }
    } else {
        if (msSince(s.started_at, now) >= startup_timeout_ms) {
            s.log.log("exit: no client within {d}ms", .{startup_timeout_ms});
            std.process.exit(0);
        }
    }
}

// ============================================================
// 工具函数
// ============================================================

const Line = struct { line: []const u8, end: usize };

/// 从 buf[start..] 提取下一条完整行（不含 '\n'）。无 '\n' → null。
fn takeLine(buf: []const u8, start: usize) ?Line {
    const nl = std.mem.indexOfScalarPos(u8, buf, start, '\n') orelse return null;
    return .{ .line = buf[start..nl], .end = nl + 1 };
}

/// 压缩 rbuf：把 [end..] 剩余数据前移到头部（行已消费）。原地移动，cap 保留。
fn compactRbuf(rbuf: *std.ArrayList(u8), end: usize) void {
    const rest = rbuf.items.len - end;
    if (rest == 0) {
        rbuf.clearRetainingCapacity();
        return;
    }
    std.mem.copyForwards(u8, rbuf.items[0..rest], rbuf.items[end..]);
    rbuf.shrinkRetainingCapacity(rest);
}

fn msSince(from: Io.Timestamp, to: Io.Timestamp) u64 {
    return @intCast(@max(0, from.durationTo(to).toMilliseconds()));
}

test {
    _ = @import("ipc.zig");
    _ = @import("instance_proto.zig");
    _ = @import("houtou.zig");
}
