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
const i18n = @import("i18n.zig");
// TUI（FR-3）：attach 流经 vaxis 全屏渲染的入口（client.zig 只做命令接线，
// 渲染/交互逻辑在 tui.zig 内，纯逻辑部分另测于 tui/markdown.zig 等）。
const tui = @import("tui.zig");

pub const Command = union(enum) {
    info,
    kill_server,
    task_spawn: struct { name: []const u8, cmd: ?[]const u8, goal: ?[]const u8, session: ?[]const u8, mcp: ?[]const u8, brain: ?[]const u8 = null, brain_model: ?[]const u8 = null, sandbox: ?[]const u8 = null, mem_limit_mb: ?u64 = null, cpu_limit_secs: ?u64 = null },
    task_list,
    task_tree,
    task_events: struct { task_id: u64, since: u64 },
    task_kill: u64, // task_id
    session_list,
    session_create: []const u8, // name
    attach: struct { session: ?[]const u8, since: u64 },
    // TUI（FR-3）：与 attach 同协议（attach 帧 + 事件流），展示走 vaxis 全屏。
    tui: struct { session: ?[]const u8, since: u64 },
    model_serve: struct { bin: ?[]const u8, port: ?u16, crash_after: ?u64, real: bool = false, model: ?[]const u8 = null, n_ctx: u64 = 0 },
    model_status,
    model_list,
    model_recommend,
};

const spawn_wait_ms: u64 = 5_000; // 拉起后等 daemon 就绪的上限
const poll_interval_ms: u64 = 50; // 轮询连接间隔

pub fn run(root: *const std.process.Init, cmd: Command, lang: i18n.Lang) u8 {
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
        eprint(lang, "err.compute_paths");
        return 3;
    };
    defer paths.deinit(gpa);

    const stream = ensureDaemon(io, gpa, paths) orelse {
        eprintf(lang, "err.daemon_unreachable", .{paths.socket});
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
    switch (hello(&fr, &fw, gpa, &out, lang)) {
        .ok => {},
        .daemon_gone => return 1,
        .protocol => return 2,
        .internal => return 3,
    }

    // WUKONG env 嵌套识别（§13.3）：被实例拉起（任务命令里跑 wukong）时，
    // daemon 注入 "<socket>,<daemon pid>,<session id>"，据此默认归属该会话。
    const nested = nestedSession(root.environ_map, paths.socket);
    return dispatch(cmd, &fr, &fw, gpa, &out, nested, root.environ_map, lang);
}

const StepResult = enum { ok, daemon_gone, protocol, internal };

fn hello(fr: *net.Stream.Reader, fw: *net.Stream.Writer, gpa: std.mem.Allocator, out: *Io.File.Writer, lang: i18n.Lang) StepResult {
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
                printMsg(out, lang, "err.protocol_mismatch", .{
                    h.protocol_version,
                    ipc.protocol_version,
                });
                return .protocol;
            }
            return .ok;
        },
        .@"error" => |e| {
            printMsg(out, lang, "err.handshake_rejected", .{ e.code, e.message });
            return .protocol;
        },
        else => return .protocol, // 非 hello_ok
    }
}

/// 嵌套上下文（阶段 3 nested wukong）：由 WUKONG env 解析，标识"我是被实例
/// 拉起的子 client"时的会话归属与父任务 id。
const NestedCtx = struct {
    session_id: u64,
    parent_task_id: ?u64,
};

fn dispatch(
    cmd: Command,
    fr: *net.Stream.Reader,
    fw: *net.Stream.Writer,
    gpa: std.mem.Allocator,
    out: *Io.File.Writer,
    nested: ?NestedCtx,
    env_map: *std.process.Environ.Map,
    lang: i18n.Lang,
) u8 {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    // task tree 复用 task_list IPC，渲染侧按父链缩进（见 task_list_ok 分支）。
    const is_tree = (cmd == .task_tree);

    const req: ipc.Request = switch (cmd) {
        .info => .{ .info = .{ .id = 1 } },
        .kill_server => .{ .kill_server = .{ .id = 1 } },
        .task_spawn => |t| blk: {
            const sid = resolveSessionRef(a, fr, fw, out, t.session, nested, lang) orelse {
                printMsg(out, lang, "err.session_not_found", .{});
                return 2;
            };
            break :blk .{ .task_spawn = .{ .id = 1, .name = t.name, .cmd = t.cmd, .goal = t.goal, .session_id = sid, .parent_task_id = if (nested) |n| n.parent_task_id else null, .mcp = t.mcp, .brain = t.brain, .brain_model = t.brain_model, .sandbox = t.sandbox, .mem_limit_mb = t.mem_limit_mb, .cpu_limit_secs = t.cpu_limit_secs } };
        },
        .task_list => .{ .task_list = .{ .id = 1 } },
        .task_tree => .{ .task_list = .{ .id = 1 } },
        .task_events => |t| .{ .task_events = .{ .id = 1, .task_id = t.task_id, .since = t.since } },
        .task_kill => |task_id| .{ .task_kill = .{ .id = 1, .task_id = task_id } },
        .session_list => .{ .session_list = .{ .id = 1 } },
        .session_create => |name| .{ .session_create = .{ .id = 1, .name = name } },
        .attach => |t| blk: {
            const sid = resolveSessionRef(a, fr, fw, out, t.session, nested, lang) orelse {
                printMsg(out, lang, "err.session_not_found", .{});
                return 2;
            };
            break :blk .{ .attach = .{ .id = 1, .session_id = sid, .since = t.since } };
        },
        .tui => |t| blk: {
            // TUI 复用 attach 帧：attach_ok 后由 .attach_ok 分支路由到 tui.run。
            const sid = resolveSessionRef(a, fr, fw, out, t.session, nested, lang) orelse {
                printMsg(out, lang, "err.session_not_found", .{});
                return 2;
            };
            break :blk .{ .attach = .{ .id = 1, .session_id = sid, .since = t.since } };
        },
        .model_serve => |m| .{ .brain_serve = .{ .id = 1, .bin = m.bin, .port = m.port, .crash_after = m.crash_after, .real = m.real, .model = m.model, .n_ctx = m.n_ctx } },
        .model_status => .{ .brain_status = .{ .id = 1 } },
        .model_list => .{ .model_list = .{ .id = 1 } },
        .model_recommend => .{ .model_recommend = .{ .id = 1 } },
    };
    const line = ipc.requestLine(a, req) catch return 3;
    if (!sendLine(fw, line)) return 1;

    const resp = readResp(fr, a) orelse return 1;
    switch (resp) {
        .info_ok => |r| {
            printOut(out, "pid={d}\n", .{r.pid});
            printOut(out, "socket={s}\n", .{r.socket});
            if (nested) |ns| {
                printOut(out, "nested_session={d}\n", .{ns.session_id});
                if (ns.parent_task_id) |pt| printOut(out, "nested_task={d}\n", .{pt});
            }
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
            if (is_tree) {
                renderTaskTree(out, r.tasks);
                return 0;
            }
            // 列名简单对齐：task_id/name/state/session/pid/events/exited/drained，
            // 末尾为嵌套归属与资源记账（parent=0 独立任务；children=直接子任务，
            // descendants=子树累计派生，subtree_running=子树当前未终结；cpu_ms/
            // rss_kb/wall_ms/exit 为资源记账 FR-7.4——exit 运行中为 "-"）。
            for (r.tasks) |t| {
                printOut(out, "{d}\t{s}\t{s}\tsession={d}\tpid={d}\tevents={d}\texited={s}\tdrained={s}\tparent={d}\tchildren={d}\tdescendants={d}\tsubtree_running={d}\tcpu_ms={d}\trss_kb={d}\twall_ms={d}\texit={s}\n", .{
                    t.task_id,
                    t.name,
                    t.state,
                    t.session_id,
                    t.pid,
                    t.events,
                    if (t.exited) "y" else "n",
                    if (t.drained) "y" else "n",
                    t.parent_id,
                    t.children,
                    t.descendants,
                    t.subtree_running,
                    t.cpu_ms,
                    t.rss_kb,
                    t.wall_ms,
                    if (t.exit_code) |c| std.fmt.allocPrint(a, "{d}", .{c}) catch "?" else "-",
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
        .session_list_ok => |r| {
            for (r.sessions) |sess| {
                printOut(out, "{d}\t{s}\ttasks={d}\tevents={d}\n", .{ sess.session_id, sess.name, sess.tasks, sess.events });
            }
            return 0;
        },
        .session_created => |r| {
            printOut(out, "session_created id={d}\n", .{r.session_id});
            return 0;
        },
        .attach_ok => |r| {
            // attach 成功：进入事件流（回放 + 实时由 daemon 推送），直到
            // detach（stdin q/d/detach/exit 或 EOF）或 daemon 关闭。TUI
            // 命令走 vaxis 全屏渲染，普通 attach 走纯文本流。
            if (cmd == .tui) {
                return tui.run(fr, fw, gpa, out, env_map, r.session_id, lang);
            }
            return attachStream(fr, fw, gpa, out, r.session_id, lang);
        },
        .brain_serve_ok => |r| {
            printOut(out, "model_served url={s}\n", .{r.url});
            printOut(out, "pid={d}\n", .{r.pid});
            printOut(out, "healthy={s}\n", .{if (r.healthy) "y" else "n"});
            printOut(out, "restarts={d}\n", .{r.restarts});
            return 0;
        },
        .brain_status_ok => |r| {
            printOut(out, "want_running={s}\n", .{if (r.want_running) "y" else "n"});
            if (r.url) |u| {
                printOut(out, "url={s}\n", .{u});
            } else {
                printOut(out, "url=-\n", .{});
            }
            printOut(out, "pid={d}\n", .{r.pid});
            printOut(out, "healthy={s}\n", .{if (r.healthy) "y" else "n"});
            printOut(out, "restarts={d}\n", .{r.restarts});
            if (r.model) |m| {
                printOut(out, "model={s}\n", .{m});
            }
            return 0;
        },
        .model_list_ok => |r| {
            // 模型目录（FR-2.2）：name/family/params/context/size_mb。
            for (r.models) |m| {
                printOut(out, "{s}\t{s}\t{s}\tctx={d}\t~{d}MB\n", .{ m.name, m.family, m.params, m.context, m.size_mb });
            }
            return 0;
        },
        .model_recommend_ok => |r| {
            // 分级配脑推荐（FR-2.2）：档位 + 推荐模型/量化 + 分级依据。
            printOut(out, "tier={s}（{s}）\n", .{ r.tier, r.tier_display });
            printOut(out, "ram_mb={d}\n", .{r.ram_mb});
            printOut(out, "vram_mb={d}\n", .{r.vram_mb});
            printOut(out, "model={s}\n", .{r.model});
            printOut(out, "quant={s}\n", .{r.quant});
            printOut(out, "size_mb={d}\n", .{r.size_mb});
            printOut(out, "reason={s}\n", .{r.reason});
            return 0;
        },
        .@"error" => |e| {
            printMsg(out, lang, "err.server_error", .{ e.code, e.message });
            return 2;
        },
        else => {
            printMsg(out, lang, "err.unexpected_response", .{});
            return 2;
        },
    }
}

/// task tree 渲染（阶段 3 nested wukong）：从独立任务（parent_id=0）出发按父链
/// 递归缩进打印，子任务缩进一层。tasks 按派生顺序（子 > 父，id 单调递增），
/// 父链有向无环故必然终止。孤儿（父不在表内）兜底归入根层。
fn renderTaskTree(out: *Io.File.Writer, tasks: []const ipc.TaskSummary) void {
    for (tasks) |t| {
        if (isTreeRoot(t, tasks)) renderTreeNode(out, tasks, t, 0);
    }
}

fn isTreeRoot(t: ipc.TaskSummary, tasks: []const ipc.TaskSummary) bool {
    if (t.parent_id == 0) return true;
    for (tasks) |x| if (x.task_id == t.parent_id) return false;
    return true; // 孤儿 → 兜底根
}

fn renderTreeNode(out: *Io.File.Writer, tasks: []const ipc.TaskSummary, t: ipc.TaskSummary, depth: usize) void {
    var i: usize = 0;
    while (i < depth) : (i += 1) printOut(out, "  ", .{});
    printOut(out, "#{d} {s} [{s}] session={d} subtree_running={d} descendants={d}\n", .{
        t.task_id, t.name, t.state, t.session_id, t.subtree_running, t.descendants,
    });
    for (tasks) |c| {
        if (c.parent_id == t.task_id) renderTreeNode(out, tasks, c, depth + 1);
    }
}

/// attach 流（client 侧，§13.3）：分两段。回放段：daemon 在 attach_ok 后
/// 先回放 seq>since 的事件，再发 replay_done 标记交接——此段只读 socket、
/// 逐帧展示回放，不读 stdin（否则 stdin 立即 EOF 时回放会被抢先分离丢弃）。
/// 实时段：双 fd poll（daemon 事件帧与 stdin 命令并行），直到 stdin 收到
/// q/d/detach/exit 或 EOF（发 detach 帧 → 收 detach_ok → 0）；daemon 连接
/// 关闭（EOF/读错）→ 1；协议错误 → 2。
fn attachStream(
    fr: *net.Stream.Reader,
    fw: *net.Stream.Writer,
    gpa: std.mem.Allocator,
    out: *Io.File.Writer,
    session_id: u64,
    lang: i18n.Lang,
) u8 {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    const sock_fd = fr.stream.socket.handle;

    // 回放段：阻塞逐帧读回放事件，直到 replay_done。
    while (true) {
        const resp = readResp(fr, a) orelse {
            printMsg(out, lang, "err.daemon_closed_replay", .{});
            return 1;
        };
        switch (resp) {
            .event => |ev| {
                const display = instance_proto.eventDisplay(a, ev.event);
                printOut(out, "#{d} {s}\n", .{ ev.seq, display });
            },
            .replay_done => |r| {
                _ = r; // 回放结束，进入实时段
                break;
            },
            .detach_ok => |d| {
                printOut(out, "detached session={d}\n", .{d.session_id});
                return 0;
            },
            .@"error" => |e| {
                printMsg(out, lang, "err.server_error", .{ e.code, e.message });
                return 2;
            },
            else => {
                printMsg(out, lang, "err.unexpected_during_replay", .{});
                return 2;
            },
        }
    }

    // 实时段：poll daemon 事件帧与 stdin 命令。
    var pfd = [_]posix.pollfd{
        .{ .fd = sock_fd, .events = posix.POLL.IN, .revents = 0 },
        .{ .fd = posix.STDIN_FILENO, .events = posix.POLL.IN, .revents = 0 },
    };
    while (true) {
        // 用户态缓冲残留（如一次内核突发携带多帧，takeDelimiter 一次 read 全读
        // 入）必须优先消费：poll 只对内核新数据唤醒，滞留缓冲的帧会一直等不到
        // 唤醒，直到 stdin 事件才被读到（§13.3，daemon attachLoop 同款处理）。
        const buffered = fr.interface.end - fr.interface.seek;
        var want_sock = buffered > 0;
        var want_stdin = false;
        if (!want_sock) {
            const rc = posix.poll(&pfd, -1) catch {
                printMsg(out, lang, "err.poll_failed", .{});
                return 3;
            };
            if (rc == 0) continue;
            want_sock = pfd[0].revents != 0;
            want_stdin = pfd[1].revents != 0;
            pfd[0].revents = 0;
            pfd[1].revents = 0;
        }
        if (want_sock) {
            const resp = readResp(fr, a) orelse {
                printMsg(out, lang, "err.daemon_closed_attached", .{});
                return 1;
            };
            switch (resp) {
                .event => |ev| {
                    const display = instance_proto.eventDisplay(a, ev.event);
                    printOut(out, "#{d} {s}\n", .{ ev.seq, display });
                },
                .detach_ok => |d| {
                    printOut(out, "detached session={d}\n", .{d.session_id});
                    return 0;
                },
                .@"error" => |e| {
                    printMsg(out, lang, "err.server_error", .{ e.code, e.message });
                    return 2;
                },
                else => {
                    printMsg(out, lang, "err.unexpected_attached", .{});
                    return 2;
                },
            }
        }
        if (want_stdin) {
            // stdin：EOF → detach；单行命令 q/d/detach/exit → detach；其他忽略。
            var buf: [64]u8 = undefined;
            const n = posix.read(posix.STDIN_FILENO, &buf) catch return 3;
            if (n == 0) {
                if (!sendDetach(fw, a)) return 1;
                return waitDetach(fr, a, out, session_id, lang);
            }
            const line = std.mem.trim(u8, buf[0..n], " \t\r\n");
            if (std.mem.eql(u8, line, "q") or std.mem.eql(u8, line, "d") or
                std.mem.eql(u8, line, "detach") or std.mem.eql(u8, line, "exit"))
            {
                if (!sendDetach(fw, a)) return 1;
                return waitDetach(fr, a, out, session_id, lang);
            }
        }
    }
}

fn sendDetach(fw: *net.Stream.Writer, a: std.mem.Allocator) bool {
    const line = ipc.requestLine(a, .{ .detach = .{ .id = 1 } }) catch return false;
    return sendLine(fw, line);
}

fn waitDetach(fr: *net.Stream.Reader, a: std.mem.Allocator, out: *Io.File.Writer, session_id: u64, lang: i18n.Lang) u8 {
    // detach 已发但 daemon 可能尚有在途事件帧（回放/实时尾随）先于 detach_ok
    // 送达——排干丢弃，直到收到 detach_ok（或错误/连接关闭）。
    while (true) {
        const resp = readResp(fr, a) orelse {
            printMsg(out, lang, "err.daemon_closed_detach", .{});
            return 1;
        };
        switch (resp) {
            .event => |ev| {
                _ = ev; // 已在分离，残余帧无需展示
            },
            .detach_ok => |d| {
                printOut(out, "detached session={d}\n", .{d.session_id});
                return 0;
            },
            .@"error" => |e| {
                printMsg(out, lang, "err.server_error", .{ e.code, e.message });
                return 2;
            },
            else => {
                _ = session_id;
                printMsg(out, lang, "err.unexpected_detach", .{});
                return 2;
            },
        }
    }
}

/// 把会话引用解析为会话 id：数字 → id；名称 → session_list 查表；
/// 缺省 → WUKONG 嵌套会话，再退默认会话（id=1）。未找到 → null。
/// 仅名称路径需要一次 session_list IPC。
fn resolveSessionRef(
    a: std.mem.Allocator,
    fr: *net.Stream.Reader,
    fw: *net.Stream.Writer,
    out: *Io.File.Writer,
    ref: ?[]const u8,
    nested: ?NestedCtx,
    lang: i18n.Lang,
) ?u64 {
    if (ref) |r| {
        if (std.fmt.parseInt(u64, r, 10)) |id| {
            return id;
        } else |_| {
            const line = ipc.requestLine(a, .{ .session_list = .{ .id = 1 } }) catch return null;
            if (!sendLine(fw, line)) return null;
            const resp = readResp(fr, a) orelse return null;
            switch (resp) {
                .session_list_ok => |sl| {
                    for (sl.sessions) |sess| {
                        if (std.mem.eql(u8, sess.name, r)) return sess.session_id;
                    }
                    return null;
                },
                .@"error" => |e| {
                    printMsg(out, lang, "err.server_error", .{ e.code, e.message });
                    return null;
                },
                else => return null,
            }
        }
    }
    return if (nested) |n| n.session_id else 1;
}

/// 从 WUKONG env 解析嵌套上下文：格式 "<socket>,<daemon pid>,<session id>
/// [,<task id>]"（末位为父任务 id，阶段 3 nested wukong；旧版/缺省 → 独立）。
/// socket 字段须与当前 daemon socket 一致才认定"我是被实例拉起的子 client"，
/// 避免误认别家 daemon 的 WUKONG（§13.3）。
fn nestedSession(env_map: *const std.process.Environ.Map, socket: []const u8) ?NestedCtx {
    const wukong = env_map.get("WUKONG") orelse return null;
    var it = std.mem.splitScalar(u8, wukong, ',');
    const sock = it.next() orelse return null;
    _ = it.next() orelse return null; // daemon pid（本阶段不用）
    const sess_str = it.next() orelse return null;
    if (!std.mem.eql(u8, sock, socket)) return null;
    const session_id = std.fmt.parseInt(u64, sess_str, 10) catch return null;
    const parent_task_id: ?u64 = if (it.next()) |tid|
        std.fmt.parseInt(u64, tid, 10) catch null
    else
        null;
    return .{ .session_id = session_id, .parent_task_id = parent_task_id };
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

/// 按语言打印用户可见文案（stdout）。机器可读输出行不走此路径。
/// printOut 需 comptime fmt → 依语言分支取目录中文案（comptime 可求值）。
fn printMsg(out: *Io.File.Writer, lang: i18n.Lang, comptime key: []const u8, args: anytype) void {
    switch (lang) {
        .zh => printOut(out, i18n.zh(key), args),
        .en => printOut(out, i18n.en(key), args),
    }
}

/// 按语言打印用户可见文案（stderr，无格式实参）。
fn eprint(lang: i18n.Lang, comptime key: []const u8) void {
    switch (lang) {
        .zh => std.debug.print(i18n.zh(key), .{}),
        .en => std.debug.print(i18n.en(key), .{}),
    }
}

/// 按语言打印用户可见文案（stderr，带格式实参）。
fn eprintf(lang: i18n.Lang, comptime key: []const u8, args: anytype) void {
    switch (lang) {
        .zh => std.debug.print(i18n.zh(key), args),
        .en => std.debug.print(i18n.en(key), args),
    }
}

// ============================================================
// 拉起（client-first，§13.2）
// ============================================================

fn ensureDaemon(io: Io, gpa: std.mem.Allocator, paths: platform.Paths) ?net.Stream {
    // 1. 直接探测：daemon 已在跑
    if (connectOnce(io, paths.socket)) |s| return s;

    // 1.5 运行目录先就位（0700，属本 uid）：冷启动时 daemon 尚不存在、
    //     目录可能缺失（自定义 XDG / /tmp 回退），锁文件须建在已存在目录内。
    platform.ensureRuntimeDir(paths.dir) catch return null;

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
