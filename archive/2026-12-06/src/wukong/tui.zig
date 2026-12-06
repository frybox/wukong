// wukong TUI（FR-3）——vaxis 全屏 attach 客户端
//
// 双线程架构：
//   - reader 线程：阻塞读 socket 帧（attach 回放 + 实时），经 Loop 事件队列
//     投递 DaemonEvent；文本 payload 以 gpa dup 后随事件带出（帧内存按迭代
//     arena reset retain_capacity，带出前不得引用 arena 切片）。
//   - 主线程：vaxis Loop——渲染（markdown/高亮/流式）、键盘（q 分离退出、
//     j/k 滚动、space 暂停、G 跟随、g 顶部）、resize。
// 分离语义：q 时 best-effort 发 detach 帧 → fr.stream.shutdown 解除 reader
// 阻塞读（EOF → 投 disconnect 退出）→ await 收尸 → 0；daemon 关连接/读错 →
// disconnect → 1；协议错 → 2。终端死亡（nextEvent 报错）→ 3。
//
// 纯渲染逻辑（markdown.zig/highlight.zig）与 spike 同源同测，本文件只做
// 事件流 → 缓冲 → 逐帧全量重解析的接入与交互。

const std = @import("std");
const Io = std.Io;
const net = Io.net;
const ipc = @import("ipc.zig");
const instance_proto = @import("instance_proto.zig");
const vaxis = @import("vaxis");
const markdown = @import("tui/markdown.zig");
const i18n = @import("i18n.zig");

/// Loop 事件：vaxis 标准字段 + 自定义 daemon 事件（Loop 用 @hasField 探测）。
const TuiEvent = union(enum) {
    key_press: vaxis.Key,
    winsize: vaxis.Winsize,
    daemon: DaemonEvent,
};

/// daemon 事件流载荷。event.text / error 均为 gpa 独占，主循环处理完即释放。
const DaemonEvent = union(enum) {
    event: struct { seq: u64, text: []u8 },
    replay_done,
    detach_ok: u64, // session_id
    session_close_ok: u64, // session_id
    disconnect, // EOF / 读错：daemon 关闭连接
    @"error": []u8, // daemon 错误帧 message
    protocol_error, // 无法识别的帧
};

/// 把 Loop 事件队列当有界信道投递：队列满（512）则让出重试——事件绝不
/// 丢弃（否则缓冲"全量重解析"的一致性被破坏）；退出路径以 stopped 放行。
fn postDaemon(loop: *vaxis.Loop(TuiEvent), stopped: *const std.atomic.Value(bool), ev: DaemonEvent) void {
    while (!stopped.load(.acquire)) {
        const ok = loop.tryPostEvent(.{ .daemon = ev }) catch false;
        if (ok) return;
        std.Thread.yield() catch {};
    }
}

/// reader 线程：读 attach 帧 → 事件入队。detach_ok/disconnect/协议错即收尾。
const Reader = struct {
    io: Io,
    fr: *net.Stream.Reader,
    gpa: std.mem.Allocator,
    loop: *vaxis.Loop(TuiEvent),
    stopped: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),

    fn run(self: *Reader) void {
        var arena: std.heap.ArenaAllocator = .init(self.gpa);
        defer arena.deinit();
        while (!self.stopped.load(.acquire)) {
            _ = arena.reset(.retain_capacity);
            const a = arena.allocator();
            const resp = readResp(self.fr, a) orelse {
                postDaemon(self.loop, &self.stopped, .disconnect);
                return;
            };
            switch (resp) {
                .event => |ev| {
                    const display = instance_proto.eventDisplay(a, ev.event);
                    const dup = self.gpa.dupe(u8, display) catch {
                        postDaemon(self.loop, &self.stopped, .disconnect);
                        return;
                    };
                    postDaemon(self.loop, &self.stopped, .{ .event = .{ .seq = ev.seq, .text = dup } });
                },
                .replay_done => postDaemon(self.loop, &self.stopped, .replay_done),
                .detach_ok => |d| {
                    postDaemon(self.loop, &self.stopped, .{ .detach_ok = d.session_id });
                    return; // 已分离：reader 结束
                },
                .session_close_ok => |sc| {
                    postDaemon(self.loop, &self.stopped, .{ .session_close_ok = sc.session_id });
                    return; // 会话关闭：reader 结束
                },
                .@"error" => |e| {
                    const dup = self.gpa.dupe(u8, e.message) catch {
                        postDaemon(self.loop, &self.stopped, .disconnect);
                        return;
                    };
                    postDaemon(self.loop, &self.stopped, .{ .@"error" = dup });
                    return;
                },
                else => {
                    postDaemon(self.loop, &self.stopped, .protocol_error);
                    return;
                },
            }
        }
    }
};

/// 读一行并解析为 Response。EOF/解析失败 → null（daemon 不可达/连接关闭）。
fn readResp(fr: *net.Stream.Reader, a: std.mem.Allocator) ?ipc.Response {
    const line = fr.interface.takeDelimiter('\n') catch return null;
    const l = line orelse return null;
    return ipc.parseResponse(a, l) catch null;
}

/// best-effort 发 detach 帧（退出前礼貌通知 daemon；连接随后关闭兜底）。
fn sendDetach(fw: *net.Stream.Writer, a: std.mem.Allocator) void {
    const line = ipc.requestLine(a, .{ .detach = .{ .id = 1 } }) catch return;
    fw.interface.writeAll(line) catch return;
    fw.interface.writeAll("\n") catch return;
    fw.interface.flush() catch return;
}

/// 发送 session_close 帧（关闭会话下所有任务，触发 agent 实例退出）。
fn sendSessionClose(fw: *net.Stream.Writer, a: std.mem.Allocator, session_id: u64) void {
    const line = ipc.requestLine(a, .{ .session_close = .{ .id = 1, .session_id = session_id } }) catch return;
    fw.interface.writeAll(line) catch return;
    fw.interface.writeAll("\n") catch return;
    fw.interface.flush() catch return;
}

// ============================================================
// 渲染（App：事件缓冲 → markdown/高亮/流式）
// ============================================================

const App = struct {
    io: Io,
    gpa: std.mem.Allocator,
    vx: *vaxis.Vaxis,
    ttyw: *std.Io.Writer,
    session_id: u64,
    lang: i18n.Lang,

    // 事件缓冲：全部事件的展示行拼接成的 markdown 文档，逐帧全量重解析。
    buf: std.ArrayList(u8) = .empty,
    events: u64 = 0,
    seq: u64 = 0,
    keys: u64 = 0,
    in_replay: bool = true,
    follow: bool = true, // 滚动跟随尾部（chat 语义）
    scroll: usize = 0, // 跟随解除后的顶部偏移
    paused: bool = false, // 暂停流式刷新（事件仍入缓冲）
    disconnected: bool = false,
    md_last_lines: usize = 0,
    md_last_us: u64 = 0,
    render_total: u64 = 0,

    // 命令输入：以 '/' 开头的命令缓冲
    cmd_buf: [32]u8 = undefined,
    cmd_len: usize = 0,
    in_cmd: bool = false, // 是否正在输入斜杠命令

    /// 追加一个事件的展示行到缓冲。行首 "#<seq> " 中 # 后紧跟数字非 ATX
    /// 标题（CommonMark 要求 # 后空白），按普通段落渲染；输出文本内含的
    /// markdown（fence/强调等）照常由 md4c 解析高亮。
    fn appendEvent(self: *App, seq: u64, text: []const u8) void {
        var hdr: [32]u8 = undefined;
        const h = std.fmt.bufPrint(&hdr, "#{d} ", .{seq}) catch "#? ";
        self.buf.appendSlice(self.gpa, h) catch return;
        self.buf.appendSlice(self.gpa, text) catch return;
        self.buf.appendSlice(self.gpa, "\n") catch return;
        self.events += 1;
        self.seq = seq;
    }

    /// 处理斜杠命令。返回 true 表示命令已识别并执行（如 quit/exit）。
    /// 当前支持的命令：/quit、/exit —— 触发 session_close 正常退出。
    fn processCommand(self: *App) bool {
        const cmd = self.cmd_buf[0..self.cmd_len];
        if (std.mem.eql(u8, cmd, "/quit") or std.mem.eql(u8, cmd, "/exit")) {
            return true; // 命令已识别，由调用方触发 session_close
        }
        return false; // 未知命令，忽略
    }

    fn render(self: *App) !void {
        // 帧内存必须活到 vx.render() 结束：vaxis cell 只保存段文本的切片引用
        // （Window.print 不拷贝），提前 deinit 的 arena 会导致 UAF（spike 踩过）。
        var frame_arena = std.heap.ArenaAllocator.init(self.gpa);
        defer frame_arena.deinit();
        const falloc = frame_arena.allocator();

        const win = self.vx.window();
        win.clear();
        const W = win.width;
        const H = win.height;
        if (W == 0 or H == 0) return;

        const status_style: vaxis.Style = .{ .reverse = true };
        const border_style: vaxis.Style = .{ .fg = .{ .index = 4 } };

        // 顶栏：标题
        {
            const bar = win.child(.{ .y_off = 0, .height = 1 });
            const title = allocPrintL(falloc, self.lang, "tui.title", .{self.session_id}) catch " wukong TUI ";
            _ = bar.print(&.{.{ .text = title, .style = status_style }}, .{});
        }

        // 中区：带边框正文
        {
            const body = win.child(.{
                .y_off = 1,
                .height = if (H >= 4) H - 3 else 1,
                .border = .{ .style = border_style, .where = .all },
            });
            const inner_w = if (body.width > 2) body.width - 2 else 1;
            const inner_h = if (body.height > 2) body.height - 2 else 1;
            self.renderBody(falloc, body, inner_w, inner_h);
        }

        // 状态栏
        {
            const bar = win.child(.{ .y_off = if (H >= 3) H - 2 else 1, .height = 1 });
            const state = if (self.disconnected) "CLOSED" else if (self.paused) "PAUSED" else if (self.in_replay) "REPLAY" else "LIVE";
            const scroll_state = if (self.follow) i18n.t(self.lang, "tui.follow") else i18n.t(self.lang, "tui.scroll");
            const text = std.fmt.allocPrint(
                falloc,
                " [{s}] events={d} seq={d} keys={d} renders={d} {s} size={d}x{d}",
                .{ state, self.events, self.seq, self.keys, self.render_total, scroll_state, W, H },
            ) catch "[err]";
            _ = bar.print(&.{.{ .text = text, .style = status_style }}, .{});
        }

        // 底栏：快捷键提示 或 命令输入
        {
            const bar = win.child(.{ .y_off = if (H >= 2) H - 1 else 0, .height = 1 });
            if (self.in_cmd) {
                // 显示当前命令输入
                const cmd_text = std.fmt.allocPrint(falloc, "{s}", .{self.cmd_buf[0..self.cmd_len]}) catch "/";
                _ = bar.print(&.{.{
                    .text = cmd_text,
                    .style = .{ .fg = .{ .index = 3 } }, // 黄色
                }}, .{});
            } else {
                _ = bar.print(&.{.{
                    .text = i18n.t(self.lang, "tui.help"),
                    .style = .{ .dim = true },
                }}, .{});
            }
        }

        self.render_total += 1;
        try self.vx.render(self.ttyw);
    }

    /// markdown 模式正文：每帧全量重解析 + 宽度感知排版 + 滚动窗口。
    fn renderBody(self: *App, arena: std.mem.Allocator, body: vaxis.Window, inner_w: u16, inner_h: u16) void {
        const t0 = Io.Timestamp.now(self.io, .awake);
        const blocks = markdown.parse(arena, self.buf.items);
        const lines = markdown.layout(arena, blocks, inner_w);
        self.md_last_us = @intCast(@max(0, t0.durationTo(Io.Timestamp.now(self.io, .awake)).toNanoseconds()) / 1000);
        self.md_last_lines = lines.len;

        const total = lines.len;
        const max_skip = if (total > inner_h) total - inner_h else 0;
        var skip: usize = undefined;
        if (self.follow) {
            skip = max_skip;
            self.scroll = max_skip;
        } else {
            skip = @min(self.scroll, max_skip);
        }

        var row: u16 = 0;
        var idx = skip;
        while (idx < total and row < inner_h) : ({
            idx += 1;
            row += 1;
        }) {
            const segs = lines[idx].segs;
            if (segs.len == 0) continue;
            _ = body.print(segs, .{ .row_offset = row + 1, .col_offset = 1 });
        }

        // 打字光标：跟随尾部且流进行中
        if (self.follow and !self.paused and !self.disconnected and row < inner_h) {
            _ = body.print(&.{.{
                .text = "▌",
                .style = .{ .fg = .{ .index = 2 }, .blink = true },
            }}, .{ .row_offset = row + 1, .col_offset = 1 });
        }
    }
};

// ============================================================
// 入口：attach 已成功（attach_ok）后进入全屏事件流
// ============================================================

/// TUI 主流程（client.zig dispatch 的 .attach_ok 分支、cmd==.tui 时调用）。
/// fr/fw 为已握手的 daemon 连接；session_id 为 attach_ok 回显的会话 id。
/// 返回码：0 正常分离 / 1 daemon 关闭 / 2 协议错 / 3 内部错（无 tty 等）。
pub fn run(
    fr: *net.Stream.Reader,
    fw: *net.Stream.Writer,
    gpa: std.mem.Allocator,
    out: *Io.File.Writer,
    env_map: *std.process.Environ.Map,
    session_id: u64,
    lang: i18n.Lang,
) u8 {
    const io = fr.io;

    // 能否驱动 TUI 的信号是「stdin 是 tty」：stdin 脱离终端（CI/重定向/管道）时收不到
    // 按键，事件循环会空转等键。注意 Tty.init 打开的是 /dev/tty（控制终端），在 stdin
    // 被重定向但进程组仍有控制终端时仍能成功——那种场景下进了事件循环只会死等键盘，
    // 故以「stdin 是 tty」为准入门，Tty.init 失败仅兜底。
    const stdin_is_tty = Io.File.isTty(Io.File.stdin(), io) catch false;
    if (!stdin_is_tty) {
        printErr(out, lang, "err.tui_no_tty", .{});
        return 3;
    }

    // Tty.init 失败 = 无控制终端（兜底）→ 走普通 stdout 报错返回。
    var tty_write_buf: [64 * 1024]u8 = undefined;
    var tty = vaxis.Tty.init(io, &tty_write_buf) catch {
        printErr(out, lang, "err.tui_no_tty", .{});
        return 3;
    };
    defer tty.deinit();
    const ttyw = tty.writer();

    var vx = vaxis.init(io, gpa, env_map, .{}) catch {
        printErr(out, lang, "err.tui_vaxis_init", .{});
        return 3;
    };
    defer vx.deinit(gpa, ttyw);

    var loop = vaxis.Loop(TuiEvent).init(io, &tty, &vx);
    var reader = Reader{ .io = io, .fr = fr, .gpa = gpa, .loop = &loop };
    var reader_future = Io.concurrent(io, Reader.run, .{&reader}) catch {
        printErr(out, lang, "err.tui_reader_spawn", .{});
        return 3;
    };

    loop.installResizeHandler() catch {};
    loop.start() catch {
        reader.stopped.store(true, .release);
        _ = reader_future.await(io);
        printErr(out, lang, "err.tui_loop_start", .{});
        return 3;
    };
    defer loop.stop();

    // 首次渲染前先拿一次尺寸（resize handler 只在变化时发事件）
    if (tty.getWinsize()) |ws| {
        vx.resize(gpa, ttyw, ws) catch {};
    } else |_| {} // 无 tty 环境：继续，渲染为 0x0

    vx.enterAltScreen(ttyw) catch {};

    var app = App{ .io = io, .gpa = gpa, .vx = &vx, .ttyw = ttyw, .session_id = session_id, .lang = lang };
    defer app.buf.deinit(gpa);

    app.render() catch {};

    var code: u8 = 0;
    var detached: bool = false;
    var closed: bool = false; // session_close 已发送
    var err_msg: ?[]u8 = null;
    outer: while (true) {
        const event = loop.nextEvent() catch {
            code = 3; // 终端死亡（tty 读错）——仍走退出路径避免 join 死锁
            break :outer;
        };
        switch (event) {
            .key_press => |key| {
                app.keys += 1;
                // 命令模式：收集字符直到回车或 Escape
                if (app.in_cmd) {
                    if (key.matches(vaxis.Key.escape, .{})) {
                        // Escape 取消命令
                        app.in_cmd = false;
                        app.cmd_len = 0;
                    } else if (key.matches(vaxis.Key.enter, .{})) {
                        // 回车执行命令
                        if (app.processCommand()) {
                            // /quit 或 /exit：触发 session_close 正常退出
                            sendSessionClose(fw, gpa, session_id);
                            closed = true;
                        }
                        app.in_cmd = false;
                        app.cmd_len = 0;
                    } else if (key.matches(vaxis.Key.backspace, .{}) or key.matches(vaxis.Key.delete, .{})) {
                        // 退格删除字符
                        if (app.cmd_len > 0) {
                            app.cmd_len -= 1;
                        }
                        if (app.cmd_len == 0) {
                            app.in_cmd = false; // 删除 '/' 后退出命令模式
                        }
                    } else if (key.text) |txt| {
                        // 追加可打印字符
                        for (txt) |c| {
                            if (app.cmd_len < app.cmd_buf.len) {
                                app.cmd_buf[app.cmd_len] = c;
                                app.cmd_len += 1;
                            }
                        }
                    }
                    app.render() catch {};
                    continue;
                }
                if (key.matches('q', .{ .ctrl = true })) {
                    // Ctrl+Q: 正常退出（关闭会话下所有任务）
                    sendSessionClose(fw, gpa, session_id);
                    closed = true;
                } else if (key.matches('q', .{}) or key.matches(vaxis.Key.escape, .{})) {
                    break :outer; // 分离退出（reader 由退出路径 shutdown 解除）
                } else if (key.matches(' ', .{})) {
                    app.paused = !app.paused;
                } else if (key.matches('j', .{}) or key.matches(vaxis.Key.down, .{})) {
                    app.follow = false;
                    app.scroll +|= 3;
                } else if (key.matches('k', .{}) or key.matches(vaxis.Key.up, .{})) {
                    app.follow = false;
                    app.scroll -|= 3;
                } else if (key.matches('G', .{})) {
                    app.follow = true;
                } else if (key.matches('g', .{})) {
                    app.follow = false;
                    app.scroll = 0;
                } else if (key.matches('/', .{})) {
                    // '/' 进入命令模式
                    app.in_cmd = true;
                    app.cmd_len = 1;
                    app.cmd_buf[0] = '/';
                }
                app.render() catch {};
            },
            .winsize => |ws| {
                vx.resize(gpa, ttyw, ws) catch {};
                app.render() catch {};
            },
            .daemon => |d| switch (d) {
                .event => |ev| {
                    app.appendEvent(ev.seq, ev.text);
                    gpa.free(ev.text);
                    // 回放节流：每 32 帧渲染一次；实时逐事件渲染。暂停时不刷。
                    if (!app.paused and (!app.in_replay or (app.events % 32 == 0))) app.render() catch {};
                },
                .replay_done => {
                    app.in_replay = false;
                    app.render() catch {};
                },
                .detach_ok => |sid| {
                    _ = sid;
                    detached = true; // daemon 已确认分离：退出路径不再重发 detach
                    code = 0;
                    break :outer;
                },
                .session_close_ok => |sid| {
                    _ = sid;
                    closed = true; // daemon 已确认关闭会话
                    detached = true; // 也标记为已分离，避免退出时再发 detach
                    code = 0;
                    break :outer;
                },
                .disconnect => {
                    app.disconnected = true;
                    code = 1;
                    break :outer;
                },
                .@"error" => |msg| {
                    err_msg = msg;
                    code = 2;
                    break :outer;
                },
                .protocol_error => {
                    code = 2;
                    break :outer;
                },
            },
        }
    }

    // 退出路径：停 reader 线程并收尸（必须先 shutdown 解除其阻塞读）
    reader.stopped.store(true, .release);
    if (!detached) sendDetach(fw, gpa);
    fr.stream.shutdown(io, .both) catch {};
    _ = reader_future.await(io);
    // 排干队列残留（主循环已退出，未消费），释放事件文本
    while (loop.tryEvent() catch null) |e| {
        if (e == .daemon) {
            switch (e.daemon) {
                .event => |ev| gpa.free(ev.text),
                .@"error" => |msg| gpa.free(msg),
                else => {},
            }
        }
    }

    vx.exitAltScreen(ttyw) catch {};
    vx.queueRefresh();
    app.render() catch {};

    if (err_msg) |m| {
        printErr(out, lang, "err.tui_server_error", .{m});
        gpa.free(m);
    } else if (code == 1) {
        printErr(out, lang, "err.tui_daemon_closed", .{});
    }
    return code;
}

/// 按语言打印 TUI 错误文案（stdout；print 需 comptime fmt → 依语言分支）。
fn printErr(out: *Io.File.Writer, lang: i18n.Lang, comptime key: []const u8, args: anytype) void {
    switch (lang) {
        .zh => out.interface.print(i18n.zh(key), args) catch {},
        .en => out.interface.print(i18n.en(key), args) catch {},
    }
    out.interface.flush() catch {};
}

/// 按语言 allocPrint（allocPrint 需 comptime fmt → 依语言分支取目录文案）。
fn allocPrintL(alloc: std.mem.Allocator, lang: i18n.Lang, comptime key: []const u8, args: anytype) ![]u8 {
    return switch (lang) {
        .zh => std.fmt.allocPrint(alloc, i18n.zh(key), args),
        .en => std.fmt.allocPrint(alloc, i18n.en(key), args),
    };
}

// ============================================================
// 测试：事件 → 缓冲的纯逻辑（渲染依赖终端，不入单测）
// ============================================================

const testing = std.testing;

test "appendEvent：拼接事件头与文本" {
    var app = App{
        .io = undefined,
        .gpa = testing.allocator,
        .vx = undefined,
        .ttyw = undefined,
        .session_id = 1,
        .lang = .zh,
    };
    defer app.buf.deinit(testing.allocator);

    app.appendEvent(3, "output hello");
    app.appendEvent(4, "thinking 思考中");
    try testing.expectEqual(@as(u64, 2), app.events);
    try testing.expectEqual(@as(u64, 4), app.seq);
    try testing.expectEqualStrings("#3 output hello\n#4 thinking 思考中\n", app.buf.items);
}

test "appendEvent：事件头非 ATX 标题（# 后无空白 → 段落）" {
    var app = App{
        .io = undefined,
        .gpa = testing.allocator,
        .vx = undefined,
        .ttyw = undefined,
        .session_id = 1,
        .lang = .zh,
    };
    defer app.buf.deinit(testing.allocator);
    app.appendEvent(12, "tool_call run_shell {}");
    // 首行以 "#12" 开头：md4c 按 CommonMark 不视为标题，仍为段落文本
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const blocks = markdown.parse(a, app.buf.items);
    try testing.expect(blocks.len > 0);
}
