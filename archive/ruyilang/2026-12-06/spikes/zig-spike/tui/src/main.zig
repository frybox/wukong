//! wukong TUI spike — libvaxis 0.6.0 on Zig 0.16.0
//!
//! 验证点：
//!   1. 全屏（alt screen）+ 差分渲染 + 键盘 + resize（阶段 0.5 已验）
//!   2. markdown 流式渲染（阶段 3 spike-lite）：token 逐个到达，
//!      每帧对当前缓冲全量重解析（md4c SAX）+ 宽度感知排版 + 词法高亮，
//!      半成品输入（未闭合 fence/强调）不崩不丢字。
//!
//! 键位：q 退出 · space 暂停/恢复流 · c/r 清空重流 · tab 切换 plain/markdown
//!       · ↑↓/jk 滚动（自动跟随解除）· G 恢复跟随 · g 回顶部

const std = @import("std");
const vaxis = @import("vaxis");
const markdown = @import("markdown.zig");

/// 事件类型：vaxis 标准字段名 + 自定义 token 事件（Loop 用 @hasField 探测，
/// 允许 union 里追加自定义载荷 —— 这正是 ACP 事件 / MCP 通知的接入位）。
const SpikeEvent = union(enum) {
    key_press: vaxis.Key,
    winsize: vaxis.Winsize,
    token: TokenEvent,
};

/// token 事件带代际号：tab/c/r 会换新代并清缓冲，队列里滞留的旧代
/// token 一律丢弃 —— 否则旧模式的 token 会混进新模式的缓冲头部。
/// kind 区分思考流 / 回答流（对应真实脑的 reasoning / content 双通道）。
const TokenKind = enum(u1) { think, answer };
const TokenEvent = struct {
    text: []const u8,
    gen: u32,
    kind: TokenKind,
};

// 模拟本地脑的 token 流（plain 模式）：静态切片，线程只传引用，零分配。
const fake_tokens = [_][]const u8{
    "wukong", " ", "spike", " ", "—", " ", "本地脑", "流式", "输出", "模拟", "。",
    "libvaxis", " ", "0.6.0", " ", "差分", "渲染", "，", "每个", "token", "到达",
    "后", "只", "重绘", "变化", "的", "单元格", "。", "\n",
    "支持", "中文", "、", "English", " ", "mixed", " ", "width", "，", "按",
    "字素", "换行", "。", "\n",
    "q", " ", "退出", "，", "space", " ", "暂停", "/", "恢复", "，", "tab", " ",
    "切换", "markdown", " ", "模式", "。", "\n",
};

// 思考流演示文本（独立通道，dim italic 渲染；回答开始自动折叠）
const think_source =
    \\用户要求把 agent TUI 剩下的三类关键输出补测：diff、代码行号、流式思考。
    \\先盘输出形态。diff 是 fenced code（语言标 diff），高亮层按行分类就够——
    \\meta / hunk / +/- / context 五类，不需要 tree-sitter。行号分两种：普通代码块
    \\单列递增；diff 双列 old/new，从 @@ 头解析起点，文件头不占号。
    \\思考流是独立通道（真实对应 reasoning_content / thinking 块），
    \\渲染为 dim italic，回答开始时自动折叠成一行摘要，t 键展开回看。
    \\风险点两个：流式半截的 @@ 头解析不出起点时行号不能乱跳（保持上一状态）；
    \\硬折行的续行 gutter 必须空白，否则行号会重复。都能单测锁死。
    \\好，动手。
    \\
;

// markdown 模式的演示文档：覆盖标题/列表/引用/hr/行内样式/五种代码块（含 diff）。
const md_source =
    \\# wukong 方案速览（markdown 流式渲染 spike）
    \\
    \\这是 **markdown 流式渲染** 的实测：回复正按 token 逐字到达，每次到达后**全量重解析 + 重排版**。支持 *斜体*、`内联代码`、[链接](https://example.com/docs) 与中英文混排 word wrap。
    \\
    \\## 已验证的能力
    \\
    \\1. CommonMark 解析：md4c SAX，链 C，无第三方运行时
    \\2. 宽度感知 word wrap：gwidth，CJK 全宽字素计 2
    \\3. 半成品容错：未闭合 fence / 强调不崩、不丢字
    \\4. 自写词法高亮：zig/c/python/js/ts/json/bash/rust/go + diff 行分类
    \\5. 代码行号：普通块单列；diff 双列 old/new（从 @@ 头解析）
    \\6. 思考流：独立通道 dim italic，回答开始自动折叠，t 展开
    \\
    \\- 无序列表：悬挂缩进对齐
    \\  - 二级条目（嵌套缩进 2 列）
    \\- 回到一级
    \\
    \\> 引用块：dim + italic。
    \\> 第二行 quote，soft break 保留换行。
    \\
    \\---
    \\
    \\## 代码块高亮
    \\
    \\```zig
    \\const std = @import("std");
    \\
    \\/// 词法高亮的 zig 示例
    \\pub fn main() !void {
    \\    var buf: [256]u8 = undefined;
    \\    const s = try std.fmt.bufPrint(&buf, "{d} items", .{42});
    \\    std.debug.print("{s}\n", .{s}); // 行注释
    \\}
    \\```
    \\
    \\```python
    \\def quicksort(xs: list[int]) -> list[int]:
    \\    if len(xs) <= 1:
    \\        return xs
    \\    pivot, *rest = xs[0], xs[1:]
    \\    lo = [x for x in rest if x < pivot]
    \\    hi = [x for x in rest if x >= pivot]
    \\    return quicksort(lo) + [pivot] + quicksort(hi)
    \\```
    \\
    \\```bash
    \\#!/usr/bin/env bash
    \\set -euo pipefail
    \\for f in src/*.zig; do
    \\  echo "checking $f"   # 逐个检查
    \\done
    \\```
    \\
    \\```json
    \\{"name": "wukong", "tui": "zig", "size_kb": 423, "ok": true}
    \\```
    \\
    \\## agent 输出：diff（双列行号 + 行分类着色）
    \\
    \\```diff
    \\diff --git a/src/runtime.zig b/src/runtime.zig
    \\index 3f2a9b1..8c4d7e0 100644
    \\--- a/src/runtime.zig
    \\+++ b/src/runtime.zig
    \\@@ -120,7 +120,9 @@ pub const Runtime = struct {
    \\     pub fn spawn(self: *Runtime, cmd: []const u8) !Pid {
    \\         const child = try self.pool.create();
    \\-        child.cmd = cmd;
    \\+        child.cmd = try self.arena.dupe(u8, cmd);
    \\+        // 命令串来自请求 JSON，生命周期跟 arena 走，不引用栈上切片
    \\+        child.argv = try splitArgs(self.arena, cmd);
    \\         return child.pid;
    \\     }
    \\@@ -331,3 +333,4 @@ fn splitArgs(arena: Allocator, s: []const u8) ![][]const u8
    \\     var it = std.mem.tokenizeScalar(u8, s, ' ');
    \\     while (it.next()) |a| try out.append(arena, a);
    \\     return out.items;
    \\+}
    \\```
    \\
    \\末段长英文测试 word wrap：The quick brown fox jumps over the lazy dog while streaming markdown tokens arrive at irregular intervals and the terminal keeps redrawing only the cells that actually changed, which keeps everything smooth even on slow connections.
    \\
;

// 实际播放的流 = 思考在前、回答在后（模拟真实脑先 reasoning 后 content）
const stream_source = think_source ++ md_source;

const Streamer = struct {
    io: std.Io,
    loop: *vaxis.Loop(SpikeEvent),
    md: *std.atomic.Value(bool), // 指向 App.md_mode
    gen: *std.atomic.Value(u32), // 指向 App.token_gen
    stopped: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    paused: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    idx: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
    pos: std.atomic.Value(usize) = std.atomic.Value(usize).init(0), // md 源字节位
    seen_gen: u32 = 0, // 仅流线程读写

    fn run(self: *Streamer) void {
        var i: usize = 0;
        while (!self.stopped.load(.acquire)) {
            // 换代 = 主线程刚清缓冲（tab/c/r）：从零重流，旧代 token 由主循环丢弃
            const g = self.gen.load(.acquire);
            if (g != self.seen_gen) {
                self.seen_gen = g;
                self.idx.store(0, .release);
                self.pos.store(0, .release);
                i = 0;
            }
            if (self.paused.load(.acquire)) {
                std.Io.sleep(self.io, .fromMilliseconds(50), .awake) catch {};
                continue;
            }
            if (self.md.load(.acquire)) {
                // markdown 模式：按 3–12 字节切段（近似 BPE 子词），
                // 绝不切开 UTF-8 序列 —— 模拟真实流式边界
                const p = self.pos.load(.acquire);
                if (p >= stream_source.len) {
                    std.Io.sleep(self.io, .fromMilliseconds(80), .awake) catch {};
                    continue;
                }
                const jitter: i64 = @intCast(12 + (i *% 31) % 45);
                std.Io.sleep(self.io, .fromMilliseconds(jitter), .awake) catch {};
                var take: usize = 3 + (i *% 7) % 10;
                if (p + take > stream_source.len) take = stream_source.len - p;
                // 思考/回答边界不跨界：跨界 token 会把回答字节并进思考缓冲
                if (p < think_source.len and p + take > think_source.len) take = think_source.len - p;
                while (p + take < stream_source.len and (stream_source[p + take] & 0xC0) == 0x80) take += 1;
                const kind: TokenKind = if (p < think_source.len) .think else .answer;
                _ = self.loop.tryPostEvent(.{ .token = .{ .text = stream_source[p .. p + take], .gen = g, .kind = kind } }) catch {};
                self.pos.store(p + take, .release);
                i +%= 1;
            } else {
                // plain 模式：确定性伪随机间隔（15–55ms）
                const jitter: i64 = @intCast(15 + (i *% 37) % 40);
                std.Io.sleep(self.io, .fromMilliseconds(jitter), .awake) catch {};
                const tok = fake_tokens[i % fake_tokens.len];
                _ = self.loop.tryPostEvent(.{ .token = .{ .text = tok, .gen = g, .kind = .answer } }) catch {};
                i +%= 1;
                self.idx.store(i, .release);
            }
        }
    }
};

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const alloc = std.heap.smp_allocator;

    var tty = try vaxis.Tty.init(io, &tty_write_buffer);
    defer tty.deinit();
    const ttyw = tty.writer();

    var vx = try vaxis.Vaxis.init(io, alloc, init.environ_map, .{});
    defer vx.deinit(alloc, ttyw);

    var loop = vaxis.Loop(SpikeEvent).init(io, &tty, &vx);

    var app = App{
        .io = io,
        .alloc = alloc,
        .vx = &vx,
        .ttyw = ttyw,
        .reply_buf = .empty,
        .think_buf = .empty,
        .last_key_buf = .empty,
    };
    defer app.reply_buf.deinit(alloc);
    defer app.think_buf.deinit(alloc);
    defer app.last_key_buf.deinit(alloc);

    var streamer = Streamer{ .io = io, .loop = &loop, .md = &app.md_mode, .gen = &app.token_gen };
    app.streamer = &streamer;

    var streamer_future = try std.Io.concurrent(io, Streamer.run, .{&streamer});

    try loop.installResizeHandler();
    try loop.start();
    defer loop.stop();

    // 首次渲染前先拿一次尺寸（resize handler 只在变化时发事件）
    if (tty.getWinsize()) |ws| {
        try vx.resize(alloc, ttyw, ws);
    } else |_| {} // 无 tty 环境（CI）：继续，渲染为 0x0

    try vx.enterAltScreen(ttyw);

    try app.render();

    // 主循环：阻塞在事件队列上 —— 键盘、resize、token 都从同一队列出
    outer: while (true) {
        const event = loop.nextEvent() catch break;
        switch (event) {
            .key_press => |key| {
                app.key_total += 1;
                app.describeKey(key);
                if (key.matches('q', .{}) or key.matches(vaxis.Key.escape, .{})) {
                    break :outer;
                } else if (key.matches('c', .{}) or key.matches('r', .{})) {
                    app.clearStreams();
                    _ = app.token_gen.fetchAdd(1, .release); // 换代：流线程从零重流，旧 token 作废
                    vx.queueRefresh();
                } else if (key.matches(' ', .{})) {
                    const now = !app.streamer.paused.load(.acquire);
                    app.streamer.paused.store(now, .release);
                } else if (key.codepoint == '\t') {
                    const now = !app.md_mode.load(.acquire);
                    app.md_mode.store(now, .release);
                    app.clearStreams();
                    app.follow = true;
                    app.scroll = 0;
                    _ = app.token_gen.fetchAdd(1, .release); // 换代：丢弃滞留的旧模式 token
                    vx.queueRefresh();
                } else if (key.matches('t', .{})) {
                    if (app.md_mode.load(.acquire) and app.think_buf.items.len > 0)
                        app.think_expanded = !app.think_expanded;
                } else if (key.matches('k', .{}) or key.matches(vaxis.Key.up, .{})) {
                    app.follow = false;
                    app.scroll -|= 3;
                } else if (key.matches('j', .{}) or key.matches(vaxis.Key.down, .{})) {
                    if (!app.follow) app.scroll +|= 3;
                } else if (key.matches('G', .{})) {
                    app.follow = true;
                } else if (key.matches('g', .{})) {
                    app.follow = false;
                    app.scroll = 0;
                }
            },
            .winsize => |ws| {
                try vx.resize(alloc, ttyw, ws);
                vx.queueRefresh();
            },
            .token => |tok| {
                if (tok.gen != app.token_gen.load(.acquire)) continue; // 滞留旧代 token
                app.token_total += 1;
                switch (tok.kind) {
                    .think => {
                        if (app.think_buf.items.len == 0) app.think_t0_ns = monoNs();
                        try app.think_buf.appendSlice(alloc, tok.text);
                    },
                    .answer => {
                        if (!app.answer_started) {
                            app.answer_started = true;
                            app.think_ms = (monoNs() - app.think_t0_ns) / std.time.ns_per_ms;
                            app.think_expanded = false; // 回答开始：思考自动折叠
                        }
                        try app.reply_buf.appendSlice(alloc, tok.text);
                    },
                }
            },
        }
        try app.render();
    }

    // 收尾：停线程、退 alt screen
    streamer.stopped.store(true, .release);
    _ = streamer_future.await(io);
    try vx.exitAltScreen(ttyw);
    vx.queueRefresh();
    try app.render();
}

/// 单调时钟（ns）。std.time 在 0.16 已无 Timer、posix 层无 clock_gettime
/// 包装 —— 自写双平台版本（全部目标都链 libc）。
extern "kernel32" fn QueryPerformanceFrequency(freq: *i64) callconv(.c) i32;
extern "kernel32" fn QueryPerformanceCounter(t: *i64) callconv(.c) i32;
const CTimespec = extern struct { sec: isize, nsec: isize };
extern fn clock_gettime(clk_id: c_int, tp: *CTimespec) c_int;

fn monoNs() u64 {
    switch (@import("builtin").os.tag) {
        .windows => {
            var freq: i64 = 0;
            var now: i64 = 0;
            if (QueryPerformanceFrequency(&freq) != 0 and freq > 0 and
                QueryPerformanceCounter(&now) != 0)
            {
                return @intCast(@divTrunc(@as(i128, now) * 1_000_000_000, @as(i128, freq)));
            }
            return 0;
        },
        else => {
            var ts: CTimespec = undefined;
            if (clock_gettime(1, &ts) != 0) return 0; // CLOCK_MONOTONIC
            return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
        },
    }
}

const App = struct {
    io: std.Io,
    alloc: std.mem.Allocator,
    vx: *vaxis.Vaxis,
    ttyw: *std.Io.Writer,
    streamer: *Streamer = undefined,

    reply_buf: std.ArrayList(u8),
    think_buf: std.ArrayList(u8), // 思考通道缓冲（独立于回答）
    last_key_buf: std.ArrayList(u8),
    md_mode: std.atomic.Value(bool) = std.atomic.Value(bool).init(true),
    token_gen: std.atomic.Value(u32) = std.atomic.Value(u32).init(0), // 默认 markdown 模式
    follow: bool = true, // 滚动跟随尾部（chat 语义）
    scroll: usize = 0, // 跟随解除后的顶部偏移
    key_total: u64 = 0,
    token_total: u64 = 0,
    render_total: u64 = 0,
    md_last_us: u64 = 0, // 最近一帧 parse+layout 耗时
    md_last_lines: usize = 0,
    // 思考通道状态（主循环线程读写）
    think_t0_ns: u64 = 0,
    think_ms: u64 = 0, // 回答开始时定格
    answer_started: bool = false,
    think_expanded: bool = true,

    /// 清思考 + 回答两路缓冲与阶段状态（c/r、tab 共用）
    fn clearStreams(self: *App) void {
        self.reply_buf.clearRetainingCapacity();
        self.think_buf.clearRetainingCapacity();
        self.token_total = 0;
        self.answer_started = false;
        self.think_ms = 0;
        self.think_t0_ns = 0;
        self.think_expanded = true;
    }

    fn describeKey(self: *App, key: vaxis.Key) void {
        self.last_key_buf.clearRetainingCapacity();
        var aw: std.Io.Writer.Allocating = .init(self.alloc);
        defer aw.deinit();
        const w = &aw.writer;
        if (key.text) |text| {
            w.print("text='{s}' cp=U+{X:0>4} mods=", .{ text, key.codepoint }) catch return;
        } else {
            w.print("cp=U+{X:0>4} mods=", .{key.codepoint}) catch return;
        }
        if (key.mods.shift) w.writeAll("S") catch return;
        if (key.mods.ctrl) w.writeAll("C") catch return;
        if (key.mods.alt) w.writeAll("A") catch return;
        if (!key.mods.shift and !key.mods.ctrl and !key.mods.alt) w.writeAll("-") catch return;
        self.last_key_buf.appendSlice(self.alloc, aw.written()) catch {};
    }

    fn render(self: *App) !void {
        // 帧内存必须活到 vx.render() 结束：vaxis cell 只保存段文本的切片引用
        // （Window.print 不拷贝），renderMarkdown 里提前 deinit 的 arena 会导致
        // UAF —— 曾表现为屏幕残留花行 + SIGSEGV
        var frame_arena = std.heap.ArenaAllocator.init(self.alloc);
        defer frame_arena.deinit();
        const falloc = frame_arena.allocator();

        const win = self.vx.window();
        win.clear();

        const W = win.width;
        const H = win.height;
        if (W == 0 or H == 0) return;

        const status_style: vaxis.Style = .{ .reverse = true };
        const border_style: vaxis.Style = .{ .fg = .{ .index = 4 } };

        // ── 顶栏：标题（反色）
        {
            const bar = win.child(.{ .y_off = 0, .height = 1 });
            const title = if (self.md_mode.load(.acquire))
                " wukong TUI spike · markdown 流式 · md4c + 高亮 + diff/行号/思考 "
            else
                " wukong TUI spike · libvaxis 0.6.0 · zig 0.16.0 ";
            _ = bar.print(&.{.{ .text = title, .style = status_style }}, .{});
        }

        // ── 中区：带边框的正文
        {
            const body = win.child(.{
                .y_off = 1,
                .height = if (H >= 4) H - 3 else 1,
                .border = .{ .style = border_style, .where = .all },
            });
            const inner_w = if (body.width > 2) body.width - 2 else 1;
            const inner_h = if (body.height > 2) body.height - 2 else 1;

            if (self.md_mode.load(.acquire)) {
                self.renderMarkdown(falloc, body, inner_w, inner_h);
            } else {
                self.renderPlain(falloc, body, inner_w, inner_h);
            }
        }

        // ── 状态栏：计数与最后一键
        {
            const bar = win.child(.{ .y_off = if (H >= 3) H - 2 else 1, .height = 1 });
            const paused = self.streamer.paused.load(.acquire);
            const mode = if (self.md_mode.load(.acquire)) "md" else "plain";
            const scroll_state = if (self.follow) "follow" else "scroll";
            const stream_done = self.streamer.pos.load(.acquire) >= stream_source.len;
            const state = if (paused) "PAUSED" else if (self.md_mode.load(.acquire) and
                !self.answer_started and self.think_buf.items.len > 0) "THINKING" else if (stream_done) "DONE" else "STREAMING";
            _ = bar.print(
                &.{.{
                    .text = try std.fmt.allocPrint(
                        falloc,
                        " [{s}] tokens={d} keys={d} renders={d} {s} size={d}x{d} last_key={s}",
                        .{
                            mode,
                            self.token_total,
                            self.key_total,
                            self.render_total,
                            state,
                            W,
                            H,
                            if (self.last_key_buf.items.len > 0) self.last_key_buf.items else "(none)",
                        },
                    ),
                    .style = status_style,
                }},
                .{},
            );
            if (self.md_mode.load(.acquire)) {
                const think_secs: f64 = @as(f64, @floatFromInt(if (self.answer_started)
                    self.think_ms * std.time.ns_per_ms
                else if (self.think_buf.items.len > 0)
                    monoNs() - self.think_t0_ns
                else
                    0)) / 1e9;
                const right = if (self.think_buf.items.len > 0)
                    try std.fmt.allocPrint(
                        falloc,
                        " think={d:.1}s lines={d} parse+layout={d}µs {s}",
                        .{ think_secs, self.md_last_lines, self.md_last_us, scroll_state },
                    )
                else
                    try std.fmt.allocPrint(
                        falloc,
                        " lines={d} parse+layout={d}µs {s}",
                        .{ self.md_last_lines, self.md_last_us, scroll_state },
                    );
                _ = bar.print(&.{.{
                    .text = right,
                    .style = status_style,
                }}, .{ .col_offset = W - 44 });
            }
        }

        // ── 底栏：快捷键提示
        {
            const bar = win.child(.{ .y_off = if (H >= 2) H - 1 else 0, .height = 1 });
            _ = bar.print(
                &.{.{ .text = " q quit · space pause · c/r restart · tab mode · t think · ↑↓/jk/G scroll ", .style = .{ .dim = true } }},
                .{},
            );
        }

        self.render_total += 1;
        try self.vx.render(self.ttyw);
    }

    /// markdown 模式正文：每帧全量 重解析 + 排版（流式关键路径实测）。
    /// 思考通道（独立缓冲）在回答区上方：流式时展开 dim italic，回答开始自动折叠。
    fn renderMarkdown(self: *App, arena: std.mem.Allocator, body: vaxis.Window, inner_w: u16, inner_h: u16) void {
        const t0 = monoNs();
        var all: std.ArrayList(markdown.Line) = .empty;

        if (self.think_buf.items.len > 0) {
            const thinking_now = !self.answer_started;
            const secs: f64 = @as(f64, @floatFromInt(if (thinking_now)
                monoNs() - self.think_t0_ns
            else
                self.think_ms * std.time.ns_per_ms)) / 1e9;
            const raw_lines = std.mem.count(u8, self.think_buf.items, "\n") + 1;
            const head = (if (thinking_now)
                std.fmt.allocPrint(arena, "▚ thinking… {d:.1}s（t 折叠）", .{secs})
            else if (self.think_expanded)
                std.fmt.allocPrint(arena, "▚ thought {d:.1}s · {d} 行（t 折叠）", .{ secs, raw_lines })
            else
                std.fmt.allocPrint(arena, "▚ thought {d:.1}s · {d} 行（t 展开回看）", .{ secs, raw_lines })) catch null;
            if (head) |ht| {
                const hsegs = arena.alloc(vaxis.Segment, 1) catch null;
                if (hsegs) |hs| {
                    hs[0] = .{ .text = ht, .style = .{ .fg = .{ .index = 245 }, .italic = true } };
                    all.append(arena, .{ .segs = hs }) catch {};
                }
            }
            if (self.think_expanded) {
                const note_lines = markdown.layoutNote(arena, self.think_buf.items, inner_w - 2);
                for (note_lines) |ln| {
                    const segs = arena.alloc(vaxis.Segment, ln.segs.len + 1) catch break;
                    segs[0] = .{ .text = "┆ ", .style = .{ .fg = .{ .index = 240 }, .dim = true } };
                    @memcpy(segs[1..], ln.segs);
                    all.append(arena, .{ .segs = segs }) catch break;
                }
            }
            all.append(arena, .{ .segs = &.{} }) catch {}; // 思考与回答之间空一行
        }

        const blocks = markdown.parse(arena, self.reply_buf.items);
        const lines = markdown.layout(arena, blocks, inner_w);
        for (lines) |ln| all.append(arena, ln) catch break;
        self.md_last_us = (monoNs() - t0) / 1000;
        self.md_last_lines = all.items.len;

        // 滚动窗口：follow 时贴底，否则用 scroll 偏移（clamp）
        const total_lines = all.items.len;
        const max_skip = if (total_lines > inner_h) total_lines - inner_h else 0;
        var skip: usize = undefined;
        if (self.follow) {
            skip = max_skip;
            self.scroll = max_skip;
        } else {
            skip = @min(self.scroll, max_skip);
        }

        var row: u16 = 0;
        var idx = skip;
        while (idx < total_lines and row < inner_h) : ({
            idx += 1;
            row += 1;
        }) {
            const segs = all.items[idx].segs;
            if (segs.len == 0) continue;
            _ = body.print(segs, .{ .row_offset = row + 1, .col_offset = 1 });
        }

        // 打字光标：跟随尾部且流未播完
        const streaming = self.streamer.pos.load(.acquire) < stream_source.len;
        if (self.follow and streaming and !self.streamer.paused.load(.acquire) and row < inner_h) {
            _ = body.print(&.{.{
                .text = "▌",
                .style = .{ .fg = .{ .index = 2 }, .blink = true },
            }}, .{ .row_offset = row + 1, .col_offset = 1 });
        }
    }

    /// plain 模式正文：原阶段 0.5 的字素换行演示。
    fn renderPlain(self: *App, arena: std.mem.Allocator, body: vaxis.Window, inner_w: u16, inner_h: u16) void {
        var lines: std.ArrayList([]const u8) = .empty;
        var wrap = LineWrap{
            .alloc = arena,
            .out = &lines,
            .width = inner_w,
            .src = self.reply_buf.items,
        };
        wrap.collect() catch {};

        const skip = if (lines.items.len > inner_h) lines.items.len - inner_h else 0;
        var row: u16 = 0;
        for (lines.items[skip..]) |line| {
            _ = body.print(&.{.{ .text = line }}, .{ .row_offset = row + 1, .col_offset = 1 });
            row += 1;
            if (row >= inner_h) break;
        }
        if (row < inner_h) {
            _ = body.print(&.{.{
                .text = "▌",
                .style = .{ .fg = .{ .index = 2 }, .blink = true },
            }}, .{ .row_offset = row + 1, .col_offset = 1 });
        }
    }
};

/// 简单字素换行：按显示宽度切行（demo 级：按 UTF-8 码点近似，中文按 2 宽估）。
const LineWrap = struct {
    alloc: std.mem.Allocator,
    out: *std.ArrayList([]const u8),
    width: u16,
    src: []const u8,

    fn runeWidth(cp: u21) u2 {
        // CJK 区间粗略 2 宽，其余 1 宽（demo 够用；真实现用 vaxis.gwidth）
        if ((cp >= 0x1100 and cp <= 0x115F) or
            (cp >= 0x2E80 and cp <= 0xA4CF) or
            (cp >= 0xAC00 and cp <= 0xD7A3) or
            (cp >= 0xF900 and cp <= 0xFAFF) or
            (cp >= 0xFE30 and cp <= 0xFE6F) or
            (cp >= 0xFF00 and cp <= 0xFF60) or
            (cp >= 0xFFE0 and cp <= 0xFFE6)) return 2;
        return 1;
    }

    fn collect(self: *LineWrap) !void {
        var start: usize = 0;
        var col: u16 = 0;
        var i: usize = 0;
        while (i < self.src.len) {
            const len = std.unicode.utf8ByteSequenceLength(self.src[i]) catch {
                i += 1;
                continue;
            };
            if (i + len > self.src.len) break;
            const cp = std.unicode.utf8Decode(self.src[i .. i + len]) catch {
                i += len;
                continue;
            };
            if (cp == '\n') {
                try self.out.append(self.alloc, self.src[start..i]);
                i += len;
                start = i;
                col = 0;
                continue;
            }
            col += runeWidth(cp);
            if (col > self.width and i > start) {
                try self.out.append(self.alloc, self.src[start..i]);
                start = i;
                col = runeWidth(cp);
            }
            i += len;
        }
        if (start < self.src.len) {
            try self.out.append(self.alloc, self.src[start..]);
        }
        if (self.src.len == 0) {
            try self.out.append(self.alloc, "");
        }
    }
};

// tty 写缓冲：libvaxis 所有输出经过它
var tty_write_buffer: [64 * 1024]u8 = undefined;
