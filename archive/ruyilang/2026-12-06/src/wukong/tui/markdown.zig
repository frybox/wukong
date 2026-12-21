//! markdown 渲染管线：md4c SAX → 块/样式模型 → 宽度感知排版。
//!
//! 流式策略：调用方每帧对「当前已到文本」全量重解析（chat 缓冲 append-only，
//! 几 KB 文档的解析+排版在 µs–ms 级）；半成品输入（未闭合 fence/强调/链接）
//! 由 md4c 按 CommonMark 容错为字面量或吞到文本末 —— 不崩、不丢字。
//!
//! parse/layout 的全部输出（含文本切片）都分配在传入的 arena 上，
//! 源缓冲之后变化不影响本帧结果。
//!
//! 已知取舍（spike-lite 范围）：不支持 GFM 表格/strikethrough/tasklist
//! （md4c flags=0，表格退化为竖线文本）；图片只渲染 alt 文本。

const std = @import("std");
const vaxis = @import("vaxis");
const highlight = @import("highlight.zig");

// zig 0.17: @cImport 随 C translation 移出编译器（"C Translation Moving to External Package"）。
// md4c 的 C 符号仍由 build.zig 的 addCSourceFiles 编译链接；此处 C 绑定改用
// `zig translate-c c-src/md4c/md4c.h` 生成（ABI 由工具保证，勿手改）。
// 重新生成：zig translate-c c-src/md4c/md4c.h > src/wukong/tui/md4c.zig
pub const c = @import("md4c.zig");

// ─────────────────────────── 数据模型 ───────────────────────────

/// 行内样式（SAX span 栈的扁平投影）。
pub const SpanStyle = packed struct {
    bold: bool = false,
    italic: bool = false,
    code: bool = false,
    link: bool = false,
    dim: bool = false, // 思考流等次要文本

    fn eql(a: SpanStyle, b: SpanStyle) bool {
        return a.bold == b.bold and a.italic == b.italic and
            a.code == b.code and a.link == b.link and a.dim == b.dim;
    }
};

pub const Run = struct {
    text: []const u8,
    style: SpanStyle = .{},
};

pub const TextBlock = struct {
    runs: []const Run,
    heading: u3 = 0, // 0 = 普通段落
    quote: bool = false,
    html: bool = false,
    gap_before: bool = true, // 顶层块之间空一行
    indent: u16 = 0, // 换行续行悬挂缩进（列表）
};

pub const CodeBlock = struct {
    lang: []const u8,
    source: []const u8,
};

pub const Block = union(enum) {
    text: TextBlock,
    code: CodeBlock,
    hr: void,
};

// ─────────────────────────── md4c SAX 桥 ───────────────────────────

const ListFrame = struct {
    ordered: bool,
    next: u32,
};

const Builder = struct {
    arena: std.mem.Allocator,
    doc: std.ArrayList(Block) = .empty,
    runs: std.ArrayList(Run) = .empty,
    styles: std.ArrayList(SpanStyle) = .empty, // 栈底恒有一个 plain
    lists: std.ArrayList(ListFrame) = .empty,
    heading: u3 = 0,
    quote_depth: u16 = 0,
    html_depth: u16 = 0,
    pending_indent: u16 = 0,
    in_code: bool = false,
    code_buf: std.ArrayList(u8) = .empty,
    code_lang: []const u8 = "",
    oom: bool = false,

    fn curStyle(self: *const Builder) SpanStyle {
        return self.styles.items[self.styles.items.len - 1];
    }

    /// 追加一段行内文本：同样式的相邻 run 合并；文本 dupe 进 arena。
    fn addText(self: *Builder, text: []const u8) void {
        if (text.len == 0) return;
        const st = self.curStyle();
        if (self.runs.items.len > 0 and self.runs.items[self.runs.items.len - 1].style.eql(st)) {
            const last = &self.runs.items[self.runs.items.len - 1];
            const merged = std.mem.concat(self.arena, u8, &.{ last.text, text }) catch {
                self.oom = true;
                return;
            };
            last.text = merged;
        } else {
            const dup = self.arena.dupe(u8, text) catch {
                self.oom = true;
                return;
            };
            self.runs.append(self.arena, .{ .text = dup, .style = st }) catch {
                self.oom = true;
                return;
            };
        }
    }

    /// 收束当前行内文本为一个块（P/H/LI 结束时调用）。
    fn finishText(self: *Builder) void {
        const indent = self.pending_indent;
        self.pending_indent = 0;
        if (self.runs.items.len == 0) return;
        const runs = self.runs.toOwnedSlice(self.arena) catch {
            self.oom = true;
            return;
        };
        self.doc.append(self.arena, .{ .text = .{
            .runs = runs,
            .heading = self.heading,
            .quote = self.quote_depth > 0,
            .html = self.html_depth > 0,
            .gap_before = self.lists.items.len == 0,
            .indent = indent,
        } }) catch {
            self.oom = true;
            return;
        };
        self.runs = .empty;
        self.heading = 0;
    }
};

fn attrSlice(a: c.MD_ATTRIBUTE) []const u8 {
    if (a.size == 0 or a.text == null) return "";
    const p: [*]const u8 = @ptrCast(a.text);
    return p[0..a.size];
}

/// 解析入口。OOM 时返回已完成的块（spike 容错：不向上抛错）。
pub fn parse(arena: std.mem.Allocator, src: []const u8) []const Block {
    if (src.len == 0) return &.{};
    var b = Builder{ .arena = arena };
    b.styles.append(arena, .{}) catch return &.{};

    const parser = c.MD_PARSER{
        .abi_version = 0,
        .flags = 0,
        .enter_block = enterBlockCb,
        .leave_block = leaveBlockCb,
        .enter_span = enterSpanCb,
        .leave_span = leaveSpanCb,
        .text = textCb,
        .debug_log = null,
        .syntax = null,
    };
    _ = c.md_parse(@ptrCast(src.ptr), @intCast(src.len), @ptrCast(&parser), @ptrCast(&b));
    return b.doc.items;
}

fn enterBlockCb(bt: c.MD_BLOCKTYPE, detail: ?*anyopaque, ud: ?*anyopaque) callconv(.c) c_int {
    const self: *Builder = @ptrCast(@alignCast(ud orelse return 0));
    if (self.oom) return 1;
    switch (bt) {
        c.MD_BLOCK_P => {}, // 文本 run 可能已被 LI 的子弹头开启（loose list）
        c.MD_BLOCK_H => {
            const d: *c.MD_BLOCK_H_DETAIL = @ptrCast(@alignCast(detail.?));
            self.heading = @intCast(@min(@as(c_uint, @intCast(d.level)), 6));
        },
        c.MD_BLOCK_UL => {
            self.lists.append(self.arena, .{ .ordered = false, .next = 1 }) catch {
                self.oom = true;
                return 1;
            };
        },
        c.MD_BLOCK_OL => {
            const d: *c.MD_BLOCK_OL_DETAIL = @ptrCast(@alignCast(detail.?));
            self.lists.append(self.arena, .{ .ordered = true, .next = d.start }) catch {
                self.oom = true;
                return 1;
            };
        },
        c.MD_BLOCK_LI => {
            self.finishText(); // 嵌套列表：上一项先收束
            var prefix_buf: [16]u8 = undefined;
            var prefix: []const u8 = "- ";
            if (self.lists.items.len > 0) {
                const frame = &self.lists.items[self.lists.items.len - 1];
                if (frame.ordered) {
                    prefix = std.fmt.bufPrint(&prefix_buf, "{d}. ", .{frame.next}) catch "- ";
                    frame.next += 1;
                }
            }
            var indent: u16 = if (self.lists.items.len > 1)
                @intCast((self.lists.items.len - 1) * 2)
            else
                0;
            indent += vaxis.gwidth.gwidth(prefix, .unicode);
            self.pending_indent = indent;
            self.addText(prefix);
        },
        c.MD_BLOCK_QUOTE => self.quote_depth += 1,
        c.MD_BLOCK_HR => {
            self.finishText();
            self.doc.append(self.arena, .hr) catch {
                self.oom = true;
                return 1;
            };
        },
        c.MD_BLOCK_CODE => {
            self.finishText();
            const d: *c.MD_BLOCK_CODE_DETAIL = @ptrCast(@alignCast(detail.?));
            self.in_code = true;
            self.code_buf = .empty;
            self.code_lang = attrSlice(d.lang);
        },
        c.MD_BLOCK_HTML => self.html_depth += 1,
        else => {},
    }
    return 0;
}

fn leaveBlockCb(bt: c.MD_BLOCKTYPE, detail: ?*anyopaque, ud: ?*anyopaque) callconv(.c) c_int {
    _ = detail;
    const self: *Builder = @ptrCast(@alignCast(ud orelse return 0));
    if (self.oom) return 1;
    switch (bt) {
        c.MD_BLOCK_P, c.MD_BLOCK_H, c.MD_BLOCK_LI => self.finishText(),
        c.MD_BLOCK_UL, c.MD_BLOCK_OL => _ = self.lists.pop(),
        c.MD_BLOCK_QUOTE => self.quote_depth -= 1,
        c.MD_BLOCK_HTML => self.html_depth -= 1,
        c.MD_BLOCK_CODE => {
            const lang = self.arena.dupe(u8, self.code_lang) catch {
                self.oom = true;
                return 1;
            };
            const source = self.code_buf.toOwnedSlice(self.arena) catch {
                self.oom = true;
                return 1;
            };
            self.doc.append(self.arena, .{ .code = .{
                .lang = lang,
                .source = source,
            } }) catch {
                self.oom = true;
                return 1;
            };
            self.in_code = false;
            self.code_lang = "";
        },
        else => {},
    }
    return 0;
}

fn enterSpanCb(st: c.MD_SPANTYPE, detail: ?*anyopaque, ud: ?*anyopaque) callconv(.c) c_int {
    _ = detail;
    const self: *Builder = @ptrCast(@alignCast(ud orelse return 0));
    if (self.oom) return 1;
    var next = self.curStyle();
    switch (st) {
        c.MD_SPAN_STRONG => next.bold = true,
        c.MD_SPAN_EM => next.italic = true,
        c.MD_SPAN_CODE => next.code = true,
        c.MD_SPAN_A => next.link = true,
        c.MD_SPAN_IMG => next.link = true,
        else => return 0,
    }
    self.styles.append(self.arena, next) catch {
        self.oom = true;
        return 1;
    };
    return 0;
}

fn leaveSpanCb(st: c.MD_SPANTYPE, detail: ?*anyopaque, ud: ?*anyopaque) callconv(.c) c_int {
    _ = detail;
    switch (st) {
        c.MD_SPAN_STRONG, c.MD_SPAN_EM, c.MD_SPAN_CODE, c.MD_SPAN_A, c.MD_SPAN_IMG => {
            const self: *Builder = @ptrCast(@alignCast(ud orelse return 0));
            if (self.styles.items.len > 1) _ = self.styles.pop();
        },
        else => {},
    }
    return 0;
}

fn textCb(tt: c.MD_TEXTTYPE, data: [*c]const u8, size: c.MD_SIZE, ud: ?*anyopaque) callconv(.c) c_int {
    const self: *Builder = @ptrCast(@alignCast(ud orelse return 0));
    if (self.oom) return 1;
    const s = data[0..size];
    if (self.in_code) {
        self.code_buf.appendSlice(self.arena, s) catch {
            self.oom = true;
            return 1;
        };
        return 0;
    }
    switch (tt) {
        c.MD_TEXT_NORMAL, c.MD_TEXT_ENTITY, c.MD_TEXT_CODE, c.MD_TEXT_HTML => self.addText(s),
        c.MD_TEXT_BR, c.MD_TEXT_SOFTBR => self.addText("\n"),
        else => {},
    }
    return 0;
}

// ─────────────────────────── 排版 ───────────────────────────

pub const Segment = vaxis.Segment;
pub const Line = struct { segs: []const Segment };

fn headingStyle(level: u3) vaxis.Style {
    return switch (level) {
        1 => .{ .bold = true, .fg = .{ .index = 220 } },
        2 => .{ .bold = true, .fg = .{ .index = 39 } },
        3 => .{ .bold = true, .fg = .{ .index = 81 } },
        else => .{ .bold = true },
    };
}

fn runStyle(rs: SpanStyle, tb: *const TextBlock) vaxis.Style {
    var st: vaxis.Style = if (tb.heading > 0) headingStyle(tb.heading) else .{};
    if (tb.quote) {
        st.italic = true;
        st.fg = .{ .index = 245 };
    }
    if (tb.html) st.fg = .{ .index = 245 };
    if (rs.bold) st.bold = true;
    if (rs.italic) st.italic = true;
    if (rs.code) st.fg = .{ .index = 80 };
    if (rs.dim) {
        st.fg = .{ .index = 245 };
        st.dim = true;
    }
    if (rs.link) {
        st.fg = .{ .index = 33 };
        st.ul = .{ .index = 33 };
        st.ul_style = .single;
    }
    return st;
}

fn tokStyle(kind: highlight.Kind) vaxis.Style {
    return switch (kind) {
        .plain => .{},
        .keyword => .{ .fg = .{ .index = 141 } },
        .type_ => .{ .fg = .{ .index = 179 } },
        .string => .{ .fg = .{ .index = 114 } },
        .comment => .{ .fg = .{ .index = 245 }, .dim = true },
        .number => .{ .fg = .{ .index = 80 } },
        .preproc => .{ .fg = .{ .index = 209 } },
        .add => .{ .fg = .{ .index = 114 }, .bg = .{ .index = 22 } },
        .del => .{ .fg = .{ .index = 217 }, .bg = .{ .index = 52 } },
        .hunk => .{ .fg = .{ .index = 81 }, .bold = true },
        .meta => .{ .fg = .{ .index = 209 }, .bold = true },
    };
}

fn borderStyle() vaxis.Style {
    return .{ .fg = .{ .index = 240 }, .dim = true };
}

/// 生成 cols 列宽的水平线（U+2500 为 3 字节 UTF-8，按模式重复填充）。
fn fillHLine(arena: std.mem.Allocator, cols: u16) ![]const u8 {
    const n = @as(usize, cols) * 3;
    const buf = try arena.alloc(u8, n);
    var i: usize = 0;
    while (i < n) : (i += 3) {
        buf[i] = 0xE2;
        buf[i + 1] = 0x94;
        buf[i + 2] = 0x80;
    }
    return buf;
}

/// 追加一个 segment；与末尾同样式则合并文本，减少 print 片段数。
fn segAppend(arena: std.mem.Allocator, list: *std.ArrayList(Segment), text: []const u8, style: vaxis.Style) !void {
    if (text.len == 0) return;
    if (list.items.len > 0 and list.items[list.items.len - 1].style.eql(style)) {
        const last = &list.items[list.items.len - 1];
        last.text = try std.mem.concat(arena, u8, &.{ last.text, text });
        return;
    }
    try list.append(arena, .{ .text = text, .style = style });
}

/// 块 → 屏幕行（word wrap，中文等宽字素按 gwidth 计）。
pub fn layout(arena: std.mem.Allocator, blocks: []const Block, width: u16) []const Line {
    var out: std.ArrayList(Line) = .empty;
    for (blocks) |*blk| {
        switch (blk.*) {
            .hr => layoutHr(arena, &out, width) catch return out.items,
            .code => |*cb| layoutCode(arena, &out, cb, width) catch return out.items,
            .text => |*tb| layoutText(arena, &out, tb, width) catch return out.items,
        }
    }
    return out.items;
}

fn layoutText(arena: std.mem.Allocator, out: *std.ArrayList(Line), tb: *const TextBlock, width: u16) !void {
    if (tb.gap_before and out.items.len > 0) try out.append(arena, .{ .segs = &.{} });
    const w = @max(width, 4);
    var wrap = Wrap{
        .arena = arena,
        .out = out,
        .width = w,
        .indent = @min(tb.indent, w - 4),
    };
    for (tb.runs) |run| {
        var chunks = std.mem.splitScalar(u8, run.text, '\n');
        var first = true;
        while (chunks.next()) |chunk| {
            if (!first) try wrap.newline();
            first = false;
            try wrap.addChunk(chunk, runStyle(run.style, tb));
        }
    }
    try wrap.newline();
}

const Wrap = struct {
    arena: std.mem.Allocator,
    out: *std.ArrayList(Line),
    line: std.ArrayList(Segment) = .empty,
    width: u16,
    indent: u16,
    col: u16 = 0,
    pending_space: bool = false,

    fn atLineStart(self: *const Wrap) bool {
        return self.col <= self.indent;
    }

    fn newline(self: *Wrap) !void {
        try self.out.append(self.arena, .{ .segs = try self.line.toOwnedSlice(self.arena) });
        self.line = .empty;
        self.col = 0;
        self.pending_space = false;
        if (self.indent > 0 and self.indent < self.width) {
            const pad = try self.arena.alloc(u8, self.indent);
            @memset(pad, ' ');
            try segAppend(self.arena, &self.line, pad, .{});
            self.col = self.indent;
        }
    }

    fn addChunk(self: *Wrap, chunk: []const u8, style: vaxis.Style) !void {
        var words = std.mem.splitScalar(u8, chunk, ' ');
        while (words.next()) |word| {
            if (word.len == 0) {
                self.pending_space = true; // 连续空格折叠
                continue;
            }
            try self.addWord(word, style);
            self.pending_space = true;
        }
    }

    fn addWord(self: *Wrap, word: []const u8, style: vaxis.Style) !void {
        const w = vaxis.gwidth.gwidth(word, .unicode);
        const space: u16 = if (self.pending_space and !self.atLineStart()) 1 else 0;
        if (!self.atLineStart() and self.col + space + w > self.width and w + self.indent <= self.width) {
            try self.newline(); // 溢出换行，行尾空格丢弃
        } else if (w + self.indent > self.width) {
            if (!self.atLineStart()) try self.newline();
            try self.hardBreak(word, style);
            return;
        }
        if (space == 1) try segAppend(self.arena, &self.line, " ", style);
        try segAppend(self.arena, &self.line, word, style);
        self.col += space + w;
    }

    /// 超长 token（URL/无空格长串/超宽字素）按字素硬断。
    fn hardBreak(self: *Wrap, word: []const u8, style: vaxis.Style) !void {
        var start: usize = 0;
        var idx: usize = 0;
        var it = vaxis.unicode.graphemeIterator(word);
        while (it.next()) |g| {
            const cluster = g.bytes(word);
            const cw = vaxis.gwidth.gwidth(cluster, .unicode);
            if (self.col + cw > self.width and idx > start) {
                try segAppend(self.arena, &self.line, word[start..idx], style);
                try self.newline();
                start = idx;
            }
            self.col += cw;
            idx += cluster.len;
        }
        if (idx > start) try segAppend(self.arena, &self.line, word[start..idx], style);
    }
};

/// diff 行号双列推进器：old 列随 -/context 递增，new 列随 +/context 递增；
/// @@ 头重置两列起点，文件头/mode/rename 行不占号。
const DiffGutter = struct {
    old: usize = 0,
    new: usize = 0,
    max_old: usize = 0,
    max_new: usize = 0,

    const Pair = struct { old: ?usize, new: ?usize };

    fn step(self: *DiffGutter, line: []const u8) Pair {
        var pair = Pair{ .old = null, .new = null };
        switch (highlight.diffLineKind(line)) {
            .hunk => if (highlight.parseHunkHeader(line)) |h| {
                self.old = h.old_start;
                self.new = h.new_start;
            },
            .meta => {},
            .add => {
                pair.new = self.new;
                self.new += 1;
            },
            .del => {
                pair.old = self.old;
                self.old += 1;
            },
            else => { // 上下文行
                pair.old = self.old;
                pair.new = self.new;
                self.old += 1;
                self.new += 1;
            },
        }
        self.max_old = @max(self.max_old, self.old);
        self.max_new = @max(self.max_new, self.new);
        return pair;
    }
};

fn digitsOf(n: usize) usize {
    var d: usize = 1;
    var v = n;
    while (v >= 10) : (v /= 10) d += 1;
    return d;
}

fn spacesOf(arena: std.mem.Allocator, n: usize) ![]const u8 {
    const buf = try arena.alloc(u8, n);
    @memset(buf, ' ');
    return buf;
}

fn padNum(arena: std.mem.Allocator, n: usize, w: usize) ![]const u8 {
    const s = try std.fmt.allocPrint(arena, "{d}", .{n});
    if (s.len >= w) return s;
    const buf = try arena.alloc(u8, w);
    @memset(buf[0 .. w - s.len], ' ');
    @memcpy(buf[w - s.len ..], s);
    return buf;
}

fn layoutCode(arena: std.mem.Allocator, out: *std.ArrayList(Line), cb: *const CodeBlock, width: u16) !void {
    if (out.items.len > 0) try out.append(arena, .{ .segs = &.{} });

    const lg = highlight.langOf(cb.lang);
    const is_diff = lg == .diff;

    var total: usize = 0;
    for (cb.source) |ch| {
        if (ch == '\n') total += 1;
    }

    // 行号数字槽宽：diff 要先扫一遍取 old/new 最大号；普通块按总行数
    const slot: usize = if (is_diff) blk: {
        var dg = DiffGutter{};
        var it = std.mem.splitScalar(u8, cb.source, '\n');
        var n: usize = 0;
        while (it.next()) |l| : (n += 1) {
            if (n == total) break;
            _ = dg.step(l);
        }
        break :blk digitsOf(@max(@max(dg.max_old, dg.max_new), 1));
    } else digitsOf(@max(total, 1));

    // gutter 总宽：" N│"（普通）/ " N M│"（diff）；窄终端放不下则退化为无行号
    const gutter_w: u16 = @intCast(if (is_diff) slot * 2 + 3 else slot + 2);
    const show_gutter = width >= gutter_w + 8;
    const content_w: u16 = if (show_gutter) width - gutter_w else width;

    if (width >= 12) {
        var used: u16 = 4; // "╭─ " + 尾随空格
        var top: std.ArrayList(Segment) = .empty;
        try segAppend(arena, &top, "╭─ ", borderStyle());
        if (cb.lang.len > 0) {
            try segAppend(arena, &top, cb.lang, .{ .fg = .{ .index = 81 }, .bold = true });
            used += vaxis.gwidth.gwidth(cb.lang, .unicode);
        }
        try segAppend(arena, &top, " ", borderStyle());
        const used_after: u16 = if (used < width) width - used else 0;
        try segAppend(arena, &top, try fillHLine(arena, used_after), borderStyle());
        try out.append(arena, .{ .segs = try top.toOwnedSlice(arena) });
    }

    // 源码逐行：行号 gutter → 词法高亮 → 硬折行（不丢内容）
    var src_lines = std.mem.splitScalar(u8, cb.source, '\n');
    var line_no: usize = 0;
    var dg = DiffGutter{};
    while (src_lines.next()) |src_line| : (line_no += 1) {
        if (line_no == total) break; // 末尾 '\n' 切出的空行不渲染

        var prefix_slot: [1]Segment = undefined;
        var cont_slot: [1]Segment = undefined;
        var prefix: []const Segment = &.{};
        var cont: []const Segment = &.{};
        if (show_gutter) {
            const gtext = if (is_diff) blk: {
                const pair = dg.step(src_line); // 先取本行号再推进
                const blank = try spacesOf(arena, slot);
                const o = if (pair.old) |v| try padNum(arena, v, slot) else blank;
                const nw = if (pair.new) |v| try padNum(arena, v, slot) else blank;
                break :blk try std.mem.concat(arena, u8, &.{ " ", o, " ", nw, "│" });
            } else try std.fmt.allocPrint(arena, " {s}│", .{try padNum(arena, line_no + 1, slot)});
            prefix_slot[0] = .{ .text = gtext, .style = borderStyle() };
            prefix = prefix_slot[0..1];
            cont_slot[0] = .{ .text = try spacesOf(arena, gutter_w), .style = borderStyle() };
            cont = cont_slot[0..1];
        }

        var segs: std.ArrayList(Segment) = .empty;
        if (lg) |lang| {
            for (highlight.highlight(arena, lang, src_line)) |sp| {
                try segAppend(arena, &segs, src_line[sp.begin..sp.end], tokStyle(sp.kind));
            }
        } else {
            try segAppend(arena, &segs, src_line, .{});
        }
        try emitHardWrapped(arena, out, segs.items, content_w, prefix, cont);
    }

    if (width >= 12) {
        var bottom: std.ArrayList(Segment) = .empty;
        try segAppend(arena, &bottom, "╰", borderStyle());
        try segAppend(arena, &bottom, try fillHLine(arena, width - 1), borderStyle());
        try out.append(arena, .{ .segs = try bottom.toOwnedSlice(arena) });
    }
}

/// 把一组 segment 按宽度硬折成多行输出（代码块用；无词法换行）。
/// prefix：首行前缀（行号 gutter）；cont：折行续行的前缀（空白 gutter）。
fn emitHardWrapped(arena: std.mem.Allocator, out: *std.ArrayList(Line), segs: []const Segment, width: u16, prefix: []const Segment, cont: []const Segment) !void {
    var cur: std.ArrayList(Segment) = .empty;
    var col: u16 = 0;
    for (prefix) |s| {
        try segAppend(arena, &cur, s.text, s.style);
        col += @intCast(vaxis.gwidth.gwidth(s.text, .unicode));
    }
    for (segs) |seg| {
        var start: usize = 0;
        var idx: usize = 0;
        var it = vaxis.unicode.graphemeIterator(seg.text);
        while (it.next()) |g| {
            const cluster = g.bytes(seg.text);
            const cw = vaxis.gwidth.gwidth(cluster, .unicode);
            if (col + cw > width and idx > start) {
                try segAppend(arena, &cur, seg.text[start..idx], seg.style);
                try out.append(arena, .{ .segs = try cur.toOwnedSlice(arena) });
                cur = .empty;
                col = 0;
                for (cont) |s| {
                    try segAppend(arena, &cur, s.text, s.style);
                    col += @intCast(vaxis.gwidth.gwidth(s.text, .unicode));
                }
                start = idx;
            }
            col += cw;
            idx += cluster.len;
        }
        if (idx > start) try segAppend(arena, &cur, seg.text[start..], seg.style);
    }
    try out.append(arena, .{ .segs = try cur.toOwnedSlice(arena) });
}

/// 思考流等次要文本：不走 markdown 解析，dim + italic 直接换行。
pub fn layoutNote(arena: std.mem.Allocator, text: []const u8, width: u16) []const Line {
    var out: std.ArrayList(Line) = .empty;
    if (text.len == 0) return out.items;
    const runs = arena.alloc(Run, 1) catch return out.items;
    runs[0] = .{ .text = text, .style = .{ .dim = true, .italic = true } };
    const tb = TextBlock{
        .runs = runs,
        .heading = 0,
        .quote = false,
        .html = false,
        .gap_before = false,
        .indent = 0,
    };
    layoutText(arena, &out, &tb, width) catch {};
    return out.items;
}

fn layoutHr(arena: std.mem.Allocator, out: *std.ArrayList(Line), width: u16) !void {
    if (out.items.len > 0) try out.append(arena, .{ .segs = &.{} });
    const buf = try fillHLine(arena, @min(@max(width, 3), 40));
    const segs = try arena.alloc(Segment, 1);
    segs[0] = .{ .text = buf, .style = borderStyle() };
    try out.append(arena, .{ .segs = segs });
}

// ─────────────────────────── tests ───────────────────────────

fn testArena(state: *std.heap.ArenaAllocator) std.mem.Allocator {
    return state.allocator();
}

test "parse: heading + bold + inline code + link" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = testArena(&arena_state);

    const blocks = parse(a, "# T **b** `c` [l](http://e)");
    try std.testing.expectEqual(@as(usize, 1), blocks.len);
    const tb = &blocks[0].text;
    try std.testing.expectEqual(@as(u3, 1), tb.heading);
    var plain_len: usize = 0;
    var bold_len: usize = 0;
    var code_len: usize = 0;
    var link_len: usize = 0;
    for (tb.runs) |run| {
        if (run.style.eql(.{ .bold = true })) bold_len += run.text.len;
        if (run.style.eql(.{ .code = true })) code_len += run.text.len;
        if (run.style.eql(.{ .link = true })) link_len += run.text.len;
        if (run.style.eql(.{})) plain_len += run.text.len;
    }
    try std.testing.expectEqual(@as(usize, 1), bold_len); // "b"
    try std.testing.expectEqual(@as(usize, 1), code_len); // "c"
    try std.testing.expectEqual(@as(usize, 1), link_len); // "l"
    try std.testing.expect(plain_len >= 3); // "T " + " "
}

test "parse: fenced code with lang" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = testArena(&arena_state);

    const blocks = parse(a, "```zig\nfn main() {}\n```\n");
    try std.testing.expectEqual(@as(usize, 1), blocks.len);
    try std.testing.expectEqualStrings("zig", blocks[0].code.lang);
    try std.testing.expectEqualStrings("fn main() {}\n", blocks[0].code.source);
}

test "parse: unclosed fence swallows rest (streaming half-done)" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = testArena(&arena_state);

    const blocks = parse(a, "para\n\n```zig\nfn foo() void");
    try std.testing.expectEqual(@as(usize, 2), blocks.len);
    try std.testing.expectEqualStrings("zig", blocks[1].code.lang);
    // md4c 对 EOF 未闭合 fence 也按整行补给 '\n' —— 流式渲染端已容忍
    try std.testing.expectEqualStrings("fn foo() void\n", blocks[1].code.source);
}

test "parse: unclosed bold stays literal" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = testArena(&arena_state);

    const blocks = parse(a, "**bold");
    try std.testing.expectEqual(@as(usize, 1), blocks.len);
    const tb = &blocks[0].text;
    try std.testing.expect(std.mem.indexOf(u8, tb.runs[0].text, "**") != null);
    for (tb.runs) |run| try std.testing.expect(!run.style.bold);
}

test "parse: ul bullets + hanging indent" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = testArena(&arena_state);

    const blocks = parse(a, "- a\n- b");
    try std.testing.expectEqual(@as(usize, 2), blocks.len);
    try std.testing.expect(std.mem.startsWith(u8, blocks[0].text.runs[0].text, "- "));
    try std.testing.expectEqual(@as(u16, 2), blocks[0].text.indent);
    try std.testing.expect(!blocks[0].text.gap_before); // 列表项之间不空行
}

test "parse: ol numbering" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = testArena(&arena_state);

    const blocks = parse(a, "3. a\n4. b");
    try std.testing.expect(std.mem.startsWith(u8, blocks[0].text.runs[0].text, "3. "));
    try std.testing.expect(std.mem.startsWith(u8, blocks[1].text.runs[0].text, "4. "));
}

test "parse: blockquote + soft break" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = testArena(&arena_state);

    const blocks = parse(a, "> quoted\n> more");
    try std.testing.expectEqual(@as(usize, 1), blocks.len);
    try std.testing.expect(blocks[0].text.quote);
    try std.testing.expect(std.mem.indexOf(u8, blocks[0].text.runs[0].text, "\n") != null);
}

test "layout: word wrap width + CJK width" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = testArena(&arena_state);

    {
        const blocks = parse(a, "aaaa bbbb cccc");
        const lines = layout(a, blocks, 10);
        try std.testing.expectEqual(@as(usize, 2), lines.len);
    }
    {
        const blocks = parse(a, "中中中中中中");
        const lines = layout(a, blocks, 5); // 每行最多 2 个全宽字素
        try std.testing.expectEqual(@as(usize, 3), lines.len);
    }
}

test "layout: code block borders + highlight runs" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = testArena(&arena_state);

    const blocks = parse(a, "```zig\nconst x = 1;\n```");
    const lines = layout(a, blocks, 40);
    try std.testing.expect(lines.len >= 3);
    try std.testing.expect(std.mem.startsWith(u8, lines[0].segs[0].text, "╭─ "));
    // 源码行不止一个样式段（keyword/number 至少分色）
    try std.testing.expect(lines[1].segs.len >= 2);
    try std.testing.expect(std.mem.startsWith(u8, lines[lines.len - 1].segs[0].text, "╰"));
}

test "layout: empty input" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = testArena(&arena_state);
    const lines = layout(a, parse(a, ""), 40);
    try std.testing.expectEqual(@as(usize, 0), lines.len);
}

test "layout: code block line-number gutter" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = testArena(&arena_state);

    const blocks = parse(a, "```zig\nfn a() {}\nfn b() {}\n```");
    const lines = layout(a, blocks, 40);
    // lines[0]=顶边框，lines[1..2]=源码，末行=底边框
    try std.testing.expectEqualStrings(" 1│", lines[1].segs[0].text);
    try std.testing.expectEqualStrings(" 2│", lines[2].segs[0].text);
    // gutter 是独立段（样式 240 dim），源码内容从 segs[1] 起
    try std.testing.expect(std.mem.startsWith(u8, lines[1].segs[1].text, "fn"));
}

test "layout: diff dual old/new gutter numbers" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = testArena(&arena_state);

    const src = "```diff\n" ++
        "--- a/main.zig\n" ++
        "+++ b/main.zig\n" ++
        "@@ -5,3 +5,4 @@\n" ++
        " ctx\n" ++
        "-old\n" ++
        "+new\n" ++
        "+more\n" ++
        "```\n";
    const blocks = parse(a, src);
    const lines = layout(a, blocks, 60);
    // 0=顶边框 1=meta 2=meta 3=hunk 4=ctx 5=del 6=add 7=add 8=底边框
    try std.testing.expectEqualStrings("    │", lines[1].segs[0].text); // meta：双空
    try std.testing.expectEqualStrings("    │", lines[3].segs[0].text); // hunk：双空
    try std.testing.expectEqualStrings(" 5 5│", lines[4].segs[0].text); // 上下文：双号
    try std.testing.expectEqualStrings(" 6  │", lines[5].segs[0].text); // 删除：只有 old
    try std.testing.expectEqualStrings("   6│", lines[6].segs[0].text); // 新增：只有 new
    try std.testing.expectEqualStrings("   7│", lines[7].segs[0].text);
    // diff 内容段有 +/- 着色（与 gutter 样式不同 → 独立段）
    try std.testing.expect(lines[6].segs.len >= 2);
}

test "layout: diff streaming half-done keeps gutter advancing" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = testArena(&arena_state);

    // fence 未闭合 + 最后一行 + 只到一半（流式中途）
    const blocks = parse(a, "```diff\n@@ -12,2 +12,3 @@\n keep\n- drop\n+ add but cut");
    const lines = layout(a, blocks, 60);
    // 0=顶边框 1=hunk 2=ctx 3=del 4=add(截断)；最大行号 14 → 槽宽 2 位
    try std.testing.expectEqualStrings("      │", lines[1].segs[0].text);
    try std.testing.expectEqualStrings(" 12 12│", lines[2].segs[0].text);
    try std.testing.expectEqualStrings(" 13   │", lines[3].segs[0].text);
    try std.testing.expectEqualStrings("    13│", lines[4].segs[0].text);
}

test "layoutNote: dim italic wrap, no markdown semantics" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = testArena(&arena_state);

    const lines = layoutNote(a, "thinking # not a heading\nsecond line", 40);
    try std.testing.expectEqual(@as(usize, 2), lines.len);
    try std.testing.expect(lines[0].segs[0].style.dim);
    try std.testing.expect(lines[0].segs[0].style.italic);
    try std.testing.expect(std.mem.indexOf(u8, lines[0].segs[0].text, "#") != null); // 字面渲染
}
