//! 键盘事件解析与单行输入编辑器：方向键、历史、中文 UTF-8、括号粘贴都在这里。
const std = @import("std");

pub const Key = union(enum) {
    char: u21,
    enter,
    backspace,
    delete,
    left,
    right,
    up,
    down,
    home,
    end,
    page_up,
    page_down,
    scroll_up,
    scroll_down,
    ctrl_c,
    ctrl_d,
    ctrl_l,
    ctrl_t,
    ctrl_u,
    ctrl_w,
    ctrl_a,
    ctrl_e,
    ctrl_o,
    ctrl_r,
    tab,
    f1,
    f2,
    /// 左键单击，坐标为窗口内 0 起的列/行。
    click: struct { x: usize, y: usize },
    /// 鼠标移动（无按键），坐标为窗口内 0 起的列/行，用于悬停高亮。
    hover: struct { x: usize, y: usize },
    escape,
    paste_begin,
    paste_end,
};

pub const KeyParser = struct {
    allocator: std.mem.Allocator,
    buf: std.ArrayList(u8) = .empty,
    pos: usize = 0,
    pasting: bool = false,

    pub fn init(allocator: std.mem.Allocator) KeyParser {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *KeyParser) void {
        self.buf.deinit(self.allocator);
        self.* = undefined;
    }

    fn compact(self: *KeyParser) void {
        if (self.pos == 0) return;
        const rest = self.buf.items.len - self.pos;
        if (rest == 0) {
            self.buf.clearRetainingCapacity();
            self.pos = 0;
            return;
        }
        std.mem.copyForwards(u8, self.buf.items[0..rest], self.buf.items[self.pos..]);
        self.buf.items.len = rest;
        self.pos = 0;
    }

    pub fn push(self: *KeyParser, bytes: []const u8) !void {
        if (self.pos > 0 and (self.pos >= self.buf.items.len or self.pos > 4096)) self.compact();
        try self.buf.appendSlice(self.allocator, bytes);
    }

    pub fn pendingLen(self: *const KeyParser) usize {
        return self.buf.items.len - self.pos;
    }

    fn remaining(self: *const KeyParser) []const u8 {
        return self.buf.items[self.pos..];
    }

    fn consume(self: *KeyParser, n: usize) void {
        self.pos += n;
        if (self.pos == self.buf.items.len) {
            self.buf.clearRetainingCapacity();
            self.pos = 0;
        }
    }

    /// 独立按 Esc 时终端只发一个 0x1b；调用方在超时后用它把悬挂的 Esc 收成 escape 事件。
    pub fn flushTimeout(self: *KeyParser) ?Key {
        if (self.pasting) return null;
        const rem = self.remaining();
        if (rem.len == 1 and rem[0] == 0x1b) {
            self.consume(1);
            return .escape;
        }
        return null;
    }

    fn leadingInt(text: []const u8) ?usize {
        var i: usize = 0;
        while (i < text.len and text[i] >= '0' and text[i] <= '9') i += 1;
        if (i == 0) return null;
        return std.fmt.parseInt(usize, text[0..i], 10) catch null;
    }

    fn mapCsi(params: []const u8, final: u8) ?Key {
        if (final == 'A' or final == 'B') {
            // 普通上下键保持输入历史语义；带 Shift/Alt/Ctrl 修饰时用于滚动对话。
            if (std.mem.indexOfScalar(u8, params, ';') != null) return if (final == 'A') .scroll_up else .scroll_down;
            return if (final == 'A') .up else .down;
        }
        if (final == 'C') return .right;
        if (final == 'D') return .left;
        if (final == 'H') return .home;
        if (final == 'F') return .end;
        if (final == 'P') return .f1;
        if (final == 'Q') return .f2;
        if (final == '~') {
            const code = leadingInt(params) orelse return null;
            return switch (code) {
                1, 7 => .home,
                4, 8 => .end,
                3 => .delete,
                5 => .page_up,
                6 => .page_down,
                11 => .f1,
                12 => .f2,
                else => null,
            };
        }
        return null;
    }

    fn mapSgrMouse(params: []const u8, final: u8) ?Key {
        if ((final != 'M' and final != 'm') or params.len < 2 or params[0] != '<') return null;
        var b_end: usize = 1;
        while (b_end < params.len and params[b_end] != ';') b_end += 1;
        const b = std.fmt.parseInt(usize, params[1..b_end], 10) catch return null;
        if ((b & 64) != 0) {
            if (final != 'M') return null;
            return switch (b & 3) {
                0 => .scroll_up,
                1 => .scroll_down,
                else => null,
            };
        }
        // 移动事件（带 32 位）只接受左键与无按键两种；按下事件只接受左键。
        const motion = (b & 32) != 0;
        if (final != 'M') return null;
        if (!motion and (b & 3) != 0) return null;
        if (motion and (b & 3) != 0 and (b & 3) != 3) return null;
        // 解析 x;y（SGR 为 1 起，转成 0 起）。
        var x_end = b_end + 1;
        while (x_end < params.len and params[x_end] != ';') x_end += 1;
        if (x_end >= params.len) return null;
        const y_end = std.mem.indexOfScalarPos(u8, params, x_end + 1, ';') orelse params.len;
        const x = std.fmt.parseInt(usize, params[b_end + 1 .. x_end], 10) catch return null;
        const y = std.fmt.parseInt(usize, params[x_end + 1 .. y_end], 10) catch return null;
        if (x == 0 or y == 0) return null;
        return if (motion) .{ .hover = .{ .x = x - 1, .y = y - 1 } } else .{ .click = .{ .x = x - 1, .y = y - 1 } };
    }

    pub fn next(self: *KeyParser) ?Key {
        while (true) {
            const rem = self.remaining();
            if (rem.len == 0) return null;
            if (self.pasting) {
                if (std.mem.startsWith(u8, rem, "\x1b[201~")) {
                    self.consume(9);
                    self.pasting = false;
                    return .paste_end;
                }
                const b = rem[0];
                if (b == '\r' or b == '\n' or b == '\t') {
                    self.consume(1);
                    return .{ .char = ' ' };
                }
                if (b < 0x20) {
                    self.consume(1);
                    continue;
                }
                if (b < 0x80) {
                    self.consume(1);
                    return .{ .char = b };
                }
                const n = std.unicode.utf8ByteSequenceLength(b) catch {
                    self.consume(1);
                    continue;
                };
                if (rem.len < n) return null;
                const cp = std.unicode.utf8Decode(rem[0..n]) catch {
                    self.consume(1);
                    continue;
                };
                self.consume(n);
                return .{ .char = cp };
            }
            const b = rem[0];
            switch (b) {
                0x1b => {
                    if (rem.len < 2) return null;
                    if (rem[1] == '[') {
                        // X10 鼠标上报是 ESC [ M + 3 字节；开启 SGR 后通常不会收到，
                        // 但部分终端仍可能回退到这种格式。
                        if (rem.len >= 3 and rem[2] == 'M') {
                            if (rem.len < 6) return null;
                            const btn = rem[3] -% 32;
                            const mx = @as(usize, rem[4]) -% 33;
                            const my = @as(usize, rem[5]) -% 33;
                            self.consume(6);
                            if ((btn & 64) != 0) {
                                if ((btn & 3) == 0) return .scroll_up;
                                if ((btn & 3) == 1) return .scroll_down;
                            } else if ((btn & 3) == 0 and (btn & 32) == 0) {
                                return .{ .click = .{ .x = mx, .y = my } };
                            } else if (((btn & 3) == 0 or (btn & 3) == 3) and (btn & 32) != 0) {
                                return .{ .hover = .{ .x = mx, .y = my } };
                            }
                            continue;
                        }
                        var idx: usize = 2;
                        var found: ?usize = null;
                        while (idx < rem.len) : (idx += 1) {
                            if (rem[idx] >= 0x40 and rem[idx] <= 0x7e) {
                                found = idx;
                                break;
                            }
                        }
                        const end = found orelse return null;
                        const params = rem[2..end];
                        const final = rem[end];
                        // 先解析再消费：consume 可能清空并毒化整个缓冲区，
                        // 之后 params 切片就失效了。
                        const mapped: ?Key = blk: {
                            if (final == '~' and std.mem.eql(u8, params, "200")) {
                                self.pasting = true;
                                break :blk .paste_begin;
                            }
                            if (final == '~' and std.mem.eql(u8, params, "201")) break :blk .paste_end;
                            if (mapSgrMouse(params, final)) |k| break :blk k;
                            if (mapCsi(params, final)) |k| break :blk k;
                            break :blk null;
                        };
                        self.consume(end + 1);
                        if (mapped) |k| return k;
                        continue;
                    }
                    if (rem[1] == 'O') {
                        if (rem.len < 3) return null;
                        const final = rem[2];
                        self.consume(3);
                        switch (final) {
                            'P' => return .f1,
                            'Q' => return .f2,
                            'H' => return .home,
                            'F' => return .end,
                            'A' => return .up,
                            'B' => return .down,
                            'C' => return .right,
                            'D' => return .left,
                            else => continue,
                        }
                    }
                    // Alt+键：吞掉两个字节，不把后续字符当正文插入。
                    self.consume(2);
                    return .escape;
                },
                '\r' => {
                    if (rem.len >= 2 and rem[1] == '\n') {
                        self.consume(2);
                    } else {
                        self.consume(1);
                    }
                    return .enter;
                },
                '\n' => {
                    self.consume(1);
                    return .enter;
                },
                0x7f, 0x08 => {
                    self.consume(1);
                    return .backspace;
                },
                0x09 => {
                    self.consume(1);
                    return .tab;
                },
                0x03 => {
                    self.consume(1);
                    return .ctrl_c;
                },
                0x04 => {
                    self.consume(1);
                    return .ctrl_d;
                },
                0x0c => {
                    self.consume(1);
                    return .ctrl_l;
                },
                0x14 => {
                    self.consume(1);
                    return .ctrl_t;
                },
                0x15 => {
                    self.consume(1);
                    return .ctrl_u;
                },
                0x17 => {
                    self.consume(1);
                    return .ctrl_w;
                },
                0x01 => {
                    self.consume(1);
                    return .ctrl_a;
                },
                0x05 => {
                    self.consume(1);
                    return .ctrl_e;
                },
                0x0f => {
                    self.consume(1);
                    return .ctrl_o;
                },
                0x12 => {
                    self.consume(1);
                    return .ctrl_r;
                },
                0x00 => {
                    self.consume(1);
                    continue;
                },
                else => {
                    if (b < 0x20) {
                        self.consume(1);
                        continue;
                    }
                    if (b < 0x80) {
                        self.consume(1);
                        return .{ .char = b };
                    }
                    const n = std.unicode.utf8ByteSequenceLength(b) catch {
                        self.consume(1);
                        continue;
                    };
                    if (rem.len < n) return null;
                    const cp = std.unicode.utf8Decode(rem[0..n]) catch {
                        self.consume(1);
                        continue;
                    };
                    self.consume(n);
                    return .{ .char = cp };
                },
            }
        }
    }
};

fn prevBoundary(bytes: []const u8, i: usize) usize {
    if (i == 0) return 0;
    var p = i - 1;
    while (p > 0 and (bytes[p] & 0xc0) == 0x80) p -= 1;
    return p;
}

fn nextBoundary(bytes: []const u8, i: usize) usize {
    if (i >= bytes.len) return bytes.len;
    var p = i + 1;
    while (p < bytes.len and (bytes[p] & 0xc0) == 0x80) p += 1;
    return p;
}

pub const LineEditor = struct {
    allocator: std.mem.Allocator,
    text: std.ArrayList(u8) = .empty,
    cursor: usize = 0,
    history: std.ArrayList([]u8) = .empty,
    hist_at: ?usize = null,
    draft: std.ArrayList(u8) = .empty,

    pub fn init(allocator: std.mem.Allocator) LineEditor {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *LineEditor) void {
        self.text.deinit(self.allocator);
        for (self.history.items) |h| self.allocator.free(h);
        self.history.deinit(self.allocator);
        self.draft.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn value(self: *const LineEditor) []const u8 {
        return self.text.items;
    }

    pub fn setText(self: *LineEditor, bytes: []const u8) !void {
        self.text.clearRetainingCapacity();
        try self.text.appendSlice(self.allocator, bytes);
        self.cursor = self.text.items.len;
        self.hist_at = null;
    }

    fn resetEditHistory(self: *LineEditor) void {
        self.hist_at = null;
    }

    pub fn clear(self: *LineEditor) void {
        self.text.clearRetainingCapacity();
        self.cursor = 0;
        self.resetEditHistory();
    }

    pub fn insertCodepoint(self: *LineEditor, cp: u21) !void {
        if (cp == '\r' or cp == '\n' or cp == '\t') {
            return self.insertCodepoint(' ');
        }
        if (cp < 0x20 or cp == 0x7f) return;
        var buf: [4]u8 = undefined;
        const n = std.unicode.utf8Encode(cp, &buf) catch return;
        try self.text.insertSlice(self.allocator, self.cursor, buf[0..n]);
        self.cursor += n;
        self.resetEditHistory();
    }

    pub fn backspace(self: *LineEditor) void {
        if (self.cursor == 0) return;
        const start = prevBoundary(self.text.items, self.cursor);
        const n = self.cursor - start;
        std.mem.copyForwards(u8, self.text.items[start..], self.text.items[self.cursor..]);
        self.text.items.len -= n;
        self.cursor = start;
        self.resetEditHistory();
    }

    pub fn delete(self: *LineEditor) void {
        if (self.cursor >= self.text.items.len) return;
        const stop = nextBoundary(self.text.items, self.cursor);
        const n = stop - self.cursor;
        std.mem.copyForwards(u8, self.text.items[self.cursor..], self.text.items[stop..]);
        self.text.items.len -= n;
        self.resetEditHistory();
    }

    pub fn left(self: *LineEditor) void {
        self.cursor = prevBoundary(self.text.items, self.cursor);
    }

    pub fn right(self: *LineEditor) void {
        self.cursor = nextBoundary(self.text.items, self.cursor);
    }

    pub fn home(self: *LineEditor) void {
        self.cursor = 0;
    }

    pub fn moveEnd(self: *LineEditor) void {
        self.cursor = self.text.items.len;
    }

    pub fn killBefore(self: *LineEditor) void {
        if (self.cursor == 0) return;
        const n = self.cursor;
        std.mem.copyForwards(u8, self.text.items[0..], self.text.items[self.cursor..]);
        self.text.items.len -= n;
        self.cursor = 0;
        self.resetEditHistory();
    }

    pub fn killWordBefore(self: *LineEditor) void {
        var p = self.cursor;
        while (p > 0) {
            const b = prevBoundary(self.text.items, p);
            if (self.text.items[b] != ' ') break;
            p = b;
        }
        while (p > 0) {
            const b = prevBoundary(self.text.items, p);
            // 以 0x80 以上字节开头的非 ASCII 字符一并视作词的一部分。
            if (self.text.items[b] == ' ') break;
            p = b;
        }
        if (p == self.cursor) return;
        const n = self.cursor - p;
        std.mem.copyForwards(u8, self.text.items[p..], self.text.items[self.cursor..]);
        self.text.items.len -= n;
        self.cursor = p;
        self.resetEditHistory();
    }

    /// 把当前输入按历史顺序取回；空输入不重复记入历史。
    pub fn takeAndRemember(self: *LineEditor) ![]u8 {
        const result = try self.allocator.dupe(u8, self.text.items);
        errdefer self.allocator.free(result);
        if (result.len > 0 and (self.history.items.len == 0 or !std.mem.eql(u8, self.history.items[self.history.items.len - 1], result))) {
            const copy = try self.allocator.dupe(u8, result);
            try self.history.append(self.allocator, copy);
        }
        self.clear();
        return result;
    }

    fn setHistoryText(self: *LineEditor, bytes: []const u8) !void {
        self.text.clearRetainingCapacity();
        try self.text.appendSlice(self.allocator, bytes);
        self.cursor = self.text.items.len;
    }

    pub fn historyUp(self: *LineEditor) !void {
        if (self.history.items.len == 0) return;
        if (self.hist_at == null) {
            self.draft.clearRetainingCapacity();
            try self.draft.appendSlice(self.allocator, self.text.items);
            self.hist_at = self.history.items.len - 1;
        } else if (self.hist_at.? > 0) {
            self.hist_at = self.hist_at.? - 1;
        } else return;
        try self.setHistoryText(self.history.items[self.hist_at.?]);
    }

    pub fn historyDown(self: *LineEditor) !void {
        const at = self.hist_at orelse return;
        if (at + 1 < self.history.items.len) {
            self.hist_at = at + 1;
            try self.setHistoryText(self.history.items[at + 1]);
        } else {
            self.hist_at = null;
            try self.setHistoryText(self.draft.items);
        }
    }
};

test "按键解析：方向键、CSI 修饰键、Ctrl 组合与悬挂 Esc" {
    const a = std.testing.allocator;
    var p = KeyParser.init(a);
    defer p.deinit();
    try p.push("\x1b[A\x1b[1;5C\r\x7f\x03\x1b");
    try std.testing.expectEqual(Key.up, p.next().?);
    try std.testing.expectEqual(Key.right, p.next().?);
    try std.testing.expectEqual(Key.enter, p.next().?);
    try std.testing.expectEqual(Key.backspace, p.next().?);
    try std.testing.expectEqual(Key.ctrl_c, p.next().?);
    try std.testing.expect(p.next() == null);
    try std.testing.expectEqual(Key.escape, p.flushTimeout().?);
    try std.testing.expect(p.next() == null);
}

test "按键解析：滚轮、修饰方向键与带修饰的翻页键" {
    const a = std.testing.allocator;
    var p = KeyParser.init(a);
    defer p.deinit();
    try p.push("\x1b[<64;12;8M\x1b[<65;12;8M\x1b[1;2A\x1b[1;5B\x1b[5;2~\x1b[6~\x1b[M`!!");
    try std.testing.expectEqual(Key.scroll_up, p.next().?);
    try std.testing.expectEqual(Key.scroll_down, p.next().?);
    try std.testing.expectEqual(Key.scroll_up, p.next().?);
    try std.testing.expectEqual(Key.scroll_down, p.next().?);
    try std.testing.expectEqual(Key.page_up, p.next().?);
    try std.testing.expectEqual(Key.page_down, p.next().?);
    try std.testing.expectEqual(Key.scroll_up, p.next().?);
    try std.testing.expect(p.next() == null);
}

test "解析 F2、Ctrl+O/R 与 SGR 左键点击" {
    const a = std.testing.allocator;
    var p = KeyParser.init(a);
    defer p.deinit();
    try p.push("\x1b[<0;5;7M\x1b[<0;5;7m\x1b[12~\x1bOQ\x0f\x12");
    const k = p.next().?;
    try std.testing.expectEqual(@as(usize, 4), k.click.x);
    try std.testing.expectEqual(@as(usize, 6), k.click.y);
    try std.testing.expectEqual(Key.f2, p.next().?);
    try std.testing.expectEqual(Key.f2, p.next().?);
    try std.testing.expectEqual(Key.ctrl_o, p.next().?);
    try std.testing.expectEqual(Key.ctrl_r, p.next().?);
    try std.testing.expect(p.next() == null);
}

test "按键解析：SGR 鼠标移动事件为 hover，点击仍为 click" {
    const a = std.testing.allocator;
    var p = KeyParser.init(a);
    defer p.deinit();
    // 逐条推送：单条序列消费时会清空整个缓冲区，解析必须在消费之前完成。
    try p.push("\x1b[<35;10;4M");
    var k = p.next().?;
    try std.testing.expectEqual(@as(usize, 9), k.hover.x);
    try std.testing.expectEqual(@as(usize, 3), k.hover.y);
    try p.push("\x1b[<32;10;4M");
    k = p.next().?;
    try std.testing.expectEqual(@as(usize, 9), k.hover.x);
    try std.testing.expectEqual(@as(usize, 3), k.hover.y);
    try p.push("\x1b[<0;10;4M");
    k = p.next().?;
    try std.testing.expectEqual(@as(usize, 9), k.click.x);
    try std.testing.expectEqual(@as(usize, 3), k.click.y);
    // 批量推送时顺序同样正确，释放 (m) 不产生事件。
    try p.push("\x1b[<32;1;1M\x1b[<32;2;2M\x1b[<0;3;3m\x1b[<0;3;3M");
    k = p.next().?;
    try std.testing.expectEqual(@as(usize, 0), k.hover.x);
    try std.testing.expectEqual(@as(usize, 0), k.hover.y);
    k = p.next().?;
    try std.testing.expectEqual(@as(usize, 1), k.hover.x);
    try std.testing.expectEqual(@as(usize, 1), k.hover.y);
    k = p.next().?;
    try std.testing.expectEqual(@as(usize, 2), k.click.x);
    try std.testing.expectEqual(@as(usize, 2), k.click.y);
    try std.testing.expect(p.next() == null);
}

test "按键解析：跨块到达的中文与括号粘贴" {
    const a = std.testing.allocator;
    var p = KeyParser.init(a);
    defer p.deinit();
    const zh = "你";
    try p.push(zh[0..1]);
    try std.testing.expect(p.next() == null);
    try p.push(zh[1..]);
    const k = p.next().?;
    try std.testing.expectEqual(@as(u21, '你'), k.char);
    try p.push("\x1b[200~ab\ncd\x1b[201~");
    try std.testing.expectEqual(Key.paste_begin, p.next().?);
    const e1 = p.next().?;
    const e2 = p.next().?;
    const e3 = p.next().?;
    const e4 = p.next().?;
    try std.testing.expectEqual(@as(u21, 'a'), e1.char);
    try std.testing.expectEqual(@as(u21, 'b'), e2.char);
    try std.testing.expectEqual(@as(u21, ' '), e3.char);
    try std.testing.expectEqual(@as(u21, 'c'), e4.char);
    try std.testing.expectEqual(@as(u21, 'd'), (p.next().? ).char);
    try std.testing.expectEqual(Key.paste_end, p.next().?);
}

test "行编辑器：UTF-8 光标、退格、按词删除与历史" {
    const a = std.testing.allocator;
    var ed = LineEditor.init(a);
    defer ed.deinit();
    try ed.insertCodepoint('你');
    try ed.insertCodepoint('好');
    try ed.insertCodepoint('a');
    try std.testing.expectEqualStrings("你好a", ed.value());
    try std.testing.expectEqual(@as(usize, 7), ed.cursor);
    ed.left();
    ed.left();
    try std.testing.expectEqual(@as(usize, 3), ed.cursor);
    ed.backspace();
    try std.testing.expectEqualStrings("好a", ed.value());
    ed.moveEnd();
    try ed.insertCodepoint(' ');
    try ed.insertCodepoint('b');
    ed.killWordBefore();
    try std.testing.expectEqualStrings("好a ", ed.value());

    const first = try ed.takeAndRemember();
    defer a.free(first);
    try std.testing.expectEqualStrings("好a ", first);
    const second = try ed.takeAndRemember();
    defer a.free(second);
    try ed.setText("new");
    const third = try ed.takeAndRemember();
    defer a.free(third);
    try ed.historyUp();
    try std.testing.expectEqualStrings("new", ed.value());
    try ed.historyUp();
    try std.testing.expectEqualStrings("好a ", ed.value());
    try ed.historyDown();
    try std.testing.expectEqualStrings("new", ed.value());
    try ed.historyDown();
    try std.testing.expectEqualStrings("", ed.value());
}
