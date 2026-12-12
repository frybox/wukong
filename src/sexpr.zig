const std = @import("std");

pub const Node = struct {
    atom: ?[]const u8,
    children: []Node,
    origin: []const u8 = "",
    offset: usize,
    typ: []const u8 = "",
    opcode: u8 = 0,
    /// 增量校验中代表尚未输入的内容；仅供部分模式使用。
    hole: bool = false,
    /// 当前输入光标所在的洞，用于记录期望类型和作用域。
    focus: bool = false,
};

const Frame = struct { offset: usize, children: std.ArrayList(Node) = .empty };

pub fn identifier(name: []const u8) bool {
    if (name.len == 0 or !(std.ascii.isAlphabetic(name[0]) or name[0] == '_')) return false;
    for (name[1..]) |ch| if (!(std.ascii.isAlphanumeric(ch) or ch == '_')) return false;
    const reserved = "module import fn slice bool let var set if block while for return true false int result ok err try match errtype Error includes effects FileReadCap read_byte i8 i16 i32 i64 u8 u16 u32 u64 usize string unit utf8_bytes convert f32 f64 float array array_of len at record record_of field";
    var words = std.mem.tokenizeScalar(u8, reserved, ' ');
    while (words.next()) |word| if (std.mem.eql(u8, name, word)) return false;
    return true;
}

/// Parse with an explicit stack. Atom text borrows source; nodes live in the compilation arena.
pub fn parse(a: std.mem.Allocator, source: []const u8, diag: *[]const u8) !Node {
    return parseFile(a, "", source, diag);
}

pub fn parseFile(a: std.mem.Allocator, origin: []const u8, source: []const u8, diag: *[]const u8) !Node {
    var stack: std.ArrayList(Frame) = .empty;
    var root: ?Node = null;
    var i: usize = 0;
    while (i < source.len) {
        const start = i;
        const c = source[i];
        i += 1;
        if (space(c)) continue;
        if (root != null) return fail(a, source, start, diag, "unexpected input after module");
        const node: Node = switch (c) {
            '(' => {
                try stack.append(a, .{ .offset = start });
                continue;
            },
            ')' => blk: {
                var frame = stack.pop() orelse return fail(a, source, start, diag, "unmatched ')'");
                break :blk .{ .atom = null, .children = try frame.children.toOwnedSlice(a), .offset = frame.offset, .origin = origin };
            },
            '"' => blk: {
                while (i < source.len and source[i] != '"') : (i += 1) {
                    if (source[i] < 0x20) return fail(a, source, i, diag, "unescaped control byte in string");
                    if (source[i] == '\\') {
                        i += 1;
                        if (i == source.len or std.mem.indexOfScalar(u8, "\"\\nrt", source[i]) == null)
                            return fail(a, source, i, diag, "invalid string escape");
                    }
                }
                if (i == source.len) return fail(a, source, start, diag, "unterminated string");
                i += 1;
                if (i < source.len and !space(source[i]) and source[i] != ')' and source[i] != '(')
                    return fail(a, source, i, diag, "expected delimiter after string");
                if (!std.unicode.utf8ValidateSlice(source[start..i])) return fail(a, source, start, diag, "invalid UTF-8 string");
                break :blk .{ .atom = source[start..i], .children = &.{}, .offset = start, .origin = origin };
            },
            else => blk: {
                while (i < source.len and !space(source[i]) and source[i] != '(' and source[i] != ')') i += 1;
                break :blk .{ .atom = source[start..i], .children = &.{}, .offset = start, .origin = origin };
            },
        };
        if (stack.items.len == 0) root = node else try stack.items[stack.items.len - 1].children.append(a, node);
    }
    if (stack.getLastOrNull()) |frame| return fail(a, source, frame.offset, diag, "unclosed '('");
    return root orelse fail(a, source, i, diag, "expected module");
}

fn space(c: u8) bool {
    return c == ' ' or (c >= 9 and c <= 13);
}

fn fail(a: std.mem.Allocator, source: []const u8, pos: usize, diag: *[]const u8, message: []const u8) error{InvalidSyntax} {
    const line = 1 + std.mem.count(u8, source[0..pos], "\n");
    const column = if (std.mem.lastIndexOfScalar(u8, source[0..pos], '\n')) |n| pos - n else pos + 1;
    diag.* = std.fmt.allocPrint(a, "{d}:{d}: {s}", .{ line, column, message }) catch message;
    return error.InvalidSyntax;
}

test "ASCII token boundaries and unmatched parentheses" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var diag: []const u8 = "";
    const node = try parse(arena.allocator(), "\t(a\x0b(b))", &diag);
    try std.testing.expectEqualStrings("b", node.children[1].children[0].atom.?);
    try std.testing.expectError(error.InvalidSyntax, parse(arena.allocator(), "(a\n (", &diag));
    try std.testing.expectEqualStrings("2:2: unclosed '('", diag);
}
