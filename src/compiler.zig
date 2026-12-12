const std = @import("std");
const sexpr = @import("sexpr.zig");
const data = @import("data_types.zig");

const Node = sexpr.Node;
const Text = []const u8;
const Allocator = std.mem.Allocator;
const Binding = struct { name: Text, typ: Text, mutable: bool };
const Names = std.StringHashMapUnmanaged(void);
const Signature = struct { params: []const Binding, result: Text, reads: bool, fn_type: Text };
const Value = struct { typ: Text };
const Callee = struct { params: []const Text, result: Text, reads: bool, name: Text };
const ErrorType = struct {
    tags: std.StringHashMapUnmanaged(void) = .empty,
    members: std.ArrayListUnmanaged(Text) = .empty,
    node: Node,
};
const Tag = struct { owner: Text, name: Text };
const integers = .{ i8, i16, i32, i64, u8, u16, u32, u64, usize };
const unknown = "?";

pub const Visible = struct { name: Text, typ: Text, mutable: bool };
pub const FunctionInfo = struct { name: Text, params: []const Visible, result: Text, reads: bool };
pub const ErrorInfo = struct { name: Text, tags: []const Text, members: []const Text };

/// 增量校验在一次检查点上的语义快照。切片位于调用者的 arena。
pub const Snapshot = struct {
    /// 光标位置的语义类别：expression、type、tag 或空。
    focus_kind: Text = "",
    expected: Text = "",
    expected_error: Text = "",
    locals: []const Visible = &.{},
    functions: []const FunctionInfo = &.{},
    errors: []const ErrorInfo = &.{},
    unresolved: bool = false,
};

fn same(x: Text, y: Text) bool {
    return std.mem.eql(u8, x, y);
}
fn integer(t: Text) bool {
    inline for (integers) |I| if (same(t, @typeName(I))) return true;
    return false;
}
fn binaryOp(op: Text) bool {
    return same(op, "+") or same(op, "-") or same(op, "*") or same(op, "/") or same(op, "%") or
        same(op, "=") or same(op, "<") or same(op, ">") or same(op, "<=") or same(op, ">=");
}
fn tagged(n: Node, tag: Text) bool {
    return n.atom == null and n.children.len > 0 and same(n.children[0].atom orelse "", tag);
}

const Compiler = struct {
    a: Allocator,
    diag: *Text,
    functions: std.StringHashMapUnmanaged(Signature) = .empty,
    /// 按源文件记录顶层函数名和错误类型名，先于任何函数体收集；
    /// 局部绑定只与同一模块的顶层名字比较，包解析后的导入模块仍各自独立。
    declared: std.StringHashMapUnmanaged(Names) = .empty,
    locals: std.ArrayList(Binding) = .empty,
    result: Text = "",
    reads: bool = false,
    types: std.StringHashMapUnmanaged(Text) = .empty,
    error_types: std.StringHashMapUnmanaged(ErrorType) = .empty,
    records: data.Records = .{},
    fn_types: data.Functions = .{},
    defer_body_check: ?usize = null,
    /// 部分模式接受尚未声明的错误类型名，等模块收尾时再由严格模式判定。
    partial: bool = false,
    /// 增量模式只重新推断仍在输入中的函数体；已闭合函数在闭合时已经检查过。
    skip_closed_bodies: bool = false,
    open_body: ?usize = null,
    opaque_types: Names = .empty,
    focus: ?usize = null,
    focus_kind: Text = "",
    focus_expected: Text = "",
    focus_error: Text = "",
    focus_locals: []const Visible = &.{},
    unresolved: bool = false,

    fn fail(c: *Compiler, n: Node, comptime fmt: Text, args: anytype) error{ InvalidSource, OutOfMemory } {
        c.diag.* = std.fmt.allocPrint(c.a, "{s}:byte {d}: " ++ fmt, .{ n.origin, n.offset } ++ args) catch return error.OutOfMemory;
        return error.InvalidSource;
    }
    fn text(c: *Compiler, comptime fmt: Text, args: anytype) !Text {
        return std.fmt.allocPrint(c.a, fmt, args);
    }
    fn identifier(c: *Compiler, n: *Node) !Text {
        const s = n.atom orelse return c.fail(n.*, "expected identifier", .{});
        if (!sexpr.identifier(s)) return c.fail(n.*, "invalid or reserved identifier '{s}'", .{s});
        return s;
    }

    fn effects(c: *Compiler, n: Node) !bool {
        if (!tagged(n, "effects")) return c.fail(n, "expected effects", .{});
        var reads = false;
        for (n.children[1..]) |effect| {
            if (!same(effect.atom orelse "", "file.read")) return c.fail(effect, "unknown effect", .{});
            if (reads) return c.fail(effect, "duplicate file.read effect", .{});
            reads = true;
        }
        return reads;
    }

    /// 记录光标洞的语义上下文。调用者只应传入真正的洞节点。
    fn noteFocus(c: *Compiler, n: Node, kind: Text, expected: ?Text, expected_error: Text) !void {
        if (!n.focus or c.focus == null or n.offset != c.focus.?) return;
        c.focus_kind = kind;
        c.focus_expected = expected orelse "";
        c.focus_error = expected_error;
        c.focus_locals = try c.visibleLocals();
    }

    /// 从结果类型里取出错误类型，供补全使用。
    fn resultError(c: *Compiler, typ: Text) Text {
        if (c.isErrorType(typ)) return typ;
        if (data.resultParts(typ)) |parts| return parts.err;
        return "";
    }

    fn parseType(c: *Compiler, n: *Node) anyerror!Text {
        if (n.hole) {
            try c.noteFocus(n.*, "type", null, "");
            return unknown;
        }
        const typ: Text = blk: {
            if (n.atom) |s| {
                if (integer(s) or data.isFloat(s) or same(s, "bool") or same(s, "FileReadCap") or same(s, "unit")) break :blk s;
                if (same(s, "Error") or c.error_types.contains(s)) break :blk try c.a.dupe(u8, s);
                if (same(s, "string")) break :blk "RString";
                // 部分模式无法区分后置错误类型和拼写错误，先接受为不透明错误类型。
                if (c.partial and sexpr.identifier(s)) {
                    try c.opaque_types.put(c.a, try c.a.dupe(u8, s), {});
                    c.unresolved = true;
                    break :blk try c.a.dupe(u8, s);
                }
            } else if (n.children.len == 2) {
                if (tagged(n.*, "slice")) break :blk try c.text("[]const {s}", .{try c.parseType(&n.children[1])});
                if (tagged(n.*, "result")) break :blk try c.resultType(try c.parseType(&n.children[1]), "Error");
            } else if (n.children.len == 3 and tagged(n.*, "result")) {
                const err = try c.parseType(&n.children[2]);
                if (!c.isErrorType(err)) return c.fail(n.children[2], "expected an error type", .{});
                break :blk try c.resultType(try c.parseType(&n.children[1]), err);
            }
            if (tagged(n.*, "array") and n.children.len == 3) {
                const count = data.dimension(n.children[1].atom orelse "") orelse return c.fail(n.children[1], "invalid array dimension", .{});
                break :blk try c.text("[{d}]{s}", .{ count, try c.parseType(&n.children[2]) });
            }
            if (tagged(n.*, "record")) break :blk (try c.record(n.*, n.children[1..], false)).typ;
            if (tagged(n.*, "fn") and (n.children.len == 3 or n.children.len == 4)) {
                const list = n.children[1];
                if (list.atom != null) return c.fail(list, "expected function parameter type list", .{});
                const params = try c.a.alloc(Text, list.children.len);
                for (list.children, 0..) |*param, i| params[i] = try c.parseType(param);
                const result = try c.parseType(&n.children[2]);
                const reads = if (n.children.len == 4) try c.effects(n.children[3]) else false;
                break :blk try c.fn_types.intern(c.a, params, result, reads);
            }
            return c.fail(n.*, "expected a type", .{});
        };
        n.typ = typ;
        return typ;
    }

    fn record(c: *Compiler, n: Node, rows: []Node, construct: bool) anyerror!Value {
        if (rows.len == 0) return c.fail(n, "record requires at least one field", .{});
        const fields = try c.a.alloc(data.Field, rows.len);
        for (rows, fields) |row, *field| {
            const p = row.children;
            if (p.len != @as(usize, if (construct) 3 else 2)) return c.fail(row, "invalid record field declaration", .{});
            const name = p[0].atom orelse "";
            if (!sexpr.identifier(name)) return c.fail(p[0], "invalid record field name", .{});
            field.* = .{ .name = name, .typ = try c.parseType(&p[1]) };
            if (construct) _ = try c.scopedExpr(&p[2], field.typ);
        }
        const typ = c.records.intern(c.a, fields) catch |err| switch (err) {
            error.DuplicateField => return c.fail(n, "duplicate record field", .{}),
            else => return err,
        };
        return .{ .typ = typ };
    }

    fn lookup(c: *Compiler, s: Text) ?Binding {
        for (c.locals.items) |b| if (same(b.name, s)) return b;
        return null;
    }
    fn visibleLocals(c: *Compiler) ![]const Visible {
        const out = try c.a.alloc(Visible, c.locals.items.len);
        for (c.locals.items, 0..) |b, i| out[i] = .{ .name = b.name, .typ = b.typ, .mutable = b.mutable };
        return out;
    }
    fn declare(c: *Compiler, origin: Text, name: Text) !void {
        const gop = try c.declared.getOrPut(c.a, origin);
        if (!gop.found_existing) gop.value_ptr.* = .empty;
        try gop.value_ptr.put(c.a, name, {});
    }
    fn isDeclared(c: *Compiler, origin: Text, name: Text) bool {
        const names = c.declared.getPtr(origin) orelse return false;
        return names.contains(name);
    }
    fn bind(c: *Compiler, n: *Node, typ: Text, mutable: bool) !Text {
        const name = try c.identifier(n);
        if (c.lookup(name) != null) return c.fail(n.*, "value '{s}' already visible", .{name});
        if (c.isDeclared(n.origin, name)) return c.fail(n.*, "value '{s}' shadows a top-level name", .{name});
        try c.locals.append(c.a, .{ .name = name, .typ = typ, .mutable = mutable });
        return name;
    }
    fn resolve(c: *Compiler, n: *Node) !Binding {
        const name = try c.identifier(n);
        return c.lookup(name) orelse c.fail(n.*, "unknown value '{s}'", .{name});
    }

    fn literal(c: *Compiler, n: Node, typ: Text) !Value {
        const s = n.atom orelse return c.fail(n, "expected decimal integer", .{});
        const digits = if (std.mem.startsWith(u8, s, "-")) s[1..] else s;
        if (digits.len == 0 or (digits.len > 1 and digits[0] == '0')) return c.fail(n, "invalid decimal integer", .{});
        for (digits) |ch| if (!std.ascii.isDigit(ch)) return c.fail(n, "invalid decimal integer", .{});
        const canonical = if (same(s, "-0")) "0" else s;
        inline for (integers) |I| if (same(typ, @typeName(I))) {
            _ = std.fmt.parseInt(I, canonical, 10) catch return c.fail(n, "integer literal out of range for {s}", .{typ});
            return .{ .typ = typ };
        };
        return c.fail(n, "integer literal requires an expected integer type", .{});
    }
    fn resultType(c: *Compiler, value: Text, err: Text) !Text {
        return c.text("RResult({s},{s})", .{ value, err });
    }

    fn isErrorType(c: *const Compiler, t: Text) bool {
        return c.error_types.contains(t) or (c.partial and c.opaque_types.contains(t));
    }

    fn isOpaque(c: *const Compiler, t: Text) bool {
        return c.partial and c.opaque_types.contains(t);
    }

    fn hasTag(c: *const Compiler, owner: Text, name: Text) bool {
        const et = c.error_types.getPtr(owner) orelse return false;
        return et.tags.contains(name);
    }

    fn markUnresolved(c: *Compiler) void {
        if (c.partial) c.unresolved = true;
    }

    fn tagIn(c: *Compiler, n: Node, owner: Text, name: Text) !Tag {
        if (!c.isErrorType(owner)) return c.fail(n, "expected an error type, got {s}", .{owner});
        if (c.hasTag(owner, name)) return .{ .owner = owner, .name = name };
        if (c.isOpaque(owner)) {
            c.markUnresolved();
            return .{ .owner = owner, .name = name };
        }
        const et = c.error_types.getPtr(owner).?;
        var found: ?Text = null;
        for (et.members.items) |member| {
            if (c.isOpaque(member)) {
                c.markUnresolved();
                return .{ .owner = member, .name = name };
            }
            if (!c.hasTag(member, name)) continue;
            if (found != null) return c.fail(n, "ambiguous error tag '{s}' in {s}", .{ name, owner });
            found = member;
        }
        if (found) |member| return .{ .owner = member, .name = name };
        if (c.partial) {
            c.markUnresolved();
            return .{ .owner = owner, .name = name };
        }
        return c.fail(n, "unknown error tag '{s}' for {s}", .{ name, owner });
    }

    fn resolveTag(c: *Compiler, n: Node, expected: ?Text) !Tag {
        if (n.hole) {
            try c.noteFocus(n, "tag", null, expected orelse "");
            c.markUnresolved();
            return .{ .owner = expected orelse unknown, .name = "" };
        }
        const s = n.atom orelse return c.fail(n, "expected an error tag", .{});
        if (s.len > 1 and s[0] == '.') {
            const name = s[1..];
            if (std.mem.indexOfScalar(u8, name, '.') != null or !sexpr.identifier(name))
                return c.fail(n, "invalid error tag '{s}'", .{s});
            const owner = expected orelse return c.fail(n, "cannot infer the error type of '{s}'; write Type.{s}", .{ s, name });
            return c.tagIn(n, owner, name);
        }
        if (std.mem.lastIndexOfScalar(u8, s, '.')) |split| {
            const owner = s[0..split];
            const name = s[split + 1 ..];
            if (name.len == 0 or std.mem.indexOfScalar(u8, name, '.') != null)
                return c.fail(n, "unknown error tag '{s}'", .{s});
            if (!c.isErrorType(owner)) return c.fail(n, "unknown error type '{s}'", .{owner});
            if (!c.hasTag(owner, name)) {
                if (c.isOpaque(owner) or c.partial) {
                    c.markUnresolved();
                    return .{ .owner = owner, .name = name };
                }
                return c.fail(n, "unknown error tag '{s}' for {s}", .{ name, owner });
            }
            return .{ .owner = owner, .name = name };
        }
        return c.fail(n, "unknown error tag '{s}'; write .{s} or Type.{s}", .{ s, s, s });
    }

    fn directMember(c: *const Compiler, owner: Text, member: Text) bool {
        const et = c.error_types.getPtr(owner) orelse return false;
        for (et.members.items) |item| if (same(item, member)) return true;
        return false;
    }

    fn registerErrorType(c: *Compiler, n: Node) !void {
        const p = n.children;
        if (c.partial and (p.len < 2 or p[1].hole)) return;
        if (p.len < 3) {
            if (c.partial) return;
            return c.fail(n, "error type requires at least one tag or includes", .{});
        }
        const name = try c.identifier(&p[1]);
        if (c.error_types.contains(name)) return c.fail(p[1], "duplicate error type '{s}'", .{name});
        if (c.functions.contains(name)) return c.fail(p[1], "name '{s}' is already a function", .{name});
        var et: ErrorType = .{ .node = n };
        for (p[2..]) |entry| {
            if (entry.hole) continue;
            if (entry.atom) |tag| {
                if (!sexpr.identifier(tag)) return c.fail(entry, "invalid or reserved error tag '{s}'", .{tag});
                if ((try et.tags.getOrPut(c.a, tag)).found_existing)
                    return c.fail(entry, "duplicate error tag '{s}'", .{tag});
            } else if (tagged(entry, "includes")) {
                if (entry.children.len != 2 or entry.children[1].atom == null)
                    return c.fail(entry, "expected (includes ErrorType)", .{});
                const member = entry.children[1].atom.?;
                for (et.members.items) |item| if (same(item, member))
                    return c.fail(entry.children[1], "duplicate included error type '{s}'", .{member});
                try et.members.append(c.a, member);
            } else return c.fail(entry, "expected an error tag or (includes ErrorType)", .{});
        }
        try c.error_types.put(c.a, name, et);
        try c.declare(n.origin, name);
    }

    fn visitErrorType(c: *Compiler, name: Text, state: *std.StringHashMapUnmanaged(u8)) !void {
        const s = try state.getOrPut(c.a, name);
        if (s.found_existing and s.value_ptr.* == 2) return;
        if (s.found_existing and s.value_ptr.* == 1) {
            const et = c.error_types.getPtr(name).?;
            return c.fail(et.node, "error type inclusion cycle at '{s}'", .{name});
        }
        s.value_ptr.* = 1;
        const et = c.error_types.getPtr(name).?;
        for (et.members.items) |member| {
            if (!c.isErrorType(member)) return c.fail(et.node, "unknown included error type '{s}'", .{member});
            if (c.isOpaque(member)) {
                c.unresolved = true;
                continue;
            }
            if (same(member, name)) return c.fail(et.node, "error type '{s}' includes itself", .{name});
            try c.visitErrorType(member, state);
        }
        s.value_ptr.* = 2;
    }

    fn installBuiltinError(c: *Compiler) !void {
        var et: ErrorType = .{ .node = .{ .atom = null, .children = &.{}, .offset = 0 } };
        for ([_][]const u8{ "Denied", "Io", "Invalid", "EndOfInput" }) |tag| try et.tags.put(c.a, tag, {});
        try c.error_types.put(c.a, "Error", et);
    }

    fn validateErrorTypes(c: *Compiler) !void {
        var state: std.StringHashMapUnmanaged(u8) = .empty;
        var it = c.error_types.keyIterator();
        while (it.next()) |name| {
            if (same(name.*, "Error")) continue;
            try c.visitErrorType(name.*, &state);
        }
    }

    fn assignable(c: *Compiler, actual: Text, expected: Text) bool {
        if (same(actual, "never") or same(actual, expected)) return true;
        if (same(actual, unknown) or same(expected, unknown)) return true;
        if (c.partial and c.isErrorType(actual) and c.isErrorType(expected)) return true;
        const af = c.fn_types.get(actual) orelse return false;
        const ef = c.fn_types.get(expected) orelse return false;
        if (af.reads and !ef.reads) return false;
        if (!same(af.result, ef.result) or af.params.len != ef.params.len) return false;
        for (af.params, ef.params) |a, e| if (!same(a, e)) return false;
        return true;
    }

    fn unify(c: *Compiler, n: Node, x: Text, y: Text) !Text {
        if (same(x, "never")) return y;
        if (same(y, "never")) return x;
        if (same(x, unknown)) return y;
        if (same(y, unknown)) return x;
        if (same(x, y)) return x;
        if (c.partial and c.isErrorType(x) and c.isErrorType(y)) return unknown;
        const xf = c.fn_types.get(x) orelse return c.fail(n, "incompatible types {s} and {s}", .{ x, y });
        const yf = c.fn_types.get(y) orelse return c.fail(n, "incompatible types {s} and {s}", .{ x, y });
        if (!same(xf.result, yf.result) or xf.params.len != yf.params.len) return c.fail(n, "incompatible types {s} and {s}", .{ x, y });
        for (xf.params, yf.params) |a, b| if (!same(a, b)) return c.fail(n, "incompatible types {s} and {s}", .{ x, y });
        return c.fn_types.intern(c.a, xf.params, xf.result, xf.reads or yf.reads);
    }

    fn writeType(c: *Compiler, n: *Node, typ: Text) !void {
        const slot = try c.types.getOrPut(c.a, typ);
        if (!slot.found_existing) slot.value_ptr.* = typ;
        n.typ = slot.value_ptr.*;
    }

    fn expr(c: *Compiler, n: *Node, expected: ?Text) anyerror!Value {
        const value = try c.infer(n.*, expected);
        if (expected) |typ| if (!c.assignable(value.typ, typ)) return c.fail(n.*, "expected {s}, got {s}", .{ typ, value.typ });
        try c.writeType(n, value.typ);
        return value;
    }

    /// 只推断并写回类型，不检查期望类型。用于增量验证中尚未定型的开放函数体。
    fn exprSoft(c: *Compiler, n: *Node, expected: ?Text) anyerror!Value {
        const value = try c.infer(n.*, expected);
        try c.writeType(n, value.typ);
        return value;
    }

    fn scopedExpr(c: *Compiler, n: *Node, expected: ?Text) anyerror!Value {
        const count = c.locals.items.len;
        defer c.locals.shrinkRetainingCapacity(count);
        return c.expr(n, expected);
    }

    /// 按期望类型解析表达式，但允许结果类型与期望不同；用于错误值比较。
    fn scopedSoft(c: *Compiler, n: *Node, expected: ?Text) anyerror!Value {
        const count = c.locals.items.len;
        defer c.locals.shrinkRetainingCapacity(count);
        return c.exprSoft(n, expected);
    }

    fn blockSeq(c: *Compiler, body: []Node, expected: ?Text, soft_last: bool) anyerror!Value {
        if (body.len == 0) return .{ .typ = "unit" };
        var i: usize = 0;
        while (i + 1 < body.len) : (i += 1) {
            const value = try c.expr(&body[i], null);
            if (same(value.typ, "never")) return c.fail(body[i + 1], "expression follows a divergent expression", .{});
        }
        return if (soft_last) c.exprSoft(&body[body.len - 1], expected) else c.expr(&body[body.len - 1], expected);
    }

    fn ifExpr(c: *Compiler, n: Node, expected: ?Text) anyerror!Value {
        const p = n.children;
        if (p.len != 3 and p.len != 4) return c.fail(n, "invalid if operand count", .{});
        _ = try c.scopedExpr(&p[1], "bool");
        if (p.len == 3) {
            const yes = try c.scopedExpr(&p[2], null);
            if (!same(yes.typ, "unit") and !same(yes.typ, "never") and !same(yes.typ, unknown))
                return c.fail(p[2], "single-arm if requires a unit branch, got {s}", .{yes.typ});
            return .{ .typ = "unit" };
        }
        const yes = try c.scopedExpr(&p[2], expected);
        const no = try c.scopedExpr(&p[3], expected);
        return .{ .typ = try c.unify(n, yes.typ, no.typ) };
    }

    fn blockExpr(c: *Compiler, n: Node, expected: ?Text) anyerror!Value {
        const count = c.locals.items.len;
        defer c.locals.shrinkRetainingCapacity(count);
        return c.blockSeq(n.children[1..], expected, false);
    }

    fn letExpr(c: *Compiler, n: Node, mutable: bool) anyerror!Value {
        const p = n.children;
        if (p.len != 4) return c.fail(n, "invalid binding operand count", .{});
        if (p[1].hole) return .{ .typ = unknown };
        if (p[2].hole) {
            _ = try c.parseType(&p[2]);
            return .{ .typ = unknown };
        }
        const typ = try c.parseType(&p[2]);
        if (p[3].hole) {
            _ = try c.scopedExpr(&p[3], typ);
            return .{ .typ = "unit" };
        }
        _ = try c.scopedExpr(&p[3], typ);
        _ = try c.bind(&p[1], typ, mutable);
        return .{ .typ = "unit" };
    }

    fn setExpr(c: *Compiler, n: Node) anyerror!Value {
        const p = n.children;
        if (p.len != 3) return c.fail(n, "invalid set operand count", .{});
        if (p[1].hole) return .{ .typ = unknown };
        const binding = try c.resolve(&p[1]);
        if (!binding.mutable) return c.fail(p[1], "'{s}' is immutable", .{binding.name});
        if (p[2].hole) {
            _ = try c.scopedExpr(&p[2], binding.typ);
            return .{ .typ = "unit" };
        }
        _ = try c.scopedExpr(&p[2], binding.typ);
        return .{ .typ = "unit" };
    }

    fn whileExpr(c: *Compiler, n: Node) anyerror!Value {
        const p = n.children;
        if (p.len != 3) return c.fail(n, "invalid while operand count", .{});
        _ = try c.scopedExpr(&p[1], "bool");
        const count = c.locals.items.len;
        defer c.locals.shrinkRetainingCapacity(count);
        _ = try c.expr(&p[2], "unit");
        return .{ .typ = "unit" };
    }

    fn forExpr(c: *Compiler, n: Node) anyerror!Value {
        const p = n.children;
        if (p.len != 4) return c.fail(n, "invalid for operand count", .{});
        if (p[1].hole) return .{ .typ = unknown };
        const sequence = try c.scopedExpr(&p[2], null);
        if (p[2].hole or same(sequence.typ, unknown)) return .{ .typ = "unit" };
        const typ = data.element(sequence.typ) orelse return c.fail(p[2], "for requires a slice or array", .{});
        const count = c.locals.items.len;
        defer c.locals.shrinkRetainingCapacity(count);
        _ = try c.bind(&p[1], typ, false);
        _ = try c.expr(&p[3], "unit");
        return .{ .typ = "unit" };
    }

    fn returnExpr(c: *Compiler, n: Node) anyerror!Value {
        const p = n.children;
        if (p.len != 2) return c.fail(n, "invalid return operand count", .{});
        if (p[1].hole) {
            _ = try c.scopedExpr(&p[1], c.result);
            return .{ .typ = "never" };
        }
        _ = try c.scopedExpr(&p[1], c.result);
        return .{ .typ = "never" };
    }

    fn matchArm(c: *Compiler, n: Node, tag: Text, typ: Text, expected: ?Text) !Text {
        if (!tagged(n, tag) or n.children.len != 3) return c.fail(n, "expected ({s} name expression)", .{tag});
        if (n.children[1].hole) return unknown;
        if (n.children[2].hole) {
            _ = try c.expr(&n.children[2], expected);
            return unknown;
        }
        const count = c.locals.items.len;
        defer c.locals.shrinkRetainingCapacity(count);
        _ = try c.bind(&n.children[1], typ, false);
        return (try c.expr(&n.children[2], expected)).typ;
    }

    fn matchExpr(c: *Compiler, n: Node, expected: ?Text) anyerror!Value {
        const p = n.children;
        if (p.len != 4) return c.fail(n, "invalid match operand count", .{});
        if (p[1].hole) {
            _ = try c.scopedExpr(&p[1], null);
            return .{ .typ = unknown };
        }
        const value = try c.scopedExpr(&p[1], null);
        if (same(value.typ, unknown) or p[2].hole or p[3].hole) {
            if (!p[2].hole) _ = try c.matchArm(p[2], "ok", unknown, expected);
            if (!p[3].hole) _ = try c.matchArm(p[3], "err", unknown, expected);
            return .{ .typ = unknown };
        }
        const parts = data.resultParts(value.typ) orelse return c.fail(p[1], "match requires a result", .{});
        const yes = try c.matchArm(p[2], "ok", parts.payload, expected);
        const no = try c.matchArm(p[3], "err", parts.err, expected);
        return .{ .typ = try c.unify(n, yes, no) };
    }

    fn tryExpr(c: *Compiler, n: Node, expected: ?Text) anyerror!Value {
        const p = n.children;
        if (p.len != 2) return c.fail(n, "invalid try operand count", .{});
        if (p[1].hole) return .{ .typ = unknown };
        const enclosing = data.resultParts(c.result) orelse return c.fail(n, "try requires an enclosing result function", .{});
        const want_payload = if (expected) |typ|
            if (data.resultParts(typ)) |parts| parts.payload else typ
        else
            enclosing.payload;
        // ok/err 是常见的直接构造；它们的错误类型来自标签自身，允许比当前函数更窄。
        if (tagged(p[1], "ok")) {
            if (p[1].children.len != 2) return c.fail(p[1], "invalid ok operand count", .{});
            _ = try c.scopedExpr(&p[1].children[1], want_payload);
            p[1].typ = try c.resultType(want_payload, enclosing.err);
            return .{ .typ = want_payload };
        }
        if (tagged(p[1], "err")) {
            if (p[1].children.len != 2) return c.fail(p[1], "invalid err operand count", .{});
            const source = try c.resolveTag(p[1].children[1], enclosing.err);
            if (!same(source.owner, enclosing.err) and !c.directMember(enclosing.err, source.owner) and
                !(c.partial and (c.isOpaque(source.owner) or c.isOpaque(enclosing.err))))
                return c.fail(p[1].children[1], "try cannot propagate {s} into {s}; include it as a direct member", .{ source.owner, enclosing.err });
            p[1].typ = try c.resultType(want_payload, source.owner);
            if (p[1].children[1].atom != null) p[1].children[1].typ = source.owner;
            return .{ .typ = want_payload };
        }
        const inner = try c.scopedExpr(&p[1], null);
        const got = data.resultParts(inner.typ) orelse return c.fail(p[1], "try requires a result", .{});
        if (!same(got.err, enclosing.err) and !c.directMember(enclosing.err, got.err) and
            !(c.partial and (c.isOpaque(got.err) or c.isOpaque(enclosing.err))))
            return c.fail(p[1], "try cannot propagate {s} into {s}; include it as a direct member", .{ got.err, enclosing.err });
        if (!c.assignable(got.payload, want_payload))
            return c.fail(p[1], "expected {s}, got {s}", .{ want_payload, got.payload });
        return .{ .typ = got.payload };
    }

    fn okExpr(c: *Compiler, n: Node, expected: ?Text) anyerror!Value {
        const p = n.children;
        if (p.len != 2) return c.fail(n, "invalid ok operand count", .{});
        const parts = if (expected) |typ| data.resultParts(typ) else null;
        const inner = try c.scopedExpr(&p[1], if (parts) |item| item.payload else null);
        return .{ .typ = try c.resultType(inner.typ, if (parts) |item| item.err else "Error") };
    }

    fn errExpr(c: *Compiler, n: Node, expected: ?Text) anyerror!Value {
        const p = n.children;
        if (p.len != 2) return c.fail(n, "invalid err operand count", .{});
        const typ = expected orelse return c.fail(n, "err requires an expected result type", .{});
        const parts = data.resultParts(typ) orelse return c.fail(n, "err requires an expected result type", .{});
        const source = try c.resolveTag(p[1], parts.err);
        if (!same(source.owner, parts.err) and !c.directMember(parts.err, source.owner) and
            !(c.partial and (c.isOpaque(source.owner) or c.isOpaque(parts.err))))
            return c.fail(p[1], "expected {s}, got {s}", .{ parts.err, source.owner });
        if (p[1].atom != null) p[1].typ = source.owner;
        return .{ .typ = typ };
    }

    fn fieldExpr(c: *Compiler, n: Node) anyerror!Value {
        const p = n.children;
        if (p.len != 3) return c.fail(n, "invalid field operand count", .{});
        if (p[1].hole or p[2].hole) return .{ .typ = unknown };
        const base = try c.scopedExpr(&p[1], null);
        if (same(base.typ, unknown)) return .{ .typ = unknown };
        const fields = c.records.fields.get(base.typ) orelse return c.fail(p[1], "field requires a record", .{});
        const key = p[2].atom orelse "";
        if (!sexpr.identifier(key)) return c.fail(p[2], "invalid record field name", .{});
        for (fields) |field| if (same(key, field.name)) return .{ .typ = field.typ };
        return c.fail(p[2], "unknown record field '{s}'", .{key});
    }

    fn lenAtExpr(c: *Compiler, n: Node) anyerror!Value {
        const p = n.children;
        if (same(p[0].atom orelse "", "len") and p.len == 2) {
            if (p[1].hole) return .{ .typ = "usize" };
            const seq = try c.scopedExpr(&p[1], null);
            if (same(seq.typ, unknown)) return .{ .typ = "usize" };
            _ = data.element(seq.typ) orelse return c.fail(p[1], "expected array or slice", .{});
            return .{ .typ = "usize" };
        }
        if (same(p[0].atom orelse "", "at") and p.len == 3) {
            if (p[1].hole) {
                if (p[2].hole) _ = try c.scopedExpr(&p[2], "usize");
                return .{ .typ = unknown };
            }
            const seq = try c.scopedExpr(&p[1], null);
            if (same(seq.typ, unknown)) {
                if (p[2].hole) _ = try c.scopedExpr(&p[2], "usize");
                return .{ .typ = unknown };
            }
            const typ = data.element(seq.typ) orelse return c.fail(p[1], "expected array or slice", .{});
            _ = try c.scopedExpr(&p[2], "usize");
            return .{ .typ = typ };
        }
        return c.fail(n, "invalid len or at operand count", .{});
    }

    fn binaryExpr(c: *Compiler, n: Node, expected: ?Text) anyerror!Value {
        const p = n.children;
        if (p.len != 3) return c.fail(n, "invalid operator operand count", .{});
        const op = p[0].atom orelse "";
        const arithmetic = same(op, "+") or same(op, "-") or same(op, "*") or same(op, "/") or same(op, "%");
        const equality = same(op, "=");
        if (p[1].hole or p[2].hole) {
            if (!p[1].hole) _ = try c.scopedExpr(&p[1], null);
            if (!p[2].hole) _ = try c.scopedExpr(&p[2], null);
            return .{ .typ = if (arithmetic) expected orelse unknown else "bool" };
        }
        const left = try c.scopedExpr(&p[1], if (arithmetic and expected != null and integer(expected.?)) expected else null);
        if (same(left.typ, unknown)) return .{ .typ = if (arithmetic) unknown else "bool" };
        if (!integer(left.typ) and !data.isFloat(left.typ) and !(equality and (same(left.typ, "bool") or c.isErrorType(left.typ))))
            return c.fail(p[1], "invalid operand type {s} for {s}", .{ left.typ, op });
        if (equality and c.isErrorType(left.typ)) {
            const right = try c.scopedSoft(&p[2], left.typ);
            if (!same(right.typ, unknown) and (!c.isErrorType(right.typ) or (!same(right.typ, left.typ) and !c.directMember(left.typ, right.typ))))
                return c.fail(p[2], "cannot compare {s} with {s}", .{ left.typ, right.typ });
        } else {
            _ = try c.scopedExpr(&p[2], left.typ);
        }
        if (same(op, "%") and !integer(left.typ)) return c.fail(p[1], "% requires integer operands", .{});
        return .{ .typ = if (arithmetic) left.typ else "bool" };
    }

    fn callee(c: *Compiler, head_node: *Node) !Callee {
        if (head_node.atom) |name| {
            if (c.lookup(name)) |binding| {
                const ft = c.fn_types.get(binding.typ) orelse return c.fail(head_node.*, "value '{s}' is not a function", .{name});
                return .{ .params = ft.params, .result = ft.result, .reads = ft.reads, .name = name };
            }
            if (c.functions.get(name)) |sig| {
                const types = try c.a.alloc(Text, sig.params.len);
                for (sig.params, 0..) |binding, i| types[i] = binding.typ;
                return .{ .params = types, .result = sig.result, .reads = sig.reads, .name = name };
            }
            return c.fail(head_node.*, "unknown function or value '{s}'", .{name});
        }
        const value = try c.expr(head_node, null);
        const ft = c.fn_types.get(value.typ) orelse return c.fail(head_node.*, "expression is not a function", .{});
        return .{ .params = ft.params, .result = ft.result, .reads = ft.reads, .name = "" };
    }

    fn apply(c: *Compiler, n: Node) anyerror!Value {
        const p = n.children;
        if (p.len == 0) return .{ .typ = "unit" };
        if (p[0].hole) return .{ .typ = unknown };
        const target = c.callee(&p[0]) catch |err| {
            // 部分 AST 里 callee 可能还没写完；保留未知，等检查点再判定。
            if (c.partial and err == error.InvalidSource) {
                for (p[1..]) |*arg| {
                    if (!arg.hole) _ = try c.scopedExpr(arg, null);
                }
                c.markUnresolved();
                return .{ .typ = unknown };
            }
            return err;
        };
        if (target.reads and !c.reads)
            return c.fail(n, "call to '{s}' requires effect file.read", .{if (target.name.len > 0) target.name else "expression"});
        if (c.partial) {
            var has_hole = false;
            for (p[1..]) |arg| if (arg.hole) {
                has_hole = true;
                break;
            };
            if (has_hole) {
                for (p[1..], 0..) |*arg, i| {
                    _ = try c.scopedExpr(arg, if (i < target.params.len) target.params[i] else null);
                }
                c.markUnresolved();
                return .{ .typ = target.result };
            }
        }
        if (p.len - 1 != target.params.len)
            return c.fail(n, "wrong argument count for '{s}'", .{if (target.name.len > 0) target.name else "expression"});
        for (p[1..], target.params) |*arg, param| _ = try c.scopedExpr(arg, param);
        return .{ .typ = target.result };
    }

    fn infer(c: *Compiler, n: Node, expected: ?Text) anyerror!Value {
        if (n.hole) {
            try c.noteFocus(n, "expression", expected, if (expected) |typ| c.resultError(typ) else "");
            c.markUnresolved();
            return .{ .typ = unknown };
        }
        if (n.atom) |s| {
            if (s.len >= 2 and s[0] == '"') return .{ .typ = "RString" };
            if (same(s, "true") or same(s, "false")) return .{ .typ = "bool" };
            if (s.len > 0 and (std.ascii.isDigit(s[0]) or s[0] == '-')) return c.literal(n, expected orelse "");
            if ((s.len > 1 and s[0] == '.') or std.mem.indexOfScalar(u8, s, '.') != null) {
                const tag = try c.resolveTag(n, expected);
                return .{ .typ = tag.owner };
            }
            if (c.lookup(s)) |binding| return .{ .typ = binding.typ };
            if (c.functions.get(s)) |sig| return .{ .typ = sig.fn_type };
            return c.fail(n, "unknown value '{s}'", .{s});
        }
        const p = n.children;
        if (p.len == 0) return .{ .typ = "unit" };
        if (p[0].atom) |op| {
            if (same(op, "if")) return c.ifExpr(n, expected);
            if (same(op, "block")) return c.blockExpr(n, expected);
            if (same(op, "let")) return c.letExpr(n, false);
            if (same(op, "var")) return c.letExpr(n, true);
            if (same(op, "set")) return c.setExpr(n);
            if (same(op, "while")) return c.whileExpr(n);
            if (same(op, "for")) return c.forExpr(n);
            if (same(op, "return")) return c.returnExpr(n);
            if (same(op, "match")) return c.matchExpr(n, expected);
            if (same(op, "try")) return c.tryExpr(n, expected);
            if (same(op, "ok")) return c.okExpr(n, expected);
            if (same(op, "err")) return c.errExpr(n, expected);
            if (same(op, "int") and p.len == 3) {
                if (p[1].hole) return .{ .typ = unknown };
                const typ = try c.parseType(&p[1]);
                if (p[2].hole) {
                    _ = try c.scopedExpr(&p[2], typ);
                    return .{ .typ = unknown };
                }
                return c.literal(p[2], typ);
            }
            if (same(op, "float") and p.len == 3) {
                if (p[1].hole) return .{ .typ = unknown };
                const typ = try c.parseType(&p[1]);
                if (p[2].hole) {
                    _ = try c.scopedExpr(&p[2], typ);
                    return .{ .typ = unknown };
                }
                const literal_text = p[2].atom orelse "";
                inline for (.{ f32, f64 }) |F| if (same(typ, @typeName(F))) {
                    _ = data.floatBits(F, literal_text) orelse return c.fail(p[2], "expected finite decimal {s} literal", .{typ});
                    return .{ .typ = typ };
                };
                return c.fail(p[1], "float requires f32 or f64", .{});
            }
            if (same(op, "array_of") and p.len >= 2) {
                if (p[1].hole) return .{ .typ = unknown };
                const typ = try c.parseType(&p[1]);
                for (p[2..]) |*item| _ = try c.scopedExpr(item, typ);
                return .{ .typ = try c.text("[{d}]{s}", .{ p.len - 2, typ }) };
            }
            if (same(op, "record_of") and p.len == 2) {
                for (p[1].children) |field| {
                    if (field.hole) return .{ .typ = unknown };
                    for (field.children) |part| if (part.hole) return .{ .typ = unknown };
                }
                return c.record(n, p[1].children, true);
            }
            if (same(op, "field") or same(op, ".")) return c.fieldExpr(n);
            if (same(op, "len") or same(op, "at")) return c.lenAtExpr(n);
            if (same(op, "convert") and p.len == 3) {
                if (p[1].hole) return .{ .typ = unknown };
                const target = try c.parseType(&p[1]);
                if (p[2].hole) {
                    _ = try c.scopedExpr(&p[2], null);
                    return .{ .typ = unknown };
                }
                const value = try c.scopedExpr(&p[2], null);
                if (!integer(target) or !integer(value.typ)) return c.fail(n, "convert requires integer types", .{});
                return .{ .typ = try c.resultType(target, "Error") };
            }
            if (same(op, "utf8_bytes") and p.len == 2) {
                if (p[1].hole) return .{ .typ = "[]const u8" };
                _ = try c.scopedExpr(&p[1], "RString");
                return .{ .typ = "[]const u8" };
            }
            if (same(op, "read_byte") and p.len == 2) {
                if (p[1].hole) return .{ .typ = try c.resultType("u8", "Error") };
                if (!c.reads) return c.fail(n, "read_byte requires effect file.read", .{});
                _ = try c.scopedExpr(&p[1], "FileReadCap");
                return .{ .typ = try c.resultType("u8", "Error") };
            }
            if (binaryOp(op) and p.len == 3) return c.binaryExpr(n, expected);
        }
        if (p[0].hole) {
            try c.noteFocus(p[0], "expression", expected, if (expected) |typ| c.resultError(typ) else "");
            c.markUnresolved();
            return .{ .typ = unknown };
        }
        return c.apply(n);
    }

    fn function(c: *Compiler, n: Node) !void {
        const p = n.children;
        if (c.partial and (p.len < 2 or p[1].hole)) return;
        if (!tagged(n, "fn") or p.len < 4) {
            if (c.partial) return;
            return c.fail(n, "expected function declaration", .{});
        }
        if (c.partial and (p[2].hole or p[3].hole)) return;
        const name = try c.identifier(&p[1]);
        if (c.functions.contains(name)) return c.fail(p[1], "duplicate function '{s}'", .{name});
        if (c.error_types.contains(name)) return c.fail(p[1], "name '{s}' is already an error type", .{name});
        if (p[2].atom != null) return c.fail(p[2], "expected parameter list", .{});
        c.locals.clearRetainingCapacity();
        for (p[2].children) |*param| {
            if (param.hole) return;
            if (param.atom != null or param.children.len != 2) {
                if (c.partial) return;
                return c.fail(param.*, "expected (name type) parameter", .{});
            }
            if (param.children[0].hole or param.children[1].hole) return;
            if (same(param.children[0].atom orelse "", name))
                return c.fail(param.children[0], "parameter '{s}' shadows the function name", .{name});
            _ = try c.bind(&param.children[0], try c.parseType(&param.children[1]), false);
        }
        c.result = try c.parseType(&p[3]);
        const has_effects = p.len > 4 and tagged(p[4], "effects");
        c.reads = if (has_effects) try c.effects(p[4]) else false;
        const params = try c.a.dupe(Binding, c.locals.items);
        const param_types = try c.a.alloc(Text, params.len);
        for (params, 0..) |binding, i| param_types[i] = binding.typ;
        const fn_type = try c.fn_types.intern(c.a, param_types, c.result, c.reads);
        try c.functions.put(c.a, name, .{ .params = params, .result = c.result, .reads = c.reads, .fn_type = fn_type });
        if (c.skip_closed_bodies and (c.open_body == null or n.offset != c.open_body.?)) return;
        const body_start: usize = if (has_effects) 5 else 4;
        const deferred = if (c.defer_body_check) |offset| offset == n.offset else false;
        const body = p[body_start..];
        if (deferred) {
            if (body.len > 0) _ = try c.blockSeq(body, c.result, true);
        } else if (body.len == 0) {
            if (!c.assignable("unit", c.result)) return c.fail(n, "function body has type unit, expected {s}", .{c.result});
        } else {
            _ = try c.blockSeq(body, c.result, false);
        }
    }

    fn module(c: *Compiler, n: Node) !void {
        if (c.partial and (n.hole or n.children.len == 0 or n.children[0].hole)) {
            try c.installBuiltinError();
            return;
        }
        if (!tagged(n, "module") or n.children.len < 2) return c.fail(n, "expected (module name ...)", .{});
        if (n.children[1].hole) {
            if (!c.partial) return c.fail(n.children[1], "expected identifier", .{});
            try c.installBuiltinError();
            return;
        }
        _ = try c.identifier(&n.children[1]);
        try c.installBuiltinError();
        for (n.children[2..]) |declaration| {
            if (declaration.hole) continue;
            if (tagged(declaration, "errtype")) try c.registerErrorType(declaration);
            if (!tagged(declaration, "errtype") and !tagged(declaration, "fn")) {
                if (c.partial) continue;
                return c.fail(declaration, "expected fn or errtype declaration", .{});
            }
        }
        for (n.children[2..]) |declaration| {
            if (declaration.hole or !tagged(declaration, "fn") or declaration.children.len < 2) continue;
            if (declaration.children[1].hole) continue;
            const name = declaration.children[1].atom orelse continue;
            if (sexpr.identifier(name)) try c.declare(declaration.origin, name);
        }
        try c.validateErrorTypes();
        for (n.children[2..]) |declaration| {
            if (tagged(declaration, "fn")) try c.function(declaration);
        }
    }
};

fn persistTypes(a: Allocator, n: *Node) Allocator.Error!void {
    if (n.typ.len > 0) n.typ = try a.dupe(u8, n.typ);
    for (n.children) |*child| try persistTypes(a, child);
}

/// 验证如意源码并检查其类型。
pub fn validateSource(a: Allocator, source: Text, diag: *Text) anyerror!void {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var detail: Text = "";
    diag.* = "";
    const root = sexpr.parse(arena.allocator(), source, &detail) catch |err| {
        diag.* = try a.dupe(u8, detail);
        return err;
    };
    try validateTree(arena.allocator(), root, diag);
}

/// 验证 AST，并把规范化类型名写回表达式节点。
pub fn validateTree(a: Allocator, root: Node, diag: *Text) !void {
    return validatePrefix(a, root, diag, null);
}

/// 验证 AST。open_function 是仍在输入中的函数节点偏移；该函数的体结果检查延后。
pub fn validatePrefix(a: Allocator, root: Node, diag: *Text, open_function: ?usize) !void {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var detail: Text = "";
    diag.* = "";
    _ = check(arena.allocator(), root, false, null, open_function, false, &detail) catch |err| {
        diag.* = try a.dupe(u8, detail);
        return err;
    };
    var tree = root;
    try persistTypes(a, &tree);
}

/// 在部分 AST 上做增量检查。洞节点表示尚未输入的内容，未声明的错误类型
/// 先按不透明类型处理；返回当前光标的语义快照，供补全使用。
pub fn validatePartial(a: Allocator, root: Node, diag: *Text, focus: ?usize, open_function: ?usize) !Snapshot {
    diag.* = "";
    var detail: Text = "";
    return check(a, root, true, focus, open_function, false, &detail) catch |err| {
        diag.* = detail;
        return err;
    };
}

/// 增量检查：只重新推断正在输入的函数体，其余已闭合函数沿用声明阶段的签名。
pub fn validateIncremental(a: Allocator, root: Node, diag: *Text, focus: ?usize, open_function: ?usize) !Snapshot {
    diag.* = "";
    var detail: Text = "";
    return check(a, root, true, focus, open_function, true, &detail) catch |err| {
        diag.* = detail;
        return err;
    };
}

fn check(a: Allocator, root: Node, partial: bool, focus: ?usize, open_function: ?usize, incremental: bool, diag: *Text) !Snapshot {
    var c: Compiler = .{
        .a = a,
        .diag = diag,
        .partial = partial,
        .focus = focus,
        .defer_body_check = open_function,
        .skip_closed_bodies = incremental,
        .open_body = open_function,
    };
    try c.module(root);
    return snapshot(&c);
}

fn lessText(_: void, x: Text, y: Text) bool {
    return std.mem.lessThan(u8, x, y);
}

fn snapshot(c: *Compiler) !Snapshot {
    var out: Snapshot = .{
        .focus_kind = c.focus_kind,
        .expected = c.focus_expected,
        .expected_error = c.focus_error,
        .locals = c.focus_locals,
        .unresolved = c.unresolved,
    };
    const function_out = try c.a.alloc(FunctionInfo, c.functions.count());
    var fi: usize = 0;
    var functions = c.functions.iterator();
    while (functions.next()) |entry| {
        const sig = entry.value_ptr.*;
        const params = try c.a.alloc(Visible, sig.params.len);
        for (sig.params, 0..) |param, i| params[i] = .{ .name = param.name, .typ = param.typ, .mutable = param.mutable };
        function_out[fi] = .{ .name = entry.key_ptr.*, .params = params, .result = sig.result, .reads = sig.reads };
        fi += 1;
    }
    std.mem.sort(FunctionInfo, function_out, {}, struct {
        fn lt(_: void, x: FunctionInfo, y: FunctionInfo) bool {
            return lessText({}, x.name, y.name);
        }
    }.lt);
    out.functions = function_out;

    const error_out = try c.a.alloc(ErrorInfo, c.error_types.count());
    var ei: usize = 0;
    var errors = c.error_types.iterator();
    while (errors.next()) |entry| {
        const et = entry.value_ptr.*;
        const tags = try c.a.alloc(Text, et.tags.count());
        var ti: usize = 0;
        var tag_it = et.tags.keyIterator();
        while (tag_it.next()) |tag| : (ti += 1) tags[ti] = tag.*;
        std.mem.sort(Text, tags, {}, lessText);
        error_out[ei] = .{ .name = entry.key_ptr.*, .tags = tags, .members = et.members.items };
        ei += 1;
    }
    std.mem.sort(ErrorInfo, error_out, {}, struct {
        fn lt(_: void, x: ErrorInfo, y: ErrorInfo) bool {
            return lessText({}, x.name, y.name);
        }
    }.lt);
    out.errors = error_out;
    return out;
}

test "typed validation checks all match arms and releases scratch allocations on failure" {
    const a = std.testing.allocator;
    const invalid = [_]Text{
        "(module m (fn f () i32 (if true (return 1) (return false))))",
        "(module m (fn f ((r (result i32))) i32 (match r (ok x (return x)) (err e))))",
        "(module m (fn f ((r (result i32))) i32 (match r (ok x x) (err e (return x)))))",
        "(module m (fn f () i32 (g)) (fn g () i32 0))",
        "(module m (fn f () u64 18446744073709551616))",
        "(module m (fn f () bool (< 1 (int u8 2))))",
        "(module m (fn g () bool (effects file.read) true) (fn f () bool (g)))",
        "(module m (fn r () i32 (effects file.read) 0) (fn apply ((f (fn () i32))) i32 (f)) (fn main () i32 (apply r)))",
    };
    for (invalid) |source| {
        var diag: Text = "";
        try std.testing.expectError(error.InvalidSource, validateSource(a, source, &diag));
        try std.testing.expect(diag.len != 0);
    }
}

test "named error types compose direct members and keep tags namespaced" {
    const a = std.testing.allocator;
    const valid = [_]Text{
        "(module m (errtype A X) (fn f () (result i32 A) (ok 1)))",
        "(module m (errtype B X) (errtype A (includes B) Y) (fn g () (result i32 B) (err .X)) (fn f () (result i32 A) (let x i32 (try (g))) (ok x)))",
        "(module m (errtype B X) (errtype A (includes B)) (fn f ((e A)) bool (= e B.X)))",
        "(module m (errtype B X) (errtype A (includes B)) (fn f ((e A)) bool (= e .X)))",
        "(module m (errtype B X) (errtype A (includes B)) (fn f () (result i32 A) (err B.X)))",
        "(module m (errtype A (includes Error)) (fn f () (result i32 A) (err .Io)))",
        "(module m (errtype A (includes Error)) (fn f ((e A)) bool (= e .Io)))",
        "(module m (errtype A (includes Error)) (fn f ((e A)) bool (= e Error.Denied)))",
        "(module m (errtype A (includes Error)) (fn g () (result i32 Error) (err .Io)) (fn f () (result i32 A) (let x i32 (try (g))) (ok x)))",
        "(module m (errtype A X) (fn f () (result i32 A) (err .X)))",
        "(module m (errtype A X) (fn f () A A.X))",
        "(module m (errtype A X) (fn f () A .X))",
        "(module m (errtype A X) (fn X () i32 2) (fn g () i32 (X)))",
        "(module m (errtype A X) (fn g () i32 (let X i32 2) X))",
    };
    for (valid) |source| {
        var diag: Text = "";
        try validateSource(a, source, &diag);
    }
    const invalid = [_]Text{
        "(module m (errtype A))",
        "(module m (errtype A X X))",
        "(module m (errtype A (includes B)))",
        "(module m (errtype A (includes B)) (errtype B (includes A)))",
        "(module m (errtype A (includes Error)) (errtype B (includes A)) (fn g () (result i32 Error) (err .Io)) (fn f () (result i32 B) (try (g))))",
        "(module m (errtype A (includes Error)) (fn f () (result i32 A) (err .Nope)))",
        "(module m (errtype B X) (errtype A (includes B) X) (errtype C X) (errtype D (includes B) (includes C)) (fn f () (result i32 D) (err .X)))",
        "(module m (errtype B X) (errtype A (includes B)) (fn g () (result i32 B) (err .X)) (fn f () (result i32 A) (g)))",
        "(module m (errtype B X) (errtype C Y) (errtype A (includes B)) (fn g () (result i32 C) (err .Y)) (fn f () (result i32 A) (try (g))))",
        "(module m (errtype A X) (errtype B X) (fn f () (result i32 A) (err B.X)))",
        "(module m (errtype A X) (fn f () (result i32 A) (err X)))",
        "(module m (errtype B X) (errtype A (includes B)) (fn f () A A.X))",
        "(module m (errtype A X) (fn A () i32 0))",
        "(module m (fn f () i32 1) (fn g () i32 (let f i32 2) f))",
        "(module m (errtype A X) (fn g () i32 (let A i32 2) A))",
        "(module m (fn g () i32 (let later i32 2) later) (fn later () i32 1))",
        "(module m (fn g ((later i32)) i32 later) (fn later () i32 1))",
    };
    for (invalid) |source| {
        var diag: Text = "";
        try std.testing.expectError(error.InvalidSource, validateSource(a, source, &diag));
        try std.testing.expect(diag.len != 0);
    }
}

test "data types reject invalid dimensions, fields, and operands" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][2]Text{
        .{ "f32", "0.1" },
        .{ "f64", "(+ (float f64 1) (float f32 2))" },
        .{ "f32", "(float f32 1e400)" },
        .{ "(array 01 i32)", "(array_of i32 1)" },
        .{ "(array -1 i32)", "(array_of i32)" },
        .{ "(array 2 i32)", "(array_of i32 1)" },
        .{ "(array 1 i32)", "(array_of i32 true)" },
        .{ "i32", "(at (array_of i32 0) (int i32 0))" },
        .{ "usize", "(len true)" },
        .{ "(record)", "(record_of ())" },
        .{ "(record (a i32) (a f32))", "0" },
        .{ "(record (a i32))", "(record_of ((a i32 0) (a i32 1)))" },
        .{ "(record (a i32))", "(record_of ((a i32 true)))" },
        .{ "(record (a i32))", "(record_of ((b i32 0)))" },
        .{ "i32", "(field (record_of ((a i32 0))) b)" },
        .{ "i32", "(field (record_of ((é i32 0))) é)" },
        .{ "i32", "(field (record_of ((+ i32 0))) +)" },
    }) |example| {
        const program = try std.fmt.allocPrint(a, "(module demo (fn run () {s} {s}))", .{ example[0], example[1] });
        var diag: Text = "";
        try std.testing.expectError(error.InvalidSource, validateSource(a, program, &diag));
        try std.testing.expect(diag.len > 0);
    }
}
