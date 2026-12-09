const std = @import("std");
const sexpr = @import("sexpr.zig");
const data = @import("data_types.zig");

const Node = sexpr.Node;
const Text = []const u8;
const Allocator = std.mem.Allocator;
const Binding = struct { name: Text, typ: Text, mutable: bool };
const Signature = struct { params: []const Binding, result: Text, reads: bool };
const Value = struct { typ: Text };
const integers = .{ i8, i16, i32, i64, u8, u16, u32, u64, usize };

fn same(x: Text, y: Text) bool {
    return std.mem.eql(u8, x, y);
}
fn integer(t: Text) bool {
    inline for (integers) |I| if (same(t, @typeName(I))) return true;
    return false;
}
fn payload(t: Text) ?Text {
    const prefix = "RResult(";
    return if (std.mem.startsWith(u8, t, prefix) and t.len > prefix.len and t[t.len - 1] == ')') t[prefix.len .. t.len - 1] else null;
}
fn tagged(n: Node, tag: Text) bool {
    return n.atom == null and n.children.len > 0 and same(n.children[0].atom orelse "", tag);
}

const Compiler = struct {
    a: Allocator,
    diag: *Text,
    functions: std.StringHashMapUnmanaged(Signature) = .empty,
    locals: std.ArrayList(Binding) = .empty,
    result: Text = "",
    reads: bool = false,
    types: std.StringHashMapUnmanaged(Text) = .empty,
    records: data.Records = .{},

    fn fail(c: *Compiler, n: Node, comptime fmt: Text, args: anytype) error{ InvalidSource, OutOfMemory } {
        c.diag.* = std.fmt.allocPrint(c.a, "{s}:byte {d}: " ++ fmt, .{ n.origin, n.offset } ++ args) catch return error.OutOfMemory;
        return error.InvalidSource;
    }
    fn text(c: *Compiler, comptime fmt: Text, args: anytype) !Text {
        return std.fmt.allocPrint(c.a, fmt, args);
    }
    fn identifier(c: *Compiler, n: Node) !Text {
        const s = n.atom orelse return c.fail(n, "expected identifier", .{});
        if (!sexpr.identifier(s)) return c.fail(n, "invalid or reserved identifier '{s}'", .{s});
        return s;
    }
    fn parseType(c: *Compiler, n: Node) anyerror!Text {
        if (n.atom) |s| {
            if (integer(s) or data.isFloat(s) or same(s, "bool") or same(s, "FileReadCap")) return s;
            if (same(s, "errorcode")) return "RuyiError";
            if (same(s, "string")) return "RString";
        } else if (n.children.len == 2) {
            if (tagged(n, "slice")) return c.text("[]const {s}", .{try c.parseType(n.children[1])});
            if (tagged(n, "result")) return c.text("RResult({s})", .{try c.parseType(n.children[1])});
        }
        if (tagged(n, "array") and n.children.len == 3) {
            const count = data.dimension(n.children[1].atom orelse "") orelse return c.fail(n.children[1], "invalid array dimension", .{});
            return c.text("[{d}]{s}", .{ count, try c.parseType(n.children[2]) });
        }
        if (tagged(n, "record")) return (try c.record(n, n.children[1..], false)).typ;
        return c.fail(n, "expected a type", .{});
    }
    fn record(c: *Compiler, n: Node, rows: []const Node, construct: bool) anyerror!Value {
        if (rows.len == 0) return c.fail(n, "record requires at least one field", .{});
        const fields = try c.a.alloc(data.Field, rows.len);
        for (rows, fields) |row, *field| {
            const p = row.children;
            if (p.len != @as(usize, if (construct) 3 else 2)) return c.fail(row, "invalid record field declaration", .{});
            const name = p[0].atom orelse "";
            if (!sexpr.identifier(name)) return c.fail(p[0], "invalid record field name", .{});
            field.* = .{ .name = name, .typ = try c.parseType(p[1]) };
            if (construct) _ = try c.expr(&p[2], field.typ);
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
    fn bind(c: *Compiler, n: Node, typ: Text, mutable: bool) !Text {
        const name = try c.identifier(n);
        if (c.lookup(name) != null) return c.fail(n, "value '{s}' already visible", .{name});
        try c.locals.append(c.a, .{ .name = name, .typ = typ, .mutable = mutable });
        return name;
    }
    fn resolve(c: *Compiler, n: Node) !Binding {
        const name = try c.identifier(n);
        return c.lookup(name) orelse c.fail(n, "unknown value '{s}'", .{name});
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
    fn errorTag(c: *Compiler, n: Node) !Text {
        const s = n.atom orelse "";
        if (same(s, "Denied") or same(s, "Io") or same(s, "Invalid") or same(s, "EndOfInput")) return s;
        return c.fail(n, "unknown error code '{s}'", .{s});
    }
    fn expr(c: *Compiler, n: *Node, expected: ?Text) anyerror!Value {
        const value = try c.infer(n.*, expected);
        if (expected) |typ| if (!same(typ, value.typ)) return c.fail(n.*, "expected {s}, got {s}", .{ typ, value.typ });
        const slot = try c.types.getOrPut(c.a, value.typ);
        if (!slot.found_existing) slot.value_ptr.* = value.typ;
        n.typ = slot.value_ptr.*;
        return value;
    }
    fn infer(c: *Compiler, n: Node, expected: ?Text) anyerror!Value {
        if (n.atom) |s| {
            if (s.len >= 2 and s[0] == '"') return .{ .typ = "RString" };
            if (same(s, "true") or same(s, "false")) return .{ .typ = "bool" };
            if (s.len > 0 and (std.ascii.isDigit(s[0]) or s[0] == '-')) return c.literal(n, expected orelse "");
            return .{ .typ = (try c.resolve(n)).typ };
        }
        const p = n.children;
        if (tagged(n, "if") and p.len == 4) {
            _ = try c.expr(&p[1], "bool");
            const yes = try c.expr(&p[2], expected);
            _ = try c.expr(&p[3], yes.typ);
            return .{ .typ = yes.typ };
        }
        if (tagged(n, "float") and p.len == 3) {
            const typ = p[1].atom orelse "";
            const literal_text = p[2].atom orelse "";
            inline for (.{ f32, f64 }) |F| if (same(typ, @typeName(F))) {
                _ = data.floatBits(F, literal_text) orelse return c.fail(p[2], "expected finite decimal {s} literal", .{typ});
                return .{ .typ = typ };
            };
            return c.fail(p[1], "float requires f32 or f64", .{});
        }
        if (tagged(n, "array_of") and p.len >= 2) {
            const typ = try c.parseType(p[1]);
            for (p[2..]) |*item| _ = try c.expr(item, typ);
            return .{ .typ = try c.text("[{d}]{s}", .{ p.len - 2, typ }) };
        }
        if ((tagged(n, "len") and p.len == 2) or (tagged(n, "at") and p.len == 3)) {
            const seq = try c.expr(&p[1], null);
            const typ = data.element(seq.typ) orelse return c.fail(p[1], "expected array or slice", .{});
            if (p.len == 2) return .{ .typ = "usize" };
            _ = try c.expr(&p[2], "usize");
            return .{ .typ = typ };
        }
        if (tagged(n, "record_of") and p.len == 2) return c.record(p[1], p[1].children, true);
        if (tagged(n, "field") and p.len == 3) {
            const base = try c.expr(&p[1], null);
            const fields = c.records.fields.get(base.typ) orelse return c.fail(p[1], "field requires a record", .{});
            const key = p[2].atom orelse "";
            if (!sexpr.identifier(key)) return c.fail(p[2], "invalid record field name", .{});
            for (fields) |field| if (same(key, field.name)) return .{ .typ = field.typ };
            return c.fail(p[2], "unknown record field '{s}'", .{key});
        }
        if (tagged(n, "convert") and p.len == 3) {
            const target = try c.parseType(p[1]);
            const value = try c.expr(&p[2], null);
            if (!integer(target) or !integer(value.typ)) return c.fail(n, "convert requires integer types", .{});
            return .{ .typ = try c.text("RResult({s})", .{target}) };
        }
        if (tagged(n, "int") and p.len == 3) return c.literal(p[2], try c.parseType(p[1]));
        if (tagged(n, "call") and p.len >= 2) {
            const name = try c.identifier(p[1]);
            const sig = c.functions.get(name) orelse return c.fail(p[1], "unknown or forward function '{s}'", .{name});
            if (sig.reads and !c.reads) return c.fail(n, "call to '{s}' requires effect file.read", .{name});
            if (p.len - 2 != sig.params.len) return c.fail(n, "wrong argument count for '{s}'", .{name});
            for (p[2..], sig.params) |*arg, param| _ = try c.expr(arg, param.typ);
            return .{ .typ = sig.result };
        }
        if (p.len == 2) {
            if (tagged(n, "error")) {
                _ = try c.errorTag(p[1]);
                return .{ .typ = "RuyiError" };
            }
            if (tagged(n, "err")) {
                const typ = expected orelse "";
                if (payload(typ) == null) return c.fail(n, "err requires an expected result type", .{});
                _ = try c.errorTag(p[1]);
                return .{ .typ = typ };
            }
            if (tagged(n, "ok")) {
                const inner = try c.expr(&p[1], payload(expected orelse ""));
                return .{ .typ = try c.text("RResult({s})", .{inner.typ}) };
            }
            if (tagged(n, "try")) {
                if (payload(c.result) == null) return c.fail(n, "try requires an enclosing result function", .{});
                const inner = try c.expr(&p[1], if (expected) |typ| try c.text("RResult({s})", .{typ}) else null);
                return .{ .typ = payload(inner.typ) orelse return c.fail(p[1], "try requires a result", .{}) };
            }
            if (tagged(n, "utf8_bytes")) {
                _ = try c.expr(&p[1], "RString");
                return .{ .typ = "[]const u8" };
            }
            if (tagged(n, "read_byte")) {
                if (!c.reads) return c.fail(n, "read_byte requires effect file.read", .{});
                _ = try c.expr(&p[1], "FileReadCap");
                return .{ .typ = "RResult(u8)" };
            }
        }
        if (p.len == 3) {
            const op = p[0].atom orelse "";
            const arithmetic = same(op, "+") or same(op, "-") or same(op, "*") or same(op, "/") or same(op, "%");
            const equality = same(op, "=");
            if (arithmetic or equality or same(op, "<") or same(op, ">") or same(op, "<=") or same(op, ">=")) {
                const left = try c.expr(&p[1], if (arithmetic and integer(expected orelse "")) expected else null);
                if (!integer(left.typ) and !data.isFloat(left.typ) and !(equality and (same(left.typ, "bool") or same(left.typ, "RuyiError")))) return c.fail(p[1], "invalid operand type {s} for {s}", .{ left.typ, op });
                _ = try c.expr(&p[2], left.typ);
                if (same(op, "%") and !integer(left.typ)) return c.fail(p[1], "% requires integer operands", .{});
                return .{ .typ = if (arithmetic) left.typ else "bool" };
            }
        }
        return c.fail(n, "invalid expression or operand count", .{});
    }
    fn statements(c: *Compiler, body: []const Node) anyerror!bool {
        const count = c.locals.items.len;
        defer c.locals.shrinkRetainingCapacity(count);
        var returns = false;
        for (body) |statement| {
            if (returns) return c.fail(statement, "statement follows a guaranteed return", .{});
            returns = try c.stmt(statement);
        }
        return returns;
    }
    fn arm(c: *Compiler, n: Node, tag: Text, typ: Text) !bool {
        if (!tagged(n, tag) or n.children.len < 2) return c.fail(n, "expected ({s} name statements...)", .{tag});
        const count = c.locals.items.len;
        defer c.locals.shrinkRetainingCapacity(count);
        _ = try c.bind(n.children[1], typ, false);
        return c.statements(n.children[2..]);
    }
    fn stmt(c: *Compiler, n: Node) anyerror!bool {
        const p = n.children;
        if ((tagged(n, "let") or tagged(n, "var")) and p.len == 4) {
            const mutable = tagged(n, "var");
            const typ = try c.parseType(p[2]);
            _ = try c.expr(&p[3], typ);
            _ = try c.bind(p[1], typ, mutable);
        } else if (tagged(n, "set") and p.len == 3) {
            const binding = try c.resolve(p[1]);
            if (!binding.mutable) return c.fail(p[1], "'{s}' is immutable", .{binding.name});
            _ = try c.expr(&p[2], binding.typ);
        } else if (tagged(n, "return") and p.len == 2) {
            _ = try c.expr(&p[1], c.result);
            return true;
        } else if (tagged(n, "if") and (p.len == 3 or p.len == 4)) {
            _ = try c.expr(&p[1], "bool");
            if (!tagged(p[2], "then")) return c.fail(p[2], "expected then clause", .{});
            const yes = try c.statements(p[2].children[1..]);
            var no = false;
            if (p.len == 4) {
                if (!tagged(p[3], "else")) return c.fail(p[3], "expected else clause", .{});
                no = try c.statements(p[3].children[1..]);
            }
            return yes and no;
        } else if (tagged(n, "while") and p.len >= 2) {
            _ = try c.expr(&p[1], "bool");
            _ = try c.statements(p[2..]);
        } else if (tagged(n, "for") and p.len >= 3) {
            const seq = try c.expr(&p[2], null);
            const typ = data.element(seq.typ) orelse return c.fail(p[2], "for requires a slice or array", .{});
            const count = c.locals.items.len;
            defer c.locals.shrinkRetainingCapacity(count);
            _ = try c.bind(p[1], typ, false);
            _ = try c.statements(p[3..]);
        } else if (tagged(n, "match") and p.len == 4) {
            const value = try c.expr(&p[1], null);
            const inner = payload(value.typ) orelse return c.fail(p[1], "match requires a result", .{});
            const yes = try c.arm(p[2], "ok", inner);
            const no = try c.arm(p[3], "err", "RuyiError");
            return yes and no;
        } else return c.fail(n, "invalid statement or operand count", .{});
        return false;
    }
    fn function(c: *Compiler, n: Node) !void {
        const p = n.children;
        if (!tagged(n, "fn") or p.len < 4) return c.fail(n, "expected function declaration", .{});
        const name = try c.identifier(p[1]);
        if (c.functions.contains(name)) return c.fail(p[1], "duplicate function '{s}'", .{name});
        if (p[2].atom != null) return c.fail(p[2], "expected parameter list", .{});
        c.locals.clearRetainingCapacity();
        for (p[2].children) |param| {
            if (param.atom != null or param.children.len != 2) return c.fail(param, "expected (name type) parameter", .{});
            _ = try c.bind(param.children[0], try c.parseType(param.children[1]), false);
        }
        c.result = try c.parseType(p[3]);
        c.reads = false;
        const has_effects = p.len > 4 and tagged(p[4], "effects");
        if (has_effects) for (p[4].children[1..]) |effect| {
            if (!same(effect.atom orelse "", "file.read")) return c.fail(effect, "unknown effect", .{});
            if (c.reads) return c.fail(effect, "duplicate file.read effect", .{});
            c.reads = true;
        };
        const params = try c.a.dupe(Binding, c.locals.items);
        try c.functions.put(c.a, name, .{ .params = params, .result = c.result, .reads = c.reads });
        const body_start: usize = if (has_effects) 5 else 4;
        if (!try c.statements(p[body_start..])) return c.fail(n, "function '{s}' must guarantee return", .{name});
    }
    fn module(c: *Compiler, n: Node) !void {
        if (!tagged(n, "module") or n.children.len < 2) return c.fail(n, "expected (module name ...)", .{});
        _ = try c.identifier(n.children[1]);
        for (n.children[2..]) |declaration| try c.function(declaration);
    }
};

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
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var detail: Text = "";
    diag.* = "";
    var c: Compiler = .{ .a = arena.allocator(), .diag = &detail };
    c.module(root) catch |err| {
        diag.* = try a.dupe(u8, detail);
        return err;
    };
}

test "typed validation checks all match arms and releases scratch allocations on failure" {
    const a = std.testing.allocator;
    const invalid = [_]Text{
        "(module m (fn f () i32 (if true (then (return 1)) (else (return false)))))",
        "(module m (fn f ((r (result i32))) i32 (match r (ok x (return x)) (err e))))",
        "(module m (fn f ((r (result i32))) i32 (match r (ok x (return x)) (err e (return x)))))",
        "(module m (fn f () i32 (return (call g))) (fn g () i32 (return 0)))",
        "(module m (fn f () u64 (return 18446744073709551616)))",
        "(module m (fn f () bool (return (< 1 (int u8 2)))))",
        "(module m (fn g () bool (effects file.read) (return true)) (fn f () bool (return (call g))))",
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
        .{ "i32", "(field (record_of ((call i32 0))) call)" },
    }) |example| {
        const program = try std.fmt.allocPrint(a, "(module demo (fn run () {s} (return {s})))", .{ example[0], example[1] });
        var diag: Text = "";
        try std.testing.expectError(error.InvalidSource, validateSource(a, program, &diag));
        try std.testing.expect(diag.len > 0);
    }
}
