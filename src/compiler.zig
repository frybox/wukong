const std = @import("std");
const sexpr = @import("sexpr.zig");
const data = @import("data_types.zig");
const Node = sexpr.Node;
const Text = []const u8;
const Allocator = std.mem.Allocator;
const Binding = struct { name: Text, typ: Text, mutable: bool };
const Signature = struct { params: []const Binding, result: Text, reads: bool };
const Value = struct { typ: Text, code: Text };
const integers = .{ i8, i16, i32, i64, u8, u16, u32, u64, usize };

fn same(x: Text, y: Text) bool {
    return std.mem.eql(u8, x, y);
}

fn integer(t: Text) bool {
    inline for (integers) |I| if (same(t, @typeName(I))) return true;
    return false;
}

fn payload(t: Text) ?Text {
    // Constructed types use their canonical Zig spelling throughout the checker.
    const prefix = "RResult(";
    return if (std.mem.startsWith(u8, t, prefix)) t[prefix.len .. t.len - 1] else null;
}

fn tagged(n: Node, tag: Text) bool {
    return n.atom == null and n.children.len > 0 and same(n.children[0].atom orelse "", tag);
}

const Compiler = struct {
    a: Allocator,
    diag: *Text,
    out: std.ArrayList(u8) = .empty,
    functions: std.StringHashMapUnmanaged(Signature) = .empty,
    locals: std.ArrayList(Binding) = .empty,
    result: Text = "",
    reads: bool = false,
    serial: usize = 0,
    annotation_allocator: ?Allocator = null,
    types: std.StringHashMapUnmanaged(Text) = .empty,
    records: data.Records = .{},

    fn fail(c: *Compiler, n: Node, comptime fmt: Text, args: anytype) error{ InvalidSource, OutOfMemory } {
        c.diag.* = std.fmt.allocPrint(c.a, "{s}:byte {d}: " ++ fmt, .{ n.origin, n.offset } ++ args) catch return error.OutOfMemory;
        return error.InvalidSource;
    }

    fn fmtText(c: *Compiler, comptime fmt: Text, args: anytype) !Text {
        return std.fmt.allocPrint(c.a, fmt, args);
    }

    fn fmtCode(c: *Compiler, comptime fmt: Text, args: anytype) !Text {
        if (c.annotation_allocator != null) return "";
        return c.fmtText(fmt, args);
    }

    fn emit(c: *Compiler, comptime fmt: Text, args: anytype) !void {
        if (c.annotation_allocator != null) return;
        try c.out.print(c.a, fmt, args);
    }

    fn freshTemp(c: *Compiler) !Text {
        if (c.annotation_allocator != null) return "";
        c.serial += 1;
        return c.fmtText("t_{d}", .{c.serial});
    }

    fn temp(c: *Compiler, typ: Text, comptime fmt: Text, args: anytype) !Value {
        if (c.annotation_allocator != null) return .{ .typ = typ, .code = "" };
        const name = try c.freshTemp();
        try c.emit("const {s}: {s} = " ++ fmt ++ ";\n", .{ name, typ } ++ args);
        return .{ .typ = typ, .code = name };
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
            if (tagged(n, "slice")) return c.fmtText("[]const {s}", .{try c.parseType(n.children[1])});
            if (tagged(n, "result")) return c.fmtText("RResult({s})", .{try c.parseType(n.children[1])});
        }
        if (tagged(n, "array") and n.children.len == 3) {
            const count = data.dimension(n.children[1].atom orelse "") orelse return c.fail(n.children[1], "invalid array dimension", .{});
            return c.fmtText("[{d}]{s}", .{ count, try c.parseType(n.children[2]) });
        }
        if (tagged(n, "record")) return (try c.record(n, n.children[1..], false)).typ;
        return c.fail(n, "expected a type", .{});
    }

    fn record(c: *Compiler, n: Node, rows: []const Node, construct: bool) anyerror!Value {
        if (rows.len == 0) return c.fail(n, "record requires at least one field", .{});
        const fields = try c.a.alloc(data.Field, rows.len);
        var values: std.ArrayList(u8) = .empty;
        for (rows, fields) |row, *field| {
            const p = row.children;
            if (p.len != @as(usize, if (construct) 3 else 2)) return c.fail(row, "invalid record field declaration", .{});
            const name = p[0].atom orelse "";
            if (!sexpr.identifier(name)) return c.fail(p[0], "invalid record field name", .{});
            field.* = .{ .name = name, .typ = try c.parseType(p[1]) };
            if (construct) {
                const value = try c.expr(&p[2], field.typ);
                if (c.annotation_allocator == null) try values.print(c.a, ".f_{s} = {s},", .{ name, value.code });
            }
        }
        const t = c.records.intern(c.a, fields) catch |err| switch (err) {
            error.DuplicateField => return c.fail(n, "duplicate record field", .{}),
            else => return err,
        };
        return if (construct) c.temp(t, ".{{{s}}}", .{values.items}) else .{ .typ = t, .code = "" };
    }

    fn lookup(c: *Compiler, s: Text) ?Binding {
        for (c.locals.items) |b| if (same(b.name, s)) return b;
        return null;
    }

    fn bind(c: *Compiler, n: Node, t: Text, mutable: bool) !Text {
        const s = try c.identifier(n);
        if (c.lookup(s) != null) return c.fail(n, "value '{s}' already visible", .{s});
        try c.locals.append(c.a, .{ .name = s, .typ = t, .mutable = mutable });
        return s;
    }

    fn resolve(c: *Compiler, n: Node) !Binding {
        const s = try c.identifier(n);
        return c.lookup(s) orelse c.fail(n, "unknown value '{s}'", .{s});
    }

    fn literal(c: *Compiler, n: Node, t: Text) !Value {
        const s = n.atom orelse return c.fail(n, "expected decimal integer", .{});
        const digits = if (std.mem.startsWith(u8, s, "-")) s[1..] else s;
        if (digits.len == 0 or (digits.len > 1 and digits[0] == '0')) return c.fail(n, "invalid decimal integer", .{});
        for (digits) |ch| if (!std.ascii.isDigit(ch)) return c.fail(n, "invalid decimal integer", .{});
        const canonical = if (same(s, "-0")) "0" else s;
        inline for (integers) |I| {
            if (same(t, @typeName(I))) {
                _ = std.fmt.parseInt(I, canonical, 10) catch return c.fail(n, "integer literal out of range for {s}", .{t});
                return .{ .typ = t, .code = try c.fmtCode("@as({s}, {s})", .{ t, canonical }) };
            }
        }
        return c.fail(n, "integer literal requires an expected integer type", .{});
    }

    fn errorTag(c: *Compiler, n: Node) !Text {
        const s = n.atom orelse "";
        if (same(s, "Denied") or same(s, "Io") or same(s, "Invalid") or same(s, "EndOfInput")) return s;
        return c.fail(n, "unknown error code '{s}'", .{s});
    }

    fn expr(c: *Compiler, n: *Node, expected: ?Text) anyerror!Value {
        const value = try c.infer(n.*, expected);
        if (expected) |t| if (!same(t, value.typ)) return c.fail(n.*, "expected {s}, got {s}", .{ t, value.typ });
        if (c.annotation_allocator) |a| {
            const slot = try c.types.getOrPut(c.a, value.typ);
            if (!slot.found_existing) slot.value_ptr.* = try a.dupe(u8, value.typ);
            n.typ = slot.value_ptr.*;
        }
        return value;
    }

    fn infer(c: *Compiler, n: Node, expected: ?Text) anyerror!Value {
        if (n.atom) |s| {
            if (s.len >= 2 and s[0] == '"') {
                if (c.annotation_allocator != null) return .{ .typ = "RString", .code = "" };
                var bytes: std.ArrayList(u8) = .empty;
                var i: usize = 1;
                while (i < s.len - 1) : (i += 1) {
                    const byte = if (s[i] == '\\') blk: {
                        i += 1;
                        break :blk switch (s[i]) {
                            'n' => @as(u8, '\n'),
                            'r' => '\r',
                            't' => '\t',
                            else => s[i],
                        };
                    } else s[i];
                    try bytes.append(c.a, byte);
                }
                return c.temp("RString", ".{{ .bytes = \"{f}\" }}", .{std.zig.fmtString(bytes.items)});
            }
            if (same(s, "true") or same(s, "false")) return .{ .typ = "bool", .code = s };
            if (s.len > 0 and (std.ascii.isDigit(s[0]) or s[0] == '-')) return c.literal(n, expected orelse "");
            const b = try c.resolve(n);
            return .{ .typ = b.typ, .code = try c.fmtCode("v_{s}", .{b.name}) };
        }
        const p = n.children;
        if (tagged(n, "if") and p.len == 4) {
            const cond = try c.expr(&p[1], "bool");
            const result = try c.freshTemp();
            try c.emit("const {s} = {s}_if: {{\nif ({s}) {{\n", .{ result, result, cond.code });
            const yes = try c.expr(&p[2], expected);
            try c.emit("break :{s}_if {s};\n}} else {{\n", .{ result, yes.code });
            const no = try c.expr(&p[3], yes.typ);
            try c.emit("break :{s}_if {s};\n}}\n}};\n", .{ result, no.code });
            return .{ .typ = yes.typ, .code = result };
        }
        if (tagged(n, "float") and p.len == 3) {
            const t = p[1].atom orelse "";
            const s = p[2].atom orelse "";
            inline for (.{ f32, f64 }, .{ u32, u64 }) |F, U| {
                if (same(t, @typeName(F))) {
                    const bits = data.floatBits(F, s) orelse return c.fail(p[2], "expected finite decimal {s} literal", .{t});
                    return .{ .typ = t, .code = try c.fmtCode("@as({s}, @bitCast(@as({s}, 0x{x})))", .{ t, @typeName(U), bits }) };
                }
            }
            return c.fail(p[1], "float requires f32 or f64", .{});
        }
        if (tagged(n, "array_of") and p.len >= 2) {
            const t = try c.parseType(p[1]);
            var items: std.ArrayList(u8) = .empty;
            for (p[2..]) |*item| {
                const value = try c.expr(item, t);
                if (c.annotation_allocator == null) try items.print(c.a, "{s},", .{value.code});
            }
            const array = try c.fmtText("[{d}]{s}", .{ p.len - 2, t });
            return c.temp(array, ".{{{s}}}", .{items.items});
        }
        if ((tagged(n, "len") and p.len == 2) or (tagged(n, "at") and p.len == 3)) {
            const seq = try c.expr(&p[1], null);
            const t = data.element(seq.typ) orelse return c.fail(p[1], "expected array or slice", .{});
            if (p.len == 2) return c.temp("usize", "{s}.len", .{seq.code});
            const index = try c.expr(&p[2], "usize");
            const address = if (std.mem.startsWith(u8, seq.typ, "[]")) "" else "&";
            return c.temp(t, "rCheckedAt({s}, {s}{s}, {s})", .{ t, address, seq.code, index.code });
        }
        if (tagged(n, "record_of") and p.len == 2) return c.record(p[1], p[1].children, true);
        if (tagged(n, "field") and p.len == 3) {
            const base = try c.expr(&p[1], null);
            const fields = c.records.fields.get(base.typ) orelse return c.fail(p[1], "field requires a record", .{});
            const key = p[2].atom orelse "";
            if (!sexpr.identifier(key)) return c.fail(p[2], "invalid record field name", .{});
            for (fields) |field| if (same(key, field.name)) return c.temp(field.typ, "{s}.f_{s}", .{ base.code, key });
            return c.fail(p[2], "unknown record field '{s}'", .{key});
        }
        if (tagged(n, "convert") and p.len == 3) {
            const target = try c.parseType(p[1]);
            const value = try c.expr(&p[2], null);
            if (!integer(target) or !integer(value.typ)) return c.fail(n, "convert requires integer types", .{});
            return c.temp(try c.fmtText("RResult({s})", .{target}), "rConvert({s}, {s})", .{ target, value.code });
        }
        if (tagged(n, "int") and p.len == 3) return c.literal(p[2], try c.parseType(p[1]));
        if (tagged(n, "call") and p.len >= 2) {
            const s = try c.identifier(p[1]);
            const sig = c.functions.get(s) orelse return c.fail(p[1], "unknown or forward function '{s}'", .{s});
            if (sig.reads and !c.reads) return c.fail(n, "call to '{s}' requires effect file.read", .{s});
            if (p.len - 2 != sig.params.len) return c.fail(n, "wrong argument count for '{s}'", .{s});
            var args: std.ArrayList(u8) = .empty;
            for (p[2..], sig.params, 0..) |*arg, param, i| {
                const value = try c.expr(arg, param.typ);
                if (c.annotation_allocator != null) continue;
                if (i != 0) try args.appendSlice(c.a, ", ");
                try args.appendSlice(c.a, value.code);
            }
            return c.temp(sig.result, "r_{s}({s})", .{ s, args.items });
        }
        if (p.len == 2) {
            if (tagged(n, "error")) return .{ .typ = "RuyiError", .code = try c.fmtCode("RuyiError.{s}", .{try c.errorTag(p[1])}) };
            if (tagged(n, "err")) {
                const t = expected orelse "";
                if (payload(t) == null) return c.fail(n, "err requires an expected result type", .{});
                return c.temp(t, ".{{ .err = .{s} }}", .{try c.errorTag(p[1])});
            }
            if (tagged(n, "ok")) {
                const inner = try c.expr(&p[1], payload(expected orelse ""));
                const t = try c.fmtText("RResult({s})", .{inner.typ});
                return c.temp(t, ".{{ .ok = {s} }}", .{inner.code});
            }
            if (tagged(n, "try")) {
                if (payload(c.result) == null) return c.fail(n, "try requires an enclosing result function", .{});
                const inner = try c.expr(&p[1], if (expected) |t| try c.fmtText("RResult({s})", .{t}) else null);
                const t = payload(inner.typ) orelse return c.fail(p[1], "try requires a result", .{});
                return c.temp(t, "switch ({s}) {{ .ok => |x| x, .err => |e| return .{{ .err = e }} }}", .{inner.code});
            }
            if (tagged(n, "utf8_bytes")) {
                const text = try c.expr(&p[1], "RString");
                return c.temp("[]const u8", "{s}.bytes", .{text.code});
            }
            if (tagged(n, "read_byte")) {
                if (!c.reads) return c.fail(n, "read_byte requires effect file.read", .{});
                const cap = try c.expr(&p[1], "FileReadCap");
                return c.temp("RResult(u8)", "rReadByte({s})", .{cap.code});
            }
        }
        if (p.len == 3) {
            const op = p[0].atom orelse "";
            const arithmetic = same(op, "+") or same(op, "-") or same(op, "*") or same(op, "/") or same(op, "%");
            const equality = same(op, "=");
            if (arithmetic or equality or same(op, "<") or same(op, ">") or same(op, "<=") or same(op, ">=")) {
                const left = try c.expr(&p[1], if (arithmetic and integer(expected orelse "")) expected else null);
                if (!integer(left.typ) and !data.isFloat(left.typ) and !(equality and (same(left.typ, "bool") or same(left.typ, "RuyiError")))) return c.fail(p[1], "invalid operand type {s} for {s}", .{ left.typ, op });
                const right = try c.expr(&p[2], left.typ);
                if (same(op, "%")) {
                    if (!integer(left.typ)) return c.fail(p[1], "% requires integer operands", .{});
                    return c.temp(left.typ, "rMod({s}, {s}, {s})", .{ left.typ, left.code, right.code });
                }
                if (same(op, "/")) return c.temp(left.typ, "rDiv({s}, {s}, {s})", .{ left.typ, left.code, right.code });
                if (arithmetic and data.isFloat(left.typ)) {
                    return c.temp(left.typ, "{s} {s} {s}", .{ left.code, op, right.code });
                }
                if (arithmetic) {
                    const pair = try c.freshTemp();
                    try c.emit("const {s} = @{s}WithOverflow({s}, {s});\nif ({s}[1] != 0) @trap();\n", .{ pair, if (same(op, "+")) "add" else if (same(op, "-")) "sub" else "mul", left.code, right.code, pair });
                    return .{ .typ = left.typ, .code = try c.fmtCode("{s}[0]", .{pair}) };
                }
                return c.temp("bool", "{s} {s} {s}", .{ left.code, if (equality) "==" else op, right.code });
            }
        }
        return c.fail(n, "invalid expression or operand count", .{});
    }

    fn statements(c: *Compiler, body: []const Node) anyerror!bool {
        const count = c.locals.items.len;
        defer c.locals.shrinkRetainingCapacity(count);
        var returns = false;
        for (body) |s| {
            if (returns) return c.fail(s, "statement follows a guaranteed return", .{});
            returns = try c.stmt(s);
        }
        return returns;
    }

    fn arm(c: *Compiler, n: Node, tag: Text, t: Text) !bool {
        if (!tagged(n, tag) or n.children.len < 2) return c.fail(n, "expected ({s} name statements...)", .{tag});
        const count = c.locals.items.len;
        defer c.locals.shrinkRetainingCapacity(count);
        const s = try c.bind(n.children[1], t, false);
        try c.emit(".{s} => |v_{s}| {{\n_ = &v_{s};\n", .{ tag, s, s });
        const returns = try c.statements(n.children[2..]);
        try c.emit("}},\n", .{});
        return returns;
    }

    fn stmt(c: *Compiler, n: Node) anyerror!bool {
        const p = n.children;
        if ((tagged(n, "let") or tagged(n, "var")) and p.len == 4) {
            const mutable = tagged(n, "var");
            const t = try c.parseType(p[2]);
            const initial = try c.expr(&p[3], t);
            const s = try c.bind(p[1], t, mutable);
            try c.emit("{s} v_{s}: {s} = {s};\n_ = &v_{s};\n", .{ if (mutable) "var" else "const", s, t, initial.code, s });
        } else if (tagged(n, "set") and p.len == 3) {
            const b = try c.resolve(p[1]);
            if (!b.mutable) return c.fail(p[1], "'{s}' is immutable", .{b.name});
            const value = try c.expr(&p[2], b.typ);
            try c.emit("v_{s} = {s};\n", .{ b.name, value.code });
        } else if (tagged(n, "return") and p.len == 2) {
            const value = try c.expr(&p[1], c.result);
            try c.emit("return {s};\n", .{value.code});
            return true;
        } else if (tagged(n, "if") and (p.len == 3 or p.len == 4)) {
            const cond = try c.expr(&p[1], "bool");
            try c.emit("if ({s}) {{\n", .{cond.code});
            if (!tagged(p[2], "then")) return c.fail(p[2], "expected then clause", .{});
            const yes = try c.statements(p[2].children[1..]);
            var no = false;
            if (p.len == 4) {
                try c.emit("}} else {{\n", .{});
                if (!tagged(p[3], "else")) return c.fail(p[3], "expected else clause", .{});
                no = try c.statements(p[3].children[1..]);
            }
            try c.emit("}}\n", .{});
            return yes and no;
        } else if (tagged(n, "while") and p.len >= 2) {
            try c.emit("while (true) {{\n", .{});
            const cond = try c.expr(&p[1], "bool");
            try c.emit("if (!{s}) break;\n", .{cond.code});
            _ = try c.statements(p[2..]);
            try c.emit("}}\n", .{});
        } else if (tagged(n, "for") and p.len >= 3) {
            const seq = try c.expr(&p[2], null);
            const t = data.element(seq.typ) orelse return c.fail(p[2], "for requires a slice or array", .{});
            const count = c.locals.items.len;
            defer c.locals.shrinkRetainingCapacity(count);
            const s = try c.bind(p[1], t, false);
            const sequence = try c.temp(seq.typ, "{s}", .{seq.code});
            try c.emit("for ({s}) |v_{s}| {{\n_ = &v_{s};\n", .{ sequence.code, s, s });
            _ = try c.statements(p[3..]);
            try c.emit("}}\n", .{});
        } else if (tagged(n, "match") and p.len == 4) {
            const value = try c.expr(&p[1], null);
            const inner = payload(value.typ) orelse return c.fail(p[1], "match requires a result", .{});
            try c.emit("switch ({s}) {{\n", .{value.code});
            const ok = try c.arm(p[2], "ok", inner);
            const failure = try c.arm(p[3], "err", "RuyiError");
            try c.emit("}}\n", .{});
            return ok and failure;
        } else return c.fail(n, "invalid statement or operand count", .{});
        return false;
    }

    fn function(c: *Compiler, n: Node) !void {
        const p = n.children;
        if (!tagged(n, "fn") or p.len < 4) return c.fail(n, "expected function declaration", .{});
        const s = try c.identifier(p[1]);
        if (c.functions.contains(s)) return c.fail(p[1], "duplicate function '{s}'", .{s});
        if (p[2].atom != null) return c.fail(p[2], "expected parameter list", .{});
        c.locals.clearRetainingCapacity();
        try c.emit("pub fn r_{s}(", .{s});
        for (p[2].children, 0..) |param, i| {
            if (param.atom != null or param.children.len != 2) return c.fail(param, "expected (name type) parameter", .{});
            const t = try c.parseType(param.children[1]);
            const arg = try c.bind(param.children[0], t, false);
            try c.emit("{s}v_{s}: {s}", .{ if (i > 0) ", " else "", arg, t });
        }
        c.result = try c.parseType(p[3]);
        c.reads = false;
        const has_effects = p.len > 4 and tagged(p[4], "effects");
        if (has_effects) {
            for (p[4].children[1..]) |effect| {
                if (!same(effect.atom orelse "", "file.read")) return c.fail(effect, "unknown effect", .{});
                if (c.reads) return c.fail(effect, "duplicate file.read effect", .{});
                c.reads = true;
            }
        }
        const params = try c.a.dupe(Binding, c.locals.items);
        try c.functions.put(c.a, s, .{ .params = params, .result = c.result, .reads = c.reads });
        try c.emit(") {s} {{\n", .{c.result});
        for (params) |param| try c.emit("_ = &v_{s};\n", .{param.name});
        const body_start: usize = if (has_effects) 5 else 4;
        if (!try c.statements(p[body_start..])) return c.fail(n, "function '{s}' must guarantee return", .{s});
        try c.emit("}}\n", .{});
    }

    fn module(c: *Compiler, n: Node, entry: ?Text) !void {
        // Semantic validation is the only compiler entry point. Bytecode lowering
        // owns executable generation and the old source-emission mode is closed.
        if (c.annotation_allocator == null) return c.fail(n, "source emission is unavailable", .{});
        if (!tagged(n, "module") or n.children.len < 2) return c.fail(n, "expected (module name ...)", .{});
        _ = try c.identifier(n.children[1]);
        for (n.children[2..]) |f| try c.function(f);
        if (entry) |s| {
            const sig = c.functions.get(s) orelse return c.fail(n, "unknown entry '{s}'", .{s});
            if (sig.params.len != 0 or !same(sig.result, "i32")) return c.fail(n, "entry must have signature () i32", .{});
            try c.emit("pub export fn main() c_int {{ return r_{s}(); }}\n", .{s});
        }
    }
};

/// Validate a source module and annotate its expression nodes in the caller's tree.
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

/// Annotate expression nodes in the caller's tree. Canonical type names live in a.
pub fn validateTree(a: Allocator, root: Node, diag: *Text) !void {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var detail: Text = "";
    diag.* = "";
    var c: Compiler = .{ .a = arena.allocator(), .diag = &detail, .annotation_allocator = a };
    c.module(root, null) catch |err| {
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
