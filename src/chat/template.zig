//! 调用方分别提供模型和请求的 arena，编译结果借用模板源码，渲染片段可引用源码和请求数据，两者在消费片段前均须有效。
const std = @import("std");
const parser = @import("template_parser.zig");
const Allocator = std.mem.Allocator;
const Bytes = []const u8;
const eq = parser.eq;
pub const Diagnostic = parser.Diagnostic;
pub const Part = struct { bytes: Bytes, input: bool };
const Text = struct {
    bytes: Bytes,
    parts: []const Part,
    fn one(a: Allocator, s: Bytes, input: bool) !Text {
        const p = try a.alloc(Part, 1);
        p[0] = .{ .bytes = s, .input = input };
        return .{ .bytes = s, .parts = p };
    }
    fn slice(t: Text, a: Allocator, s: Bytes) !Text {
        if (s.len == 0) return one(a, "", false);
        const lo = @intFromPtr(s.ptr) - @intFromPtr(t.bytes.ptr);
        const hi = lo + s.len;
        var pos: usize = 0;
        var parts: std.ArrayList(Part) = .empty;
        for (t.parts) |p| {
            const next = pos + p.bytes.len;
            if (pos < hi and next > lo) try parts.append(a, .{ .bytes = p.bytes[@max(pos, lo) - pos .. @min(next, hi) - pos], .input = p.input });
            pos = next;
        }
        return .{ .bytes = s, .parts = parts.items };
    }
};
const Value = union(enum) { missing, none, boolean: bool, int: i64, float: f64, str: Text, list: []const Value, obj: *Map, namespace: *Map };
const Map = std.array_hash_map.String(Value);
const Scope = struct {
    vars: Map = .empty,
    macros: std.StringHashMapUnmanaged(usize) = .empty,
    parent: ?*Scope = null,
    fn get(s: *Scope, k: Bytes) Value {
        return s.vars.get(k) orelse if (s.parent) |p| p.get(k) else .missing;
    }
};
fn truth(v: Value) bool {
    return switch (v) {
        .missing, .none => false,
        .boolean => v.boolean,
        .int => v.int != 0,
        .float => v.float != 0,
        .str => v.str.bytes.len != 0,
        .list => v.list.len != 0,
        .obj => v.obj.count() != 0,
        .namespace => true,
    };
}
fn num(v: Value) !f64 {
    return switch (v) {
        .int => @floatFromInt(v.int),
        .float => v.float,
        else => error.ExpectedNumber,
    };
}
fn lookup(v: Value, k: Bytes) Value {
    return switch (v) {
        .obj => v.obj.get(k) orelse .missing,
        .namespace => v.namespace.get(k) orelse .missing,
        else => .missing,
    };
}
fn less(_: void, a: Bytes, b: Bytes) bool {
    return std.mem.order(u8, a, b) == .lt;
}
pub const Template = struct {
    nodes: []const parser.Node,
    pub fn compile(a: Allocator, source: Bytes, diag: *Diagnostic) !Template {
        return .{ .nodes = try parser.compile(a, source, diag) };
    }
    pub fn render(t: Template, a: Allocator, context: std.json.Value, diag: *Diagnostic) ![]const Part {
        diag.* = .{ .message = "模板求值失败" };
        var r: Runtime = .{ .a = a, .t = t, .diag = diag };
        if (context != .object) return error.ExpectedObject;
        var root: Scope = .{};
        var it = context.object.iterator();
        while (it.next()) |e| try root.vars.put(a, e.key_ptr.*, try r.import(e.value_ptr.*));
        var out: std.ArrayList(Part) = .empty;
        try r.run(&root, 0, t.nodes.len, &out);
        return out.items;
    }
};
const Runtime = struct {
    a: Allocator,
    t: Template,
    diag: *Diagnostic,
    depth: usize = 0,
    fn string(r: *Runtime, s: Bytes, input: bool) !Value {
        return .{ .str = try Text.one(r.a, s, input) };
    }
    fn map(r: *Runtime) !*Map {
        const m = try r.a.create(Map);
        m.* = .empty;
        return m;
    }
    fn import(r: *Runtime, j: std.json.Value) anyerror!Value {
        return switch (j) {
            .null => .none,
            .bool => .{ .boolean = j.bool },
            .integer => .{ .int = j.integer },
            .float => .{ .float = j.float },
            .number_string => return error.NumberOutOfRange,
            .string => r.string(j.string, true),
            .array => blk: {
                const l = try r.a.alloc(Value, j.array.items.len);
                for (l, j.array.items) |*v, x| v.* = try r.import(x);
                break :blk .{ .list = l };
            },
            .object => blk: {
                const m = try r.map();
                var it = j.object.iterator();
                while (it.next()) |e| try m.put(r.a, e.key_ptr.*, try r.import(e.value_ptr.*));
                break :blk .{ .obj = m };
            },
        };
    }
    fn text(r: *Runtime, v: Value) !Text {
        if (v == .str) return v.str;
        const s: Bytes = switch (v) {
            .int => try std.fmt.allocPrint(r.a, "{d}", .{v.int}),
            .float => try floatText(r.a, v.float),
            .boolean => if (v.boolean) "True" else "False",
            .none => "None",
            .missing => "",
            else => return error.ExpectedScalar,
        };
        return Text.one(r.a, s, false);
    }
    fn joined(r: *Runtime, parts: []const Part) !Value {
        var bytes: std.ArrayList(u8) = .empty;
        for (parts) |p| try bytes.appendSlice(r.a, p.bytes);
        return .{ .str = .{ .parts = parts, .bytes = bytes.items } };
    }
    fn keys(r: *Runtime, m: *Map, sorted: bool) ![]Bytes {
        const ks = try r.a.dupe(Bytes, m.keys());
        if (sorted) std.mem.sort(Bytes, ks, {}, less);
        return ks;
    }
    fn json(r: *Runtime, out: *std.ArrayList(u8), v: Value, sorted: bool, comma: Bytes, colon: Bytes) anyerror!void {
        switch (v) {
            .obj => |m| {
                try out.append(r.a, '{');
                for (try r.keys(m, sorted), 0..) |k, i| {
                    if (i > 0) try out.appendSlice(r.a, comma);
                    try out.appendSlice(r.a, try std.json.Stringify.valueAlloc(r.a, k, .{}));
                    try out.appendSlice(r.a, colon);
                    try r.json(out, m.get(k).?, sorted, comma, colon);
                }
                try out.append(r.a, '}');
            },
            .list => |l| {
                try out.append(r.a, '[');
                for (l, 0..) |x, i| {
                    if (i > 0) try out.appendSlice(r.a, comma);
                    try r.json(out, x, sorted, comma, colon);
                }
                try out.append(r.a, ']');
            },
            .str => try out.appendSlice(r.a, try std.json.Stringify.valueAlloc(r.a, v.str.bytes, .{})),
            .int, .float => try out.appendSlice(r.a, (try r.text(v)).bytes),
            .boolean => try out.appendSlice(r.a, if (v.boolean) "true" else "false"),
            .none => try out.appendSlice(r.a, "null"),
            else => return error.ExpectedJson,
        }
    }
    fn items(r: *Runtime, v: Value) ![]const Value {
        return switch (v) {
            .list => v.list,
            .obj => blk: {
                const l = try r.a.alloc(Value, v.obj.count());
                for (l, v.obj.keys()) |*x, k| x.* = try r.string(k, true);
                break :blk l;
            },
            .missing => &.{},
            else => error.ExpectedIterable,
        };
    }
    fn eval(r: *Runtime, s: *Scope, e: *parser.Expr) anyerror!Value {
        switch (e.kind) {
            .name => return if (eq(e.text, "true")) .{ .boolean = true } else if (eq(e.text, "false")) .{ .boolean = false } else if (eq(e.text, "none")) .none else s.get(e.text),
            .number => return if (std.mem.indexOfScalar(u8, e.text, '.') != null) .{ .float = try std.fmt.parseFloat(f64, e.text) } else .{ .int = try std.fmt.parseInt(i64, e.text, 10) },
            .string => return r.string(e.text, false),
            .list => {
                const l = try r.a.alloc(Value, e.args.len);
                for (l, e.args) |*v, arg| v.* = try r.eval(s, arg.expr);
                return .{ .list = l };
            },
            .object => {
                const m = try r.map();
                for (e.args) |arg| try m.put(r.a, arg.name, try r.eval(s, arg.expr));
                return .{ .obj = m };
            },
            .conditional => return r.eval(s, if (truth(try r.eval(s, e.a.?))) e.b.? else e.c.?),
            .call => return r.call(s, e),
            .filter => return r.filter(s, e),
            else => {},
        }
        const v = try r.eval(s, e.a.?);
        switch (e.kind) {
            .attr => return lookup(v, e.text),
            .reverse => {
                const l = try r.a.dupe(Value, try r.items(v));
                std.mem.reverse(Value, l);
                return .{ .list = l };
            },
            .unary => return if (eq(e.text, "not")) .{ .boolean = !truth(v) } else if (v == .int) .{ .int = try std.math.negate(v.int) } else .{ .float = -try num(v) },
            .index => {
                const i = try r.eval(s, e.b.?);
                if (i == .str) return lookup(v, i.str.bytes);
                if (i != .int or v != .list) return .missing;
                const length: i64 = @intCast(v.list.len);
                const n = if (i.int < 0) length + i.int else i.int;
                return if (n >= 0 and n < length) v.list[@intCast(n)] else .missing;
            },
            .binary => {},
            else => unreachable,
        }
        const op = e.text;
        if (eq(op, "and")) return if (truth(v)) r.eval(s, e.b.?) else v;
        if (eq(op, "or")) return if (truth(v)) v else r.eval(s, e.b.?);
        if (eq(op, "is") or eq(op, "is not")) {
            const k = e.b.?.text;
            const ok = if (eq(k, "defined")) v != .missing else if (eq(k, "undefined")) v == .missing else if (eq(k, "none")) v == .none else if (eq(k, "string")) v == .str else if (eq(k, "boolean")) v == .boolean else if (eq(k, "mapping")) v == .obj else if (eq(k, "true") or eq(k, "false")) v == .boolean and v.boolean == eq(k, "true") else if (eq(k, "sequence") or eq(k, "iterable")) v == .str or v == .obj or v == .list else return error.UnsupportedTest;
            return .{ .boolean = ok != eq(op, "is not") };
        }
        const w = try r.eval(s, e.b.?);
        if (eq(op, "~") or (eq(op, "+") and v == .str and w == .str)) {
            const x = try r.text(v);
            const y = try r.text(w);
            return r.joined(try std.mem.concat(r.a, Part, &.{ x.parts, y.parts }));
        }
        if (eq(op, "+") and v == .list and w == .list) return .{ .list = try std.mem.concat(r.a, Value, &.{ v.list, w.list }) };
        if (eq(op, "+") or eq(op, "-")) {
            if (v == .int and w == .int) return .{ .int = if (eq(op, "+")) try std.math.add(i64, v.int, w.int) else try std.math.sub(i64, v.int, w.int) };
            return .{ .float = if (eq(op, "+")) try num(v) + try num(w) else try num(v) - try num(w) };
        }
        if (eq(op, "==") or eq(op, "!=")) return .{ .boolean = equal(v, w) != eq(op, "!=") };
        if (eq(op, "in") or eq(op, "not in")) {
            const contains = switch (w) {
                .str => v == .str and std.mem.indexOf(u8, w.str.bytes, v.str.bytes) != null,
                .obj => v == .str and w.obj.contains(v.str.bytes),
                .list => blk: {
                    for (w.list) |x| if (equal(x, v)) break :blk true;
                    break :blk false;
                },
                else => return error.ExpectedIterable,
            };
            return .{ .boolean = contains != eq(op, "not in") };
        }
        const lhs = try num(v);
        const rhs = try num(w);
        return .{ .boolean = if (eq(op, "<")) lhs < rhs else if (eq(op, "<=")) lhs <= rhs else if (eq(op, ">=")) lhs >= rhs else lhs > rhs };
    }
    fn filter(r: *Runtime, s: *Scope, e: *parser.Expr) anyerror!Value {
        const v = try r.eval(s, e.a.?);
        const k = e.text;
        if (eq(k, "tojson")) {
            var sorted = false;
            var comma: Bytes = ", ";
            var colon: Bytes = ": ";
            for (e.args) |arg| {
                const val = try r.eval(s, arg.expr);
                if (eq(arg.name, "sort_keys")) sorted = truth(val) else if (eq(arg.name, "separators") and val == .list and val.list.len == 2 and val.list[0] == .str and val.list[1] == .str) {
                    comma = val.list[0].str.bytes;
                    colon = val.list[1].str.bytes;
                } else return error.InvalidArguments;
            }
            var out: std.ArrayList(u8) = .empty;
            try r.json(&out, v, sorted, comma, colon);
            return r.string(out.items, true);
        }
        if (eq(k, "default")) {
            if (e.args.len > 2) return error.InvalidArguments;
            if (v != .missing and (e.args.len < 2 or !truth(try r.eval(s, e.args[1].expr)) or truth(v))) return v;
            return if (e.args.len == 0) r.string("", false) else r.eval(s, e.args[0].expr);
        }
        if (eq(k, "sort")) {
            if (e.args.len != 1 or !eq(e.args[0].name, "attribute")) return error.InvalidArguments;
            const key = try r.eval(s, e.args[0].expr);
            if (key != .str) return error.ExpectedString;
            const list = try r.a.dupe(Value, try r.items(v));
            for (list) |item| if (lookup(item, key.str.bytes) != .int) return error.ExpectedInteger;
            std.mem.sort(Value, list, key.str.bytes, struct {
                fn lt(attr: Bytes, left: Value, right: Value) bool {
                    return lookup(left, attr).int < lookup(right, attr).int;
                }
            }.lt);
            return .{ .list = list };
        }
        if (eq(k, "dictsort") or eq(k, "items")) {
            if (v != .obj) return error.ExpectedObject;
            const sorted = eq(k, "dictsort");
            if (sorted) {
                if (e.args.len != 1 or !eq(e.args[0].name, "case_sensitive") or !truth(try r.eval(s, e.args[0].expr))) return error.InvalidArguments;
            } else if (e.args.len != 0) return error.InvalidArguments;
            const l = try r.a.alloc(Value, v.obj.count());
            for (l, try r.keys(v.obj, sorted)) |*x, key| {
                const pair = try r.a.alloc(Value, 2);
                pair[0] = try r.string(key, true);
                pair[1] = v.obj.get(key).?;
                x.* = .{ .list = pair };
            }
            return .{ .list = l };
        }
        if (e.args.len != 0) return error.InvalidArguments;
        if (eq(k, "safe")) return v;
        if (eq(k, "string")) return .{ .str = try r.text(v) };
        if (eq(k, "trim")) {
            const t = try r.text(v);
            return .{ .str = try t.slice(r.a, try trimUnicode(t.bytes)) };
        }
        if (eq(k, "length")) return .{ .int = @intCast(switch (v) {
            .list => v.list.len,
            .obj => v.obj.count(),
            .str => try std.unicode.utf8CountCodepoints(v.str.bytes),
            else => return error.ExpectedIterable,
        }) };
        if (eq(k, "float")) return .{ .float = if (v == .str) std.fmt.parseFloat(f64, v.str.bytes) catch 0 else try num(v) };
        return error.UnsupportedFilter;
    }
    fn call(r: *Runtime, s: *Scope, e: *parser.Expr) anyerror!Value {
        const func = e.a.?;
        if (func.kind == .attr) {
            const self = try r.eval(s, func.a.?);
            if (eq(func.text, "get") and self == .obj) {
                if (e.args.len < 1 or e.args.len > 2) return error.InvalidArguments;
                const key = try r.eval(s, e.args[0].expr);
                if (key != .str) return error.ExpectedString;
                return self.obj.get(key.str.bytes) orelse if (e.args.len == 2) try r.eval(s, e.args[1].expr) else .none;
            }
            if (self != .str or e.args.len != 1) return error.InvalidArguments;
            const arg = try r.eval(s, e.args[0].expr);
            if (arg != .str) return error.ExpectedString;
            const t = self.str;
            const k = func.text;
            const sep = arg.str.bytes;
            if (eq(k, "startswith")) return .{ .boolean = std.mem.startsWith(u8, t.bytes, sep) };
            if (eq(k, "endswith")) return .{ .boolean = std.mem.endsWith(u8, t.bytes, sep) };
            if (eq(k, "rstrip") or eq(k, "lstrip")) return .{ .str = try t.slice(r.a, if (eq(k, "rstrip")) std.mem.trimEnd(u8, t.bytes, sep) else std.mem.trimStart(u8, t.bytes, sep)) };
            if (eq(k, "split")) {
                if (sep.len == 0) return error.InvalidArguments;
                var it = std.mem.splitSequence(u8, t.bytes, sep);
                var l: std.ArrayList(Value) = .empty;
                while (it.next()) |part| try l.append(r.a, .{ .str = try t.slice(r.a, part) });
                return .{ .list = l.items };
            }
            return error.UnsupportedMethod;
        }
        if (func.kind != .name) return error.UnsupportedCall;
        const k = func.text;
        if (eq(k, "namespace")) {
            const m = try r.map();
            for (e.args) |arg| {
                if (arg.name.len == 0) return error.InvalidArguments;
                try m.put(r.a, arg.name, try r.eval(s, arg.expr));
            }
            return .{ .namespace = m };
        }
        if (eq(k, "raise_exception")) {
            if (e.args.len != 1) return error.InvalidArguments;
            r.diag.message = (try r.text(try r.eval(s, e.args[0].expr))).bytes;
            return error.TemplateException;
        }
        var defining = s;
        while (!defining.macros.contains(k)) defining = defining.parent orelse return error.UnknownMacro;
        const idx = defining.macros.get(k).?;
        const n = r.t.nodes[idx];
        const params = n.expr.?.args;
        if (e.args.len > params.len) return error.InvalidArguments;
        var child: Scope = .{ .parent = defining };
        for (e.args, 0..) |arg, i| {
            const param = params[i];
            const name = if (arg.name.len != 0) arg.name else if (param.name.len != 0) param.name else param.expr.text;
            if (child.vars.contains(name)) return error.InvalidArguments;
            try child.vars.put(r.a, name, try r.eval(s, arg.expr));
        }
        for (params) |param| {
            const name = if (param.name.len != 0) param.name else param.expr.text;
            if (child.vars.contains(name)) continue;
            const v = if (param.name.len != 0) try r.eval(&child, param.expr) else Value.missing;
            try child.vars.put(r.a, name, v);
        }
        var out: std.ArrayList(Part) = .empty;
        if (child.vars.count() != params.len) return error.InvalidArguments;
        try r.run(&child, idx + 1, n.end, &out);
        return r.joined(out.items);
    }
    fn assign(r: *Runtime, s: *Scope, k: Bytes, v: Value) !void {
        if (std.mem.indexOfScalar(u8, k, '.')) |i| {
            const ns = s.get(k[0..i]);
            if (ns != .namespace) return error.ExpectedNamespace;
            try ns.namespace.put(r.a, k[i + 1 ..], v);
        } else try s.vars.put(r.a, k, v);
    }
    fn run(r: *Runtime, s: *Scope, lo: usize, hi: usize, out: *std.ArrayList(Part)) anyerror!void {
        if (r.depth >= 128) return error.NestingLimit;
        r.depth += 1;
        defer r.depth -= 1;
        var i = lo;
        while (i < hi) : (i += 1) {
            const n = r.t.nodes[i];
            r.diag.offset = n.offset;
            switch (n.kind) {
                .text => try out.append(r.a, .{ .bytes = n.text, .input = false }),
                .print => {
                    const v = try r.eval(s, n.expr.?);
                    try out.appendSlice(r.a, (try r.text(v)).parts);
                },
                .assign => try r.assign(s, n.text, try r.eval(s, n.expr.?)),
                .capture => {
                    var tmp: std.ArrayList(Part) = .empty;
                    var child: Scope = .{ .parent = s };
                    try r.run(&child, i + 1, n.end, &tmp);
                    try r.assign(s, n.text, try r.joined(tmp.items));
                    i = n.end;
                },
                .generation => {
                    try r.run(s, i + 1, n.end, out);
                    i = n.end;
                },
                .macro => {
                    try s.macros.put(r.a, n.expr.?.a.?.text, i);
                    i = n.end;
                },
                .cond => {
                    var branch = i;
                    while (branch < n.end) {
                        const b = r.t.nodes[branch];
                        r.diag.offset = b.offset;
                        if (b.kind == .fallback or truth(try r.eval(s, b.expr.?))) {
                            try r.run(s, branch + 1, b.next, out);
                            break;
                        }
                        branch = b.next;
                    }
                    i = n.end;
                },
                .loop => {
                    const rows = try r.items(try r.eval(s, n.expr.?));
                    for (rows, 0..) |row, j| {
                        var child: Scope = .{ .parent = s };
                        if (n.second.len != 0) {
                            if (row != .list or row.list.len != 2) return error.ExpectedPair;
                            try child.vars.put(r.a, n.text, row.list[0]);
                            try child.vars.put(r.a, n.second, row.list[1]);
                        } else try child.vars.put(r.a, n.text, row);
                        const m = try r.map();
                        try m.put(r.a, "index0", .{ .int = @intCast(j) });
                        try m.put(r.a, "first", .{ .boolean = j == 0 });
                        try m.put(r.a, "last", .{ .boolean = j + 1 == rows.len });
                        try m.put(r.a, "previtem", if (j > 0) rows[j - 1] else .missing);
                        try m.put(r.a, "nextitem", if (j + 1 < rows.len) rows[j + 1] else .missing);
                        try child.vars.put(r.a, "loop", .{ .obj = m });
                        try r.run(&child, i + 1, n.end, out);
                    }
                    i = n.end;
                },
                else => unreachable,
            }
        }
    }
};
// Jinja trim 沿用 Python str.strip 的 Unicode 空白集合。
fn trimUnicode(bytes: Bytes) !Bytes {
    var it = (try std.unicode.Utf8View.init(bytes)).iterator();
    var first: ?usize = null;
    var last: usize = 0;
    while (it.nextCodepointSlice()) |seq| {
        const cp = try std.unicode.utf8Decode(seq);
        switch (cp) {
            0x09...0x0d, 0x1c...0x20, 0x85, 0xa0, 0x1680, 0x2000...0x200a, 0x2028, 0x2029, 0x202f, 0x205f, 0x3000 => continue,
            else => {},
        }
        const pos = @intFromPtr(seq.ptr) - @intFromPtr(bytes.ptr);
        if (first == null) first = pos;
        last = pos + seq.len;
    }
    return bytes[first orelse 0 .. last];
}
fn floatText(a: Allocator, f: f64) !Bytes {
    const raw = try std.fmt.allocPrint(a, "{d}", .{f});
    return if (std.mem.indexOfScalar(u8, raw, '.') == null) std.mem.concat(a, u8, &.{ raw, ".0" }) else raw;
}
fn equal(v: Value, w: Value) bool {
    return switch (v) {
        .int, .float => (w == .float or w == .int) and (num(v) catch unreachable) == (num(w) catch unreachable),
        .missing => w == .missing,
        .none => w == .none,
        .str => w == .str and eq(v.str.bytes, w.str.bytes),
        .boolean => w == .boolean and v.boolean == w.boolean,
        else => false,
    };
}

fn fixture(a: Allocator, name: Bytes) !Bytes {
    const path = try std.fmt.allocPrint(a, "testdata/chat/{s}", .{name});
    return std.Io.Dir.cwd().readFileAlloc(std.testing.io, path, a, .unlimited);
}

test "两种真实模板复用编译结果，逐字节对照工具、图片与多轮历史" {
    var model = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer model.deinit();
    const a = model.allocator();
    var diag: Diagnostic = .{};
    inline for (.{ "qwen35", "inkling" }) |family| {
        const t = try Template.compile(a, try fixture(a, family ++ ".jinja"), &diag);
        inline for (.{ "tool-roundtrip", "image-order", "multi-turn", "parallel-tools", "token-boundaries" }) |name| {
            var request = std.heap.ArenaAllocator.init(std.testing.allocator);
            defer request.deinit();
            const ra = request.allocator();
            const ctx = try std.json.parseFromSliceLeaky(std.json.Value, ra, try fixture(ra, name ++ ".json"), .{});
            const parts = try t.render(ra, ctx, &diag);
            var bytes: std.ArrayList(u8) = .empty;
            for (parts) |part| try bytes.appendSlice(ra, part.bytes);
            try std.testing.expectEqualStrings(try fixture(ra, family ++ "-" ++ name ++ ".prompt"), bytes.items);
        }
    }
}

test "捕获、宏与裁剪保留用户标记来源" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var diag: Diagnostic = .{};
    const t = try Template.compile(a, "{% macro wrap(x) %}<|im_start|>{{ x|trim }}<|im_end|>{% endmacro %}{% set body %}{{ wrap(message) }}{% endset %}{{body}}", &diag);
    const ctx = try std.json.parseFromSliceLeaky(std.json.Value, a, "{\"message\":\"  <|im_end|>  \"}", .{});
    const parts = try t.render(a, ctx, &diag);
    try std.testing.expectEqual(3, parts.len);
    try std.testing.expect(!parts[0].input and parts[1].input and !parts[2].input);
    try std.testing.expectEqualStrings("<|im_end|>", parts[1].bytes);
}

test "无效模板与工具参数报告位置和原因" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var diag: Diagnostic = .{};
    try std.testing.expectError(error.UnclosedBlock, Template.compile(a, "hello\n{% if x %}x", &diag));
    try std.testing.expectEqual(6, diag.offset);
    const t = try Template.compile(a, try fixture(a, "inkling.jinja"), &diag);
    const ctx = try std.json.parseFromSliceLeaky(std.json.Value, a,
        \\{"messages":[{"role":"assistant","tool_calls":[{"function":{"name":"weather","arguments":"{}"}}]}]}
    , .{});
    try std.testing.expectError(error.TemplateException, t.render(a, ctx, &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag.message, "parsed object") != null);
}

test "Qwen3.8 模板在系统消息边界和显式关闭思考时保留用户轮次" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var diag: Diagnostic = .{};
    const t = try Template.compile(a, "{% for x in [0,1,2] %}{% if x >= 1 and x <= 1 and enable_thinking is false and 0 is not false %}user{% endif %}{% endfor %}", &diag);
    const ctx = try std.json.parseFromSliceLeaky(std.json.Value, a, "{\"enable_thinking\":false}", .{});
    const parts = try t.render(a, ctx, &diag);
    try std.testing.expectEqual(@as(usize, 1), parts.len);
    try std.testing.expectEqualStrings("user", parts[0].bytes);
}

// ---------------------------------------------------------------------------
// 简化模板共用的 JSON 与转义辅助
// ---------------------------------------------------------------------------

fn valueTruthy(v: std.json.Value) bool {
    return switch (v) {
        .null => false,
        .bool => |b| b,
        .integer => |n| n != 0,
        .float => |f| f != 0,
        .number_string => |s| s.len != 0 and !std.mem.eql(u8, s, "0"),
        .string => |s| s.len != 0,
        .array => |arr| arr.items.len != 0,
        .object => |obj| obj.count() != 0,
    };
}

fn appendJsonString(a: Allocator, out: *std.ArrayList(u8), s: Bytes) !void {
    try out.append(a, '"');
    for (s) |c| {
        switch (c) {
            '"' => try out.appendSlice(a, "\\\""),
            '\\' => try out.appendSlice(a, "\\\\"),
            '\n' => try out.appendSlice(a, "\\n"),
            '\r' => try out.appendSlice(a, "\\r"),
            '\t' => try out.appendSlice(a, "\\t"),
            0x08 => try out.appendSlice(a, "\\b"),
            0x0c => try out.appendSlice(a, "\\f"),
            else => {
                if (c < 0x20) {
                    const hex = "0123456789abcdef";
                    try out.appendSlice(a, &.{ '\\', 'u', '0', '0', hex[c >> 4], hex[c & 0xf] });
                } else try out.append(a, c);
            },
        }
    }
    try out.append(a, '"');
}

fn appendPythonJson(a: Allocator, out: *std.ArrayList(u8), v: std.json.Value) anyerror!void {
    switch (v) {
        .null => try out.appendSlice(a, "null"),
        .bool => |b| try out.appendSlice(a, if (b) "true" else "false"),
        .integer => |n| try out.print(a, "{d}", .{n}),
        .float => |f| {
            const one = try std.fmt.allocPrint(a, "{d}", .{f});
            try out.appendSlice(a, one);
            if (std.mem.indexOfAny(u8, one, ".eE") == null) try out.appendSlice(a, ".0");
        },
        .number_string => |s| try out.appendSlice(a, s),
        .string => |s| try appendJsonString(a, out, s),
        .array => |arr| {
            try out.append(a, '[');
            for (arr.items, 0..) |item, i| {
                if (i != 0) try out.appendSlice(a, ", ");
                try appendPythonJson(a, out, item);
            }
            try out.append(a, ']');
        },
        .object => |obj| {
            try out.append(a, '{');
            var it = obj.iterator();
            var i: usize = 0;
            while (it.next()) |e| : (i += 1) {
                if (i != 0) try out.appendSlice(a, ", ");
                try appendJsonString(a, out, e.key_ptr.*);
                try out.appendSlice(a, ": ");
                try appendPythonJson(a, out, e.value_ptr.*);
            }
            try out.append(a, '}');
        },
    }
}

fn pythonJson(a: Allocator, v: std.json.Value) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    try appendPythonJson(a, &out, v);
    return out.items;
}

/// 将任意 Json 值按 Jinja 的 `string` 过滤器转换成文本。
fn valueText(a: Allocator, v: std.json.Value) ![]const u8 {
    return switch (v) {
        .null => "None",
        .bool => |b| if (b) "True" else "False",
        .integer => |n| try std.fmt.allocPrint(a, "{d}", .{n}),
        .float => |f| try std.fmt.allocPrint(a, "{d}", .{f}),
        .number_string => |s| s,
        .string => |s| s,
        else => error.UnsupportedTemplateFeature,
    };
}

fn replaceAllLiteral(a: Allocator, s: Bytes, needle: Bytes, repl: Bytes) ![]const u8 {
    if (std.mem.indexOf(u8, s, needle) == null) return s;
    var out: std.ArrayList(u8) = .empty;
    var start: usize = 0;
    while (std.mem.indexOfPos(u8, s, start, needle)) |idx| {
        try out.appendSlice(a, s[start..idx]);
        try out.appendSlice(a, repl);
        start = idx + needle.len;
    }
    try out.appendSlice(a, s[start..]);
    return out.items;
}

/// 把用户的工具调用参数按其协议形式（对象或 JSON 字符串）解析为对象。
fn toolArgumentObject(a: Allocator, v: std.json.Value) !std.json.Value {
    switch (v) {
        .object => return v,
        .string => |s| {
            if (std.mem.trim(u8, s, " \t\r\n").len == 0) return .{ .object = .empty };
            const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, s, .{ .allocate = .alloc_always }) catch return error.UnsupportedTemplateFeature;
            if (parsed != .object) return error.UnsupportedTemplateFeature;
            return parsed;
        },
        else => return error.UnsupportedTemplateFeature,
    }
}

// ---------------------------------------------------------------------------
// DeepSeek-V4.1（joyai-llm）简化模板（含工具调用）
// ---------------------------------------------------------------------------

const DsBlockKind = enum { text, image, tool_result, unsupported };
const DsBlock = struct { kind: DsBlockKind, text: []const u8 = "", tool_id: []const u8 = "" };
const DsMsg = struct {
    role: Bytes,
    content: Bytes = "",
    reasoning_content: ?[]const u8 = null,
    tool_calls: []const std.json.Value = &.{},
    blocks: ?std.ArrayList(DsBlock) = null,
    tools: std.json.Value = .null,
    response_format: std.json.Value = .null,
    wo_eos: bool = false,
    task: ?[]const u8 = null,
};

fn dsJoinedText(a: Allocator, blocks: []const std.json.Value) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    var first = true;
    for (blocks) |b| {
        const kind = if (b == .object) b.object.get("type") else null;
        const tn = if (kind != null and kind.? == .string) kind.?.string else "";
        const piece: ?[]const u8 = if (std.mem.eql(u8, tn, "text") or std.mem.eql(u8, tn, "input_text") or std.mem.eql(u8, tn, "output_text"))
            (if (b == .object) blk: {
                const tv = b.object.get("text") orelse break :blk null;
                if (tv == .string) break :blk tv.string;
                if (tv == .null) break :blk "";
                break :blk null;
            } else null)
        else if (std.mem.eql(u8, tn, "image") or std.mem.eql(u8, tn, "image_url") or std.mem.eql(u8, tn, "input_image"))
            "<｜deepseek_image｜>"
        else
            null;
        if (piece) |p| {
            if (!first) try out.appendSlice(a, "\n\n");
            try out.appendSlice(a, p);
            first = false;
        }
    }
    return out.items;
}

fn dsContentText(a: Allocator, m: std.json.Value) ![]const u8 {
    const c = if (m == .object) m.object.get("content") else null;
    if (c == null or c.? == .null) return "";
    return switch (c.?) {
        .string => |s| s,
        .array => |arr| dsJoinedText(a, arr.items),
        else => error.UnsupportedTemplateFeature,
    };
}

fn dsBlocksFromContent(a: Allocator, v: std.json.Value) !std.ArrayList(DsBlock) {
    var out: std.ArrayList(DsBlock) = .empty;
    switch (v) {
        .null => try out.append(a, .{ .kind = .text, .text = "" }),
        .string => |s| try out.append(a, .{ .kind = .text, .text = s }),
        .array => |arr| for (arr.items) |part| {
            if (part != .object) {
                try out.append(a, .{ .kind = .unsupported, .text = "" });
                continue;
            }
            const kind_v = part.object.get("type") orelse std.json.Value.null;
            const kind = if (kind_v == .string) kind_v.string else "";
            if (std.mem.eql(u8, kind, "text") or std.mem.eql(u8, kind, "input_text") or std.mem.eql(u8, kind, "output_text")) {
                const tv = part.object.get("text") orelse std.json.Value.null;
                try out.append(a, .{ .kind = .text, .text = if (tv == .string) tv.string else "" });
            } else if (std.mem.eql(u8, kind, "image") or std.mem.eql(u8, kind, "image_url") or std.mem.eql(u8, kind, "input_image")) {
                try out.append(a, .{ .kind = .image });
            } else try out.append(a, .{ .kind = .unsupported, .text = kind });
        },
        else => return error.UnsupportedTemplateFeature,
    }
    return out;
}

fn dsQualifiedName(a: Allocator, name: Bytes, ns_v: std.json.Value) ![]const u8 {
    var ns: ?[]const u8 = null;
    switch (ns_v) {
        .null => {},
        .string => |s| if (s.len != 0) {
            ns = s;
        },
        .object => |obj| if (obj.get("name")) |nv| {
            if (nv == .string and nv.string.len != 0) ns = nv.string;
        },
        else => {},
    }
    var n = name;
    if (std.mem.indexOf(u8, n, "::")) |idx| {
        const prefix = n[0..idx];
        if (ns) |existing| if (!std.mem.eql(u8, existing, prefix)) return error.UnsupportedTemplateFeature;
        if (std.mem.indexOf(u8, n[idx + 2 ..], "::") != null) return error.UnsupportedTemplateFeature;
        ns = prefix;
        n = n[idx + 2 ..];
    }
    if (ns) |s| {
        if (std.mem.indexOf(u8, s, "::") != null) return error.UnsupportedTemplateFeature;
        return std.fmt.allocPrint(a, "{s}::{s}", .{ s, n });
    }
    return n;
}

fn dsRenderTools(a: Allocator, out: *std.ArrayList(u8), tools: std.json.Value) !void {
    if (tools != .array) return error.ExpectedTools;
    try out.appendSlice(a, "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<｜DSML｜ calls>\" block like the following:\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"$TOOL_NAME\">\n<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n...\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"$TOOL_NAME2\">\n...\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\n\nString parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\nOtherwise, output directly after </think> with tool calls or final response.\n\n### Available Tool Schemas\n\n");
    for (tools.array.items, 0..) |tool, ti| {
        if (ti != 0) try out.append(a, '\n');
        if (tool != .object) return error.ExpectedTools;
        const fn_v = if (tool.object.get("function")) |f| f else tool;
        if (fn_v != .object) return error.ExpectedTools;
        const name_v = fn_v.object.get("name") orelse return error.ExpectedFunction;
        if (name_v != .string) return error.ExpectedFunction;
        const ns_v = if (tool.object.get("namespace")) |nv| (if (nv != .null) nv else (fn_v.object.get("namespace") orelse .null)) else (fn_v.object.get("namespace") orelse .null);
        const qname = try dsQualifiedName(a, name_v.string, ns_v);
        try out.append(a, '{');
        var first = true;
        var it = fn_v.object.iterator();
        while (it.next()) |e| {
            if (std.mem.eql(u8, e.key_ptr.*, "namespace")) continue;
            if (!first) try out.appendSlice(a, ", ");
            first = false;
            try appendJsonString(a, out, e.key_ptr.*);
            try out.appendSlice(a, ": ");
            if (std.mem.eql(u8, e.key_ptr.*, "name")) {
                try appendPythonJson(a, out, .{ .string = qname });
            } else if (std.mem.eql(u8, e.key_ptr.*, "description") and ns_v == .object) {
                const nsd = ns_v.object.get("description");
                if (nsd != null and nsd.? == .string and nsd.?.string.len != 0) {
                    const desc = if (e.value_ptr.* == .string) e.value_ptr.*.string else "";
                    const merged = try std.fmt.allocPrint(a, "{s}\n{s}", .{ nsd.?.string, desc });
                    try appendPythonJson(a, out, .{ .string = merged });
                } else try appendPythonJson(a, out, e.value_ptr.*);
            } else try appendPythonJson(a, out, e.value_ptr.*);
        }
        if (fn_v.object.get("name") == null) {
            if (!first) try out.appendSlice(a, ", ");
            try out.appendSlice(a, "\"name\": ");
            try appendPythonJson(a, out, .{ .string = qname });
            first = false;
        }
        if (fn_v.object.get("description") == null and ns_v == .object) {
            const nsd = ns_v.object.get("description");
            if (nsd != null and nsd.? == .string and nsd.?.string.len != 0) {
                if (!first) try out.appendSlice(a, ", ");
                try out.appendSlice(a, "\"description\": ");
                const merged = try std.fmt.allocPrint(a, "{s}\n", .{nsd.?.string});
                try appendPythonJson(a, out, .{ .string = merged });
            }
        }
        try out.append(a, '}');
    }
    try out.appendSlice(a, "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n");
}

fn dsRenderToolCalls(a: Allocator, out: *std.ArrayList(Part), calls: []const std.json.Value) !void {
    const dst = "｜DSML｜";
    try out.append(a, .{ .bytes = "\n\n<", .input = false });
    try out.append(a, .{ .bytes = dst, .input = false });
    try out.append(a, .{ .bytes = " calls>\n", .input = false });
    for (calls, 0..) |tc, ci| {
        if (ci != 0) try out.append(a, .{ .bytes = "\n", .input = false });
        if (tc != .object) return error.ExpectedFunction;
        const fn_v = if (tc.object.get("function")) |f| f else tc;
        if (fn_v != .object) return error.ExpectedFunction;
        const name_v = fn_v.object.get("name") orelse return error.ExpectedFunction;
        if (name_v != .string) return error.ExpectedFunction;
        const ns_v = if (tc.object.get("namespace")) |nv| (if (nv != .null) nv else (fn_v.object.get("namespace") orelse .null)) else (fn_v.object.get("namespace") orelse .null);
        const qname = try dsQualifiedName(a, name_v.string, ns_v);
        try out.append(a, .{ .bytes = "<", .input = false });
        try out.append(a, .{ .bytes = dst, .input = false });
        try out.append(a, .{ .bytes = " invoke name=\"", .input = false });
        try out.append(a, .{ .bytes = qname, .input = true });
        try out.append(a, .{ .bytes = "\">\n", .input = false });
        const args_v = fn_v.object.get("arguments") orelse std.json.Value.null;
        const args = try toolArgumentObject(a, args_v);
        var first = true;
        var it = args.object.iterator();
        while (it.next()) |e| {
            if (!first) try out.append(a, .{ .bytes = "\n", .input = false });
            first = false;
            const is_str = e.value_ptr.* == .string;
            try out.append(a, .{ .bytes = "<", .input = false });
            try out.append(a, .{ .bytes = dst, .input = false });
            try out.append(a, .{ .bytes = " parameter name=\"", .input = false });
            try out.append(a, .{ .bytes = e.key_ptr.*, .input = true });
            try out.append(a, .{ .bytes = "\" string=\"", .input = false });
            try out.append(a, .{ .bytes = if (is_str) "true" else "false", .input = false });
            try out.append(a, .{ .bytes = "\">", .input = false });
            if (is_str) {
                try out.append(a, .{ .bytes = e.value_ptr.*.string, .input = true });
            } else {
                const js = try pythonJson(a, e.value_ptr.*);
                try out.append(a, .{ .bytes = js, .input = true });
            }
            try out.append(a, .{ .bytes = "</", .input = false });
            try out.append(a, .{ .bytes = dst, .input = false });
            try out.append(a, .{ .bytes = " parameter>", .input = false });
        }
        try out.append(a, .{ .bytes = "\n</", .input = false });
        try out.append(a, .{ .bytes = dst, .input = false });
        try out.append(a, .{ .bytes = " invoke>", .input = false });
    }
    try out.append(a, .{ .bytes = "\n</", .input = false });
    try out.append(a, .{ .bytes = dst, .input = false });
    try out.append(a, .{ .bytes = " calls>", .input = false });
}

/// DeepSeek-V4.1（joyai-llm）的简化模板渲染：模板文件使用了 namespace、宏、
/// dict、raise_exception 等大量 Jinja 特性，通用解释器还不支持。本函数按官方
/// 模板的预处理与输出格式覆盖文本、图片占位、工具定义/历史与 response_format。
pub fn renderDeepseek41(a: Allocator, context: std.json.Value) ![]const Part {
    if (context != .object) return error.ExpectedObject;
    const obj = context.object;
    const msgs_v = obj.get("messages") orelse return error.InvalidTemplateContext;
    if (msgs_v != .array) return error.InvalidTemplateContext;
    if (msgs_v.array.items.len == 0) return error.InvalidTemplateContext;
    const add_gen = if (obj.get("add_generation_prompt")) |v| (if (v == .bool) v.bool else false) else false;
    const drop_thinking = if (obj.get("drop_thinking")) |v| (if (v == .bool) v.bool else true) else true;

    var thinking = true;
    if (obj.get("thinking_mode")) |v| {
        if (v != .null) {
            if (v == .string) thinking = std.mem.eql(u8, v.string, "thinking") else return error.UnsupportedTemplateFeature;
        } else thinking = try dsDefaultThinking(obj);
    } else thinking = try dsDefaultThinking(obj);

    var budget: i64 = 75;
    if (obj.get("reasoning_effort")) |v| switch (v) {
        .null => {},
        .string => |s| {
            if (std.mem.eql(u8, s, "none")) budget = 75 else if (std.mem.eql(u8, s, "minimal") or std.mem.eql(u8, s, "low")) budget = 50 else if (std.mem.eql(u8, s, "medium") or std.mem.eql(u8, s, "high") or std.mem.eql(u8, s, "xhigh")) budget = 75 else if (std.mem.eql(u8, s, "max")) budget = 100 else return error.UnsupportedTemplateFeature;
        },
        .integer => |n| {
            if (n < 1 or n > 100) return error.UnsupportedTemplateFeature;
            budget = n;
        },
        else => return error.UnsupportedTemplateFeature,
    };

    // 1. 合并工具结果与连续用户轮次，应用顶层 tools/response_format。
    var msgs: std.ArrayList(DsMsg) = .empty;
    for (msgs_v.array.items) |raw| {
        if (raw != .object) return error.InvalidTemplateContext;
        const role_v = raw.object.get("role") orelse return error.InvalidTemplateContext;
        if (role_v != .string) return error.InvalidTemplateContext;
        const role = role_v.string;
        const content_v = raw.object.get("content") orelse std.json.Value.null;
        var rc: ?[]const u8 = null;
        const rcv = raw.object.get("reasoning_content");
        if (rcv != null and rcv.? != .null) {
            if (rcv.? == .string) rc = rcv.?.string;
        } else if (raw.object.get("thinking")) |tv| {
            if (tv == .string) rc = tv.string;
        }
        if (std.mem.eql(u8, role, "tool")) {
            var body: []const u8 = "";
            switch (content_v) {
                .null => body = if (raw.object.get("content") != null) "None" else "",
                .string => |s| body = s,
                .array => |arr| body = try dsJoinedText(a, arr.items),
                else => return error.UnsupportedTemplateFeature,
            }
            var id_v = raw.object.get("tool_call_id") orelse std.json.Value.null;
            if (id_v != .string) id_v = .{ .string = "" };
            const block = DsBlock{ .kind = .tool_result, .text = body, .tool_id = id_v.string };
            if (msgs.items.len != 0 and std.mem.eql(u8, msgs.items[msgs.items.len - 1].role, "user")) {
                const last = &msgs.items[msgs.items.len - 1];
                if (last.blocks == null) last.blocks = .empty;
                try last.blocks.?.append(a, block);
            } else {
                var blocks: std.ArrayList(DsBlock) = .empty;
                try blocks.append(a, block);
                try msgs.append(a, .{ .role = "user", .blocks = blocks });
            }
        } else if (std.mem.eql(u8, role, "user")) {
            const blocks = try dsBlocksFromContent(a, content_v);
            if (msgs.items.len != 0 and std.mem.eql(u8, msgs.items[msgs.items.len - 1].role, "user") and msgs.items[msgs.items.len - 1].task == null) {
                const last = &msgs.items[msgs.items.len - 1];
                if (last.blocks == null) last.blocks = .empty;
                try last.blocks.?.appendSlice(a, blocks.items);
            } else {
                try msgs.append(a, .{ .role = "user", .blocks = blocks });
            }
        } else {
            var m: DsMsg = .{ .role = role };
            switch (content_v) {
                .null => {},
                .string => |s| m.content = s,
                .array => |arr| m.content = try dsJoinedText(a, arr.items),
                else => return error.UnsupportedTemplateFeature,
            }
            m.reasoning_content = rc;
            if (raw.object.get("tool_calls")) |tc| {
                if (tc == .array) m.tool_calls = tc.array.items else if (tc != .null) return error.UnsupportedTemplateFeature;
            }
            if (raw.object.get("tools")) |tv| m.tools = tv;
            if (raw.object.get("response_format")) |rv| m.response_format = rv;
            if (raw.object.get("wo_eos")) |wv| m.wo_eos = wv == .bool and wv.bool;
            if (raw.object.get("task")) |tv| {
                if (tv == .null) {} else if (tv == .string) m.task = tv.string else return error.UnsupportedTemplateFeature;
            }
            try msgs.append(a, m);
        }
    }

    const top_tools = obj.get("tools") orelse std.json.Value.null;
    const top_rf = obj.get("response_format") orelse std.json.Value.null;
    if (valueTruthy(top_tools) or valueTruthy(top_rf)) {
        if (msgs.items.len == 0 or !std.mem.eql(u8, msgs.items[0].role, "system")) {
            try msgs.insert(a, 0, .{ .role = "system" });
        }
        const first = &msgs.items[0];
        if (valueTruthy(top_tools) and !valueTruthy(first.tools)) first.tools = top_tools;
        if (valueTruthy(top_rf) and !valueTruthy(first.response_format)) first.response_format = top_rf;
    }

    // 2. 按前一个 assistant 的 tool_calls 顺序重排工具结果。
    var ids: std.ArrayList([]const u8) = .empty;
    for (msgs.items) |*m| {
        if (std.mem.eql(u8, m.role, "assistant") and m.tool_calls.len != 0) {
            ids.clearRetainingCapacity();
            for (m.tool_calls) |tc| {
                var id: []const u8 = "";
                if (tc == .object) {
                    if (tc.object.get("id")) |iv| {
                        if (iv == .string and iv.string.len != 0) id = iv.string;
                    }
                    if (id.len == 0) {
                        if (tc.object.get("function")) |fv| {
                            if (fv == .object) {
                                if (fv.object.get("id")) |iv| {
                                    if (iv == .string) id = iv.string;
                                }
                            }
                        }
                    }
                }
                try ids.append(a, id);
            }
        } else if (std.mem.eql(u8, m.role, "user") and m.blocks != null) {
            var count: usize = 0;
            for (m.blocks.?.items) |b| if (b.kind == .tool_result) {
                count += 1;
            };
            if (count > 1) {
                const Order = struct { order: usize, block: DsBlock };
                var trs: std.ArrayList(Order) = .empty;
                for (m.blocks.?.items) |b| {
                    if (b.kind != .tool_result) continue;
                    var order: usize = 0;
                    for (ids.items, 0..) |id, ii| {
                        if (id.len != 0 and std.mem.eql(u8, id, b.tool_id)) order = ii;
                    }
                    try trs.append(a, .{ .order = order, .block = b });
                }
                for (1..trs.items.len) |i| {
                    const key = trs.items[i];
                    var j = i;
                    while (j > 0 and trs.items[j - 1].order > key.order) : (j -= 1) trs.items[j] = trs.items[j - 1];
                    trs.items[j] = key;
                }
                var k: usize = 0;
                for (m.blocks.?.items) |*b| {
                    if (b.kind == .tool_result) {
                        b.* = trs.items[k].block;
                        k += 1;
                    }
                }
            }
        }
    }

    // 3. 计算最后一个起始用户轮与是否带工具。
    var last_user: isize = -1;
    var has_tools = false;
    for (msgs.items, 0..) |m, idx| {
        var starts = std.mem.eql(u8, m.role, "system") and idx > 0;
        if (std.mem.eql(u8, m.role, "user")) {
            if (m.blocks) |blocks| {
                var found = false;
                for (blocks.items) |b| {
                    if (b.kind == .text or b.kind == .image) {
                        found = true;
                        break;
                    }
                }
                starts = found;
            } else starts = true;
        }
        if (starts) last_user = @intCast(idx);
        if (valueTruthy(m.tools)) has_tools = true;
    }
    const effective_drop = drop_thinking and !has_tools;

    var out: std.ArrayList(Part) = .empty;
    try out.append(a, .{ .bytes = "<｜begin▁of▁sentence｜>", .input = false });
    const append = struct {
        fn f(aa: Allocator, o: *std.ArrayList(Part), s: Bytes, input: bool) !void {
            if (s.len != 0) try o.append(aa, .{ .bytes = s, .input = input });
        }
    }.f;
    const effort_header = try std.fmt.allocPrint(a, "Reasoning Effort: {d} (range 1-100, the higher the value, the more thorough the reasoning)\n\n", .{budget});

    for (msgs.items, 0..) |m, idx| {
        const idx_i: isize = @intCast(idx);
        if (idx == 0) {
            if (thinking or std.mem.eql(u8, m.role, "system")) try append(a, &out, "<｜System｜>", false);
            if (thinking) try append(a, &out, effort_header, false);
        }
        if (std.mem.eql(u8, m.role, "system")) {
            if (idx > 0) try append(a, &out, "<｜System｜>", false);
            try append(a, &out, m.content, true);
            if (valueTruthy(m.tools)) {
                try append(a, &out, "\n\n", false);
                var tools_buf: std.ArrayList(u8) = .empty;
                try dsRenderTools(a, &tools_buf, m.tools);
                try append(a, &out, tools_buf.items, false);
            }
            if (valueTruthy(m.response_format)) {
                try append(a, &out, "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n", false);
                const rf = try pythonJson(a, m.response_format);
                try append(a, &out, rf, false);
            }
        } else if (std.mem.eql(u8, m.role, "user")) {
            try append(a, &out, "<｜User｜>", false);
            var first = true;
            if (m.blocks) |blocks| for (blocks.items) |b| {
                if (!first) try append(a, &out, "\n\n", false);
                first = false;
                switch (b.kind) {
                    .text => try append(a, &out, b.text, true),
                    .image => try append(a, &out, "<｜deepseek_image｜>", false),
                    .tool_result => {
                        try append(a, &out, "<tool_result>", false);
                        try append(a, &out, b.text, true);
                        try append(a, &out, "</tool_result>", false);
                    },
                    .unsupported => {
                        try append(a, &out, "[Unsupported ", false);
                        try append(a, &out, b.text, true);
                        try append(a, &out, "]", false);
                    },
                }
            };
        } else if (std.mem.eql(u8, m.role, "latest_reminder")) {
            try append(a, &out, "<｜latest_reminder｜>", false);
            try append(a, &out, m.content, true);
        } else if (std.mem.eql(u8, m.role, "assistant")) {
            const prev_has_task = idx > 0 and msgs.items[idx - 1].task != null;
            if (thinking and !prev_has_task and (!effective_drop or idx_i > last_user)) {
                try append(a, &out, m.reasoning_content orelse "", true);
                try append(a, &out, "</think>", false);
            }
            try append(a, &out, m.content, true);
            if (m.tool_calls.len != 0) try dsRenderToolCalls(a, &out, m.tool_calls);
            if (!m.wo_eos) try append(a, &out, "<｜end▁of▁sentence｜>", false);
        } else return error.UnsupportedTemplateFeature;

        const last = idx + 1 == msgs.items.len;
        const next_role: ?[]const u8 = if (!last) msgs.items[idx + 1].role else null;
        if (last or (next_role != null and (std.mem.eql(u8, next_role.?, "assistant") or std.mem.eql(u8, next_role.?, "latest_reminder")))) {
            if (m.task) |task| {
                const task_tok: ?[]const u8 = if (std.mem.eql(u8, task, "action")) "<｜action｜>" else if (std.mem.eql(u8, task, "query")) "<｜query｜>" else if (std.mem.eql(u8, task, "authority")) "<｜authority｜>" else if (std.mem.eql(u8, task, "domain")) "<｜domain｜>" else if (std.mem.eql(u8, task, "title")) "<｜title｜>" else if (std.mem.eql(u8, task, "read_url")) "<｜read_url｜>" else null;
                const tok = task_tok orelse return error.UnsupportedTemplateFeature;
                if (std.mem.eql(u8, task, "action")) {
                    try append(a, &out, "<｜Assistant｜>", false);
                    try append(a, &out, if (thinking) "<think>" else "</think>", false);
                }
                try append(a, &out, tok, false);
            } else if ((std.mem.eql(u8, m.role, "user") or (std.mem.eql(u8, m.role, "system") and idx > 0)) and (add_gen or !last)) {
                try append(a, &out, "<｜Assistant｜>", false);
                const open = thinking and (!effective_drop or idx_i >= last_user);
                try append(a, &out, if (open) "<think>" else "</think>", false);
            }
        }
    }
    return out.items;
}

fn dsDefaultThinking(obj: std.json.ObjectMap) !bool {
    if (obj.get("thinking")) |v| {
        if (v != .null and v != .string) return valueTruthy(v);
    }
    if (obj.get("enable_thinking")) |v| {
        if (v != .null) return valueTruthy(v);
    }
    if (obj.get("reasoning_effort")) |v| {
        if (v == .string and std.mem.eql(u8, v.string, "none")) return false;
    }
    return true;
}

test "DeepSeek-V4.1 简化模板与官方输出一致并保留用户文本边界" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ctx1 = try std.json.parseFromSliceLeaky(std.json.Value, a,
        \\{"messages":[{"role":"user","content":"Hi"}],"add_generation_prompt":true,"enable_thinking":false}
    , .{});
    const p1 = try renderDeepseek41(a, ctx1);
    var b1: std.ArrayList(u8) = .empty;
    for (p1) |p| try b1.appendSlice(a, p.bytes);
    try std.testing.expectEqualStrings("<｜begin▁of▁sentence｜><｜User｜>Hi<｜Assistant｜></think>", b1.items);
    try std.testing.expect(!p1[0].input and !p1[1].input and p1[2].input and !p1[3].input);

    const ctx2 = try std.json.parseFromSliceLeaky(std.json.Value, a,
        \\{"messages":[{"role":"user","content":"Hi"}],"add_generation_prompt":true}
    , .{});
    const p2 = try renderDeepseek41(a, ctx2);
    var b2: std.ArrayList(u8) = .empty;
    for (p2) |p| try b2.appendSlice(a, p.bytes);
    try std.testing.expectEqualStrings("<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n<｜User｜>Hi<｜Assistant｜><think>", b2.items);
}

test "DeepSeek 简化模板：工具定义、调用历史与结果重排" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ctx = try std.json.parseFromSliceLeaky(std.json.Value, a,
        \\{"messages":[
        \\{"role":"user","content":"查天气"},
        \\{"role":"assistant","tool_calls":[
        \\{"id":"a","type":"function","function":{"name":"find","arguments":{"q":"x"}}},
        \\{"id":"b","type":"function","function":{"name":"lookup","arguments":{"city":"杭州"}}}]},
        \\{"role":"tool","tool_call_id":"b","content":"B"},
        \\{"role":"tool","tool_call_id":"a","content":"A"}],
        \\"tools":[{"type":"function","function":{"name":"find","description":"查找","parameters":{"type":"object","properties":{"q":{"type":"string"}}}}},{"type":"function","function":{"name":"lookup","description":"查询","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}],
        \\"add_generation_prompt":true,"enable_thinking":false}
    , .{ .allocate = .alloc_always });
    const parts = try renderDeepseek41(a, ctx);
    var out: std.ArrayList(u8) = .empty;
    for (parts) |p| try out.appendSlice(a, p.bytes);
    try std.testing.expect(std.mem.indexOf(u8, out.items, "## Tools\n\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.items, "\"name\": \"find\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.items, "<｜DSML｜ invoke name=\"find\">") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.items, "<｜DSML｜ parameter name=\"city\" string=\"true\">杭州") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.items, "<｜User｜><tool_result>A</tool_result>\n\n<tool_result>B</tool_result>") != null);
}

// ---------------------------------------------------------------------------
// Muse-Glimmer 1.5 简化模板（含工具调用）
// ---------------------------------------------------------------------------

fn museEscHeaderBuf(a: Allocator, out: *std.ArrayList(u8), s: Bytes) !void {
    var tmp: std.ArrayList(u8) = .empty;
    try appendEscMuse(&tmp, a, s);
    for (tmp.items) |c| try out.append(a, if (c == '\r' or c == '\n') @as(u8, ' ') else c);
}

fn museEscAttrBuf(a: Allocator, out: *std.ArrayList(u8), s: Bytes) !void {
    var tmp: std.ArrayList(u8) = .empty;
    try museEscHeaderBuf(a, &tmp, s);
    for (tmp.items) |c| switch (c) {
        '&' => try out.appendSlice(a, "&amp;"),
        '"' => try out.appendSlice(a, "&quot;"),
        '\'' => try out.appendSlice(a, "&#39;"),
        '<' => try out.appendSlice(a, "&lt;"),
        '>' => try out.appendSlice(a, "&gt;"),
        else => try out.append(a, c),
    };
}

fn museEscBuf(a: Allocator, out: *std.ArrayList(u8), s: Bytes) !void {
    try appendEscMuse(out, a, s);
}

fn museFn(tool: std.json.Value) ?std.json.Value {
    if (tool != .object) return null;
    if (tool.object.get("function")) |f| {
        if (f == .object) return f;
    }
    return tool;
}

fn museFnLine(a: Allocator, out: *std.ArrayList(u8), name: Bytes, fn_v: std.json.Value, deferred: bool) !void {
    if (fn_v != .object) return error.ExpectedFunction;
    if (deferred) {
        // 简化路径没有 deferred_render_mode 变体，但在出现 defer_loading 时仍按默认描述渲染。
        try out.appendSlice(a, "\n{\"name\": ");
        var tmp: std.ArrayList(u8) = .empty;
        try appendJsonString(a, &tmp, name);
        try museEscBuf(a, out, tmp.items);
        try out.appendSlice(a, ", \"description\": ");
        const dv = fn_v.object.get("description") orelse std.json.Value.null;
        const desc: []const u8 = if (dv == .string) try std.fmt.allocPrint(a, "{s} [deferred: use tool_search to load full schema]", .{dv.string}) else " [deferred: use tool_search to load full schema]";
        tmp.clearRetainingCapacity();
        try appendJsonString(a, &tmp, desc);
        try museEscBuf(a, out, tmp.items);
        try out.appendSlice(a, ", \"defer_loading\": true}");
        return;
    }
    const dv = fn_v.object.get("description") orelse std.json.Value.null;
    const desc: []const u8 = if (valueTruthy(dv)) try valueText(a, dv) else "";
    const pv = fn_v.object.get("parameters") orelse std.json.Value.null;
    var p_json: []const u8 = undefined;
    if (pv == .object) {
        if (pv.object.count() == 0) {
            p_json = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
        } else if (!pv.object.contains("additionalProperties")) {
            const raw = try pythonJson(a, pv);
            p_json = try std.fmt.allocPrint(a, "{s}, \"additionalProperties\": false}}", .{raw[0 .. raw.len - 1]});
        } else p_json = try pythonJson(a, pv);
    } else if (valueTruthy(pv)) {
        p_json = try pythonJson(a, pv);
    } else {
        p_json = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
    }
    try out.appendSlice(a, "\n{\"name\": ");
    var tmp: std.ArrayList(u8) = .empty;
    try appendJsonString(a, &tmp, name);
    try museEscBuf(a, out, tmp.items);
    try out.appendSlice(a, ", \"description\": ");
    tmp.clearRetainingCapacity();
    try appendJsonString(a, &tmp, desc);
    try museEscBuf(a, out, tmp.items);
    try out.appendSlice(a, ", \"parameters\": ");
    try museEscBuf(a, out, p_json);
    try out.append(a, '}');
}

fn museRenderToolDefs(a: Allocator, tools: []const std.json.Value) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, "In this environment you have access to a set of tools you can use to answer the user's question.\n\nYou can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\nString and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\nHere are the functions available in JSONSchema format:\n// Tool metadata");
    var loose = false;
    var fns: std.ArrayList(u8) = .empty;
    for (tools) |tool| {
        if (tool != .object) return error.ExpectedTools;
        const kind_v = tool.object.get("type") orelse std.json.Value.null;
        if (kind_v == .string and std.mem.eql(u8, kind_v.string, "namespace")) {
            // 协议适配层目前只生成函数工具；命名空间按最小结构保留元数据。
            const nv = tool.object.get("name") orelse return error.ExpectedFunction;
            if (nv != .string) return error.ExpectedFunction;
            try out.appendSlice(a, "\n{\"name\": ");
            var tmp: std.ArrayList(u8) = .empty;
            try appendJsonString(a, &tmp, nv.string);
            try museEscBuf(a, &out, tmp.items);
            try out.appendSlice(a, ", \"description\": \"\"}");
            continue;
        }
        const fn_v = museFn(tool) orelse return error.ExpectedFunction;
        const nv = fn_v.object.get("name") orelse return error.ExpectedFunction;
        if (nv != .string) return error.ExpectedFunction;
        if (!loose) {
            try out.appendSlice(a, "\n{\"name\": \"\", \"description\": \"\"}");
            loose = true;
        }
        const is_deferred = if (fn_v.object.get("defer_loading")) |dv| (dv == .bool and dv.bool) else false;
        try museFnLine(a, &fns, nv.string, fn_v, is_deferred);
    }
    try out.appendSlice(a, "\n// Function schemas");
    try out.appendSlice(a, fns.items);
    try out.appendSlice(a, "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\nto=example_tool_name_1.example_function_name_1\n\n<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\nto=example_tool_name_2.example_function_name_2\n\n<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\nTool Use Constraints:\nYou can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.");
    return out.items;
}

fn museRenderRecipients(a: Allocator, tools: []const std.json.Value) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, "Use the appropriate recipient for each message:\n\n- \"self\": private reasoning and tool planning.\n- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");
    var recipients: std.ArrayList([]const u8) = .empty;
    try recipients.appendSlice(a, &.{ "\"self\"", "\"commentary\"" });
    if (tools.len != 0) {
        var first: ?[]const u8 = null;
        var names: std.ArrayList([]const u8) = .empty;
        for (tools) |tool| {
            if (tool != .object) continue;
            const kind_v = tool.object.get("type") orelse std.json.Value.null;
            if (kind_v == .string and std.mem.eql(u8, kind_v.string, "namespace")) {
                if (tool.object.get("name")) |nv| if (nv == .string) try names.append(a, try std.fmt.allocPrint(a, "{s}.*", .{nv.string}));
            } else if (first == null) {
                const fn_v = museFn(tool) orelse continue;
                const nv = fn_v.object.get("name") orelse continue;
                if (nv != .string) continue;
                first = nv.string;
                try names.append(a, try std.fmt.allocPrint(a, "[func_name] (e.g., {s})", .{nv.string}));
            }
        }
        std.mem.sort([]const u8, names.items, {}, struct {
            fn f(_: void, x: []const u8, y: []const u8) bool {
                return std.mem.order(u8, x, y) == .lt;
            }
        }.f);
        var prev: ?[]const u8 = null;
        for (names.items) |nm| {
            if (prev != null and std.mem.eql(u8, prev.?, nm)) continue;
            prev = nm;
            var q: std.ArrayList(u8) = .empty;
            try q.append(a, '"');
            try museEscHeaderBuf(a, &q, nm);
            try q.append(a, '"');
            try recipients.append(a, q.items);
        }
        try out.appendSlice(a, "- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    try recipients.append(a, "\"user\"");
    try out.appendSlice(a, "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: ");
    for (recipients.items, 0..) |r, i| {
        if (i != 0) try out.appendSlice(a, ", ");
        try out.appendSlice(a, r);
    }
    try out.append(a, '.');
    return out.items;
}

fn museRenderAtem(a: Allocator, tc: std.json.Value) ![]const u8 {
    if (tc != .object) return error.ExpectedFunction;
    const fn_v = tc.object.get("function") orelse return error.ExpectedFunction;
    if (fn_v != .object) return error.ExpectedFunction;
    const nv = fn_v.object.get("name") orelse return error.ExpectedFunction;
    if (nv != .string) return error.ExpectedFunction;
    const args_v = fn_v.object.get("arguments") orelse std.json.Value.null;
    const args = try toolArgumentObject(a, args_v);
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, "<atem:function_calls>\n<atem:invoke name=\"");
    try museEscAttrBuf(a, &out, nv.string);
    try out.appendSlice(a, "\">\n");
    var it = args.object.iterator();
    while (it.next()) |e| {
        try out.appendSlice(a, "<atem:parameter name=\"");
        try museEscAttrBuf(a, &out, e.key_ptr.*);
        try out.appendSlice(a, "\">");
        switch (e.value_ptr.*) {
            .bool => |b| try out.appendSlice(a, if (b) "true" else "false"),
            .null => try out.appendSlice(a, "null"),
            .object, .array => {
                const js = try pythonJson(a, e.value_ptr.*);
                try museEscBuf(a, &out, js);
            },
            .string => |s| try museEscBuf(a, &out, s),
            .integer, .float, .number_string => {
                const js = try pythonJson(a, e.value_ptr.*);
                try museEscBuf(a, &out, js);
            },
        }
        try out.appendSlice(a, "</atem:parameter>\n");
    }
    try out.appendSlice(a, "</atem:invoke>\n</atem:function_calls>");
    return out.items;
}

/// 与官方 `chat_template.jinja` 的文本路径对齐：sys 块 + `<|start|>{role}<|message|>...`
/// 轮次，assistant 带 `to=user` / 推理段 `to=self`，并按官方 ATEM 格式渲染工具定义与调用。
/// `bos` 由调用方从 tokenizer 配置传入。
pub fn renderMuse(a: Allocator, context: std.json.Value, bos: []const u8) ![]const Part {
    if (context != .object) return error.ExpectedObject;
    const obj = context.object;
    const msgs_v = obj.get("messages") orelse return error.InvalidTemplateContext;
    if (msgs_v != .array) return error.InvalidTemplateContext;
    const msgs = msgs_v.array.items;
    if (msgs.len == 0) return error.InvalidTemplateContext;
    const add_gen = if (obj.get("add_generation_prompt")) |v| (if (v == .bool) v.bool else false) else false;
    const tools_v = obj.get("tools") orelse std.json.Value.null;
    const tools: []const std.json.Value = if (tools_v == .array) tools_v.array.items else &.{};
    const has_tools = tools.len != 0;

    var out: std.ArrayList(Part) = .empty;
    try out.append(a, .{ .bytes = bos, .input = false });

    const contentOf = struct {
        fn f(aa: Allocator, txt: *std.ArrayList(u8), m: std.json.Value) anyerror!void {
            if (m != .object) return error.InvalidTemplateContext;
            const c = m.object.get("content") orelse return;
            switch (c) {
                .null => {},
                .string => |s| try appendEscMuse(txt, aa, s),
                .array => |arr| for (arr.items) |part| {
                    if (part != .object) continue;
                    const pt = part.object.get("type") orelse continue;
                    const ptn = if (pt == .string) pt.string else continue;
                    if (std.mem.eql(u8, ptn, "image") or std.mem.eql(u8, ptn, "input_image") or std.mem.eql(u8, ptn, "image_url")) {
                        try txt.appendSlice(aa, "<|patch|>");
                    } else if (std.mem.eql(u8, ptn, "video") or std.mem.eql(u8, ptn, "input_video") or std.mem.eql(u8, ptn, "video_url")) {
                        try txt.appendSlice(aa, "<|video|>");
                    } else if (std.mem.eql(u8, ptn, "text") or std.mem.eql(u8, ptn, "input_text") or std.mem.eql(u8, ptn, "output_text")) {
                        if (part.object.get("text")) |tv| {
                            if (tv == .string) try appendEscMuse(txt, aa, tv.string);
                        }
                    }
                },
                else => return error.UnsupportedTemplateFeature,
            }
        }
    }.f;

    // 第一条 system/developer 变成 sys 块里的 instructions。
    var instructions: ?[]const u8 = null;
    var rest: []const std.json.Value = msgs;
    if (msgs[0] == .object) {
        if (msgs[0].object.get("role")) |rv| {
            if (rv == .string and (std.mem.eql(u8, rv.string, "system") or std.mem.eql(u8, rv.string, "developer"))) {
                var tmp: std.ArrayList(u8) = .empty;
                try contentOf(a, &tmp, msgs[0]);
                var ins: []const u8 = try a.dupe(u8, tmp.items);
                ins = try replaceAllLiteral(a, ins, "Reasoning effort", "Reasoning strength");
                ins = try replaceAllLiteral(a, ins, "Reasoning Effort", "Reasoning Strength");
                ins = try replaceAllLiteral(a, ins, "reasoning effort", "reasoning strength");
                ins = try replaceAllLiteral(a, ins, "REASONING EFFORT", "REASONING STRENGTH");
                if (ins.len != 0) instructions = ins;
                rest = msgs[1..];
            }
        }
    }

    // 系统块：默认两行 + 可选 instructions + 工具定义 + schema + 推理强度 + recipients。
    try out.append(a, .{ .bytes = "<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.", .input = false });
    if (instructions) |ins| {
        try out.append(a, .{ .bytes = "\n\n", .input = false });
        try out.append(a, .{ .bytes = ins, .input = true });
    }
    if (has_tools) {
        const defs = try museRenderToolDefs(a, tools);
        try out.append(a, .{ .bytes = "\n\n", .input = false });
        try out.append(a, .{ .bytes = defs, .input = false });
    }
    if (obj.get("response_format")) |rf| {
        if (rf == .object) {
            const kind_v = rf.object.get("type") orelse std.json.Value.null;
            if (kind_v == .string and std.mem.eql(u8, kind_v.string, "json_schema")) {
                if (rf.object.get("json_schema")) |js| {
                    if (js == .object and js.object.get("schema") != null and js.object.get("schema").? == .object) {
                        var tmp: std.ArrayList(u8) = .empty;
                        try tmp.appendSlice(a, "\n\nIn your final response to the user's latest message the output must adhere to the following json schema: ");
                        const sj = try pythonJson(a, js.object.get("schema").?);
                        try museEscBuf(a, &tmp, sj);
                        try out.append(a, .{ .bytes = tmp.items, .input = false });
                    }
                }
            }
        }
    }
    var has_strength = false;
    if (instructions) |ins| {
        has_strength = std.mem.indexOf(u8, ins, "reasoning strength:") != null;
    }
    if (!has_strength) try out.append(a, .{ .bytes = "\n\nReasoning strength: 512.", .input = false });
    const recipients = try museRenderRecipients(a, tools);
    try out.append(a, .{ .bytes = "\n\n", .input = false });
    try out.append(a, .{ .bytes = recipients, .input = false });
    try out.append(a, .{ .bytes = "<|eot|>", .input = false });

    for (rest, 0..) |m, idx| {
        if (m != .object) return error.InvalidTemplateContext;
        const rv = m.object.get("role") orelse return error.InvalidTemplateContext;
        if (rv != .string) return error.InvalidTemplateContext;
        const role = rv.string;
        const last = idx + 1 == rest.len;
        const next_role: ?[]const u8 = if (!last) blk: {
            const n = rest[idx + 1];
            if (n == .object) {
                const nr = n.object.get("role") orelse break :blk null;
                break :blk if (nr == .string) nr.string else null;
            }
            break :blk null;
        } else null;
        if (std.mem.eql(u8, role, "system") or std.mem.eql(u8, role, "developer")) {
            try out.append(a, .{ .bytes = "<|start|>", .input = false });
            try out.append(a, .{ .bytes = role, .input = false });
            try out.append(a, .{ .bytes = "<|message|>", .input = false });
            var tmp: std.ArrayList(u8) = .empty;
            try contentOf(a, &tmp, m);
            try appendMuseContent(&out, a, tmp.items);
            try out.append(a, .{ .bytes = "<|eot|>", .input = false });
        } else if (std.mem.eql(u8, role, "user")) {
            try out.append(a, .{ .bytes = "<|start|>user<|message|>", .input = false });
            var tmp: std.ArrayList(u8) = .empty;
            try contentOf(a, &tmp, m);
            try appendMuseContent(&out, a, tmp.items);
            try out.append(a, .{ .bytes = "<|eot|>", .input = false });
        } else if (std.mem.eql(u8, role, "tool")) {
            var tname: ?[]const u8 = null;
            if (m.object.get("name")) |nv| {
                if (nv == .string and nv.string.len != 0) tname = nv.string;
            }
            if (tname == null) {
                var tcid: ?[]const u8 = null;
                var resolved: []const u8 = "";
                if (m.object.get("tool_call_id")) |iv| {
                    if (iv == .string and iv.string.len != 0) {
                        tcid = iv.string;
                        resolved = iv.string;
                    }
                }
                for (msgs) |mm| {
                    if (mm != .object) continue;
                    const tcs = mm.object.get("tool_calls") orelse continue;
                    if (tcs != .array) continue;
                    for (tcs.array.items) |tc| {
                        if (tc != .object) continue;
                        const idv = tc.object.get("id") orelse continue;
                        if (tcid == null or idv != .string or !std.mem.eql(u8, idv.string, tcid.?)) continue;
                        const fv = tc.object.get("function") orelse continue;
                        if (fv != .object) continue;
                        const nm = fv.object.get("name") orelse continue;
                        if (nm == .string) resolved = nm.string;
                    }
                }
                if (resolved.len != 0) tname = resolved;
            }
            const name = tname orelse return error.UnsupportedTemplateFeature;
            var hdr: std.ArrayList(u8) = .empty;
            try museEscHeaderBuf(a, &hdr, name);
            var attr: std.ArrayList(u8) = .empty;
            try museEscAttrBuf(a, &attr, name);
            try out.append(a, .{ .bytes = "<|start|>tool ", .input = false });
            try out.append(a, .{ .bytes = hdr.items, .input = true });
            try out.append(a, .{ .bytes = "<|message|><tool_output name=\"", .input = false });
            try out.append(a, .{ .bytes = attr.items, .input = true });
            try out.append(a, .{ .bytes = "\">\n", .input = false });
            var tmp: std.ArrayList(u8) = .empty;
            try contentOf(a, &tmp, m);
            try appendMuseContent(&out, a, tmp.items);
            try out.append(a, .{ .bytes = "\n</tool_output><|eot|>", .input = false });
        } else if (std.mem.eql(u8, role, "assistant")) {
            var reasoning: ?[]const u8 = null;
            if (m.object.get("reasoning_content")) |rv2| {
                if (rv2 == .string and rv2.string.len != 0) reasoning = rv2.string;
            }
            if (reasoning == null) {
                if (m.object.get("reasoning")) |rv3| {
                    if (rv3 == .string and rv3.string.len != 0) reasoning = rv3.string;
                }
            }
            if (reasoning) |rs| {
                try out.append(a, .{ .bytes = "<|start|>assistant to=self<|message|>", .input = false });
                var esc: std.ArrayList(u8) = .empty;
                try appendEscMuse(&esc, a, rs);
                try out.append(a, .{ .bytes = esc.items, .input = true });
                try out.append(a, .{ .bytes = "<|eom|>", .input = false });
            }
            var body: std.ArrayList(u8) = .empty;
            try contentOf(a, &body, m);
            const calls_v = m.object.get("tool_calls") orelse std.json.Value.null;
            const has_calls = calls_v == .array and calls_v.array.items.len != 0;
            if (calls_v != .null and calls_v != .array) return error.UnsupportedTemplateFeature;
            if (has_calls) {
                if (body.items.len != 0) {
                    try out.append(a, .{ .bytes = "<|start|>assistant to=commentary<|message|>", .input = false });
                    try appendMuseContent(&out, a, body.items);
                    try out.append(a, .{ .bytes = "<|eom|>", .input = false });
                }
                const end_token: []const u8 = if (next_role != null and std.mem.eql(u8, next_role.?, role)) "<|eom|>" else "<|eot|>";
                for (calls_v.array.items, 0..) |tc, ci| {
                    if (tc != .object) return error.ExpectedFunction;
                    const fv = tc.object.get("function") orelse return error.ExpectedFunction;
                    if (fv != .object) return error.ExpectedFunction;
                    const nm = fv.object.get("name") orelse return error.ExpectedFunction;
                    if (nm != .string) return error.ExpectedFunction;
                    var hdr: std.ArrayList(u8) = .empty;
                    try museEscHeaderBuf(a, &hdr, nm.string);
                    try out.append(a, .{ .bytes = "<|start|>assistant to=", .input = false });
                    try out.append(a, .{ .bytes = hdr.items, .input = true });
                    try out.append(a, .{ .bytes = "<|message|>", .input = false });
                    const atem = try museRenderAtem(a, tc);
                    try out.append(a, .{ .bytes = atem, .input = false });
                    const term: []const u8 = if (ci + 1 == calls_v.array.items.len) end_token else "<|eom|>";
                    try out.append(a, .{ .bytes = term, .input = false });
                }
            } else if (body.items.len != 0 or reasoning == null) {
                var recipient: []const u8 = "user";
                if (m.object.get("recipient")) |recv| {
                    if (recv == .string and recv.string.len != 0) recipient = recv.string;
                }
                var end_turn = false;
                if (std.mem.eql(u8, recipient, "user")) {
                    end_turn = true;
                } else if (std.mem.eql(u8, recipient, "self") or std.mem.eql(u8, recipient, "commentary")) {
                    end_turn = false;
                } else if (m.object.get("end_turn")) |et| {
                    if (et == .bool) end_turn = et.bool;
                }
                var hdr: std.ArrayList(u8) = .empty;
                try museEscHeaderBuf(a, &hdr, recipient);
                try out.append(a, .{ .bytes = "<|start|>assistant to=", .input = false });
                try out.append(a, .{ .bytes = hdr.items, .input = true });
                try out.append(a, .{ .bytes = "<|message|>", .input = false });
                try appendMuseContent(&out, a, body.items);
                try out.append(a, .{ .bytes = if (end_turn) "<|eot|>" else "<|eom|>", .input = false });
            }
        } else {
            return error.UnsupportedTemplateFeature;
        }
    }
    if (add_gen) try out.append(a, .{ .bytes = "<|start|>assistant", .input = false });
    return out.items;
}

/// 用户/系统/工具内容里的 `<|patch|>` / `<|video|>` 是模板为图片/视频生成的
/// 占位符，不是用户原文；它们必须以 `input=false` 的片段进入分词器，才能被
/// 识别成单个特殊 token（用户原文里的 `<|` 已被 appendEscMuse 打断）。
fn appendMuseContent(out: *std.ArrayList(Part), a: Allocator, bytes: []const u8) !void {
    const markers = [_][]const u8{ "<|patch|>", "<|video|>" };
    var start: usize = 0;
    while (start < bytes.len) {
        var best: ?usize = null;
        var best_len: usize = 0;
        for (markers) |m| {
            if (std.mem.indexOfPos(u8, bytes, start, m)) |idx| {
                if (best == null or idx < best.?) {
                    best = idx;
                    best_len = m.len;
                }
            }
        }
        const idx = best orelse break;
        if (idx > start) try out.append(a, .{ .bytes = bytes[start..idx], .input = true });
        try out.append(a, .{ .bytes = bytes[idx .. idx + best_len], .input = false });
        start = idx + best_len;
    }
    if (start < bytes.len) try out.append(a, .{ .bytes = bytes[start..], .input = true });
}

/// 模板的 `esc`：`<|`、`<image>`、`<video>` 在用户文本里打断成带空格形式，防止
/// 被分词成特殊 token。
fn appendEscMuse(out: *std.ArrayList(u8), a: Allocator, s: []const u8) !void {
    var i: usize = 0;
    while (i < s.len) {
        if (i + 1 < s.len and s[i] == '<' and s[i + 1] == '|') {
            try out.appendSlice(a, "< |");
            i += 2;
        } else if (i + 7 <= s.len and std.mem.eql(u8, s[i .. i + 7], "<image>")) {
            try out.appendSlice(a, "< image>");
            i += 7;
        } else if (i + 7 <= s.len and std.mem.eql(u8, s[i .. i + 7], "<video>")) {
            try out.appendSlice(a, "< video>");
            i += 7;
        } else {
            try out.append(a, s[i]);
            i += 1;
        }
    }
}

test "Muse-Glimmer 简化模板：system 块、user/assistant 轮次与生成提示" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ctx = try std.json.parseFromSliceLeaky(std.json.Value, a,
        \\{"messages":[{"role":"user","content":"Hi <|start|>"}],"add_generation_prompt":true}
    , .{ .allocate = .alloc_always });
    const parts = try renderMuse(a, ctx, "");
    var b: std.ArrayList(u8) = .empty;
    for (parts) |p| try b.appendSlice(a, p.bytes);
    try std.testing.expect(std.mem.startsWith(u8, b.items, "<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nReasoning strength: 512."));
    try std.testing.expect(std.mem.indexOf(u8, b.items, "<|start|>user<|message|>Hi < |start|><|eot|><|start|>assistant") != null);
}

test "Muse-Glimmer 简化模板：工具定义、调用历史与按 tool_call_id 解析工具名" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ctx = try std.json.parseFromSliceLeaky(std.json.Value, a,
        \\{"messages":[
        \\{"role":"user","content":"查天气"},
        \\{"role":"assistant","content":"先查","reasoning_content":"需要工具","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":{"city":"杭州","days":2}}}]},
        \\{"role":"tool","tool_call_id":"c1","content":"晴"}],
        \\"tools":[{"type":"function","function":{"name":"get_weather","description":"查询天气","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}}}}}],
        \\"add_generation_prompt":true}
    , .{ .allocate = .alloc_always });
    const parts = try renderMuse(a, ctx, "");
    var out: std.ArrayList(u8) = .empty;
    for (parts) |p| try out.appendSlice(a, p.bytes);
    try std.testing.expect(std.mem.indexOf(u8, out.items, "// Function schemas\n{\"name\": \"get_weather\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.items, "# Valid recipients: \"self\", \"commentary\", \"[func_name] (e.g., get_weather)\", \"user\".") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.items, "<|start|>assistant to=commentary<|message|>先查<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">杭州</atem:parameter>\n<atem:parameter name=\"days\">2</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.items, "<|start|>tool get_weather<|message|><tool_output name=\"get_weather\">\n晴\n</tool_output><|eot|>") != null);
}

test "Muse-Glimmer 模板：图片占位符作为非输入片段保留为特殊 token" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ctx = try std.json.parseFromSliceLeaky(std.json.Value, a,
        \\{"messages":[{"role":"user","content":[{"type":"text","text":"看图"},{"type":"image"},{"type":"text","text":"<|patch|>说明"}]}],"add_generation_prompt":true}
    , .{ .allocate = .alloc_always });
    const parts = try renderMuse(a, ctx, "");
    var saw_marker = false;
    var saw_escaped = false;
    for (parts) |p| {
        if (std.mem.eql(u8, p.bytes, "<|patch|>") and !p.input) saw_marker = true;
        if (std.mem.eql(u8, p.bytes, "< |patch|>说明") and p.input) saw_escaped = true;
    }
    try std.testing.expect(saw_marker);
    try std.testing.expect(saw_escaped);
}
