const std = @import("std");
const sexpr = @import("sexpr.zig");
const data = @import("data_types.zig");

const Node = sexpr.Node;
const Text = []const u8;
const Allocator = std.mem.Allocator;
const Binding = struct { name: Text, typ: Text, mutable: bool };
const Names = std.StringHashMapUnmanaged(void);
const Signature = struct { params: []const Binding, result: Text, effects: data.Effects, fn_type: Text };
const Value = struct { typ: Text };
const Callee = struct { params: []const Text, result: Text, effects: data.Effects, name: Text };
const ErrorType = struct {
    tags: std.StringHashMapUnmanaged(void) = .empty,
    members: std.ArrayListUnmanaged(Text) = .empty,
    node: Node,
};
const Variant = struct { name: Text, payload: ?Text };
/// 用户定义的枚举是名义类型：规范名由声明顺序分配，不从结构推导。
const EnumType = struct {
    name: Text,
    typ: Text,
    variants: []Variant,
    node: Node,
};
/// 用户类型是模块局部的。记录声明是结构别名，枚举声明是名义类型。
const UserType = union(enum) { record: Text, enumeration: *EnumType };
const Tag = struct { owner: Text, name: Text };
/// 工具声明来自 (tool FN "description")，参数记录和结果类型决定 JSON schema。
const ToolDecl = struct { name: Text, description: Text, params: Text, result: Text };
const integers = .{ i8, i16, i32, i64, u8, u16, u32, u64, usize };
const unknown = "?";

pub const Visible = struct { name: Text, typ: Text, mutable: bool };
pub const FunctionInfo = struct { name: Text, params: []const Visible, result: Text, effects: data.Effects };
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
    /// 当前模块可见的用户类型名，供补全使用。
    types: []const Text = &.{},
    unresolved: bool = false,
    /// 已声明工具的清单 JSON；没有工具时为空。供字节码编译写入常量池。
    manifest: Text = "",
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
        same(op, "=") or same(op, "<") or same(op, ">") or same(op, "<=") or same(op, ">=") or
        same(op, "and") or same(op, "or") or same(op, "&") or same(op, "|") or same(op, "^") or
        same(op, "<<") or same(op, ">>");
}
fn tagged(n: Node, tag: Text) bool {
    return n.atom == null and n.children.len > 0 and same(n.children[0].atom orelse "", tag);
}
/// format、to_string 和 join 接受的标量：整数、浮点、布尔和字符串。
fn scalar(t: Text) bool {
    return integer(t) or data.isFloat(t) or same(t, "bool") or same(t, "RString");
}
fn isVec(t: Text) bool {
    return std.mem.startsWith(u8, t, "RVec(") and t.len > 5 and t[t.len - 1] == ')';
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
    effects: data.Effects = .{},
    types: std.StringHashMapUnmanaged(Text) = .empty,
    error_types: std.StringHashMapUnmanaged(ErrorType) = .empty,
    /// origin -> 类型名 -> 用户类型。模块局部解析依赖源文件来源。
    user_types: std.StringHashMapUnmanaged(std.StringHashMapUnmanaged(UserType)) = .empty,
    /// 规范枚举类型名 -> 声明；match 和相等比较按此判定。
    enums_by_typ: std.StringHashMapUnmanaged(*EnumType) = .empty,
    enum_count: usize = 0,
    records: data.Records = .{},
    fn_types: data.Functions = .{},
    /// 工具声明只允许出现在根模块；清单按声明顺序稳定输出。
    tools: std.ArrayList(ToolDecl) = .empty,
    manifest: Text = "",
    defer_body_check: ?usize = null,
    /// 部分模式接受尚未声明的错误类型名，等模块收尾时再由严格模式判定。
    partial: bool = false,
    /// 软检查子树不强制期望类型；用于尚未闭合的函数体末表达式。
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

    fn parseEffects(c: *Compiler, n: Node) !data.Effects {
        if (!tagged(n, "effects")) return c.fail(n, "expected effects", .{});
        var out: data.Effects = .{};
        for (n.children[1..]) |effect| {
            const name = effect.atom orelse return c.fail(effect, "unknown effect", .{});
            const one = data.Effects.fromName(name) orelse return c.fail(effect, "unknown effect", .{});
            if (out.covers(one)) return c.fail(effect, "duplicate {s} effect", .{name});
            out = out.merge(one);
        }
        return out;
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

    fn userType(c: *Compiler, origin: Text, name: Text) ?UserType {
        const scope = c.user_types.getPtr(origin) orelse return null;
        return scope.get(name);
    }

    fn putUserType(c: *Compiler, origin: Text, name: Text, typ: UserType) !void {
        const gop = try c.user_types.getOrPut(c.a, origin);
        if (!gop.found_existing) gop.value_ptr.* = .empty;
        try gop.value_ptr.put(c.a, name, typ);
    }

    /// 解析 Type.Variant 的所属枚举；用于构造和诊断未知变体。
    fn enumOwner(c: *Compiler, origin: Text, name: Text) ?*EnumType {
        const split = std.mem.lastIndexOfScalar(u8, name, '.') orelse return null;
        if (split == 0 or split + 1 == name.len) return null;
        if (std.mem.indexOfScalar(u8, name[split + 1 ..], '.') != null) return null;
        const found = c.userType(origin, name[0..split]) orelse return null;
        return switch (found) {
            .enumeration => |et| et,
            else => null,
        };
    }

    fn registerUserType(c: *Compiler, n: Node) !void {
        const p = n.children;
        if (c.partial and (p.len < 2 or p[1].hole)) return;
        if (p.len != 3) {
            if (c.partial) return;
            return c.fail(n, "type declaration requires a name and a definition", .{});
        }
        const name = try c.identifier(&p[1]);
        if (c.userType(n.origin, name) != null) return c.fail(p[1], "duplicate type '{s}'", .{name});
        if (c.error_types.contains(name)) return c.fail(p[1], "name '{s}' is already an error type", .{name});
        if (c.functions.contains(name)) return c.fail(p[1], "name '{s}' is already a function", .{name});
        const body = p[2];
        if (body.hole) return;
        if (tagged(body, "record")) {
            try c.putUserType(n.origin, name, .{ .record = (try c.record(body, body.children[1..], false)).typ });
        } else if (tagged(body, "enum")) {
            const rows = body.children[1..];
            if (rows.len == 0) {
                if (c.partial) return;
                return c.fail(body, "enum requires at least one variant", .{});
            }
            // 先登记名称，让载荷类型可以引用枚举自身，支持递归数据结构。
            const typ = try c.text("REnum{d}", .{c.enum_count});
            c.enum_count += 1;
            const et = try c.a.create(EnumType);
            et.* = .{ .name = name, .typ = typ, .variants = try c.a.alloc(Variant, rows.len), .node = n };
            try c.putUserType(n.origin, name, .{ .enumeration = et });
            try c.enums_by_typ.put(c.a, typ, et);
            for (rows, 0..) |row, i| {
                var variant: Text = undefined;
                var payload: ?Text = null;
                if (row.atom) |s| {
                    if (!sexpr.identifier(s)) return c.fail(row, "invalid enum variant '{s}'", .{s});
                    variant = s;
                } else if (row.children.len == 2 and row.children[0].atom != null) {
                    variant = row.children[0].atom.?;
                    if (!sexpr.identifier(variant)) return c.fail(row.children[0], "invalid enum variant '{s}'", .{variant});
                    if (row.children[1].hole) {
                        if (!c.partial) return c.fail(row.children[1], "expected a type", .{});
                        c.markUnresolved();
                    } else {
                        payload = try c.parseType(&row.children[1]);
                    }
                } else {
                    if (c.partial) return;
                    return c.fail(row, "expected enum variant or (Variant Type)", .{});
                }
                for (et.variants[0..i]) |prev| if (same(prev.name, variant))
                    return c.fail(row, "duplicate enum variant '{s}'", .{variant});
                et.variants[i] = .{ .name = variant, .payload = payload };
            }
        } else {
            if (c.partial) return;
            return c.fail(body, "expected (record ...) or (enum ...)", .{});
        }
        try c.declare(n.origin, name);
    }

    fn userTypeNames(c: *Compiler) ![]const Text {
        var out: std.ArrayList(Text) = .empty;
        var modules = c.user_types.valueIterator();
        while (modules.next()) |scope| {
            var names = scope.keyIterator();
            while (names.next()) |name| {
                var known = false;
                for (out.items) |seen| if (same(seen, name.*)) {
                    known = true;
                    break;
                };
                if (!known) try out.append(c.a, name.*);
            }
        }
        std.mem.sort(Text, out.items, {}, lessText);
        return out.toOwnedSlice(c.a);
    }

    /// 解析带引号的字符串字面量；工具描述不参与运行期代码，直接在清单里转义。
    fn decodeQuoted(c: *Compiler, n: Node) !Text {
        const s = n.atom orelse return c.fail(n, "expected a string literal", .{});
        if (s.len < 2 or s[0] != '"' or s[s.len - 1] != '"') return c.fail(n, "expected a string literal", .{});
        var out: std.ArrayList(u8) = .empty;
        var i: usize = 1;
        while (i + 1 < s.len) : (i += 1) {
            if (s[i] != '\\') {
                try out.append(c.a, s[i]);
                continue;
            }
            i += 1;
            if (i + 1 > s.len) return c.fail(n, "unterminated string escape", .{});
            try out.append(c.a, switch (s[i]) {
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                '"' => '"',
                '\\' => '\\',
                else => return c.fail(n, "unsupported string escape", .{}),
            });
        }
        if (!std.unicode.utf8ValidateSlice(out.items)) return c.fail(n, "invalid UTF-8 string", .{});
        return out.toOwnedSlice(c.a);
    }

    /// 工具参数和结果必须能稳定转成 JSON。枚举、函数和宿主能力句柄暂不支持。
    fn checkToolType(c: *Compiler, n: Node, typ: Text, depth: usize) anyerror!void {
        if (depth > 16) return c.fail(n, "tool type nesting is too deep", .{});
        if (integer(typ) or data.isFloat(typ) or same(typ, "bool") or same(typ, "RString") or same(typ, "Json") or same(typ, "unit")) return;
        if (data.element(typ)) |item| return c.checkToolType(n, item, depth + 1);
        if (data.resultParts(typ)) |parts| return c.checkToolType(n, parts.payload, depth + 1);
        if (c.records.fields.get(typ)) |fields| {
            for (fields) |field| try c.checkToolType(n, field.typ, depth + 1);
            return;
        }
        return c.fail(n, "tool cannot use type {s} in its JSON interface", .{typ});
    }

    fn integerBounds(typ: Text) ?[2]i128 {
        inline for (.{ i8, i16, i32, i64 }) |I| if (same(typ, @typeName(I))) return .{ std.math.minInt(I), std.math.maxInt(I) };
        inline for (.{ u8, u16, u32, u64, usize }) |I| if (same(typ, @typeName(I))) return .{ 0, std.math.maxInt(I) };
        return null;
    }

    fn appendJsonString(c: *Compiler, out: *std.ArrayList(u8), value: Text) !void {
        try out.append(c.a, '"');
        for (value) |ch| switch (ch) {
            '"' => try out.appendSlice(c.a, "\\\""),
            '\\' => try out.appendSlice(c.a, "\\\\"),
            '\n' => try out.appendSlice(c.a, "\\n"),
            '\r' => try out.appendSlice(c.a, "\\r"),
            '\t' => try out.appendSlice(c.a, "\\t"),
            0...8, 11...12, 14...0x1f => {
                var escaped: [6]u8 = undefined;
                try out.appendSlice(c.a, try std.fmt.bufPrint(&escaped, "\\u{x:0>4}", .{ch}));
            },
            else => try out.append(c.a, ch),
        };
        try out.append(c.a, '"');
    }

    fn schemaFor(c: *Compiler, out: *std.ArrayList(u8), typ: Text, depth: usize) !void {
        if (depth > 16) return error.InvalidSource;
        if (integerBounds(typ)) |bounds| {
            try out.appendSlice(c.a, "{\"type\":\"integer\",\"minimum\":");
            try out.print(c.a, "{d}", .{bounds[0]});
            try out.appendSlice(c.a, ",\"maximum\":");
            try out.print(c.a, "{d}", .{bounds[1]});
            try out.append(c.a, '}');
            return;
        }
        if (data.isFloat(typ)) return out.appendSlice(c.a, "{\"type\":\"number\"}");
        if (same(typ, "bool")) return out.appendSlice(c.a, "{\"type\":\"boolean\"}");
        if (same(typ, "RString") or same(typ, "[]const u8")) return out.appendSlice(c.a, "{\"type\":\"string\"}");
        if (same(typ, "Json")) return out.appendSlice(c.a, "{}");
        if (same(typ, "unit")) return out.appendSlice(c.a, "{\"type\":\"null\"}");
        if (data.element(typ)) |item| {
            try out.appendSlice(c.a, "{\"type\":\"array\",\"items\":");
            try c.schemaFor(out, item, depth + 1);
            try out.append(c.a, '}');
            return;
        }
        if (data.resultParts(typ)) |parts| {
            try out.appendSlice(c.a, "{\"type\":\"object\",\"properties\":{\"ok\":{\"type\":\"boolean\"},\"value\":");
            try c.schemaFor(out, parts.payload, depth + 1);
            try out.appendSlice(c.a, ",\"err\":{\"type\":\"string\"}},\"required\":[\"ok\"]}");
            return;
        }
        if (c.records.fields.get(typ)) |fields| {
            try out.appendSlice(c.a, "{\"type\":\"object\",\"properties\":{");
            for (fields, 0..) |field, i| {
                if (i > 0) try out.append(c.a, ',');
                try c.appendJsonString(out, field.name);
                try out.append(c.a, ':');
                try c.schemaFor(out, field.typ, depth + 1);
            }
            try out.appendSlice(c.a, "},\"required\":[");
            for (fields, 0..) |field, i| {
                if (i > 0) try out.append(c.a, ',');
                try c.appendJsonString(out, field.name);
            }
            try out.appendSlice(c.a, "],\"additionalProperties\":false}");
            return;
        }
        return error.InvalidSource;
    }

    fn registerTool(c: *Compiler, n: Node) !void {
        const p = n.children;
        if (c.partial and (p.len < 2 or p[1].hole)) return;
        if (p.len != 3) {
            if (c.partial) return;
            return c.fail(n, "tool declaration requires (tool function \"description\")", .{});
        }
        const name = try c.identifier(&p[1]);
        const sig = c.functions.get(name) orelse return c.fail(p[1], "unknown tool function '{s}'", .{name});
        if (sig.params.len != 1) return c.fail(p[1], "tool function '{s}' must take exactly one record parameter", .{name});
        const params = sig.params[0].typ;
        const fields = c.records.fields.get(params) orelse
            return c.fail(p[1], "tool function '{s}' parameter must be a record type", .{name});
        if (p[2].hole) {
            if (!c.partial) return c.fail(p[2], "expected a tool description", .{});
            return;
        }
        const description = try c.decodeQuoted(p[2]);
        if (description.len > 1024) return c.fail(p[2], "tool description is too long", .{});
        for (c.tools.items) |decl| if (same(decl.name, name))
            return c.fail(p[1], "duplicate tool '{s}'", .{name});
        for (fields) |field| try c.checkToolType(p[2], field.typ, 0);
        try c.checkToolType(p[2], sig.result, 0);
        try c.tools.append(c.a, .{ .name = name, .description = description, .params = params, .result = sig.result });
    }

    fn collectToolTypes(c: *Compiler, typ: Text, out: *std.ArrayList(Text), depth: usize) !void {
        if (depth > 16) return;
        if (c.records.fields.get(typ)) |fields| {
            for (out.items) |seen| if (same(seen, typ)) return;
            try out.append(c.a, typ);
            for (fields) |field| try c.collectToolTypes(field.typ, out, depth + 1);
            return;
        }
        if (data.element(typ)) |item| try c.collectToolTypes(item, out, depth + 1);
        if (data.resultParts(typ)) |parts| try c.collectToolTypes(parts.payload, out, depth + 1);
    }

    fn buildManifest(c: *Compiler) !void {
        if (c.tools.items.len == 0) return;
        var names: std.ArrayList(Text) = .empty;
        for (c.tools.items) |decl| {
            try c.collectToolTypes(decl.params, &names, 0);
            try c.collectToolTypes(decl.result, &names, 0);
        }
        std.mem.sort(Text, names.items, {}, lessText);
        var out: std.ArrayList(u8) = .empty;
        try out.appendSlice(c.a, "{\"version\":1,\"types\":{");
        for (names.items, 0..) |name, i| {
            if (i > 0) try out.append(c.a, ',');
            try c.appendJsonString(&out, name);
            try out.appendSlice(c.a, ":[");
            const fields = c.records.fields.get(name).?;
            for (fields, 0..) |field, j| {
                if (j > 0) try out.append(c.a, ',');
                try out.appendSlice(c.a, "{\"name\":");
                try c.appendJsonString(&out, field.name);
                try out.appendSlice(c.a, ",\"type\":");
                try c.appendJsonString(&out, field.typ);
                try out.append(c.a, '}');
            }
            try out.append(c.a, ']');
        }
        try out.appendSlice(c.a, "},\"tools\":[");
        for (c.tools.items, 0..) |decl, i| {
            if (i > 0) try out.append(c.a, ',');
            try out.appendSlice(c.a, "{\"name\":");
            try c.appendJsonString(&out, decl.name);
            try out.appendSlice(c.a, ",\"description\":");
            try c.appendJsonString(&out, decl.description);
            try out.appendSlice(c.a, ",\"params\":");
            try c.appendJsonString(&out, decl.params);
            try out.appendSlice(c.a, ",\"result\":");
            try c.appendJsonString(&out, decl.result);
            try out.appendSlice(c.a, ",\"input_schema\":");
            try c.schemaFor(&out, decl.params, 0);
            try out.append(c.a, '}');
        }
        try out.appendSlice(c.a, "]}");
        c.manifest = try out.toOwnedSlice(c.a);
    }

    fn parseType(c: *Compiler, n: *Node) anyerror!Text {
        if (n.hole) {
            try c.noteFocus(n.*, "type", null, "");
            return unknown;
        }
        const typ: Text = blk: {
            if (n.atom) |s| {
                if (integer(s) or data.isFloat(s) or same(s, "bool") or same(s, "IoReadCap") or same(s, "NetConn") or same(s, "NetListener") or same(s, "ProcHandle") or same(s, "StringBuilder") or same(s, "Json") or same(s, "unit")) break :blk s;
                if (same(s, "Error") or c.error_types.contains(s)) break :blk try c.a.dupe(u8, s);
                if (c.userType(n.origin, s)) |declared| break :blk switch (declared) {
                    .record => |typ| typ,
                    .enumeration => |et| et.typ,
                };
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
            if (tagged(n.*, "vec") and n.children.len == 2) {
                break :blk try c.text("RVec({s})", .{try c.parseType(&n.children[1])});
            }
            if (tagged(n.*, "record")) break :blk (try c.record(n.*, n.children[1..], false)).typ;
            if (tagged(n.*, "fn") and (n.children.len == 3 or n.children.len == 4)) {
                const list = n.children[1];
                if (list.atom != null) return c.fail(list, "expected function parameter type list", .{});
                const params = try c.a.alloc(Text, list.children.len);
                for (list.children, 0..) |*param, i| params[i] = try c.parseType(param);
                const result = try c.parseType(&n.children[2]);
                const effects = if (n.children.len == 4) try c.parseEffects(n.children[3]) else data.Effects.empty;
                break :blk try c.fn_types.intern(c.a, params, result, effects);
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
    fn procOutputType(c: *Compiler) !Text {
        const fields = try c.a.alloc(data.Field, 4);
        fields[0] = .{ .name = "code", .typ = "i32" };
        fields[1] = .{ .name = "signal", .typ = "i32" };
        fields[2] = .{ .name = "stderr", .typ = "RString" };
        fields[3] = .{ .name = "stdout", .typ = "RString" };
        return c.resultType(try c.records.intern(c.a, fields), "Error");
    }
    fn fsStatType(c: *Compiler) !Text {
        const fields = try c.a.alloc(data.Field, 3);
        fields[0] = .{ .name = "is_dir", .typ = "bool" };
        fields[1] = .{ .name = "is_file", .typ = "bool" };
        fields[2] = .{ .name = "size", .typ = "u64" };
        return c.resultType(try c.records.intern(c.a, fields), "Error");
    }

    fn procOptionsType(c: *Compiler) !Text {
        const fields = try c.a.alloc(data.Field, 3);
        fields[0] = .{ .name = "cwd", .typ = "RString" };
        fields[1] = .{ .name = "env", .typ = "[]const RString" };
        fields[2] = .{ .name = "stdin", .typ = "RString" };
        return c.records.intern(c.a, fields);
    }

    fn procSpawnOptionsType(c: *Compiler) !Text {
        const fields = try c.a.alloc(data.Field, 2);
        fields[0] = .{ .name = "cwd", .typ = "RString" };
        fields[1] = .{ .name = "env", .typ = "[]const RString" };
        return c.records.intern(c.a, fields);
    }

    fn procStatusType(c: *Compiler) !Text {
        const fields = try c.a.alloc(data.Field, 2);
        fields[0] = .{ .name = "code", .typ = "i32" };
        fields[1] = .{ .name = "signal", .typ = "i32" };
        return c.resultType(try c.records.intern(c.a, fields), "Error");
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
        if (c.userType(n.origin, name) != null) return c.fail(p[1], "name '{s}' is already a type", .{name});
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
        for ([_][]const u8{ "Denied", "Io", "Invalid", "EndOfInput", "NotFound" }) |tag| try et.tags.put(c.a, tag, {});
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
        // 固定长度数组可以只读地当作同元素切片使用；切片不能缩成固定数组。
        if (std.mem.startsWith(u8, expected, "[]const ")) {
            if (data.element(actual)) |ae| if (same(ae, expected["[]const ".len..])) return true;
        }
        const af = c.fn_types.get(actual) orelse return false;
        const ef = c.fn_types.get(expected) orelse return false;
        if (!ef.effects.covers(af.effects)) return false;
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
        return c.fn_types.intern(c.a, xf.params, xf.result, xf.effects.merge(yf.effects));
    }

    fn writeType(c: *Compiler, n: *Node, typ: Text) !void {
        const slot = try c.types.getOrPut(c.a, typ);
        if (!slot.found_existing) slot.value_ptr.* = typ;
        n.typ = slot.value_ptr.*;
    }

    fn expr(c: *Compiler, n: *Node, expected: ?Text) anyerror!Value {
        const value = try c.infer(n.*, expected);
        if (expected) |typ| if (!c.assignable(value.typ, typ))
            return c.fail(n.*, "expected {s}, got {s}", .{ typ, value.typ });
        try c.writeType(n, value.typ);
        return value;
    }

    /// 只推断并写回类型，不检查期望类型；用于需要自行判断类型关系的比较操作。
    fn exprNoCheck(c: *Compiler, n: *Node, expected: ?Text) anyerror!Value {
        const value = try c.infer(n.*, expected);
        try c.writeType(n, value.typ);
        return value;
    }

    /// 开放函数体的末表达式仍接收期望类型，但允许以声明（unit）收尾；
    /// 其内部表达式继续按普通规则检查。
    fn exprSoft(c: *Compiler, n: *Node, expected: ?Text) anyerror!Value {
        const value = try c.infer(n.*, expected);
        if (expected) |typ| if (!c.assignable(value.typ, typ) and !same(value.typ, "unit"))
            return c.fail(n.*, "expected {s}, got {s}", .{ typ, value.typ });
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
        return c.exprNoCheck(n, expected);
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

    fn enumConstruct(c: *Compiler, n: Node, et: *EnumType, name: Text) anyerror!Value {
        const dot = std.mem.lastIndexOfScalar(u8, name, '.').?;
        const variant_name = name[dot + 1 ..];
        var index: usize = 0;
        var found: ?Variant = null;
        for (et.variants, 0..) |variant, i| if (same(variant.name, variant_name)) {
            found = variant;
            index = i;
        };
        const variant = found orelse return c.fail(n.children[0], "unknown enum variant '{s}' for {s}", .{ variant_name, et.name });
        // 降级阶段按这两个标记识别枚举构造，避免与错误标签和包限定名混淆。
        n.children[0].opcode = 1;
        n.children[0].field_index = std.math.cast(u16, index) orelse return c.fail(n.children[0], "too many enum variants", .{});
        if (variant.payload) |payload| {
            if (n.children.len != 2) return c.fail(n, "variant {s}.{s} requires one payload", .{ et.name, variant_name });
            _ = try c.scopedExpr(&n.children[1], payload);
        } else if (n.children.len != 1) {
            return c.fail(n, "variant {s}.{s} takes no payload", .{ et.name, variant_name });
        }
        return .{ .typ = et.typ };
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

    fn informed(c: *Compiler, typ: Text) bool {
        _ = c;
        return !same(typ, unknown) and !same(typ, "never");
    }

    fn boolMatch(c: *Compiler, n: Node, expected: ?Text) anyerror!Value {
        const p = n.children;
        if (p.len != 4) return c.fail(n, "bool match requires exactly a true and a false arm", .{});
        p[0].opcode = 1;
        var typ: ?Text = null;
        for ([_][]const u8{ "true", "false" }) |tag| {
            var found = false;
            for (p[2..]) |arm| {
                if (!tagged(arm, tag)) continue;
                if (found) return c.fail(arm, "duplicate {s} arm", .{tag});
                found = true;
                if (arm.children.len != 2) return c.fail(arm, "expected ({s} expression)", .{tag});
                if (arm.children[1].hole) {
                    _ = try c.expr(&arm.children[1], expected);
                    c.markUnresolved();
                    continue;
                }
                const arm_typ = (try c.expr(&arm.children[1], expected orelse typ)).typ;
                typ = if (typ) |seen| try c.unify(n, seen, arm_typ) else arm_typ;
            }
            if (!found) return c.fail(n, "bool match is missing the {s} arm", .{tag});
        }
        return .{ .typ = typ orelse unknown };
    }

    fn enumMatch(c: *Compiler, n: Node, et: *EnumType, expected: ?Text) anyerror!Value {
        const p = n.children;
        if (p.len < 3) return c.fail(n, "enum match requires at least one arm", .{});
        p[0].opcode = 2;
        const seen = try c.a.alloc(bool, et.variants.len);
        @memset(seen, false);
        var typ: ?Text = null;
        var complete = true;
        for (p[2..]) |*arm| {
            if (arm.hole or arm.atom != null or arm.children.len == 0) {
                c.markUnresolved();
                complete = false;
                continue;
            }
            const variant_name = arm.children[0].atom orelse {
                c.markUnresolved();
                complete = false;
                continue;
            };
            var index: ?usize = null;
            for (et.variants, 0..) |variant, i| if (same(variant.name, variant_name)) {
                index = i;
            };
            const i = index orelse return c.fail(arm.children[0], "unknown enum variant '{s}' for {s}", .{ variant_name, et.name });
            if (seen[i]) return c.fail(arm.children[0], "duplicate arm for {s}.{s}", .{ et.name, variant_name });
            seen[i] = true;
            arm.field_index = std.math.cast(u16, i) orelse return c.fail(arm.*, "too many enum variants", .{});
            const variant = et.variants[i];
            var body_index: usize = 1;
            if (variant.payload != null) {
                if (arm.children.len != 3) return c.fail(arm.*, "expected ({s} name expression)", .{variant_name});
                if (arm.children[1].hole or arm.children[2].hole) {
                    c.markUnresolved();
                    complete = false;
                    continue;
                }
                body_index = 2;
            } else {
                if (arm.children.len != 2) return c.fail(arm.*, "expected ({s} expression)", .{variant_name});
                if (arm.children[1].hole) {
                    c.markUnresolved();
                    complete = false;
                    continue;
                }
            }
            const count = c.locals.items.len;
            defer c.locals.shrinkRetainingCapacity(count);
            if (variant.payload) |payload| _ = try c.bind(&arm.children[1], payload, false);
            const arm_typ = (try c.expr(&arm.children[body_index], expected orelse typ)).typ;
            if (informed(c, arm_typ) and typ == null) typ = arm_typ;
            if (typ) |seen_typ| typ = try c.unify(n, seen_typ, arm_typ);
        }
        if (complete and !c.partial) {
            for (et.variants, 0..) |variant, i| if (!seen[i])
                return c.fail(n, "enum match is missing variant {s}.{s}", .{ et.name, variant.name });
        } else if (!complete) {
            c.markUnresolved();
        }
        return .{ .typ = typ orelse unknown };
    }

    fn looseMatch(c: *Compiler, n: Node, expected: ?Text) anyerror!Value {
        if (n.children.len < 3) return .{ .typ = unknown };
        for (n.children[2..]) |*arm| {
            if (arm.hole or arm.atom != null or arm.children.len == 0) continue;
            const count = c.locals.items.len;
            defer c.locals.shrinkRetainingCapacity(count);
            // 结果臂和带载荷的枚举臂都有绑定；布尔臂没有。
            if (arm.children.len == 3 and !arm.children[1].hole) {
                const tag = arm.children[0].atom orelse "";
                if (!same(tag, "true") and !same(tag, "false")) {
                    if (arm.children[1].atom) |name|
                        try c.locals.append(c.a, .{ .name = name, .typ = unknown, .mutable = false });
                }
            }
            _ = try c.expr(&arm.children[arm.children.len - 1], expected);
        }
        return .{ .typ = unknown };
    }

    fn matchExpr(c: *Compiler, n: Node, expected: ?Text) anyerror!Value {
        const p = n.children;
        if (p.len < 3) {
            if (c.partial) return c.looseMatch(n, expected);
            return c.fail(n, "invalid match operand count", .{});
        }
        if (p[1].hole) {
            _ = try c.scopedExpr(&p[1], null);
            return .{ .typ = unknown };
        }
        const value = try c.scopedExpr(&p[1], null);
        if (same(value.typ, unknown)) return c.looseMatch(n, expected);
        if (c.enums_by_typ.get(value.typ)) |et| return c.enumMatch(n, et, expected);
        if (same(value.typ, "bool")) {
            if (p.len != 4 and c.partial) return c.looseMatch(n, expected);
            return c.boolMatch(n, expected);
        }
        if (p.len != 4) {
            if (c.partial) return c.looseMatch(n, expected);
            return c.fail(n, "invalid match operand count", .{});
        }
        if (p[2].hole or p[3].hole) return c.looseMatch(n, expected);
        const parts = data.resultParts(value.typ) orelse return c.fail(p[1], "match requires a result, enum or bool", .{});
        // 没有外部期望类型时，用 ok 分支的类型约束 err 分支，让错误码字面量可以推断。
        const yes = try c.matchArm(p[2], "ok", parts.payload, expected);
        const armExpected = expected orelse if (informed(c, yes)) yes else null;
        const no = try c.matchArm(p[3], "err", parts.err, armExpected);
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
        for (fields, 0..) |field, i| if (same(key, field.name)) {
            p[2].field_index = std.math.cast(u16, i) orelse return c.fail(p[2], "too many record fields", .{});
            return .{ .typ = field.typ };
        };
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
        const logical = same(op, "and") or same(op, "or");
        if (logical) {
            if (p[1].hole or p[2].hole) {
                if (!p[1].hole) _ = try c.scopedExpr(&p[1], "bool");
                if (!p[2].hole) _ = try c.scopedExpr(&p[2], "bool");
                return .{ .typ = "bool" };
            }
            const left_bool = try c.scopedExpr(&p[1], "bool");
            if (!same(left_bool.typ, unknown) and !same(left_bool.typ, "bool"))
                return c.fail(p[1], "{s} requires bool operands", .{op});
            _ = try c.scopedExpr(&p[2], "bool");
            return .{ .typ = "bool" };
        }
        const bitwise = same(op, "&") or same(op, "|") or same(op, "^") or same(op, "<<") or same(op, ">>");
        const arithmetic = same(op, "+") or same(op, "-") or same(op, "*") or same(op, "/") or same(op, "%") or bitwise;
        const equality = same(op, "=");
        if (p[1].hole or p[2].hole) {
            if (!p[1].hole) _ = try c.scopedExpr(&p[1], null);
            if (!p[2].hole) _ = try c.scopedExpr(&p[2], null);
            return .{ .typ = if (arithmetic) expected orelse unknown else "bool" };
        }
        const left = try c.scopedExpr(&p[1], if (arithmetic and expected != null and integer(expected.?)) expected else null);
        if (same(left.typ, unknown)) return .{ .typ = if (arithmetic) unknown else "bool" };
        const left_enum = c.enums_by_typ.get(left.typ);
        if (!integer(left.typ) and !data.isFloat(left.typ) and
            !(equality and (same(left.typ, "bool") or c.isErrorType(left.typ) or left_enum != null)))
            return c.fail(p[1], "invalid operand type {s} for {s}", .{ left.typ, op });
        if (equality and left_enum != null) {
            for (left_enum.?.variants) |variant| if (variant.payload != null)
                return c.fail(p[1], "cannot compare {s} with = because it carries payloads; use match", .{left_enum.?.name});
            _ = try c.scopedExpr(&p[2], left.typ);
        } else if (equality and c.isErrorType(left.typ)) {
            const right = try c.scopedSoft(&p[2], left.typ);
            if (!same(right.typ, unknown) and (!c.isErrorType(right.typ) or (!same(right.typ, left.typ) and !c.directMember(left.typ, right.typ))))
                return c.fail(p[2], "cannot compare {s} with {s}", .{ left.typ, right.typ });
        } else {
            _ = try c.scopedExpr(&p[2], left.typ);
        }
        if ((same(op, "%") or bitwise) and !integer(left.typ)) return c.fail(p[1], "{s} requires integer operands", .{op});
        return .{ .typ = if (arithmetic) left.typ else "bool" };
    }

    fn callee(c: *Compiler, head_node: *Node) !Callee {
        if (head_node.atom) |name| {
            if (c.lookup(name)) |binding| {
                const ft = c.fn_types.get(binding.typ) orelse return c.fail(head_node.*, "value '{s}' is not a function", .{name});
                return .{ .params = ft.params, .result = ft.result, .effects = ft.effects, .name = name };
            }
            if (c.functions.get(name)) |sig| {
                const types = try c.a.alloc(Text, sig.params.len);
                for (sig.params, 0..) |binding, i| types[i] = binding.typ;
                return .{ .params = types, .result = sig.result, .effects = sig.effects, .name = name };
            }
            return c.fail(head_node.*, "unknown function or value '{s}'", .{name});
        }
        const value = try c.expr(head_node, null);
        const ft = c.fn_types.get(value.typ) orelse return c.fail(head_node.*, "expression is not a function", .{});
        return .{ .params = ft.params, .result = ft.result, .effects = ft.effects, .name = "" };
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
        if (!c.effects.covers(target.effects)) {
            const missing = c.effects.firstMissing(target.effects) orelse "unknown";
            return c.fail(n, "call to '{s}' requires effect {s}", .{ if (target.name.len > 0) target.name else "expression", missing });
        }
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
            if (c.enumOwner(n.origin, op)) |et| return c.enumConstruct(n, et, op);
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
            if (same(op, "vec_new") and p.len == 2) {
                if (p[1].hole) return .{ .typ = unknown };
                const typ = try c.parseType(&p[1]);
                return .{ .typ = try c.text("RVec({s})", .{typ}) };
            }
            if (same(op, "vec_of") and p.len >= 2) {
                if (p[1].hole) return .{ .typ = unknown };
                const typ = try c.parseType(&p[1]);
                for (p[2..]) |*item| _ = try c.scopedExpr(item, typ);
                return .{ .typ = try c.text("RVec({s})", .{typ}) };
            }
            if (same(op, "vec_push") and p.len == 3) {
                if (p[1].hole or p[2].hole) return .{ .typ = "unit" };
                const seq = try c.scopedExpr(&p[1], null);
                if (same(seq.typ, unknown)) {
                    _ = try c.scopedExpr(&p[2], null);
                    return .{ .typ = "unit" };
                }
                if (!isVec(seq.typ)) return c.fail(p[1], "vec_push requires a vec", .{});
                _ = try c.scopedExpr(&p[2], data.element(seq.typ).?);
                return .{ .typ = "unit" };
            }
            if (same(op, "vec_set") and p.len == 4) {
                if (p[1].hole or p[2].hole or p[3].hole) return .{ .typ = "unit" };
                const seq = try c.scopedExpr(&p[1], null);
                if (same(seq.typ, unknown)) {
                    _ = try c.scopedExpr(&p[2], "usize");
                    _ = try c.scopedExpr(&p[3], null);
                    return .{ .typ = "unit" };
                }
                if (!isVec(seq.typ)) return c.fail(p[1], "vec_set requires a vec", .{});
                _ = try c.scopedExpr(&p[2], "usize");
                _ = try c.scopedExpr(&p[3], data.element(seq.typ).?);
                return .{ .typ = "unit" };
            }
            if (same(op, "vec_pop") and p.len == 2) {
                if (p[1].hole) return .{ .typ = unknown };
                const seq = try c.scopedExpr(&p[1], null);
                if (same(seq.typ, unknown)) return .{ .typ = unknown };
                if (!isVec(seq.typ)) return c.fail(p[1], "vec_pop requires a vec", .{});
                return .{ .typ = try c.resultType(data.element(seq.typ).?, "Error") };
            }
            if (same(op, "vec_clear") and p.len == 2) {
                if (p[1].hole) return .{ .typ = "unit" };
                const seq = try c.scopedExpr(&p[1], null);
                if (!same(seq.typ, unknown) and !isVec(seq.typ)) return c.fail(p[1], "vec_clear requires a vec", .{});
                return .{ .typ = "unit" };
            }
            if (same(op, "sb_new") and p.len == 1) return .{ .typ = "StringBuilder" };
            if ((same(op, "sb_append") and p.len == 3) or (same(op, "sb_append_byte") and p.len == 3)) {
                if (!p[1].hole) _ = try c.scopedExpr(&p[1], "StringBuilder");
                if (!p[2].hole) _ = try c.scopedExpr(&p[2], if (same(op, "sb_append")) "RString" else "u8");
                return .{ .typ = "unit" };
            }
            if (same(op, "sb_build") and p.len == 2) {
                if (!p[1].hole) _ = try c.scopedExpr(&p[1], "StringBuilder");
                return .{ .typ = "RString" };
            }
            if (same(op, "sb_len") and p.len == 2) {
                if (!p[1].hole) _ = try c.scopedExpr(&p[1], "StringBuilder");
                return .{ .typ = "usize" };
            }
            if (same(op, "format") and p.len >= 2) {
                if (!p[1].hole) _ = try c.scopedExpr(&p[1], "RString");
                for (p[2..]) |*arg| {
                    if (arg.hole) continue;
                    const value = try c.scopedExpr(arg, null);
                    if (!same(value.typ, unknown) and !scalar(value.typ))
                        return c.fail(arg.*, "format argument must be an integer, float, bool or string", .{});
                }
                return .{ .typ = "RString" };
            }
            if (same(op, "text_join") and p.len == 3) {
                if (!p[1].hole) _ = try c.scopedExpr(&p[1], "RString");
                if (!p[2].hole) {
                    const seq = try c.scopedExpr(&p[2], null);
                    if (!same(seq.typ, unknown)) {
                        const item = data.element(seq.typ) orelse return c.fail(p[2], "join requires a slice or array of strings", .{});
                        if (!same(item, "RString")) return c.fail(p[2], "join requires strings", .{});
                    }
                }
                return .{ .typ = "RString" };
            }
            if (same(op, "to_string") and p.len == 2) {
                if (!p[1].hole) {
                    const value = try c.scopedExpr(&p[1], null);
                    if (!same(value.typ, unknown) and !scalar(value.typ) and !same(value.typ, "Json"))
                        return c.fail(p[1], "to_string requires a scalar or Json value", .{});
                }
                return .{ .typ = "RString" };
            }
            if (same(op, "json_parse") and p.len == 2) {
                if (!p[1].hole) _ = try c.scopedExpr(&p[1], "RString");
                return .{ .typ = try c.resultType("Json", "Error") };
            }
            if (same(op, "json_serialize") and p.len == 2) {
                if (!p[1].hole) _ = try c.scopedExpr(&p[1], "Json");
                return .{ .typ = "RString" };
            }
            if (same(op, "json_type") and p.len == 2) {
                if (!p[1].hole) _ = try c.scopedExpr(&p[1], "Json");
                return .{ .typ = "RString" };
            }
            if ((same(op, "json_get") and p.len == 3)) {
                if (!p[1].hole) _ = try c.scopedExpr(&p[1], "Json");
                if (!p[2].hole) _ = try c.scopedExpr(&p[2], "RString");
                return .{ .typ = try c.resultType("Json", "Error") };
            }
            if (same(op, "json_index") and p.len == 3) {
                if (!p[1].hole) _ = try c.scopedExpr(&p[1], "Json");
                if (!p[2].hole) _ = try c.scopedExpr(&p[2], "usize");
                return .{ .typ = try c.resultType("Json", "Error") };
            }
            if (same(op, "json_len") and p.len == 2) {
                if (!p[1].hole) _ = try c.scopedExpr(&p[1], "Json");
                return .{ .typ = "usize" };
            }
            if (same(op, "json_as_string") and p.len == 2) {
                if (!p[1].hole) _ = try c.scopedExpr(&p[1], "Json");
                return .{ .typ = try c.resultType("RString", "Error") };
            }
            if (same(op, "json_as_int") and p.len == 2) {
                if (!p[1].hole) _ = try c.scopedExpr(&p[1], "Json");
                return .{ .typ = try c.resultType("i64", "Error") };
            }
            if (same(op, "json_as_float") and p.len == 2) {
                if (!p[1].hole) _ = try c.scopedExpr(&p[1], "Json");
                return .{ .typ = try c.resultType("f64", "Error") };
            }
            if (same(op, "json_as_bool") and p.len == 2) {
                if (!p[1].hole) _ = try c.scopedExpr(&p[1], "Json");
                return .{ .typ = try c.resultType("bool", "Error") };
            }
            if (same(op, "json_null") and p.len == 1) return .{ .typ = "Json" };
            if (same(op, "json_of_string") and p.len == 2) {
                if (!p[1].hole) _ = try c.scopedExpr(&p[1], "RString");
                return .{ .typ = "Json" };
            }
            if (same(op, "json_of_int") and p.len == 2) {
                if (!p[1].hole) {
                    const value = try c.scopedExpr(&p[1], null);
                    if (!same(value.typ, unknown) and !integer(value.typ)) return c.fail(p[1], "json_of_int requires an integer", .{});
                }
                return .{ .typ = "Json" };
            }
            if (same(op, "json_of_float") and p.len == 2) {
                if (!p[1].hole) {
                    const value = try c.scopedExpr(&p[1], null);
                    if (!same(value.typ, unknown) and !data.isFloat(value.typ)) return c.fail(p[1], "json_of_float requires a float", .{});
                }
                return .{ .typ = "Json" };
            }
            if (same(op, "json_of_bool") and p.len == 2) {
                if (!p[1].hole) _ = try c.scopedExpr(&p[1], "bool");
                return .{ .typ = "Json" };
            }
            if (same(op, "json_array") and p.len >= 1) {
                for (p[1..]) |*item| {
                    if (!item.hole) _ = try c.scopedExpr(item, "Json");
                }
                return .{ .typ = "Json" };
            }
            if (same(op, "json_object") and p.len >= 1) {
                if ((p.len - 1) % 2 != 0) return c.fail(n, "json_object requires key value pairs", .{});
                var i: usize = 1;
                while (i < p.len) : (i += 2) {
                    if (!p[i].hole) _ = try c.scopedExpr(&p[i], "RString");
                    if (!p[i + 1].hole) _ = try c.scopedExpr(&p[i + 1], "Json");
                }
                return .{ .typ = "Json" };
            }
            if (same(op, "json_validate") and p.len == 3) {
                if (!p[1].hole) _ = try c.scopedExpr(&p[1], "RString");
                if (!p[2].hole) _ = try c.scopedExpr(&p[2], "Json");
                return .{ .typ = try c.resultType("unit", "Error") };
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
                if (!c.effects.io_read) return c.fail(n, "read_byte requires effect io.read", .{});
                _ = try c.scopedExpr(&p[1], "IoReadCap");
                return .{ .typ = try c.resultType("u8", "Error") };
            }
            if ((same(op, "write_out") or same(op, "write_err")) and p.len == 2) {
                const result = try c.resultType("unit", "Error");
                if (p[1].hole) {
                    _ = try c.scopedExpr(&p[1], "RString");
                    return .{ .typ = result };
                }
                if (!c.effects.io_write) return c.fail(n, "{s} requires effect io.write", .{op});
                _ = try c.scopedExpr(&p[1], "RString");
                return .{ .typ = result };
            }
            if (same(op, "clock_mono_ns") and p.len == 1) {
                if (!c.effects.clock_read) return c.fail(n, "clock_mono_ns requires effect clock.read", .{});
                return .{ .typ = try c.resultType("u64", "Error") };
            }
            if (same(op, "clock_wall_ns") and p.len == 1) {
                if (!c.effects.clock_read) return c.fail(n, "clock_wall_ns requires effect clock.read", .{});
                return .{ .typ = try c.resultType("u64", "Error") };
            }
            if (same(op, "random_u64") and p.len == 1) {
                if (!c.effects.random_read) return c.fail(n, "random_u64 requires effect random.read", .{});
                return .{ .typ = try c.resultType("u64", "Error") };
            }
            if (same(op, "fs_read_text") and p.len == 2) {
                if (p[1].hole) {
                    _ = try c.scopedExpr(&p[1], "RString");
                    return .{ .typ = try c.resultType("RString", "Error") };
                }
                if (!c.effects.file_read) return c.fail(n, "fs_read_text requires effect file.read", .{});
                _ = try c.scopedExpr(&p[1], "RString");
                return .{ .typ = try c.resultType("RString", "Error") };
            }
            if (same(op, "fs_read_bytes") and p.len == 2) {
                if (p[1].hole) {
                    _ = try c.scopedExpr(&p[1], "RString");
                    return .{ .typ = try c.resultType("[]const u8", "Error") };
                }
                if (!c.effects.file_read) return c.fail(n, "fs_read_bytes requires effect file.read", .{});
                _ = try c.scopedExpr(&p[1], "RString");
                return .{ .typ = try c.resultType("[]const u8", "Error") };
            }
            if ((same(op, "fs_write") or same(op, "fs_append")) and p.len == 3) {
                if (!c.effects.file_write and !p[1].hole and !p[2].hole) return c.fail(n, "{s} requires effect file.write", .{op});
                _ = try c.scopedExpr(&p[1], "RString");
                const payload = try c.scopedExpr(&p[2], null);
                if (!c.assignable(payload.typ, "RString") and !c.assignable(payload.typ, "[]const u8")) return c.fail(p[2], "expected string or byte slice", .{});
                return .{ .typ = try c.resultType("unit", "Error") };
            }
            if (same(op, "fs_remove") and p.len == 2) {
                if (!c.effects.file_write and !p[1].hole) return c.fail(n, "fs_remove requires effect file.write", .{});
                _ = try c.scopedExpr(&p[1], "RString");
                return .{ .typ = try c.resultType("unit", "Error") };
            }
            if (same(op, "fs_rename") and p.len == 3) {
                if (!c.effects.file_write and !p[1].hole and !p[2].hole) return c.fail(n, "fs_rename requires effect file.write", .{});
                _ = try c.scopedExpr(&p[1], "RString");
                _ = try c.scopedExpr(&p[2], "RString");
                return .{ .typ = try c.resultType("unit", "Error") };
            }
            if (same(op, "fs_list") and p.len == 2) {
                if (!c.effects.file_read and !p[1].hole) return c.fail(n, "fs_list requires effect file.read", .{});
                _ = try c.scopedExpr(&p[1], "RString");
                return .{ .typ = try c.resultType("[]const RString", "Error") };
            }
            if (same(op, "fs_cwd") and p.len == 1) {
                if (!c.effects.file_read) return c.fail(n, "fs_cwd requires effect file.read", .{});
                return .{ .typ = try c.resultType("RString", "Error") };
            }
            if (same(op, "fs_exists") and p.len == 2) {
                if (!c.effects.file_read and !p[1].hole) return c.fail(n, "fs_exists requires effect file.read", .{});
                _ = try c.scopedExpr(&p[1], "RString");
                return .{ .typ = try c.resultType("bool", "Error") };
            }
            if (same(op, "fs_mkdir") and p.len == 2) {
                if (!c.effects.file_write and !p[1].hole) return c.fail(n, "fs_mkdir requires effect file.write", .{});
                _ = try c.scopedExpr(&p[1], "RString");
                return .{ .typ = try c.resultType("unit", "Error") };
            }
            if (same(op, "fs_stat") and p.len == 2) {
                if (!c.effects.file_read and !p[1].hole) return c.fail(n, "fs_stat requires effect file.read", .{});
                _ = try c.scopedExpr(&p[1], "RString");
                return .{ .typ = try c.fsStatType() };
            }
            if ((same(op, "proc_run") and p.len == 3) or (same(op, "proc_run_with") and p.len == 4)) {
                if (!c.effects.process_exec and !p[1].hole) return c.fail(n, "{s} requires effect process.exec", .{op});
                _ = try c.scopedExpr(&p[1], "RString");
                _ = try c.scopedExpr(&p[2], "[]const RString");
                if (p.len == 4) _ = try c.scopedExpr(&p[3], try c.procOptionsType());
                return .{ .typ = try c.procOutputType() };
            }
            if (same(op, "proc_spawn") and p.len == 4) {
                if (!c.effects.process_exec and !p[1].hole) return c.fail(n, "proc_spawn requires effect process.exec", .{});
                _ = try c.scopedExpr(&p[1], "RString");
                _ = try c.scopedExpr(&p[2], "[]const RString");
                _ = try c.scopedExpr(&p[3], try c.procSpawnOptionsType());
                return .{ .typ = try c.resultType("ProcHandle", "Error") };
            }
            if ((same(op, "proc_read_out") or same(op, "proc_read_err")) and p.len == 3) {
                if (!c.effects.process_exec and !p[1].hole) return c.fail(n, "{s} requires effect process.exec", .{op});
                _ = try c.scopedExpr(&p[1], "ProcHandle");
                _ = try c.scopedExpr(&p[2], "usize");
                return .{ .typ = try c.resultType("[]const u8", "Error") };
            }
            if (same(op, "proc_write_in") and p.len == 3) {
                if (!c.effects.process_exec and !p[1].hole and !p[2].hole) return c.fail(n, "proc_write_in requires effect process.exec", .{});
                _ = try c.scopedExpr(&p[1], "ProcHandle");
                const payload = try c.scopedExpr(&p[2], null);
                if (!c.assignable(payload.typ, "RString") and !c.assignable(payload.typ, "[]const u8")) return c.fail(p[2], "expected string or byte slice", .{});
                return .{ .typ = try c.resultType("unit", "Error") };
            }
            if (same(op, "proc_wait") and p.len == 2) {
                if (!c.effects.process_exec and !p[1].hole) return c.fail(n, "proc_wait requires effect process.exec", .{});
                _ = try c.scopedExpr(&p[1], "ProcHandle");
                return .{ .typ = try c.procStatusType() };
            }
            if ((same(op, "proc_kill") or same(op, "proc_close")) and p.len == 2) {
                if (!c.effects.process_exec and !p[1].hole) return c.fail(n, "{s} requires effect process.exec", .{op});
                _ = try c.scopedExpr(&p[1], "ProcHandle");
                return .{ .typ = try c.resultType("unit", "Error") };
            }
            if (same(op, "net_connect") and p.len == 3) {
                if (!c.effects.net_connect and !p[1].hole) return c.fail(n, "net_connect requires effect net.connect", .{});
                _ = try c.scopedExpr(&p[1], "RString");
                _ = try c.scopedExpr(&p[2], "u16");
                return .{ .typ = try c.resultType("NetConn", "Error") };
            }
            if (same(op, "net_dns") and p.len == 2) {
                if (!c.effects.net_connect and !p[1].hole) return c.fail(n, "net_dns requires effect net.connect", .{});
                _ = try c.scopedExpr(&p[1], "RString");
                return .{ .typ = try c.resultType("[]const RString", "Error") };
            }
            if (same(op, "net_read") and p.len == 3) {
                if (!c.effects.net_connect and !p[1].hole) return c.fail(n, "net_read requires effect net.connect", .{});
                _ = try c.scopedExpr(&p[1], "NetConn");
                _ = try c.scopedExpr(&p[2], "usize");
                return .{ .typ = try c.resultType("[]const u8", "Error") };
            }
            if (same(op, "net_write") and p.len == 3) {
                if (!c.effects.net_connect and !p[1].hole and !p[2].hole) return c.fail(n, "net_write requires effect net.connect", .{});
                _ = try c.scopedExpr(&p[1], "NetConn");
                const payload = try c.scopedExpr(&p[2], null);
                if (!c.assignable(payload.typ, "RString") and !c.assignable(payload.typ, "[]const u8")) return c.fail(p[2], "expected string or byte slice", .{});
                return .{ .typ = try c.resultType("unit", "Error") };
            }
            if (same(op, "net_close") and p.len == 2) {
                if (!c.effects.net_connect and !p[1].hole) return c.fail(n, "net_close requires effect net.connect", .{});
                _ = try c.scopedExpr(&p[1], "NetConn");
                return .{ .typ = try c.resultType("unit", "Error") };
            }
            if (same(op, "net_listen") and p.len == 3) {
                if (!c.effects.net_listen and !p[1].hole) return c.fail(n, "net_listen requires effect net.listen", .{});
                _ = try c.scopedExpr(&p[1], "RString");
                _ = try c.scopedExpr(&p[2], "u16");
                return .{ .typ = try c.resultType("NetListener", "Error") };
            }
            if (same(op, "net_accept") and p.len == 2) {
                if (!c.effects.net_listen and !p[1].hole) return c.fail(n, "net_accept requires effect net.listen", .{});
                _ = try c.scopedExpr(&p[1], "NetListener");
                return .{ .typ = try c.resultType("NetConn", "Error") };
            }
            if (same(op, "stdin_cap") and p.len == 1) {
                if (!c.effects.io_read) return c.fail(n, "stdin_cap requires effect io.read", .{});
                return .{ .typ = "IoReadCap" };
            }
            if (same(op, "host_args") and p.len == 1) {
                if (!c.effects.env_read) return c.fail(n, "host_args requires effect env.read", .{});
                return .{ .typ = "[]const RString" };
            }
            if (same(op, "host_env") and p.len == 2) {
                const result = try c.resultType("RString", "Error");
                if (p[1].hole) {
                    _ = try c.scopedExpr(&p[1], "RString");
                    return .{ .typ = result };
                }
                if (!c.effects.env_read) return c.fail(n, "host_env requires effect env.read", .{});
                _ = try c.scopedExpr(&p[1], "RString");
                return .{ .typ = result };
            }
            if (same(op, "tool_list") and p.len == 1) {
                if (!c.effects.tool_call) return c.fail(n, "tool_list requires effect tool.call", .{});
                return .{ .typ = "Json" };
            }
            if (same(op, "tool_call") and p.len == 3) {
                const result = try c.resultType("Json", "Error");
                if (!p[1].hole) _ = try c.scopedExpr(&p[1], "RString");
                if (!p[2].hole) _ = try c.scopedExpr(&p[2], "Json");
                if ((p[1].hole or p[2].hole) and c.partial) {
                    c.markUnresolved();
                    return .{ .typ = result };
                }
                if (!c.effects.tool_call) return c.fail(n, "tool_call requires effect tool.call", .{});
                return .{ .typ = result };
            }
            if (same(op, "tool_call") or same(op, "tool_list")) return c.fail(n, "invalid tool operand count", .{});
            if (same(op, "not") and p.len == 2) {
                if (p[1].hole) return .{ .typ = "bool" };
                const operand = try c.scopedExpr(&p[1], "bool");
                if (!same(operand.typ, unknown) and !same(operand.typ, "bool"))
                    return c.fail(p[1], "not requires a bool operand", .{});
                return .{ .typ = "bool" };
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
        if (c.userType(n.origin, name) != null) return c.fail(p[1], "name '{s}' is already a type", .{name});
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
        c.effects = if (has_effects) try c.parseEffects(p[4]) else .{};
        const params = try c.a.dupe(Binding, c.locals.items);
        const param_types = try c.a.alloc(Text, params.len);
        for (params, 0..) |binding, i| param_types[i] = binding.typ;
        const fn_type = try c.fn_types.intern(c.a, param_types, c.result, c.effects);
        try c.functions.put(c.a, name, .{ .params = params, .result = c.result, .effects = c.effects, .fn_type = fn_type });
        if (c.skip_closed_bodies and (c.open_body == null or n.offset != c.open_body.?)) return;
        const body_start: usize = if (has_effects) 5 else 4;
        const deferred = if (c.defer_body_check) |offset| offset == n.offset else false;
        const body = p[body_start..];
        if (deferred) {
            // 正在输入的函数体可能还会追加表达式；末表达式仍接收期望类型，但不强制校验结果。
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
            if (!tagged(declaration, "errtype") and !tagged(declaration, "fn") and !tagged(declaration, "type") and !tagged(declaration, "tool")) {
                if (c.partial) continue;
                return c.fail(declaration, "expected fn, errtype, type, tool or import declaration", .{});
            }
        }
        // 错误类型先于用户类型登记，记录字段和枚举载荷才能引用稍后声明的错误类型。
        for (n.children[2..]) |declaration| {
            if (tagged(declaration, "type")) try c.registerUserType(declaration);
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
        for (n.children[2..]) |declaration| {
            if (tagged(declaration, "tool")) try c.registerTool(declaration);
        }
        try c.buildManifest();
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

/// 编译前验证：除类型外还返回工具清单 JSON。清单在调用者的 arena 中，
/// 字节码编译器把它写进常量池，加载后的程序仍然能自描述。
pub fn validateForCompile(a: Allocator, root: Node, diag: *Text, manifest: *Text) !void {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var detail: Text = "";
    diag.* = "";
    manifest.* = "";
    const snap = check(arena.allocator(), root, false, null, null, false, &detail) catch |err| {
        diag.* = try a.dupe(u8, detail);
        return err;
    };
    manifest.* = try a.dupe(u8, snap.manifest);
    var tree = root;
    try persistTypes(a, &tree);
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
        .types = try c.userTypeNames(),
        .manifest = c.manifest,
    };
    const function_out = try c.a.alloc(FunctionInfo, c.functions.count());
    var fi: usize = 0;
    var functions = c.functions.iterator();
    while (functions.next()) |entry| {
        const sig = entry.value_ptr.*;
        const params = try c.a.alloc(Visible, sig.params.len);
        for (sig.params, 0..) |param, i| params[i] = .{ .name = param.name, .typ = param.typ, .mutable = param.mutable };
        function_out[fi] = .{ .name = entry.key_ptr.*, .params = params, .result = sig.result, .effects = sig.effects };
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

test "logical operators require bool operands" {
    const a = std.testing.allocator;
    const valid = [_]Text{
        "(module m (fn main () i32 (if (and true (not false)) 0 1)))",
        "(module m (fn main () i32 (if (or false (= (int i32 1) (int i32 1))) 0 1)))",
    };
    for (valid) |source| {
        var diag: Text = "";
        try validateSource(a, source, &diag);
    }
    const invalid = [_]Text{
        "(module m (fn main () i32 (if (and true (int i32 1)) 0 1)))",
        "(module m (fn main () i32 (if (or (int i32 0) false) 0 1)))",
        "(module m (fn main () i32 (if (not (int i32 1)) 0 1)))",
    };
    for (invalid) |source| {
        var diag: Text = "";
        try std.testing.expectError(error.InvalidSource, validateSource(a, source, &diag));
        try std.testing.expect(diag.len != 0);
    }
}

test "bitwise operators require integer operands of one type" {
    const a = std.testing.allocator;
    const valid = [_]Text{
        "(module m (fn main () i32 (let v u8 (& (int u8 12) (int u8 10))) 0))",
        "(module m (fn main () i32 (let v i8 (>> (int i8 -8) (int i8 2))) 0))",
        "(module m (fn main () i32 (let v u64 (<< (int u64 1) (int u64 3))) 0))",
    };
    for (valid) |source| {
        var diag: Text = "";
        try validateSource(a, source, &diag);
    }
    const invalid = [_]Text{
        "(module m (fn main () i32 (let v f64 (& (float f64 1) (float f64 2))) 0))",
        "(module m (fn main () i32 (let v u8 (& (int u8 1) (int u16 2))) 0))",
        "(module m (fn main () i32 (let v i8 (<< (int i8 1) (int u8 2))) 0))",
    };
    for (invalid) |source| {
        var diag: Text = "";
        try std.testing.expectError(error.InvalidSource, validateSource(a, source, &diag));
        try std.testing.expect(diag.len != 0);
    }
}

test "host operations require their declared effects" {
    const a = std.testing.allocator;
    const valid = [_]Text{
        "(module m (fn main () i32 (effects io.write env.read) (let a (result unit) (write_out \"x\")) (let b (result unit) (write_err \"y\")) (let c (slice string) (host_args)) (let d (result string Error) (host_env \"HOME\")) 0))",
        "(module m (fn main () i32 (effects io.write) (match (write_out \"x\") (ok u 0) (err e 1))))",
        "(module m (fn main () i32 (effects io.read) (let c IoReadCap (stdin_cap)) 0))",
        "(module m (fn main ((c IoReadCap)) i32 (effects io.read) (let b (result u8) (read_byte c)) 0))",
        "(module m (fn main () i32 (effects clock.read random.read) (let a (result u64) (clock_mono_ns)) (let b (result u64) (clock_wall_ns)) (let c (result u64) (random_u64)) 0))",
        "(module m (fn main () i32 (effects file.read file.write) (let a (result string) (fs_read_text \"a\")) (let b (result (slice u8)) (fs_read_bytes \"a\")) (let c (result unit) (fs_write \"a\" \"x\")) (let d (result unit) (fs_append \"a\" \"y\")) (let e (result unit) (fs_remove \"a\")) (let f (result unit) (fs_rename \"a\" \"b\")) (let g (result (slice string)) (fs_list \".\")) (let h (result string) (fs_cwd)) (let i (result bool) (fs_exists \"a\")) (let j (result unit) (fs_mkdir \"d\")) (let k (result (record (is_dir bool) (is_file bool) (size u64))) (fs_stat \"d\")) 0))",
        "(module m (fn main () i32 (effects process.exec) (let a (result (record (code i32) (signal i32) (stderr string) (stdout string))) (proc_run \"/bin/echo\" (array_of string \"x\"))) 0))",
        "(module m (fn main () i32 (effects process.exec) (let a (result (record (code i32) (signal i32) (stderr string) (stdout string))) (proc_run_with \"/bin/cat\" (array_of string) (record_of ((cwd string \"\") (stdin string \"x\") (env (slice string) (array_of string)))))) 0))",
        "(module m (fn main () i32 (effects process.exec) (let h (result ProcHandle) (proc_spawn \"/bin/echo\" (array_of string) (record_of ((cwd string \"\") (env (slice string) (array_of string)))))) 0))",
        "(module m (fn main () i32 (effects process.exec) (match (proc_spawn \"/bin/echo\" (array_of string) (record_of ((cwd string \"\") (env (slice string) (array_of string))))) (ok h (block (let a (result (slice u8)) (proc_read_out h (int usize 4))) (let b (result (slice u8)) (proc_read_err h (int usize 4))) (let c (result unit) (proc_write_in h \"x\")) (let d (result (record (code i32) (signal i32))) (proc_wait h)) (let e (result unit) (proc_kill h)) (let f (result unit) (proc_close h)) 0)) (err e 1))))",
        "(module m (fn main () i32 (effects net.connect) (let c (result NetConn) (net_connect \"127.0.0.1\" (int u16 1))) (let d (result (slice string)) (net_dns \"127.0.0.1\")) 0))",
        "(module m (fn main () i32 (effects net.connect) (match (net_connect \"127.0.0.1\" (int u16 1)) (ok c (block (let u (result unit) (net_write c \"x\")) 0)) (err e 1))))",
        "(module m (fn main () i32 (effects net.listen) (match (net_listen \"127.0.0.1\" (int u16 0)) (ok l (block (let a (result NetConn) (net_accept l)) 0)) (err e 1))))",
    };
    for (valid) |source| {
        var diag: Text = "";
        try validateSource(a, source, &diag);
    }
    const invalid = [_]Text{
        "(module m (fn main () i32 (write_out \"x\")))",
        "(module m (fn main () i32 (write_err \"x\")))",
        "(module m (fn main () i32 (let c (slice string) (host_args)) 0))",
        "(module m (fn main () i32 (let d (result string Error) (host_env \"HOME\")) 0))",
        "(module m (fn main () i32 (effects io.write io.write) 0))",
        "(module m (fn main () i32 (effects stdout.write) 0))",
        "(module m (fn main () i32 (let c IoReadCap (stdin_cap)) 0))",
        "(module m (fn main () i32 (effects file.read) (let c IoReadCap (stdin_cap)) 0))",
        "(module m (fn main ((c IoReadCap)) i32 (effects file.read) (let b (result u8) (read_byte c)) 0))",
        "(module m (fn main () i32 (let a (result u64) (clock_mono_ns)) 0))",
        "(module m (fn main () i32 (let a (result u64) (clock_wall_ns)) 0))",
        "(module m (fn main () i32 (let a (result u64) (random_u64)) 0))",
        "(module m (fn main () i32 (let a (result string) (fs_read_text \"a\")) 0))",
        "(module m (fn main () i32 (let a (result (slice u8)) (fs_read_bytes \"a\")) 0))",
        "(module m (fn main () i32 (let a (result unit) (fs_write \"a\" \"x\")) 0))",
        "(module m (fn main () i32 (let a (result unit) (fs_append \"a\" \"x\")) 0))",
        "(module m (fn main () i32 (let a (result unit) (fs_remove \"a\")) 0))",
        "(module m (fn main () i32 (let a (result unit) (fs_rename \"a\" \"b\")) 0))",
        "(module m (fn main () i32 (let a (result (slice string)) (fs_list \".\")) 0))",
        "(module m (fn main () i32 (let a (result string) (fs_cwd)) 0))",
        "(module m (fn main () i32 (let a (result bool) (fs_exists \"a\")) 0))",
        "(module m (fn main () i32 (let a (result unit) (fs_mkdir \"d\")) 0))",
        "(module m (fn main () i32 (let a (result (record (is_dir bool) (is_file bool) (size u64))) (fs_stat \"d\")) 0))",
        "(module m (fn main () i32 (let a (result (record (code i32) (signal i32) (stderr string) (stdout string))) (proc_run \"/bin/echo\" (array_of string))) 0))",
        "(module m (fn main () i32 (effects process.exec) (let a (result (record (code i32) (signal i32) (stderr string) (stdout string))) (proc_run \"/bin/echo\" true)) 0))",
        "(module m (fn main () i32 (effects process.exec) (let a (result (record (code i32) (signal i32) (stderr string) (stdout string))) (proc_run_with \"/bin/echo\" (array_of string) (record_of ((cwd i32 0) (env (slice string) (array_of string)) (stdin string \"\"))))) 0))",
        "(module m (fn main () i32 (let h (result ProcHandle) (proc_spawn \"/bin/echo\" (array_of string) (record_of ((cwd string \"\") (env (slice string) (array_of string)))))) 0))",
        "(module m (fn main () i32 (effects process.exec) (let a (result (slice u8)) (proc_read_out \"x\" (int usize 4))) 0))",
        "(module m (fn main () i32 (effects process.exec) (let a (result unit) (proc_write_in \"x\" \"y\")) 0))",
        "(module m (fn main () i32 (effects process.exec) (let a (result (record (code i32) (signal i32))) (proc_wait \"x\")) 0))",
        "(module m (fn main () i32 (let c (result NetConn) (net_connect \"127.0.0.1\" (int u16 1))) 0))",
        "(module m (fn main () i32 (let l (result NetListener) (net_listen \"127.0.0.1\" (int u16 0))) 0))",
        "(module m (fn main () i32 (effects net.connect) (let c (result NetConn) (net_connect \"127.0.0.1\" (int u16 70000))) 0))",
        "(module m (fn main () i32 (effects net.connect) (let c (result NetConn) (net_connect \"127.0.0.1\" \"1\")) 0))",
        "(module m (fn main () i32 (effects net.listen) (let a (result NetConn) (net_accept (net_listen \"127.0.0.1\" (int u16 0)))) 0))",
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

test "data layer forms check element and scalar types" {
    const a = std.testing.allocator;
    const valid = [_]Text{
        "(module m (fn f () i32 (let v (vec i32) (vec_new i32)) (vec_push v 1) (vec_set v (int usize 0) 2) (match (vec_pop v) (ok x x) (err e 0))))",
        "(module m (fn f () i32 (let v (vec string) (vec_of string \"a\")) (vec_clear v) (if (= (len v) (int usize 0)) 1 0)))",
        "(module m (fn f () (vec (vec i32)) (vec_of (vec i32) (vec_new i32))))",
        "(module m (fn f () string (let b StringBuilder (sb_new)) (sb_append b \"x\") (sb_append_byte b (int u8 65)) (if (= (sb_len b) (int usize 2)) (sb_build b) \"\")))",
        "(module m (fn f () string (format \"{} {:x} {:.2}\" (int i32 1) (int i32 255) (float f64 1.5))))",
        "(module m (fn f () string (text_join \"-\" (array_of string \"a\" \"b\"))))",
        "(module m (fn f () string (to_string (int i64 7))))",
        "(module m (fn f () string (json_serialize (json_object \"k\" (json_of_int (int i64 7)) \"a\" (json_array (json_null) (json_of_bool true))))))",
        "(module m (fn f () bool (match (json_parse \"null\") (ok v (match (json_validate \"{}\" v) (ok u true) (err e false))) (err e false))))",
        "(module m (fn f () i64 (match (json_as_int (json_of_int (int i64 1))) (ok n n) (err e 0))))",
    };
    for (valid) |source| {
        var diag: Text = "";
        try validateSource(a, source, &diag);
    }
    const invalid = [_]Text{
        "(module m (fn f () unit (vec_push 1 2)))",
        "(module m (fn f () unit (vec_pop 1)))",
        "(module m (fn f () unit (let v (vec i32) (vec_new i32)) (vec_set v true 1)))",
        "(module m (fn f () unit (let v (vec i32) (vec_new i32)) (vec_set v (int usize 0) true)))",
        "(module m (fn f () unit (let b StringBuilder (sb_new)) (sb_append b (int i32 1))))",
        "(module m (fn f () unit (let b StringBuilder (sb_new)) (sb_append_byte b (int i32 300))))",
        "(module m (fn f () string (format \"{}\" (array_of i32 1))))",
        "(module m (fn f () string (text_join \",\" (array_of i32 1))))",
        "(module m (fn f () bool (match (json_get (json_null) (int i32 1)) (ok x true) (err e false))))",
        "(module m (fn f () bool (match (json_validate (int i32 1) (json_null)) (ok u true) (err e false))))",
        "(module m (fn f () Json (json_of_int (float f64 1.0))))",
        "(module m (fn f () Json (json_object \"k\")))",
        "(module m (fn f () Json (json_object \"k\" (json_null) \"j\")))",
        "(module m (fn f () string (json_serialize \"x\")))",
    };
    for (invalid) |source| {
        var diag: Text = "";
        try std.testing.expectError(error.InvalidSource, validateSource(a, source, &diag));
        try std.testing.expect(diag.len > 0);
    }
}
