const std = @import("std");
const sexpr = @import("sexpr.zig");
const Node = sexpr.Node;
const Text = []const u8;
const Allocator = std.mem.Allocator;
const Names = std.StringHashMapUnmanaged(void);
const Symbols = std.StringHashMapUnmanaged(Text);

extern "c" fn fopen([*:0]const u8, [*:0]const u8) ?*anyopaque;
extern "c" fn fread([*]u8, usize, usize, *anyopaque) usize;
extern "c" fn ferror(*anyopaque) c_int;
extern "c" fn fclose(*anyopaque) c_int;

const Pin = struct { path: Text, digest: Text, allows: Names };
const Module = struct {
    name: Text,
    symbols: Symbols = .empty,
    types: Symbols = .empty,
    /// 模块局部用户类型名。它们不从其他模块导入，也不做包限定改写。
    user_types: Names = .empty,
    imports: std.StringHashMapUnmanaged(*Module) = .empty,
    ready: bool = false,
};

fn same(x: Text, y: Text) bool {
    return std.mem.eql(u8, x, y);
}

fn tag(n: Node, name: Text) bool {
    return n.children.len != 0 and same(n.children[0].atom orelse return false, name);
}

const ident = sexpr.identifier;

fn builtin(name: Text) ?Text {
    if (same(name, "std.math")) return @embedFile("stdlib/math.ruyi");
    if (same(name, "std.text")) return @embedFile("stdlib/text.ruyi");
    if (same(name, "std.json")) return @embedFile("stdlib/json.ruyi");
    if (same(name, "std.collections")) return @embedFile("stdlib/collections.ruyi");
    if (same(name, "std.io")) return @embedFile("stdlib/io.ruyi");
    if (same(name, "std.env")) return @embedFile("stdlib/env.ruyi");
    if (same(name, "std.clock")) return @embedFile("stdlib/clock.ruyi");
    if (same(name, "std.random")) return @embedFile("stdlib/random.ruyi");
    if (same(name, "std.fs")) return @embedFile("stdlib/fs.ruyi");
    if (same(name, "std.process")) return @embedFile("stdlib/process.ruyi");
    if (same(name, "std.net")) return @embedFile("stdlib/net.ruyi");
    if (same(name, "std.tool")) return @embedFile("stdlib/tool.ruyi");
    return null;
}

fn relative(path: Text) bool {
    var parts = std.mem.splitScalar(u8, path, '/');
    while (parts.next()) |p| {
        if (p.len == 0 or same(p, ".") or same(p, "..")) return false;
        for (p) |c| if (!std.ascii.isAlphanumeric(c) and c != '_' and c != '-' and c != '.') return false;
    }
    return true;
}

const Context = struct {
    a: Allocator,
    dir: Text,
    root: Text,
    diag: *Text,
    partial: bool = false,
    pins: std.StringHashMapUnmanaged(Pin) = .empty,
    root_allows: Names = .empty,
    modules: std.StringHashMapUnmanaged(*Module) = .empty,
    manifest_loaded: bool = false,
    prefix: Text = "ruyi_pkg_",
    forms: std.ArrayList(Node) = .empty,

    fn fail(c: *Context, comptime fmt: Text, args: anytype) error{InvalidPackage} {
        c.diag.* = std.fmt.allocPrint(c.a, fmt, args) catch "package resolution failed";
        return error.InvalidPackage;
    }

    fn read(c: *Context, path: Text) !Text {
        const full = try std.fs.path.joinZ(c.a, &.{ c.dir, path });
        const f = fopen(full, "rb") orelse return c.fail("cannot open {s}", .{full});
        defer _ = fclose(f);
        var data: std.ArrayList(u8) = .empty;
        var buf: [8192]u8 = undefined;
        while (true) {
            const n = fread(&buf, 1, buf.len, f);
            try data.appendSlice(c.a, buf[0..n]);
            if (n < buf.len) break;
        }
        if (ferror(f) != 0) return c.fail("cannot read {s}", .{full});
        return data.items;
    }

    fn parse(c: *Context, origin: Text, source: Text) !Node {
        return sexpr.parseFile(c.a, origin, source, c.diag) catch |err| switch (err) {
            error.InvalidSyntax => c.fail("{s}: {s}", .{ origin, c.diag.* }),
            else => err,
        };
    }

    fn allows(c: *Context, n: Node) !Names {
        if (n.atom != null) return c.fail("expected dependency list in ruyi.pkg", .{});
        var names: Names = .empty;
        for (n.children) |item| {
            const s = item.atom orelse "";
            if (!ident(s)) return c.fail("invalid local dependency '{s}' in ruyi.pkg", .{s});
            if ((try names.getOrPut(c.a, s)).found_existing) return c.fail("duplicate dependency '{s}' in ruyi.pkg", .{s});
        }
        return names;
    }

    fn checkAllows(c: *Context, names: *const Names) !void {
        var it = names.keyIterator();
        while (it.next()) |name| if (!c.pins.contains(name.*)) return c.fail("no package pin for '{s}' in ruyi.pkg", .{name.*});
    }

    fn loadManifest(c: *Context) !void {
        const n = try c.parse("ruyi.pkg", try c.read("ruyi.pkg"));
        if (!tag(n, "packages")) return c.fail("expected (packages ...) in ruyi.pkg", .{});
        var has_root = false;
        var paths: Names = .empty;
        for (n.children[1..]) |row| {
            const r = row.children;
            if (tag(row, "root") and r.len == 3) {
                if (has_root) return c.fail("duplicate root in ruyi.pkg", .{});
                if (!same(r[1].atom orelse "", c.root)) return c.fail("ruyi.pkg root must name module '{s}'", .{c.root});
                c.root_allows = try c.allows(r[2]);
                has_root = true;
            } else if (tag(row, "pkg") and r.len == 5) {
                const name = r[1].atom orelse "";
                const path = r[2].atom orelse "";
                const digest = r[3].atom orelse "";
                if (!ident(name) or same(name, c.root)) return c.fail("invalid package name '{s}' in ruyi.pkg", .{name});
                if (!relative(path)) return c.fail("invalid package path '{s}' in ruyi.pkg", .{path});
                if (digest.len != 64) return c.fail("invalid SHA-256 pin for '{s}'", .{name});
                for (digest) |ch| if (!std.ascii.isDigit(ch) and !(ch >= 'a' and ch <= 'f')) return c.fail("invalid SHA-256 pin for '{s}'", .{name});
                if ((try paths.getOrPut(c.a, path)).found_existing) return c.fail("duplicate package path '{s}'", .{path});
                const entry = try c.pins.getOrPut(c.a, name);
                if (entry.found_existing) return c.fail("duplicate package pin '{s}'", .{name});
                entry.value_ptr.* = .{ .path = path, .digest = digest, .allows = try c.allows(r[4]) };
            } else return c.fail("invalid ruyi.pkg entry", .{});
        }
        if (!has_root) return c.fail("missing root in ruyi.pkg", .{});
        try c.checkAllows(&c.root_allows);
        var it = c.pins.valueIterator();
        while (it.next()) |pin| try c.checkAllows(&pin.allows);
        c.manifest_loaded = true;
    }

    fn dependency(c: *Context, owner: *Module, alias: Text) anyerror!*Module {
        const embedded = builtin(alias);
        if (embedded == null) {
            if (!ident(alias)) return c.fail("unknown package '{s}'", .{alias});
            if (!c.manifest_loaded) try c.loadManifest();
            const permitted = if (same(owner.name, c.root)) &c.root_allows else &c.pins.getPtr(owner.name).?.allows;
            if (!permitted.contains(alias)) return c.fail("module '{s}' has undeclared dependency '{s}'", .{ owner.name, alias });
        }
        if (c.modules.get(alias)) |m| {
            if (!m.ready) return c.fail("package import cycle from '{s}' to '{s}'", .{ owner.name, alias });
            return m;
        }
        const src = embedded orelse blk: {
            const pin = c.pins.get(alias).?;
            const bytes = try c.read(pin.path);
            var hash: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(bytes, &hash, .{});
            if (!same(&std.fmt.bytesToHex(hash, .lower), pin.digest)) return c.fail("SHA-256 mismatch for '{s}' ({s})", .{ alias, pin.path });
            break :blk bytes;
        };
        const tree = try c.parse(alias, src);
        const expected = if (embedded != null) alias[4..] else alias;
        if (!tag(tree, "module") or tree.children.len < 2 or !same(tree.children[1].atom orelse "", expected)) return c.fail("package '{s}' must declare module '{s}'", .{ alias, expected });
        const m = try c.a.create(Module);
        m.* = .{ .name = alias };
        const index = c.modules.count();
        try c.modules.put(c.a, alias, m);
        try c.lower(m, tree, index);
        m.ready = true;
        return m;
    }

    fn target(c: *Context, m: *Module, name: Text) !Text {
        if (std.mem.lastIndexOfScalar(u8, name, '.')) |split| {
            const alias = name[0..split];
            const dep = m.imports.get(alias) orelse return c.fail("module '{s}' did not import '{s}'", .{ m.name, alias });
            return dep.symbols.get(name[split + 1 ..]) orelse c.fail("unknown package function '{s}'", .{name});
        }
        return m.symbols.get(name) orelse c.fail("unknown function '{s}' in module '{s}'", .{ name, m.name });
    }

    const Qualified = struct { alias: Text, member: Text };
    const Ufcs = struct { receiver: Text, method: Text };

    const Split = struct { module: *Module, rest: Text };

    fn splitImport(m: *Module, s: Text) ?Split {
        var best: ?Split = null;
        var best_len: usize = 0;
        var it = m.imports.keyIterator();
        while (it.next()) |alias| {
            const name = alias.*;
            if (s.len <= name.len + 1 or !std.mem.startsWith(u8, s, name) or s[name.len] != '.') continue;
            if (name.len <= best_len) continue;
            best = .{ .module = m.imports.get(name).?, .rest = s[name.len + 1 ..] };
            best_len = name.len;
        }
        return best;
    }

    fn resolveType(m: *Module, s: Text) ?Text {
        if (same(s, "Error")) return "Error";
        if (m.types.get(s)) |flat| return flat;
        if (splitImport(m, s)) |split| {
            if (std.mem.indexOfScalar(u8, split.rest, '.') != null) return null;
            return split.module.types.get(split.rest);
        }
        return null;
    }

    fn resolveTag(c: *Context, m: *Module, s: Text) !?Text {
        if (std.mem.startsWith(u8, s, "Error.")) return s;
        if (splitImport(m, s)) |split| {
            const dot = std.mem.lastIndexOfScalar(u8, split.rest, '.') orelse return null;
            const name = split.rest[0..dot];
            const tag_name = split.rest[dot + 1 ..];
            if (name.len == 0 or tag_name.len == 0 or std.mem.indexOfScalar(u8, tag_name, '.') != null) return null;
            const flat = split.module.types.get(name) orelse return null;
            return try std.fmt.allocPrint(c.a, "{s}.{s}", .{ flat, tag_name });
        }
        const dot = std.mem.lastIndexOfScalar(u8, s, '.') orelse return null;
        const name = s[0..dot];
        const tag_name = s[dot + 1 ..];
        if (name.len == 0 or tag_name.len == 0 or std.mem.indexOfScalar(u8, tag_name, '.') != null) return null;
        const flat = m.types.get(name) orelse return null;
        return try std.fmt.allocPrint(c.a, "{s}.{s}", .{ flat, tag_name });
    }

    fn qualified(m: *Module, s: Text) ?Qualified {
        var best: ?Qualified = null;
        var it = m.imports.keyIterator();
        while (it.next()) |alias| {
            const name = alias.*;
            if (s.len <= name.len + 1 or !std.mem.startsWith(u8, s, name) or s[name.len] != '.') continue;
            const member = s[name.len + 1 ..];
            if (!ident(member)) continue;
            if (best == null or name.len > best.?.alias.len) best = .{ .alias = name, .member = member };
        }
        return best;
    }

    fn rewriteType(c: *Context, m: *Module, n: *Node) !void {
        if (n.hole) return;
        if (n.atom) |s| {
            if (resolveType(m, s)) |flat| n.atom = flat;
            return;
        }
        if (n.children.len == 0) return;
        const h = n.children[0].atom orelse "";
        if (same(h, "slice") and n.children.len == 2) return c.rewriteType(m, &n.children[1]);
        if (same(h, "array") and n.children.len == 3) return c.rewriteType(m, &n.children[2]);
        if (same(h, "result")) {
            for (n.children[1..]) |*child| try c.rewriteType(m, child);
            return;
        }
        if (same(h, "record")) {
            for (n.children[1..]) |*field| {
                if (field.atom == null and field.children.len >= 2) try c.rewriteType(m, &field.children[1]);
            }
            return;
        }
        if (same(h, "fn")) {
            if (n.children.len >= 3 and n.children[1].atom == null)
                for (n.children[1].children) |*param| try c.rewriteType(m, param);
            if (n.children.len >= 3) try c.rewriteType(m, &n.children[2]);
            return;
        }
        for (n.children[1..]) |*child| try c.rewriteType(m, child);
    }

    fn rewriteTag(c: *Context, m: *Module, n: *Node) !void {
        const s = n.atom orelse return;
        if (try c.resolveTag(m, s)) |full| n.atom = full;
    }

    fn ufcs(s: Text) ?Ufcs {
        const split = std.mem.lastIndexOfScalar(u8, s, '.') orelse return null;
        if (split == 0 or split + 1 == s.len) return null;
        const receiver = s[0..split];
        const method = s[split + 1 ..];
        if (!ident(receiver) or !ident(method)) return null;
        return .{ .receiver = receiver, .method = method };
    }

    fn packageName(s: Text) bool {
        // 浮点字面量也含点，但以数字或符号开头，不会走到包限定名。
        return s.len > 0 and (std.ascii.isAlphabetic(s[0]) or s[0] == '_') and std.mem.indexOfScalar(u8, s, '.') != null;
    }

    fn isUserTypeHead(m: *Module, s: Text) bool {
        const split = std.mem.lastIndexOfScalar(u8, s, '.') orelse return false;
        if (split == 0 or split + 1 == s.len) return false;
        if (std.mem.indexOfScalar(u8, s[split + 1 ..], '.') != null) return false;
        return m.user_types.contains(s[0..split]);
    }

    fn rewrite(c: *Context, m: *Module, n: *Node) !void {
        if (n.hole) return;
        if (n.atom) |s| {
            if (s.len == 0 or s[0] == '"') return;
            // 前导点是上下文标签，由编译器按期望类型解析。
            if (s[0] == '.') return;
            if (std.ascii.isDigit(s[0]) or s[0] == '-' or s[0] == '+') return;
            if (std.mem.indexOfScalar(u8, s, '.') != null) {
                // 本地枚举构造按 Type.Variant 保留，交给类型检查解析。
                if (isUserTypeHead(m, s)) return;
                // 值位置的点号名可能是错误标签或包限定函数；模块级命名空间保证二者不重名。
                if (try c.resolveTag(m, s)) |full| {
                    n.atom = full;
                } else if (!c.partial) {
                    n.atom = try c.target(m, s);
                }
            }
            return;
        }
        if (n.children.len == 0) return;
        if (n.children[0].atom) |head_text| {
            if (same(head_text, "err")) {
                if (n.children.len == 2 and n.children[1].atom != null) {
                    try c.rewriteTag(m, &n.children[1]);
                    return;
                }
            }
            if (same(head_text, "let") or same(head_text, "var")) {
                if (n.children.len == 4) try c.rewriteType(m, &n.children[2]);
            } else if (same(head_text, "int") or same(head_text, "float") or
                same(head_text, "convert") or same(head_text, "array_of"))
            {
                if (n.children.len >= 2) try c.rewriteType(m, &n.children[1]);
            } else if (same(head_text, "record_of")) {
                if (n.children.len == 2 and n.children[1].atom == null)
                    for (n.children[1].children) |*row| {
                        if (row.children.len >= 2) try c.rewriteType(m, &row.children[1]);
                    };
            }
            if (head_text.len > 0 and head_text[0] != '"') {
                if (isUserTypeHead(m, head_text)) {
                    // 本地枚举构造 (Type.Variant ...) 由类型检查处理。
                } else if (qualified(m, head_text) != null) {
                    n.children[0].atom = try c.target(m, head_text);
                } else if (ufcs(head_text)) |u| {
                    if (!m.symbols.contains(u.method)) {
                        // 没有同名顶层函数就不是 UFCS，按缺失的包导入报告。
                        n.children[0].atom = try c.target(m, head_text);
                    } else {
                        const old = n.children;
                        const out = try c.a.alloc(Node, old.len + 1);
                        out[0] = .{ .atom = m.symbols.get(u.method).?, .children = &.{}, .origin = old[0].origin, .offset = old[0].offset };
                        out[1] = .{ .atom = u.receiver, .children = &.{}, .origin = old[0].origin, .offset = old[0].offset };
                        for (old[1..], 2..) |child, i| out[i] = child;
                        n.children = out;
                    }
                } else if (packageName(head_text)) {
                    n.children[0].atom = try c.target(m, head_text);
                } else if (m.symbols.get(head_text)) |flat| {
                    // 同模块的非限定调用使用扁平名；根模块的扁平名与原名称相同。
                    n.children[0].atom = flat;
                }
            }
        }
        for (n.children) |*child| try c.rewrite(m, child);
    }

    fn flatName(c: *Context, index: ?usize, name: Text) !Text {
        return if (index) |n| std.fmt.allocPrint(c.a, "{s}{d}_{s}", .{ c.prefix, n, name }) else name;
    }

    /// 局部绑定不得遮蔽导入别名。包解析在类型检查前完成，导入声明此时已被移除，
    /// 因此在这里检查函数参数和体内绑定。
    fn checkBinding(c: *Context, m: *Module, n: Node, kind: Text) !void {
        const name = n.atom orelse return;
        if (m.imports.contains(name))
            return c.fail("{s} '{s}' shadows import '{s}' in '{s}'", .{ kind, name, name, m.name });
        if (m.symbols.contains(name) or m.types.contains(name) or m.user_types.contains(name))
            return c.fail("{s} '{s}' shadows a top-level name in '{s}'", .{ kind, name, m.name });
    }

    fn checkShadowing(c: *Context, m: *Module, n: Node) !void {
        if (n.atom != null or n.children.len == 0) return;
        const head = n.children[0].atom orelse "";
        if ((same(head, "let") or same(head, "var") or same(head, "for")) and n.children.len >= 2) {
            try c.checkBinding(m, n.children[1], "local");
        } else if (same(head, "match")) {
            for (n.children[2..]) |arm| {
                if (arm.atom != null or arm.children.len != 3) continue;
                const tag_name = arm.children[0].atom orelse "";
                if (same(tag_name, "true") or same(tag_name, "false")) continue;
                try c.checkBinding(m, arm.children[1], "local");
            }
        }
        for (n.children) |child| try c.checkShadowing(m, child);
    }

    fn linkFunction(c: *Context, m: *Module, form: Node, flat_name: Text) !void {
        if (c.partial and (form.children.len < 2 or form.children[1].hole)) return;
        form.children[1].atom = flat_name;
        if (form.children.len < 4) {
            if (c.partial) return;
            return c.fail("expected function declaration", .{});
        }
        if (c.partial and (form.children[2].hole or form.children[3].hole)) return;
        for (form.children[2].children) |*param| {
            if (param.hole) return;
            if (param.children.len != 2) {
                if (c.partial) return;
                return c.fail("expected (name type) parameter", .{});
            }
            if (param.children[0].hole or param.children[1].hole) return;
            try c.checkBinding(m, param.children[0], "parameter");
            try c.rewriteType(m, &param.children[1]);
        }
        try c.rewriteType(m, &form.children[3]);
        const body_start: usize = 4 + @as(usize, @intFromBool(form.children.len > 4 and tag(form.children[4], "effects")));
        for (form.children[body_start..]) |*node| {
            if (node.hole) continue;
            try c.checkShadowing(m, node.*);
            try c.rewrite(m, node);
        }
        try c.forms.append(c.a, form);
    }

    fn linkErrorType(c: *Context, m: *Module, form: Node, flat_name: Text) !void {
        if (c.partial and (form.children.len < 2 or form.children[1].hole)) return;
        form.children[1].atom = flat_name;
        for (form.children[2..]) |*entry| {
            if (entry.hole) continue;
            if (entry.atom != null) continue;
            if (!tag(entry.*, "includes") or entry.children.len != 2) {
                if (c.partial) continue;
                return c.fail("expected tag or (includes ErrorType)", .{});
            }
            try c.rewriteType(m, &entry.children[1]);
        }
        try c.forms.append(c.a, form);
    }

    fn linkType(c: *Context, m: *Module, form: Node) !void {
        if (c.partial and (form.children.len < 3 or form.children[2].hole)) {
            try c.forms.append(c.a, form);
            return;
        }
        const body = form.children[2];
        if (tag(body, "record")) {
            for (body.children[1..]) |*field| {
                if (field.atom == null and field.children.len >= 2) try c.rewriteType(m, &field.children[1]);
            }
        } else if (tag(body, "enum")) {
            for (body.children[1..]) |*variant| {
                if (variant.atom == null and variant.children.len >= 2) try c.rewriteType(m, &variant.children[1]);
            }
        }
        try c.forms.append(c.a, form);
    }

    /// 工具声明的函数名跟随根模块的函数扁平化；描述字符串保持不变。
    fn linkTool(c: *Context, m: *Module, form: Node) !void {
        if (form.children.len != 3) {
            if (c.partial) {
                try c.forms.append(c.a, form);
                return;
            }
            return c.fail("expected (tool function \"description\") in '{s}'", .{m.name});
        }
        if (form.children[1].hole) {
            try c.forms.append(c.a, form);
            return;
        }
        const name = form.children[1].atom orelse return c.fail("expected tool function name in '{s}'", .{m.name});
        const flat = m.symbols.get(name) orelse return c.fail("unknown tool function '{s}' in '{s}'", .{ name, m.name });
        form.children[1].atom = flat;
        try c.forms.append(c.a, form);
    }

    fn lower(c: *Context, m: *Module, tree: Node, index: ?usize) anyerror!void {
        for (tree.children[2..]) |form| {
            if (c.partial and (form.hole or form.children.len < 2 or form.children[1].hole)) continue;
            if (tag(form, "import")) {
                if (form.children.len != 2 or form.children[1].atom == null) return c.fail("expected (import alias) in '{s}'", .{m.name});
                const alias = form.children[1].atom.?;
                if (m.imports.contains(alias)) return c.fail("duplicate import '{s}' in '{s}'", .{ alias, m.name });
                try m.imports.put(c.a, alias, try c.dependency(m, alias));
            } else if (tag(form, "tool")) {
                if (index != null) return c.fail("tool declarations are only allowed in the root module", .{});
            } else if (!tag(form, "fn") and !tag(form, "errtype") and !tag(form, "type")) return c.fail("expected fn, errtype, type, tool or import in '{s}'", .{m.name});
        }
        for (tree.children[2..]) |form| {
            if (c.partial and (form.hole or form.children.len < 2 or form.children[1].hole)) continue;
            if (tag(form, "errtype")) {
                if (form.children.len < 2) return c.fail("expected error type name in '{s}'", .{m.name});
                const name = form.children[1].atom orelse return c.fail("expected error type name in '{s}'", .{m.name});
                if (!ident(name)) return c.fail("invalid error type name in '{s}'", .{m.name});
                if (m.types.contains(name)) return c.fail("duplicate error type '{s}' in '{s}'", .{ name, m.name });
                try m.types.put(c.a, name, try c.flatName(index, name));
            } else if (tag(form, "type")) {
                if (form.children.len != 3) {
                    if (c.partial) continue;
                    return c.fail("type declaration requires a name and a definition in '{s}'", .{m.name});
                }
                const name = form.children[1].atom orelse return c.fail("invalid type name in '{s}'", .{m.name});
                if (!ident(name)) return c.fail("invalid type name in '{s}'", .{m.name});
                if ((try m.user_types.getOrPut(c.a, name)).found_existing)
                    return c.fail("duplicate type '{s}' in '{s}'", .{ name, m.name });
            } else if (tag(form, "fn")) {
                const name = if (form.children.len > 1) form.children[1].atom orelse "" else "";
                if (!ident(name)) return c.fail("invalid function name '{s}' in '{s}'", .{ name, m.name });
                if (m.symbols.contains(name)) return c.fail("duplicate function '{s}' in '{s}'", .{ name, m.name });
                try m.symbols.put(c.a, name, try c.flatName(index, name));
            }
        }
        // 模块级名字共享一个命名空间：导入别名、错误类型和函数不得重名。
        var names = m.types.keyIterator();
        while (names.next()) |name| {
            if (m.symbols.contains(name.*)) return c.fail("name '{s}' is both an error type and a function in '{s}'", .{ name.*, m.name });
            if (m.imports.contains(name.*)) return c.fail("name '{s}' is both an error type and an import in '{s}'", .{ name.*, m.name });
        }
        var functions = m.symbols.keyIterator();
        while (functions.next()) |name| {
            if (m.imports.contains(name.*)) return c.fail("name '{s}' is both a function and an import in '{s}'", .{ name.*, m.name });
        }
        var user_types = m.user_types.keyIterator();
        while (user_types.next()) |name| {
            if (m.types.contains(name.*)) return c.fail("name '{s}' is both a type and an error type in '{s}'", .{ name.*, m.name });
            if (m.symbols.contains(name.*)) return c.fail("name '{s}' is both a type and a function in '{s}'", .{ name.*, m.name });
            if (m.imports.contains(name.*)) return c.fail("name '{s}' is both a type and an import in '{s}'", .{ name.*, m.name });
        }
        for (tree.children[2..]) |form| {
            if (tag(form, "import")) continue;
            if (c.partial and (form.hole or form.children.len < 2 or form.children[1].hole)) continue;
            const name = form.children[1].atom orelse return c.fail("expected declaration name in '{s}'", .{m.name});
            if (tag(form, "errtype")) {
                const flat = m.types.get(name) orelse return c.fail("missing error type '{s}' in '{s}'", .{ name, m.name });
                try c.linkErrorType(m, form, flat);
            } else if (tag(form, "type")) {
                try c.linkType(m, form);
            } else if (tag(form, "tool")) {
                try c.linkTool(m, form);
            } else if (tag(form, "fn")) {
                const flat = m.symbols.get(name) orelse return c.fail("missing function '{s}' in '{s}'", .{ name, m.name });
                try c.linkFunction(m, form, flat);
            } else return c.fail("expected fn, errtype, type, tool or import in '{s}'", .{m.name});
        }
    }

    fn run(c: *Context, tree: Node) !Node {
        if (!tag(tree, "module") or tree.children.len < 2) {
            if (c.partial) return tree;
            return c.fail("expected (module name ...)", .{});
        }
        if (tree.children[1].hole) {
            if (c.partial) return tree;
            return c.fail("expected (module name ...)", .{});
        }
        c.root = tree.children[1].atom orelse {
            if (c.partial) return tree;
            return c.fail("expected (module name ...)", .{});
        };
        var has_import = false;
        for (tree.children[2..]) |form| {
            if (tag(form, "import")) has_import = true;
            if (tag(form, "fn") and form.children.len > 1) {
                const name = form.children[1].atom orelse continue;
                if (std.mem.startsWith(u8, name, c.prefix)) {
                    var end = c.prefix.len;
                    while (end < name.len and name[end] == '_') end += 1;
                    c.prefix = try std.mem.concat(c.a, u8, &.{ name[0..end], "_" });
                }
            }
        }
        if (!has_import and !hasDot(tree)) return tree;
        var root = Module{ .name = c.root };
        try c.forms.appendSlice(c.a, tree.children[0..2]);
        try c.lower(&root, tree, null);
        var out = tree;
        out.children = try c.forms.toOwnedSlice(c.a);
        return out;
    }

    fn runSource(c: *Context, path: Text, source: Text) !Node {
        const tree = try sexpr.parseFile(c.a, path, source, c.diag);
        return c.run(tree);
    }
};

fn hasDot(tree: Node) bool {
    if (tree.atom) |s| return std.mem.indexOfScalar(u8, s, '.') != null;
    for (tree.children) |child| if (hasDot(child)) return true;
    return false;
}

/// The returned tree and borrowed source text live in the caller's compilation arena.
pub fn resolveTree(arena: Allocator, path: Text, source: Text, diag: *Text) !Node {
    diag.* = "";
    var c = Context{ .a = arena, .dir = std.fs.path.dirname(path) orelse ".", .root = "", .diag = diag };
    return c.runSource(path, source);
}

fn cloneTree(a: Allocator, n: Node) !Node {
    var out = n;
    if (n.atom) |text| out.atom = try a.dupe(u8, text);
    if (n.children.len > 0) {
        const children = try a.alloc(Node, n.children.len);
        for (n.children, 0..) |child, i| children[i] = try cloneTree(a, child);
        out.children = children;
    }
    return out;
}

/// 在已经解析好的 AST 上做包解析。保留的 AST 不就地改写，解析结果和改写后的
/// 子节点都在调用者的 arena 中。partial 允许洞节点和尚未声明的错误类型，供增量校验使用。
pub fn resolveParsed(arena: Allocator, path: Text, root: Node, diag: *Text, partial: bool) !Node {
    diag.* = "";
    var c = Context{
        .a = arena,
        .dir = std.fs.path.dirname(path) orelse ".",
        .root = "",
        .diag = diag,
        .partial = partial,
    };
    return c.run(try cloneTree(arena, root));
}

// Canonical rendering for the package graph assertions below.
fn render(a: Allocator, out: *std.ArrayList(u8), n: Node) Allocator.Error!void {
    if (n.atom) |text| return out.appendSlice(a, text);
    try out.append(a, '(');
    for (n.children, 0..) |child, i| {
        if (i > 0) try out.append(a, ' ');
        try render(a, out, child);
    }
    try out.append(a, ')');
}

fn resolve(a: Allocator, path: Text, src: Text, diag: *Text) !Text {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var detail: Text = "";
    const tree = resolveTree(arena.allocator(), path, src, &detail) catch |err| {
        diag.* = try a.dupe(u8, detail);
        return err;
    };
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try render(a, &out, tree);
    return out.toOwnedSlice(a);
}

test "embedded modules preserve root names and require direct imports" {
    const a = std.testing.allocator;
    var diag: Text = "";
    const src = "(module root (import std.math) (import std.io) (import std.env) (import std.fs) (fn ruyi_pkg_0_square_i32 () i32 (let square i32 (std.math.square_i32 4)) square) (fn env_args () (slice string) (effects env.read) (std.env.args)) (fn cwd_value () (result string) (effects file.read) (std.fs.cwd)))";
    const flat = try resolve(a, "root.ruyi", src, &diag);
    defer a.free(flat);
    try std.testing.expect(std.mem.indexOf(u8, flat, "(fn ruyi_pkg_0_square_i32 ()") != null);
    try std.testing.expect(std.mem.indexOf(u8, flat, "(ruyi_pkg__0_square_i32 4)") != null);
    try std.testing.expect(std.mem.indexOf(u8, flat, "(effects file.read)") != null);
    try std.testing.expect(std.mem.indexOf(u8, flat, "(ruyi_pkg__2_args)") != null);
    try std.testing.expect(std.mem.indexOf(u8, flat, "(ruyi_pkg__3_cwd)") != null);
    try std.testing.expect(std.mem.indexOf(u8, flat, "(import") == null);
    const cases = [_]struct { Text, Text }{
        .{ "(module root (fn f () i32 (std.math.max_i32 1 2)))", "did not import" },
        .{ "(module root (import std.math) (fn f () i32 (std.math.missing)))", "unknown package function" },
        .{ "(module root (import std.math) (import std.math))", "duplicate import" },
        .{ "(module root (import std.unknown))", "unknown package" },
    };
    for (cases) |case| {
        try std.testing.expectError(error.InvalidPackage, resolve(a, "root.ruyi", case[0], &diag));
        defer a.free(diag);
        try std.testing.expect(std.mem.indexOf(u8, diag, case[1]) != null);
    }
}

test "ufcs rewrites receiver calls to current module functions" {
    const a = std.testing.allocator;
    var diag: Text = "";
    const src = "(module root (fn twice ((x i32)) i32 (* x 2)) (fn usefn () i32 (let x i32 21) (x.twice)))";
    const flat = try resolve(a, "root.ruyi", src, &diag);
    defer a.free(flat);
    try std.testing.expect(std.mem.indexOf(u8, flat, "(twice x)") != null);
}

test "package functions call siblings and locals cannot shadow top-level names" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var temp = std.testing.tmpDir(.{});
    defer temp.cleanup();
    const dir = try temp.dir.realPathFileAlloc(std.testing.io, ".", a);
    const f = Fixture{ .dir = temp.dir, .a = a, .root_path = try std.fs.path.join(a, &.{ dir, "main.ruyi" }) };
    const lib = try f.pin("lib", "(module lib (fn helper ((x i32)) i32 (+ x 1)) (fn twice ((x i32)) i32 (helper (helper x))) (fn bump ((x i32)) i32 (x.helper)))", "");
    try f.manifest("lib", &.{lib});
    var diag: Text = "";
    const flat = try resolve(a, f.root_path, "(module app (import lib) (fn run () i32 (lib.twice 3)))", &diag);
    try std.testing.expect(std.mem.indexOf(u8, flat, "(ruyi_pkg_0_helper (ruyi_pkg_0_helper x))") != null);
    try std.testing.expect(std.mem.indexOf(u8, flat, "(ruyi_pkg_0_helper x)") != null);

    const bad = try f.pin("bad", "(module bad (fn helper ((x i32)) i32 x) (fn run () i32 (let helper i32 1) helper))", "");
    try f.manifest("bad", &.{bad});
    const cases = [_]struct { Text, Text }{
        .{ "(module app (import bad) (fn run () i32 0))", "local 'helper' shadows a top-level name" },
    };
    for (cases) |case| {
        var detail: Text = "";
        try std.testing.expectError(error.InvalidPackage, resolve(a, f.root_path, case[0], &detail));
        try std.testing.expect(std.mem.indexOf(u8, detail, case[1]) != null);
    }
}

test "package error types and tags are flattened without losing their owner" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var temp = std.testing.tmpDir(.{});
    defer temp.cleanup();
    const dir = try temp.dir.realPathFileAlloc(std.testing.io, ".", a);
    const f = Fixture{ .dir = temp.dir, .a = a, .root_path = try std.fs.path.join(a, &.{ dir, "main.ruyi" }) };
    const lib = try f.pin("lib", "(module lib (errtype LibError NotFound))", "");
    try f.manifest("lib", &.{lib});
    const src = "(module app (import lib) (errtype AppError (includes lib.LibError)) (fn bad () (result i32 AppError) (err lib.LibError.NotFound)))";
    var diag: Text = "";
    const flat = try resolve(a, f.root_path, src, &diag);
    try std.testing.expect(std.mem.indexOf(u8, flat, "(includes ruyi_pkg_0_LibError)") != null);
    try std.testing.expect(std.mem.indexOf(u8, flat, "ruyi_pkg_0_LibError.NotFound") != null);
}

test "locals may not shadow import aliases" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var temp = std.testing.tmpDir(.{});
    defer temp.cleanup();
    const dir = try temp.dir.realPathFileAlloc(std.testing.io, ".", a);
    const f = Fixture{ .dir = temp.dir, .a = a, .root_path = try std.fs.path.join(a, &.{ dir, "main.ruyi" }) };
    const lib = try f.pin("lib", "(module lib (fn f () i32 1))", "");
    try f.manifest("lib", &.{lib});

    const cases = [_]struct { Text, Text }{
        .{ "(module app (import lib) (fn run () i32 (let lib i32 1) lib))", "local 'lib' shadows import 'lib'" },
        .{ "(module app (import lib) (fn run ((lib i32)) i32 lib))", "parameter 'lib' shadows import 'lib'" },
        .{ "(module app (import lib) (fn run ((xs (slice i32))) i32 (for lib xs 0) 0))", "local 'lib' shadows import 'lib'" },
        .{ "(module app (import lib) (fn run ((r (result i32))) i32 (match r (ok lib lib) (err e 0))))", "local 'lib' shadows import 'lib'" },
    };
    for (cases) |case| {
        var diag: Text = "";
        try std.testing.expectError(error.InvalidPackage, resolve(a, f.root_path, case[0], &diag));
        try std.testing.expect(std.mem.indexOf(u8, diag, case[1]) != null);
    }

    var diag: Text = "";
    const flat = try resolve(a, f.root_path, "(module app (import lib) (fn run () i32 (lib.f)))", &diag);
    try std.testing.expect(std.mem.indexOf(u8, flat, "ruyi_pkg") != null);
}

const Fixture = struct {
    dir: std.Io.Dir,
    a: Allocator,
    root_path: Text,
    root_source: Text = "(module app (import left) (import right) (fn run () i32 (+ (left.f) (right.f))))",

    fn write(f: Fixture, path: Text, bytes: Text) !void {
        try f.dir.writeFile(std.testing.io, .{ .sub_path = path, .data = bytes });
    }

    fn pin(f: Fixture, alias: Text, source: Text, deps: Text) !Text {
        const path = try std.mem.concat(f.a, u8, &.{ alias, ".ruyi" });
        try f.write(path, source);
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(source, &digest, .{});
        return std.fmt.allocPrint(f.a, "(pkg {s} {s} {s} ({s}))", .{ alias, path, std.fmt.bytesToHex(digest, .lower), deps });
    }

    fn manifest(f: Fixture, root: Text, rows: []const Text) !void {
        const all = try std.mem.join(f.a, " ", rows);
        try f.write("ruyi.pkg", try std.fmt.allocPrint(f.a, "(packages (root app ({s})) {s})", .{ root, all }));
    }

    fn reject(f: Fixture, expected: Text) !void {
        var diag: Text = "";
        try std.testing.expectError(error.InvalidPackage, resolve(f.a, f.root_path, f.root_source, &diag));
        try std.testing.expect(std.mem.indexOf(u8, diag, expected) != null);
    }
};

test "local graph is content-pinned, deduplicated, deterministic and scoped" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var temp = std.testing.tmpDir(.{});
    defer temp.cleanup();
    const dir = try temp.dir.realPathFileAlloc(std.testing.io, ".", a);
    const f = Fixture{ .dir = temp.dir, .a = a, .root_path = try std.fs.path.join(a, &.{ dir, "main.ruyi" }) };
    const shared = try f.pin("shared", "(module shared (fn f () i32 1))", "");
    const left_src = "(module left (import shared) (fn f () i32 (shared.f)))";
    const left = try f.pin("left", left_src, "shared");
    const right = try f.pin("right", "(module right (import shared) (fn f () i32 (shared.f)))", "shared");
    try f.manifest("left right", &.{ left, right, shared });
    var diag: Text = "";
    const flat = try resolve(a, f.root_path, f.root_source, &diag);
    try std.testing.expectEqual(@as(usize, 4), std.mem.count(u8, flat, "(fn "));
    try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, flat, "(ruyi_pkg_1_f)"));
    try f.manifest("right left", &.{ shared, right, left });
    try std.testing.expectEqualStrings(flat, try resolve(a, f.root_path, f.root_source, &diag));
    try f.write("left.ruyi", left_src ++ "\n");
    try f.reject("SHA-256 mismatch");
    try f.manifest("left right", &.{ try f.pin("left", left_src, ""), right, shared });
    try f.reject("undeclared dependency");
    try f.manifest("left right", &.{ try f.pin("left", "(module other)", ""), right, shared });
    try f.reject("must declare module 'left'");
    try f.manifest("left right", &.{ try f.pin("left", "(module left (import right))", "right"), try f.pin("right", "(module right (import left))", "left") });
    try f.reject("import cycle");
    try f.manifest("left", &.{});
    try f.reject("no package pin");
    try f.manifest("", &.{ left, left });
    try f.reject("duplicate package");
    try f.manifest("left", &.{"(pkg left ../outside.ruyi x ())"});
    try f.reject("invalid package path");
    try f.manifest("left", &.{"(pkg left left.ruyi x ())"});
    try f.reject("invalid SHA-256");
}
