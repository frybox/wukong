// wukong TOML 子集解析器 —— 仅覆盖 models.toml 所需语法（FR-2 猴脑下载，运行时真读）
//
// 支持：
//   - 注释（# 到行尾）与空白
//   - 表头  [a.b]        → 标量表（嵌套路径）
//   - 表头  [[a.b]]      → 表数组（每个 [[a.b]] 追加一张表，如 [[models.sources]]）
//   - 键值  key = value  → 值类型：基本字符串 "…"、整数、布尔、字符串数组 ["a","b"]
//   - 点分表头路径（前缀表数组取其末元素，如 [[models.sources]] 追加到最近一张 models 表）
// 不支持（有意收窄）：多行字符串、日期、浮点、内联表、转义引号。
//
// 存储：arena 分配；Table/ArrayList 均堆分配（arena 稳定），Value 持嵌套指针不悬垂。
// std.ArrayList 为 Aligned 形态（无内建 allocator）：API 均显式传 gpa。
// 调用方持 arena 生命周期；解析失败返回 error，不 panic。

const std = @import("std");

/// 值类型。
pub const Kind = enum {
    string,
    integer,
    boolean,
    string_array,
    table,
    table_array,
};

pub const KV = struct {
    key: []const u8,
    value: Value,
};

/// 一个值（arena 持有嵌套；table/table_array 均指向堆上 arena 对象）。
pub const Value = struct {
    kind: Kind,
    str: []const u8 = "",
    i: i64 = 0,
    b: bool = false,
    str_arr: ?[]const []const u8 = null,
    table: ?*Table = null,
    table_arr: ?*std.ArrayList(Value) = null,

    pub fn asString(self: *const Value) ?[]const u8 {
        return if (self.kind == .string) self.str else null;
    }
    pub fn asInt(self: *const Value) ?i64 {
        return if (self.kind == .integer) self.i else null;
    }
    pub fn asBool(self: *const Value) ?bool {
        return if (self.kind == .boolean) self.b else null;
    }
    pub fn asStrArray(self: *const Value) ?[]const []const u8 {
        return if (self.kind == .string_array) self.str_arr.? else null;
    }
    pub fn asTable(self: *const Value) ?*Table {
        return if (self.kind == .table) self.table.? else null;
    }
    pub fn asTableArray(self: *const Value) ?*std.ArrayList(Value) {
        return if (self.kind == .table_array) self.table_arr.? else null;
    }
};

/// 一张表：键 → 值（保书写序，供稳定展示）。
pub const Table = struct {
    a: std.mem.Allocator,
    entries: std.ArrayList(KV),

    pub fn init(a: std.mem.Allocator) Table {
        return .{ .a = a, .entries = .empty };
    }
    pub fn deinit(self: *Table) void {
        self.entries.deinit(self.a);
    }
    /// 取键（不存在 → null）。
    pub fn get(self: *const Table, key: []const u8) ?*const Value {
        for (self.entries.items) |*kv| {
            if (std.mem.eql(u8, kv.key, key)) return &kv.value;
        }
        return null;
    }
    /// 写入标量（覆盖已有同键；不存在则追加）。
    pub fn putScalar(self: *Table, key: []const u8, v: Value) !void {
        for (self.entries.items) |*kv| {
            if (std.mem.eql(u8, kv.key, key)) {
                kv.value = v;
                return;
            }
        }
        try self.entries.append(self.a, .{ .key = try self.a.dupe(u8, key), .value = v });
    }
    /// 取或建表数组值（[[…]] 追加用）：不存在则建；存在须为 table_array。
    pub fn ensureTableArray(self: *Table, key: []const u8) !*std.ArrayList(Value) {
        if (self.get(key)) |v| {
            if (v.kind != .table_array or v.table_arr == null) return error.TomlTypeMismatch;
            return v.table_arr.?;
        }
        const arr = try self.a.create(std.ArrayList(Value));
        arr.* = .empty;
        const v = Value{ .kind = .table_array, .table_arr = arr };
        try self.entries.append(self.a, .{ .key = try self.a.dupe(u8, key), .value = v });
        return arr;
    }
    /// 取或建标量表值（[…] 下钻用）：不存在则建；存在须为 table。
    pub fn ensureTable(self: *Table, key: []const u8) !*Table {
        if (self.get(key)) |v| {
            if (v.kind != .table or v.table == null) return error.TomlTypeMismatch;
            return v.table.?;
        }
        const t = try self.a.create(Table);
        t.* = Table.init(self.a);
        const v = Value{ .kind = .table, .table = t };
        try self.entries.append(self.a, .{ .key = try self.a.dupe(u8, key), .value = v });
        return t;
    }
};

/// 解析 TOML 文本 → 根表（arena 持有所有嵌套；调用方须持 arena 直到用完 doc）。
pub fn parse(a: std.mem.Allocator, text: []const u8) !Table {
    var root = Table.init(a);
    errdefer root.deinit();

    // 当前"写入容器"：表头切换后，后续 key=value 落到这里；初始 = 根表。
    var cur: *Table = &root;

    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0) continue;
        if (line[0] == '#') continue; // 整行注释

        if (line[0] == '[') {
            // 表头：[[a.b]] 或 [a.b]
            var is_array = false;
            var inner = line[1..];
            if (inner.len > 0 and inner[0] == '[') {
                is_array = true;
                inner = inner[1..];
            }
            const end = std.mem.lastIndexOfScalar(u8, inner, ']') orelse return error.TomlBadHeader;
            var name = inner[0..end];
            // [[…]] 收尾为 ]]：剥掉多出的一个 ]
            if (is_array and name.len > 0 and name[name.len - 1] == ']') {
                name = name[0 .. name.len - 1];
            }
            name = std.mem.trim(u8, name, " \t");
            if (name.len == 0) return error.TomlBadHeader;

            cur = try descend(a, &root, name, is_array);
            continue;
        }

        // key = value
        const eq = std.mem.indexOfScalar(u8, line, '=') orelse return error.TomlBadLine;
        const key = std.mem.trim(u8, line[0..eq], " \t");
        if (key.len == 0) return error.TomlBadLine;
        var val_text = std.mem.trim(u8, line[eq + 1 ..], " \t");
        // 行尾注释（值非字符串/数组时 '#' 起注释；字符串数组含 '#' 不在支持范围）
        if (!std.mem.startsWith(u8, val_text, "\"") and !std.mem.startsWith(u8, val_text, "[")) {
            if (std.mem.indexOfScalar(u8, val_text, '#')) |h| val_text = val_text[0..h];
        }
        val_text = std.mem.trim(u8, val_text, " \t");
        const v = try parseValue(a, val_text);
        try cur.putScalar(key, v);
    }
    return root;
}

/// 按点分路径下钻：前缀段取已有表（表数组取其末元素）或建表，最后段按
/// is_array 决定建标量表（[…]）或追加表数组元素（[[…]]），返回该容器表。
fn descend(a: std.mem.Allocator, root: *Table, dotted: []const u8, is_array: bool) !*Table {
    const parts = try splitDotted(a, dotted);
    defer {
        for (parts) |p| a.free(p);
    }
    var t: *Table = root;
    const n = parts.len;
    for (parts[0 .. n - 1]) |p| {
        if (t.get(p)) |v| {
            if (v.kind == .table) {
                t = v.table.?;
            } else if (v.kind == .table_array) {
                const arr = v.table_arr.?;
                if (arr.items.len == 0) return error.TomlEmptyArray;
                t = arr.items[arr.items.len - 1].table orelse return error.TomlTypeMismatch;
            } else {
                return error.TomlTypeMismatch;
            }
        } else {
            t = try t.ensureTable(p); // 前缀未显式声明 → 建表容忍
        }
    }
    const leaf = parts[n - 1];
    if (is_array) {
        const arr = try t.ensureTableArray(leaf);
        const el = try a.create(Table);
        el.* = Table.init(a);
        try arr.append(a, Value{ .kind = .table, .table = el });
        return el;
    } else {
        return try t.ensureTable(leaf);
    }
}

fn splitDotted(a: std.mem.Allocator, dotted: []const u8) ![]const []const u8 {
    var out: std.ArrayList([]const u8) = .empty;
    var it = std.mem.splitScalar(u8, dotted, '.');
    while (it.next()) |s| {
        const seg = std.mem.trim(u8, s, " \t");
        if (seg.len == 0) continue;
        try out.append(a, try a.dupe(u8, seg));
    }
    return out.toOwnedSlice(a);
}

/// 解析一个标量/字符串数组值（本文件不支持内联表）。
fn parseValue(a: std.mem.Allocator, s: []const u8) !Value {
    if (s.len == 0) return error.TomlBadValue;
    switch (s[0]) {
        '"' => {
            if (s.len < 2 or s[s.len - 1] != '"') return error.TomlBadValue;
            const inner = s[1 .. s.len - 1];
            return .{ .kind = .string, .str = try a.dupe(u8, inner) };
        },
        '[' => {
            // 字符串数组 ["a","b",…]
            if (s.len < 2 or s[s.len - 1] != ']') return error.TomlBadValue;
            const inner = s[1 .. s.len - 1];
            var arr: std.ArrayList([]const u8) = .empty;
            var it = std.mem.splitScalar(u8, inner, ',');
            while (it.next()) |item| {
                const t = std.mem.trim(u8, item, " \t");
                if (t.len == 0) continue;
                if (t.len < 2 or t[0] != '"' or t[t.len - 1] != '"') return error.TomlBadValue;
                try arr.append(a, try a.dupe(u8, t[1 .. t.len - 1]));
            }
            return .{ .kind = .string_array, .str_arr = try arr.toOwnedSlice(a) };
        },
        else => {
            // 布尔 / 整数
            if (std.mem.eql(u8, s, "true")) return .{ .kind = .boolean, .b = true };
            if (std.mem.eql(u8, s, "false")) return .{ .kind = .boolean, .b = false };
            const i = std.fmt.parseInt(i64, s, 10) catch return error.TomlBadValue;
            return .{ .kind = .integer, .i = i };
        },
    }
}

// ============================================================
// 单测
// ============================================================

const testing = std.testing;

test "parse meta + scalar" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const text =
        \\[meta]
        \\version = 1
        \\
    ;
    var doc = try parse(a, text);
    defer doc.deinit();
    try testing.expectEqual(@as(i64, 1), doc.get("meta").?.asTable().?.get("version").?.asInt().?);
}

test "parse models.toml 形状（tiers + models + 嵌套 sources 表数组）" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const text =
        \\[meta]
        \\version = 2
        \\
        \\[[tiers]]
        \\name = "16g"
        \\min_vram_gb = 12
        \\recommended = "qwen3-4b"
        \\models = ["qwen3-4b"]
        \\
        \\[[models]]
        \\id = "qwen3-4b"
        \\hf_id = "Qwen/Qwen3-4B-Instruct-2507"
        \\params_b = 4
        \\tool_call = true
        \\locale = ["zh", "en"]
        \\
        \\[[models.sources]]
        \\url = "http://127.0.0.1:18999/qwen3-4b.gguf"
        \\sha256 = "deadbeef"
        \\size = 2600000000
        \\
        \\[[models.sources]]
        \\url = "http://mirror.local/qwen3-4b.gguf"
        \\sha256 = "deadbeef"
        \\size = 2600000000
        \\
        \\[[models]]
        \\id = "qwen3-8b"
        \\hf_id = "Qwen/Qwen3-8B"
        \\params_b = 8
        \\tool_call = false
        \\locale = ["zh", "en"]
        \\
    ;
    var doc = try parse(a, text);
    defer doc.deinit();

    // meta
    try testing.expectEqual(@as(i64, 2), doc.get("meta").?.asTable().?.get("version").?.asInt().?);

    // tiers
    const tiers = doc.get("tiers").?.asTableArray().?;
    try testing.expectEqual(@as(usize, 1), tiers.items.len);
    const t0 = tiers.items[0].table.?;
    try testing.expectEqualStrings("16g", t0.get("name").?.asString().?);
    try testing.expectEqual(@as(i64, 12), t0.get("min_vram_gb").?.asInt().?);
    try testing.expectEqualStrings("qwen3-4b", t0.get("recommended").?.asString().?);
    try testing.expectEqual(@as(usize, 1), t0.get("models").?.asStrArray().?.len);

    // models
    const models = doc.get("models").?.asTableArray().?;
    try testing.expectEqual(@as(usize, 2), models.items.len);

    const m0 = models.items[0].table.?;
    try testing.expectEqualStrings("qwen3-4b", m0.get("id").?.asString().?);
    try testing.expect(m0.get("tool_call").?.asBool().?);
    try testing.expectEqual(@as(usize, 2), m0.get("locale").?.asStrArray().?.len);

    // models[0].sources（嵌套表数组）
    const src0 = m0.get("sources").?.asTableArray().?;
    try testing.expectEqual(@as(usize, 2), src0.items.len);
    try testing.expectEqualStrings("http://127.0.0.1:18999/qwen3-4b.gguf", src0.items[0].table.?.get("url").?.asString().?);
    try testing.expectEqualStrings("deadbeef", src0.items[0].table.?.get("sha256").?.asString().?);
    try testing.expectEqual(@as(i64, 2600000000), src0.items[0].table.?.get("size").?.asInt().?);
    try testing.expectEqualStrings("http://mirror.local/qwen3-4b.gguf", src0.items[1].table.?.get("url").?.asString().?);

    // models[1] 无 sources
    const m1 = models.items[1].table.?;
    try testing.expectEqualStrings("qwen3-8b", m1.get("id").?.asString().?);
    try testing.expect(!m1.get("tool_call").?.asBool().?);
    try testing.expect(m1.get("sources") == null);
}

test "parse 注释与空行" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const text =
        \\# 顶部注释
        \\
        \\[meta]  # 行尾注释
        \\version = 1
        \\
    ;
    var doc = try parse(a, text);
    defer doc.deinit();
    try testing.expectEqual(@as(i64, 1), doc.get("meta").?.asTable().?.get("version").?.asInt().?);
}

test "parse 非法输入返回 error 不 panic" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try testing.expectError(error.TomlBadHeader, parse(a, "[unclosed"));
    try testing.expectError(error.TomlBadLine, parse(a, "no_equals_here"));
    try testing.expectError(error.TomlBadValue, parse(a,
        \\[m]
        \\key = "
    ));
}
