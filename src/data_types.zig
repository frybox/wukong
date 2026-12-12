const std = @import("std");
const Text = []const u8;
const Allocator = std.mem.Allocator;

pub fn isFloat(t: Text) bool {
    return std.mem.eql(u8, t, "f32") or std.mem.eql(u8, t, "f64");
}

pub fn dimension(s: Text) ?usize {
    if (s.len == 0 or (s.len > 1 and s[0] == '0')) return null;
    for (s) |ch| if (!std.ascii.isDigit(ch)) return null;
    return std.fmt.parseInt(usize, s, 10) catch null;
}

fn digits(s: Text, i: *usize) bool {
    const start = i.*;
    while (i.* < s.len and std.ascii.isDigit(s[i.*])) i.* += 1;
    return i.* > start;
}

fn decimal(s: Text) bool {
    var i: usize = @intFromBool(std.mem.startsWith(u8, s, "-"));
    const start = i;
    if (!digits(s, &i) or (i - start > 1 and s[start] == '0')) return false;
    if (i < s.len and s[i] == '.') {
        i += 1;
        if (!digits(s, &i)) return false;
    }
    if (i < s.len and (s[i] == 'e' or s[i] == 'E')) {
        i += 1;
        if (i < s.len and (s[i] == '+' or s[i] == '-')) i += 1;
        if (!digits(s, &i)) return false;
    }
    return i == s.len;
}

pub fn floatBits(comptime F: type, s: Text) ?(if (F == f32) u32 else u64) {
    if (!decimal(s)) return null;
    const value = std.fmt.parseFloat(F, s) catch return null;
    return if (std.math.isFinite(value)) @bitCast(value) else null;
}

pub fn element(t: Text) ?Text {
    const slice = "[]const ";
    if (std.mem.startsWith(u8, t, slice)) return t[slice.len..];
    if (!std.mem.startsWith(u8, t, "[")) return null;
    const end = std.mem.indexOfScalar(u8, t, ']') orelse return null;
    return t[end + 1 ..];
}

pub const ResultParts = struct { payload: Text, err: Text };

/// 解析规范化的 Result 类型 RResult(载荷,错误类型)。旧式 RResult(载荷) 仍按内置 errorcode 解释。
pub fn resultParts(t: Text) ?ResultParts {
    const prefix = "RResult(";
    if (!std.mem.startsWith(u8, t, prefix) or t.len <= prefix.len or t[t.len - 1] != ')') return null;
    const body = t[prefix.len .. t.len - 1];
    if (body.len == 0) return null;
    var depth: usize = 0;
    for (body, 0..) |ch, i| switch (ch) {
        '(' => depth += 1,
        ')' => {
            if (depth == 0) return null;
            depth -= 1;
        },
        ',' => if (depth == 0) {
            if (i == 0 or i + 1 == body.len) return null;
            return .{ .payload = body[0..i], .err = body[i + 1 ..] };
        },
        else => {},
    };
    if (depth != 0) return null;
    return .{ .payload = body, .err = "errorcode" };
}

pub const Field = struct {
    name: Text,
    typ: Text,

    fn less(_: void, a: Field, b: Field) bool {
        return std.mem.order(u8, a.name, b.name) == .lt;
    }
};

pub const FunctionType = struct {
    params: []const Text,
    result: Text,
    reads: bool,
};

/// 函数类型的规范化驻留器。类型文本仍按字符串比较，结构信息用 get 查询。
pub const Functions = struct {
    keys: std.StringHashMapUnmanaged(Text) = .empty,
    defs: std.StringHashMapUnmanaged(FunctionType) = .empty,
    count: usize = 0,

    pub fn intern(r: *Functions, a: Allocator, params: []const Text, result: Text, reads: bool) !Text {
        var key: std.ArrayList(u8) = .empty;
        for (params) |param| try key.print(a, "{s};", .{param});
        try key.print(a, "|{s}|{d}", .{ result, @intFromBool(reads) });
        const entry = try r.keys.getOrPut(a, key.items);
        if (entry.found_existing) return entry.value_ptr.*;
        const name = try std.fmt.allocPrint(a, "RFn{d}", .{r.count});
        r.count += 1;
        entry.value_ptr.* = name;
        try r.defs.put(a, name, .{ .params = try a.dupe(Text, params), .result = result, .reads = reads });
        return name;
    }

    pub fn get(r: *const Functions, name: Text) ?FunctionType {
        return r.defs.get(name);
    }
};

pub const Records = struct {
    shapes: std.StringHashMapUnmanaged(Text) = .empty,
    fields: std.StringHashMapUnmanaged([]const Field) = .empty,
    declarations: std.ArrayList(u8) = .empty,

    pub fn intern(r: *Records, a: Allocator, fields: []Field) !Text {
        std.mem.sort(Field, fields, {}, Field.less);
        var shape: std.ArrayList(u8) = .empty;
        for (fields, 0..) |field, i| {
            if (i > 0 and std.mem.eql(u8, fields[i - 1].name, field.name)) return error.DuplicateField;
            try shape.print(a, "f_{s}: {s},", .{ field.name, field.typ });
        }
        const entry = try r.shapes.getOrPut(a, shape.items);
        if (entry.found_existing) return entry.value_ptr.*;
        const name = try std.fmt.allocPrint(a, "RRecord{d}", .{r.fields.count()});
        entry.value_ptr.* = name;
        try r.fields.put(a, name, fields);
        try r.declarations.print(a, "const {s} = struct {{ {s} }};\n", .{ name, shape.items });
        return name;
    }
};

test "decimal floats reject host expressions and round directly to the declared width" {
    for ([_]Text{ "", "-", ".5", "0.", "01.1", "+1", "1e", "1e-", "1_0", "0xff", "NaN", "inf", "0x1p2", "1+2", "3.5e38", "１" }) |bad| {
        try std.testing.expect(floatBits(f32, bad) == null);
    }
    try std.testing.expectEqual(@as(?u32, 0x80000000), floatBits(f32, "-0"));
    try std.testing.expectEqual(@as(?u32, 0x3f800000), floatBits(f32, "1.000000059604644775390625"));
    try std.testing.expectEqual(@as(?u64, 1), floatBits(f64, "5E-324"));
    try std.testing.expect(floatBits(f64, "1e+309") == null);
}
