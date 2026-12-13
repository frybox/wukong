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
    // 动态数组与固定数组、切片一样可以参与 len、at 和 for。
    const vec = "RVec(";
    if (std.mem.startsWith(u8, t, vec) and t.len > vec.len and t[t.len - 1] == ')')
        return t[vec.len .. t.len - 1];
    if (!std.mem.startsWith(u8, t, "[")) return null;
    const end = std.mem.indexOfScalar(u8, t, ']') orelse return null;
    return t[end + 1 ..];
}

pub const ResultParts = struct { payload: Text, err: Text };

/// 解析规范化的 Result 类型 RResult(载荷,错误类型)。旧式 RResult(载荷) 仍按内置 Error 解释。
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
    return .{ .payload = body, .err = "Error" };
}

pub const Field = struct {
    name: Text,
    typ: Text,

    fn less(_: void, a: Field, b: Field) bool {
        return std.mem.order(u8, a.name, b.name) == .lt;
    }
};

/// 函数可能产生的宿主副作用。集合是函数类型的一部分，调用者必须覆盖被调者。
pub const Effects = struct {
    file_read: bool = false,
    io_read: bool = false,
    io_write: bool = false,
    env_read: bool = false,
    clock_read: bool = false,
    random_read: bool = false,
    file_write: bool = false,
    process_exec: bool = false,
    net_connect: bool = false,
    net_listen: bool = false,
    tool_call: bool = false,

    pub const empty = Effects{};

    /// 当前版本认识的 Effect 位。新增 Effect 时同步更新掩码、规格和字节码版本。
    pub const known_mask: u16 = 0x7ff;

    /// 按规格中的名称构造只含一个 Effect 的集合；未知名称返回 null。
    pub fn fromName(name: Text) ?Effects {
        if (std.mem.eql(u8, name, "file.read")) return .{ .file_read = true };
        if (std.mem.eql(u8, name, "io.read")) return .{ .io_read = true };
        if (std.mem.eql(u8, name, "io.write")) return .{ .io_write = true };
        if (std.mem.eql(u8, name, "env.read")) return .{ .env_read = true };
        if (std.mem.eql(u8, name, "clock.read")) return .{ .clock_read = true };
        if (std.mem.eql(u8, name, "random.read")) return .{ .random_read = true };
        if (std.mem.eql(u8, name, "file.write")) return .{ .file_write = true };
        if (std.mem.eql(u8, name, "process.exec")) return .{ .process_exec = true };
        if (std.mem.eql(u8, name, "net.connect")) return .{ .net_connect = true };
        if (std.mem.eql(u8, name, "net.listen")) return .{ .net_listen = true };
        if (std.mem.eql(u8, name, "tool.call")) return .{ .tool_call = true };
        return null;
    }

    pub fn covers(self: Effects, needed: Effects) bool {
        return (!needed.file_read or self.file_read) and
            (!needed.io_read or self.io_read) and
            (!needed.io_write or self.io_write) and
            (!needed.env_read or self.env_read) and
            (!needed.clock_read or self.clock_read) and
            (!needed.random_read or self.random_read) and
            (!needed.file_write or self.file_write) and
            (!needed.process_exec or self.process_exec) and
            (!needed.net_connect or self.net_connect) and
            (!needed.net_listen or self.net_listen) and
            (!needed.tool_call or self.tool_call);
    }

    pub fn merge(self: Effects, other: Effects) Effects {
        return .{
            .file_read = self.file_read or other.file_read,
            .io_read = self.io_read or other.io_read,
            .io_write = self.io_write or other.io_write,
            .env_read = self.env_read or other.env_read,
            .clock_read = self.clock_read or other.clock_read,
            .random_read = self.random_read or other.random_read,
            .file_write = self.file_write or other.file_write,
            .process_exec = self.process_exec or other.process_exec,
            .net_connect = self.net_connect or other.net_connect,
            .net_listen = self.net_listen or other.net_listen,
            .tool_call = self.tool_call or other.tool_call,
        };
    }

    pub fn mask(self: Effects) u16 {
        return @as(u16, @intFromBool(self.file_read)) |
            @as(u16, @intFromBool(self.io_write)) << 1 |
            @as(u16, @intFromBool(self.env_read)) << 2 |
            @as(u16, @intFromBool(self.clock_read)) << 3 |
            @as(u16, @intFromBool(self.random_read)) << 4 |
            @as(u16, @intFromBool(self.file_write)) << 5 |
            @as(u16, @intFromBool(self.process_exec)) << 6 |
            @as(u16, @intFromBool(self.net_connect)) << 7 |
            @as(u16, @intFromBool(self.net_listen)) << 8 |
            @as(u16, @intFromBool(self.tool_call)) << 9 |
            @as(u16, @intFromBool(self.io_read)) << 10;
    }

    /// 返回第一个缺少的 Effect 名称，用于诊断。
    pub fn firstMissing(self: Effects, needed: Effects) ?[]const u8 {
        if (needed.file_read and !self.file_read) return "file.read";
        if (needed.io_read and !self.io_read) return "io.read";
        if (needed.io_write and !self.io_write) return "io.write";
        if (needed.env_read and !self.env_read) return "env.read";
        if (needed.clock_read and !self.clock_read) return "clock.read";
        if (needed.random_read and !self.random_read) return "random.read";
        if (needed.file_write and !self.file_write) return "file.write";
        if (needed.process_exec and !self.process_exec) return "process.exec";
        if (needed.net_connect and !self.net_connect) return "net.connect";
        if (needed.net_listen and !self.net_listen) return "net.listen";
        if (needed.tool_call and !self.tool_call) return "tool.call";
        return null;
    }
};

pub const FunctionType = struct {
    params: []const Text,
    result: Text,
    effects: Effects,
};

/// 函数类型的规范化驻留器。类型文本仍按字符串比较，结构信息用 get 查询。
pub const Functions = struct {
    keys: std.StringHashMapUnmanaged(Text) = .empty,
    defs: std.StringHashMapUnmanaged(FunctionType) = .empty,
    count: usize = 0,

    pub fn intern(r: *Functions, a: Allocator, params: []const Text, result: Text, effects: Effects) !Text {
        var key: std.ArrayList(u8) = .empty;
        for (params) |param| try key.print(a, "{s};", .{param});
        try key.print(a, "|{s}|{d}", .{ result, effects.mask() });
        const entry = try r.keys.getOrPut(a, key.items);
        if (entry.found_existing) return entry.value_ptr.*;
        const name = try std.fmt.allocPrint(a, "RFn{d}", .{r.count});
        r.count += 1;
        entry.value_ptr.* = name;
        try r.defs.put(a, name, .{ .params = try a.dupe(Text, params), .result = result, .effects = effects });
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
