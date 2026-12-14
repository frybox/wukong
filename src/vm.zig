const std = @import("std");
const bytecode = @import("bytecode.zig");
const data = @import("data_types.zig");
const quota_alloc = @import("quota.zig");
const Text = []const u8;
const Allocator = std.mem.Allocator;
const Program = bytecode.Program;
const Op = bytecode.Op;

pub const max_call_depth = 64;
pub const ErrorCode = enum { Denied, Io, Invalid, EndOfInput, NotFound };
pub const ReadResult = union(enum) { ok: u8, err: ErrorCode };
pub const ReadGrant = struct { context: *anyopaque, read: *const fn (*anyopaque) ReadResult };

/// 工具调用在宿主侧的开始/结束事件。begin 的返回值决定是否授权，
/// end 只用于记录结果；VM 已执行的动作不会被回滚。
pub const ToolPhase = enum { begin, end };
pub const ToolEvent = struct {
    name: []const u8,
    args: []const u8,
    phase: ToolPhase,
    ok: bool,
    elapsed_ns: u64 = 0,
};
pub const ToolDecision = enum { allow, deny };

/// 执行配额。默认值让普通程序不受影响，同时给无限循环和工具风暴一个上限。
pub const Options = struct {
    max_steps: usize = 100_000_000,
    max_tool_calls: usize = 1000,
    /// 绝对单调时钟截止时间；null 表示不设截止。宿主没有时钟时忽略。
    deadline_ns: ?i96 = null,
    /// 本次执行允许的 Effect 掩码。默认允许全部已知位；嵌入宿主应显式收窄。
    allowed_effects: u16 = data.Effects.known_mask,
    /// VM 存活值的字节上限。默认 64 MiB；宿主可用 maxInt(usize) 取消上限。
    max_memory_bytes: usize = 64 * 1024 * 1024,
};

/// 宿主提供给程序的标准输出、标准错误、环境变量和命令行参数。
/// 所有回调都返回宿主已经检查过的结果；VM 不接触底层文件描述符。
pub const Host = struct {
    context: *anyopaque,
    write_out: *const fn (*anyopaque, []const u8) bool,
    write_err: *const fn (*anyopaque, []const u8) bool,
    env_get: *const fn (*anyopaque, []const u8) ?[]const u8,
    args: []const []const u8,
    /// 可选的参数访问器；用于让宿主记录审计事件后返回同一份参数。
    args_get: ?*const fn (*anyopaque) []const []const u8 = null,
    /// 可选的读取授权。CLI 把它接到标准输入；没有授权时 read_byte 返回 Denied。
    read: ?ReadGrant = null,
    /// 时钟和随机源。返回 null 表示宿主拒绝或系统调用失败。
    clock_mono_ns: ?*const fn (*anyopaque) ?u64 = null,
    clock_wall_ns: ?*const fn (*anyopaque) ?u64 = null,
    /// 只读单调时钟，不产生审计事件；用于截止时间和工具耗时。
    now_ns: ?*const fn (*anyopaque) ?u64 = null,
    random_u64: ?*const fn (*anyopaque) ?u64 = null,
    /// 文件系统调用统一走一个回调；路径策略、配额和审计由宿主决定。
    fs: ?*const fn (*anyopaque, FsOp, []const u8, []const u8) FsResult = null,
    /// 进程执行统一走一个回调；宿主负责参数、环境、cwd、管道和超时策略。
    proc: ?*const fn (*anyopaque, ProcRequest) ProcResult = null,
    /// 流式进程使用独立回调；句柄由宿主分配，close 释放，kill 取消。
    proc_stream: ?*const fn (*anyopaque, ProcStreamRequest) ProcStreamResult = null,
    /// 网络调用统一走一个回调；连接和监听句柄由宿主分配与回收。
    net: ?*const fn (*anyopaque, NetRequest) NetResult = null,
    /// 工具调用统一走一个回调；宿主按声明授权并记录审计事件。
    tool: ?*const fn (*anyopaque, ToolEvent) ToolDecision = null,
};

pub const FsOp = enum { read_text, read_bytes, write, append, remove, rename, list, cwd, exists, mkdir, stat };
pub const FileKind = enum { file, directory, other };
pub const FileStat = struct { size: u64, kind: FileKind };
pub const FsResult = union(enum) { bytes: []const u8, list: []const []const u8, boolean: bool, stat: FileStat, unit, err: ErrorCode };

/// 进程请求使用宿主已经收集好的字符串；回调返回前有效。
pub const ProcRequest = struct {
    program: []const u8,
    args: []const []const u8,
    /// null 表示继承父进程工作目录；否则是沙箱根内的相对路径。
    cwd: ?[]const u8 = null,
    stdin: []const u8 = "",
    /// null 表示继承父进程环境；非 null 时完整替换子进程环境。
    env: ?[]const []const u8 = null,
};

pub const ProcCompleted = struct {
    code: i32,
    signal: i32,
    stdout: []const u8,
    stderr: []const u8,
};

pub const ProcResult = union(enum) { completed: ProcCompleted, err: ErrorCode };

/// 流式进程的通道。stdin 只用于写入，stdout 和 stderr 只用于读取。
pub const ProcChannel = enum { stdin, stdout, stderr };
pub const ProcStreamOp = enum { spawn, read, write, wait, kill, close };

pub const ProcStreamRequest = struct {
    op: ProcStreamOp,
    handle: u32 = 0,
    channel: ProcChannel = .stdout,
    program: []const u8 = "",
    args: []const []const u8 = &.{},
    cwd: ?[]const u8 = null,
    env: ?[]const []const u8 = null,
    data: []const u8 = "",
    count: usize = 0,
};

pub const ProcTerm = struct { code: i32, signal: i32 };
pub const ProcStreamResult = union(enum) {
    handle: u32,
    bytes: []const u8,
    term: ProcTerm,
    unit,
    err: ErrorCode,
};

pub const NetOp = enum { connect, dns, read, write, close, listen, accept };

pub const NetRequest = struct {
    op: NetOp,
    handle: u32 = 0,
    host: []const u8 = "",
    port: u16 = 0,
    data: []const u8 = "",
    count: usize = 0,
};

pub const NetResult = union(enum) {
    handle: u32,
    bytes: []const u8,
    list: []const []const u8,
    unit,
    err: ErrorCode,
};

/// vec 和 StringBuilder 使用 capacity 作为可增长缓冲的大小，count 是已用长度；
/// 固定数组、字符串、记录和 JSON 的 capacity 为 0，values/bytes 的长度就是实际长度。
const Aggregate = struct {
    refs: usize = 1,
    values: []Value = &.{},
    bytes: []u8 = &.{},
    capacity: usize = 0,
    count: usize = 0,
    success: bool = false,
    /// 枚举值的变体序号；其他聚合类型不使用。
    tag: u32 = 0,
    json_kind: JsonKind = .none,
};
const Value = union(enum) { integer: i128, float: f64, boolean: bool, code: Text, cap, handle: u32, unit, function: u32, string: *Aggregate, bytes: *Aggregate, array: *Aggregate, record: *Aggregate, result: *Aggregate, builder: *Aggregate, json: *Aggregate, enumeration: *Aggregate };

const JsonKind = enum(u8) { none, null, boolean, integer, float, string, array, object };
const max_collection_bytes: usize = 16 << 20;
const max_vec_items: usize = 1 << 20;
const max_json_input: usize = 8 << 20;
const max_json_depth: usize = 128;
const max_tool_depth: usize = 32;

/// 工具清单里的类型定义：字段顺序与编译期记录布局一致（按名称排序）。
const ToolField = struct { name: []const u8, typ: []const u8 };
const ToolDef = struct { name: []const u8, description: []const u8, params: []const u8, result: []const u8 };
const ToolState = struct {
    /// 保留解析后的清单 JSON；工具名和类型名直接引用它的字符串。
    manifest: Value = .{ .unit = {} },
    tools_array: ?*Aggregate = null,
    defs: []ToolDef = &.{},
    types: std.StringHashMapUnmanaged([]ToolField) = .empty,
};

fn builtinError(e: ErrorCode) Text {
    return switch (e) {
        .Denied => "Error.Denied",
        .Io => "Error.Io",
        .Invalid => "Error.Invalid",
        .EndOfInput => "Error.EndOfInput",
        .NotFound => "Error.NotFound",
    };
}

fn aggregate(v: Value) ?*Aggregate {
    return switch (v) {
        .string, .bytes, .array, .record, .result, .builder, .json, .enumeration => |p| p,
        else => null,
    };
}
fn arrayCount(p: *const Aggregate) usize {
    return if (p.capacity > 0) p.count else p.values.len;
}
fn aggregateBytes(v: Value) ?[]const u8 {
    return switch (v) {
        .string, .bytes => |p| p.bytes,
        else => null,
    };
}
fn retain(v: Value) Value {
    if (aggregate(v)) |p| p.refs += 1;
    return v;
}
fn release(v: Value, a: Allocator) void {
    const p = aggregate(v) orelse return;
    p.refs -= 1;
    if (p.refs != 0) return;
    if (p.values.len > 0 and p.capacity > 0) {
        for (p.values[0..p.count]) |item| release(item, a);
    } else {
        for (p.values) |item| release(item, a);
    }
    a.free(p.values);
    a.free(p.bytes);
    a.destroy(p);
}
fn makeAggregate(a: Allocator, values: []const Value, success: bool) !Value {
    const p = try a.create(Aggregate);
    errdefer a.destroy(p);
    p.* = .{ .values = try a.alloc(Value, values.len), .success = success };
    for (values, p.values) |v, *dest| dest.* = retain(v);
    return if (success) .{ .result = p } else .{ .array = p };
}
fn makeString(a: Allocator, bytes: []const u8) !Value {
    const p = try a.create(Aggregate);
    errdefer a.destroy(p);
    p.* = .{ .bytes = try a.dupe(u8, bytes) };
    return .{ .string = p };
}
/// 由宿主字符串构造只读字符串数组；所有权转移给返回值。
fn makeStringArray(a: Allocator, items: []const []const u8) !Value {
    const vals = try a.alloc(Value, items.len);
    var created: usize = 0;
    errdefer {
        for (vals[0..created]) |v| release(v, a);
        a.free(vals);
    }
    for (items, 0..) |item, i| {
        vals[i] = try makeString(a, item);
        created += 1;
    }
    const out = try makeAggregate(a, vals, false);
    for (vals) |v| release(v, a);
    a.free(vals);
    return out;
}
fn makeBytes(a: Allocator, bytes: []const u8) !Value {
    const p = try a.create(Aggregate);
    errdefer a.destroy(p);
    p.* = .{ .bytes = try a.dupe(u8, bytes) };
    return .{ .bytes = p };
}
fn makeVec(a: Allocator, values: []const Value) !Value {
    const capacity = @max(values.len, 4);
    const p = try a.create(Aggregate);
    errdefer a.destroy(p);
    p.* = .{ .values = try a.alloc(Value, capacity), .capacity = capacity, .count = values.len };
    for (p.values) |*dest| dest.* = .{ .unit = {} };
    for (values, p.values[0..values.len]) |v, *dest| dest.* = retain(v);
    return .{ .array = p };
}
fn makeBuilder(a: Allocator) !Value {
    const capacity: usize = 64;
    const p = try a.create(Aggregate);
    errdefer a.destroy(p);
    p.* = .{ .bytes = try a.alloc(u8, capacity), .capacity = capacity };
    return .{ .builder = p };
}
fn makeJson(a: Allocator, kind: JsonKind, values: []const Value) !Value {
    const p = try a.create(Aggregate);
    errdefer a.destroy(p);
    p.* = .{ .json_kind = kind, .values = try a.alloc(Value, values.len) };
    for (values, p.values) |v, *dest| dest.* = retain(v);
    return .{ .json = p };
}
fn makeJsonOwned(a: Allocator, kind: JsonKind, values: []Value) !Value {
    const p = try a.create(Aggregate);
    p.* = .{ .json_kind = kind, .values = values };
    return .{ .json = p };
}
fn makeJsonString(a: Allocator, bytes: []const u8) !Value {
    const p = try a.create(Aggregate);
    errdefer a.destroy(p);
    p.* = .{ .json_kind = .string, .bytes = try a.dupe(u8, bytes) };
    return .{ .json = p };
}
fn makeJsonNumber(a: Allocator, n: i128, float: ?f64) !Value {
    const p = try a.create(Aggregate);
    errdefer a.destroy(p);
    p.* = .{ .json_kind = if (float == null) .integer else .float, .values = try a.alloc(Value, 1) };
    p.values[0] = if (float) |f| .{ .float = f } else .{ .integer = n };
    return .{ .json = p };
}
fn ok(a: Allocator, v: Value) !Value {
    return makeAggregate(a, &.{v}, true);
}
fn failure(a: Allocator, e: ErrorCode) !Value {
    const p = try a.create(Aggregate);
    p.* = .{ .success = false, .values = try a.alloc(Value, 1) };
    p.values[0] = .{ .code = builtinError(e) };
    return .{ .result = p };
}
fn fits(t: Text, n: i128) bool {
    inline for (.{ i8, i16, i32, i64, u8, u16, u32, u64, usize }) |T| if (std.mem.eql(u8, t, @typeName(T))) return std.math.cast(T, n) != null;
    return true;
}
fn parseLiteral(t: Text, s: Text) !Value {
    if (std.mem.eql(u8, t, "unit")) return .{ .unit = {} };
    if (std.mem.eql(u8, t, "bool")) return .{ .boolean = std.mem.eql(u8, s, "true") };
    if (std.mem.eql(u8, t, "f32") or std.mem.eql(u8, t, "f64")) return .{ .float = std.fmt.parseFloat(f64, s) catch return error.InvalidBytecode };
    const n = std.fmt.parseInt(i128, s, 10) catch return error.InvalidBytecode;
    if (!fits(t, n)) return error.IntegerOverflow;
    return .{ .integer = n };
}
fn binary(type_flags: u8, op: u8, x: Value, y: Value) !Value {
    if (x == .float and y == .float) {
        const a: f64 = if (type_flags == 2) @floatCast(@as(f32, @floatCast(x.float))) else x.float;
        const b: f64 = if (type_flags == 2) @floatCast(@as(f32, @floatCast(y.float))) else y.float;
        return switch (op) {
            5 => .{ .boolean = a == b },
            6 => .{ .boolean = a < b },
            7 => .{ .boolean = a > b },
            8 => .{ .boolean = a <= b },
            9 => .{ .boolean = a >= b },
            0 => .{ .float = a + b },
            1 => .{ .float = a - b },
            2 => .{ .float = a * b },
            3 => .{ .float = a / b },
            else => error.InvalidBytecode,
        };
    }
    if (op == 5 and x == .boolean and y == .boolean) return .{ .boolean = x.boolean == y.boolean };
    if (op == 5 and x == .code and y == .code) return .{ .boolean = std.mem.eql(u8, x.code, y.code) };
    if (x != .integer or y != .integer) return error.InvalidBytecode;
    const a = x.integer;
    const b = y.integer;
    if ((op == 3 or op == 4) and b == 0) return error.DivisionByZero;
    if (op == 3 and type_flags == 12 and a == -2147483648 and b == -1) return error.IntegerOverflow;
    if (op >= 10) {
        const bits: u7 = switch (type_flags) {
            10, 14 => 8,
            11, 15 => 16,
            12, 16 => 32,
            13, 17, 18 => 64,
            else => return error.InvalidBytecode,
        };
        const signed = type_flags <= 13;
        const modulus: i128 = @as(i128, 1) << bits;
        const mask = modulus - 1;
        var value: i128 = switch (op) {
            10 => (a & mask) & (b & mask),
            11 => (a & mask) | (b & mask),
            12 => (a & mask) ^ (b & mask),
            13, 14 => blk: {
                if (b < 0 or b >= bits) return error.IntegerOverflow;
                if (op == 13) break :blk ((a & mask) << @intCast(b)) & mask;
                break :blk if (signed) a >> @intCast(b) else (a & mask) >> @intCast(b);
            },
            else => return error.InvalidBytecode,
        };
        // 有符号右移已经保留符号位，不能再按宽度做一次符号扩展。
        if (signed and op != 14 and (value & (modulus >> 1)) != 0) value -= modulus;
        return .{ .integer = value };
    }
    const result: Value = switch (op) {
        5 => .{ .boolean = a == b },
        6 => .{ .boolean = a < b },
        7 => .{ .boolean = a > b },
        8 => .{ .boolean = a <= b },
        9 => .{ .boolean = a >= b },
        0 => .{ .integer = std.math.add(i128, a, b) catch return error.IntegerOverflow },
        1 => .{ .integer = std.math.sub(i128, a, b) catch return error.IntegerOverflow },
        2 => .{ .integer = std.math.mul(i128, a, b) catch return error.IntegerOverflow },
        3 => .{ .integer = @divTrunc(a, b) },
        4 => .{ .integer = @mod(a, @as(i128, @intCast(@abs(b)))) },
        else => return error.InvalidBytecode,
    };
    if (result == .integer) switch (type_flags) {
        12 => if (result.integer < -2147483648 or result.integer > 2147483647) return error.IntegerOverflow,
        17 => if (result.integer < 0 or result.integer > 18446744073709551615) return error.IntegerOverflow,
        14 => if (result.integer < 0 or result.integer > 255) return error.IntegerOverflow,
        else => {},
    };
    return result;
}

fn appendLimited(out: *std.ArrayList(u8), a: Allocator, bytes: []const u8) !void {
    if (out.items.len + bytes.len > max_collection_bytes) return error.LimitExceeded;
    try out.appendSlice(a, bytes);
}

fn appendScalar(out: *std.ArrayList(u8), a: Allocator, value: Value) !void {
    switch (value) {
        .integer => |n| {
            var buffer: [64]u8 = undefined;
            const text = std.fmt.bufPrint(&buffer, "{d}", .{n}) catch return error.InvalidBytecode;
            try appendLimited(out, a, text);
        },
        .float => |f| {
            var buffer: [64]u8 = undefined;
            const text = std.fmt.bufPrint(&buffer, "{d}", .{f}) catch return error.InvalidBytecode;
            try appendLimited(out, a, text);
        },
        .boolean => |b| try appendLimited(out, a, if (b) "true" else "false"),
        .string => |p| try appendLimited(out, a, p.bytes),
        .json => |p| try jsonSerializeTo(out, a, p),
        else => return error.InvalidBytecode,
    }
}

fn formatValue(out: *std.ArrayList(u8), a: Allocator, template: []const u8, args: []const Value) !void {
    var i: usize = 0;
    var next: usize = 0;
    while (i < template.len) {
        const ch = template[i];
        if (ch == '{') {
            if (i + 1 < template.len and template[i + 1] == '{') {
                try appendLimited(out, a, "{");
                i += 2;
                continue;
            }
            const offset = std.mem.indexOfScalar(u8, template[i + 1 ..], '}') orelse return error.InvalidBytecode;
            const end = i + 1 + offset;
            const spec = template[i + 1 .. end];
            i = end + 1;
            var index: usize = undefined;
            var rest = spec;
            if (rest.len > 0 and std.ascii.isDigit(rest[0])) {
                var n: usize = 0;
                var used: usize = 0;
                while (used < rest.len and std.ascii.isDigit(rest[used])) : (used += 1) {
                    n = std.math.mul(usize, n, 10) catch return error.InvalidBytecode;
                    n = std.math.add(usize, n, rest[used] - '0') catch return error.InvalidBytecode;
                }
                index = n;
                rest = rest[used..];
            } else {
                index = next;
                next += 1;
            }
            if (index >= args.len) return error.InvalidBytecode;
            const value = args[index];
            if (rest.len == 0) {
                try appendScalar(out, a, value);
            } else if (rest.len == 2 and rest[0] == ':') {
                const kind = rest[1];
                switch (kind) {
                    'x', 'X', 'o', 'b' => {
                        if (value != .integer) return error.InvalidBytecode;
                        var buffer: [80]u8 = undefined;
                        const text = switch (kind) {
                            'x' => std.fmt.bufPrint(&buffer, "{x}", .{@as(u128, @bitCast(value.integer))}) catch return error.InvalidBytecode,
                            'X' => std.fmt.bufPrint(&buffer, "{X}", .{@as(u128, @bitCast(value.integer))}) catch return error.InvalidBytecode,
                            'o' => std.fmt.bufPrint(&buffer, "{o}", .{@as(u128, @bitCast(value.integer))}) catch return error.InvalidBytecode,
                            else => std.fmt.bufPrint(&buffer, "{b}", .{@as(u128, @bitCast(value.integer))}) catch return error.InvalidBytecode,
                        };
                        try appendLimited(out, a, text);
                    },
                    else => return error.InvalidBytecode,
                }
            } else if (rest.len >= 3 and rest[0] == ':' and rest[1] == '.' and std.ascii.isDigit(rest[2])) {
                if (value != .float) return error.InvalidBytecode;
                const precision = std.fmt.parseInt(usize, rest[2..], 10) catch return error.InvalidBytecode;
                if (precision > 32) return error.InvalidBytecode;
                var buffer: [512]u8 = undefined;
                const text = std.fmt.bufPrint(&buffer, "{d:.[1]}", .{ value.float, precision }) catch return error.InvalidBytecode;
                try appendLimited(out, a, text);
            } else return error.InvalidBytecode;
        } else if (ch == '}') {
            if (i + 1 < template.len and template[i + 1] == '}') {
                try appendLimited(out, a, "}");
                i += 2;
                continue;
            }
            return error.InvalidBytecode;
        } else {
            const start = i;
            while (i < template.len and template[i] != '{' and template[i] != '}') i += 1;
            try appendLimited(out, a, template[start..i]);
        }
    }
}

fn jsonTypeName(p: *const Aggregate) Text {
    return switch (p.json_kind) {
        .null => "null",
        .boolean => "bool",
        .integer => "int",
        .float => "float",
        .string => "string",
        .array => "array",
        .object => "object",
        .none => "none",
    };
}

fn jsonEscape(out: *std.ArrayList(u8), a: Allocator, bytes: []const u8) !void {
    try appendLimited(out, a, "\"");
    for (bytes) |b| switch (b) {
        '"' => try appendLimited(out, a, "\\\""),
        '\\' => try appendLimited(out, a, "\\\\"),
        8 => try appendLimited(out, a, "\\b"),
        12 => try appendLimited(out, a, "\\f"),
        '\n' => try appendLimited(out, a, "\\n"),
        '\r' => try appendLimited(out, a, "\\r"),
        '\t' => try appendLimited(out, a, "\\t"),
        else => if (b < 0x20) {
            var buffer: [8]u8 = undefined;
            const text = std.fmt.bufPrint(&buffer, "\\u{x:0>4}", .{b}) catch return error.InvalidBytecode;
            try appendLimited(out, a, text);
        } else try appendLimited(out, a, &[_]u8{b}),
    };
    try appendLimited(out, a, "\"");
}

fn jsonSerializeTo(out: *std.ArrayList(u8), a: Allocator, p: *const Aggregate) !void {
    switch (p.json_kind) {
        .null => try appendLimited(out, a, "null"),
        .boolean => try appendLimited(out, a, if (p.values.len > 0 and p.values[0] == .boolean and p.values[0].boolean) "true" else "false"),
        .integer => {
            if (p.values.len == 0 or p.values[0] != .integer) return error.InvalidBytecode;
            var buffer: [64]u8 = undefined;
            const text = std.fmt.bufPrint(&buffer, "{d}", .{p.values[0].integer}) catch return error.InvalidBytecode;
            try appendLimited(out, a, text);
        },
        .float => {
            if (p.values.len == 0 or p.values[0] != .float) return error.InvalidBytecode;
            var buffer: [64]u8 = undefined;
            const text = std.fmt.bufPrint(&buffer, "{d}", .{p.values[0].float}) catch return error.InvalidBytecode;
            try appendLimited(out, a, text);
        },
        .string => try jsonEscape(out, a, p.bytes),
        .array => {
            try appendLimited(out, a, "[");
            for (p.values, 0..) |item, i| {
                if (i > 0) try appendLimited(out, a, ",");
                if (item != .json) return error.InvalidBytecode;
                try jsonSerializeTo(out, a, item.json);
            }
            try appendLimited(out, a, "]");
        },
        .object => {
            if (p.values.len % 2 != 0) return error.InvalidBytecode;
            try appendLimited(out, a, "{");
            var i: usize = 0;
            while (i < p.values.len) : (i += 2) {
                if (i > 0) try appendLimited(out, a, ",");
                if (p.values[i] != .string or p.values[i + 1] != .json) return error.InvalidBytecode;
                try jsonEscape(out, a, p.values[i].string.bytes);
                try appendLimited(out, a, ":");
                try jsonSerializeTo(out, a, p.values[i + 1].json);
            }
            try appendLimited(out, a, "}");
        },
        .none => return error.InvalidBytecode,
    }
}

const JsonParser = struct {
    a: Allocator,
    text: []const u8,
    i: usize = 0,

    fn errorValue() error{InvalidJson} {
        return error.InvalidJson;
    }
    fn skip(self: *JsonParser) void {
        while (self.i < self.text.len and switch (self.text[self.i]) {
            ' ', '\t', '\r', '\n' => true,
            else => false,
        }) self.i += 1;
    }
    fn expect(self: *JsonParser, literal: []const u8) !void {
        if (self.i + literal.len > self.text.len or !std.mem.eql(u8, self.text[self.i .. self.i + literal.len], literal)) return errorValue();
        self.i += literal.len;
    }
    fn parseHex4(self: *JsonParser) !u16 {
        if (self.i + 4 > self.text.len) return errorValue();
        const chunk = self.text[self.i .. self.i + 4];
        self.i += 4;
        return std.fmt.parseInt(u16, chunk, 16) catch errorValue();
    }
    fn parseString(self: *JsonParser) ![]u8 {
        if (self.i >= self.text.len or self.text[self.i] != '"') return errorValue();
        self.i += 1;
        var out: std.ArrayList(u8) = .empty;
        while (self.i < self.text.len) {
            const c = self.text[self.i];
            self.i += 1;
            if (c == '"') {
                if (!std.unicode.utf8ValidateSlice(out.items)) return errorValue();
                return out.toOwnedSlice(self.a);
            }
            if (c < 0x20) return errorValue();
            if (c != '\\') {
                try out.append(self.a, c);
                continue;
            }
            if (self.i >= self.text.len) return errorValue();
            const escape = self.text[self.i];
            self.i += 1;
            switch (escape) {
                '"' => try out.append(self.a, '"'),
                '\\' => try out.append(self.a, '\\'),
                '/' => try out.append(self.a, '/'),
                'b' => try out.append(self.a, 8),
                'f' => try out.append(self.a, 12),
                'n' => try out.append(self.a, '\n'),
                'r' => try out.append(self.a, '\r'),
                't' => try out.append(self.a, '\t'),
                'u' => {
                    const first = try self.parseHex4();
                    var codepoint: u21 = first;
                    if (first >= 0xD800 and first <= 0xDBFF) {
                        if (self.i + 2 > self.text.len or self.text[self.i] != '\\' or self.text[self.i + 1] != 'u') return errorValue();
                        self.i += 2;
                        const second = try self.parseHex4();
                        if (second < 0xDC00 or second > 0xDFFF) return errorValue();
                        codepoint = @intCast(0x10000 + (@as(u32, first - 0xD800) << 10) + (second - 0xDC00));
                    } else if (first >= 0xDC00 and first <= 0xDFFF) return errorValue();
                    var buffer: [4]u8 = undefined;
                    const n = std.unicode.utf8Encode(codepoint, &buffer) catch return errorValue();
                    try out.appendSlice(self.a, buffer[0..n]);
                },
                else => return errorValue(),
            }
        }
        return errorValue();
    }
    fn parseNumber(self: *JsonParser) !Value {
        const start = self.i;
        if (self.i < self.text.len and self.text[self.i] == '-') self.i += 1;
        if (self.i >= self.text.len) return errorValue();
        if (self.text[self.i] == '0') {
            self.i += 1;
            if (self.i < self.text.len and std.ascii.isDigit(self.text[self.i])) return errorValue();
        } else if (self.text[self.i] >= '1' and self.text[self.i] <= '9') {
            while (self.i < self.text.len and std.ascii.isDigit(self.text[self.i])) self.i += 1;
        } else return errorValue();
        var floating = false;
        if (self.i < self.text.len and self.text[self.i] == '.') {
            floating = true;
            self.i += 1;
            const digits_start = self.i;
            while (self.i < self.text.len and std.ascii.isDigit(self.text[self.i])) self.i += 1;
            if (self.i == digits_start) return errorValue();
        }
        if (self.i < self.text.len and (self.text[self.i] == 'e' or self.text[self.i] == 'E')) {
            floating = true;
            self.i += 1;
            if (self.i < self.text.len and (self.text[self.i] == '+' or self.text[self.i] == '-')) self.i += 1;
            const digits_start = self.i;
            while (self.i < self.text.len and std.ascii.isDigit(self.text[self.i])) self.i += 1;
            if (self.i == digits_start) return errorValue();
        }
        const slice = self.text[start..self.i];
        if (!floating) {
            if (std.fmt.parseInt(i128, slice, 10)) |n| {
                return makeJsonNumber(self.a, n, null);
            } else |_| {}
        }
        const f = std.fmt.parseFloat(f64, slice) catch return errorValue();
        if (!std.math.isFinite(f)) return errorValue();
        return makeJsonNumber(self.a, 0, f);
    }
    fn parseValue(self: *JsonParser, depth: usize) !Value {
        if (depth > max_json_depth) return errorValue();
        self.skip();
        if (self.i >= self.text.len) return errorValue();
        switch (self.text[self.i]) {
            'n' => {
                try self.expect("null");
                return makeJson(self.a, .null, &.{});
            },
            't' => {
                try self.expect("true");
                return makeJson(self.a, .boolean, &.{.{ .boolean = true }});
            },
            'f' => {
                try self.expect("false");
                return makeJson(self.a, .boolean, &.{.{ .boolean = false }});
            },
            '"' => {
                const bytes = try self.parseString();
                defer self.a.free(bytes);
                return makeJsonString(self.a, bytes);
            },
            '[' => {
                self.i += 1;
                var items: std.ArrayList(Value) = .empty;
                self.skip();
                if (self.i < self.text.len and self.text[self.i] == ']') {
                    self.i += 1;
                    return makeJsonOwned(self.a, .array, try items.toOwnedSlice(self.a));
                }
                while (true) {
                    const item = try self.parseValue(depth + 1);
                    if (item != .json) return errorValue();
                    try items.append(self.a, item);
                    self.skip();
                    if (self.i >= self.text.len) return errorValue();
                    if (self.text[self.i] == ',') {
                        self.i += 1;
                        continue;
                    }
                    if (self.text[self.i] == ']') {
                        self.i += 1;
                        break;
                    }
                    return errorValue();
                }
                return makeJsonOwned(self.a, .array, try items.toOwnedSlice(self.a));
            },
            '{' => {
                self.i += 1;
                var items: std.ArrayList(Value) = .empty;
                self.skip();
                if (self.i < self.text.len and self.text[self.i] == '}') {
                    self.i += 1;
                    return makeJsonOwned(self.a, .object, try items.toOwnedSlice(self.a));
                }
                while (true) {
                    self.skip();
                    const key = try self.parseString();
                    defer self.a.free(key);
                    self.skip();
                    if (self.i >= self.text.len or self.text[self.i] != ':') return errorValue();
                    self.i += 1;
                    try items.append(self.a, try makeString(self.a, key));
                    const value = try self.parseValue(depth + 1);
                    if (value != .json) return errorValue();
                    try items.append(self.a, value);
                    self.skip();
                    if (self.i >= self.text.len) return errorValue();
                    if (self.text[self.i] == ',') {
                        self.i += 1;
                        continue;
                    }
                    if (self.text[self.i] == '}') {
                        self.i += 1;
                        break;
                    }
                    return errorValue();
                }
                return makeJsonOwned(self.a, .object, try items.toOwnedSlice(self.a));
            },
            '-', '0'...'9' => return self.parseNumber(),
            else => return errorValue(),
        }
    }
    fn parse(self: *JsonParser) !Value {
        if (self.text.len > max_json_input) return errorValue();
        const value = try self.parseValue(0);
        self.skip();
        if (self.i != self.text.len) return errorValue();
        return value;
    }
};

fn parseJson(a: Allocator, text: []const u8) !Value {
    var parser: JsonParser = .{ .a = a, .text = text };
    return parser.parse();
}

fn jsonGet(p: *const Aggregate, key: []const u8) ?*Aggregate {
    if (p.json_kind != .object or p.values.len % 2 != 0) return null;
    var i: usize = 0;
    while (i < p.values.len) : (i += 2) {
        if (p.values[i] == .string and std.mem.eql(u8, p.values[i].string.bytes, key)) {
            return if (p.values[i + 1] == .json) p.values[i + 1].json else null;
        }
    }
    return null;
}

fn jsonDeepEqual(x: *const Aggregate, y: *const Aggregate) bool {
    if (x.json_kind != y.json_kind) return false;
    switch (x.json_kind) {
        .null => return true,
        .boolean, .integer, .float => {
            if (x.values.len == 0 or y.values.len == 0) return false;
            return switch (x.values[0]) {
                .boolean => |b| y.values[0] == .boolean and y.values[0].boolean == b,
                .integer => |n| y.values[0] == .integer and y.values[0].integer == n,
                .float => |f| y.values[0] == .float and y.values[0].float == f,
                else => false,
            };
        },
        .string => return std.mem.eql(u8, x.bytes, y.bytes),
        .array => {
            if (x.values.len != y.values.len) return false;
            for (x.values, y.values) |a, b| {
                if (a != .json or b != .json or !jsonDeepEqual(a.json, b.json)) return false;
            }
            return true;
        },
        .object => {
            if (x.values.len != y.values.len) return false;
            var i: usize = 0;
            while (i < x.values.len) : (i += 2) {
                if (x.values[i] != .string) return false;
                const other = jsonGet(y, x.values[i].string.bytes) orelse return false;
                if (x.values[i + 1] != .json or !jsonDeepEqual(x.values[i + 1].json, other)) return false;
            }
            return true;
        },
        .none => return false,
    }
}

fn jsonTypeMatches(name: []const u8, p: *const Aggregate) bool {
    if (std.mem.eql(u8, name, "any")) return true;
    if (std.mem.eql(u8, name, "null")) return p.json_kind == .null;
    if (std.mem.eql(u8, name, "bool") or std.mem.eql(u8, name, "boolean")) return p.json_kind == .boolean;
    if (std.mem.eql(u8, name, "int") or std.mem.eql(u8, name, "integer")) return p.json_kind == .integer;
    if (std.mem.eql(u8, name, "float") or std.mem.eql(u8, name, "number")) return p.json_kind == .float or p.json_kind == .integer;
    if (std.mem.eql(u8, name, "string")) return p.json_kind == .string;
    if (std.mem.eql(u8, name, "array")) return p.json_kind == .array;
    if (std.mem.eql(u8, name, "object")) return p.json_kind == .object;
    return false;
}

fn jsonValidate(a: Allocator, schema: *const Aggregate, value: *const Aggregate, depth: usize) !bool {
    if (depth > max_json_depth) return error.InvalidJson;
    switch (schema.json_kind) {
        .string => return jsonTypeMatches(schema.bytes, value),
        .object => {},
        else => return false,
    }
    if (jsonGet(schema, "const")) |constant| {
        if (!jsonDeepEqual(constant, value)) return false;
    }
    if (jsonGet(schema, "enum")) |options| {
        if (options.json_kind != .array) return false;
        var matched = false;
        for (options.values) |option| {
            if (option == .json and jsonDeepEqual(option.json, value)) {
                matched = true;
                break;
            }
        }
        if (!matched) return false;
    }
    if (jsonGet(schema, "type")) |kind| {
        var matched = false;
        if (kind.json_kind == .string) {
            matched = jsonTypeMatches(kind.bytes, value);
        } else if (kind.json_kind == .array) {
            for (kind.values) |entry| {
                if (entry == .json and entry.json.json_kind == .string and jsonTypeMatches(entry.json.bytes, value)) {
                    matched = true;
                    break;
                }
            }
        }
        if (!matched) return false;
    }
    if (value.json_kind == .array) {
        if (jsonGet(schema, "items")) |items| {
            for (value.values) |entry| {
                if (entry != .json or !try jsonValidate(a, items, entry.json, depth + 1)) return false;
            }
        }
        if (jsonGet(schema, "minItems")) |limit| {
            if (limit.json_kind != .integer or value.values.len < @as(usize, @intCast(@max(limit.values[0].integer, 0)))) return false;
        }
        if (jsonGet(schema, "maxItems")) |limit| {
            if (limit.json_kind != .integer or value.values.len > @as(usize, @intCast(@max(limit.values[0].integer, 0)))) return false;
        }
    }
    if (value.json_kind == .object) {
        if (jsonGet(schema, "required")) |required| {
            if (required.json_kind != .array) return false;
            for (required.values) |entry| {
                if (entry != .json or entry.json.json_kind != .string or jsonGet(value, entry.json.bytes) == null) return false;
            }
        }
        if (jsonGet(schema, "properties")) |properties| {
            if (properties.json_kind != .object or properties.values.len % 2 != 0) return false;
            var i: usize = 0;
            while (i < properties.values.len) : (i += 2) {
                if (properties.values[i] != .string or properties.values[i + 1] != .json) return false;
                if (jsonGet(value, properties.values[i].string.bytes)) |actual| {
                    if (!try jsonValidate(a, properties.values[i + 1].json, actual, depth + 1)) return false;
                }
            }
        }
    }
    return true;
}

fn integerType(t: Text) bool {
    inline for (.{ i8, i16, i32, i64, u8, u16, u32, u64, usize }) |I| if (std.mem.eql(u8, t, @typeName(I))) return true;
    return false;
}

fn fixedArrayLength(t: Text) ?usize {
    if (t.len < 3 or t[0] != '[') return null;
    const end = std.mem.indexOfScalar(u8, t, ']') orelse return null;
    return std.fmt.parseInt(usize, t[1..end], 10) catch null;
}

fn jsonStringField(p: *const Aggregate, key: []const u8) ?[]const u8 {
    const value = jsonGet(p, key) orelse return null;
    if (value.json_kind != .string) return null;
    return value.bytes;
}

/// JSON 值转成工具参数。记录按清单里的字段顺序构造，与编译期的字段序号一致。
fn jsonToValue(a: Allocator, state: *ToolState, p: *Aggregate, typ: []const u8, depth: usize) !Value {
    if (depth > max_tool_depth) return error.Invalid;
    if (data.resultParts(typ)) |parts| {
        if (p.json_kind != .object) return error.Invalid;
        const flag = jsonGet(p, "ok") orelse return error.Invalid;
        if (flag.json_kind != .boolean or flag.values.len == 0) return error.Invalid;
        if (flag.values[0].boolean) {
            const payload = jsonGet(p, "value") orelse return error.Invalid;
            const inner = try jsonToValue(a, state, payload, parts.payload, depth + 1);
            errdefer release(inner, a);
            const out = try a.create(Aggregate);
            out.* = .{ .success = true, .values = try a.alloc(Value, 1) };
            out.values[0] = inner;
            return .{ .result = out };
        }
        const message = jsonGet(p, "err") orelse return error.Invalid;
        if (message.json_kind != .string) return error.Invalid;
        const out = try a.create(Aggregate);
        errdefer a.destroy(out);
        out.* = .{ .success = false, .values = try a.alloc(Value, 1) };
        out.values[0] = .{ .code = try a.dupe(u8, message.bytes) };
        return .{ .result = out };
    }
    if (std.mem.eql(u8, typ, "Json")) return retain(.{ .json = p });
    if (std.mem.eql(u8, typ, "unit")) return if (p.json_kind == .null) .{ .unit = {} } else error.Invalid;
    if (std.mem.eql(u8, typ, "bool")) return if (p.json_kind == .boolean and p.values.len > 0) p.values[0] else error.Invalid;
    if (std.mem.eql(u8, typ, "RString")) return if (p.json_kind == .string) makeString(a, p.bytes) else error.Invalid;
    if (std.mem.eql(u8, typ, "[]const u8")) return if (p.json_kind == .string) makeBytes(a, p.bytes) else error.Invalid;
    if (std.mem.eql(u8, typ, "f32") or std.mem.eql(u8, typ, "f64")) {
        const number: f64 = if (p.json_kind == .float and p.values.len > 0)
            p.values[0].float
        else if (p.json_kind == .integer and p.values.len > 0)
            @floatFromInt(p.values[0].integer)
        else
            return error.Invalid;
        return .{ .float = if (std.mem.eql(u8, typ, "f32")) @floatCast(@as(f32, @floatCast(number))) else number };
    }
    if (integerType(typ)) {
        if (p.json_kind != .integer or p.values.len == 0) return error.Invalid;
        const number = p.values[0].integer;
        if (!fits(typ, number)) return error.Invalid;
        return .{ .integer = number };
    }
    if (state.types.get(typ)) |fields| {
        if (p.json_kind != .object) return error.Invalid;
        const values = try a.alloc(Value, fields.len);
        var created: usize = 0;
        errdefer {
            for (values[0..created]) |item| release(item, a);
            a.free(values);
        }
        for (fields, 0..) |field, i| {
            const item = jsonGet(p, field.name) orelse return error.Invalid;
            values[i] = try jsonToValue(a, state, item, field.typ, depth + 1);
            created += 1;
        }
        const out = try a.create(Aggregate);
        out.* = .{ .values = values };
        return .{ .array = out };
    }
    if (data.element(typ)) |item| {
        if (p.json_kind != .array) return error.Invalid;
        if (fixedArrayLength(typ)) |expected| if (expected != p.values.len) return error.Invalid;
        const values = try a.alloc(Value, p.values.len);
        var created: usize = 0;
        errdefer {
            for (values[0..created]) |value| release(value, a);
            a.free(values);
        }
        for (p.values, 0..) |element, i| {
            values[i] = try jsonToValue(a, state, element.json, item, depth + 1);
            created += 1;
        }
        if (std.mem.startsWith(u8, typ, "RVec(")) {
            const out = try makeVec(a, values);
            for (values) |value| release(value, a);
            a.free(values);
            return out;
        }
        const out = try a.create(Aggregate);
        out.* = .{ .values = values };
        return .{ .array = out };
    }
    return error.Invalid;
}

/// 工具返回值转成 JSON。类型文本决定记录字段和数组元素的结构。
fn valueToJson(a: Allocator, state: *ToolState, value: Value, typ: []const u8, depth: usize) !Value {
    if (depth > max_tool_depth) return error.Invalid;
    if (std.mem.eql(u8, typ, "Json")) {
        if (value != .json) return error.Invalid;
        return retain(value);
    }
    if (std.mem.eql(u8, typ, "unit")) {
        if (value != .unit) return error.Invalid;
        return makeJson(a, .null, &.{});
    }
    if (std.mem.eql(u8, typ, "bool")) {
        if (value != .boolean) return error.Invalid;
        return makeJson(a, .boolean, &.{value});
    }
    if (std.mem.eql(u8, typ, "RString")) {
        const bytes = aggregateBytes(value) orelse return error.Invalid;
        return makeJsonString(a, bytes);
    }
    if (std.mem.eql(u8, typ, "[]const u8")) {
        if (value != .bytes) return error.Invalid;
        return makeJsonString(a, value.bytes.bytes);
    }
    if (std.mem.eql(u8, typ, "f32") or std.mem.eql(u8, typ, "f64")) {
        if (value != .float or !std.math.isFinite(value.float)) return error.Invalid;
        return makeJsonNumber(a, 0, value.float);
    }
    if (integerType(typ)) {
        if (value != .integer) return error.Invalid;
        return makeJsonNumber(a, value.integer, null);
    }
    if (data.resultParts(typ)) |parts| {
        if (value != .result or value.result.values.len == 0) return error.Invalid;
        const key_ok = try makeString(a, "ok");
        defer release(key_ok, a);
        const flag_value = try makeJson(a, .boolean, &.{.{ .boolean = value.result.success }});
        defer release(flag_value, a);
        if (value.result.success) {
            const key = try makeString(a, "value");
            defer release(key, a);
            const inner = try valueToJson(a, state, value.result.values[0], parts.payload, depth + 1);
            defer release(inner, a);
            return makeJson(a, .object, &.{ key_ok, flag_value, key, inner });
        }
        const key = try makeString(a, "err");
        defer release(key, a);
        const message = value.result.values[0];
        if (message != .code) return error.Invalid;
        const text = try makeJsonString(a, message.code);
        defer release(text, a);
        return makeJson(a, .object, &.{ key_ok, flag_value, key, text });
    }
    if (state.types.get(typ)) |fields| {
        if (value != .array or value.array.values.len != fields.len) return error.Invalid;
        const values = try a.alloc(Value, fields.len * 2);
        var created: usize = 0;
        errdefer {
            for (values[0..created]) |item| release(item, a);
            a.free(values);
        }
        for (fields, 0..) |field, i| {
            values[i * 2] = try makeString(a, field.name);
            created += 1;
            values[i * 2 + 1] = try valueToJson(a, state, value.array.values[i], field.typ, depth + 1);
            created += 1;
        }
        const out = try makeJson(a, .object, values);
        for (values) |item| release(item, a);
        a.free(values);
        return out;
    }
    if (data.element(typ)) |item| {
        if (value != .array) return error.Invalid;
        const count = arrayCount(value.array);
        const values = try a.alloc(Value, count);
        var created: usize = 0;
        errdefer {
            for (values[0..created]) |entry| release(entry, a);
            a.free(values);
        }
        for (0..count) |i| {
            values[i] = try valueToJson(a, state, value.array.values[i], item, depth + 1);
            created += 1;
        }
        const out = try makeJson(a, .array, values);
        for (values) |item_value| release(item_value, a);
        a.free(values);
        return out;
    }
    return error.Invalid;
}

const VM = struct {
    a: Allocator,
    program: Program,
    grant: ?ReadGrant,
    host: ?*const Host,
    calls: usize = 0,
    steps: usize = 0,
    max_steps: usize = std.math.maxInt(usize),
    tool_calls: usize = 0,
    max_tool_calls: usize = std.math.maxInt(usize),
    deadline_ns: ?i96 = null,
    allowed_effects: u16 = data.Effects.known_mask,
    tools_loaded: bool = false,
    tools_state: ?*ToolState = null,
    fn constant(vm: *VM, index: u32, kind: bytecode.ConstantKind) !Text {
        if (index >= vm.program.constants.len or vm.program.constants[index].kind != kind) return error.InvalidBytecode;
        return vm.program.constants[index].bytes;
    }
    fn function(vm: *VM, name: Text) !usize {
        for (vm.program.functions, 0..) |f, i| if (std.mem.eql(u8, try vm.constant(f.name, .symbol), name)) return i;
        return error.UnknownEntry;
    }
    fn hostNow(vm: *VM) ?u64 {
        const host = vm.host orelse return null;
        const callback = host.now_ns orelse host.clock_mono_ns orelse return null;
        return callback(host.context);
    }
    fn checkDeadline(vm: *VM) !void {
        const deadline = vm.deadline_ns orelse return;
        const now = vm.hostNow() orelse return;
        if (@as(i96, now) >= deadline) return error.Deadline;
    }
    fn toolEvent(vm: *VM, event: ToolEvent) ToolDecision {
        const host = vm.host orelse return .deny;
        const callback = host.tool orelse return .deny;
        return callback(host.context, event);
    }
    fn freeToolFields(vm: *VM, state: *ToolState) void {
        var it = state.types.iterator();
        while (it.next()) |entry| if (entry.value_ptr.*.len > 0) vm.a.free(entry.value_ptr.*);
        state.types.deinit(vm.a);
    }
    fn deinitTools(vm: *VM) void {
        const state = vm.tools_state orelse return;
        vm.freeToolFields(state);
        if (state.defs.len > 0) vm.a.free(state.defs);
        release(state.manifest, vm.a);
        vm.a.destroy(state);
        vm.tools_state = null;
    }
    fn elapsed(vm: *VM, start: ?u64) u64 {
        const begin = start orelse return 0;
        const end = vm.hostNow() orelse return 0;
        return end -| begin;
    }
    /// 清单是编译期写入的符号常量；VM 只在第一次调用工具时解析它。
    fn toolState(vm: *VM) !?*ToolState {
        if (vm.tools_loaded) return vm.tools_state;
        vm.tools_loaded = true;
        const text = bytecode.manifest(vm.program) orelse return null;
        const parsed = parseJson(vm.a, text) catch return error.InvalidBytecode;
        var transferred = false;
        errdefer if (!transferred) release(parsed, vm.a);
        if (parsed != .json or parsed.json.json_kind != .object) return error.InvalidBytecode;
        const version = jsonGet(parsed.json, "version") orelse return error.InvalidBytecode;
        if (version.json_kind != .integer or version.values.len == 0 or version.values[0] != .integer or version.values[0].integer != 1)
            return error.InvalidBytecode;
        const types_json = jsonGet(parsed.json, "types") orelse return error.InvalidBytecode;
        if (types_json.json_kind != .object or types_json.values.len % 2 != 0) return error.InvalidBytecode;
        const tools_json = jsonGet(parsed.json, "tools") orelse return error.InvalidBytecode;
        if (tools_json.json_kind != .array) return error.InvalidBytecode;

        const state = try vm.a.create(ToolState);
        state.* = .{ .manifest = parsed, .tools_array = tools_json };
        transferred = true;
        errdefer {
            vm.freeToolFields(state);
            if (state.defs.len > 0) vm.a.free(state.defs);
            release(state.manifest, vm.a);
            vm.a.destroy(state);
        }

        var i: usize = 0;
        while (i < types_json.values.len) : (i += 2) {
            const key = types_json.values[i];
            const rows = types_json.values[i + 1];
            if (key != .string) return error.InvalidBytecode;
            if (rows != .json or rows.json.json_kind != .array) return error.InvalidBytecode;
            const fields = try vm.a.alloc(ToolField, rows.json.values.len);
            for (rows.json.values, fields) |row, *field| {
                if (row != .json or row.json.json_kind != .object) return error.InvalidBytecode;
                const name = jsonStringField(row.json, "name") orelse return error.InvalidBytecode;
                const typ = jsonStringField(row.json, "type") orelse return error.InvalidBytecode;
                field.* = .{ .name = name, .typ = typ };
            }
            state.types.put(vm.a, key.string.bytes, fields) catch return error.InvalidBytecode;
        }

        state.defs = try vm.a.alloc(ToolDef, tools_json.values.len);
        for (tools_json.values, state.defs) |row, *def| {
            if (row != .json or row.json.json_kind != .object) return error.InvalidBytecode;
            def.* = .{
                .name = jsonStringField(row.json, "name") orelse return error.InvalidBytecode,
                .description = jsonStringField(row.json, "description") orelse return error.InvalidBytecode,
                .params = jsonStringField(row.json, "params") orelse return error.InvalidBytecode,
                .result = jsonStringField(row.json, "result") orelse return error.InvalidBytecode,
            };
        }
        vm.tools_state = state;
        return state;
    }
    fn toolList(vm: *VM) !Value {
        const state = (try vm.toolState()) orelse return makeJson(vm.a, .array, &.{});
        return retain(.{ .json = state.tools_array.? });
    }
    fn toolCall(vm: *VM, name: []const u8, args: *Aggregate) anyerror!Value {
        var serialized: std.ArrayList(u8) = .empty;
        defer serialized.deinit(vm.a);
        jsonSerializeTo(&serialized, vm.a, args) catch return failure(vm.a, .Invalid);
        const state = (try vm.toolState()) orelse {
            _ = vm.toolEvent(.{ .name = name, .args = serialized.items, .phase = .begin, .ok = false });
            return failure(vm.a, .NotFound);
        };
        const def = for (state.defs) |entry| {
            if (std.mem.eql(u8, entry.name, name)) break entry;
        } else {
            _ = vm.toolEvent(.{ .name = name, .args = serialized.items, .phase = .begin, .ok = false });
            return failure(vm.a, .NotFound);
        };
        const index = vm.function(def.name) catch return failure(vm.a, .NotFound);
        const effects_allowed = (vm.program.effects[index] & ~vm.allowed_effects) == 0;
        const start = vm.hostNow();
        // 先让宿主看到 begin，配额和 Effect 策略拒绝也留下完整的审计对。
        const decision = vm.toolEvent(.{
            .name = def.name,
            .args = serialized.items,
            .phase = .begin,
            .ok = vm.tool_calls < vm.max_tool_calls and effects_allowed,
        });
        if (decision == .deny or vm.tool_calls >= vm.max_tool_calls or !effects_allowed) {
            _ = vm.toolEvent(.{
                .name = def.name,
                .args = serialized.items,
                .phase = .end,
                .ok = false,
                .elapsed_ns = vm.elapsed(start),
            });
            return failure(vm.a, .Denied);
        }
        vm.tool_calls += 1;
        var end_ok = false;
        defer _ = vm.toolEvent(.{
            .name = def.name,
            .args = serialized.items,
            .phase = .end,
            .ok = end_ok,
            .elapsed_ns = vm.elapsed(start),
        });

        const typed = jsonToValue(vm.a, state, args, def.params, 0) catch return failure(vm.a, .Invalid);
        defer release(typed, vm.a);
        const value = vm.invoke(index, &.{typed}, vm.allowed_effects) catch |err| switch (err) {
            error.StepLimit, error.Deadline, error.OutOfMemory => return err,
            error.EffectDenied => return failure(vm.a, .Denied),
            else => return failure(vm.a, .Invalid),
        };
        defer release(value, vm.a);
        const json = valueToJson(vm.a, state, value, def.result, 0) catch return failure(vm.a, .Invalid);
        defer release(json, vm.a);
        const out = try ok(vm.a, json);
        end_ok = true;
        return out;
    }
    fn invoke(vm: *VM, index: usize, args: []const Value, caller_effects: u16) !Value {
        if (vm.calls >= max_call_depth or index >= vm.program.functions.len) return error.RecursionLimit;
        const f = vm.program.functions[index];
        if (args.len != f.params or f.registers < f.params) return error.InvalidBytecode;
        const effects = vm.program.effects[index];
        // 静态调用链由验证器保证子集；运行期再检查宿主策略和动态调用。
        if ((effects & ~caller_effects) != 0 or (effects & ~vm.allowed_effects) != 0) return error.EffectDenied;
        vm.calls += 1;
        defer vm.calls -= 1;
        var regs = try vm.a.alloc(Value, f.registers);
        defer vm.a.free(regs);
        for (regs) |*r| r.* = .{ .integer = 0 };
        defer for (regs) |r| release(r, vm.a);
        for (args, 0..) |arg, i| {
            release(regs[i], vm.a);
            regs[i] = retain(arg);
        }
        var pc: usize = f.code_start;
        const end = pc + f.code_len;
        while (pc < end) : (pc += 1) {
            vm.steps += 1;
            if (vm.steps > vm.max_steps) return error.StepLimit;
            if ((vm.steps & 0xfffff) == 0) try vm.checkDeadline();
            const ins = vm.program.code[pc];
            const op: Op = @fromBackingInt(@intCast(ins.op));
            switch (op) {
                .load_const => {
                    const raw = try vm.constant(ins.a, .atom);
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = try parseLiteral(try vm.typeFor(ins.flags), raw);
                },
                .make_error => {
                    const name = try vm.constant(ins.a, .symbol);
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = .{ .code = name };
                },
                .make_string => {
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = try makeString(vm.a, try vm.constant(ins.a, .string));
                },
                .load_local, .move => {
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = retain(regs[ins.a]);
                },
                .load_function => {
                    if (ins.a >= vm.program.functions.len) return error.InvalidBytecode;
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = .{ .function = ins.a };
                },
                .store_local => {
                    release(regs[ins.a], vm.a);
                    regs[ins.a] = retain(regs[ins.b]);
                },
                .add, .sub, .mul, .div, .rem, .compare, .bit_and, .bit_or, .bit_xor, .shl, .shr => {
                    const v = try binary(ins.flags, @intCast(ins.c), regs[ins.a], regs[ins.b]);
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = v;
                },
                .jump => {
                    pc = ins.c - 1;
                },
                .jump_if => {
                    if (regs[ins.a] != .boolean) return error.InvalidBytecode;
                    if (!regs[ins.a].boolean) pc = ins.c - 1;
                },
                .invoke => {
                    const count: usize = ins.c;
                    if (ins.b + count > regs.len) return error.InvalidBytecode;
                    const call_args = try vm.a.alloc(Value, count);
                    defer vm.a.free(call_args);
                    for (call_args, 0..) |*arg, i| arg.* = regs[ins.b + i];
                    const v = try vm.invoke(ins.a, call_args, effects);
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = v;
                },
                .call_indirect => {
                    if (regs[ins.a] != .function) return error.InvalidBytecode;
                    const count: usize = ins.c;
                    if (ins.b + count > regs.len) return error.InvalidBytecode;
                    const call_args = try vm.a.alloc(Value, count);
                    defer vm.a.free(call_args);
                    for (call_args, 0..) |*arg, i| arg.* = regs[ins.b + i];
                    const v = try vm.invoke(regs[ins.a].function, call_args, effects);
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = v;
                },
                .return_reg => return retain(regs[ins.a]),
                .result_ok => {
                    const v = try ok(vm.a, regs[ins.a]);
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = v;
                },
                .result_err => {
                    const v = regs[ins.a];
                    if (v != .code) return error.InvalidBytecode;
                    const p = try vm.a.create(Aggregate);
                    p.* = .{ .success = false };
                    p.values = try vm.a.alloc(Value, 1);
                    p.values[0] = .{ .code = v.code };
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = .{ .result = p };
                },
                .result_match => {
                    if (regs[ins.a] != .result) return error.InvalidBytecode;
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = .{ .boolean = regs[ins.a].result.success };
                },
                .result_value => {
                    if (regs[ins.a] != .result or regs[ins.a].result.values.len == 0) return error.InvalidBytecode;
                    const item = regs[ins.a].result.values[0];
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = retain(item);
                },
                .record_field => {
                    if (regs[ins.a] != .array or ins.c >= regs[ins.a].array.values.len) return error.InvalidBytecode;
                    const item = regs[ins.a].array.values[ins.c];
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = retain(item);
                },
                .result_try => {
                    const v = regs[ins.a];
                    if (v != .result) return error.InvalidBytecode;
                    if (v.result.success) {
                        const inner = v.result.values[0];
                        release(regs[ins.dst], vm.a);
                        regs[ins.dst] = retain(inner);
                    } else return retain(v);
                },
                .make_array, .make_record => {
                    const count: usize = ins.b;
                    const vals = try vm.a.alloc(Value, count);
                    defer vm.a.free(vals);
                    for (vals, 0..) |*v, i| v.* = regs[ins.a + i];
                    const out = try makeAggregate(vm.a, vals, false);
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = out;
                },
                .make_bytes => {
                    const v = regs[ins.a];
                    if (v != .string) return error.InvalidBytecode;
                    const out = try makeBytes(vm.a, v.string.bytes);
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = out;
                },
                .array_len => {
                    const v = regs[ins.a];
                    if (v != .array and v != .bytes) return error.InvalidBytecode;
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = .{ .integer = if (v == .bytes) v.bytes.bytes.len else @intCast(arrayCount(v.array)) };
                },
                .array_at => {
                    const v = regs[ins.a];
                    if (regs[ins.b] != .integer) return error.InvalidBytecode;
                    const i = std.math.cast(usize, regs[ins.b].integer) orelse return error.IndexOutOfBounds;
                    const item = if (v == .bytes) if (i < v.bytes.bytes.len) Value{ .integer = v.bytes.bytes[i] } else return error.IndexOutOfBounds else if (v == .array and i < arrayCount(v.array)) v.array.values[i] else return error.IndexOutOfBounds;
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = retain(item);
                },
                .convert => {
                    const v = regs[ins.a];
                    if (v != .integer) return error.InvalidBytecode;
                    const t = try vm.constant(ins.b, .type_name);
                    const out = if (fits(t, v.integer)) try ok(vm.a, v) else try failure(vm.a, .Invalid);
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = out;
                },
                .read_byte => {
                    const grant = vm.grant orelse if (vm.host) |host| host.read else null;
                    if (regs[ins.a] != .cap or grant == null) {
                        release(regs[ins.dst], vm.a);
                        regs[ins.dst] = try failure(vm.a, .Denied);
                    } else switch (grant.?.read(grant.?.context)) {
                        .ok => |b| {
                            release(regs[ins.dst], vm.a);
                            regs[ins.dst] = try ok(vm.a, .{ .integer = b });
                        },
                        .err => |e| {
                            release(regs[ins.dst], vm.a);
                            regs[ins.dst] = try failure(vm.a, e);
                        },
                    }
                },
                .stdin_cap => {
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = .{ .cap = {} };
                },
                .fs_read_text, .fs_read_bytes, .fs_cwd => {
                    const result = switch (op) {
                        .fs_read_text => hostFs(vm, .read_text, aggregateBytes(regs[ins.a]) orelse return error.InvalidBytecode, ""),
                        .fs_read_bytes => hostFs(vm, .read_bytes, aggregateBytes(regs[ins.a]) orelse return error.InvalidBytecode, ""),
                        else => hostFs(vm, .cwd, "", ""),
                    };
                    release(regs[ins.dst], vm.a);
                    switch (result) {
                        .bytes => |bytes| {
                            const value = if (op == .fs_read_text) try makeString(vm.a, bytes) else try makeBytes(vm.a, bytes);
                            defer release(value, vm.a);
                            regs[ins.dst] = try ok(vm.a, value);
                        },
                        .err => |e| regs[ins.dst] = try failure(vm.a, e),
                        else => return error.InvalidBytecode,
                    }
                },
                .fs_stat => {
                    const path = aggregateBytes(regs[ins.a]) orelse return error.InvalidBytecode;
                    const result = hostFs(vm, .stat, path, "");
                    release(regs[ins.dst], vm.a);
                    switch (result) {
                        .stat => |info| {
                            const fields = [3]Value{
                                .{ .boolean = info.kind == .directory },
                                .{ .boolean = info.kind == .file },
                                .{ .integer = info.size },
                            };
                            const record = try makeAggregate(vm.a, &fields, false);
                            defer release(record, vm.a);
                            regs[ins.dst] = try ok(vm.a, record);
                        },
                        .err => |e| regs[ins.dst] = try failure(vm.a, e),
                        else => return error.InvalidBytecode,
                    }
                },
                .fs_write, .fs_append, .fs_remove, .fs_rename, .fs_list, .fs_exists, .fs_mkdir => {
                    const first = aggregateBytes(regs[ins.a]) orelse return error.InvalidBytecode;
                    const second = if (op == .fs_write or op == .fs_append or op == .fs_rename)
                        aggregateBytes(regs[ins.b]) orelse return error.InvalidBytecode
                    else
                        "";
                    const result = switch (op) {
                        .fs_write => hostFs(vm, .write, first, second),
                        .fs_append => hostFs(vm, .append, first, second),
                        .fs_remove => hostFs(vm, .remove, first, second),
                        .fs_rename => hostFs(vm, .rename, first, second),
                        .fs_list => hostFs(vm, .list, first, second),
                        .fs_mkdir => hostFs(vm, .mkdir, first, second),
                        else => hostFs(vm, .exists, first, second),
                    };
                    release(regs[ins.dst], vm.a);
                    switch (result) {
                        .unit => regs[ins.dst] = try ok(vm.a, .{ .unit = {} }),
                        .err => |e| regs[ins.dst] = try failure(vm.a, e),
                        .boolean => |value| {
                            const inner: Value = .{ .boolean = value };
                            regs[ins.dst] = try ok(vm.a, inner);
                        },
                        .list => |names| {
                            const vals = try vm.a.alloc(Value, names.len);
                            var created: usize = 0;
                            errdefer {
                                for (vals[0..created]) |v| release(v, vm.a);
                                vm.a.free(vals);
                            }
                            for (names, 0..) |name, i| {
                                vals[i] = try makeString(vm.a, name);
                                created += 1;
                            }
                            const list = try makeAggregate(vm.a, vals, false);
                            defer release(list, vm.a);
                            regs[ins.dst] = try ok(vm.a, list);
                            for (vals) |v| release(v, vm.a);
                            vm.a.free(vals);
                        },
                        .bytes, .stat => return error.InvalidBytecode,
                    }
                },
                .proc_run, .proc_run_with => {
                    const program = aggregateBytes(regs[ins.a]) orelse return error.InvalidBytecode;
                    const arg_values = (aggregate(regs[ins.b]) orelse return error.InvalidBytecode).values;
                    var proc_args: std.ArrayList([]const u8) = .empty;
                    defer proc_args.deinit(vm.a);
                    for (arg_values) |item| {
                        const arg = aggregateBytes(item) orelse return error.InvalidBytecode;
                        proc_args.append(vm.a, arg) catch return error.OutOfMemory;
                    }
                    var request: ProcRequest = .{ .program = program, .args = proc_args.items };
                    var proc_env: std.ArrayList([]const u8) = .empty;
                    defer proc_env.deinit(vm.a);
                    if (op == .proc_run_with) {
                        const options = (aggregate(regs[ins.c]) orelse return error.InvalidBytecode).values;
                        if (options.len != 3) return error.InvalidBytecode;
                        const cwd = aggregateBytes(options[0]) orelse return error.InvalidBytecode;
                        const env_values = (aggregate(options[1]) orelse return error.InvalidBytecode).values;
                        const input = aggregateBytes(options[2]) orelse return error.InvalidBytecode;
                        if (cwd.len != 0) request.cwd = cwd;
                        request.stdin = input;
                        for (env_values) |item| {
                            const entry = aggregateBytes(item) orelse return error.InvalidBytecode;
                            proc_env.append(vm.a, entry) catch return error.OutOfMemory;
                        }
                        request.env = proc_env.items;
                    }
                    const result = hostProc(vm, request);
                    release(regs[ins.dst], vm.a);
                    switch (result) {
                        .completed => |done| {
                            const out = try makeString(vm.a, done.stdout);
                            defer release(out, vm.a);
                            const err_out = try makeString(vm.a, done.stderr);
                            defer release(err_out, vm.a);
                            const fields = [4]Value{
                                .{ .integer = done.code },
                                .{ .integer = done.signal },
                                err_out,
                                out,
                            };
                            const record = try makeAggregate(vm.a, &fields, false);
                            defer release(record, vm.a);
                            regs[ins.dst] = try ok(vm.a, record);
                        },
                        .err => |e| regs[ins.dst] = try failure(vm.a, e),
                    }
                },
                .proc_spawn => {
                    const program = aggregateBytes(regs[ins.a]) orelse return error.InvalidBytecode;
                    const arg_values = (aggregate(regs[ins.b]) orelse return error.InvalidBytecode).values;
                    var proc_args: std.ArrayList([]const u8) = .empty;
                    defer proc_args.deinit(vm.a);
                    for (arg_values) |item| {
                        const arg = aggregateBytes(item) orelse return error.InvalidBytecode;
                        proc_args.append(vm.a, arg) catch return error.OutOfMemory;
                    }
                    var request: ProcStreamRequest = .{ .op = .spawn, .program = program, .args = proc_args.items };
                    var proc_env: std.ArrayList([]const u8) = .empty;
                    defer proc_env.deinit(vm.a);
                    const options = (aggregate(regs[ins.c]) orelse return error.InvalidBytecode).values;
                    if (options.len != 2) return error.InvalidBytecode;
                    const cwd = aggregateBytes(options[0]) orelse return error.InvalidBytecode;
                    const env_values = (aggregate(options[1]) orelse return error.InvalidBytecode).values;
                    if (cwd.len != 0) request.cwd = cwd;
                    for (env_values) |item| {
                        const entry = aggregateBytes(item) orelse return error.InvalidBytecode;
                        proc_env.append(vm.a, entry) catch return error.OutOfMemory;
                    }
                    request.env = proc_env.items;
                    const result = hostProcStream(vm, request);
                    release(regs[ins.dst], vm.a);
                    switch (result) {
                        .handle => |id| regs[ins.dst] = try ok(vm.a, .{ .handle = id }),
                        .err => |e| regs[ins.dst] = try failure(vm.a, e),
                        else => return error.InvalidBytecode,
                    }
                },
                .proc_read_out, .proc_read_err => {
                    const handle = netHandle(regs[ins.a]) orelse return error.InvalidBytecode;
                    const count = switch (regs[ins.b]) {
                        .integer => |n| n,
                        else => return error.InvalidBytecode,
                    };
                    if (count < 0 or count > std.math.maxInt(usize)) return error.InvalidBytecode;
                    const result = hostProcStream(vm, .{
                        .op = .read,
                        .handle = handle,
                        .channel = if (op == .proc_read_out) .stdout else .stderr,
                        .count = @intCast(count),
                    });
                    release(regs[ins.dst], vm.a);
                    switch (result) {
                        .bytes => |bytes| {
                            const out = try makeBytes(vm.a, bytes);
                            defer release(out, vm.a);
                            regs[ins.dst] = try ok(vm.a, out);
                        },
                        .err => |e| regs[ins.dst] = try failure(vm.a, e),
                        else => return error.InvalidBytecode,
                    }
                },
                .proc_write_in => {
                    const handle = netHandle(regs[ins.a]) orelse return error.InvalidBytecode;
                    const payload = aggregateBytes(regs[ins.b]) orelse return error.InvalidBytecode;
                    const result = hostProcStream(vm, .{ .op = .write, .handle = handle, .channel = .stdin, .data = payload });
                    release(regs[ins.dst], vm.a);
                    switch (result) {
                        .unit => regs[ins.dst] = try ok(vm.a, .{ .unit = {} }),
                        .err => |e| regs[ins.dst] = try failure(vm.a, e),
                        else => return error.InvalidBytecode,
                    }
                },
                .proc_wait => {
                    const handle = netHandle(regs[ins.a]) orelse return error.InvalidBytecode;
                    const result = hostProcStream(vm, .{ .op = .wait, .handle = handle });
                    release(regs[ins.dst], vm.a);
                    switch (result) {
                        .term => |term| {
                            const fields = [2]Value{
                                .{ .integer = term.code },
                                .{ .integer = term.signal },
                            };
                            const record = try makeAggregate(vm.a, &fields, false);
                            defer release(record, vm.a);
                            regs[ins.dst] = try ok(vm.a, record);
                        },
                        .err => |e| regs[ins.dst] = try failure(vm.a, e),
                        else => return error.InvalidBytecode,
                    }
                },
                .proc_kill, .proc_close => {
                    const handle = netHandle(regs[ins.a]) orelse return error.InvalidBytecode;
                    const result = hostProcStream(vm, .{ .op = if (op == .proc_kill) .kill else .close, .handle = handle });
                    release(regs[ins.dst], vm.a);
                    switch (result) {
                        .unit => regs[ins.dst] = try ok(vm.a, .{ .unit = {} }),
                        .err => |e| regs[ins.dst] = try failure(vm.a, e),
                        else => return error.InvalidBytecode,
                    }
                },
                .net_connect, .net_listen => {
                    const host = aggregateBytes(regs[ins.a]) orelse return error.InvalidBytecode;
                    const port_value = switch (regs[ins.b]) {
                        .integer => |n| n,
                        else => return error.InvalidBytecode,
                    };
                    if (port_value < 0 or port_value > 65535) return error.InvalidBytecode;
                    const result = hostNet(vm, .{
                        .op = if (op == .net_connect) .connect else .listen,
                        .host = host,
                        .port = @intCast(port_value),
                    });
                    release(regs[ins.dst], vm.a);
                    switch (result) {
                        .handle => |id| regs[ins.dst] = try ok(vm.a, .{ .handle = id }),
                        .err => |e| regs[ins.dst] = try failure(vm.a, e),
                        else => return error.InvalidBytecode,
                    }
                },
                .net_accept => {
                    const listener = netHandle(regs[ins.a]) orelse return error.InvalidBytecode;
                    const result = hostNet(vm, .{ .op = .accept, .handle = listener });
                    release(regs[ins.dst], vm.a);
                    switch (result) {
                        .handle => |id| regs[ins.dst] = try ok(vm.a, .{ .handle = id }),
                        .err => |e| regs[ins.dst] = try failure(vm.a, e),
                        else => return error.InvalidBytecode,
                    }
                },
                .net_dns => {
                    const host = aggregateBytes(regs[ins.a]) orelse return error.InvalidBytecode;
                    const result = hostNet(vm, .{ .op = .dns, .host = host });
                    release(regs[ins.dst], vm.a);
                    switch (result) {
                        .list => |names| {
                            const vals = try vm.a.alloc(Value, names.len);
                            var created: usize = 0;
                            errdefer {
                                for (vals[0..created]) |v| release(v, vm.a);
                                vm.a.free(vals);
                            }
                            for (names, 0..) |name, i| {
                                vals[i] = try makeString(vm.a, name);
                                created += 1;
                            }
                            const list = try makeAggregate(vm.a, vals, false);
                            defer release(list, vm.a);
                            for (vals) |v| release(v, vm.a);
                            vm.a.free(vals);
                            regs[ins.dst] = try ok(vm.a, list);
                        },
                        .err => |e| regs[ins.dst] = try failure(vm.a, e),
                        else => return error.InvalidBytecode,
                    }
                },
                .net_read => {
                    const conn = netHandle(regs[ins.a]) orelse return error.InvalidBytecode;
                    const count = switch (regs[ins.b]) {
                        .integer => |n| n,
                        else => return error.InvalidBytecode,
                    };
                    if (count < 0 or count > std.math.maxInt(usize)) return error.InvalidBytecode;
                    const result = hostNet(vm, .{ .op = .read, .handle = conn, .count = @intCast(count) });
                    release(regs[ins.dst], vm.a);
                    switch (result) {
                        .bytes => |bytes| {
                            const out = try makeBytes(vm.a, bytes);
                            defer release(out, vm.a);
                            regs[ins.dst] = try ok(vm.a, out);
                        },
                        .err => |e| regs[ins.dst] = try failure(vm.a, e),
                        else => return error.InvalidBytecode,
                    }
                },
                .net_write => {
                    const conn = netHandle(regs[ins.a]) orelse return error.InvalidBytecode;
                    const payload = aggregateBytes(regs[ins.b]) orelse return error.InvalidBytecode;
                    const result = hostNet(vm, .{ .op = .write, .handle = conn, .data = payload });
                    release(regs[ins.dst], vm.a);
                    switch (result) {
                        .unit => regs[ins.dst] = try ok(vm.a, .{ .unit = {} }),
                        .err => |e| regs[ins.dst] = try failure(vm.a, e),
                        else => return error.InvalidBytecode,
                    }
                },
                .net_close => {
                    const conn = netHandle(regs[ins.a]) orelse return error.InvalidBytecode;
                    const result = hostNet(vm, .{ .op = .close, .handle = conn });
                    release(regs[ins.dst], vm.a);
                    switch (result) {
                        .unit => regs[ins.dst] = try ok(vm.a, .{ .unit = {} }),
                        .err => |e| regs[ins.dst] = try failure(vm.a, e),
                        else => return error.InvalidBytecode,
                    }
                },
                .vec_new => {
                    const out = try makeVec(vm.a, &.{});
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = out;
                },
                .vec_of => {
                    const count: usize = ins.b;
                    const vals = try vm.a.alloc(Value, count);
                    defer vm.a.free(vals);
                    for (vals, 0..) |*v, i| v.* = regs[ins.a + i];
                    const out = try makeVec(vm.a, vals);
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = out;
                },
                .vec_push => {
                    const seq = regs[ins.a];
                    if (seq != .array or seq.array.capacity == 0) return error.InvalidBytecode;
                    const p = seq.array;
                    if (p.count >= max_vec_items) return error.LimitExceeded;
                    if (p.count == p.values.len) {
                        const next = if (p.values.len == 0) 4 else std.math.mul(usize, p.values.len, 2) catch return error.LimitExceeded;
                        if (next > max_vec_items) return error.LimitExceeded;
                        p.values = try vm.a.realloc(p.values, next);
                    }
                    p.values[p.count] = retain(regs[ins.b]);
                    p.count += 1;
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = .{ .unit = {} };
                },
                .vec_set => {
                    const seq = regs[ins.a];
                    if (seq != .array or seq.array.capacity == 0 or regs[ins.b] != .integer) return error.InvalidBytecode;
                    const p = seq.array;
                    const position = std.math.cast(usize, regs[ins.b].integer) orelse return error.IndexOutOfBounds;
                    if (position >= p.count) return error.IndexOutOfBounds;
                    release(p.values[position], vm.a);
                    p.values[position] = retain(regs[ins.c]);
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = .{ .unit = {} };
                },
                .vec_pop => {
                    const seq = regs[ins.a];
                    if (seq != .array or seq.array.capacity == 0) return error.InvalidBytecode;
                    const p = seq.array;
                    release(regs[ins.dst], vm.a);
                    if (p.count == 0) {
                        regs[ins.dst] = try failure(vm.a, .EndOfInput);
                    } else {
                        p.count -= 1;
                        const value = p.values[p.count];
                        p.values[p.count] = .{ .unit = {} };
                        const out = try ok(vm.a, value);
                        release(value, vm.a);
                        regs[ins.dst] = out;
                    }
                },
                .vec_clear => {
                    const seq = regs[ins.a];
                    if (seq != .array or seq.array.capacity == 0) return error.InvalidBytecode;
                    const p = seq.array;
                    for (p.values[0..p.count]) |value| release(value, vm.a);
                    p.count = 0;
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = .{ .unit = {} };
                },
                .sb_new => {
                    const out = try makeBuilder(vm.a);
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = out;
                },
                .sb_append => {
                    const target = regs[ins.a];
                    const text = aggregateBytes(regs[ins.b]) orelse return error.InvalidBytecode;
                    if (target != .builder) return error.InvalidBytecode;
                    const p = target.builder;
                    if (p.count + text.len > max_collection_bytes) return error.LimitExceeded;
                    if (p.count + text.len > p.bytes.len) {
                        var next = @max(p.bytes.len, 64);
                        while (next < p.count + text.len) next = std.math.mul(usize, next, 2) catch return error.LimitExceeded;
                        p.bytes = try vm.a.realloc(p.bytes, next);
                    }
                    @memcpy(p.bytes[p.count .. p.count + text.len], text);
                    p.count += text.len;
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = .{ .unit = {} };
                },
                .sb_append_byte => {
                    const target = regs[ins.a];
                    if (target != .builder or regs[ins.b] != .integer) return error.InvalidBytecode;
                    const byte = regs[ins.b].integer;
                    if (byte < 0 or byte > 255) return error.InvalidBytecode;
                    const p = target.builder;
                    if (p.count >= max_collection_bytes) return error.LimitExceeded;
                    if (p.count == p.bytes.len) {
                        const next = std.math.mul(usize, p.bytes.len, 2) catch return error.LimitExceeded;
                        p.bytes = try vm.a.realloc(p.bytes, @max(next, 64));
                    }
                    p.bytes[p.count] = @intCast(byte);
                    p.count += 1;
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = .{ .unit = {} };
                },
                .sb_build => {
                    const target = regs[ins.a];
                    if (target != .builder) return error.InvalidBytecode;
                    const out = try makeString(vm.a, target.builder.bytes[0..target.builder.count]);
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = out;
                },
                .sb_len => {
                    const target = regs[ins.a];
                    if (target != .builder) return error.InvalidBytecode;
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = .{ .integer = @intCast(target.builder.count) };
                },
                .format => {
                    const template = aggregateBytes(regs[ins.a]) orelse return error.InvalidBytecode;
                    const count: usize = ins.c;
                    var out: std.ArrayList(u8) = .empty;
                    defer out.deinit(vm.a);
                    try formatValue(&out, vm.a, template, regs[ins.b .. ins.b + count]);
                    const value = try makeString(vm.a, out.items);
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = value;
                },
                .join => {
                    const separator = aggregateBytes(regs[ins.a]) orelse return error.InvalidBytecode;
                    const seq = regs[ins.b];
                    if (seq != .array) return error.InvalidBytecode;
                    var out: std.ArrayList(u8) = .empty;
                    defer out.deinit(vm.a);
                    const p = seq.array;
                    const count = arrayCount(p);
                    for (p.values[0..count], 0..) |item, i| {
                        if (i > 0) try appendLimited(&out, vm.a, separator);
                        if (item != .string) return error.InvalidBytecode;
                        try appendLimited(&out, vm.a, item.string.bytes);
                    }
                    const value = try makeString(vm.a, out.items);
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = value;
                },
                .to_string => {
                    var out: std.ArrayList(u8) = .empty;
                    defer out.deinit(vm.a);
                    try appendScalar(&out, vm.a, regs[ins.a]);
                    const value = try makeString(vm.a, out.items);
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = value;
                },
                .json_parse => {
                    const text = aggregateBytes(regs[ins.a]) orelse return error.InvalidBytecode;
                    release(regs[ins.dst], vm.a);
                    if (parseJson(vm.a, text)) |parsed| {
                        defer release(parsed, vm.a);
                        regs[ins.dst] = try ok(vm.a, parsed);
                    } else |err| switch (err) {
                        error.OutOfMemory => return err,
                        else => regs[ins.dst] = try failure(vm.a, .Invalid),
                    }
                },
                .json_serialize => {
                    const value = regs[ins.a];
                    if (value != .json) return error.InvalidBytecode;
                    var out: std.ArrayList(u8) = .empty;
                    defer out.deinit(vm.a);
                    try jsonSerializeTo(&out, vm.a, value.json);
                    const text = try makeString(vm.a, out.items);
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = text;
                },
                .json_type => {
                    const value = regs[ins.a];
                    if (value != .json) return error.InvalidBytecode;
                    const text = try makeString(vm.a, jsonTypeName(value.json));
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = text;
                },
                .json_get => {
                    const value = regs[ins.a];
                    const key = aggregateBytes(regs[ins.b]) orelse return error.InvalidBytecode;
                    if (value != .json) return error.InvalidBytecode;
                    release(regs[ins.dst], vm.a);
                    if (jsonGet(value.json, key)) |found| {
                        regs[ins.dst] = try ok(vm.a, .{ .json = found });
                    } else {
                        regs[ins.dst] = try failure(vm.a, .NotFound);
                    }
                },
                .json_index => {
                    const value = regs[ins.a];
                    if (value != .json or regs[ins.b] != .integer) return error.InvalidBytecode;
                    const position = std.math.cast(usize, regs[ins.b].integer) orelse return error.IndexOutOfBounds;
                    const p = value.json;
                    release(regs[ins.dst], vm.a);
                    if (p.json_kind == .array and position < p.values.len) {
                        regs[ins.dst] = try ok(vm.a, p.values[position]);
                    } else {
                        regs[ins.dst] = try failure(vm.a, .NotFound);
                    }
                },
                .json_len => {
                    const value = regs[ins.a];
                    if (value != .json) return error.InvalidBytecode;
                    const p = value.json;
                    const length: usize = switch (p.json_kind) {
                        .string => p.bytes.len,
                        .array => p.values.len,
                        .object => p.values.len / 2,
                        else => 0,
                    };
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = .{ .integer = @intCast(length) };
                },
                .json_as_string, .json_as_int, .json_as_float, .json_as_bool => {
                    const value = regs[ins.a];
                    if (value != .json) return error.InvalidBytecode;
                    const p = value.json;
                    release(regs[ins.dst], vm.a);
                    switch (op) {
                        .json_as_string => {
                            if (p.json_kind == .string) {
                                const text = try makeString(vm.a, p.bytes);
                                defer release(text, vm.a);
                                regs[ins.dst] = try ok(vm.a, text);
                            } else regs[ins.dst] = try failure(vm.a, .Invalid);
                        },
                        .json_as_int => regs[ins.dst] = if (p.json_kind == .integer and p.values.len > 0) try ok(vm.a, p.values[0]) else try failure(vm.a, .Invalid),
                        .json_as_float => regs[ins.dst] = if (p.json_kind == .float and p.values.len > 0) try ok(vm.a, p.values[0]) else if (p.json_kind == .integer and p.values.len > 0) try ok(vm.a, .{ .float = @floatFromInt(p.values[0].integer) }) else try failure(vm.a, .Invalid),
                        else => regs[ins.dst] = if (p.json_kind == .boolean and p.values.len > 0) try ok(vm.a, p.values[0]) else try failure(vm.a, .Invalid),
                    }
                },
                .json_null => {
                    const value = try makeJson(vm.a, .null, &.{});
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = value;
                },
                .json_of_string => {
                    const text = aggregateBytes(regs[ins.a]) orelse return error.InvalidBytecode;
                    const value = try makeJsonString(vm.a, text);
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = value;
                },
                .json_of_int => {
                    const number = regs[ins.a];
                    if (number != .integer) return error.InvalidBytecode;
                    const value = try makeJsonNumber(vm.a, number.integer, null);
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = value;
                },
                .json_of_float => {
                    const number = regs[ins.a];
                    if (number != .float or !std.math.isFinite(number.float)) return error.InvalidBytecode;
                    const value = try makeJsonNumber(vm.a, 0, number.float);
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = value;
                },
                .json_of_bool => {
                    const flag = regs[ins.a];
                    if (flag != .boolean) return error.InvalidBytecode;
                    const value = try makeJson(vm.a, .boolean, &.{flag});
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = value;
                },
                .json_array => {
                    const count: usize = ins.b;
                    const vals = try vm.a.alloc(Value, count);
                    defer vm.a.free(vals);
                    for (vals, 0..) |*v, i| {
                        if (regs[ins.a + i] != .json) return error.InvalidBytecode;
                        v.* = regs[ins.a + i];
                    }
                    const value = try makeJson(vm.a, .array, vals);
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = value;
                },
                .json_object => {
                    const pairs: usize = ins.b;
                    const count = pairs * 2;
                    const vals = try vm.a.alloc(Value, count);
                    defer vm.a.free(vals);
                    var i: usize = 0;
                    while (i < pairs) : (i += 1) {
                        const key = regs[ins.a + i * 2];
                        const value = regs[ins.a + i * 2 + 1];
                        if (key != .string or value != .json) return error.InvalidBytecode;
                        vals[i * 2] = key;
                        vals[i * 2 + 1] = value;
                    }
                    const out = try makeJson(vm.a, .object, vals);
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = out;
                },
                .json_validate => {
                    const schema_text = aggregateBytes(regs[ins.a]) orelse return error.InvalidBytecode;
                    const value = regs[ins.b];
                    if (value != .json) return error.InvalidBytecode;
                    release(regs[ins.dst], vm.a);
                    if (parseJson(vm.a, schema_text)) |schema| {
                        defer release(schema, vm.a);
                        if (schema != .json) return error.InvalidBytecode;
                        const ok_schema = jsonValidate(vm.a, schema.json, value.json, 0) catch false;
                        regs[ins.dst] = if (ok_schema) try ok(vm.a, .{ .unit = {} }) else try failure(vm.a, .Invalid);
                    } else |err| switch (err) {
                        error.OutOfMemory => return err,
                        else => regs[ins.dst] = try failure(vm.a, .Invalid),
                    }
                },
                .enum_new => {
                    const p = try vm.a.create(Aggregate);
                    errdefer vm.a.destroy(p);
                    p.* = .{ .tag = ins.a };
                    if (ins.flags == 1) {
                        p.values = try vm.a.alloc(Value, 1);
                        p.values[0] = retain(regs[ins.b]);
                    } else if (ins.flags != 0) return error.InvalidBytecode;
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = .{ .enumeration = p };
                },
                .enum_tag => {
                    if (regs[ins.a] != .enumeration) return error.InvalidBytecode;
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = .{ .integer = regs[ins.a].enumeration.tag };
                },
                .enum_value => {
                    if (regs[ins.a] != .enumeration or regs[ins.a].enumeration.values.len == 0) return error.InvalidBytecode;
                    const item = regs[ins.a].enumeration.values[0];
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = retain(item);
                },
                .clock_mono_ns, .clock_wall_ns, .random_u64 => {
                    const value = if (vm.host) |host| switch (op) {
                        .clock_mono_ns => if (host.clock_mono_ns) |callback| callback(host.context) else null,
                        .clock_wall_ns => if (host.clock_wall_ns) |callback| callback(host.context) else null,
                        else => if (host.random_u64) |callback| callback(host.context) else null,
                    } else null;
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = if (value) |n| try ok(vm.a, .{ .integer = n }) else try failure(vm.a, .Denied);
                },
                .write_out, .write_err => {
                    const host = vm.host orelse {
                        release(regs[ins.dst], vm.a);
                        regs[ins.dst] = try failure(vm.a, .Denied);
                        continue;
                    };
                    const bytes = aggregateBytes(regs[ins.a]) orelse return error.InvalidBytecode;
                    const written = if (op == .write_out) host.write_out(host.context, bytes) else host.write_err(host.context, bytes);
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = if (written) try ok(vm.a, .{ .unit = {} }) else try failure(vm.a, .Io);
                },
                .host_args => {
                    const program_args = if (vm.host) |host| if (host.args_get) |get| get(host.context) else host.args else &.{};
                    const out = try makeStringArray(vm.a, program_args);
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = out;
                },
                .host_env => {
                    const host = vm.host orelse {
                        release(regs[ins.dst], vm.a);
                        regs[ins.dst] = try failure(vm.a, .Denied);
                        continue;
                    };
                    const bytes = aggregateBytes(regs[ins.a]) orelse return error.InvalidBytecode;
                    release(regs[ins.dst], vm.a);
                    if (host.env_get(host.context, bytes)) |value| {
                        const s = try makeString(vm.a, value);
                        defer release(s, vm.a);
                        regs[ins.dst] = try ok(vm.a, s);
                    } else {
                        regs[ins.dst] = try failure(vm.a, .Denied);
                    }
                },
                .tool_call => {
                    const name = aggregateBytes(regs[ins.a]) orelse return error.InvalidBytecode;
                    const json_args = regs[ins.b];
                    if (json_args != .json) return error.InvalidBytecode;
                    const value = try vm.toolCall(name, json_args.json);
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = value;
                },
                .tool_list => {
                    const value = try vm.toolList();
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = value;
                },
                else => return error.InvalidBytecode,
            }
        }
        return error.InvalidBytecode;
    }
    fn typeFor(_: *VM, flags: u8) !Text {
        return switch (@as(u8, flags)) {
            2 => "f32",
            3 => "f64",
            4 => "bool",
            7 => "unit",
            10 => "i8",
            11 => "i16",
            12 => "i32",
            13 => "i64",
            14 => "u8",
            15 => "u16",
            16 => "u32",
            17 => "u64",
            18 => "usize",
            else => "i128",
        };
    }
};

fn hostFs(vm: *VM, op: FsOp, a: []const u8, b: []const u8) FsResult {
    const host = vm.host orelse return .{ .err = .Denied };
    const callback = host.fs orelse return .{ .err = .Denied };
    return callback(host.context, op, a, b);
}

fn hostProc(vm: *VM, request: ProcRequest) ProcResult {
    const host = vm.host orelse return .{ .err = .Denied };
    const callback = host.proc orelse return .{ .err = .Denied };
    return callback(host.context, request);
}

fn hostProcStream(vm: *VM, request: ProcStreamRequest) ProcStreamResult {
    const host = vm.host orelse return .{ .err = .Denied };
    const callback = host.proc_stream orelse return .{ .err = .Denied };
    return callback(host.context, request);
}

fn hostNet(vm: *VM, request: NetRequest) NetResult {
    const host = vm.host orelse return .{ .err = .Denied };
    const callback = host.net orelse return .{ .err = .Denied };
    return callback(host.context, request);
}

fn netHandle(v: Value) ?u32 {
    return switch (v) {
        .handle => |h| h,
        else => null,
    };
}

pub fn run(a: Allocator, program: Program, entry: Text, diag: *Text) !i32 {
    return runWithGrant(a, program, entry, null, null, .{}, diag);
}
pub fn runWithReadGrant(a: Allocator, program: Program, entry: Text, grant: ReadGrant, diag: *Text) !i32 {
    return runWithGrant(a, program, entry, grant, null, .{}, diag);
}
/// 带宿主服务的执行入口。宿主负责标准输出、标准错误、环境变量和参数。
pub fn runWithHost(a: Allocator, program: Program, entry: Text, host: *const Host, diag: *Text) !i32 {
    return runWithGrant(a, program, entry, null, host, .{}, diag);
}
/// 带执行配额和宿主服务的入口；配额覆盖步数、工具调用次数和绝对截止时间。
pub fn runWithOptions(a: Allocator, program: Program, entry: Text, host: *const Host, options: Options, diag: *Text) !i32 {
    return runWithGrant(a, program, entry, null, host, options, diag);
}
fn runWithGrant(a: Allocator, program: Program, entry: Text, grant: ?ReadGrant, host: ?*const Host, options: Options, diag: *Text) !i32 {
    var budget = quota_alloc.Quota{ .parent = a, .limit = options.max_memory_bytes };
    return runWithBudget(budget.allocator(), program, entry, grant, host, options, diag) catch |err| {
        // 只有配额拒绝才映射为 MemoryLimit；宿主真实 OOM 继续按 OutOfMemory 报告。
        if (err == error.OutOfMemory and budget.exceeded) return error.MemoryLimit;
        return err;
    };
}

fn runWithBudget(a: Allocator, program: Program, entry: Text, grant: ?ReadGrant, host: ?*const Host, options: Options, diag: *Text) !i32 {
    diag.* = "";
    var vm: VM = .{
        .a = a,
        .program = program,
        .grant = grant,
        .host = host,
        .max_steps = options.max_steps,
        .max_tool_calls = options.max_tool_calls,
        .deadline_ns = options.deadline_ns,
        .allowed_effects = options.allowed_effects,
    };
    defer vm.deinitTools();
    const idx = try vm.function(entry);
    const f = program.functions[idx];
    if (!std.mem.eql(u8, try vm.constant(f.result_type, .type_name), "i32")) return error.InvalidEntrySignature;
    var call_args: [1]Value = undefined;
    var argc: usize = 0;
    if (grant) |_| {
        if (f.params != 1 or (f.flags & 1) != 0) return error.InvalidEntrySignature;
        call_args[0] = .{ .cap = {} };
        argc = 1;
    } else if (f.params == 1) {
        // 只有声明为 (slice string) 的唯一参数才接收宿主参数。
        if ((f.flags & 1) == 0) return error.InvalidEntrySignature;
        const argv = if (host) |h| if (h.args_get) |get| get(h.context) else h.args else &.{};
        call_args[0] = try makeStringArray(a, argv);
        argc = 1;
    } else if (f.params != 0) return error.InvalidEntrySignature;
    defer if (argc == 1) release(call_args[0], a);
    const v = try vm.invoke(idx, call_args[0..argc], options.allowed_effects);
    defer release(v, a);
    if (v != .integer) return error.InvalidBytecode;
    return std.math.cast(i32, v.integer) orelse error.InvalidBytecode;
}

fn testTree(a: Allocator, source: Text) !Program {
    var diag: Text = "";
    const tree = try @import("sexpr.zig").parse(a, source, &diag);
    const blob = try bytecode.compile(a, tree, &diag);
    return bytecode.load(a, blob, &diag);
}

fn testRun(source: Text) !i32 {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const program = try testTree(arena.allocator(), source);
    var diag: Text = "";
    return run(std.testing.allocator, program, "main", &diag);
}

test "for snapshots arrays; while scopes and returns unwind; if is lazy" {
    try std.testing.expectEqual(9, try testRun(
        \\(module m (fn main () i32
        \\  (var xs (array 3 i32) (array_of i32 1 2 3)) (var total i32 0)
        \\  (for x xs (block (set xs (array_of i32 0 0 0)) (set total (+ total x))))
        \\  (while (> total 3) (block (let x i32 total) (set total (- x 1))))
        \\  (for x (array_of i32 4 5 6)
        \\    (while (= x (int i32 6)) (return (if true (+ total x) (/ 1 0)))))
        \\  0))
    ));
}

test "function values, block values, match and if expressions compose" {
    try std.testing.expectEqual(25, try testRun(
        \\(module m
        \\  (fn add3 ((x i32)) i32 (+ x 3))
        \\  (fn apply ((f (fn (i32) i32)) (x i32)) i32 (f x))
        \\  (fn pick ((n i32)) i32 (block (let y i32 (* n 2)) (if (> y 10) (- y 1) (+ y 1))))
        \\  (fn get ((take bool)) (result i32) (if take (ok 7) (err .Invalid)))
        \\  (fn main () i32
        \\    (let a i32 (apply add3 4))
        \\    (let b i32 (pick 6))
        \\    (let c i32 (match (get true) (ok v v) (err e 0)))
        \\    (+ a (+ b c))))
    ));
}

test "try in a partially constructed aggregate exits its function from a loop" {
    try std.testing.expectEqual(17, try testRun(
        \\(module m (fn f () (result i32)
        \\  (for x (array_of i32 1 2) (block
        \\    (let vals (array 2 string) (array_of string "allocated" (try (err .Io))))
        \\    (return (ok 99))))
        \\  (return (ok 99)))
        \\ (fn main () i32 (match (f) (ok n n)
        \\  (err e (if (= e .Io) 17 0)))))
    ));
}

test "named error values keep their owner type through try and comparison" {
    try std.testing.expectEqual(7, try testRun(
        \\(module m
        \\  (errtype IoError NotFound)
        \\  (errtype NetError Timeout)
        \\  (errtype AppError (includes IoError) (includes NetError) InvalidPath)
        \\  (fn io () (result i32 IoError) (err .NotFound))
        \\  (fn fail () (result i32 AppError) (err .NotFound))
        \\  (fn main () i32
        \\    (match (fail)
        \\      (ok n n)
        \\      (err e (if (= e IoError.NotFound) 7 0)))))
    ));
}

test "built-in Error can be included and propagated as a direct member" {
    try std.testing.expectEqual(9, try testRun(
        \\(module m
        \\  (errtype AppError (includes Error) InvalidPath)
        \\  (fn io () (result i32 Error) (err .Io))
        \\  (fn load () (result i32 AppError) (let n i32 (try (io))) (ok n))
        \\  (fn main () i32
        \\    (match (load)
        \\      (ok n n)
        \\      (err e (if (= e .Io) 9 0)))))
    ));
}

test "checked arithmetic, byte bounds, array bounds and recursion traps" {
    try std.testing.expectError(error.IndexOutOfBounds, testRun("(module m (fn main () i32 (at (array_of i32) 0)))"));
    try std.testing.expectError(error.IndexOutOfBounds, testRun("(module m (fn main () i32 (let x u8 (at (utf8_bytes \"abc\") 3)) 0))"));
    try std.testing.expectError(error.IntegerOverflow, testRun("(module m (fn main () i32 (/ -2147483648 -1)))"));
    try std.testing.expectError(error.IntegerOverflow, testRun("(module m (fn main () i32 (let x u64 (* 18446744073709551615 18446744073709551615)) 0))"));
    try std.testing.expectError(error.DivisionByZero, testRun("(module m (fn main () i32 (% 1 0)))"));
    try std.testing.expectError(error.RecursionLimit, testRun("(module m (fn main () i32 (let s string \"frame\") (main)))"));
    try std.testing.expectEqual(2, try testRun("(module m (fn main () i32 (+ (% -2147483648 -1) (% -7 -3))))"));
}

test "returned aggregate survives recursive frame cleanup; byte slices preserve escapes" {
    try std.testing.expectEqual(10, try testRun(
        \\(module m (fn f ((n i32)) (record (text string))
        \\  (if (> n 0) (f (- n 1)) (record_of ((text string "é\n")))))
        \\ (fn main () i32 (let bytes (slice u8) (utf8_bytes (field (f 12) text)))
        \\  (match (convert i32 (at bytes 2)) (ok x x) (err e 0))))
    ));
}

test "f32 arithmetic rounds each operation and floating zero division follows IEEE" {
    try std.testing.expectEqual(1, try testRun(
        \\(module m (fn main () i32 (let x f32 (+ (float f32 16777216) (float f32 1)))
        \\  (let inf f64 (/ (float f64 1) (float f64 0)))
        \\  (if (= x (float f32 16777216)) (if (> inf (float f64 1)) 1 2) 3)))
    ));
}

test "read authority enters only through host binding and preserves read order" {
    const Reader = struct {
        next: u8 = 0,
        fn read(ptr: *anyopaque) ReadResult {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.next += 1;
            return if (self.next > 2) .{ .err = .Denied } else .{ .ok = self.next };
        }
    };
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const program = try testTree(arena.allocator(),
        \\(module m (fn digits ((x u8) (y u8)) u8 (+ (* x 10) y))
        \\ (fn get ((c IoReadCap)) (result u8) (effects io.read)
        \\  (ok (digits (try (read_byte c)) (try (read_byte c)))))
        \\ (fn main ((c IoReadCap)) i32 (effects io.read)
        \\  (match (get c) (ok x (match (read_byte c) (ok b 0)
        \\    (err e (if (= e .Denied) (if (= x 12) 12 0) 0)))) (err e 0))))
    );
    var reader: Reader = .{};
    var diag: Text = "";
    try std.testing.expectError(error.InvalidEntrySignature, run(std.testing.allocator, program, "main", &diag));
    std.testing.allocator.free(diag);
    try std.testing.expectEqual(12, try runWithReadGrant(std.testing.allocator, program, "main", .{ .context = &reader, .read = Reader.read }, &diag));
    try std.testing.expectEqual(3, reader.next);
}

test "host output, arguments and environment are copied through explicit effects" {
    const Mock = struct {
        out: [128]u8 = undefined,
        out_len: usize = 0,
        err: [64]u8 = undefined,
        err_len: usize = 0,
        fn writeOut(ptr: *anyopaque, bytes: []const u8) bool {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            if (self.out_len + bytes.len > self.out.len) return false;
            @memcpy(self.out[self.out_len..][0..bytes.len], bytes);
            self.out_len += bytes.len;
            return true;
        }
        fn writeErr(ptr: *anyopaque, bytes: []const u8) bool {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            if (self.err_len + bytes.len > self.err.len) return false;
            @memcpy(self.err[self.err_len..][0..bytes.len], bytes);
            self.err_len += bytes.len;
            return true;
        }
        fn envGet(ptr: *anyopaque, name: []const u8) ?[]const u8 {
            _ = ptr;
            return if (std.mem.eql(u8, name, "APP")) "value" else null;
        }
    };
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const program = try testTree(arena.allocator(),
        \\(module m
        \\ (fn main () i32 (effects io.write env.read)
        \\  (let out1 (result unit) (write_out "out\n"))
        \\  (let out2 (result unit) (write_err "err\n"))
        \\  (let xs (slice string) (host_args))
        \\  (let out3 (result unit) (write_out (at xs 0)))
        \\  (let out4 (result unit) (write_out ":"))
        \\  (let out5 (result unit) (write_out (at xs 1)))
        \\  (let out6 (result unit) (write_out ":"))
        \\  (match (host_env "APP")
        \\   (ok value (block (let out7 (result unit) (write_out value)) 5))
        \\   (err e 0))))
    );
    var mock: Mock = .{};
    const argv = [_][]const u8{ "script.ruyi", "alpha" };
    const host = Host{
        .context = &mock,
        .write_out = Mock.writeOut,
        .write_err = Mock.writeErr,
        .env_get = Mock.envGet,
        .args = &argv,
    };
    var diag: Text = "";
    defer std.testing.allocator.free(diag);
    try std.testing.expectEqual(5, try runWithHost(std.testing.allocator, program, "main", &host, &diag));
    try std.testing.expectEqualStrings("out\nscript.ruyi:alpha:value", mock.out[0..mock.out_len]);
    try std.testing.expectEqualStrings("err\n", mock.err[0..mock.err_len]);
}

test "host operations without a host return Denied instead of touching the process" {
    try std.testing.expectEqual(9, try testRun(
        \\(module m
        \\ (fn main () i32 (effects io.write)
        \\  (match (write_out "x")
        \\   (ok u 0)
        \\   (err e (if (= e .Denied) 9 0)))))
    ));
}

test "stdin capability reads through the host grant" {
    const Reader = struct {
        next: u8 = 0,
        fn read(ptr: *anyopaque) ReadResult {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.next += 1;
            return if (self.next > 3) .{ .err = .EndOfInput } else .{ .ok = self.next };
        }
        fn writeOut(_: *anyopaque, _: []const u8) bool {
            return true;
        }
        fn writeErr(_: *anyopaque, _: []const u8) bool {
            return true;
        }
        fn envGet(_: *anyopaque, _: []const u8) ?[]const u8 {
            return null;
        }
    };
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const program = try testTree(arena.allocator(),
        \\(module m
        \\ (fn main () i32 (effects io.read)
        \\  (let cap IoReadCap (stdin_cap))
        \\  (var n i32 0)
        \\  (var more bool true)
        \\  (while more
        \\   (match (read_byte cap)
        \\    (ok b (set n (+ n 1)))
        \\    (err e (set more false))))
        \\  n))
    );
    var reader: Reader = .{};
    var mock: struct {} = .{};
    const host = Host{
        .context = &mock,
        .write_out = Reader.writeOut,
        .write_err = Reader.writeErr,
        .env_get = Reader.envGet,
        .args = &.{},
        .read = .{ .context = &reader, .read = Reader.read },
    };
    var diag: Text = "";
    defer std.testing.allocator.free(diag);
    try std.testing.expectEqual(3, try runWithHost(std.testing.allocator, program, "main", &host, &diag));
}

test "clock and random return host values and deny without a host" {
    const Mock = struct {
        fn writeOut(_: *anyopaque, _: []const u8) bool {
            return true;
        }
        fn writeErr(_: *anyopaque, _: []const u8) bool {
            return true;
        }
        fn envGet(_: *anyopaque, _: []const u8) ?[]const u8 {
            return null;
        }
        fn mono(_: *anyopaque) ?u64 {
            return 100;
        }
        fn wall(_: *anyopaque) ?u64 {
            return 200;
        }
        fn random(_: *anyopaque) ?u64 {
            return 42;
        }
    };
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const program = try testTree(arena.allocator(),
        \\(module m
        \\ (fn main () i32 (effects clock.read random.read)
        \\  (match (clock_mono_ns)
        \\   (ok a (match (clock_wall_ns)
        \\    (ok b (match (random_u64)
        \\     (ok r (if (= a 100) (if (= b 200) (if (= r 42) 7 0) 0) 0))
        \\     (err e 1)))
        \\    (err e 2)))
        \\   (err e 3))))
    );
    var mock: Mock = .{};
    const host = Host{
        .context = &mock,
        .write_out = Mock.writeOut,
        .write_err = Mock.writeErr,
        .env_get = Mock.envGet,
        .args = &.{},
        .clock_mono_ns = Mock.mono,
        .clock_wall_ns = Mock.wall,
        .random_u64 = Mock.random,
    };
    var diag: Text = "";
    defer std.testing.allocator.free(diag);
    try std.testing.expectEqual(7, try runWithHost(std.testing.allocator, program, "main", &host, &diag));
}

test "clock without a host reports Denied" {
    try std.testing.expectEqual(9, try testRun(
        \\(module m
        \\ (fn main () i32 (effects clock.read)
        \\  (match (clock_mono_ns)
        \\   (ok t 0)
        \\   (err e (if (= e .Denied) 9 0)))))
    ));
}

test "filesystem operations cross the host boundary" {
    const MockFs = struct {
        content: [16]u8 = undefined,
        len: usize = 0,
        present: bool = false,
        calls: [16]FsOp = undefined,
        path_bufs: [16][16]u8 = undefined,
        path_lens: [16]usize = undefined,
        count: usize = 0,
        out: [32]u8 = undefined,
        out_len: usize = 0,
        fn fs(ptr: *anyopaque, op: FsOp, first: []const u8, second: []const u8) FsResult {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.calls[self.count] = op;
            @memcpy(self.path_bufs[self.count][0..first.len], first);
            self.path_lens[self.count] = first.len;
            self.count += 1;
            switch (op) {
                .write => {
                    @memcpy(self.content[0..second.len], second);
                    self.len = second.len;
                    self.present = true;
                    return .{ .unit = {} };
                },
                .append => {
                    @memcpy(self.content[self.len..][0..second.len], second);
                    self.len += second.len;
                    return .{ .unit = {} };
                },
                .read_text, .read_bytes => {
                    if (!self.present) return .{ .err = .NotFound };
                    return .{ .bytes = self.content[0..self.len] };
                },
                .exists => return .{ .boolean = self.present },
                .rename => {
                    if (!self.present) return .{ .err = .NotFound };
                    return .{ .unit = {} };
                },
                .remove => {
                    if (!self.present) return .{ .err = .NotFound };
                    self.present = false;
                    return .{ .unit = {} };
                },
                .list => return .{ .list = &.{ "a.txt", "b.txt" } },
                .cwd => return .{ .bytes = "/sandbox" },
                .mkdir => return .{ .unit = {} },
                .stat => return .{ .stat = .{ .size = self.len, .kind = if (self.present) .file else .other } },
            }
        }
        fn writeOut(ptr: *anyopaque, bytes: []const u8) bool {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            @memcpy(self.out[0..bytes.len], bytes);
            self.out_len = bytes.len;
            return true;
        }
        fn writeErr(_: *anyopaque, _: []const u8) bool {
            return true;
        }
        fn envGet(_: *anyopaque, _: []const u8) ?[]const u8 {
            return null;
        }
    };
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const program = try testTree(arena.allocator(),
        \\(module m
        \\ (fn main () i32 (effects file.read file.write io.write)
        \\  (let w (result unit) (fs_write "a.txt" "hello"))
        \\  (match w
        \\   (ok u (block
        \\    (let ap (result unit) (fs_append "a.txt" "!"))
        \\    (match ap
        \\     (ok u2 (block
        \\      (let rd (result string) (fs_read_text "a.txt"))
        \\      (match rd
        \\       (ok text (block
        \\        (let out (result unit) (write_out text))
        \\        (match out
        \\         (ok u3 (block
        \\          (let rb (result (slice u8)) (fs_read_bytes "a.txt"))
        \\          (match rb
        \\           (ok data (block
        \\            (let ls (result (slice string)) (fs_list "."))
        \\            (match ls
        \\             (ok names (block
        \\              (let cw (result string) (fs_cwd))
        \\              (match cw
        \\               (ok dir (block
        \\                (let ex (result bool) (fs_exists "a.txt"))
        \\                (match ex
        \\                 (ok there (block
        \\                  (let rn (result unit) (fs_rename "a.txt" "b.txt"))
        \\                  (match rn
        \\                   (ok u4 (block
        \\                    (let rm (result unit) (fs_remove "b.txt"))
        \\                    (match rm
        \\                     (ok u5 (block
        \\                      (let gone (result bool) (fs_exists "b.txt"))
        \\                      (match gone
        \\                       (ok missing (if there (if missing 0 (if (= (len data) 6) (if (= (len names) 2) 7 0) 0)) 0))
        \\                       (err e 6))))
        \\                     (err e 5))))
        \\                   (err e 4))))
        \\                 (err e 3))))
        \\               (err e 2))))
        \\             (err e 1))))
        \\           (err e 1))))
        \\         (err e 2))))
        \\       (err e 7))))
        \\     (err e 8))))
        \\   (err e 9))))
    );
    var mock: MockFs = .{};
    const host = Host{
        .context = &mock,
        .write_out = MockFs.writeOut,
        .write_err = MockFs.writeErr,
        .env_get = MockFs.envGet,
        .args = &.{},
        .fs = MockFs.fs,
    };
    var diag: Text = "";
    defer std.testing.allocator.free(diag);
    try std.testing.expectEqual(7, try runWithHost(std.testing.allocator, program, "main", &host, &diag));
    try std.testing.expectEqualStrings("hello!", mock.out[0..mock.out_len]);
    try std.testing.expectEqual(@as(usize, 10), mock.count);
    const expected = [_]FsOp{ .write, .append, .read_text, .read_bytes, .list, .cwd, .exists, .rename, .remove, .exists };
    try std.testing.expectEqualSlices(FsOp, &expected, mock.calls[0..mock.count]);
    const paths = [_][]const u8{ "a.txt", "a.txt", "a.txt", "a.txt", ".", "", "a.txt", "a.txt", "b.txt", "b.txt" };
    for (paths, 0..) |want, i| try std.testing.expectEqualStrings(want, mock.path_bufs[i][0..mock.path_lens[i]]);
}

test "filesystem errors keep their tags and deny without a host" {
    try std.testing.expectEqual(9, try testRun(
        \\(module m
        \\ (fn main () i32 (effects file.read)
        \\  (match (fs_read_text "a")
        \\   (ok x 0)
        \\   (err e (if (= e .Denied) 9 0)))))
    ));
    const Mock = struct {
        fn fs(_: *anyopaque, _: FsOp, _: []const u8, _: []const u8) FsResult {
            return .{ .err = .NotFound };
        }
        fn writeOut(_: *anyopaque, _: []const u8) bool {
            return true;
        }
        fn writeErr(_: *anyopaque, _: []const u8) bool {
            return true;
        }
        fn envGet(_: *anyopaque, _: []const u8) ?[]const u8 {
            return null;
        }
    };
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const program = try testTree(arena.allocator(),
        \\(module m
        \\ (fn main () i32 (effects file.read)
        \\  (match (fs_read_text "missing")
        \\   (ok x 0)
        \\   (err e (if (= e .NotFound) 5 0)))))
    );
    var mock: struct {} = .{};
    const host = Host{
        .context = &mock,
        .write_out = Mock.writeOut,
        .write_err = Mock.writeErr,
        .env_get = Mock.envGet,
        .args = &.{},
        .fs = Mock.fs,
    };
    var diag: Text = "";
    defer std.testing.allocator.free(diag);
    try std.testing.expectEqual(5, try runWithHost(std.testing.allocator, program, "main", &host, &diag));
}

test "missing environment variable reports Denied" {
    const Mock = struct {
        fn writeOut(_: *anyopaque, _: []const u8) bool {
            return true;
        }
        fn writeErr(_: *anyopaque, _: []const u8) bool {
            return true;
        }
        fn envGet(_: *anyopaque, _: []const u8) ?[]const u8 {
            return null;
        }
    };
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const program = try testTree(arena.allocator(),
        \\(module m
        \\ (fn main () i32 (effects env.read)
        \\  (match (host_env "MISSING")
        \\   (ok value 0)
        \\   (err e (if (= e .Denied) 4 0)))))
    );
    var mock: Mock = .{};
    const host = Host{
        .context = &mock,
        .write_out = Mock.writeOut,
        .write_err = Mock.writeErr,
        .env_get = Mock.envGet,
        .args = &.{},
    };
    var diag: Text = "";
    defer std.testing.allocator.free(diag);
    try std.testing.expectEqual(4, try runWithHost(std.testing.allocator, program, "main", &host, &diag));
}

test "tool calls convert typed arguments, enforce host decisions and report invalid input" {
    const Mock = struct {
        allowed: bool = true,
        events: usize = 0,
        last_begin_ok: bool = false,
        fn writeOut(_: *anyopaque, _: []const u8) bool {
            return false;
        }
        fn writeErr(_: *anyopaque, _: []const u8) bool {
            return false;
        }
        fn envGet(_: *anyopaque, _: []const u8) ?[]const u8 {
            return null;
        }
        fn tool(ptr: *anyopaque, event: ToolEvent) ToolDecision {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.events += 1;
            if (event.phase == .begin) self.last_begin_ok = event.ok;
            return if (self.allowed) .allow else .deny;
        }
    };
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const program = try testTree(arena.allocator(),
        \\(module tools
        \\ (type In (record (x i32) (s string)))
        \\ (fn echo ((i In)) (result string) (ok (field i s)))
        \\ (tool echo "Echo string")
        \\ (fn main () i32 (effects tool.call)
        \\  (let j Json (json_object "x" (json_of_int (int i32 2)) "s" (json_of_string "ok")))
        \\  (match (tool_call "echo" j)
        \\   (ok out (match (json_get out "value")
        \\     (ok v (match (json_as_string v) (ok s 4) (err e 5)))
        \\     (err e 6)))
        \\   (err e (if (= e .Denied) 7 (if (= e .Invalid) 8 9)))))
        \\ (fn bad () i32 (effects tool.call)
        \\  (match (tool_call "echo" (json_null))
        \\   (ok out 10)
        \\   (err e (if (= e .Invalid) 11 12)))))
    );
    var mock: Mock = .{};
    const host = Host{
        .context = &mock,
        .write_out = Mock.writeOut,
        .write_err = Mock.writeErr,
        .env_get = Mock.envGet,
        .args = &.{},
        .tool = Mock.tool,
    };
    var diag: Text = "";
    defer std.testing.allocator.free(diag);
    try std.testing.expectEqual(4, try runWithHost(std.testing.allocator, program, "main", &host, &diag));
    try std.testing.expectEqual(2, mock.events);
    mock.allowed = false;
    mock.events = 0;
    try std.testing.expectEqual(7, try runWithHost(std.testing.allocator, program, "main", &host, &diag));
    try std.testing.expectEqual(2, mock.events);
    mock.allowed = true;
    mock.events = 0;
    try std.testing.expectEqual(11, try runWithHost(std.testing.allocator, program, "bad", &host, &diag));
}

fn allocationTrial(a: Allocator, program: bytecode.Program) !void {
    var diag: Text = "";
    defer a.free(diag);
    try std.testing.expectEqual(2, try run(a, program, "main", &diag));
}

test "allocation failures unwind call arguments, scopes, and partially initialized values" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const program = try testTree(arena.allocator(),
        \\(module m (fn wrap ((xs (array 2 string))) (result (record (item string)))
        \\ (ok (record_of ((item string (at xs 1))))))
        \\ (fn main () i32 (match (wrap (array_of string "abc" "é"))
        \\ (ok r (match (convert i32 (len (utf8_bytes (field r item)))) (ok x x) (err e 0)))
        \\ (err e 0))))
    );
    try std.testing.checkAllAllocationFailures(std.testing.allocator, allocationTrial, .{program});
}
