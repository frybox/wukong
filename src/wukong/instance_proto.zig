// wukong daemon↔agent 实例内部协议——纯协议层（架构设计 §13.3 分层）
//
// 与 client⇄daemon 控制面（ipc.zig）是两套协议，不混用：本层是实例经上行
// socketpair 上报的事件流。行帧 JSONL（'\n' 分隔，max_line_bytes 上限同
// 控制面）。无 IO、无副作用，单测全覆盖。
// 注意：std.json.Stringify 对 tagged union 输出裸变体字段（{"tool_call":{..}}），
// 与事件协议要求的 {"type":..} 不符，故序列化/解析均手工（镜像 ipc.zig）。

const std = @import("std");

pub const max_line_bytes: usize = 1024 * 1024;

pub const Error = error{
    ParseError,
    UnknownEvent,
    InvalidParams,
    OutOfMemory,
};

/// 实例上报的事件（M2.5 ② 为合成骨架；真实 agent loop 的事件类型后续扩展）。
pub const Event = union(enum) {
    instance_ready: struct { pid: u64 },
    thinking: struct { text: []const u8 },
    tool_call: struct { name: []const u8, arguments: []const u8 },
    output: struct { text: []const u8 },
    instance_exit: struct { code: u32 },
};

// ============================================================
// 解析（daemon 侧：上行帧校验；实例侧：单测）
// ============================================================

pub fn parseEvent(a: std.mem.Allocator, line: []const u8) Error!Event {
    const value = std.json.parseFromSliceLeaky(std.json.Value, a, line, .{}) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.ParseError,
    };
    if (value != .object) return error.ParseError;
    const obj = value.object;

    const type_val = obj.get("type") orelse return error.InvalidParams;
    if (type_val != .string) return error.InvalidParams;
    const type_name = type_val.string;

    if (std.mem.eql(u8, type_name, "instance_ready")) {
        return .{ .instance_ready = .{ .pid = try intField(obj.get("pid") orelse return error.InvalidParams, u64) } };
    }
    if (std.mem.eql(u8, type_name, "thinking")) {
        return .{ .thinking = .{ .text = try strField(obj, "text") } };
    }
    if (std.mem.eql(u8, type_name, "tool_call")) {
        return .{ .tool_call = .{
            .name = try strField(obj, "name"),
            .arguments = try strField(obj, "arguments"),
        } };
    }
    if (std.mem.eql(u8, type_name, "output")) {
        return .{ .output = .{ .text = try strField(obj, "text") } };
    }
    if (std.mem.eql(u8, type_name, "instance_exit")) {
        return .{ .instance_exit = .{ .code = try intField(obj.get("code") orelse return error.InvalidParams, u32) } };
    }
    return error.UnknownEvent;
}

fn strField(obj: std.json.ObjectMap, name: []const u8) Error![]const u8 {
    const v = obj.get(name) orelse return error.InvalidParams;
    if (v != .string) return error.InvalidParams;
    return v.string;
}

/// JSON 整数 → 无符号整数，带符号/范围检查。
fn intField(v: std.json.Value, comptime T: type) Error!T {
    if (v != .integer or v.integer < 0 or v.integer > std.math.maxInt(T)) return error.InvalidParams;
    return @intCast(v.integer);
}

// ============================================================
// 序列化（实例侧：上行帧）
// ============================================================

const SO = std.json.Stringify.Options{ .emit_null_optional_fields = false };

pub fn eventLine(a: std.mem.Allocator, ev: Event) ![]u8 {
    return switch (ev) {
        .instance_ready => |v| std.json.Stringify.valueAlloc(a, .{
            .type = "instance_ready",
            .pid = v.pid,
        }, SO),
        .thinking => |v| std.json.Stringify.valueAlloc(a, .{ .type = "thinking", .text = v.text }, SO),
        .tool_call => |v| std.json.Stringify.valueAlloc(a, .{
            .type = "tool_call",
            .name = v.name,
            .arguments = v.arguments,
        }, SO),
        .output => |v| std.json.Stringify.valueAlloc(a, .{ .type = "output", .text = v.text }, SO),
        .instance_exit => |v| std.json.Stringify.valueAlloc(a, .{ .type = "instance_exit", .code = v.code }, SO),
    };
}

// ============================================================
// 展示（client 侧：把回放的 event Value 渲染成一行）
// ============================================================

/// event 为 JSON object（{"type":..}），渲染为可读行。失败返回空串。
pub fn eventDisplay(a: std.mem.Allocator, value: std.json.Value) []u8 {
    const obj = value.object;
    const t = obj.get("type") orelse return "";
    if (t != .string) return "";
    const type_name = t.string;
    if (std.mem.eql(u8, type_name, "instance_ready")) {
        return std.fmt.allocPrint(a, "instance_ready pid={d}", .{intOf(obj, "pid")}) catch "";
    }
    if (std.mem.eql(u8, type_name, "thinking")) {
        return std.fmt.allocPrint(a, "thinking {s}", .{strOf(obj, "text")}) catch "";
    }
    if (std.mem.eql(u8, type_name, "tool_call")) {
        return std.fmt.allocPrint(a, "tool_call {s} {s}", .{ strOf(obj, "name"), strOf(obj, "arguments") }) catch "";
    }
    if (std.mem.eql(u8, type_name, "output")) {
        return std.fmt.allocPrint(a, "output {s}", .{strOf(obj, "text")}) catch "";
    }
    if (std.mem.eql(u8, type_name, "instance_exit")) {
        return std.fmt.allocPrint(a, "instance_exit code={d}", .{intOf(obj, "code")}) catch "";
    }
    return "";
}

fn strOf(obj: std.json.ObjectMap, name: []const u8) []const u8 {
    const v = obj.get(name) orelse return "";
    if (v != .string) return "";
    return v.string;
}

fn intOf(obj: std.json.ObjectMap, name: []const u8) u64 {
    const v = obj.get(name) orelse return 0;
    if (v != .integer) return 0;
    return @intCast(@max(0, v.integer));
}

// ============================================================
// 测试
// ============================================================

const testing = std.testing;

test "parseEvent：全类型" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const r = try parseEvent(a, "{\"type\":\"instance_ready\",\"pid\":42}");
    try testing.expect(r == .instance_ready);
    try testing.expectEqual(@as(u64, 42), r.instance_ready.pid);

    const t = try parseEvent(a, "{\"type\":\"thinking\",\"text\":\"理解用户意图\"}");
    try testing.expect(t == .thinking);
    try testing.expectEqualStrings("理解用户意图", t.thinking.text);

    const tc = try parseEvent(a, "{\"type\":\"tool_call\",\"name\":\"run_shell\",\"arguments\":\"{}\"}");
    try testing.expect(tc == .tool_call);
    try testing.expectEqualStrings("run_shell", tc.tool_call.name);
    try testing.expectEqualStrings("{}", tc.tool_call.arguments);

    const o = try parseEvent(a, "{\"type\":\"output\",\"text\":\"hi\"}");
    try testing.expect(o == .output);
    try testing.expectEqualStrings("hi", o.output.text);

    const e = try parseEvent(a, "{\"type\":\"instance_exit\",\"code\":0}");
    try testing.expect(e == .instance_exit);
    try testing.expectEqual(@as(u32, 0), e.instance_exit.code);
}

test "parseEvent：非法输入" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    try testing.expectError(error.ParseError, parseEvent(a, "{not json"));
    try testing.expectError(error.ParseError, parseEvent(a, "[1,2]"));
    try testing.expectError(error.InvalidParams, parseEvent(a, "{\"type\":\"thinking\"}"));
    try testing.expectError(error.InvalidParams, parseEvent(a, "{\"type\":\"instance_ready\",\"pid\":-1}"));
    try testing.expectError(error.InvalidParams, parseEvent(a, "{\"type\":\"instance_exit\",\"code\":999999999999}"));
    try testing.expectError(error.UnknownEvent, parseEvent(a, "{\"type\":\"nope\"}"));
}

test "eventLine/parseEvent 往返" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const evs = [_]Event{
        .{ .instance_ready = .{ .pid = 7 } },
        .{ .thinking = .{ .text = "思考中" } },
        .{ .tool_call = .{ .name = "run_shell", .arguments = "{\"cmd\":\"echo hi\"}" } },
        .{ .output = .{ .text = "hi" } },
        .{ .instance_exit = .{ .code = 0 } },
    };
    for (evs) |ev| {
        const line = try eventLine(a, ev);
        const back = try parseEvent(a, line);
        const line2 = try eventLine(a, back);
        try testing.expectEqualStrings(line, line2);
    }
}

test "eventDisplay：各类型渲染" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const v = try std.json.parseFromSliceLeaky(std.json.Value, a, "{\"type\":\"tool_call\",\"name\":\"run_shell\",\"arguments\":\"{}\"}", .{});
    try testing.expectEqualStrings("tool_call run_shell {}", eventDisplay(a, v));

    const v2 = try std.json.parseFromSliceLeaky(std.json.Value, a, "{\"type\":\"unknown\",\"x\":1}", .{});
    try testing.expectEqualStrings("", eventDisplay(a, v2));
}
