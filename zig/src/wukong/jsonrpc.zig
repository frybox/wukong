// JSON-RPC 2.0 消息编解码——MCP 传输层纯协议（需求 FR-4.3）
//
// 只实现 MCP stdio 传输需要的子集：客户端发 request（带 id）与
// notification（无 id），收 response（result 或 error 对象）。params/result
// 为已解析 JSON Value（parseFromSliceLeaky，生命周期随调用方 arena）。
// 无 IO、无副作用，单测全覆盖。

const std = @import("std");

pub const Error = error{
    ParseError,
    OutOfMemory,
    BadResponse,
};

/// JSON-RPC error 对象（error 响应）。
pub const ErrorObj = struct {
    code: i64,
    message: []const u8,
};

/// 消息三态。request/response 的 id 可为 null（通知/无匹配响应）。
pub const Message = union(enum) {
    request: struct { id: ?u64, method: []const u8, params: ?std.json.Value },
    response: struct { id: ?u64, result: ?std.json.Value, @"error": ?ErrorObj },
    notification: struct { method: []const u8, params: ?std.json.Value },
};

const SO = std.json.Stringify.Options{ .emit_null_optional_fields = false };

/// 请求行：{"jsonrpc":"2.0","id":N,"method":"...","params":...}（params 缺省省略）。
pub fn requestLine(a: std.mem.Allocator, id: u64, method: []const u8, params: ?std.json.Value) ![]u8 {
    return std.json.Stringify.valueAlloc(a, .{
        .jsonrpc = "2.0",
        .id = id,
        .method = method,
        .params = params,
    }, SO);
}

/// 通知行（无 id）。
pub fn notificationLine(a: std.mem.Allocator, method: []const u8, params: ?std.json.Value) ![]u8 {
    return std.json.Stringify.valueAlloc(a, .{
        .jsonrpc = "2.0",
        .method = method,
        .params = params,
    }, SO);
}

/// 解析一行 → Message。非对象/非 2.0/缺必要字段 → error.BadResponse。
pub fn parse(a: std.mem.Allocator, line: []const u8) Error!Message {
    const value = std.json.parseFromSliceLeaky(std.json.Value, a, line, .{}) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.ParseError,
    };
    if (value != .object) return error.BadResponse;
    const obj = value.object;
    const ver = obj.get("jsonrpc") orelse return error.BadResponse;
    if (ver != .string or !std.mem.eql(u8, ver.string, "2.0")) return error.BadResponse;

    // 有 method → request（带 id）或 notification（无 id）
    if (obj.get("method")) |mv| {
        if (mv != .string) return error.BadResponse;
        const method = mv.string;
        const params = obj.get("params");
        if (obj.get("id")) |idv| {
            const id: ?u64 = if (idv == .null) null else try parseInt(idv);
            return .{ .request = .{ .id = id, .method = method, .params = params } };
        }
        return .{ .notification = .{ .method = method, .params = params } };
    }

    // 无 method → response：id 必需，result 或 error 二选一
    const idv = obj.get("id") orelse return error.BadResponse;
    const id: ?u64 = if (idv == .null) null else try parseInt(idv);
    if (obj.get("error")) |ev| {
        if (ev != .object) return error.BadResponse;
        const code_v = ev.object.get("code") orelse return error.BadResponse;
        if (code_v != .integer) return error.BadResponse;
        const msg_v = ev.object.get("message") orelse return error.BadResponse;
        if (msg_v != .string) return error.BadResponse;
        return .{ .response = .{ .id = id, .result = null, .@"error" = .{ .code = code_v.integer, .message = msg_v.string } } };
    }
    return .{ .response = .{ .id = id, .result = obj.get("result"), .@"error" = null } };
}

fn parseInt(v: std.json.Value) Error!u64 {
    if (v != .integer or v.integer < 0) return error.BadResponse;
    return @intCast(v.integer);
}

// ============================================================
// 测试
// ============================================================

const testing = std.testing;

test "requestLine：请求/通知序列化（params 缺省省略）" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const r = try requestLine(a, 7, "initialize", null);
    try testing.expectEqualStrings("{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"initialize\"}", r);

    const n = try notificationLine(a, "notifications/initialized", null);
    try testing.expectEqualStrings("{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}", n);
}

test "parse：request / notification 往返" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const req = try parse(a, "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"x\"}}");
    try testing.expect(req == .request);
    try testing.expectEqual(@as(?u64, 3), req.request.id);
    try testing.expectEqualStrings("tools/call", req.request.method);
    try testing.expectEqualStrings("x", req.request.params.?.object.get("name").?.string);

    const notif = try parse(a, "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/cancelled\"}");
    try testing.expect(notif == .notification);
    try testing.expectEqualStrings("notifications/cancelled", notif.notification.method);
    try testing.expect(notif.notification.params == null);
}

test "parse：response result / error" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const ok = try parse(a, "{\"jsonrpc\":\"2.0\",\"id\":5,\"result\":{\"tools\":[]}}");
    try testing.expect(ok == .response);
    try testing.expectEqual(@as(?u64, 5), ok.response.id);
    try testing.expect(ok.response.@"error" == null);
    try testing.expectEqual(@as(usize, 0), ok.response.result.?.object.get("tools").?.array.items.len);

    const err = try parse(a, "{\"jsonrpc\":\"2.0\",\"id\":6,\"error\":{\"code\":-32602,\"message\":\"bad\"}}");
    try testing.expect(err == .response);
    try testing.expectEqual(@as(?u64, 6), err.response.id);
    try testing.expect(err.response.result == null);
    try testing.expectEqual(@as(i64, -32602), err.response.@"error".?.code);
    try testing.expectEqualStrings("bad", err.response.@"error".?.message);
}

test "parse：非法输入分类" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    try testing.expectError(error.ParseError, parse(a, "{not json"));
    try testing.expectError(error.BadResponse, parse(a, "[1,2]"));
    try testing.expectError(error.BadResponse, parse(a, "{\"jsonrpc\":\"1.0\",\"method\":\"x\"}"));
    try testing.expectError(error.BadResponse, parse(a, "{\"jsonrpc\":\"2.0\",\"result\":1}")); // 缺 id
    try testing.expectError(error.BadResponse, parse(a, "{\"jsonrpc\":\"2.0\",\"id\":1,\"error\":{}}")); // 缺 code/message
}
