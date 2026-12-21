//! wukong houtou spike — 最小 JSON-RPC 2.0 核心
//!
//! 一个实现同时服务两个角色（对应 产品方向 §6.7 判据 b）：
//!   - ACP server 侧：haomao 收编辑器发来的请求（initialize / session/new /
//!     session/prompt …），解析 → 交给 agent 循环 → 用同一套 encode 回包。
//!   - MCP client 侧：haomao 向 MCP server 发请求并等待响应，Pending 表
//!     用 id 配对“哪条响应对应哪个 method”。
//!
//! 传输无关：JSONL（ACP stdio）与 Streamable HTTP（MCP）只是包装，
//! 编解码核心零拷贝共享。
//!
//! Zig 0.16 API：std.json.Value 动态解析 + std.json.Stringify 序列化。

const std = @import("std");

pub const parse_error_code: i64 = -32700;
pub const invalid_request_code: i64 = -32600;
pub const method_not_found_code: i64 = -32601;
pub const invalid_params_code: i64 = -32602;
pub const internal_error_code: i64 = -32603;

pub const Id = union(enum) {
    string: []const u8,
    number: i64,
    null,

    pub fn eql(a: Id, b: Id) bool {
        if (std.meta.activeTag(a) != std.meta.activeTag(b)) return false;
        return switch (a) {
            .string => |s| std.mem.eql(u8, s, b.string),
            .number => |n| n == b.number,
            .null => true,
        };
    }
};

pub const Error = struct {
    code: i64,
    message: []const u8,
    data: ?std.json.Value = null,
};

pub const Message = union(enum) {
    /// 收到或发出：带 id 的请求
    request: Request,
    /// 收到或发出：无 id 的通知（事件、流式增量）
    notification: Notification,
    /// 收到或发出：对某个 id 的响应
    response: Response,

    pub const Request = struct {
        id: Id,
        method: []const u8,
        params: std.json.Value = .null,
    };
    pub const Notification = struct {
        method: []const u8,
        params: std.json.Value = .null,
    };
    pub const Response = struct {
        id: Id,
        result: std.json.Value = .null,
        @"error": ?Error = null,
    };
};

/// 解析一条 JSON-RPC 消息（任一方向通用）。
/// alloc 归属：返回的 Message 中字符串/参数树均引用 alloc 分配的内存，
/// 生命周期与 alloc 绑定（spike：arena 即可）。
pub fn parse(alloc: std.mem.Allocator, bytes: []const u8) !Message {
    const v = std.json.parseFromSliceLeaky(std.json.Value, alloc, bytes, .{}) catch
        return error.ParseFailed;
    if (v != .object) return error.NotAnObject;
    const obj = v.object;

    const id: Id = if (obj.get("id")) |idv| switch (idv) {
        .string => |s| .{ .string = s },
        .integer => |n| .{ .number = n },
        .number_string => |n| .{ .number = std.fmt.parseInt(i64, n, 10) catch return error.BadId },
        .null => .null,
        else => return error.BadId,
    } else .null;

    // 有 method → request 或 notification
    if (obj.get("method")) |mv| {
        if (mv != .string) return error.BadMethod;
        if (obj.get("id") != null) {
            return .{ .request = .{
                .id = id,
                .method = mv.string,
                .params = obj.get("params") orelse .null,
            } };
        }
        return .{ .notification = .{
            .method = mv.string,
            .params = obj.get("params") orelse .null,
        } };
    }

    // 无 method 有 id → response
    if (obj.get("id") != null) {
        var resp: Message.Response = .{ .id = id };
        if (obj.get("error")) |ev| {
            if (ev != .object) return error.BadError;
            const code_v = ev.object.get("code") orelse return error.BadError;
            const msg_v = ev.object.get("message") orelse return error.BadError;
            if (code_v != .integer) return error.BadError;
            if (msg_v != .string) return error.BadError;
            resp.@"error" = .{
                .code = code_v.integer,
                .message = msg_v.string,
                .data = ev.object.get("data"),
            };
        } else {
            resp.result = obj.get("result") orelse .null;
        }
        return .{ .response = resp };
    }

    return error.NotJsonRpc;
}

/// 序列化任意可 Stringify 的值为 JSON 文本。
pub fn encodeValue(alloc: std.mem.Allocator, v: anytype) ![]u8 {
    return std.json.Stringify.valueAlloc(alloc, v, .{});
}

pub fn encodeRequest(
    alloc: std.mem.Allocator,
    id: Id,
    method: []const u8,
    params: ?std.json.Value,
) ![]u8 {
    var id_obj = std.json.ObjectMap{};
    _ = &id_obj;
    // id 直接内联进 struct：用小包装类型区分三种形态
    const body = .{
        .jsonrpc = "2.0",
        .id = IdJson{ .id = id },
        .method = method,
        .params = params orelse std.json.Value{ .null = {} },
    };
    return encodeValue(alloc, body);
}

pub fn encodeNotification(
    alloc: std.mem.Allocator,
    method: []const u8,
    params: ?std.json.Value,
) ![]u8 {
    const body = .{
        .jsonrpc = "2.0",
        .method = method,
        .params = params orelse std.json.Value{ .null = {} },
    };
    return encodeValue(alloc, body);
}

pub fn encodeResponse(
    alloc: std.mem.Allocator,
    id: Id,
    result: std.json.Value,
) ![]u8 {
    const body = .{
        .jsonrpc = "2.0",
        .id = IdJson{ .id = id },
        .result = result,
    };
    return encodeValue(alloc, body);
}

pub fn encodeErrorResponse(
    alloc: std.mem.Allocator,
    id: Id,
    err: Error,
) ![]u8 {
    const err_body = .{
        .code = err.code,
        .message = err.message,
        .data = err.data,
    };
    const body = .{
        .jsonrpc = "2.0",
        .id = IdJson{ .id = id },
        .@"error" = err_body,
    };
    return encodeValue(alloc, body);
}

/// id 的序列化桥：std.json.Value 的三种 id 形态。
const IdJson = struct {
    id: Id,

    pub fn jsonStringify(self: IdJson, jws: anytype) !void {
        switch (self.id) {
            .string => |s| try jws.write(s),
            .number => |n| try jws.write(n),
            .null => try jws.write(null),
        }
    }
};

/// client 侧挂起表：id → method，用于响应配对（ACP server 回包、MCP client 收包共用）。
pub const Pending = struct {
    map: std.AutoHashMapUnmanaged(i64, []const u8) = .{},
    next_id: i64 = 1,

    pub fn register(self: *Pending, alloc: std.mem.Allocator, method: []const u8) !i64 {
        const id = self.next_id;
        self.next_id += 1;
        try self.map.put(alloc, id, method);
        return id;
    }

    /// 配对成功返回 method 并从表中移除；未知 id 返回 null。
    pub fn take(self: *Pending, id: i64) ?[]const u8 {
        const kv = self.map.fetchRemove(id) orelse return null;
        return kv.value;
    }

    pub fn deinit(self: *Pending, alloc: std.mem.Allocator) void {
        self.map.deinit(alloc);
    }
};

// ─────────────────────────────────────────────────────────────────
// 测试：单实现覆盖 ACP-server 与 MCP-client 两个方向的用例
// ─────────────────────────────────────────────────────────────────

const testing = std.testing;

/// 测试辅助：每条消息一个 arena，模拟真实代码的消息生命周期。
const MsgArena = struct {
    inner: std.heap.ArenaAllocator,

    fn init() MsgArena {
        return .{ .inner = std.heap.ArenaAllocator.init(testing.allocator) };
    }
    fn deinit(self: *MsgArena) void {
        self.inner.deinit();
    }
    fn alloc(self: *MsgArena) std.mem.Allocator {
        return self.inner.allocator();
    }
};

test "parse: ACP server 收到 initialize 请求（字符串 id）" {
    var ma = MsgArena.init();
    defer ma.deinit();
    const req =
        \\{"jsonrpc":"2.0","id":"init-1","method":"initialize","params":{"protocolVersion":1,"clientCapabilities":{"fs":true}}}
    ;
    const msg = try parse(ma.alloc(), req);
    try testing.expectEqualSlices(u8, "initialize", msg.request.method);
    try testing.expectEqualSlices(u8, "init-1", msg.request.id.string);
    const caps = msg.request.params.object.get("clientCapabilities").?;
    try testing.expect(caps.object.get("fs").?.bool);
}

test "parse: 通知（无 id）—— ACP session/update 类" {
    var ma = MsgArena.init();
    defer ma.deinit();
    const note =
        \\{"jsonrpc":"2.0","method":"notifications/initialized"}
    ;
    const msg = try parse(ma.alloc(), note);
    try testing.expectEqualSlices(u8, "notifications/initialized", msg.notification.method);
}

test "parse: 数字 id 请求 —— MCP server 端工具调用" {
    var ma = MsgArena.init();
    defer ma.deinit();
    const req =
        \\{"jsonrpc":"2.0","id":42,"method":"tools/call","params":{"name":"read_file","arguments":{"path":"/tmp/x"}}}
    ;
    const msg = try parse(ma.alloc(), req);
    try testing.expectEqual(@as(i64, 42), msg.request.id.number);
    try testing.expectEqualSlices(u8, "tools/call", msg.request.method);
    try testing.expectEqualSlices(u8, "read_file", msg.request.params.object.get("name").?.string);
}

test "parse: 成功响应与错误响应" {
    var ma = MsgArena.init();
    defer ma.deinit();
    const ok =
        \\{"jsonrpc":"2.0","id":7,"result":{"tools":[{"name":"bash"}]}}
    ;
    const ok_msg = try parse(ma.alloc(), ok);
    try testing.expect(ok_msg.response.@"error" == null);
    const tools = ok_msg.response.result.object.get("tools").?;
    try testing.expectEqualSlices(u8, "bash", tools.array.items[0].object.get("name").?.string);

    const bad =
        \\{"jsonrpc":"2.0","id":"x","error":{"code":-32601,"message":"method not found"}}
    ;
    const bad_msg = try parse(ma.alloc(), bad);
    try testing.expectEqual(@as(i64, -32601), bad_msg.response.@"error".?.code);
}

test "parse: 坏 JSON 报 ParseFailed" {
    var ma = MsgArena.init();
    defer ma.deinit();
    try testing.expectError(error.ParseFailed, parse(ma.alloc(), "{oops"));
}

test "encode: 请求/通知/响应 roundtrip —— 两个方向复用同一核心" {
    const a = testing.allocator;
    var ma = MsgArena.init();
    defer ma.deinit();

    // MCP client 视角：发 initialize，收到响应后配对
    const req_bytes = try encodeRequest(a, .{ .number = 1 }, "initialize", null);
    defer a.free(req_bytes);
    const req_msg = try parse(ma.alloc(), req_bytes);
    try testing.expectEqualSlices(u8, "initialize", req_msg.request.method);
    try testing.expectEqual(@as(i64, 1), req_msg.request.id.number);

    const resp_bytes = try encodeResponse(a, .{ .number = 1 }, std.json.Value{ .bool = true });
    defer a.free(resp_bytes);
    const resp_msg = try parse(ma.alloc(), resp_bytes);
    try testing.expect(resp_msg.response.result.bool);
    try testing.expect(resp_msg.response.id.eql(.{ .number = 1 }));
}

test "encode: 带 params 的请求与 null id" {
    const a = testing.allocator;
    var ma = MsgArena.init();
    defer ma.deinit();
    // 手工构造 params：{"query":"你好"}
    var pm: std.json.ObjectMap = .empty;
    defer pm.deinit(a);
    try pm.put(a, "query", std.json.Value{ .string = "你好 wukong" });
    const req_bytes = try encodeRequest(a, .{ .string = "s1" }, "session/prompt", .{ .object = pm });
    defer a.free(req_bytes);
    const msg = try parse(ma.alloc(), req_bytes);
    try testing.expectEqualSlices(u8, "session/prompt", msg.request.method);
    try testing.expectEqualSlices(u8, "你好 wukong", msg.request.params.object.get("query").?.string);

    // id:null 的响应（错误发生在 id 未知时）
    const err_bytes = try encodeErrorResponse(a, .null, .{
        .code = parse_error_code,
        .message = "Parse error",
    });
    defer a.free(err_bytes);
    const em = try parse(ma.alloc(), err_bytes);
    try testing.expect(em.response.id == .null);
    try testing.expectEqual(@as(i64, -32700), em.response.@"error".?.code);
}

test "Pending: MCP client 挂起表配对" {
    const a = testing.allocator;
    var pending: Pending = .{};
    defer pending.deinit(a);

    const id1 = try pending.register(a, "initialize");
    const id2 = try pending.register(a, "tools/list");
    try testing.expectEqual(@as(i64, 1), id1);
    try testing.expectEqual(@as(i64, 2), id2);

    // 响应 id=2 到达 → 配对出 tools/list，且只消费一次
    try testing.expectEqualSlices(u8, "tools/list", pending.take(id2).?);
    try testing.expect(pending.take(id2) == null);
    try testing.expectEqualSlices(u8, "initialize", pending.take(id1).?);
}

test "JSONL 行协议：一条消息一行（ACP stdio 形态）" {
    const a = testing.allocator;
    var ma = MsgArena.init();
    defer ma.deinit();
    const line = try encodeNotification(a, "session/update", .{ .string = "partial token" });
    defer a.free(line);
    // 编码产物必须是单行（无裸换行）
    try testing.expect(std.mem.indexOfScalar(u8, line, '\n') == null);
    // 按行切开后可直接 parse
    const msg = try parse(ma.alloc(), line);
    try testing.expectEqualSlices(u8, "session/update", msg.notification.method);
}
