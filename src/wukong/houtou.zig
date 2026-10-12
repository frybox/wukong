// wukong houtou —— 薄 OpenAI 兼容客户端（架构设计 §13.4，FR-2）
//
// 与houtou（llama-server 的 OpenAI 兼容端点，或本仓库 mock wukong-mock-houtou）对话：
//   health()          GET  {base}/health        → 200 即健康（llama-server 判定）
//   chat()            POST {base}/v1/chat/completions (stream=true) SSE 逐帧消费，累积 content
//   parseDecision()   把 LLM 回复的决策 JSON 文本解析为 LlmDecision{thinking, action}
//
// 传输层：受限 HTTP/1.1 极简客户端（裸 socket + 限时读），供单线程事件循环内
// 调用（instance 决策点 / daemon 健康检查）——每步底层读经 Socket.receiveTimeout
// 限时、读前检查中断标志：脑无响应 → error.Timeout（调用方回落参考决策 / 判不健康），
// SIGTERM 期间 → error.Interrupted（决策点早退）。不做 TLS/重定向/keep-alive：
// 脑端点可为本地或远程主机，明文 HTTP（FR-9.2 判定；TLS 由用户负责，如 SSH tunnel）。
//
// 决策协议（与 mock_houtou.zig 一致）：
//   user content  = JSON 状态 {"plan":[...],"step_idx":N,"last_code":X,"task":"<名>"}
//   LLM content   = JSON {"thinking":"...","action":{"type":"finish"|"abort"|
//                    "run_shell","cmd":...|"run_tool","name":...,"args_json":...}}
//   动作与 agent_loop.Action 同型 → 实例 loop 的 switch 原样复用。

const std = @import("std");
const Io = std.Io;
const net = Io.net;
const agent_loop = @import("agent_loop.zig");

const SO = std.json.Stringify.Options{ .emit_null_optional_fields = false };

/// OpenAI 兼容对话消息（chat() 入参）。
pub const Message = struct {
    role: []const u8, // "system" | "user" | "assistant"
    content: []const u8,
};

/// LLM 决策：推理文本 + 动作（与 agent_loop.Action 同型，供实例 loop 直接 switch）。
pub const LlmDecision = struct {
    thinking: []const u8,
    action: agent_loop.Action,
};

/// 限时行缓冲 reader：每步底层读经 Socket.receiveTimeout 限时（read_timeout），
/// 读前检查中断标志（SIGTERM → error.Interrupted，决策点可早退）。
const HttpReader = struct {
    stream: net.Stream,
    io: Io,
    buf: []u8,
    /// 若非空，deinit 时释放（doRequest 堆分配，避免读缓冲指向已回收的栈帧）。
    owned_buf: ?[]u8 = null,
    start: usize = 0,
    end: usize = 0,
    eof: bool = false,
    timeout: Io.Timeout,
    interrupt: ?*const std.atomic.Value(bool) = null,
    line: std.ArrayList(u8) = .empty,

    fn deinit(self: *HttpReader, a: std.mem.Allocator) void {
        self.line.deinit(a);
        if (self.owned_buf) |b| a.free(b);
    }

    /// 底层读一次（优先消费缓冲，否则限时读 socket），返回新字节数。
    fn readSome(self: *HttpReader) !usize {
        if (self.interrupt) |i| {
            if (i.load(.seq_cst)) return error.Interrupted;
        }
        const msg = try self.stream.socket.receiveTimeout(self.io, self.buf, self.timeout);
        const n = msg.data.len;
        if (n == 0) {
            self.eof = true;
            return 0;
        }
        self.start = 0;
        self.end = n;
        return n;
    }

    /// 下一行（不含 '\n'；'\r' 由调用方 trim）。EOF 且无剩余 → null。
    fn nextLine(self: *HttpReader, a: std.mem.Allocator) !?[]const u8 {
        self.line.clearRetainingCapacity();
        while (true) {
            if (self.start < self.end) {
                if (std.mem.indexOfScalar(u8, self.buf[self.start..self.end], '\n')) |rel| {
                    try self.line.appendSlice(a, self.buf[self.start .. self.start + rel]);
                    self.start += rel + 1;
                    return self.line.items;
                }
                try self.line.appendSlice(a, self.buf[self.start..self.end]);
                self.start = self.end;
            }
            if (self.eof) return if (self.line.items.len == 0) null else self.line.items;
            if (self.end == self.buf.len) return error.LineTooLong;
            if (try self.readSome() == 0) self.eof = true;
        }
    }

    /// 原始字节读（消费缓冲优先，否则限时读 socket）。EOF → 0。
    fn readRaw(self: *HttpReader, out: []u8) !usize {
        if (self.start < self.end) {
            const n = @min(out.len, self.end - self.start);
            @memcpy(out[0..n], self.buf[self.start .. self.start + n]);
            self.start += n;
            return n;
        }
        if (self.eof) return 0;
        const n = try self.readSome();
        if (n == 0) return 0;
        const c = @min(out.len, n);
        @memcpy(out[0..c], self.buf[0..c]);
        self.start = c;
        return c;
    }

    /// 读满 out（中途 EOF → error.Unexpected）。
    fn readExact(self: *HttpReader, out: []u8) !void {
        var got: usize = 0;
        while (got < out.len) {
            const n = try self.readRaw(out[got..]);
            if (n == 0) return error.Unexpected;
            got += n;
        }
    }
};

/// houtou客户端：host/port + 限时配置（解析自 base_url，如 http://127.0.0.1:8080/v1）。
pub const Client = struct {
    io: Io,
    allocator: std.mem.Allocator,
    host: []const u8,
    port: u16,
    /// 每步底层读的限时（无数据到达即超时）。
    read_timeout: Io.Timeout,
    /// 可选中断标志：置位 → 读前返回 error.Interrupted（决策点可响应 SIGTERM）。
    interrupt: ?*const std.atomic.Value(bool) = null,

    /// 解析 base_url → Client。仅支持 http://host[:port][/v1]（本地明文，无 TLS）。
    pub fn init(
        io: Io,
        a: std.mem.Allocator,
        base_url: []const u8,
        read_timeout: Io.Timeout,
    ) !Client {
        const rest = std.mem.trim(u8, base_url, "/");
        if (!std.mem.startsWith(u8, rest, "http://")) return error.UnsupportedScheme;
        var authority = rest["http://".len..];
        if (std.mem.endsWith(u8, authority, "/v1")) authority = authority[0 .. authority.len - 3];
        if (std.mem.indexOfScalar(u8, authority, '/')) |s| authority = authority[0..s];
        const colon = std.mem.lastIndexOfScalar(u8, authority, ':');
        if (colon) |ci| {
            const port = std.fmt.parseInt(u16, authority[ci + 1 ..], 10) catch return error.BadAddress;
            return .{
                .io = io,
                .allocator = a,
                .host = try a.dupe(u8, authority[0..ci]),
                .port = port,
                .read_timeout = read_timeout,
            };
        }
        return .{
            .io = io,
            .allocator = a,
            .host = try a.dupe(u8, authority),
            .port = 80,
            .read_timeout = read_timeout,
        };
    }

    /// 健康检查：GET /health，200 → true，其余状态/连接失败 → false/error。
    pub fn health(self: *const Client, a: std.mem.Allocator) !bool {
        var resp = try self.doRequest(a, "GET", "/health", null);
        defer resp.reader.deinit(a);
        return resp.status == 200;
    }

    /// 对话：POST /v1/chat/completions (stream=true)，SSE 累积 content 返回完整回复。
    pub fn chat(self: *const Client, a: std.mem.Allocator, model: []const u8, messages: []const Message) ![]const u8 {
        const body = try buildChatBody(a, model, messages);
        defer a.free(body);
        var resp = try self.doRequest(a, "POST", "/v1/chat/completions", body);
        defer resp.reader.deinit(a);
        if (resp.status != 200) return error.BadStatus;

        // 解码响应体（chunked / content-length / 未知长度到 EOF）
        var body_buf = std.ArrayList(u8).empty;
        defer body_buf.deinit(a);
        if (resp.chunked) {
            try readChunked(a, &resp.reader, &body_buf);
        } else if (resp.content_length) |cl| {
            const old_len = body_buf.items.len;
            try body_buf.resize(a, old_len + cl);
            try resp.reader.readExact(body_buf.items[old_len..]);
        } else {
            var tmp: [4096]u8 = undefined;
            while (true) {
                const n = try resp.reader.readRaw(&tmp);
                if (n == 0) break;
                try body_buf.appendSlice(a, tmp[0..n]);
            }
        }
        return parseSseContent(a, body_buf.items);
    }

    /// 发一次 HTTP 请求（Connection: close，连接用完即弃），返回响应头 + 行缓冲 reader。
    fn doRequest(
        self: *const Client,
        a: std.mem.Allocator,
        method: []const u8,
        path: []const u8,
        body: ?[]const u8,
    ) !Response {
        const addr = net.IpAddress.parse(self.host, self.port) catch return error.BadAddress;
        // connect 不带超时：Threaded IO 后端未实现带超时的 netConnectIpPosix（panic）。
        // 目标为本地/回环地址，listen 端口即时成功、关闭端口即时 ECONNREFUSED；
        // 响应读仍由 HttpReader 的 read_timeout 限时兜底。
        var stream = try addr.connect(self.io, .{ .mode = .stream });
        errdefer stream.close(self.io);

        var wbuf: [1024]u8 = undefined;
        var fw = net.Stream.Writer.init(stream, self.io, &wbuf);
        const wout = &fw.interface;
        var hbuf: [512]u8 = undefined;
        const start = std.fmt.bufPrint(&hbuf, "{s} {s} HTTP/1.1\r\nHost: {s}:{d}\r\nConnection: close\r\n", .{ method, path, self.host, self.port }) catch return error.Unexpected;
        try wout.writeAll(start);
        if (body) |b| {
            const ct = std.fmt.bufPrint(&hbuf, "Content-Type: application/json\r\nContent-Length: {d}\r\n", .{b.len}) catch return error.Unexpected;
            try wout.writeAll(ct);
        }
        try wout.writeAll("\r\n");
        if (body) |b| try wout.writeAll(b);
        try wout.flush();

        const rbuf = try a.alloc(u8, 16 * 1024);
        var reader: HttpReader = .{
            .stream = stream,
            .io = self.io,
            .buf = rbuf,
            .owned_buf = rbuf,
            .timeout = self.read_timeout,
            .interrupt = self.interrupt,
        };
        errdefer reader.deinit(a);
        const status_line = (try reader.nextLine(a)) orelse return error.Unexpected;
        const sl = std.mem.trim(u8, status_line, "\r"); // 行尾 CR 剥掉（行内只到 \n）
        if (!std.mem.startsWith(u8, sl, "HTTP/1.")) return error.BadResponse;
        const sp = std.mem.indexOfScalar(u8, sl, ' ') orelse return error.BadResponse;
        // 状态码 = 首空格后首个 token（"200"）；原因短语（"OK"）可含空格须排除。
        const rest = std.mem.trim(u8, sl[sp + 1 ..], " \t");
        const sp2 = std.mem.indexOfAny(u8, rest, " \t") orelse rest.len;
        const status = std.fmt.parseInt(u16, rest[0..sp2], 10) catch return error.BadResponse;

        var head: ResponseHead = .{ .status = status };
        while (try reader.nextLine(a)) |line| {
            const l = std.mem.trim(u8, line, "\r");
            if (l.len == 0) break;
            if (std.ascii.startsWithIgnoreCase(l, "content-length:")) {
                const v = std.mem.trim(u8, l["content-length:".len..], " \t\r");
                head.content_length = std.fmt.parseInt(usize, v, 10) catch return error.BadResponse;
            } else if (std.ascii.startsWithIgnoreCase(l, "transfer-encoding:")) {
                if (std.ascii.indexOfIgnoreCase(l, "chunked") != null) head.chunked = true;
            }
        }
        return .{ .status = status, .content_length = head.content_length, .chunked = head.chunked, .reader = reader };
    }
};

const ResponseHead = struct {
    status: u16,
    content_length: ?usize = null,
    chunked: bool = false,
};

const Response = struct {
    status: u16,
    content_length: ?usize,
    chunked: bool,
    reader: HttpReader,
};

/// 组装 chat 请求体：{"model":...,"stream":true,"messages":[{"role":...,"content":...},...]}
fn buildChatBody(a: std.mem.Allocator, model: []const u8, messages: []const Message) ![]const u8 {
    const Body = struct {
        model: []const u8,
        stream: bool,
        messages: []const Message,
    };
    return std.json.Stringify.valueAlloc(a, Body{ .model = model, .stream = true, .messages = messages }, SO);
}

/// 解码 chunked transfer-encoding body，追加到 out。
fn readChunked(a: std.mem.Allocator, reader: *HttpReader, out: *std.ArrayList(u8)) !void {
    var tmp: [16 * 1024]u8 = undefined;
    while (true) {
        const size_line = (try reader.nextLine(a)) orelse return error.Unexpected;
        const s = std.mem.trim(u8, size_line, " \t\r");
        const semicolon = std.mem.indexOfScalar(u8, s, ';') orelse s.len;
        const sz = std.fmt.parseInt(usize, std.mem.trim(u8, s[0..semicolon], " \t"), 16) catch return error.BadResponse;
        if (sz == 0) break;
        var got: usize = 0;
        while (got < sz) {
            const chunk = @min(tmp.len, sz - got);
            const n = try reader.readRaw(tmp[0..chunk]);
            if (n == 0) return error.Unexpected;
            try out.appendSlice(a, tmp[0..n]);
            got += n;
        }
        _ = (try reader.nextLine(a)) orelse return error.Unexpected; // 块尾 CRLF
    }
    while (try reader.nextLine(a)) |line| { // 0 块后的 trailer，读到空行
        if (std.mem.trim(u8, line, "\r").len == 0) break;
    }
}

/// 解析 SSE 帧：逐 data: 行，累积 choices[0].delta.content → 完整回复文本。
fn parseSseContent(a: std.mem.Allocator, sse: []const u8) ![]const u8 {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    var out = std.ArrayList(u8).empty;
    defer out.deinit(a);
    var lines = std.mem.splitScalar(u8, sse, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, "\r");
        if (line.len == 0) continue;
        if (!std.mem.startsWith(u8, line, "data:")) continue;
        const payload = std.mem.trim(u8, line["data:".len..], " ");
        if (std.mem.eql(u8, payload, "[DONE]")) break;
        const frame = std.json.parseFromSliceLeaky(std.json.Value, aa, payload, .{}) catch continue;
        if (frame != .object) continue;
        const choices = frame.object.get("choices") orelse continue;
        if (choices != .array or choices.array.items.len == 0) continue;
        const delta = choices.array.items[0].object.get("delta") orelse continue;
        const content = delta.object.get("content") orelse continue;
        if (content != .string) continue;
        try out.appendSlice(a, content.string);
    }
    return out.toOwnedSlice(a);
}

/// 解析 LLM 决策 JSON 文本 → LlmDecision（thinking + agent_loop.Action）。
/// 动作格式：{"type":"finish"} | {"type":"abort"} | {"type":"run_shell","cmd":...}
///          | {"type":"run_tool","name":...,"args_json":...}
/// 任何结构不符 → error.InvalidDecision（调用方回落参考决策）。
pub fn parseDecision(a: std.mem.Allocator, content: []const u8) !LlmDecision {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const v = std.json.parseFromSliceLeaky(std.json.Value, aa, content, .{}) catch return error.InvalidDecision;
    if (v != .object) return error.InvalidDecision;
    const obj = v.object;
    const thinking = obj.get("thinking") orelse return error.InvalidDecision;
    if (thinking != .string) return error.InvalidDecision;
    const action_v = obj.get("action") orelse return error.InvalidDecision;
    if (action_v != .object) return error.InvalidDecision;
    const action_obj = action_v.object;
    const type_v = action_obj.get("type") orelse return error.InvalidDecision;
    if (type_v != .string) return error.InvalidDecision;
    const t = type_v.string;
    const action: agent_loop.Action = if (std.mem.eql(u8, t, "finish"))
        .finish
    else if (std.mem.eql(u8, t, "abort"))
        .abort
    else if (std.mem.eql(u8, t, "run_shell")) blk: {
        const cmd = action_obj.get("cmd") orelse return error.InvalidDecision;
        if (cmd != .string) return error.InvalidDecision;
        break :blk .{ .run_shell = try a.dupe(u8, cmd.string) };
    } else if (std.mem.eql(u8, t, "run_tool")) blk: {
        const name = action_obj.get("name") orelse return error.InvalidDecision;
        if (name != .string) return error.InvalidDecision;
        const args = action_obj.get("args_json") orelse return error.InvalidDecision;
        const args_json = if (args == .string) args.string else "{}";
        break :blk .{ .run_tool = .{ .name = try a.dupe(u8, name.string), .args_json = try a.dupe(u8, args_json) } };
    } else return error.InvalidDecision;
    return .{ .thinking = try a.dupe(u8, thinking.string), .action = action };
}

// ============================================================
// 测试（mock 服务端 = mock_houtou.zig 的进程内 Server，真协议形态）
// ============================================================

const testing = std.testing;
const mock = @import("mock_houtou.zig");

fn msTimeout(ms: i64) Io.Timeout {
    return .{ .duration = .{ .raw = Io.Duration.fromMilliseconds(ms), .clock = .awake } };
}

fn testClient(a: std.mem.Allocator, base_url: []const u8, read_ms: i64) !Client {
    return Client.init(testing.io, a, base_url, msTimeout(read_ms));
}

test "init：base_url 解析（默认端口 / /v1 剥离 / 非法 scheme）" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const c1 = try testClient(a, "http://127.0.0.1:8080/v1", 1000);
    try testing.expectEqualStrings("127.0.0.1", c1.host);
    try testing.expectEqual(@as(u16, 8080), c1.port);

    const c2 = try testClient(a, "http://127.0.0.1:9000", 1000);
    try testing.expectEqualStrings("127.0.0.1", c2.host);
    try testing.expectEqual(@as(u16, 9000), c2.port);

    try testing.expectError(error.UnsupportedScheme, testClient(a, "https://x", 1000));
}

test "health：200 → true；500 → false（mock 真 HTTP 往返）" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const ok_server = try mock.Server.start(testing.io, a, .{});
    defer ok_server.stop();
    const url1 = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{ok_server.port});
    var c1 = try testClient(a, url1, 2000);
    try testing.expect(try c1.health(a));

    const bad_server = try mock.Server.start(testing.io, a, .{ .health_status = 503 });
    defer bad_server.stop();
    const url2 = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{bad_server.port});
    var c2 = try testClient(a, url2, 2000);
    try testing.expect(!try c2.health(a));
}

test "chat：SSE 累积 content + parseDecision 全链路（mock 镜像参考决策）" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const server = try mock.Server.start(testing.io, a, .{});
    defer server.stop();
    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{server.port});
    var client = try testClient(a, url, 3000);

    // 用户消息 = 决策状态（plan 一步 shell + last_code=0）
    const state = "{\"plan\":[{\"shell\":\"echo hi\"}],\"step_idx\":0,\"last_code\":0,\"task\":\"houtou-test\"}";
    const content = try client.chat(a, "qwen3-4b-instruct", &.{
        .{ .role = "system", .content = "决策协议" },
        .{ .role = "user", .content = state },
    });
    // 模型名透传：mock 在 thinking 里回显请求体的 model 字段
    try testing.expect(std.mem.indexOf(u8, content, "qwen3-4b-instruct") != null);

    const d = try parseDecision(a, content);
    try testing.expectEqualStrings("LLM 决策：执行步骤 1/1：echo hi（qwen3-4b-instruct）", d.thinking);
    try testing.expect(d.action == .run_shell);
    try testing.expectEqualStrings("echo hi", d.action.run_shell);
}

test "parseDecision：全部动作类型 + 非法输入" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const d1 = try parseDecision(a, "{\"thinking\":\"t1\",\"action\":{\"type\":\"finish\"}}");
    try testing.expect(d1.action == .finish);
    try testing.expectEqualStrings("t1", d1.thinking);

    const d2 = try parseDecision(a, "{\"thinking\":\"t2\",\"action\":{\"type\":\"abort\"}}");
    try testing.expect(d2.action == .abort);

    const d3 = try parseDecision(a, "{\"thinking\":\"t3\",\"action\":{\"type\":\"run_shell\",\"cmd\":\"ls -la\"}}");
    try testing.expect(d3.action == .run_shell);
    try testing.expectEqualStrings("ls -la", d3.action.run_shell);

    const d4 = try parseDecision(a, "{\"thinking\":\"t4\",\"action\":{\"type\":\"run_tool\",\"name\":\"read_file\",\"args_json\":\"{\\\"path\\\":\\\"/tmp/x\\\"}\"}}");
    try testing.expect(d4.action == .run_tool);
    try testing.expectEqualStrings("read_file", d4.action.run_tool.name);
    try testing.expectEqualStrings("{\"path\":\"/tmp/x\"}", d4.action.run_tool.args_json);

    // 非法：非 JSON / 缺字段 / 未知动作类型
    try testing.expectError(error.InvalidDecision, parseDecision(a, "not json"));
    try testing.expectError(error.InvalidDecision, parseDecision(a, "{\"thinking\":1,\"action\":{\"type\":\"finish\"}}"));
    try testing.expectError(error.InvalidDecision, parseDecision(a, "{\"thinking\":\"x\"}"));
    try testing.expectError(error.InvalidDecision, parseDecision(a, "{\"thinking\":\"x\",\"action\":{\"type\":\"fly\"}}"));
    try testing.expectError(error.InvalidDecision, parseDecision(a, "{\"thinking\":\"x\",\"action\":{\"type\":\"run_shell\"}}"));
}

test "timeout：脑无响应 → error.Timeout（限时读生效）" {

    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const server = try mock.Server.start(testing.io, a, .{ .silent = true });
    defer server.stop();
    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{server.port});
    var client = try testClient(a, url, 150);
    try testing.expectError(error.Timeout, client.health(a));
}
