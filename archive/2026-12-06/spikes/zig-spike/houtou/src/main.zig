//! wukong houtou spike — houtou客户端端到端验证
//!
//! 三个模式（对应 产品方向 §6.7 判据 b / 工作计划 阶段 0.5）：
//!
//!   houtou-spike            # selftest：进程内 mock OpenAI SSE 服务端
//!                         #   + std.http.Client 流式消费，逐 token 打印
//!   houtou-spike acp-server # ACP server 角色：stdin/stdout JSONL，复用
//!                         #   jsonrpc.zig 核心响应 initialize/session/*
//!   houtou-spike mcp-demo   # MCP client 角色：同一 jsonrpc.zig 核心 +
//!                         #   std.http.Client 向 mock MCP server 发
//!                         #   initialize / tools/list 并配对响应
//!
//! 环境：本机无 llama-server，SSE 服务端为内置 mock（真协议形态：
//! OpenAI /v1/chat/completions stream=true 的 SSE 帧）。换真实 llama-server
//! 只需换 URL。

const std = @import("std");
const jsonrpc = @import("jsonrpc.zig");

/// 唤醒阻塞在 accept 的 mock 线程。仅 close() 不保证唤醒——Linux 上
/// close 与并发阻塞的 accept 是竞态（ReleaseSmall 下实测挂死在进程退出，
/// Debug 偶然退出属侥幸）；std AcceptError 文档点名 shutdown 是 accept 的
/// 并发取消机制。listen socket 未连接 → ENOTCONN 映射 SocketUnconnected，
/// 忽略即可。
fn wakeAccept(server: *std.Io.net.Server, io: std.Io) void {
    const s: std.Io.net.Stream = .{ .socket = server.socket };
    s.shutdown(io, .both) catch {};
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const alloc = std.heap.smp_allocator;

    var args_it = try std.process.Args.Iterator.initAllocator(init.minimal.args, alloc);
    defer args_it.deinit();
    _ = args_it.next(); // argv[0]
    const mode = args_it.next() orelse "selftest";

    if (std.mem.eql(u8, mode, "acp-server")) {
        return runAcpServer(io, alloc);
    } else if (std.mem.eql(u8, mode, "mcp-demo")) {
        return runMcpDemo(io, alloc);
    } else if (std.mem.eql(u8, mode, "selftest")) {
        return runSelftest(io, alloc);
    } else {
        std.debug.print("unknown mode: {s}\n", .{mode});
        return error.UnknownMode;
    }
}

// ─────────────────────────────────────────────────────────────────
// 模式 1：selftest —— mock OpenAI SSE 服务端 + 流式客户端（端到端）
// ─────────────────────────────────────────────────────────────────

const sse_reply_tokens = [_][]const u8{
    "本地", "脑", "spike", " ", "SSE", " ", "流式", "通", "。", "\n",
    "每个", "token", "一帧", "，", "client", " ", "逐行", "消费", "。", "\n",
    "协议", "形态", "与", "llama-server", " ", "一致", "。", "\n",
};

fn runSelftest(io: std.Io, alloc: std.mem.Allocator) !void {
    // 起内置 mock OpenAI SSE 服务端（线程）。
    // 端口 0 = 内核分配临时端口：杜绝固定端口 + SO_REUSEPORT 与残留进程
    // 串线的环境噪声（spike 调试中踩过的坑：孤儿进程偷走客户端连接）。
    const addr = std.Io.net.IpAddress.parse("127.0.0.1", 0) catch unreachable;
    var server = try addr.listen(io, .{});
    const port = server.socket.address.getPort();
    var mock_done = std.atomic.Value(bool).init(false);
    var mock_future = try std.Io.concurrent(io, mockOpenAiServer, .{ io, &server, &mock_done });
    // 清理顺序：shutdown 唤醒 accept → 关 listen socket → await 线程退出
    errdefer {
        wakeAccept(&server, io);
        server.deinit(io);
        _ = mock_future.await(io);
    }

    std.debug.print("[selftest] mock llama-server listening on 127.0.0.1:{d}\n", .{port});

    // 客户端：std.http.Client → POST /v1/chat/completions (stream=true)
    var client: std.http.Client = .{ .allocator = alloc, .io = io };
    defer client.deinit();

    const uri_text = try std.fmt.allocPrint(alloc, "http://127.0.0.1:{d}/v1/chat/completions", .{port});
    defer alloc.free(uri_text);
    const uri = try std.Uri.parse(uri_text);

    const body =
        \\{"model":"qwen3-4b-instruct","stream":true,"messages":[{"role":"user","content":"自我介绍"}]}
    ;

    var req = try client.request(.POST, uri, .{
        .extra_headers = &.{
            .{ .name = "content-type", .value = "application/json" },
        },
    });
    defer req.deinit();
    try req.sendBodyComplete(@constCast(body));

    var redirect_buffer: [8 * 1024]u8 = undefined;
    var resp = try req.receiveHead(&redirect_buffer);
    std.debug.print("[selftest] HTTP {d} content-type={s}\n", .{
        @intFromEnum(resp.head.status),
        resp.head.content_type orelse "(none)",
    });

    // SSE 增量消费：一行一行读，token 到手即打印（不缓冲整包）
    var transfer_buffer: [64 * 1024]u8 = undefined;
    const reader = resp.reader(&transfer_buffer);

    var token_count: usize = 0;
    var stdout_w = std.Io.File.stdout().writer(io, &stdout_buffer);
    const out = &stdout_w.interface;
    defer out.flush() catch {};

    std.debug.print("[selftest] stream: ", .{});
    // 注意：0.16 的 takeDelimiterExclusive 不消费分隔符（连续调用返回空行，
    // 其单测甚至明确断言该行为），行循环用它必然 livelock —— 用 takeDelimiter。
    while (true) {
        const line = (reader.takeDelimiter('\n') catch break) orelse break;
        if (line.len == 0) continue; // SSE 事件分隔空行
        if (!std.mem.startsWith(u8, line, "data: ")) continue;
        const payload = line["data: ".len..];
        if (std.mem.eql(u8, payload, "[DONE]")) break;

        // data 帧：{"choices":[{"delta":{"content":"…"}}}
        // 注意：SSE 数据帧是普通 JSON，不是 JSON-RPC —— 与 JSON-RPC 核心的
        // 分工正好对应：houtou 链路（SSE 流）与协议链路（ACP/MCP）各司其职。
        var arena = std.heap.ArenaAllocator.init(alloc);
        defer arena.deinit();
        const frame = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), payload, .{}) catch {
            std.debug.print("\n[selftest] bad frame: {s}\n", .{payload});
            continue;
        };
        if (frame != .object) continue;
        const choices = frame.object.get("choices") orelse continue;
        const delta = choices.array.items[0].object.get("delta") orelse continue;
        const content = delta.object.get("content") orelse continue;
        if (content != .string) continue;

        token_count += 1;
        out.writeAll(content.string) catch {};
        out.flush() catch {};
    }
    std.debug.print("\n[selftest] done: {d} tokens streamed incrementally\n", .{token_count});
    if (token_count != sse_reply_tokens.len) return error.TokenCountMismatch;

    mock_done.store(true, .release);
    wakeAccept(&server, io);
    server.deinit(io);
    _ = mock_future.await(io);
    std.debug.print("[selftest] PASS\n", .{});
}

/// 内置 mock OpenAI 兼容服务端：accept 一个连接，读请求头，回 SSE 流。
fn mockOpenAiServer(io: std.Io, server: *std.Io.net.Server, done: *std.atomic.Value(bool)) void {
    mockOpenAiServerInner(io, server, done) catch |err| {
        std.debug.print("[mock] server error: {s}\n", .{@errorName(err)});
    };
}

fn mockOpenAiServerInner(io: std.Io, server: *std.Io.net.Server, done: *std.atomic.Value(bool)) !void {
    _ = done;
    var stream = try server.accept(io);
    defer stream.close(io);

    var read_buf: [16 * 1024]u8 = undefined;
    var sr = stream.reader(io, &read_buf);
    const rin = &sr.interface;

    // 读请求头（行式），记下 Content-Length，然后消费 body
    var content_length: usize = 0;
    while (true) {
        const raw = (rin.takeDelimiter('\n') catch break) orelse break;
        const line = std.mem.trimEnd(u8, raw, "\r");
        if (line.len == 0) break; // 头部结束空行
        if (std.ascii.startsWithIgnoreCase(line, "content-length:")) {
            const v = std.mem.trim(u8, line["content-length:".len..], " ");
            content_length = std.fmt.parseInt(usize, v, 10) catch 0;
        }
    }
    if (content_length > 0) {
        _ = rin.take(content_length) catch {};
    }

    var write_buf: [16 * 1024]u8 = undefined;
    var sw = stream.writer(io, &write_buf);
    const wout = &sw.interface;

    // 真实 llama-server 的 SSE 形态：Transfer-Encoding: chunked（无法预知
    // 长度），每个 SSE 帧一个 HTTP chunk，逐帧 flush + 节奏化发送。
    const pa = std.heap.page_allocator;
    var head_buf: [256]u8 = undefined;
    const head = try std.fmt.bufPrint(&head_buf, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n", .{});
    try wout.writeAll(head);
    try wout.flush();

    var frame_buf: [512]u8 = undefined;
    var sent: usize = 0;
    var i: usize = 0;
    for (sse_reply_tokens) |tok| {
        const content_json = try std.json.Stringify.valueAlloc(pa, tok, .{});
        const frame = try std.fmt.bufPrint(&frame_buf, "data: {{\"choices\":[{{\"delta\":{{\"content\":{s}}}}}]}}\n\n", .{content_json});
        // chunked 帧：大小(hex CRLF) + 数据 + CRLF
        var chunk_buf: [560]u8 = undefined;
        const chunk = try std.fmt.bufPrint(&chunk_buf, "{x}\r\n{s}\r\n", .{ frame.len, frame });
        try wout.writeAll(chunk);
        try wout.flush();
        sent += frame.len;
        std.debug.print("[mock] +{d}B (total {d})\n", .{ frame.len, sent });
        // 25ms 间隔：证明客户端逐帧增量消费而非整包缓冲
        i += 1;
        const delay: i64 = @intCast(20 + (i *% 13) % 20);
        std.Io.sleep(io, .fromMilliseconds(delay), .awake) catch {};
    }
    // 结束 chunk + 尾部（"data: [DONE]\n\n" = 14 = 0xe 字节）
    try wout.writeAll("e\r\ndata: [DONE]\n\n\r\n");
    try wout.writeAll("0\r\n\r\n");
    try wout.flush();
}


// ─────────────────────────────────────────────────────────────────
// 模式 2：ACP server —— stdin/stdout JSONL，复用 jsonrpc 核心
// ─────────────────────────────────────────────────────────────────

fn runAcpServer(io: std.Io, alloc: std.mem.Allocator) !void {
    var stdin_buf: [64 * 1024]u8 = undefined;
    var stdout_buf: [64 * 1024]u8 = undefined;
    var sr = std.Io.File.stdin().reader(io, &stdin_buf);
    var sw = std.Io.File.stdout().writer(io, &stdout_buf);
    const rin = &sr.interface;
    const wout = &sw.interface;

    var pending: jsonrpc.Pending = .{};
    defer pending.deinit(alloc);

    while (true) {
        // JSONL：一行一条消息（takeDelimiter 消费分隔符；Exclusive 版不消费）
        const line = (rin.takeDelimiter('\n') catch break) orelse break;
        if (line.len == 0) continue;

        var arena = std.heap.ArenaAllocator.init(alloc);
        defer arena.deinit();
        const a = arena.allocator();

        const msg = jsonrpc.parse(a, line) catch {
            const err_bytes = try jsonrpc.encodeErrorResponse(a, .null, .{
                .code = jsonrpc.parse_error_code,
                .message = "Parse error",
            });
            try wout.writeAll(err_bytes);
            try wout.writeAll("\n");
            try wout.flush();
            continue;
        };

        switch (msg) {
            .request => |req| try handleAcpRequest(io, a, wout, &pending, req),
            .notification => |note| {
                // ACP client → agent 的通知：日志到 stderr，stdout 保持纯协议
                std.debug.print("[acp] notification: {s}\n", .{note.method});
            },
            .response => |resp| {
                // server 角色一般不收 response；配对演示留给 mcp-demo
                std.debug.print("[acp] stray response id={any}\n", .{resp.id});
            },
        }
    }
}

fn handleAcpRequest(
    io: std.Io,
    a: std.mem.Allocator,
    wout: *std.Io.Writer,
    pending: *jsonrpc.Pending,
    req: jsonrpc.Message.Request,
) !void {
    if (std.mem.eql(u8, req.method, "initialize")) {
        // ACP initialize：声明 agent 能力
        const body = try std.fmt.allocPrint(a,
            \\{{"jsonrpc":"2.0","id":{s},"result":{{"protocolVersion":1,"agentCapabilities":{{"promptCompletionStyle":"json"}},"authMethods":[]}}}}
        , .{try idJsonText(a, req.id)});
        try wout.writeAll(body);
        try wout.writeAll("\n");
        try wout.flush();
        return;
    }

    if (std.mem.eql(u8, req.method, "session/new")) {
        const body = try std.fmt.allocPrint(a,
            \\{{"jsonrpc":"2.0","id":{s},"result":{{"sessionId":"spike-1"}}}}
        , .{try idJsonText(a, req.id)});
        try wout.writeAll(body);
        try wout.writeAll("\n");
        try wout.flush();
        return;
    }

    if (std.mem.eql(u8, req.method, "session/prompt")) {
        // 流式回答：先回多条 session/update 通知（增量 token），
        // 再回最终 result —— 这就是 ACP 的 SSE/流式形态（JSONL 版）
        for (sse_reply_tokens) |tok| {
            const content_json = try std.json.Stringify.valueAlloc(a, tok, .{});
            const upd = try std.fmt.allocPrint(a,
                \\{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"spike-1","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":{s}}}}}}}}}
            , .{content_json});
            try wout.writeAll(upd);
            try wout.writeAll("\n");
            try wout.flush();
            const delay: i64 = 5;
            std.Io.sleep(io, .fromMilliseconds(delay), .awake) catch {};
        }
        const body = try std.fmt.allocPrint(a,
            \\{{"jsonrpc":"2.0","id":{s},"result":{{"stopReason":"end_turn"}}}}
        , .{try idJsonText(a, req.id)});
        try wout.writeAll(body);
        try wout.writeAll("\n");
        try wout.flush();
        return;
    }

    // 未实现方法 → 标准 method_not_found
    const id_txt = try idJsonText(a, req.id);
    _ = pending; // server 角色不需要挂起表；保留参数以示与 mcp-demo 同源
    const body = try std.fmt.allocPrint(a,
        \\{{"jsonrpc":"2.0","id":{s},"error":{{"code":-32601,"message":"method not found: {s}"}}}}
    , .{ id_txt, req.method });
    try wout.writeAll(body);
    try wout.writeAll("\n");
    try wout.flush();
}

fn idJsonText(a: std.mem.Allocator, id: jsonrpc.Id) ![]const u8 {
    return switch (id) {
        .string => |s| std.json.Stringify.valueAlloc(a, s, .{}),
        .number => |n| std.fmt.allocPrint(a, "{d}", .{n}),
        .null => a.dupe(u8, "null"),
    };
}

// ─────────────────────────────────────────────────────────────────
// 模式 3：MCP client —— mock MCP HTTP server + 同一 jsonrpc 核心配对
// ─────────────────────────────────────────────────────────────────

fn runMcpDemo(io: std.Io, alloc: std.mem.Allocator) !void {
    const addr = std.Io.net.IpAddress.parse("127.0.0.1", 0) catch unreachable;
    var server = try addr.listen(io, .{});
    const port = server.socket.address.getPort();
    var mock_done = std.atomic.Value(bool).init(false);
    var mock_future = try std.Io.concurrent(io, mockMcpServer, .{ io, &server, &mock_done });
    // 同 selftest：shutdown 唤醒 accept → 关 listen socket → await 线程退出
    errdefer {
        wakeAccept(&server, io);
        server.deinit(io);
        _ = mock_future.await(io);
    }

    std.debug.print("[mcp] mock MCP server listening on 127.0.0.1:{d}\n", .{port});

    var client: std.http.Client = .{ .allocator = alloc, .io = io };
    defer client.deinit();
    const uri_text = try std.fmt.allocPrint(alloc, "http://127.0.0.1:{d}/mcp", .{port});
    defer alloc.free(uri_text);
    const uri = try std.Uri.parse(uri_text);

    // MCP client 流程：initialize → 配对 → tools/list → 配对 → 打印
    var pending: jsonrpc.Pending = .{};
    defer pending.deinit(alloc);

    // 1. initialize
    {
        const id = try pending.register(alloc, "initialize");
        const body = try std.fmt.allocPrint(alloc,
            \\{{"jsonrpc":"2.0","id":{d},"method":"initialize","params":{{"protocolVersion":"2025-06-18","capabilities":{{}},"clientInfo":{{"name":"haomao","version":"0.0.1"}}}}}}
        , .{id});
        defer alloc.free(body);
        const resp_bytes = try httpRoundTrip(alloc, &client, uri, body);
        defer alloc.free(resp_bytes);

        var arena = std.heap.ArenaAllocator.init(alloc);
        defer arena.deinit();
        const msg = try jsonrpc.parse(arena.allocator(), resp_bytes);
        const paired = pending.take(id) orelse return error.PairingFailed;
        if (!std.mem.eql(u8, paired, "initialize")) return error.PairingMismatch;
        const server_name = msg.response.result.object.get("serverInfo").?.object.get("name").?.string;
        std.debug.print("[mcp] initialize ok: serverInfo.name={s}\n", .{server_name});
    }

    // 2. tools/list
    {
        const id = try pending.register(alloc, "tools/list");
        const body = try std.fmt.allocPrint(alloc,
            \\{{"jsonrpc":"2.0","id":{d},"method":"tools/list"}}
        , .{id});
        defer alloc.free(body);
        const resp_bytes = try httpRoundTrip(alloc, &client, uri, body);
        defer alloc.free(resp_bytes);

        var arena = std.heap.ArenaAllocator.init(alloc);
        defer arena.deinit();
        const msg = try jsonrpc.parse(arena.allocator(), resp_bytes);
        const paired = pending.take(id) orelse return error.PairingFailed;
        if (!std.mem.eql(u8, paired, "tools/list")) return error.PairingMismatch;
        const tools = msg.response.result.object.get("tools").?;
        std.debug.print("[mcp] tools/list ok: {d} tools\n", .{tools.array.items.len});
        for (tools.array.items) |t| {
            std.debug.print("[mcp]   - {s}: {s}\n", .{
                t.object.get("name").?.string,
                t.object.get("description").?.string,
            });
        }
    }

    mock_done.store(true, .release);
    wakeAccept(&server, io);
    server.deinit(io);
    _ = mock_future.await(io);
    std.debug.print("[mcp] PASS\n", .{});
}

fn httpRoundTrip(
    alloc: std.mem.Allocator,
    client: *std.http.Client,
    uri: std.Uri,
    body: []const u8,
) ![]u8 {
    var req = try client.request(.POST, uri, .{
        .extra_headers = &.{
            .{ .name = "content-type", .value = "application/json" },
        },
    });
    defer req.deinit();
    try req.sendBodyComplete(@constCast(body));

    var redirect_buffer: [8 * 1024]u8 = undefined;
    var resp = try req.receiveHead(&redirect_buffer);
    if (@intFromEnum(resp.head.status) != 200) return error.HttpStatusNotOk;

    var transfer_buffer: [64 * 1024]u8 = undefined;
    const reader = resp.reader(&transfer_buffer);
    return reader.allocRemaining(alloc, .unlimited) catch |err| switch (err) {
        error.ReadFailed => error.ReadFailed,
        else => |e| e,
    };
}

/// 内置 mock MCP server：Streamable HTTP 形态 —— POST /mcp，
/// 响应体是单条 JSON-RPC response。
fn mockMcpServer(io: std.Io, server: *std.Io.net.Server, done: *std.atomic.Value(bool)) void {
    mockMcpServerInner(io, server, done) catch |err| {
        std.debug.print("[mcp-mock] error: {s}\n", .{@errorName(err)});
    };
}

fn mockMcpServerInner(io: std.Io, server: *std.Io.net.Server, done: *std.atomic.Value(bool)) !void {
    while (!done.load(.acquire)) {
        var stream = server.accept(io) catch return;
        defer stream.close(io);

        var read_buf: [64 * 1024]u8 = undefined;
        var sr = stream.reader(io, &read_buf);
        const rin = &sr.interface;

        // 读到请求头结束，顺带记录 Content-Length（take(n) 要求恰好 n 字节，
        // 不能拿固定大数读短 body —— 连接不关它会一直等）
        var content_length: usize = 0;
        while (true) {
            const raw = (rin.takeDelimiter('\n') catch break) orelse break;
            const line = std.mem.trimEnd(u8, raw, "\r");
            if (std.ascii.startsWithIgnoreCase(line, "content-length:")) {
                const v = std.mem.trim(u8, line["content-length:".len..], " \t");
                content_length = std.fmt.parseInt(usize, v, 10) catch 0;
            }
            if (line.len == 0) break; // 头部结束空行
        }
        // body（Content-Length 小，一次 take）
        const body = if (content_length > 0) rin.take(content_length) catch "" else "";

        var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer arena.deinit();
        const a = arena.allocator();

        const msg = jsonrpc.parse(a, body) catch continue;
        if (msg != .request) continue;
        const req = msg.request;

        const resp_body: []const u8 = if (std.mem.eql(u8, req.method, "initialize"))
            try std.fmt.allocPrint(a,
                \\{{"jsonrpc":"2.0","id":{s},"result":{{"protocolVersion":"2025-06-18","capabilities":{{"tools":{{}}}},"serverInfo":{{"name":"wukong-mock-mcp","version":"0.0.1"}}}}}}
            , .{try idJsonText(a, req.id)})
        else if (std.mem.eql(u8, req.method, "tools/list"))
            try std.fmt.allocPrint(a,
                \\{{"jsonrpc":"2.0","id":{s},"result":{{"tools":[{{"name":"read_file","description":"读取文件"}},{{"name":"write_file","description":"写入文件"}}]}}}}
            , .{try idJsonText(a, req.id)})
        else
            try std.fmt.allocPrint(a,
                \\{{"jsonrpc":"2.0","id":{s},"error":{{"code":-32601,"message":"method not found"}}}}
            , .{try idJsonText(a, req.id)});

        var write_buf: [64 * 1024]u8 = undefined;
        var sw = stream.writer(io, &write_buf);
        const wout = &sw.interface;
        var head_buf: [256]u8 = undefined;
        const head = try std.fmt.bufPrint(&head_buf, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{resp_body.len});
        try wout.writeAll(head);
        try wout.writeAll(resp_body);
        try wout.flush();
    }
}

var stdout_buffer: [64 * 1024]u8 = undefined;
