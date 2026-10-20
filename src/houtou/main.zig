// 猴头（houtou）—— wukong 本地推理引擎（自研，不依赖 llama.cpp）。
//
// 工程形态（架构设计 §14.2/§14.3/§14.6）：src/houtou/ 独立子项目，与 src/wukong 并列，
// 编译成 <OS>_<架构>_<后端> 变体。本文件是 CPU 变体（x86_64-linux-cpu）的
// **桩实现**：假定真引擎已在此文件就位、到时替换；现在只复刻与 daemon 的
// 接口契约（自研猴头后端的 argv 形态 + OpenAI 兼容 SSE 面），
// 让 wukong「判断→符号链接→daemon 启动→握手→eval」整条链路可本地跑通。
//
// 接口契约（与 daemon.zig spawnHoutou 真实后端分支、houtou.zig 客户端一致）：
//   argv:   --host <h> --port <p> -m <model> -c <n_ctx>
//   health: GET  /health                    -> 200 {"status":"ok"}
//   chat:   POST /v1/chat/completions       -> text/event-stream
//           逐帧 data: {"choices":[{"delta":{"content":<内容串>}}]}，
//           末帧 data: [DONE]，chunked 编码。
//
// 决策协议（与 houtou.zig / mock_houtou.zig 一致）：
//   LLM content = JSON {"thinking":"...","action":{"type":"finish"|...}}
//   桩返回恒定的 finish 决策（内容无关，仅证明经真实 HTTP+SSE 往返）。
//
// 自包含零 .so（架构设计 §14.6）：不 import wukong 任何模块、不链接外部 .so。
// 矩阵运算/权重装载占位（真引擎合入时补）。产物 zig-out/bin/houtou。
const std = @import("std");
const Io = std.Io;
const net = Io.net;

pub const ENGINE_VERSION: []const u8 = "0.1.0-stub";

/// 启动选项（测试内嵌 / 进程入口共用）。
pub const Options = struct {
    /// 固定监听端口（默认 0 = 内核分配临时端口）。
    listen_port: ?u16 = null,
    /// 监听地址（默认 127.0.0.1）。
    listen_host: []const u8 = "127.0.0.1",
    /// 透传模型名（回显证明；真引擎合入后装载）。
    model: []const u8 = "",
    /// 上下文长度（透传，桩不使用）。
    n_ctx: u64 = 0,
};

/// 进程内引擎服务端：绑定临时端口，后台线程逐连接处理。
pub const Server = struct {
    io: Io,
    allocator: std.mem.Allocator,
    listen: net.Server,
    /// 实际监听端口（start 后有效）。
    port: u16,
    done: std.atomic.Value(bool) = .init(false),
    /// 已处理 chat 数（断言辅助）。
    chat_count: std.atomic.Value(u64) = .init(0),
    future: Io.Future(void) = undefined,
    model: []const u8,

    pub fn start(io: Io, a: std.mem.Allocator, options: Options) !*Server {
        const self = try a.create(Server);
        errdefer a.destroy(self);
        const addr = try net.IpAddress.parse(options.listen_host, options.listen_port orelse 0);
        self.listen = try addr.listen(io, .{ .reuse_address = true });
        self.port = self.listen.socket.address.getPort();
        self.io = io;
        self.allocator = a;
        self.model = options.model;
        self.future = try Io.concurrent(io, serve, .{ self });
        return self;
    }

    pub fn stop(self: *Server) void {
        self.done.store(true, .seq_cst);
        self.future.cancel(self.io);
        self.listen.deinit(self.io);
        self.future.await(self.io);
        self.allocator.destroy(self);
    }
};

fn serve(self: *Server) void {
    while (!self.done.load(.seq_cst)) {
        const stream = self.listen.accept(self.io) catch |e| switch (e) {
            error.Canceled, error.SocketNotListening => break,
            else => break,
        };
        handleConn(self.io, self.allocator, stream, self.model, &self.chat_count);
        stream.close(self.io);
    }
}

/// 处理单连接：解析请求头 -> 读 body -> 分发（/health、/v1/chat/completions、其余 404）。
fn handleConn(io: Io, a: std.mem.Allocator, stream: net.Stream, model: []const u8, chat_count: *std.atomic.Value(u64)) void {
    var rbuf: [4096]u8 = undefined;
    var rin = net.Stream.Reader.init(stream, io, &rbuf);
    const r = &rin.interface;

    const req_line = (r.takeDelimiter('\n') catch return) orelse return;
    var it = std.mem.splitScalar(u8, std.mem.trim(u8, req_line, "\r"), ' ');
    const method = it.next() orelse return;
    const target = it.next() orelse return;

    var content_length: usize = 0;
    while (true) {
        const line = (r.takeDelimiter('\n') catch return) orelse break;
        const l = std.mem.trim(u8, line, "\r");
        if (l.len == 0) break;
        if (std.ascii.startsWithIgnoreCase(l, "content-length:")) {
            content_length = std.fmt.parseInt(usize, std.mem.trim(u8, l["content-length:".len..], " \t"), 10) catch return;
        }
    }
    const body = if (content_length > 0) r.take(content_length) catch return else "";

    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, target, "/health")) {
        writeJson(io, stream, 200, "OK", "{\"status\":\"ok\"}");
    } else if (std.mem.eql(u8, method, "POST") and std.mem.eql(u8, target, "/v1/chat/completions")) {
        _ = chat_count.fetchAdd(1, .monotonic);
        handleChat(io, a, stream, body, model);
    } else {
        writeJson(io, stream, 404, "Not Found", "{\"error\":\"not found\"}");
    }
}

/// 桩推理：恒定 finish 决策（thinking 回显模型名，证明 -m 透传）。
/// 真引擎合入后，此处按请求 messages 做真推理并 SSE 逐 token 回帧。
fn handleChat(io: Io, a: std.mem.Allocator, stream: net.Stream, body: []const u8, model: []const u8) void {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const aa = arena.allocator();

    // 决策 JSON：{"thinking":"...","action":{"type":"finish"}}。
    const display = if (model.len > 0) model else "stub";
    var thinking_buf: [256]u8 = undefined;
    const thinking = std.fmt.bufPrint(&thinking_buf, "猴头桩推理（{s}）：恒返回 finish", .{display}) catch "stub";
    const decision: DecisionJson = .{
        .thinking = thinking,
        .action = .{ .type = "finish" },
    };
    const decision_json = std.json.Stringify.valueAlloc(aa, decision, .{ .emit_null_optional_fields = false }) catch return;
    writeSse(io, aa, stream, decision_json);
    _ = body;
}

const ActionJson = struct {
    type: []const u8,
};
const DecisionJson = struct {
    thinking: []const u8,
    action: ActionJson,
};

/// SSE 回帧（chunked）：data: {"choices":[{"delta":{"content":<串>}}]}，末帧 [DONE]。
fn writeSse(io: Io, a: std.mem.Allocator, stream: net.Stream, content: []const u8) void {
    var wbuf: [4096]u8 = undefined;
    var fw = net.Stream.Writer.init(stream, io, &wbuf);
    const w = &fw.interface;

    w.writeAll("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n") catch return;

    var aw: std.Io.Writer.Allocating = .init(a);
    defer aw.deinit();
    const fw2 = &aw.writer;
    fw2.writeAll("data: ") catch return;
    fw2.writeAll("{\"choices\":[{\"delta\":{\"content\":") catch return;
    std.json.Stringify.encodeJsonString(content, .{}, fw2) catch return;
    fw2.writeAll("}}]}\n\n") catch return;
    var frame = aw.toArrayList();
    defer frame.deinit(a);

    var size_buf: [16]u8 = undefined;
    const s1 = std.fmt.bufPrint(&size_buf, "{x}\r\n", .{frame.items.len}) catch return;
    w.writeAll(s1) catch return;
    w.writeAll(frame.items) catch return;
    w.writeAll("\r\n") catch return;

    const done = "data: [DONE]\n\n";
    const s2 = std.fmt.bufPrint(&size_buf, "{x}\r\n", .{done.len}) catch return;
    w.writeAll(s2) catch return;
    w.writeAll(done) catch return;
    w.writeAll("\r\n") catch return;

    w.writeAll("0\r\n\r\n") catch return;
    w.flush() catch return;
}

/// 普通 JSON 响应。
fn writeJson(io: Io, stream: net.Stream, status: u16, reason: []const u8, body: []const u8) void {
    var wbuf: [4096]u8 = undefined;
    var fw = net.Stream.Writer.init(stream, io, &wbuf);
    const w = &fw.interface;
    var hbuf: [256]u8 = undefined;
    const head = std.fmt.bufPrint(&hbuf, "HTTP/1.1 {d} {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{ status, reason, body.len }) catch return;
    w.writeAll(head) catch return;
    w.writeAll(body) catch return;
    w.flush() catch return;
}

pub fn main(init: std.process.Init) !void {
    std.process.exit(run(&init));
}

/// 进程入口：自研猴头 argv 面（--host/--port/-m/-c）（daemon 真实后端分支）。
///   --host <h> --port <p> -m <model> -c <n_ctx>
/// 常驻直至 SIGTERM（daemon 退出回收路径击杀）。
pub fn run(root: *const std.process.Init) u8 {
    const io = root.io;
    const gpa = root.gpa;

    const listen_host = parseStrArg(root.minimal.args, "--host") orelse "127.0.0.1";
    const fixed_port: ?u16 = blk: {
        const v = parseU64Arg(root.minimal.args, "--port", 0);
        break :blk if (v == 0) null else @intCast(v);
    };
    const model = parseStrArg(root.minimal.args, "-m") orelse "";
    const n_ctx = parseU64Arg(root.minimal.args, "-c", 0);

    std.debug.print("houtou: engine={s} host={s} port={d} model={s} n_ctx={d}\n", .{ ENGINE_VERSION, listen_host, fixed_port orelse 0, model, n_ctx });

    const server = Server.start(io, gpa, .{ .listen_port = fixed_port, .listen_host = listen_host, .model = model }) catch {
        std.debug.print("houtou: 监听失败\n", .{});
        return 1;
    };
    std.debug.print("houtou: listening on port {d}\n", .{server.port});

    // 常驻：挂起直至被 SIGTERM 击杀（daemon 退出回收路径）。
    while (true) {
        Io.sleep(io, .fromSeconds(3600), .awake) catch {};
    }
}

fn parseStrArg(args: std.process.Args, name: []const u8) ?[]const u8 {
    var it = args.iterate();
    _ = it.next(); // argv[0]
    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, name)) return it.next() orelse "";
    }
    return null;
}

fn parseU64Arg(args: std.process.Args, name: []const u8, default: u64) u64 {
    var it = args.iterate();
    _ = it.next();
    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, name)) {
            const v = it.next() orelse return default;
            return std.fmt.parseInt(u64, v, 10) catch default;
        }
    }
    return default;
}

// ============ 测试 ============
// 真实 HTTP+SSE 往返由 e2e 覆盖（daemon 起真二进制走 houtou 客户端）；
// 此处验证 Server 起/停与端口生命周期。
const testing = std.testing;

test "server start/stop ephemeral port" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const server = Server.start(testing.io, a, .{}) catch return;
    defer server.stop();
    try testing.expect(server.port != 0);
}

test "server start/stop fixed port" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const server = Server.start(testing.io, a, .{ .listen_port = 18001 }) catch return;
    defer server.stop();
    try testing.expectEqual(@as(u16, 18001), server.port);
}
