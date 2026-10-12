// wukong houtou mock —— 真协议形态的 OpenAI 兼容 mock server（阶段 3 FR-2 验证底座）
//
// 与 llama-server 的 OpenAI 兼容端点同协议形状：GET /health -> 200；
// POST /v1/chat/completions (stream=true) -> text/event-stream，SSE 逐帧回
// choices[0].delta.content，末帧 [DONE]。决策协议与 houtou.zig 一致：
//   user content = 决策状态 JSON {"plan":[...],"step_idx":N,"last_code":X,"task":"..."}
//   LLM content  = {"thinking":"...","action":{"type":"finish"|"abort"|
//                   "run_shell","cmd":...|"run_tool","name":...,"args_json":...}}
// mock 决策镜像 agent_loop.decide 的参考语义（越界->finish、失败->abort、否则->
// 执行下一步），thinking 回显请求体 model 字段（证明 --houtou-model 透传）。
//
// 两种用途：
//   1. 测试内嵌（import 本文件）：Server.start(io, a, options) 在进程内起
//      监听线程，供 houtou.zig 客户端单测做真 HTTP+SSE 往返。
//   2. 独立可执行（zig build 产物 wukong-mock-houtou）：供 e2e / llama-server
//      托管验证——--port-file=<路径> 写出监听端口；--port=<端口> 固定监听端口
//      （llama-server 托管验证用）；--crash-after=<N> 累计 N 次 chat 后以退出码
//      1 崩溃（daemon 崩溃重启判定）；--model=<名> 透传模型名（thinking 回显
//      证明）；--log-file=<路径> 每次 chat 追加一行 "<model>\t<决策 JSON>"
//      （e2e 证明决策经真实 HTTP+SSE 往返）。常驻时挂起至 SIGTERM。

const std = @import("std");
const Io = std.Io;
const net = Io.net;
const agent_loop = @import("agent_loop.zig");
const platform = @import("platform.zig");

const SO = std.json.Stringify.Options{ .emit_null_optional_fields = false };

/// 启动选项（测试内嵌）。
pub const Options = struct {
    /// GET /health 的响应码（默认 200；置 503 验证「不健康」判定）。
    health_status: u16 = 200,
    /// 静默：接受连接但不响应（验证脑客户端读超时）。
    silent: bool = false,
    /// 固定监听端口（默认 0 = 内核分配临时端口）。
    listen_port: ?u16 = null,
    /// 每次 chat 追加一行 "<model>\t<决策 JSON>" 的日志文件（e2e 计数/透传证明）。
    log_file: ?[]const u8 = null,
    /// 监听地址（默认 127.0.0.1；用于远程脑测试可改 0.0.0.0 或 127.0.0.2）。
    listen_host: []const u8 = "127.0.0.1",
    /// 文件服务目录（默认 null = 不启用）：启用后 GET /file/<名> 按 Range 返回该目录下文件
    /// （206 续传 / 200 整文件 / 416 越界），供下载 e2e 当 Range 文件源。
    files_dir: ?[]const u8 = null,
};

/// 进程内 mock 服务端：绑定 127.0.0.1 临时端口，后台线程逐连接处理。
pub const Server = struct {
    io: Io,
    allocator: std.mem.Allocator,
    listen: net.Server,
    /// 实际监听端口（start 后有效）。
    port: u16,
    done: std.atomic.Value(bool) = .init(false),
    /// 已处理的 chat 请求数（--crash-after 判定 / 断言辅助）。
    chat_count: std.atomic.Value(u64) = .init(0),
    future: Io.Future(void) = undefined,

    /// 启动监听线程（进程内测试用）。stop() 回收。
    pub fn start(io: Io, a: std.mem.Allocator, options: Options) !*Server {
        const self = try a.create(Server);
        errdefer a.destroy(self);
        const addr = try net.IpAddress.parse(options.listen_host, options.listen_port orelse 0);
        // SO_REUSEADDR：重启/崩溃后同端口立即可再绑（前一批连接 TIME_WAIT 不挡）。
        self.listen = try addr.listen(io, .{ .reuse_address = true });
        self.port = self.listen.socket.address.getPort();
        self.io = io;
        self.allocator = a;
        self.future = try Io.concurrent(io, serve, .{ self, options });
        return self;
    }

    /// 停止监听线程并回收：取消阻塞的 accept -> 关监听 -> 等线程退出 -> 释放。
    pub fn stop(self: *Server) void {
        self.done.store(true, .seq_cst);
        self.future.cancel(self.io);
        self.listen.deinit(self.io);
        self.future.await(self.io);
        self.allocator.destroy(self);
    }
};

/// 监听循环：逐连接接受并处理，直到 stop()。
fn serve(self: *Server, options: Options) void {
    while (!self.done.load(.seq_cst)) {
        const stream = self.listen.accept(self.io) catch |e| switch (e) {
            error.Canceled, error.SocketNotListening => break,
            else => break,
        };
        handleConn(self.io, self.allocator, stream, options, &self.chat_count);
        stream.close(self.io);
    }
}

/// 处理单个连接：解析 HTTP 请求头 -> 读 body -> 分发（/health、chat、其余 404）。
fn handleConn(io: Io, a: std.mem.Allocator, stream: net.Stream, options: Options, chat_count: *std.atomic.Value(u64)) void {
    if (options.silent) {
        // 静默：保持连接不响应（脑客户端读超时窗口），直到 stop() 取消睡眠。
        var t: usize = 0;
        while (t < 20) : (t += 1) {
            Io.sleep(io, .fromMilliseconds(100), .awake) catch break;
        }
        return;
    }

    var rbuf: [4096]u8 = undefined;
    var rin = net.Stream.Reader.init(stream, io, &rbuf);
    const r = &rin.interface;

    const req_line = (r.takeDelimiter('\n') catch return) orelse return;
    var it = std.mem.splitScalar(u8, std.mem.trim(u8, req_line, "\r"), ' ');
    const method = it.next() orelse return;
    const target = it.next() orelse return;

    var content_length: usize = 0;
    var range_start: ?usize = null;
    while (true) {
        const line = (r.takeDelimiter('\n') catch return) orelse break;
        const l = std.mem.trim(u8, line, "\r");
        if (l.len == 0) break;
        if (std.ascii.startsWithIgnoreCase(l, "content-length:")) {
            content_length = std.fmt.parseInt(usize, std.mem.trim(u8, l["content-length:".len..], " \t"), 10) catch return;
        } else if (std.ascii.startsWithIgnoreCase(l, "range:")) {
            // "Range: bytes=N-" → N；"bytes=0-99" 取起值（本 mock 只用 N- 形态）。
            const v = std.mem.trim(u8, l["range:".len..], " \t");
            if (std.ascii.startsWithIgnoreCase(v, "bytes=")) {
                const b = v["bytes=".len..];
                const dash = std.mem.indexOfScalar(u8, b, '-') orelse return;
                if (b.len > dash and std.mem.eql(u8, b[0..dash], "")) {
                    // 空起值 = 后缀范围，不支持
                } else {
                    range_start = std.fmt.parseInt(usize, b[0..dash], 10) catch return;
                }
            }
        }
    }
    const body = if (content_length > 0) r.take(content_length) catch return else "";

    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, target, "/health")) {
        const payload = if (options.health_status == 200) "{\"status\":\"ok\"}" else "{\"status\":\"unhealthy\"}";
        writeJsonResponse(io, stream, options.health_status, payload);
    } else if (std.mem.eql(u8, method, "POST") and std.mem.eql(u8, target, "/v1/chat/completions")) {
        _ = chat_count.fetchAdd(1, .monotonic);
        handleChat(io, a, stream, body, options.log_file);
    } else if (std.mem.eql(u8, method, "GET") and std.mem.startsWith(u8, target, "/file/") and options.files_dir != null) {
        handleFile(io, a, stream, options.files_dir.?, target["/file/".len..], range_start);
    } else {
        writeJsonResponse(io, stream, 404, "{\"error\":\"not found\"}");
    }
}

/// 决策状态（houtou.zig 决策协议的 user content）。
const State = struct {
    plan_len: usize,
    step_idx: usize,
    last_code: ?u32,
    /// 当前步（step_idx 在范围内时为该步动作）。
    step: ?agent_loop.Step,
};

/// chat 处理：解析请求体 -> 镜像参考决策 -> SSE 回帧。
fn handleChat(io: Io, a: std.mem.Allocator, stream: net.Stream, body: []const u8, log_file: ?[]const u8) void {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const aa = arena.allocator();

    const model = parseModel(aa, body) orelse "unknown";
    const state = parseState(aa, body) orelse State{ .plan_len = 0, .step_idx = 0, .last_code = null, .step = null };
    const decision_json = mirrorDecision(aa, state, model) catch return;
    if (log_file) |path| appendLog(path, model, decision_json);
    writeSseResponse(io, aa, stream, decision_json);
}

/// 追加一行 "<model>\t<决策 JSON>" 到日志文件（O_APPEND；失败静默——日志非关键路径）。
fn appendLog(path: []const u8, model: []const u8, decision_json: []const u8) void {
    const fd = platform.openAppend(path) catch return;
    defer platform.closeFd(fd);
    platform.writeAll(fd, model);
    platform.writeAll(fd, "\t");
    platform.writeAll(fd, decision_json);
    platform.writeAll(fd, "\n");
}

/// 提取请求体 model 字段（透传回显用）。
fn parseModel(a: std.mem.Allocator, body: []const u8) ?[]const u8 {
    const v = std.json.parseFromSliceLeaky(std.json.Value, a, body, .{}) catch return null;
    if (v != .object) return null;
    const m = v.object.get("model") orelse return null;
    if (m != .string) return null;
    return m.string;
}

/// 解析决策状态：第一条 role==user 的消息 content 为状态 JSON。
fn parseState(a: std.mem.Allocator, body: []const u8) ?State {
    const v = std.json.parseFromSliceLeaky(std.json.Value, a, body, .{}) catch return null;
    if (v != .object) return null;
    const messages = v.object.get("messages") orelse return null;
    if (messages != .array) return null;
    var state_v: ?std.json.Value = null;
    for (messages.array.items) |m| {
        if (m != .object) continue;
        const role = m.object.get("role") orelse continue;
        if (role != .string or !std.mem.eql(u8, role.string, "user")) continue;
        const content = m.object.get("content") orelse continue;
        if (content != .string) continue;
        state_v = std.json.parseFromSliceLeaky(std.json.Value, a, content.string, .{}) catch continue;
        break;
    }
    const st = state_v orelse return null;
    if (st != .object) return null;
    const so = st.object;
    const plan_v = so.get("plan") orelse return null;
    const step_idx_v = so.get("step_idx") orelse return null;
    if (plan_v != .array or step_idx_v != .integer or step_idx_v.integer < 0) return null;
    const step_idx: usize = @intCast(step_idx_v.integer);
    const last_code_v = so.get("last_code");
    var last_code: ?u32 = null;
    if (last_code_v) |lc| {
        if (lc == .integer and lc.integer >= 0) last_code = @intCast(lc.integer);
    }
    var step: ?agent_loop.Step = null;
    if (step_idx < plan_v.array.items.len) {
        const s = plan_v.array.items[step_idx];
        if (s == .object) {
            if (s.object.get("shell")) |sh| {
                if (sh == .string) step = .{ .shell = sh.string };
            } else if (s.object.get("tool")) |t| {
                if (t == .object) {
                    const name = t.object.get("name") orelse return null;
                    if (name != .string) return null;
                    const args = t.object.get("args_json");
                    const args_json = if (args != null and args.? == .string) args.?.string else "{}";
                    step = .{ .tool = .{ .name = name.string, .args_json = args_json } };
                }
            }
        }
    }
    return .{ .plan_len = plan_v.array.items.len, .step_idx = step_idx, .last_code = last_code, .step = step };
}

/// 动作 JSON（可选字段为 null 时省略，与 houtou.zig 解析器兼容）。
const ActionJson = struct {
    type: []const u8,
    cmd: ?[]const u8 = null,
    name: ?[]const u8 = null,
    args_json: ?[]const u8 = null,
};

const DecisionJson = struct {
    thinking: []const u8,
    action: ActionJson,
};

/// 镜像 agent_loop.decide 参考语义 -> 决策 JSON 文本。
fn mirrorDecision(a: std.mem.Allocator, state: State, model: []const u8) ![]const u8 {
    const decision: DecisionJson = d: {
        if (state.step_idx >= state.plan_len) break :d .{
            .thinking = "LLM 决策：步骤耗尽，任务完成",
            .action = .{ .type = "finish" },
        };
        if (state.last_code) |c| {
            if (c != 0) break :d .{
                .thinking = "LLM 决策：上一步失败，任务中止",
                .action = .{ .type = "abort" },
            };
        }
        const step = state.step orelse break :d .{
            .thinking = "LLM 决策：步骤耗尽，任务完成",
            .action = .{ .type = "finish" },
        };
        switch (step) {
            .shell => |cmd| break :d .{
                .thinking = try std.fmt.allocPrint(a, "LLM 决策：执行步骤 {d}/{d}：{s}（{s}）", .{ state.step_idx + 1, state.plan_len, cmd, model }),
                .action = .{ .type = "run_shell", .cmd = cmd },
            },
            .tool => |t| break :d .{
                .thinking = try std.fmt.allocPrint(a, "LLM 决策：执行步骤 {d}/{d}：{s}（{s}）", .{ state.step_idx + 1, state.plan_len, t.name, model }),
                .action = .{ .type = "run_tool", .name = t.name, .args_json = t.args_json },
            },
        }
    };
    return std.json.Stringify.valueAlloc(a, decision, SO);
}

/// SSE 回帧：data: {"choices":[{"delta":{"content":<决策 JSON 串>}}]}，末帧 [DONE]。
fn writeSseResponse(io: Io, a: std.mem.Allocator, stream: net.Stream, content: []const u8) void {
    var wbuf: [4096]u8 = undefined;
    var fw = net.Stream.Writer.init(stream, io, &wbuf);
    const w = &fw.interface;

    w.writeAll("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n") catch return;

    // 决策帧：data: {"choices":[{"delta":{"content":<content 转义串>}}]}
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

/// 普通 JSON 响应（health / 404）。
fn writeJsonResponse(io: Io, stream: net.Stream, status: u16, body: []const u8) void {
    var wbuf: [4096]u8 = undefined;
    var fw = net.Stream.Writer.init(stream, io, &wbuf);
    const w = &fw.interface;
    const reason = if (status == 200) "OK" else if (status == 503) "Service Unavailable" else "Not Found";
    var hbuf: [128]u8 = undefined;
    const head = std.fmt.bufPrint(&hbuf, "HTTP/1.1 {d} {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{ status, reason, body.len }) catch return;
    w.writeAll(head) catch return;
    w.writeAll(body) catch return;
    w.flush() catch return;
}

/// 文件端点（GET /file/<名>，支持 Range：206 续传 / 200 整文件 / 416 越界 / 404 缺失）。
/// files_dir 下按名取文件（文件名不含路径分隔，防目录穿越）。
fn handleFile(io: Io, a: std.mem.Allocator, stream: net.Stream, files_dir: []const u8, name: []const u8, range_start: ?usize) void {
    // 文件名含路径分隔 = 目录穿越，拒绝（URL target 本身不含 NUL，无需另查）。
    if (std.mem.indexOfScalar(u8, name, '/') != null) {
        writeJsonResponse(io, stream, 400, "{\"error\":\"bad name\"}");
        return;
    }
    var dir = Io.Dir.cwd();
    const path = std.fs.path.join(a, &.{ files_dir, name }) catch {
        writeJsonResponse(io, stream, 404, "{\"error\":\"bad path\"}");
        return;
    };
    defer a.free(path);
    const file = dir.openFile(io, path, .{ .mode = .read_only }) catch {
        writeJsonResponse(io, stream, 404, "{\"error\":\"not found\"}");
        return;
    };
    defer file.close(io);
    const st = file.stat(io) catch {
        writeJsonResponse(io, stream, 500, "{\"error\":\"stat\"}");
        return;
    };
    const total: usize = st.size;
    const start: usize = range_start orelse 0;
    if (start >= total) {
        var hbuf: [160]u8 = undefined;
        const head = std.fmt.bufPrint(&hbuf, "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Range: bytes */{d}\r\nConnection: close\r\n\r\n", .{total}) catch return;
        var wbuf: [256]u8 = undefined;
        var fw = net.Stream.Writer.init(stream, io, &wbuf);
        fw.interface.writeAll(head) catch return;
        fw.interface.flush() catch return;
        return;
    }
    const len = total - start;
    const status: u16 = if (range_start != null) 206 else 200;
    var wbuf: [4096]u8 = undefined;
    var fw = net.Stream.Writer.init(stream, io, &wbuf);
    const w = &fw.interface;
    var hbuf: [256]u8 = undefined;
    const head = std.fmt.bufPrint(
        &hbuf,
        "HTTP/1.1 {d} {s}\r\nContent-Type: application/octet-stream\r\nContent-Length: {d}\r\n{s}Connection: close\r\n\r\n",
        .{
            status,
            if (status == 206) "Partial Content" else "OK",
            len,
            if (range_start != null) blk: {
                var rb: [64]u8 = undefined;
                break :blk std.fmt.bufPrint(&rb, "Content-Range: bytes {d}-{d}\r\n", .{ start, total - 1 }) catch "";
            } else "",
        },
    ) catch return;
    w.writeAll(head) catch return;
    var chunk: [4096]u8 = undefined;
    var off: usize = start;
    while (off < total) {
        const want = @min(chunk.len, total - off);
        const got = file.readPositional(io, &.{ chunk[0..want] }, off) catch break;
        if (got == 0) break;
        w.writeAll(chunk[0..got]) catch break;
        off += got;
    }
    w.flush() catch {};
}

pub fn main(init: std.process.Init) !void {
    std.process.exit(run(&init));
}

/// 独立进程入口（e2e / llama-server 托管验证）：
///   --port-file=<路径> 写出监听端口；--port=<端口> 固定监听端口（托管验证用）；
///   --crash-after=<N> 累计 N 次 chat 后崩溃；--model=<名> 仅透传（thinking
///   回显证明）。常驻直至 SIGTERM。
pub fn run(root: *const std.process.Init) u8 {
    const io = root.io;
    const gpa = root.gpa;

    const port_file = parseArg(root.minimal.args, "--port-file=");
    const crash_after = parseU64Arg(root.minimal.args, "--crash-after=", 0);
    _ = parseArg(root.minimal.args, "--model=");
    const log_file = parseArg(root.minimal.args, "--log-file=");
    const listen_host = parseArg(root.minimal.args, "--host=") orelse "127.0.0.1";
    const files_dir = parseArg(root.minimal.args, "--files=");
    const fixed_port: ?u16 = blk: {
        const v = parseU64Arg(root.minimal.args, "--port=", 0);
        break :blk if (v == 0) null else @intCast(v);
    };

    const server = Server.start(io, gpa, .{ .listen_port = fixed_port, .log_file = log_file, .listen_host = listen_host, .files_dir = files_dir }) catch {
        std.debug.print("mock houtou: 监听失败\n", .{});
        return 1;
    };

    if (port_file) |pf| {
        writePortFile(io, pf, server.port) catch {
            std.debug.print("mock houtou: 写端口文件失败: {s}\n", .{pf});
            return 1;
        };
    }

    if (crash_after > 0) {
        // 崩溃验证：累计 N 次 chat 后以退出码 1 退出（daemon 侧崩溃重启判定）。
        while (server.chat_count.load(.monotonic) < crash_after) {
            Io.sleep(io, .fromMilliseconds(100), .awake) catch {};
        }
        std.process.exit(1);
    }

    // 常驻：挂起直至被 SIGTERM（daemon 退出回收路径）击杀。
    while (true) {
        Io.sleep(io, .fromSeconds(3600), .awake) catch {};
    }
}

/// 把监听端口写入文件（"PORT\n"）。
fn writePortFile(io: Io, path: []const u8, port: u16) !void {
    var buf: [32]u8 = undefined;
    const text = try std.fmt.bufPrint(&buf, "{d}\n", .{port});
    const file = try Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
    defer file.close(io);
    try file.writeStreamingAll(io, text);
}

/// 解析 `--<name>=<值>` 命令行参数；缺省 → null。
fn parseArg(args: std.process.Args, prefix: []const u8) ?[]const u8 {
    var it = args.iterate();
    _ = it.next(); // argv[0]
    while (it.next()) |arg| {
        if (std.mem.startsWith(u8, arg, prefix)) return arg[prefix.len..];
    }
    return null;
}

/// 解析 `--<name>=<整数>`；缺省/非法 → default。
fn parseU64Arg(args: std.process.Args, prefix: []const u8, default: u64) u64 {
    const v = parseArg(args, prefix) orelse return default;
    return std.fmt.parseInt(u64, v, 10) catch default;
}
