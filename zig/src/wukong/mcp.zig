// wukong 的 MCP（Model Context Protocol）stdio 客户端（需求 FR-4.3）
//
// 通过 stdio JSONL 对接任意 MCP server（协议版本 2025-03-26）：spawn
// （stdin/stdout 管道，stderr 忽略）→ initialize 握手 → notifications/initialized
// → tools/list（注册为工具）→ tools/call（按需调用）。纯协议编解码在
// jsonrpc.zig（单测全覆盖）；本文件是进程级 stdio client：生命周期、行读写
// （100ms 轮询节拍 + 缓冲行 + id 匹配）、工具列表/调用封装。
// 孤儿纪律：失败路径由 deinit 兜底——关 stdin（server 见 EOF 即退出）→ wait
// 收尸 → 关 stdout；connect 内 errdefer 同序兜底。
// 中断纪律：connect 可注入中断标志（可选），readLine 轮询节拍检查——置位即
// error.Interrupted，实例在 MCP 握手期也能响应 SIGTERM（不被外部进程卡死）。

const std = @import("std");
const Io = std.Io;
const jsonrpc = @import("jsonrpc.zig");

/// 单行最大长度（读缓冲容量；超长行 → error.LineTooLong）。
pub const max_line_bytes: usize = 1024 * 1024;

pub const Error = error{
    SpawnFailed,
    NoPipe,
    OutOfMemory,
    WriteFailed,
    ReadFailed,
    UnexpectedEof,
    LineTooLong,
    BadFrame,
    RpcError,
    Interrupted,
};

/// tools/list 返回的工具信息（name/description/inputSchema 生命周期同 a）。
pub const ToolInfo = struct {
    name: []const u8,
    description: []const u8 = "",
    input_schema: ?std.json.Value = null,
};

/// tools/call 结果：文本内容（content[].text 拼接）+ isError。
pub const CallResult = struct {
    text: []const u8,
    is_error: bool = false,
};

/// MCP stdio client。生命周期：connect →（initialize/listTools/callTool…）→ deinit。
/// a 应为 arena：读缓冲与解析结果（parseFromSliceLeaky）都落在 a。
pub const Client = struct {
    io: Io,
    a: std.mem.Allocator,
    child: std.process.Child,
    /// 子进程 stdin 写端（server 侧读端）。
    in_file: Io.File,
    /// 子进程 stdout 读端（server 侧写端）。
    out_file: Io.File,
    /// 持久缓冲读（out_file）：跨 readLine 保留缓冲状态。
    fr: Io.File.Reader,
    /// 读缓冲（a 分配，容量 max_line_bytes）。
    rbuf: []u8,
    wbuf: [4096]u8,
    /// 请求 id 单调递增。
    id_seq: u64 = 0,
    /// 中断标志（可选）：readLine 轮询节拍检查；置位 → error.Interrupted。
    interrupt: ?*const std.atomic.Value(bool) = null,
    /// 最近一次 RPC error 详情（error.RpcError 时有效；生命周期同 a）。
    rpc_error: ?jsonrpc.ErrorObj = null,

    /// spawn MCP server（argv 由调用方给：真实可执行路径或 shell 命令）。
    /// 成功填 c.*（c 由调用方持有）；失败自清理（不产生孤儿进程），调用方
    /// 只管不 deinit。
    pub fn connect(
        c: *Client,
        io: Io,
        a: std.mem.Allocator,
        argv: []const []const u8,
        interrupt: ?*const std.atomic.Value(bool),
    ) Error!void {
        var child = std.process.spawn(io, .{
            .argv = argv,
            .stdin = .pipe,
            .stdout = .pipe,
            .stderr = .ignore,
        }) catch return error.SpawnFailed;
        errdefer _ = child.wait(io) catch {};

        const in_file = child.stdin.?; // .pipe 必非空（防御）
        child.stdin = null;
        errdefer in_file.close(io);
        const out_file = child.stdout.?;
        child.stdout = null;
        errdefer out_file.close(io);

        const rbuf = a.alloc(u8, max_line_bytes) catch return error.OutOfMemory;
        errdefer a.free(rbuf);

        c.* = .{
            .io = io,
            .a = a,
            .child = child,
            .in_file = in_file,
            .out_file = out_file,
            .fr = undefined,
            .rbuf = rbuf,
            .wbuf = undefined,
            .interrupt = interrupt,
        };
        c.fr = Io.File.Reader.init(c.out_file, c.io, c.rbuf);
    }

    /// 收尸 + 关管道：关 stdin（server 见 EOF 即退出）→ wait → 关 stdout。
    pub fn deinit(c: *Client) void {
        c.in_file.close(c.io);
        _ = c.child.wait(c.io) catch {};
        c.out_file.close(c.io);
    }

    /// MCP 握手：initialize（协议 2025-03-26）→ notifications/initialized。
    pub fn initialize(c: *Client) Error!void {
        const params = initParams(c.a) catch return error.OutOfMemory;
        _ = try c.call("initialize", params);
        try c.sendNotification("notifications/initialized", null);
    }

    /// tools/list → 工具信息数组。
    pub fn listTools(c: *Client) Error![]ToolInfo {
        const result = (try c.call("tools/list", null)) orelse return error.BadFrame;
        if (result != .object) return error.BadFrame;
        const tools_v = result.object.get("tools") orelse return error.BadFrame;
        if (tools_v != .array) return error.BadFrame;
        const arr = tools_v.array.items;
        const out = c.a.alloc(ToolInfo, arr.len) catch return error.OutOfMemory;
        for (arr, 0..) |tv, i| {
            if (tv != .object) return error.BadFrame;
            const obj = tv.object;
            const name_v = obj.get("name") orelse return error.BadFrame;
            if (name_v != .string) return error.BadFrame;
            out[i] = .{ .name = name_v.string };
            if (obj.get("description")) |dv| {
                if (dv == .string) out[i].description = dv.string;
            }
            out[i].input_schema = obj.get("inputSchema");
        }
        return out;
    }

    /// tools/call：{name, arguments} → 文本拼接 + isError。RPC error → error.RpcError。
    pub fn callTool(c: *Client, name: []const u8, args: std.json.ObjectMap) Error!CallResult {
        var params = std.json.ObjectMap{};
        try params.put(c.a, "name", .{ .string = name });
        try params.put(c.a, "arguments", .{ .object = args });
        const result = (try c.call("tools/call", .{ .object = params })) orelse return error.BadFrame;
        if (result != .object) return error.BadFrame;
        var text = std.ArrayList(u8).empty;
        errdefer text.deinit(c.a);
        if (result.object.get("content")) |cv| {
            if (cv == .array) {
                for (cv.array.items) |item| {
                    if (item != .object) continue;
                    if (item.object.get("text")) |tv| {
                        if (tv == .string) {
                            text.appendSlice(c.a, tv.string) catch return error.OutOfMemory;
                        }
                    }
                }
            }
        }
        var is_error = false;
        if (result.object.get("isError")) |ev| {
            if (ev == .bool) is_error = ev.bool;
        }
        return .{ .text = text.toOwnedSlice(c.a) catch return error.OutOfMemory, .is_error = is_error };
    }

    /// 发 request（id 递增）并等匹配 response；跳过不匹配 id 的消息
    /// （server 可能穿插通知/其他响应）。error 响应 → error.RpcError（回填详情）。
    fn call(c: *Client, method: []const u8, params: ?std.json.Value) Error!?std.json.Value {
        c.id_seq += 1;
        const id = c.id_seq;
        const line = jsonrpc.requestLine(c.a, id, method, params) catch return error.OutOfMemory;
        try c.writeLine(line);
        while (true) {
            const msg = try c.nextMessage();
            switch (msg) {
                .response => |resp| {
                    if (resp.id == null or resp.id.? != id) continue;
                    if (resp.@"error") |e| {
                        c.rpc_error = e;
                        return error.RpcError;
                    }
                    return resp.result;
                },
                else => continue,
            }
        }
    }

    /// 发通知（无 id，不等响应）。
    fn sendNotification(c: *Client, method: []const u8, params: ?std.json.Value) Error!void {
        const line = jsonrpc.notificationLine(c.a, method, params) catch return error.OutOfMemory;
        try c.writeLine(line);
    }

    fn writeLine(c: *Client, line: []const u8) Error!void {
        var fw = Io.File.Writer.init(c.in_file, c.io, &c.wbuf);
        fw.interface.writeAll(line) catch return error.WriteFailed;
        fw.interface.writeAll("\n") catch return error.WriteFailed;
        fw.interface.flush() catch return error.WriteFailed;
    }

    /// 下一消息：读一行 → 解析；EOF（无剩余）→ error.UnexpectedEof；空行忽略。
    fn nextMessage(c: *Client) Error!jsonrpc.Message {
        while (true) {
            const line = (try c.readLine()) orelse return error.UnexpectedEof;
            if (line.len == 0) continue;
            return jsonrpc.parse(c.a, line) catch |e| switch (e) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.BadFrame,
            };
        }
    }

    /// 读下一行（\n 结尾剥离）；EOF（无剩余）→ null。轮询节拍 100ms：
    /// 无完整行时 poll stdout fd 可读再 fillMore（单次底层读，不阻塞跨节拍），
    /// 每拍先查中断标志（置位 → error.Interrupted）。
    fn readLine(c: *Client) Error!?[]const u8 {
        while (true) {
            if (c.interrupt) |iv| {
                if (iv.load(.seq_cst)) return error.Interrupted;
            }
            const buf = c.fr.interface.buffered();
            if (std.mem.indexOfScalar(u8, buf, '\n') != null) {
                return c.fr.interface.takeDelimiter('\n') catch return error.ReadFailed;
            }
            if (!try c.waitReadable()) continue; // 超时节拍，回环再查缓冲/中断
            if (c.fr.interface.bufferedLen() >= c.rbuf.len) return error.LineTooLong; // 满缓冲无换行
            c.fr.interface.fillMore() catch |err| switch (err) {
                error.EndOfStream => {
                    // EOF：排空残余半行（takeDelimiter 无换行时返回剩余或 null）
                    return c.fr.interface.takeDelimiter('\n') catch return error.ReadFailed;
                },
                else => return error.ReadFailed,
            };
        }
    }

    /// 轮询 stdout fd 可读（100ms 节拍）。HUP（server 关闭写端）视为可读。
    fn waitReadable(c: *Client) Error!bool {
        var pfd = [_]std.posix.pollfd{.{ .fd = c.out_file.handle, .events = std.posix.POLL.IN, .revents = 0 }};
        const n = std.posix.poll(&pfd, 100) catch return error.ReadFailed;
        if (n == 0) return false;
        return (pfd[0].revents & (std.posix.POLL.IN | std.posix.POLL.HUP)) != 0;
    }
};

/// initialize 参数：协议版本 2025-03-26 + clientInfo（wukong 0.1.0）。
fn initParams(a: std.mem.Allocator) std.mem.Allocator.Error!std.json.Value {
    var o = std.json.ObjectMap{};
    try o.put(a, "protocolVersion", .{ .string = "2025-03-26" });
    try o.put(a, "capabilities", .{ .object = std.json.ObjectMap{} });
    var ci = std.json.ObjectMap{};
    try ci.put(a, "name", .{ .string = "wukong" });
    try ci.put(a, "version", .{ .string = "0.1.0" });
    try o.put(a, "clientInfo", .{ .object = ci });
    return .{ .object = o };
}

// ============================================================
// 测试（mock MCP server 为 shell 脚本，经 /bin/sh 拉起）
// ============================================================

const testing = std.testing;

/// 写 mock server 脚本到 tmp 目录，返回相对路径（子进程继承 cwd 可解析）。
/// 脚本回显请求 id；initialize→result、tools/list→greet、tools/call→
/// greet 成功 / boom RPC error、其余→method not found。
fn writeMock(tmp: *testing.TmpDir, a: std.mem.Allocator) ![]const u8 {
    const script =
        \\#!/bin/sh
        \\while IFS= read -r line; do
        \\  id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p')
        \\  case "$line" in
        \\    *notifications/initialized*) continue;;  # 通知（无 id），忽略
        \\    *tools/call*)
        \\      case "$line" in
        \\        *boom*) echo "{\"jsonrpc\":\"2.0\",\"id\":$id,\"error\":{\"code\":-32602,\"message\":\"bad tool\"}}";;
        \\        *) echo "{\"jsonrpc\":\"2.0\",\"id\":$id,\"result\":{\"content\":[{\"type\":\"text\",\"text\":\"hello mock\"}],\"isError\":false}}";;
        \\      esac;;
        \\    *tools/list*) echo "{\"jsonrpc\":\"2.0\",\"id\":$id,\"result\":{\"tools\":[{\"name\":\"greet\",\"description\":\"say hi\",\"inputSchema\":{}}]}}";;
        \\    *initialize*) echo "{\"jsonrpc\":\"2.0\",\"id\":$id,\"result\":{\"protocolVersion\":\"2025-03-26\",\"capabilities\":{},\"serverInfo\":{\"name\":\"mock\",\"version\":\"1.0\"}}}";;
        \\    *) echo "{\"jsonrpc\":\"2.0\",\"id\":$id,\"error\":{\"code\":-32601,\"message\":\"method not found\"}}";;
        \\  esac
        \\done
    ;
    const file = try tmp.dir.createFile(testing.io, "mock.sh", .{});
    defer file.close(testing.io);
    try file.writeStreamingAll(testing.io, script);
    return std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/mock.sh", .{&tmp.sub_path});
}

test "MCP stdio：握手 → tools/list → tools/call（mock server）" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const script_path = try writeMock(&tmp, a);

    var client: Client = undefined;
    try Client.connect(&client, testing.io, a, &.{ "/bin/sh", script_path }, null);
    defer client.deinit();

    try client.initialize();
    const tools_list = try client.listTools();
    try testing.expectEqual(@as(usize, 1), tools_list.len);
    try testing.expectEqualStrings("greet", tools_list[0].name);
    try testing.expectEqualStrings("say hi", tools_list[0].description);

    var args = std.json.ObjectMap{};
    try args.put(a, "who", .{ .string = "world" });
    const res = try client.callTool("greet", args);
    try testing.expect(!res.is_error);
    try testing.expectEqualStrings("hello mock", res.text);
}

test "MCP stdio：RPC error → error.RpcError（含详情回填）" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const script_path = try writeMock(&tmp, a);

    var client: Client = undefined;
    try Client.connect(&client, testing.io, a, &.{ "/bin/sh", script_path }, null);
    defer client.deinit();

    try client.initialize();
    var args = std.json.ObjectMap{};
    try args.put(a, "x", .{ .integer = 1 });
    try testing.expectError(error.RpcError, client.callTool("boom", args));
    try testing.expect(client.rpc_error != null);
    try testing.expectEqual(@as(i64, -32602), client.rpc_error.?.code);
    try testing.expectEqualStrings("bad tool", client.rpc_error.?.message);
}

test "MCP stdio：中断标志置位 → error.Interrupted（握手期可响应 SIGTERM）" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    // 不读 stdin、1 秒后退出（保证 deinit 的 wait 能收尸）
    const file = try tmp.dir.createFile(testing.io, "slow.sh", .{});
    defer file.close(testing.io);
    try file.writeStreamingAll(testing.io, "sleep 1\n");
    const script_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/slow.sh", .{&tmp.sub_path});

    var flag = std.atomic.Value(bool).init(false);
    var client: Client = undefined;
    try Client.connect(&client, testing.io, a, &.{ "/bin/sh", script_path }, &flag);
    defer client.deinit();

    flag.store(true, .seq_cst);
    try testing.expectError(error.Interrupted, client.initialize());
}

test "MCP stdio：server 提前退出 → error.UnexpectedEof" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    // 读一行后退出：握手请求已落管，但 server 无响应 → EOF
    const file = try tmp.dir.createFile(testing.io, "exit.sh", .{});
    defer file.close(testing.io);
    try file.writeStreamingAll(testing.io, "IFS= read -r line\n");
    const script_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/exit.sh", .{&tmp.sub_path});

    var client: Client = undefined;
    try Client.connect(&client, testing.io, a, &.{ "/bin/sh", script_path }, null);
    defer client.deinit();

    try testing.expectError(error.UnexpectedEof, client.initialize());
}
