// wukong 守护进程 IPC 协议——纯协议层（架构设计 §13.3）
//
// 职责：请求/响应的行帧解析与序列化。无 IO、无副作用，单测全覆盖。
// 语义：JSONL 行帧（'\n' 分隔）；首帧必须 hello 握手；权限/版本校验在
// daemon 连接处理器，不在本层。client 与 daemon 都依赖本模块——协议
// 语义单一来源，与 haomao 的 protocol.zig 同构。

const std = @import("std");

pub const protocol_version: u32 = 1;
pub const server_version = "0.1.0";
pub const max_line_bytes: usize = 1024 * 1024; // 行帧长度上限（§13.3）

/// 解析失败分类：ParseError → 连接级（关闭连接）；UnknownMethod /
/// InvalidParams → 请求级 error 帧，连接继续。
pub const Error = error{
    ParseError,
    UnknownMethod,
    InvalidParams,
    UnsupportedFeature,
    OutOfMemory,
};

pub const Request = union(enum) {
    hello: struct { protocol_version: u32 },
    info: struct { id: u64 },
    kill_server: struct { id: u64 },
    task_spawn: struct {
        id: u64,
        name: []const u8,
        cmd: ?[]const u8,
        goal: ?[]const u8,
        session_id: ?u64,
        /// 嵌套归属（阶段 3 nested wukong）：父任务 id，缺省 → 独立任务。
        parent_task_id: ?u64,
        /// MCP server 接入（FR-4.3）：bash -lc 执行的命令/路径，缺省 → 不接。
        mcp: ?[]const u8,
        /// 本地脑 base_url（FR-2）：缺省 → 实例用参考决策；置值 → LLM 决策（HTTP+SSE）。
        brain: ?[]const u8 = null,
        /// 本地脑模型名（--brain-model 透传；缺省 → 实例默认模型）。
        brain_model: ?[]const u8 = null,
    },
    task_list: struct { id: u64 },
    task_events: struct { id: u64, task_id: u64, since: u64 },
    task_kill: struct { id: u64, task_id: u64 },
    session_list: struct { id: u64 },
    session_create: struct { id: u64, name: []const u8 },
    attach: struct { id: u64, session_id: u64, since: u64 },
    detach: struct { id: u64 },
};

/// 任务摘要（task_list_ok 元素；state 为 "running"/"done" 派生串，
/// exited/drained 为 §13.4 两事件的原始标志）。parent_id 为嵌套归属
/// （0 = 独立任务）；children/descendants/subtree_running 为资源记账
/// （阶段 3 nested wukong）：直接子任务数 / 子树累计派生数（不含自身）/
/// 子树当前未终结任务数。
pub const TaskSummary = struct {
    task_id: u64,
    name: []const u8,
    state: []const u8,
    session_id: u64,
    pid: i64,
    events: u64,
    exited: bool,
    drained: bool,
    parent_id: u64,
    children: u64,
    descendants: u64,
    subtree_running: u64,
};

/// 回放事件（task_events_ok 元素；event 为 {"type":..} JSON 对象）。
pub const EventView = struct {
    seq: u64,
    event: std.json.Value,
};

/// 会话摘要（session_list_ok 元素；tasks/events 为当前计数）。
pub const SessionSummary = struct {
    session_id: u64,
    name: []const u8,
    tasks: u64,
    events: u64,
};

pub const Response = union(enum) {
    hello_ok: struct {
        protocol_version: u32,
        server_version: []const u8,
    },
    info_ok: struct {
        id: u64,
        pid: i64,
        socket: []const u8,
        protocol_version: u32,
        server_version: []const u8,
    },
    shutdown_ack: struct { id: u64 },
    task_spawned: struct { id: u64, task_id: u64 },
    task_list_ok: struct { id: u64, tasks: []TaskSummary },
    task_events_ok: struct { id: u64, task_id: u64, events: []EventView },
    task_killed: struct { id: u64, task_id: u64 },
    session_list_ok: struct { id: u64, sessions: []SessionSummary },
    session_created: struct { id: u64, session_id: u64 },
    attach_ok: struct { id: u64, session_id: u64 },
    detach_ok: struct { id: u64, session_id: u64 },
    /// attach 回放段结束标记：回放事件帧之后、实时帧之前由 daemon 发一次，
    /// client 据此从"只读 socket 展示回放"切到"socket+stdin 实时/分离"。
    replay_done: struct { id: u64, session_id: u64 },
    /// attach 流中的实时事件帧（seq 为会话级序号）。
    event: struct { seq: u64, task_id: u64, event: std.json.Value },
    @"error": struct {
        id: ?u64,
        code: []const u8,
        message: []const u8,
    },
};

// ============================================================
// 请求解析
// ============================================================

pub fn parseRequest(a: std.mem.Allocator, line: []const u8) Error!Request {
    const value = std.json.parseFromSliceLeaky(std.json.Value, a, line, .{}) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.ParseError, // 非法 JSON → 连接级
    };
    if (value != .object) return error.ParseError;
    const obj = value.object;

    const type_val = obj.get("type") orelse return error.InvalidParams;
    if (type_val != .string) return error.InvalidParams;
    const type_name = type_val.string;

    if (std.mem.eql(u8, type_name, "hello")) {
        const v = obj.get("protocol_version") orelse return error.InvalidParams;
        const n = try intField(v, u32);
        return .{ .hello = .{ .protocol_version = n } };
    }
    if (std.mem.eql(u8, type_name, "info")) {
        return .{ .info = .{ .id = try reqId(obj) } };
    }
    if (std.mem.eql(u8, type_name, "kill_server")) {
        return .{ .kill_server = .{ .id = try reqId(obj) } };
    }
    if (std.mem.eql(u8, type_name, "task_spawn")) {
        // cmd 可选：缺省/非法类型 → InvalidParams；缺省 → null（实例跑默认命令）
        const cmd: ?[]const u8 = if (obj.get("cmd")) |v|
            if (v != .string) return error.InvalidParams else v.string
        else
            null;
        // goal 可选（M2.5 ⑩ 多步 plan，换行分隔步骤）：语义同 cmd（互斥由
        // 客户端 CLI 保证；协议层两者独立可选，实例侧 goal 优先）。
        const goal: ?[]const u8 = if (obj.get("goal")) |v|
            if (v != .string) return error.InvalidParams else v.string
        else
            null;
        // session_id 可选：缺省 → null（daemon 归默认会话）；显式 null 等同缺省
        const session_id: ?u64 = if (obj.get("session_id")) |v|
            if (v == .null) null else try intField(v, u64)
        else
            null;
        // parent_task_id 可选（阶段 3 nested wukong 嵌套归属）：缺省 → null
        const parent_task_id: ?u64 = if (obj.get("parent_task_id")) |v|
            if (v == .null) null else try intField(v, u64)
        else
            null;
        // mcp 可选（FR-4.3 MCP server 接入）：缺省/非法类型 → InvalidParams
        const mcp: ?[]const u8 = if (obj.get("mcp")) |v|
            if (v != .string) return error.InvalidParams else v.string
        else
            null;
        // brain 可选（FR-2 本地脑 base_url）：缺省/非法类型 → InvalidParams
        const brain: ?[]const u8 = if (obj.get("brain")) |v|
            if (v != .string) return error.InvalidParams else v.string
        else
            null;
        // brain_model 可选（模型名透传）：语义同 brain（缺省 → 实例默认模型）
        const brain_model: ?[]const u8 = if (obj.get("brain_model")) |v|
            if (v != .string) return error.InvalidParams else v.string
        else
            null;
        return .{ .task_spawn = .{ .id = try reqId(obj), .name = try strField(obj, "name"), .cmd = cmd, .goal = goal, .session_id = session_id, .parent_task_id = parent_task_id, .mcp = mcp, .brain = brain, .brain_model = brain_model } };
    }
    if (std.mem.eql(u8, type_name, "task_list")) {
        return .{ .task_list = .{ .id = try reqId(obj) } };
    }
    if (std.mem.eql(u8, type_name, "task_events")) {
        return .{ .task_events = .{
            .id = try reqId(obj),
            .task_id = try intField(obj.get("task_id") orelse return error.InvalidParams, u64),
            .since = try intField(obj.get("since") orelse return error.InvalidParams, u64),
        } };
    }
    if (std.mem.eql(u8, type_name, "task_kill")) {
        return .{ .task_kill = .{ .id = try reqId(obj), .task_id = try intField(obj.get("task_id") orelse return error.InvalidParams, u64) } };
    }
    if (std.mem.eql(u8, type_name, "session_list")) {
        return .{ .session_list = .{ .id = try reqId(obj) } };
    }
    if (std.mem.eql(u8, type_name, "session_create")) {
        return .{ .session_create = .{ .id = try reqId(obj), .name = try strField(obj, "name") } };
    }
    if (std.mem.eql(u8, type_name, "attach")) {
        return .{ .attach = .{
            .id = try reqId(obj),
            .session_id = try intField(obj.get("session_id") orelse return error.InvalidParams, u64),
            .since = try intField(obj.get("since") orelse return error.InvalidParams, u64),
        } };
    }
    if (std.mem.eql(u8, type_name, "detach")) {
        return .{ .detach = .{ .id = try reqId(obj) } };
    }
    return error.UnknownMethod;
}

fn reqId(obj: std.json.ObjectMap) Error!u64 {
    const v = obj.get("id") orelse return error.InvalidParams;
    return intField(v, u64);
}

/// JSON 整数 → 无符号整数，带符号/范围检查。
fn intField(v: std.json.Value, comptime T: type) Error!T {
    if (v != .integer or v.integer < 0 or v.integer > std.math.maxInt(T)) return error.InvalidParams;
    return @intCast(v.integer);
}

fn strField(obj: std.json.ObjectMap, name: []const u8) Error![]const u8 {
    const v = obj.get(name) orelse return error.InvalidParams;
    if (v != .string) return error.InvalidParams;
    return v.string;
}

fn boolField(obj: std.json.ObjectMap, name: []const u8) Error!bool {
    const v = obj.get(name) orelse return error.InvalidParams;
    if (v != .bool) return error.InvalidParams;
    return v.bool;
}

/// pid 有符号整数 → i64（同 info_ok 的 pid 解析；允许负哨兵）。
fn pidField(obj: std.json.ObjectMap) Error!i64 {
    const v = obj.get("pid") orelse return error.InvalidParams;
    if (v != .integer) return error.InvalidParams;
    return @intCast(v.integer);
}

// ============================================================
// 响应解析（client 侧）
// ============================================================

pub fn parseResponse(a: std.mem.Allocator, line: []const u8) Error!Response {
    const value = std.json.parseFromSliceLeaky(std.json.Value, a, line, .{}) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.ParseError,
    };
    if (value != .object) return error.ParseError;
    const obj = value.object;

    const type_val = obj.get("type") orelse return error.InvalidParams;
    if (type_val != .string) return error.InvalidParams;
    const type_name = type_val.string;

    if (std.mem.eql(u8, type_name, "hello_ok")) {
        const pv = obj.get("protocol_version") orelse return error.InvalidParams;
        const sv = obj.get("server_version") orelse return error.InvalidParams;
        if (sv != .string) return error.InvalidParams;
        return .{ .hello_ok = .{ .protocol_version = try intField(pv, u32), .server_version = sv.string } };
    }
    if (std.mem.eql(u8, type_name, "info_ok")) {
        const pid_v = obj.get("pid") orelse return error.InvalidParams;
        if (pid_v != .integer) return error.InvalidParams;
        const sock = obj.get("socket") orelse return error.InvalidParams;
        if (sock != .string) return error.InvalidParams;
        return .{ .info_ok = .{
            .id = try reqId(obj),
            .pid = @intCast(pid_v.integer),
            .socket = sock.string,
            .protocol_version = try intField(obj.get("protocol_version") orelse return error.InvalidParams, u32),
            .server_version = blk: {
                const v = obj.get("server_version") orelse return error.InvalidParams;
                if (v != .string) return error.InvalidParams;
                break :blk v.string;
            },
        } };
    }
    if (std.mem.eql(u8, type_name, "shutdown_ack")) {
        return .{ .shutdown_ack = .{ .id = try reqId(obj) } };
    }
    if (std.mem.eql(u8, type_name, "task_spawned")) {
        return .{ .task_spawned = .{
            .id = try reqId(obj),
            .task_id = try intField(obj.get("task_id") orelse return error.InvalidParams, u64),
        } };
    }
    if (std.mem.eql(u8, type_name, "task_list_ok")) {
        const id = try reqId(obj);
        const tasks_v = obj.get("tasks") orelse return error.InvalidParams;
        if (tasks_v != .array) return error.InvalidParams;
        const tasks = try a.alloc(TaskSummary, tasks_v.array.items.len);
        for (tasks_v.array.items, 0..) |item, idx| {
            if (item != .object) return error.InvalidParams;
            const to = item.object;
            tasks[idx] = .{
                .task_id = try intField(to.get("task_id") orelse return error.InvalidParams, u64),
                .name = try strField(to, "name"),
                .state = try strField(to, "state"),
                .session_id = try intField(to.get("session_id") orelse return error.InvalidParams, u64),
                .pid = try pidField(to),
                .events = try intField(to.get("events") orelse return error.InvalidParams, u64),
                .exited = try boolField(to, "exited"),
                .drained = try boolField(to, "drained"),
                .parent_id = if (to.get("parent_id")) |v|
                    if (v == .null) 0 else try intField(v, u64)
                else
                    0,
                .children = try intField(to.get("children") orelse return error.InvalidParams, u64),
                .descendants = try intField(to.get("descendants") orelse return error.InvalidParams, u64),
                .subtree_running = try intField(to.get("subtree_running") orelse return error.InvalidParams, u64),
            };
        }
        return .{ .task_list_ok = .{ .id = id, .tasks = tasks } };
    }
    if (std.mem.eql(u8, type_name, "task_events_ok")) {
        const id = try reqId(obj);
        const task_id = try intField(obj.get("task_id") orelse return error.InvalidParams, u64);
        const events_v = obj.get("events") orelse return error.InvalidParams;
        if (events_v != .array) return error.InvalidParams;
        const events = try a.alloc(EventView, events_v.array.items.len);
        for (events_v.array.items, 0..) |item, idx| {
            if (item != .object) return error.InvalidParams;
            const eo = item.object;
            const ev_val = eo.get("event") orelse return error.InvalidParams;
            if (ev_val != .object) return error.InvalidParams;
            events[idx] = .{ .seq = try intField(eo.get("seq") orelse return error.InvalidParams, u64), .event = ev_val };
        }
        return .{ .task_events_ok = .{ .id = id, .task_id = task_id, .events = events } };
    }
    if (std.mem.eql(u8, type_name, "task_killed")) {
        return .{ .task_killed = .{
            .id = try reqId(obj),
            .task_id = try intField(obj.get("task_id") orelse return error.InvalidParams, u64),
        } };
    }
    if (std.mem.eql(u8, type_name, "session_list_ok")) {
        const id = try reqId(obj);
        const sessions_v = obj.get("sessions") orelse return error.InvalidParams;
        if (sessions_v != .array) return error.InvalidParams;
        const sessions = try a.alloc(SessionSummary, sessions_v.array.items.len);
        for (sessions_v.array.items, 0..) |item, idx| {
            if (item != .object) return error.InvalidParams;
            const so = item.object;
            sessions[idx] = .{
                .session_id = try intField(so.get("session_id") orelse return error.InvalidParams, u64),
                .name = try strField(so, "name"),
                .tasks = try intField(so.get("tasks") orelse return error.InvalidParams, u64),
                .events = try intField(so.get("events") orelse return error.InvalidParams, u64),
            };
        }
        return .{ .session_list_ok = .{ .id = id, .sessions = sessions } };
    }
    if (std.mem.eql(u8, type_name, "session_created")) {
        return .{ .session_created = .{
            .id = try reqId(obj),
            .session_id = try intField(obj.get("session_id") orelse return error.InvalidParams, u64),
        } };
    }
    if (std.mem.eql(u8, type_name, "attach_ok")) {
        return .{ .attach_ok = .{
            .id = try reqId(obj),
            .session_id = try intField(obj.get("session_id") orelse return error.InvalidParams, u64),
        } };
    }
    if (std.mem.eql(u8, type_name, "detach_ok")) {
        return .{ .detach_ok = .{
            .id = try reqId(obj),
            .session_id = try intField(obj.get("session_id") orelse return error.InvalidParams, u64),
        } };
    }
    if (std.mem.eql(u8, type_name, "replay_done")) {
        return .{ .replay_done = .{
            .id = try reqId(obj),
            .session_id = try intField(obj.get("session_id") orelse return error.InvalidParams, u64),
        } };
    }
    if (std.mem.eql(u8, type_name, "event")) {
        const ev_val = obj.get("event") orelse return error.InvalidParams;
        if (ev_val != .object) return error.InvalidParams;
        return .{ .event = .{
            .seq = try intField(obj.get("seq") orelse return error.InvalidParams, u64),
            .task_id = try intField(obj.get("task_id") orelse return error.InvalidParams, u64),
            .event = ev_val,
        } };
    }
    if (std.mem.eql(u8, type_name, "error")) {
        const code = obj.get("code") orelse return error.InvalidParams;
        if (code != .string) return error.InvalidParams;
        const message = obj.get("message") orelse return error.InvalidParams;
        if (message != .string) return error.InvalidParams;
        const id: ?u64 = if (obj.get("id")) |v|
            if (v == .null) null else try intField(v, u64)
        else
            null;
        return .{ .@"error" = .{ .id = id, .code = code.string, .message = message.string } };
    }
    return error.UnknownMethod;
}

// ============================================================
// 序列化
// ============================================================

const SO = std.json.Stringify.Options{ .emit_null_optional_fields = false };

pub fn requestLine(a: std.mem.Allocator, req: Request) ![]u8 {
    return switch (req) {
        .hello => |h| std.json.Stringify.valueAlloc(a, .{
            .type = "hello",
            .protocol_version = h.protocol_version,
        }, SO),
        .info => |i| std.json.Stringify.valueAlloc(a, .{ .type = "info", .id = i.id }, SO),
        .kill_server => |k| std.json.Stringify.valueAlloc(a, .{ .type = "kill_server", .id = k.id }, SO),
        .task_spawn => |t| std.json.Stringify.valueAlloc(a, .{ .type = "task_spawn", .id = t.id, .name = t.name, .cmd = t.cmd, .goal = t.goal, .session_id = t.session_id, .parent_task_id = t.parent_task_id, .mcp = t.mcp, .brain = t.brain, .brain_model = t.brain_model }, SO),
        .task_list => |t| std.json.Stringify.valueAlloc(a, .{ .type = "task_list", .id = t.id }, SO),
        .task_events => |t| std.json.Stringify.valueAlloc(a, .{ .type = "task_events", .id = t.id, .task_id = t.task_id, .since = t.since }, SO),
        .task_kill => |t| std.json.Stringify.valueAlloc(a, .{ .type = "task_kill", .id = t.id, .task_id = t.task_id }, SO),
        .session_list => |s| std.json.Stringify.valueAlloc(a, .{ .type = "session_list", .id = s.id }, SO),
        .session_create => |s| std.json.Stringify.valueAlloc(a, .{ .type = "session_create", .id = s.id, .name = s.name }, SO),
        .attach => |t| std.json.Stringify.valueAlloc(a, .{ .type = "attach", .id = t.id, .session_id = t.session_id, .since = t.since }, SO),
        .detach => |d| std.json.Stringify.valueAlloc(a, .{ .type = "detach", .id = d.id }, SO),
    };
}

pub fn responseLine(a: std.mem.Allocator, resp: Response) ![]u8 {
    return switch (resp) {
        .hello_ok => |h| std.json.Stringify.valueAlloc(a, .{
            .type = "hello_ok",
            .protocol_version = h.protocol_version,
            .server_version = h.server_version,
        }, SO),
        .info_ok => |r| std.json.Stringify.valueAlloc(a, .{
            .type = "info_ok",
            .id = r.id,
            .pid = r.pid,
            .socket = r.socket,
            .protocol_version = r.protocol_version,
            .server_version = r.server_version,
        }, SO),
        .shutdown_ack => |k| std.json.Stringify.valueAlloc(a, .{ .type = "shutdown_ack", .id = k.id }, SO),
        .task_spawned => |t| std.json.Stringify.valueAlloc(a, .{ .type = "task_spawned", .id = t.id, .task_id = t.task_id }, SO),
        .task_list_ok => |t| std.json.Stringify.valueAlloc(a, .{ .type = "task_list_ok", .id = t.id, .tasks = t.tasks }, SO),
        .task_events_ok => |t| std.json.Stringify.valueAlloc(a, .{ .type = "task_events_ok", .id = t.id, .task_id = t.task_id, .events = t.events }, SO),
        .task_killed => |t| std.json.Stringify.valueAlloc(a, .{ .type = "task_killed", .id = t.id, .task_id = t.task_id }, SO),
        .session_list_ok => |s| std.json.Stringify.valueAlloc(a, .{ .type = "session_list_ok", .id = s.id, .sessions = s.sessions }, SO),
        .session_created => |s| std.json.Stringify.valueAlloc(a, .{ .type = "session_created", .id = s.id, .session_id = s.session_id }, SO),
        .attach_ok => |s| std.json.Stringify.valueAlloc(a, .{ .type = "attach_ok", .id = s.id, .session_id = s.session_id }, SO),
        .detach_ok => |s| std.json.Stringify.valueAlloc(a, .{ .type = "detach_ok", .id = s.id, .session_id = s.session_id }, SO),
        .replay_done => |s| std.json.Stringify.valueAlloc(a, .{ .type = "replay_done", .id = s.id, .session_id = s.session_id }, SO),
        .event => |e| std.json.Stringify.valueAlloc(a, .{ .type = "event", .seq = e.seq, .task_id = e.task_id, .event = e.event }, SO),
        .@"error" => |e| std.json.Stringify.valueAlloc(a, .{
            .type = "error",
            .id = e.id,
            .code = e.code,
            .message = e.message,
        }, SO),
    };
}

// ============================================================
// 测试
// ============================================================

const testing = std.testing;

test "parseRequest：hello/info/kill_server + 未知字段忽略" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const h = try parseRequest(a, "{\"type\":\"hello\",\"protocol_version\":1,\"future\":1}");
    try testing.expect(h == .hello);
    try testing.expectEqual(@as(u32, 1), h.hello.protocol_version);

    const i = try parseRequest(a, "{\"type\":\"info\",\"id\":42}");
    try testing.expect(i == .info);
    try testing.expectEqual(@as(u64, 42), i.info.id);

    const k = try parseRequest(a, "{\"type\":\"kill_server\",\"id\":1}");
    try testing.expect(k == .kill_server);
}

test "parseRequest：非法 JSON/非对象/负 id/未知 type" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    try testing.expectError(error.ParseError, parseRequest(a, "{not json"));
    try testing.expectError(error.ParseError, parseRequest(a, "[1,2]"));
    try testing.expectError(error.InvalidParams, parseRequest(a, "{\"type\":\"hello\"}"));
    try testing.expectError(error.InvalidParams, parseRequest(a, "{\"type\":\"info\",\"id\":-1}"));
    try testing.expectError(error.UnknownMethod, parseRequest(a, "{\"type\":\"nope\"}"));
}

test "requestLine/parseRequest 往返" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const reqs = [_]Request{
        .{ .hello = .{ .protocol_version = 1 } },
        .{ .info = .{ .id = 7 } },
        .{ .kill_server = .{ .id = 9 } },
    };
    for (reqs) |r| {
        const line = try requestLine(a, r);
        const back = try parseRequest(a, line);
        try testing.expect(switch (back) {
            .hello => |h| h.protocol_version == 1,
            .info => |i| i.id == 7,
            .kill_server => |k| k.id == 9,
            else => unreachable, // 本测试仅覆盖 hello/info/kill_server
        });
    }
}

test "parseResponse：error 帧带/不带 id" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const e1 = try parseResponse(a, "{\"type\":\"error\",\"id\":3,\"code\":\"x\",\"message\":\"m\"}");
    try testing.expect(e1 == .@"error");
    try testing.expectEqual(@as(?u64, 3), e1.@"error".id);
    try testing.expectEqualStrings("x", e1.@"error".code);

    const e2 = try parseResponse(a, "{\"type\":\"error\",\"code\":\"y\",\"message\":\"m\"}");
    try testing.expectEqual(@as(?u64, null), e2.@"error".id);
}

test "responseLine/parseResponse 往返" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var roundtrips = [_]TaskSummary{
        .{ .task_id = 1, .name = "parent", .state = "done", .session_id = 1, .pid = 11, .events = 4, .exited = true, .drained = true, .parent_id = 0, .children = 1, .descendants = 2, .subtree_running = 0 },
        .{ .task_id = 2, .name = "child", .state = "running", .session_id = 1, .pid = 22, .events = 2, .exited = false, .drained = false, .parent_id = 1, .children = 1, .descendants = 1, .subtree_running = 1 },
        .{ .task_id = 3, .name = "grand", .state = "running", .session_id = 1, .pid = 33, .events = 1, .exited = false, .drained = false, .parent_id = 2, .children = 0, .descendants = 0, .subtree_running = 0 },
    };

    const infos = [_]Response{
        .{ .hello_ok = .{ .protocol_version = 1, .server_version = server_version } },
        .{ .info_ok = .{ .id = 1, .pid = 1234, .socket = "/tmp/x.sock", .protocol_version = 1, .server_version = server_version } },
        .{ .shutdown_ack = .{ .id = 5 } },
        .{ .@"error" = .{ .id = null, .code = "permission_denied", .message = "uid mismatch" } },
        .{ .task_list_ok = .{ .id = 6, .tasks = &roundtrips } },
    };
    for (infos) |r| {
        const line = try responseLine(a, r);
        const back = try parseResponse(a, line);
        // 解析后重序列化必须与原始行逐字节一致（roundtrip 稳定性）
        const line2 = try responseLine(a, back);
        try testing.expectEqualStrings(line, line2);
    }
}

test "parseRequest：task_spawn/list/events/kill + 缺字段报错" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const s = try parseRequest(a, "{\"type\":\"task_spawn\",\"id\":1,\"name\":\"demo\"}");
    try testing.expect(s == .task_spawn);
    try testing.expectEqual(@as(u64, 1), s.task_spawn.id);
    try testing.expectEqualStrings("demo", s.task_spawn.name);
    try testing.expect(s.task_spawn.cmd == null); // cmd 缺省 → null

    const s2 = try parseRequest(a, "{\"type\":\"task_spawn\",\"id\":2,\"name\":\"demo\",\"cmd\":\"echo hi\"}");
    try testing.expectEqualStrings("echo hi", s2.task_spawn.cmd.?);
    try testing.expect(s2.task_spawn.goal == null); // goal 缺省 → null

    // goal 可选（M2.5 ⑩ 多步 plan）；类型错误 → InvalidParams
    const s3 = try parseRequest(a, "{\"type\":\"task_spawn\",\"id\":4,\"name\":\"multi\",\"goal\":\"echo one\\necho two\"}");
    try testing.expectEqualStrings("echo one\necho two", s3.task_spawn.goal.?);
    try testing.expect(s3.task_spawn.cmd == null);

    // parent_task_id 可选（阶段 3 nested wukong 嵌套归属）：缺省 → null
    try testing.expect(s.task_spawn.parent_task_id == null);
    const s4 = try parseRequest(a, "{\"type\":\"task_spawn\",\"id\":8,\"name\":\"demo\",\"parent_task_id\":7}");
    try testing.expectEqual(@as(?u64, 7), s4.task_spawn.parent_task_id);

    // mcp 可选（FR-4.3 MCP server 接入）：缺省 → null；类型错误 → InvalidParams
    try testing.expect(s.task_spawn.mcp == null);
    const s5 = try parseRequest(a, "{\"type\":\"task_spawn\",\"id\":9,\"name\":\"demo\",\"mcp\":\"mock_mcp.sh\"}");
    try testing.expectEqualStrings("mock_mcp.sh", s5.task_spawn.mcp.?);
    try testing.expectError(error.InvalidParams, parseRequest(a, "{\"type\":\"task_spawn\",\"id\":3,\"name\":\"demo\",\"mcp\":42}"));

    // brain 可选（FR-2 本地脑）：缺省 → null；置值/缺 model → null/回环
    try testing.expect(s.task_spawn.brain == null);
    try testing.expect(s.task_spawn.brain_model == null);
    const s6 = try parseRequest(a, "{\"type\":\"task_spawn\",\"id\":12,\"name\":\"demo\",\"brain\":\"http://127.0.0.1:8080/v1\",\"brain_model\":\"qwen3-4b-instruct\"}");
    try testing.expectEqualStrings("http://127.0.0.1:8080/v1", s6.task_spawn.brain.?);
    try testing.expectEqualStrings("qwen3-4b-instruct", s6.task_spawn.brain_model.?);
    const s7 = try parseRequest(a, "{\"type\":\"task_spawn\",\"id\":13,\"name\":\"demo\",\"brain\":\"http://127.0.0.1:9000\"}");
    try testing.expectEqualStrings("http://127.0.0.1:9000", s7.task_spawn.brain.?);
    try testing.expect(s7.task_spawn.brain_model == null); // model 缺省 → null
    try testing.expectError(error.InvalidParams, parseRequest(a, "{\"type\":\"task_spawn\",\"id\":3,\"name\":\"demo\",\"brain\":42}"));
    try testing.expectError(error.InvalidParams, parseRequest(a, "{\"type\":\"task_spawn\",\"id\":3,\"name\":\"demo\",\"brain_model\":42}"));

    try testing.expectError(error.InvalidParams, parseRequest(a, "{\"type\":\"task_spawn\",\"id\":3,\"name\":\"demo\",\"cmd\":42}"));
    try testing.expectError(error.InvalidParams, parseRequest(a, "{\"type\":\"task_spawn\",\"id\":3,\"name\":\"demo\",\"goal\":42}"));

    const l = try parseRequest(a, "{\"type\":\"task_list\",\"id\":2}");
    try testing.expect(l == .task_list);
    try testing.expectEqual(@as(u64, 2), l.task_list.id);

    const e = try parseRequest(a, "{\"type\":\"task_events\",\"id\":3,\"task_id\":9,\"since\":4}");
    try testing.expect(e == .task_events);
    try testing.expectEqual(@as(u64, 9), e.task_events.task_id);
    try testing.expectEqual(@as(u64, 4), e.task_events.since);

    const k = try parseRequest(a, "{\"type\":\"task_kill\",\"id\":5,\"task_id\":9}");
    try testing.expect(k == .task_kill);
    try testing.expectEqual(@as(u64, 9), k.task_kill.task_id);

    try testing.expectError(error.InvalidParams, parseRequest(a, "{\"type\":\"task_spawn\",\"id\":1}"));
    try testing.expectError(error.InvalidParams, parseRequest(a, "{\"type\":\"task_events\",\"id\":3,\"task_id\":9}"));
    try testing.expectError(error.InvalidParams, parseRequest(a, "{\"type\":\"task_kill\",\"id\":5}"));
}

test "requestLine/parseRequest 往返（task_*）" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const reqs = [_]Request{
        .{ .task_spawn = .{ .id = 1, .name = "demo", .cmd = null, .goal = null, .session_id = null, .parent_task_id = null, .mcp = null } },
        .{ .task_spawn = .{ .id = 2, .name = "demo", .cmd = "echo hi", .goal = null, .session_id = 5, .parent_task_id = 9, .mcp = "mock_mcp.sh" } },
        .{ .task_spawn = .{ .id = 10, .name = "multi", .cmd = null, .goal = "echo one\necho two", .session_id = null, .parent_task_id = null, .mcp = null } },
        .{ .task_spawn = .{ .id = 11, .name = "brain", .cmd = null, .goal = null, .session_id = null, .parent_task_id = null, .mcp = null, .brain = "http://127.0.0.1:8080/v1", .brain_model = "qwen3-4b-instruct" } },
        .{ .task_list = .{ .id = 3 } },
        .{ .task_events = .{ .id = 4, .task_id = 9, .since = 4 } },
        .{ .task_kill = .{ .id = 5, .task_id = 9 } },
        .{ .session_list = .{ .id = 6 } },
        .{ .session_create = .{ .id = 7, .name = "dev" } },
        .{ .attach = .{ .id = 8, .session_id = 5, .since = 0 } },
        .{ .detach = .{ .id = 9 } },
    };
    for (reqs) |r| {
        const line = try requestLine(a, r);
        const back = try parseRequest(a, line);
        const line2 = try requestLine(a, back);
        try testing.expectEqualStrings(line, line2);
    }
}

test "parseRequest：session_list/create/attach/detach + task_spawn session_id" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const sl = try parseRequest(a, "{\"type\":\"session_list\",\"id\":1}");
    try testing.expect(sl == .session_list);
    try testing.expectEqual(@as(u64, 1), sl.session_list.id);

    const sc = try parseRequest(a, "{\"type\":\"session_create\",\"id\":2,\"name\":\"dev\"}");
    try testing.expect(sc == .session_create);
    try testing.expectEqualStrings("dev", sc.session_create.name);

    const at = try parseRequest(a, "{\"type\":\"attach\",\"id\":3,\"session_id\":5,\"since\":7}");
    try testing.expect(at == .attach);
    try testing.expectEqual(@as(u64, 5), at.attach.session_id);
    try testing.expectEqual(@as(u64, 7), at.attach.since);

    const de = try parseRequest(a, "{\"type\":\"detach\",\"id\":4}");
    try testing.expect(de == .detach);

    // task_spawn 的 session_id 可选：缺省/显式 null → null
    const s1 = try parseRequest(a, "{\"type\":\"task_spawn\",\"id\":5,\"name\":\"demo\"}");
    try testing.expect(s1.task_spawn.session_id == null);
    const s2 = try parseRequest(a, "{\"type\":\"task_spawn\",\"id\":6,\"name\":\"demo\",\"session_id\":null}");
    try testing.expect(s2.task_spawn.session_id == null);
    const s3 = try parseRequest(a, "{\"type\":\"task_spawn\",\"id\":7,\"name\":\"demo\",\"session_id\":9}");
    try testing.expectEqual(@as(?u64, 9), s3.task_spawn.session_id);

    try testing.expectError(error.InvalidParams, parseRequest(a, "{\"type\":\"attach\",\"id\":3,\"session_id\":5}"));
    try testing.expectError(error.InvalidParams, parseRequest(a, "{\"type\":\"session_create\",\"id\":2}"));
}

test "parseResponse：session_list_ok/created/attach_ok/detach_ok/event" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const sl = try parseResponse(a, "{\"type\":\"session_list_ok\",\"id\":1,\"sessions\":[{\"session_id\":1,\"name\":\"default\",\"tasks\":2,\"events\":5}]}");
    try testing.expect(sl == .session_list_ok);
    try testing.expectEqual(@as(usize, 1), sl.session_list_ok.sessions.len);
    try testing.expectEqual(@as(u64, 1), sl.session_list_ok.sessions[0].session_id);
    try testing.expectEqualStrings("default", sl.session_list_ok.sessions[0].name);
    try testing.expectEqual(@as(u64, 2), sl.session_list_ok.sessions[0].tasks);
    try testing.expectEqual(@as(u64, 5), sl.session_list_ok.sessions[0].events);

    const cr = try parseResponse(a, "{\"type\":\"session_created\",\"id\":2,\"session_id\":3}");
    try testing.expect(cr == .session_created);
    try testing.expectEqual(@as(u64, 3), cr.session_created.session_id);

    const ao = try parseResponse(a, "{\"type\":\"attach_ok\",\"id\":3,\"session_id\":5}");
    try testing.expect(ao == .attach_ok);
    try testing.expectEqual(@as(u64, 5), ao.attach_ok.session_id);

    const do_ = try parseResponse(a, "{\"type\":\"detach_ok\",\"id\":4,\"session_id\":5}");
    try testing.expect(do_ == .detach_ok);
    try testing.expectEqual(@as(u64, 5), do_.detach_ok.session_id);

    const rd = try parseResponse(a, "{\"type\":\"replay_done\",\"id\":5,\"session_id\":5}");
    try testing.expect(rd == .replay_done);
    try testing.expectEqual(@as(u64, 5), rd.replay_done.session_id);
    try testing.expectError(error.InvalidParams, parseResponse(a, "{\"type\":\"replay_done\",\"id\":5}"));

    const ev = try parseResponse(a, "{\"type\":\"event\",\"seq\":9,\"task_id\":7,\"event\":{\"type\":\"output\",\"text\":\"hi\"}}");
    try testing.expect(ev == .event);
    try testing.expectEqual(@as(u64, 9), ev.event.seq);
    try testing.expectEqual(@as(u64, 7), ev.event.task_id);
    try testing.expectEqualStrings("output", ev.event.event.object.get("type").?.string);
    try testing.expectError(error.InvalidParams, parseResponse(a, "{\"type\":\"event\",\"seq\":1,\"task_id\":7,\"event\":42}"));
}

test "responseLine/parseResponse 往返（session/attach）" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var sessions = [_]SessionSummary{.{
        .session_id = 1,
        .name = "default",
        .tasks = 2,
        .events = 5,
    }};
    const resps = [_]Response{
        .{ .session_list_ok = .{ .id = 1, .sessions = &sessions } },
        .{ .session_created = .{ .id = 2, .session_id = 3 } },
        .{ .attach_ok = .{ .id = 3, .session_id = 5 } },
        .{ .detach_ok = .{ .id = 4, .session_id = 5 } },
        .{ .replay_done = .{ .id = 5, .session_id = 5 } },
        .{ .event = .{ .seq = 9, .task_id = 7, .event = try std.json.parseFromSliceLeaky(std.json.Value, a, "{\"type\":\"output\",\"text\":\"hi\"}", .{}) } },
    };
    for (resps) |r| {
        const line = try responseLine(a, r);
        const back = try parseResponse(a, line);
        const line2 = try responseLine(a, back);
        try testing.expectEqualStrings(line, line2);
    }
}

test "parseResponse：task_spawned/task_killed" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const sp = try parseResponse(a, "{\"type\":\"task_spawned\",\"id\":1,\"task_id\":7}");
    try testing.expect(sp == .task_spawned);
    try testing.expectEqual(@as(u64, 7), sp.task_spawned.task_id);

    const k = try parseResponse(a, "{\"type\":\"task_killed\",\"id\":2,\"task_id\":7}");
    try testing.expect(k == .task_killed);
    try testing.expectEqual(@as(u64, 7), k.task_killed.task_id);
}

test "parseResponse：task_list_ok 解析 TaskSummary" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const r = try parseResponse(a, "{\"type\":\"task_list_ok\",\"id\":1,\"tasks\":[{\"task_id\":7,\"name\":\"demo\",\"state\":\"done\",\"session_id\":1,\"pid\":1234,\"events\":3,\"exited\":true,\"drained\":true,\"parent_id\":0,\"children\":1,\"descendants\":1,\"subtree_running\":0},{\"task_id\":8,\"name\":\"x\",\"state\":\"running\",\"session_id\":2,\"pid\":-1,\"events\":0,\"exited\":false,\"drained\":false,\"parent_id\":7,\"children\":0,\"descendants\":0,\"subtree_running\":1}]}");
    try testing.expect(r == .task_list_ok);
    try testing.expectEqual(@as(usize, 2), r.task_list_ok.tasks.len);

    const t = r.task_list_ok.tasks[0];
    try testing.expectEqual(@as(u64, 7), t.task_id);
    try testing.expectEqualStrings("demo", t.name);
    try testing.expectEqualStrings("done", t.state);
    try testing.expectEqual(@as(u64, 1), t.session_id);
    try testing.expectEqual(@as(i64, 1234), t.pid);
    try testing.expectEqual(@as(u64, 3), t.events);
    try testing.expect(t.exited);
    try testing.expect(t.drained);
    try testing.expectEqual(@as(u64, 0), t.parent_id);
    try testing.expectEqual(@as(u64, 1), t.children);
    try testing.expectEqual(@as(u64, 1), t.descendants);
    try testing.expectEqual(@as(u64, 0), t.subtree_running);

    const t2 = r.task_list_ok.tasks[1];
    try testing.expectEqual(@as(u64, 2), t2.session_id);
    try testing.expectEqual(@as(i64, -1), t2.pid);
    try testing.expect(!t2.exited);
    try testing.expect(!t2.drained);
    try testing.expectEqual(@as(u64, 7), t2.parent_id);
    try testing.expectEqual(@as(u64, 1), t2.subtree_running);

    // 记账字段缺失 → InvalidParams（children/descendants/subtree_running 必填，
    // parent_id 缺省兜底 0 已在上面 r 中覆盖）。
    try testing.expectError(error.InvalidParams, parseResponse(a, "{\"type\":\"task_list_ok\",\"id\":1,\"tasks\":[{\"task_id\":1,\"name\":\"a\",\"state\":\"done\",\"session_id\":1,\"pid\":1,\"events\":0,\"exited\":true,\"drained\":true,\"parent_id\":0}]}"));
}

test "parseResponse：task_events_ok 解析 EventView" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const r = try parseResponse(a, "{\"type\":\"task_events_ok\",\"id\":2,\"task_id\":7,\"events\":[{\"seq\":1,\"event\":{\"type\":\"thinking\",\"text\":\"理解用户意图\"}}]}");
    try testing.expect(r == .task_events_ok);
    try testing.expectEqual(@as(u64, 7), r.task_events_ok.task_id);
    try testing.expectEqual(@as(usize, 1), r.task_events_ok.events.len);
    try testing.expectEqual(@as(u64, 1), r.task_events_ok.events[0].seq);
    try testing.expectEqualStrings("thinking", r.task_events_ok.events[0].event.object.get("type").?.string);
    try testing.expectEqualStrings("理解用户意图", r.task_events_ok.events[0].event.object.get("text").?.string);
}

test "responseLine/parseResponse 往返（task_*）" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var tasks = [_]TaskSummary{.{
        .task_id = 7,
        .name = "demo",
        .state = "running",
        .session_id = 1,
        .pid = 1234,
        .events = 2,
        .exited = false,
        .drained = false,
        .parent_id = 0,
        .children = 0,
        .descendants = 0,
        .subtree_running = 0,
    }};
    var events = [_]EventView{.{
        .seq = 1,
        .event = try std.json.parseFromSliceLeaky(std.json.Value, a, "{\"type\":\"thinking\",\"text\":\"x\"}", .{}),
    }};
    const resps = [_]Response{
        .{ .task_spawned = .{ .id = 1, .task_id = 7 } },
        .{ .task_list_ok = .{ .id = 2, .tasks = &tasks } },
        .{ .task_events_ok = .{ .id = 3, .task_id = 7, .events = &events } },
        .{ .task_killed = .{ .id = 4, .task_id = 7 } },
    };
    for (resps) |r| {
        const line = try responseLine(a, r);
        const back = try parseResponse(a, line);
        const line2 = try responseLine(a, back);
        try testing.expectEqualStrings(line, line2);
    }
}
