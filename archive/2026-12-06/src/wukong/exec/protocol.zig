// haomao JSONL 执行协议——纯协议层（规范：docs/JSONL执行协议.md v0）
//
// 职责：请求解析 + 事件序列化 + 死因/信号术语映射。无 IO、无副作用，
// 单测全覆盖。executor 与 main 依赖本模块；协议语义单一来源——
// wukong 进程内执行路径未来复用同一套类型与映射（产品方向 6.5）。

const std = @import("std");

pub const protocol_version: u32 = 1;
pub const server_version = "0.1.0";
pub const max_request_bytes: usize = 1024 * 1024; // 请求行长上限（§2）
pub const max_chunk_bytes: usize = 64 * 1024; // output 帧载荷上限（§2）
pub const default_grace_ms: u32 = 2000; // 升级击杀 TERM 宽限（§5）

/// 解析失败分类（§9）：ParseError → 协议级（退出码 2）；
/// 其余 → 请求级 error 事件，协议继续。
pub const Error = error{
    ParseError,
    UnknownMethod,
    InvalidParams,
    UnsupportedFeature,
    OutOfMemory,
};

/// 驱动方可请求转发的信号（§8.3；Windows M1 不支持转发）。
pub const Sig = enum {
    TERM,
    KILL,
    INT,
    HUP,
    QUIT,
    USR1,
    USR2,

    pub fn fromName(s: []const u8) ?Sig {
        inline for (@typeInfo(Sig).@"enum".field_names) |fname| {
            if (std.mem.eql(u8, s, fname[0..])) return @field(Sig, fname[0..]);
        }
        return null;
    }

    pub fn name(self: Sig) []const u8 {
        return switch (self) {
            .TERM => "SIGTERM",
            .KILL => "SIGKILL",
            .INT => "SIGINT",
            .HUP => "SIGHUP",
            .QUIT => "SIGQUIT",
            .USR1 => "SIGUSR1",
            .USR2 => "SIGUSR2",
        };
    }

    /// posix 侧枚举值（Linux x86_64）——executor 转发用
    pub fn posixNumber(self: Sig) u8 {
        return switch (self) {
            .HUP => 1,
            .INT => 2,
            .QUIT => 3,
            .KILL => 9,
            .USR1 => 10,
            .USR2 => 12,
            .TERM => 15,
        };
    }

    /// posix 信号号 → Sig（signaled 回执 / term 映射共用）；未知 → null
    pub fn sigFromNumber(n: u8) ?Sig {
        return switch (n) {
            1 => .HUP,
            2 => .INT,
            3 => .QUIT,
            9 => .KILL,
            10 => .USR1,
            12 => .USR2,
            15 => .TERM,
            else => null,
        };
    }
};

pub const EnvPair = struct { key: []const u8, value: []const u8 };

/// execute 帧的 pty 对象（FR-5.2）：请求终端语义任务。cols/rows 缺省 80×24。
pub const PtyOpts = struct {
    cols: u16 = 80,
    rows: u16 = 24,
};

pub const Execute = struct {
    id: u64,
    argv: []const []const u8,
    cwd: ?[]const u8 = null,
    env: []const EnvPair = &.{},
    /// 已解码字节（stdin_encoding 在解析期处理完）
    stdin_data: ?[]const u8 = null,
    timeout_ms: ?u32 = null,
    grace_ms: u32 = default_grace_ms,
    /// 终端语义 opt-in：非 null → 建 pty（slave 作子进程 0/1/2，master 桥接
    /// stdin/resize/output 帧）；null → 默认 pipe（回归面，§5）。
    pty: ?PtyOpts = null,
};

pub const Request = union(enum) {
    hello: struct { protocol_version: u32 },
    ping: struct { id: u64 },
    execute: Execute,
    signal: struct { id: u64, sig: Sig },
    /// 流式 stdin 帧（FR-5.2）：仅 pty 任务合法——写 master 输入队列。
    stdin: struct { id: u64, data: []const u8 },
    /// resize 帧（FR-5.2）：仅 pty 任务合法——TIOCSWINSZ 到 master。
    resize: struct { id: u64, cols: u16, rows: u16 },
    shutdown: struct { id: u64 },
};

/// 服务端 → 驱动方帧（驱动方 parseResponse 的目标，§2 事件表）。
/// 字段镜像服务端序列化产物：started.pid 为进程号（usize）；
/// output.data 已按 encoding 解码为原始字节。
pub const Response = union(enum) {
    hello_ok: struct { protocol_version: u32, server_version: []const u8 },
    pong: struct { id: u64 },
    started: struct { id: u64, pid: usize },
    output: struct { id: u64, stream: []const u8, data: []const u8 },
    exited: struct { id: u64, term: TermInfo, kill_reason: ?KillReason, duration_ms: u64 },
    signaled: struct { id: u64, sig: Sig },
    shutdown_ack: struct { id: u64 },
    @"error": struct { id: ?u64, code: []const u8, message: []const u8 },
};

/// term 结构化死因（§8.1）。signaled 携带跨平台信号名；
/// 未知信号号 → "SIG<n>"（Windows 致死归一在 executor 映射层完成）。
pub const TermInfo = union(enum) {
    exited: u32,
    signaled: []const u8,
    stopped,
    unknown,
};

pub fn termInfo(a: std.mem.Allocator, t: std.process.Child.Term) TermInfo {
    return switch (t) {
        .exited => |code| .{ .exited = @intCast(code) },
        .signal => |sig| blk: {
            const n: u8 = @intCast(@intFromEnum(sig) & 0xff);
            if (Sig.sigFromNumber(n)) |k| break :blk .{ .signaled = k.name() };
            break :blk .{ .signaled = std.fmt.allocPrint(a, "SIG{d}", .{n}) catch "SIGUNKNOWN" };
        },
        .stopped => .stopped,
        .unknown => .unknown,
    };
}

/// 击杀原因（§8.2）；自然死亡为 null。
pub const KillReason = enum {
    timeout,
    driver,
    driver_gone,
    resource_limit,

    pub fn str(self: KillReason) []const u8 {
        return @tagName(self);
    }
};

// ============================================================
// 请求解析
// ============================================================

pub fn parse(a: std.mem.Allocator, line: []const u8) Error!Request {
    const value = std.json.parseFromSliceLeaky(std.json.Value, a, line, .{}) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.ParseError, // 非法 JSON → 协议级
    };
    if (value != .object) return error.ParseError;
    const obj = value.object;

    const type_val = obj.get("type") orelse return error.InvalidParams;
    if (type_val != .string) return error.InvalidParams;
    const type_name = type_val.string;

    if (std.mem.eql(u8, type_name, "hello")) {
        const v = obj.get("protocol_version") orelse return error.InvalidParams;
        if (v != .integer or v.integer < 0 or v.integer > std.math.maxInt(u32)) return error.InvalidParams;
        return .{ .hello = .{ .protocol_version = @intCast(v.integer) } };
    }
    if (std.mem.eql(u8, type_name, "ping")) {
        return .{ .ping = .{ .id = try reqId(obj) } };
    }
    if (std.mem.eql(u8, type_name, "shutdown")) {
        return .{ .shutdown = .{ .id = try reqId(obj) } };
    }
    if (std.mem.eql(u8, type_name, "signal")) {
        const sig_val = obj.get("sig") orelse return error.InvalidParams;
        if (sig_val != .string) return error.InvalidParams;
        const sig = Sig.fromName(sig_val.string) orelse return error.InvalidParams;
        if (obj.get("scope")) |s| {
            if (s != .string or !std.mem.eql(u8, s.string, "tree")) return error.InvalidParams; // M1 只接受缺省/tree（§8.3）
        }
        return .{ .signal = .{ .id = try reqId(obj), .sig = sig } };
    }
    if (std.mem.eql(u8, type_name, "execute")) {
        return .{ .execute = try parseExecute(a, obj) };
    }
    if (std.mem.eql(u8, type_name, "stdin")) {
        const data_v = obj.get("data") orelse return error.InvalidParams;
        if (data_v != .string) return error.InvalidParams;
        return .{ .stdin = .{ .id = try reqId(obj), .data = data_v.string } };
    }
    if (std.mem.eql(u8, type_name, "resize")) {
        return .{ .resize = .{
            .id = try reqId(obj),
            .cols = try intField(obj.get("cols") orelse return error.InvalidParams, u16),
            .rows = try intField(obj.get("rows") orelse return error.InvalidParams, u16),
        } };
    }
    return error.UnknownMethod;
}

fn reqId(obj: std.json.ObjectMap) Error!u64 {
    const v = obj.get("id") orelse return error.InvalidParams;
    if (v != .integer or v.integer < 0) return error.InvalidParams;
    return @intCast(v.integer);
}

/// JSON 整数 → 无符号整数，带符号/范围检查。
fn intField(v: std.json.Value, comptime T: type) Error!T {
    if (v != .integer or v.integer < 0 or v.integer > std.math.maxInt(T)) return error.InvalidParams;
    return @intCast(v.integer);
}

fn parseExecute(a: std.mem.Allocator, obj: std.json.ObjectMap) Error!Execute {
    var req: Execute = .{ .id = try reqId(obj), .argv = &.{} };

    const argv_val = obj.get("argv") orelse return error.InvalidParams;
    if (argv_val != .array or argv_val.array.items.len == 0) return error.InvalidParams;
    var argv = try a.alloc([]const u8, argv_val.array.items.len);
    for (argv_val.array.items, 0..) |item, i| {
        if (item != .string) return error.InvalidParams;
        argv[i] = item.string;
    }
    req.argv = argv;

    if (obj.get("cwd")) |v| {
        if (v != .string) return error.InvalidParams;
        req.cwd = v.string;
    }
    if (obj.get("env")) |v| {
        if (v != .object) return error.InvalidParams;
        var pairs = try a.alloc(EnvPair, v.object.count());
        var it = v.object.iterator();
        var i: usize = 0;
        while (it.next()) |e| {
            if (e.value_ptr.* != .string) return error.InvalidParams;
            pairs[i] = .{ .key = e.key_ptr.*, .value = e.value_ptr.string };
            i += 1;
        }
        req.env = pairs;
    }
    if (obj.get("stdin_encoding")) |v| {
        if (v != .string) return error.InvalidParams;
        if (!std.mem.eql(u8, v.string, "utf8") and !std.mem.eql(u8, v.string, "base64"))
            return error.InvalidParams;
        if (std.mem.eql(u8, v.string, "base64")) {
            const data = obj.get("stdin_data") orelse return error.InvalidParams;
            if (data != .string) return error.InvalidParams;
            req.stdin_data = try b64Decode(a, data.string);
        }
    }
    if (req.stdin_data == null) {
        if (obj.get("stdin_data")) |v| {
            if (v != .string) return error.InvalidParams;
            req.stdin_data = v.string;
        }
    }
    if (obj.get("timeout_ms")) |v| {
        if (v != .integer or v.integer <= 0 or v.integer > std.math.maxInt(u32)) return error.InvalidParams;
        req.timeout_ms = @intCast(v.integer);
    }
    if (obj.get("grace_ms")) |v| {
        if (v != .integer or v.integer < 0 or v.integer > std.math.maxInt(u32)) return error.InvalidParams;
        req.grace_ms = @intCast(v.integer);
    }
    // pty opt-in（FR-5.2）：{cols, rows} 对象；缺省 80×24。
    if (obj.get("pty")) |v| {
        if (v != .object) return error.InvalidParams;
        var opts: PtyOpts = .{};
        if (v.object.get("cols")) |c| opts.cols = try intField(c, u16);
        if (v.object.get("rows")) |r| opts.rows = try intField(r, u16);
        req.pty = opts;
    }
    // 保留字段：非 null → unsupported_feature，任务不启动（§4）
    if (obj.get("limits")) |v| {
        if (v != .null) return error.UnsupportedFeature;
    }
    return req;
}

fn b64Decode(a: std.mem.Allocator, s: []const u8) Error![]u8 {
    const dec = std.base64.standard.Decoder;
    const n = dec.calcSizeForSlice(s) catch return error.InvalidParams;
    const out = try a.alloc(u8, n);
    dec.decode(out, s) catch return error.InvalidParams;
    return out;
}

// ============================================================
// 请求序列化 + 响应解析（驱动方——wukong 实例经 JSONL 驱动 haomao）
// ============================================================

pub fn requestLine(a: std.mem.Allocator, req: Request) ![]u8 {
    return switch (req) {
        .hello => |h| std.json.Stringify.valueAlloc(a, .{
            .type = "hello",
            .protocol_version = h.protocol_version,
        }, SO),
        .ping => |p| std.json.Stringify.valueAlloc(a, .{ .type = "ping", .id = p.id }, SO),
        .execute => |e| blk: {
            // env 是 key→value 对象（非 EnvPair 数组），故手工组装后 Stringify
            var obj: std.json.ObjectMap = .empty;
            try obj.put(a, "type", .{ .string = "execute" });
            try obj.put(a, "id", .{ .integer = @intCast(e.id) });
            // std.json.Array 是 managed ArrayList（无 .empty，用 .init(a)）
            var argv: std.json.Array = .init(a);
            for (e.argv) |arg| try argv.append(.{ .string = arg });
            try obj.put(a, "argv", .{ .array = argv });
            if (e.cwd) |cwd| try obj.put(a, "cwd", .{ .string = cwd });
            if (e.env.len > 0) {
                var env: std.json.ObjectMap = .empty;
                for (e.env) |p| try env.put(a, p.key, .{ .string = p.value });
                try obj.put(a, "env", .{ .object = env });
            }
            if (e.stdin_data) |data| try obj.put(a, "stdin_data", .{ .string = data });
            if (e.timeout_ms) |t| try obj.put(a, "timeout_ms", .{ .integer = t });
            try obj.put(a, "grace_ms", .{ .integer = e.grace_ms });
            if (e.pty) |p| try obj.put(a, "pty", .{ .object = try ptyObj(a, p) });
            // 包成 Value 走 jsonStringify（直接传裸 ObjectMap 会让 Stringify
            // 序列化 HashMap 内部结构，见 Value.jsonStringify 的 .object 分支）
            break :blk std.json.Stringify.valueAlloc(a, std.json.Value{ .object = obj }, SO);
        },
        .signal => |s| std.json.Stringify.valueAlloc(a, .{
            // 请求侧信号名是裸枚举名（"TERM"），与 name() 的 "SIGTERM" 不同
            .type = "signal",
            .id = s.id,
            .sig = @tagName(s.sig),
        }, SO),
        .stdin => |st| std.json.Stringify.valueAlloc(a, .{
            .type = "stdin",
            .id = st.id,
            .data = st.data,
        }, SO),
        .resize => |rz| std.json.Stringify.valueAlloc(a, .{
            .type = "resize",
            .id = rz.id,
            .cols = rz.cols,
            .rows = rz.rows,
        }, SO),
        .shutdown => |s| std.json.Stringify.valueAlloc(a, .{ .type = "shutdown", .id = s.id }, SO),
    };
}

/// pty 对象序列化（execute.requestLine 辅助）。
fn ptyObj(a: std.mem.Allocator, p: PtyOpts) std.mem.Allocator.Error!std.json.ObjectMap {
    var obj: std.json.ObjectMap = .empty;
    try obj.put(a, "cols", .{ .integer = p.cols });
    try obj.put(a, "rows", .{ .integer = p.rows });
    return obj;
}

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
        const sv = obj.get("server_version") orelse return error.InvalidParams;
        if (sv != .string) return error.InvalidParams;
        return .{ .hello_ok = .{
            .protocol_version = try intField(obj.get("protocol_version") orelse return error.InvalidParams, u32),
            .server_version = sv.string,
        } };
    }
    if (std.mem.eql(u8, type_name, "pong")) {
        return .{ .pong = .{ .id = try reqId(obj) } };
    }
    if (std.mem.eql(u8, type_name, "started")) {
        const pid_v = obj.get("pid") orelse return error.InvalidParams;
        if (pid_v != .integer or pid_v.integer < 0) return error.InvalidParams;
        return .{ .started = .{ .id = try reqId(obj), .pid = @intCast(pid_v.integer) } };
    }
    if (std.mem.eql(u8, type_name, "output")) {
        const stream = obj.get("stream") orelse return error.InvalidParams;
        if (stream != .string) return error.InvalidParams;
        const data_v = obj.get("data") orelse return error.InvalidParams;
        if (data_v != .string) return error.InvalidParams;
        var data: []const u8 = data_v.string;
        if (obj.get("encoding")) |enc| {
            if (enc != .string or !std.mem.eql(u8, enc.string, "base64")) return error.InvalidParams;
            data = try b64Decode(a, data_v.string);
        }
        return .{ .output = .{ .id = try reqId(obj), .stream = stream.string, .data = data } };
    }
    if (std.mem.eql(u8, type_name, "exited")) {
        return .{ .exited = .{
            .id = try reqId(obj),
            .term = try parseTerm(obj),
            .kill_reason = try parseKillReason(obj),
            .duration_ms = try intField(obj.get("duration_ms") orelse return error.InvalidParams, u64),
        } };
    }
    if (std.mem.eql(u8, type_name, "signaled")) {
        const sig_v = obj.get("sig") orelse return error.InvalidParams;
        if (sig_v != .string) return error.InvalidParams;
        // signaled 帧的信号名是 name() 产物（"SIGTERM"）；fromName 匹配裸枚举名
        return .{ .signaled = .{ .id = try reqId(obj), .sig = sigFromName(sig_v.string) orelse return error.InvalidParams } };
    }
    if (std.mem.eql(u8, type_name, "shutdown_ack")) {
        return .{ .shutdown_ack = .{ .id = try reqId(obj) } };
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

/// term 子对象 → TermInfo（kind/字段按 §8.1 事件表）。
fn parseTerm(obj: std.json.ObjectMap) Error!TermInfo {
    const t = obj.get("term") orelse return error.InvalidParams;
    if (t != .object) return error.InvalidParams;
    const to = t.object;
    const kind = to.get("kind") orelse return error.InvalidParams;
    if (kind != .string) return error.InvalidParams;
    if (std.mem.eql(u8, kind.string, "exited")) {
        return .{ .exited = try intField(to.get("code") orelse return error.InvalidParams, u32) };
    }
    if (std.mem.eql(u8, kind.string, "signaled")) {
        const s = to.get("signal") orelse return error.InvalidParams;
        if (s != .string) return error.InvalidParams;
        return .{ .signaled = s.string };
    }
    if (std.mem.eql(u8, kind.string, "stopped")) return .stopped;
    if (std.mem.eql(u8, kind.string, "unknown")) return .unknown;
    return error.InvalidParams;
}

/// 信号名（带/不带 "SIG" 前缀）→ Sig；无法识别 → null。
/// 兼容 signaled 帧的 name() 产物（"SIGTERM"）与 signal 请求的裸名（"TERM"）。
fn sigFromName(s: []const u8) ?Sig {
    if (std.mem.startsWith(u8, s, "SIG")) return Sig.fromName(s[3..]);
    return Sig.fromName(s);
}

/// kill_reason（可选字符串，§8.2）；缺省/null → null。
fn parseKillReason(obj: std.json.ObjectMap) Error!?KillReason {
    const v = obj.get("kill_reason") orelse return null;
    if (v == .null) return null;
    if (v != .string) return error.InvalidParams;
    if (std.mem.eql(u8, v.string, "timeout")) return .timeout;
    if (std.mem.eql(u8, v.string, "driver")) return .driver;
    if (std.mem.eql(u8, v.string, "driver_gone")) return .driver_gone;
    if (std.mem.eql(u8, v.string, "resource_limit")) return .resource_limit;
    return error.InvalidParams;
}

// ============================================================
// 事件序列化（stdout 帧）
// ============================================================

const SO = std.json.Stringify.Options{ .emit_null_optional_fields = false };

pub fn helloOk(a: std.mem.Allocator) ![]u8 {
    return std.json.Stringify.valueAlloc(a, .{
        .type = "hello_ok",
        .protocol_version = protocol_version,
        .server_version = server_version,
    }, SO);
}

pub fn pong(a: std.mem.Allocator, id: u64) ![]u8 {
    return std.json.Stringify.valueAlloc(a, .{ .type = "pong", .id = id }, SO);
}

pub fn started(a: std.mem.Allocator, id: u64, pid: usize) ![]u8 {
    return std.json.Stringify.valueAlloc(a, .{ .type = "started", .id = id, .pid = pid }, SO);
}

/// output 帧：块内含非法 UTF-8 时整块 base64（§6）
pub fn output(a: std.mem.Allocator, id: u64, stream: []const u8, data: []const u8) ![]u8 {
    if (std.unicode.utf8ValidateSlice(data)) {
        return std.json.Stringify.valueAlloc(a, .{
            .type = "output",
            .id = id,
            .stream = stream,
            .data = data,
        }, SO);
    }
    const enc = std.base64.standard.Encoder;
    const b64 = try a.alloc(u8, enc.calcSize(data.len));
    _ = enc.encode(b64, data);
    return std.json.Stringify.valueAlloc(a, .{
        .type = "output",
        .id = id,
        .stream = stream,
        .data = b64,
        .encoding = "base64",
    }, SO);
}

pub fn exited(
    a: std.mem.Allocator,
    id: u64,
    term: TermInfo,
    kill_reason: ?KillReason,
    duration_ms: u64,
) ![]u8 {
    const kr: ?[]const u8 = if (kill_reason) |k| k.str() else null;
    switch (term) {
        .exited => |code| return std.json.Stringify.valueAlloc(a, .{
            .type = "exited",
            .id = id,
            .term = .{ .kind = "exited", .code = code },
            .kill_reason = kr,
            .duration_ms = duration_ms,
        }, SO),
        .signaled => |sig_name| return std.json.Stringify.valueAlloc(a, .{
            .type = "exited",
            .id = id,
            .term = .{ .kind = "signaled", .signal = sig_name },
            .kill_reason = kr,
            .duration_ms = duration_ms,
        }, SO),
        .stopped => return std.json.Stringify.valueAlloc(a, .{
            .type = "exited",
            .id = id,
            .term = .{ .kind = "stopped" },
            .kill_reason = kr,
            .duration_ms = duration_ms,
        }, SO),
        .unknown => return std.json.Stringify.valueAlloc(a, .{
            .type = "exited",
            .id = id,
            .term = .{ .kind = "unknown" },
            .kill_reason = kr,
            .duration_ms = duration_ms,
        }, SO),
    }
}

pub fn signaled(a: std.mem.Allocator, id: u64, sig: Sig) ![]u8 {
    return std.json.Stringify.valueAlloc(a, .{
        .type = "signaled",
        .id = id,
        .sig = sig.name(),
    }, SO);
}

pub fn err(
    a: std.mem.Allocator,
    id: ?u64,
    code: []const u8,
    message: []const u8,
) ![]u8 {
    return std.json.Stringify.valueAlloc(a, .{
        .type = "error",
        .id = id,
        .code = code,
        .message = message,
    }, SO);
}

pub fn shutdownAck(a: std.mem.Allocator, id: u64) ![]u8 {
    return std.json.Stringify.valueAlloc(a, .{ .type = "shutdown_ack", .id = id }, SO);
}

// ============================================================
// 测试
// ============================================================

const testing = std.testing;

// parse 用 parseFromSliceLeaky 分配（argv/env/stdin_data 切片指向解析产物），
// 测试一律走 per-test arena 整体回收。
fn parseOk(a: std.mem.Allocator, line: []const u8) !Request {
    return parse(a, line);
}

test "parse：hello 版本号" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const r = try parseOk(arena.allocator(), "{\"type\":\"hello\",\"protocol_version\":1}");
    try testing.expect(r == .hello);
    try testing.expectEqual(@as(u32, 1), r.hello.protocol_version);
}

test "parse：execute 全字段 + 未知字段忽略" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const r = try parseOk(arena.allocator(),
        \\{"type":"execute","id":7,"argv":["bash","-lc","make"],"cwd":"/src",
        \\ "env":{"LANG":"C"},"stdin_data":"aGk=","stdin_encoding":"base64",
        \\ "timeout_ms":3000,"grace_ms":500,"future_field":{"x":1}}
    );
    const e = r.execute;
    try testing.expectEqual(@as(u64, 7), e.id);
    try testing.expectEqual(@as(usize, 3), e.argv.len);
    try testing.expectEqualStrings("/src", e.cwd.?);
    try testing.expectEqual(@as(usize, 1), e.env.len);
    try testing.expectEqualStrings("LANG", e.env[0].key);
    try testing.expectEqualStrings("hi", e.stdin_data.?); // base64 已解码
    try testing.expectEqual(@as(u32, 3000), e.timeout_ms.?);
    try testing.expectEqual(@as(u32, 500), e.grace_ms);
}

test "parse：execute 默认值" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const r = try parseOk(arena.allocator(), "{\"type\":\"execute\",\"id\":1,\"argv\":[\"ls\"]}");
    try testing.expect(r.execute.cwd == null);
    try testing.expect(r.execute.stdin_data == null);
    try testing.expect(r.execute.timeout_ms == null);
    try testing.expectEqual(default_grace_ms, r.execute.grace_ms);
    try testing.expect(r.execute.pty == null); // 缺省非 pty（pipe 回归面）
}

test "parse：execute pty 对象（全字段 + 缺省 + 非法）" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const r = try parseOk(a, "{\"type\":\"execute\",\"id\":1,\"argv\":[\"ls\"],\"pty\":{\"cols\":132,\"rows\":43}}");
    const p = r.execute.pty.?;
    try testing.expectEqual(@as(u16, 132), p.cols);
    try testing.expectEqual(@as(u16, 43), p.rows);

    const r2 = try parseOk(a, "{\"type\":\"execute\",\"id\":1,\"argv\":[\"ls\"],\"pty\":{}}");
    try testing.expectEqual(@as(u16, 80), r2.execute.pty.?.cols);
    try testing.expectEqual(@as(u16, 24), r2.execute.pty.?.rows);

    try testing.expectError(error.InvalidParams, parseOk(a, "{\"type\":\"execute\",\"id\":1,\"argv\":[\"ls\"],\"pty\":[1]}"));
    try testing.expectError(error.InvalidParams, parseOk(a, "{\"type\":\"execute\",\"id\":1,\"argv\":[\"ls\"],\"pty\":{\"cols\":-1}}"));
}

test "parse：stdin / resize 帧" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const st = try parseOk(a, "{\"type\":\"stdin\",\"id\":5,\"data\":\"hello\"}");
    try testing.expect(st == .stdin);
    try testing.expectEqual(@as(u64, 5), st.stdin.id);
    try testing.expectEqualStrings("hello", st.stdin.data);

    const rz = try parseOk(a, "{\"type\":\"resize\",\"id\":5,\"cols\":200,\"rows\":50}");
    try testing.expect(rz == .resize);
    try testing.expectEqual(@as(u16, 200), rz.resize.cols);
    try testing.expectEqual(@as(u16, 50), rz.resize.rows);

    try testing.expectError(error.InvalidParams, parseOk(a, "{\"type\":\"stdin\",\"id\":5}")); // 缺 data
    try testing.expectError(error.InvalidParams, parseOk(a, "{\"type\":\"resize\",\"id\":5,\"cols\":200}")); // 缺 rows
}

test "parse：signal 合法/非法" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const r = try parseOk(a, "{\"type\":\"signal\",\"id\":2,\"sig\":\"TERM\"}");
    try testing.expectEqual(Sig.TERM, r.signal.sig);
    // scope 缺省与 "tree" 均合法（M1 只接受这两种，§8.3）
    const r2 = try parseOk(a, "{\"type\":\"signal\",\"id\":2,\"sig\":\"TERM\",\"scope\":\"tree\"}");
    try testing.expectEqual(Sig.TERM, r2.signal.sig);
    try testing.expectError(error.InvalidParams, parseOk(a, "{\"type\":\"signal\",\"id\":2,\"sig\":\"BANANA\"}"));
    try testing.expectError(error.InvalidParams, parseOk(a, "{\"type\":\"signal\",\"id\":2,\"sig\":\"TERM\",\"scope\":\"process\"}"));
}

test "parse：错误分类" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try testing.expectError(error.ParseError, parseOk(a, "not json"));
    try testing.expectError(error.UnknownMethod, parseOk(a, "{\"type\":\"teleport\"}"));
    try testing.expectError(error.InvalidParams, parseOk(a, "{\"type\":\"execute\",\"id\":1}")); // 缺 argv
    try testing.expectError(error.InvalidParams, parseOk(a, "{\"type\":\"execute\",\"id\":1,\"argv\":[]}")); // 空 argv
    try testing.expectError(error.UnsupportedFeature, parseOk(a, "{\"type\":\"execute\",\"id\":1,\"argv\":[\"ls\"],\"limits\":{}}"));
    try testing.expectError(error.InvalidParams, parseOk(a, "{\"type\":\"execute\",\"id\":1,\"argv\":[\"ls\"],\"stdin_data\":\"!!!\",\"stdin_encoding\":\"base64\"}"));
    try testing.expectError(error.InvalidParams, parseOk(a, "{\"type\":\"ping\"}")); // 缺 id
}

test "output：utf8 直通 / 非法字节整块 base64" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const t1 = try output(a, 1, "stdout", "ok\n");
    try testing.expect(std.mem.indexOf(u8, t1, "\"encoding\"") == null);

    const t2 = try output(a, 1, "stdout", "\xff\xfe");
    try testing.expect(std.mem.indexOf(u8, t2, "\"encoding\":\"base64\"") != null);
    // 解码回原字节
    const dec = std.base64.standard.Decoder;
    const v = try std.json.parseFromSliceLeaky(std.json.Value, a, t2, .{});
    const data = v.object.get("data").?.string;
    const n = try dec.calcSizeForSlice(data);
    const raw = try a.alloc(u8, n);
    try dec.decode(raw, data);
    try testing.expectEqualSlices(u8, "\xff\xfe", raw);
}

test "exited：四种 term 形态 + kill_reason 缺省/存在" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const t1 = try exited(a, 1, .{ .exited = 0 }, null, 12);
    try testing.expect(std.mem.indexOf(u8, t1, "\"kind\":\"exited\",\"code\":0") != null);
    try testing.expect(std.mem.indexOf(u8, t1, "kill_reason") == null);

    const t2 = try exited(a, 1, .{ .signaled = "SIGKILL" }, .timeout, 99);
    try testing.expect(std.mem.indexOf(u8, t2, "\"kind\":\"signaled\",\"signal\":\"SIGKILL\"") != null);
    try testing.expect(std.mem.indexOf(u8, t2, "\"kill_reason\":\"timeout\"") != null);

    const t3 = try exited(a, 1, .stopped, null, 1);
    try testing.expect(std.mem.indexOf(u8, t3, "\"kind\":\"stopped\"") != null);
    const t4 = try exited(a, 1, .unknown, null, 1);
    try testing.expect(std.mem.indexOf(u8, t4, "\"kind\":\"unknown\"") != null);
}

test "termInfo：Term → TermInfo 映射" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const t1 = termInfo(a, .{ .exited = 3 });
    try testing.expectEqual(@as(u32, 3), t1.exited);
    const t2 = termInfo(a, .{ .signal = @enumFromInt(9) });
    try testing.expectEqualStrings("SIGKILL", t2.signaled);
    const t3 = termInfo(a, .{ .signal = @enumFromInt(33) }); // 未列信号 → SIG<n>
    try testing.expectEqualStrings("SIG33", t3.signaled);
}

test "requestLine：hello/ping/shutdown/signal" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const h = try requestLine(a, .{ .hello = .{ .protocol_version = 1 } });
    try testing.expectEqualStrings("{\"type\":\"hello\",\"protocol_version\":1}", h);

    const p = try requestLine(a, .{ .ping = .{ .id = 3 } });
    try testing.expectEqualStrings("{\"type\":\"ping\",\"id\":3}", p);

    const sd = try requestLine(a, .{ .shutdown = .{ .id = 4 } });
    try testing.expectEqualStrings("{\"type\":\"shutdown\",\"id\":4}", sd);

    // 请求侧信号名是裸枚举名（驱动方发 "TERM"），与 name() 的 "SIGTERM" 区分
    const g = try requestLine(a, .{ .signal = .{ .id = 5, .sig = .TERM } });
    try testing.expectEqualStrings("{\"type\":\"signal\",\"id\":5,\"sig\":\"TERM\"}", g);
}

test "requestLine：execute 全字段 → parse 往返" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const argv = [_][]const u8{ "/bin/bash", "-lc", "echo hi" };
    const env = [_]EnvPair{.{ .key = "LANG", .value = "C" }};
    const line = try requestLine(a, .{ .execute = .{
        .id = 7,
        .argv = &argv,
        .cwd = "/src",
        .env = &env,
        .stdin_data = "hi",
        .timeout_ms = 3000,
        .grace_ms = 500,
    } });
    const back = try parse(a, line);
    try testing.expect(back == .execute);
    const e = back.execute;
    try testing.expectEqual(@as(u64, 7), e.id);
    try testing.expectEqual(@as(usize, 3), e.argv.len);
    try testing.expectEqualStrings("/bin/bash", e.argv[0]);
    try testing.expectEqualStrings("/src", e.cwd.?);
    try testing.expectEqual(@as(usize, 1), e.env.len);
    try testing.expectEqualStrings("LANG", e.env[0].key);
    try testing.expectEqualStrings("hi", e.stdin_data.?);
    try testing.expectEqual(@as(u32, 3000), e.timeout_ms.?);
    try testing.expectEqual(@as(u32, 500), e.grace_ms);
}

test "requestLine：execute pty 往返 + stdin/resize 序列化" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const argv = [_][]const u8{ "/bin/bash", "-lc", "top" };
    const line = try requestLine(a, .{ .execute = .{
        .id = 7,
        .argv = &argv,
        .pty = .{ .cols = 132, .rows = 43 },
    } });
    const back = try parse(a, line);
    const p = back.execute.pty.?;
    try testing.expectEqual(@as(u16, 132), p.cols);
    try testing.expectEqual(@as(u16, 43), p.rows);

    const st = try requestLine(a, .{ .stdin = .{ .id = 7, .data = "hi" } });
    try testing.expectEqualStrings("{\"type\":\"stdin\",\"id\":7,\"data\":\"hi\"}", st);

    const rz = try requestLine(a, .{ .resize = .{ .id = 7, .cols = 200, .rows = 50 } });
    try testing.expectEqualStrings("{\"type\":\"resize\",\"id\":7,\"cols\":200,\"rows\":50}", rz);
}

test "requestLine：execute argv 含特殊字符转义往返" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const cmd = "echo \"hi 你好\"\nprintf '\\x41'; true";
    const argv = [_][]const u8{ "/bin/bash", "-lc", cmd };
    const line = try requestLine(a, .{ .execute = .{ .id = 1, .argv = &argv } });
    const back = try parse(a, line);
    try testing.expectEqualStrings(cmd, back.execute.argv[2]);
}

test "parseResponse：hello_ok/pong/started/output/shutdown_ack/signaled 从序列化帧往返" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const h = try parseResponse(a, try helloOk(a));
    try testing.expect(h == .hello_ok);
    try testing.expectEqual(@as(u32, protocol_version), h.hello_ok.protocol_version);

    const p = try parseResponse(a, try pong(a, 3));
    try testing.expectEqual(@as(u64, 3), p.pong.id);

    const st = try parseResponse(a, try started(a, 1, 1234));
    try testing.expect(st == .started);
    try testing.expectEqual(@as(usize, 1234), st.started.pid);

    const o = try parseResponse(a, try output(a, 1, "stdout", "hi\n"));
    try testing.expect(o == .output);
    try testing.expectEqualStrings("stdout", o.output.stream);
    try testing.expectEqualStrings("hi\n", o.output.data);

    // 非法 UTF-8 → 整块 base64，解析须还原原始字节
    const ob = try parseResponse(a, try output(a, 1, "stderr", "\xff\xfe"));
    try testing.expectEqualSlices(u8, "\xff\xfe", ob.output.data);

    const sa = try parseResponse(a, try shutdownAck(a, 9));
    try testing.expectEqual(@as(u64, 9), sa.shutdown_ack.id);

    const sg = try parseResponse(a, try signaled(a, 1, .TERM));
    try testing.expect(sg == .signaled);
    try testing.expectEqual(Sig.TERM, sg.signaled.sig);
}

test "parseResponse：exited 四种 term 形态 + kill_reason" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const e1 = try parseResponse(a, try exited(a, 1, .{ .exited = 0 }, null, 12));
    try testing.expect(e1 == .exited);
    try testing.expectEqual(@as(u32, 0), e1.exited.term.exited);
    try testing.expect(e1.exited.kill_reason == null);
    try testing.expectEqual(@as(u64, 12), e1.exited.duration_ms);

    const e2 = try parseResponse(a, try exited(a, 1, .{ .signaled = "SIGKILL" }, .timeout, 99));
    try testing.expectEqualStrings("SIGKILL", e2.exited.term.signaled);
    try testing.expectEqual(KillReason.timeout, e2.exited.kill_reason.?);

    const e3 = try parseResponse(a, try exited(a, 1, .stopped, null, 1));
    try testing.expect(e3.exited.term == .stopped);
    const e4 = try parseResponse(a, try exited(a, 1, .unknown, null, 1));
    try testing.expect(e4.exited.term == .unknown);
}

test "parseResponse：error 帧（带/不带 id）+ 非法输入" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const e = try parseResponse(a, "{\"type\":\"error\",\"id\":3,\"code\":\"spawn_failed\",\"message\":\"boom\"}");
    try testing.expect(e == .@"error");
    try testing.expectEqual(@as(?u64, 3), e.@"error".id);
    try testing.expectEqualStrings("spawn_failed", e.@"error".code);

    const e2 = try parseResponse(a, "{\"type\":\"error\",\"code\":\"x\",\"message\":\"m\"}");
    try testing.expectEqual(@as(?u64, null), e2.@"error".id);

    try testing.expectError(error.ParseError, parseResponse(a, "{not json"));
    try testing.expectError(error.ParseError, parseResponse(a, "[1,2]"));
    try testing.expectError(error.UnknownMethod, parseResponse(a, "{\"type\":\"nope\"}"));
    try testing.expectError(error.InvalidParams, parseResponse(a, "{\"type\":\"pong\"}"));
    try testing.expectError(error.InvalidParams, parseResponse(a, "{\"type\":\"started\",\"id\":1,\"pid\":-1}"));
}
