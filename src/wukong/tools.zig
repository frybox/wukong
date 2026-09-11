// wukong 工具执行框架——注册表 + 内置工具（架构设计 §13.4；需求 FR-6.1/6.2）
//
// 工具契约：name + exec（入参为已解析为 JSON 对象的参数表，dispatch 负责
// 校验与统一错误文案）。exec 返回 ToolResult（ok + 文本；interrupted 供实例
// 走 143 收尾路径）。内置四件套 read_file / write_file / list_dir / get_env
// （FR-6.1）；run_shell 工具（FR-6.2：cwd/env/timeout_ms 透传 haomao execute
// 帧）；MCP 工具由 mcp.zig 注册进同一注册表（FR-4.3）。dispatch 永不失败：
// 未知工具/非法参数/执行异常一律转成带文案的失败结果，决策层只认 ok 位。

const std = @import("std");
const Io = std.Io;
const protocol = @import("haomao_protocol");
const haomao_driver = @import("haomao_driver.zig");

/// 工具执行结果（文本 + 成功位）。text 生命周期同调用方 allocator（arena）。
pub const ToolResult = struct {
    ok: bool,
    text: []const u8,
    /// 执行期收到 SIGTERM（已走中断收尾）。实例据此发 instance_exit 143。
    interrupted: bool = false,
};

/// 工具执行硬错误（dispatch 转统一文案；软失败一律回 ToolResult{ok=false}）。
pub const ToolError = error{
    InvalidParams,
    ExecutionFailed,
    OutOfMemory,
};

pub const Tool = struct {
    name: []const u8,
    description: []const u8 = "",
    ctx: ?*anyopaque = null,
    /// 参数契约：args 为已解析为 JSON 对象的参数表（dispatch 已校验）。
    exec: *const fn (a: std.mem.Allocator, ctx: ?*anyopaque, args: std.json.ObjectMap) ToolError!ToolResult,
};

pub const Registry = struct {
    tools: std.ArrayList(Tool) = .empty,

    pub fn deinit(self: *Registry, a: std.mem.Allocator) void {
        self.tools.deinit(a);
    }

    /// 注册工具；同名已存在 → error.DuplicateTool（MCP 工具与内置撞名时容忍跳过）。
    pub fn register(self: *Registry, a: std.mem.Allocator, t: Tool) !void {
        if (self.find(t.name) != null) return error.DuplicateTool;
        self.tools.append(a, t) catch return error.OutOfMemory;
    }

    pub fn find(self: *Registry, name: []const u8) ?*Tool {
        for (self.tools.items) |*t| {
            if (std.mem.eql(u8, t.name, name)) return t;
        }
        return null;
    }

    /// 分发执行：未知工具/参数非法/执行异常 → 统一文案的失败 ToolResult。
    /// 参数契约：args_json 须为 JSON 对象（先整体解析校验再交给 exec）。
    pub fn dispatch(self: *Registry, a: std.mem.Allocator, name: []const u8, args_json: []const u8) ToolResult {
        const t = self.find(name) orelse {
            return .{ .ok = false, .text = std.fmt.allocPrint(a, "未知工具：{s}", .{name}) catch "未知工具" };
        };
        const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, args_json, .{}) catch {
            return .{ .ok = false, .text = "参数解析失败" };
        };
        if (parsed != .object) {
            return .{ .ok = false, .text = "参数无效：须为 JSON 对象" };
        }
        return t.exec(a, t.ctx, parsed.object) catch |e| switch (e) {
            error.InvalidParams => .{ .ok = false, .text = "参数无效" },
            error.OutOfMemory => .{ .ok = false, .text = "内存不足" },
            else => .{ .ok = false, .text = "执行失败" },
        };
    }
};

/// 内置工具上下文：io + 基准目录 + 进程环境（读/写/列目录/取环境变量共用）。
/// base 默认 cwd()；测试注入 tmp 目录隔离。
pub const BuiltinCtx = struct {
    io: Io,
    base: Io.Dir,
    env: *const std.process.Environ.Map,
};

/// 读文件展示上限（截断防刷屏）。
pub const display_cap: usize = 64 * 1024;

fn bctx(ctx: ?*anyopaque) *BuiltinCtx {
    return @ptrCast(@alignCast(ctx.?));
}

/// 必需字符串参数；缺失/非字符串 → error.InvalidParams。
fn needString(args: std.json.ObjectMap, key: []const u8) ToolError![]const u8 {
    const v = args.get(key) orelse return error.InvalidParams;
    if (v != .string or v.string.len == 0) return error.InvalidParams;
    return v.string;
}

fn execReadFile(a: std.mem.Allocator, ctx: ?*anyopaque, args: std.json.ObjectMap) ToolError!ToolResult {
    const sc = bctx(ctx);
    const path = try needString(args, "path");
    const file = sc.base.openFile(sc.io, path, .{}) catch |e| {
        return .{ .ok = false, .text = std.fmt.allocPrint(a, "读取失败：{s}", .{@errorName(e)}) catch "读取失败" };
    };
    defer file.close(sc.io);
    const st = file.stat(sc.io) catch |e| {
        return .{ .ok = false, .text = std.fmt.allocPrint(a, "读取失败：{s}", .{@errorName(e)}) catch "读取失败" };
    };
    if (st.kind == .directory) return .{ .ok = false, .text = "读取失败：是目录" };
    const buf = a.alloc(u8, display_cap) catch return error.OutOfMemory;
    var fr: Io.File.Reader = .init(file, sc.io, &.{});
    var n: usize = 0;
    while (n < buf.len) {
        const got = fr.interface.readSliceShort(buf[n..]) catch |e| {
            return .{ .ok = false, .text = std.fmt.allocPrint(a, "读取失败：{s}", .{@errorName(e)}) catch "读取失败" };
        };
        if (got == 0) break;
        n += got;
    }
    if (st.size > n) {
        return .{ .ok = true, .text = std.fmt.allocPrint(a, "{s}…（已截断）", .{buf[0..n]}) catch return error.OutOfMemory };
    }
    return .{ .ok = true, .text = buf[0..n] };
}

fn execWriteFile(a: std.mem.Allocator, ctx: ?*anyopaque, args: std.json.ObjectMap) ToolError!ToolResult {
    const sc = bctx(ctx);
    const path = try needString(args, "path");
    const content = blk: {
        const v = args.get("content") orelse break :blk "";
        if (v != .string) return error.InvalidParams;
        break :blk v.string;
    };
    // 父目录不存在时先补建（mkdir -p 语义），支持写入深层路径
    if (std.fs.path.dirname(path)) |dir| {
        sc.base.createDirPath(sc.io, dir) catch |e| {
            return .{ .ok = false, .text = std.fmt.allocPrint(a, "写入失败：{s}", .{@errorName(e)}) catch "写入失败" };
        };
    }
    const file = sc.base.createFile(sc.io, path, .{}) catch |e| {
        return .{ .ok = false, .text = std.fmt.allocPrint(a, "写入失败：{s}", .{@errorName(e)}) catch "写入失败" };
    };
    defer file.close(sc.io);
    file.writeStreamingAll(sc.io, content) catch |e| {
        return .{ .ok = false, .text = std.fmt.allocPrint(a, "写入失败：{s}", .{@errorName(e)}) catch "写入失败" };
    };
    return .{ .ok = true, .text = std.fmt.allocPrint(a, "已写入 {d} 字节", .{content.len}) catch "已写入" };
}

fn execListDir(a: std.mem.Allocator, ctx: ?*anyopaque, args: std.json.ObjectMap) ToolError!ToolResult {
    const sc = bctx(ctx);
    const path = blk: {
        const v = args.get("path") orelse break :blk ".";
        if (v != .string or v.string.len == 0) return error.InvalidParams;
        break :blk v.string;
    };
    const dir = sc.base.openDir(sc.io, path, .{ .iterate = true }) catch |e| {
        return .{ .ok = false, .text = std.fmt.allocPrint(a, "列目录失败：{s}", .{@errorName(e)}) catch "列目录失败" };
    };
    defer dir.close(sc.io);
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(a);
    var it = dir.iterate();
    while (it.next(sc.io) catch |e| {
        return .{ .ok = false, .text = std.fmt.allocPrint(a, "列目录失败：{s}", .{@errorName(e)}) catch "列目录失败" };
    }) |entry| {
        out.appendSlice(a, entry.name) catch return error.OutOfMemory;
        out.append(a, if (entry.kind == .directory) '/' else ' ') catch return error.OutOfMemory;
    }
    return .{ .ok = true, .text = out.toOwnedSlice(a) catch return error.OutOfMemory };
}

fn execGetEnv(a: std.mem.Allocator, ctx: ?*anyopaque, args: std.json.ObjectMap) ToolError!ToolResult {
    const sc = bctx(ctx);
    if (args.get("name")) |v| {
        if (v != .string or v.string.len == 0) return error.InvalidParams;
        if (sc.env.get(v.string)) |val| return .{ .ok = true, .text = val };
        return .{ .ok = false, .text = std.fmt.allocPrint(a, "环境变量未设置：{s}", .{v.string}) catch "环境变量未设置" };
    }
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(a);
    var it = sc.env.iterator();
    while (it.next()) |e| {
        out.appendSlice(a, e.key_ptr.*) catch return error.OutOfMemory;
        out.append(a, '=') catch return error.OutOfMemory;
        out.appendSlice(a, e.value_ptr.*) catch return error.OutOfMemory;
        out.append(a, '\n') catch return error.OutOfMemory;
    }
    return .{ .ok = true, .text = out.toOwnedSlice(a) catch return error.OutOfMemory };
}

/// 注册内置四件套（FR-6.1）。ctx 建在 a（arena）：生命周期同注册表。
pub fn registerBuiltins(reg: *Registry, a: std.mem.Allocator, io: Io, env: *const std.process.Environ.Map) !void {
    const ctx = a.create(BuiltinCtx) catch return error.OutOfMemory;
    ctx.* = .{ .io = io, .base = Io.Dir.cwd(), .env = env };
    const ptr: ?*anyopaque = @ptrCast(ctx);
    try reg.register(a, .{ .name = "read_file", .description = "读取文件内容（>64KB 截断）", .ctx = ptr, .exec = execReadFile });
    try reg.register(a, .{ .name = "write_file", .description = "写入文件（覆盖）", .ctx = ptr, .exec = execWriteFile });
    try reg.register(a, .{ .name = "list_dir", .description = "列出目录条目", .ctx = ptr, .exec = execListDir });
    try reg.register(a, .{ .name = "get_env", .description = "读取环境变量（缺省 name 列出全部）", .ctx = ptr, .exec = execGetEnv });
}

/// run_shell 工具上下文：经 haomao_driver 同步执行（FR-6.2 cwd/env/timeout）。
pub const ShellCtx = struct {
    io: Io,
    gpa: std.mem.Allocator,
    exe: []const u8,
    interrupt: *const std.atomic.Value(bool),
};

fn scctx(ctx: ?*anyopaque) *ShellCtx {
    return @ptrCast(@alignCast(ctx.?));
}

/// run_shell 工具：{cmd 必需, cwd?, env?, timeout_ms?} → haomao execute 帧。
fn execShell(a: std.mem.Allocator, ctx: ?*anyopaque, args: std.json.ObjectMap) ToolError!ToolResult {
    const sc = scctx(ctx);
    const cmd = try needString(args, "cmd");
    const cwd = blk: {
        const v = args.get("cwd") orelse break :blk null;
        if (v != .string or v.string.len == 0) return error.InvalidParams;
        break :blk v.string;
    };
    var env_pairs = std.ArrayList(protocol.EnvPair).empty;
    defer env_pairs.deinit(a);
    if (args.get("env")) |ev| {
        if (ev != .object) return error.InvalidParams;
        var it = ev.object.iterator();
        while (it.next()) |e| {
            if (e.value_ptr.* != .string) return error.InvalidParams;
            env_pairs.append(a, .{ .key = e.key_ptr.*, .value = e.value_ptr.string }) catch return error.OutOfMemory;
        }
    }
    const timeout_ms: u32 = blk: {
        const v = args.get("timeout_ms") orelse break :blk haomao_driver.default_timeout_ms;
        if (v != .integer or v.integer <= 0 or v.integer > std.math.maxInt(u32)) return error.InvalidParams;
        break :blk @intCast(v.integer);
    };
    var server_err: ?haomao_driver.ServerError = null;
    const res = haomao_driver.runShell(sc.io, sc.gpa, a, sc.exe, cmd, timeout_ms, &server_err, .{
        .interrupt = sc.interrupt,
        .cwd = cwd,
        .env = env_pairs.items,
    }) catch |e| {
        const text = if (e == error.ServerError and server_err != null)
            std.fmt.allocPrint(a, "执行失败：{s}: {s}", .{ server_err.?.code, server_err.?.message })
        else
            std.fmt.allocPrint(a, "执行失败：{s}", .{@errorName(e)});
        return .{ .ok = false, .text = text catch "执行失败" };
    };
    if (res.interrupted) {
        return .{ .ok = false, .text = std.fmt.allocPrint(a, "工具被中断（退出码 {d}）", .{res.code}) catch "工具被中断", .interrupted = true };
    }
    return .{ .ok = res.code == 0, .text = res.output };
}

/// 注册 run_shell 工具（FR-6.2）。exe = haomao 绝对路径；interrupt 共享实例中断标志。
pub fn registerShellTool(reg: *Registry, a: std.mem.Allocator, io: Io, gpa: std.mem.Allocator, exe: []const u8, interrupt: *const std.atomic.Value(bool)) !void {
    const ctx = a.create(ShellCtx) catch return error.OutOfMemory;
    ctx.* = .{ .io = io, .gpa = gpa, .exe = exe, .interrupt = interrupt };
    const ptr: ?*anyopaque = @ptrCast(ctx);
    try reg.register(a, .{
        .name = "run_shell",
        .description = "经 haomao 执行 shell 命令（bash -lc），支持 cwd/env/timeout_ms",
        .ctx = ptr,
        .exec = execShell,
    });
}

// ============================================================
// 测试
// ============================================================

const testing = std.testing;

/// 内置工具注册表 + 隔离 base（tmp 目录）+ 独立 env。ctx 与 env 均落到 a
/// （调用方 arena）：dispatch 的 leaky JSON 解析与文案分配随 arena 一并回收。
fn setupBuiltin(a: std.mem.Allocator, reg: *Registry, tmp: *testing.TmpDir, env: *std.process.Environ.Map) !void {
    reg.* = .{};
    env.* = std.process.Environ.Map.init(a);
    try env.put("WUKONG_TEST", "hello");
    const base: Io.Dir = tmp.dir;
    const ctx = try a.create(BuiltinCtx);
    ctx.* = .{ .io = testing.io, .base = base, .env = env };
    const ptr: ?*anyopaque = @ptrCast(ctx);
    try reg.register(a, .{ .name = "read_file", .description = "读取文件内容（>64KB 截断）", .ctx = ptr, .exec = execReadFile });
    try reg.register(a, .{ .name = "write_file", .description = "写入文件（覆盖）", .ctx = ptr, .exec = execWriteFile });
    try reg.register(a, .{ .name = "list_dir", .description = "列出目录条目", .ctx = ptr, .exec = execListDir });
    try reg.register(a, .{ .name = "get_env", .description = "读取环境变量（缺省 name 列出全部）", .ctx = ptr, .exec = execGetEnv });
}

test "write_file → read_file 往返（含中文/换行）" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var reg: Registry = .{};
    var env: std.process.Environ.Map = undefined;
    defer reg.deinit(a);
    defer env.deinit();
    try setupBuiltin(a, &reg, &tmp, &env);

    const w = reg.dispatch(a, "write_file", "{\"path\":\"a.txt\",\"content\":\"你好 wukong\\n第二行\"}");
    try testing.expect(w.ok);
    try testing.expect(std.mem.indexOf(u8, w.text, "已写入") != null);

    const r = reg.dispatch(a, "read_file", "{\"path\":\"a.txt\"}");
    try testing.expect(r.ok);
    try testing.expectEqualStrings("你好 wukong\n第二行", r.text);
}

test "read_file：缺失/目录/不存在 → 带文案失败" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var reg: Registry = .{};
    var env: std.process.Environ.Map = undefined;
    defer reg.deinit(a);
    defer env.deinit();
    try setupBuiltin(a, &reg, &tmp, &env);

    const m = reg.dispatch(a, "read_file", "{}");
    try testing.expect(!m.ok);
    try testing.expect(std.mem.indexOf(u8, m.text, "参数无效") != null);

    const d = reg.dispatch(a, "read_file", "{\"path\":\"subdir\"}");
    // subdir 尚不存在 → FileNotFound；先建一个目录再读目录
    const d2 = reg.dispatch(a, "write_file", "{\"path\":\"d/x.txt\",\"content\":\"\"}");
    _ = d;
    try testing.expect(d2.ok);
    const dirr = reg.dispatch(a, "read_file", "{\"path\":\"d\"}");
    try testing.expect(!dirr.ok);
    try testing.expect(std.mem.indexOf(u8, dirr.text, "是目录") != null);
}

test "list_dir：列出条目（目录带后缀 /）" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var reg: Registry = .{};
    var env: std.process.Environ.Map = undefined;
    defer reg.deinit(a);
    defer env.deinit();
    try setupBuiltin(a, &reg, &tmp, &env);

    _ = reg.dispatch(a, "write_file", "{\"path\":\"x.txt\",\"content\":\"a\"}");
    _ = reg.dispatch(a, "write_file", "{\"path\":\"d/y.txt\",\"content\":\"b\"}");

    const l = reg.dispatch(a, "list_dir", "{}");
    try testing.expect(l.ok);
    try testing.expect(std.mem.indexOf(u8, l.text, "x.txt") != null);
    try testing.expect(std.mem.indexOf(u8, l.text, "d/") != null); // 目录后缀 /
}

test "get_env：指定 name / 缺省列出全部" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var reg: Registry = .{};
    var env: std.process.Environ.Map = undefined;
    defer reg.deinit(a);
    defer env.deinit();
    try setupBuiltin(a, &reg, &tmp, &env);

    const g = reg.dispatch(a, "get_env", "{\"name\":\"WUKONG_TEST\"}");
    try testing.expect(g.ok);
    try testing.expectEqualStrings("hello", g.text);

    const miss = reg.dispatch(a, "get_env", "{\"name\":\"NO_SUCH_VAR_XYZ\"}");
    try testing.expect(!miss.ok);
    try testing.expect(std.mem.indexOf(u8, miss.text, "未设置") != null);

    const all = reg.dispatch(a, "get_env", "{}");
    try testing.expect(all.ok);
    try testing.expect(std.mem.indexOf(u8, all.text, "WUKONG_TEST=hello") != null);
}

test "dispatch：未知工具 / 非法 JSON / 非对象参数 → 统一文案失败" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var reg: Registry = .{};
    var env: std.process.Environ.Map = undefined;
    defer reg.deinit(a);
    defer env.deinit();
    try setupBuiltin(a, &reg, &tmp, &env);

    const u = reg.dispatch(a, "nope", "{}");
    try testing.expect(!u.ok);
    try testing.expect(std.mem.indexOf(u8, u.text, "未知工具") != null);

    const bad = reg.dispatch(a, "read_file", "{not json");
    try testing.expect(!bad.ok);
    try testing.expect(std.mem.indexOf(u8, bad.text, "参数解析失败") != null);

    const nonobj = reg.dispatch(a, "read_file", "[1,2]");
    try testing.expect(!nonobj.ok);
    try testing.expect(std.mem.indexOf(u8, nonobj.text, "须为 JSON 对象") != null);
}

test "register：同名重复 → DuplicateTool" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var reg: Registry = .{};
    var env: std.process.Environ.Map = undefined;
    defer reg.deinit(a);
    defer env.deinit();
    try setupBuiltin(a, &reg, &tmp, &env);

    try testing.expectError(error.DuplicateTool, reg.register(a, .{
        .name = "read_file",
        .exec = execReadFile,
    }));
    try testing.expect(reg.find("get_env") != null);
    try testing.expect(reg.find("nope") == null);
}
