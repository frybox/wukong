// wukong agent 实例进程（`--internal-instance`，架构设计 §13.4）
//
// 由 daemon 拉起：socketpair 子端随 fork+exec 以非 CLOEXEC fd 继承，
// `--uplink-fd=N` 指定 fd 号。实例在自身进程内跑真实 agent loop（M2.5 ⑩）：
// 任务目标（--goal 换行步骤 / --cmd 单步 / 缺省 "echo hi"）→ 规划 → 逐步骤
// 真实执行——每步 = thinking（步骤推理）+ tool_call + 经 JSONL 驱动兄弟
// 二进制 haomao 的 run_shell（bash -lc <cmd>）+ output（stdout+stderr 合并），
// 退出码回喂决策层（agent_loop.decide：失败中止/完成），instance_exit 携带
// 最终工具码。决策点隔离在 agent_loop.zig（M2.5 参考决策；本地脑落地后换
// LLM 决策，loop 骨架与事件流形态不动）。
// 事件经上行 socketpair 流回 daemon（instance_proto 行帧）。
// 孤儿纪律：本骨架自终止（写失败即退；工具失败也发 instance_exit 再退）；
// haomao 孤儿由驱动层 defer 兜底（关 stdin → driver_gone 击杀整树）。
// M2.5 ④：SIGTERM 由 handler 置中断标志，工具执行期驱动层向 haomao 发
// signal(TERM, tree) 精确转发并排干收尾（优雅击杀而非死亡级联）。
// M2.5 ⑤：Linux 启动即设 PDEATHSIG=SIGTERM——daemon（父进程）死亡（含
// SIGKILL/崩溃）时内核补发 SIGTERM，走同一中断路径优雅收尾（加速兜底）。

const std = @import("std");
const Io = std.Io;
const posix = std.posix;
const builtin = @import("builtin");
const ipc = @import("instance_proto.zig");
const platform = @import("platform.zig");
const haomao_driver = @import("haomao_driver.zig");
const agent_loop = @import("agent_loop.zig");
const tools = @import("tools.zig");
const mcp = @import("mcp.zig");
const net = Io.net;

const event_interval_ms = 200; // 事件间睡眠：让 daemon 侧 running 态可观测
const default_cmd = "echo hi"; // --cmd 缺省时的示例命令（M2.5 ③ 默认）
const SO = std.json.Stringify.Options{ .emit_null_optional_fields = false };

/// SIGTERM 中断标志：handler 置位（信号安全：原子 store），主流程/驱动层读取。
/// daemon `task kill` 发 SIGTERM → 置位 → 工具执行期优雅击杀、否则早退。
var g_interrupt = std.atomic.Value(bool).init(false);

/// SIGTERM handler：仅置中断标志（async-signal-safe 子集；不碰 IO/分配）。
fn onSigterm(sig: posix.SIG) callconv(.c) void {
    _ = sig;
    g_interrupt.store(true, .seq_cst);
}

pub fn run(root: *const std.process.Init) u8 {
    const io = root.io;
    const gpa = root.gpa;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    const uplink_fd = parseUplinkFd(root.minimal.args, a) orelse return 2;
    _ = parseTaskId(root.minimal.args, a); // 仅日志占位，M2.5 ② 未用
    const goal = parseGoal(root.minimal.args, a);
    const cmd = parseCmd(root.minimal.args, a);
    const mcp_spec = parseMcp(root.minimal.args, a);
    const plan = makePlan(a, goal, cmd) catch return 1; // 任务目标 → 规划

    if (builtin.os.tag != .windows) {
        const ign: posix.Sigaction = .{
            .handler = .{ .handler = posix.SIG.IGN },
            .mask = posix.sigemptyset(),
            .flags = 0,
        };
        posix.sigaction(posix.SIG.PIPE, &ign, null);
        // SIGTERM（daemon task kill / destroy-all / PDEATHSIG 的下发信号）：
        // 置中断标志，不终止进程——优雅收尾由主流程/驱动层负责（M2.5 ④）。
        const term: posix.Sigaction = .{
            .handler = .{ .handler = onSigterm },
            .mask = posix.sigemptyset(),
            .flags = 0,
        };
        posix.sigaction(posix.SIG.TERM, &term, null);
        // Linux PDEATHSIG（M2.5 ⑤）：daemon 死亡 → 内核向本进程发 SIGTERM。
        // 封死 fork→prctl 竞态：prctl 后父进程 pid 已变 → 信号不会补发，手动置中断。
        if (builtin.os.tag == .linux) {
            const parent_pid = platform.ppid();
            platform.setPdeathsig(posix.SIG.TERM) catch {};
            if (platform.ppid() != parent_pid) g_interrupt.store(true, .seq_cst);
        }
    }

    const stream = net.Stream{ .socket = .{ .handle = uplink_fd, .address = .{ .ip4 = .loopback(0) } } };
    defer stream.close(io);

    var wbuf: [4096]u8 = undefined;
    var fw: net.Stream.Writer = .init(stream, io, &wbuf);

    // 真实 agent loop（M2.5 ⑩）：ready → 逐步骤（thinking → tool_call →
    // 真实执行 → output）→ 决策（继续/中止/完成）→ 汇总退出。工具执行经
    // JSONL 驱动兄弟二进制 haomao（架构设计 §13.4，M2.5 ③）；决策层在
    // agent_loop.zig（参考决策：任一步非零退出即中止）。每个决策点检查
    // SIGTERM：kill 落在非执行窗口 → 早退（M2.5 ④）。
    if (!sendEvent(&fw, a, .{ .instance_ready = .{ .pid = @intCast(platform.pid()) } })) return 1;
    sleep(io);
    if (interrupted()) return exitInterrupted(&fw, a, 143);

    const haomao_exe = platform.siblingExePath(a, "haomao") catch null;

    // 工具注册表（FR-6 / FR-4.3）：内置四件套（fs+env）+ run_shell + MCP 工具
    // （--mcp 指定 server）。MCP 接入失败非致命：注册表保留内置工具，任务照常
    // 执行；接入失败发一条 output 事件告知（不改变后续步骤序列）。
    var reg: tools.Registry = .{};
    defer reg.deinit(a);
    tools.registerBuiltins(&reg, a, io, root.environ_map) catch {};
    if (haomao_exe) |exe| {
        tools.registerShellTool(&reg, a, io, gpa, exe, &g_interrupt) catch {};
    }
    var mcp_client: ?*mcp.Client = null;
    defer if (mcp_client) |mc| mc.deinit();
    if (mcp_spec) |spec| {
        mcp_client = setupMcpTools(&fw, a, io, spec, &reg, &g_interrupt);
    }

    var step_idx: usize = 0;
    var last_code: ?u32 = null;
    var final_code: u32 = 0;
    outer: while (true) {
        if (interrupted()) return exitInterrupted(&fw, a, 143);
        switch (agent_loop.decide(plan, step_idx, last_code)) {
            .finish => break,
            .abort => {
                final_code = last_code orelse 1;
                break;
            },
            .run_shell => |step_cmd| {
                // thinking 帧：步骤推理文本（第 i/N 步 + 命令）
                const think = std.fmt.allocPrint(a, "执行步骤 {d}/{d}：{s}", .{ step_idx + 1, plan.steps.len, step_cmd }) catch "执行中";
                if (!sendEvent(&fw, a, .{ .thinking = .{ .text = think } })) return 1;
                sleep(io);
                if (interrupted()) return exitInterrupted(&fw, a, 143);

                // tool_call 帧：arguments 为 run_shell 参数 JSON（cmd 经 Stringify 转义）
                const args_json = toolArgs(a, step_cmd) orelse return 1;
                if (!sendEvent(&fw, a, .{ .tool_call = .{ .name = "run_shell", .arguments = args_json } })) return 1;
                sleep(io);

                const exe = haomao_exe orelse {
                    if (!sendEvent(&fw, a, .{ .output = .{ .text = "工具执行失败：无法定位 haomao" } })) return 1;
                    last_code = 1;
                    continue :outer;
                };
                var server_err: ?haomao_driver.ServerError = null;
                const res = haomao_driver.runShell(io, gpa, a, exe, step_cmd, haomao_driver.default_timeout_ms, &server_err, .{ .interrupt = &g_interrupt }) catch |e| {
                    // 工具失败：输出错误详情（ServerError 带服务端 code/message）；
                    // 决策层据此中止后续步骤（last_code 置 1 → 下轮 decide=abort）。
                    const text = if (e == error.ServerError and server_err != null)
                        std.fmt.allocPrint(a, "工具执行失败：{s}: {s}", .{ server_err.?.code, server_err.?.message })
                    else
                        std.fmt.allocPrint(a, "工具执行失败：{s}", .{@errorName(e)});
                    const msg = text catch "工具执行失败";
                    if (!sendEvent(&fw, a, .{ .output = .{ .text = msg } })) return 1;
                    last_code = 1;
                    continue :outer;
                };

                // 中断收尾：SIGTERM 已到，工具被 signal 帧击杀（退出码 128+15=143）——
                // 发收尾思考 + instance_exit（工具码），进程以 143 退出（与 daemon reaper 口径一致）。
                if (res.interrupted) {
                    if (!sendEvent(&fw, a, .{ .thinking = .{ .text = "任务被中断，收尾清理" } })) return 1;
                    _ = sendEvent(&fw, a, .{ .instance_exit = .{ .code = res.code } });
                    return @intCast(@min(res.code, 255));
                }
                if (!sendEvent(&fw, a, .{ .output = .{ .text = res.output } })) return 1;
                sleep(io);
                last_code = res.code;
                step_idx += 1;
            },
            .run_tool => |step_tool| {
                // thinking 帧：步骤推理文本（第 i/N 步 + 工具名）
                const think = std.fmt.allocPrint(a, "执行步骤 {d}/{d}：{s}", .{ step_idx + 1, plan.steps.len, step_tool.name }) catch "执行中";
                if (!sendEvent(&fw, a, .{ .thinking = .{ .text = think } })) return 1;
                sleep(io);
                if (interrupted()) return exitInterrupted(&fw, a, 143);

                // tool_call 帧：arguments 为 plan @ 行携带的原始参数 JSON
                if (!sendEvent(&fw, a, .{ .tool_call = .{ .name = step_tool.name, .arguments = step_tool.args_json } })) return 1;
                sleep(io);

                // 注册表分发：未知工具/参数非法/执行异常 → 统一文案失败结果（不失败）
                const res = reg.dispatch(a, step_tool.name, step_tool.args_json);
                if (!sendEvent(&fw, a, .{ .output = .{ .text = res.text } })) return 1;
                sleep(io);

                // 中断收尾：工具执行期收到 SIGTERM（run_shell 被 signal 击杀）→ 143 路径
                if (res.interrupted) {
                    if (!sendEvent(&fw, a, .{ .thinking = .{ .text = "任务被中断，收尾清理" } })) return 1;
                    _ = sendEvent(&fw, a, .{ .instance_exit = .{ .code = 143 } });
                    return 143;
                }
                last_code = if (res.ok) 0 else 1;
                step_idx += 1;
            },
        }
    }

    // 汇总收尾：成功/中止各一思考帧后 instance_exit（携带最终工具码）。
    if (final_code == 0) {
        if (!sendEvent(&fw, a, .{ .thinking = .{ .text = "任务完成，汇总" } })) return 1;
    } else {
        if (!sendEvent(&fw, a, .{ .thinking = .{ .text = "步骤失败，任务中止" } })) return 1;
    }
    _ = sendEvent(&fw, a, .{ .instance_exit = .{ .code = final_code } });
    return if (final_code == 0) 0 else @intCast(@min(final_code, 255));
}

/// SIGTERM 已收？主流程早退判定（M2.5 ④）。
fn interrupted() bool {
    return g_interrupt.load(.seq_cst);
}

/// kill 落在非执行窗口的早退：发 instance_exit 后以 128+15 退出。
fn exitInterrupted(fw: *net.Stream.Writer, a: std.mem.Allocator, code: u32) u8 {
    _ = sendEvent(fw, a, .{ .instance_exit = .{ .code = code } });
    return @intCast(@min(code, 255));
}

/// run_shell 工具参数 JSON：{"cmd":"<cmd>"}（Stringify 转义引号/换行等）。
fn toolArgs(a: std.mem.Allocator, cmd: []const u8) ?[]const u8 {
    return std.json.Stringify.valueAlloc(a, .{ .cmd = cmd }, SO) catch null;
}

/// 发送一行事件帧；写失败（daemon 已死等）→ false。
fn sendEvent(fw: *net.Stream.Writer, a: std.mem.Allocator, ev: ipc.Event) bool {
    const line = ipc.eventLine(a, ev) catch return false;
    fw.interface.writeAll(line) catch return false;
    fw.interface.writeAll("\n") catch return false;
    fw.interface.flush() catch return false;
    return true;
}

fn sleep(io: Io) void {
    Io.sleep(io, .fromMilliseconds(event_interval_ms), .awake) catch {};
}

/// 解析 `--uplink-fd=N`；缺省/非法 → null。
fn parseUplinkFd(args: std.process.Args, a: std.mem.Allocator) ?i32 {
    var it = args.iterate();
    _ = it.next(); // argv[0]
    while (it.next()) |arg| {
        const prefix = "--uplink-fd=";
        if (std.mem.startsWith(u8, arg, prefix)) {
            return std.fmt.parseInt(i32, arg[prefix.len..], 10) catch null;
        }
    }
    _ = a;
    return null;
}

/// 解析 `--task-id=M`（M2.5 ② 仅日志占位，返回原样）。
fn parseTaskId(args: std.process.Args, a: std.mem.Allocator) ?u64 {
    var it = args.iterate();
    _ = it.next(); // argv[0]
    while (it.next()) |arg| {
        const prefix = "--task-id=";
        if (std.mem.startsWith(u8, arg, prefix)) {
            return std.fmt.parseInt(u64, arg[prefix.len..], 10) catch null;
        }
    }
    _ = a;
    return null;
}

/// 解析 `--cmd=<shell>`；缺省 → null（调用方回落到默认命令）。
fn parseCmd(args: std.process.Args, a: std.mem.Allocator) ?[]const u8 {
    var it = args.iterate();
    _ = it.next(); // argv[0]
    while (it.next()) |arg| {
        const prefix = "--cmd=";
        if (std.mem.startsWith(u8, arg, prefix)) return arg[prefix.len..];
    }
    _ = a;
    return null;
}

/// 解析 `--goal=<目标文本>`（换行分隔步骤，M2.5 ⑩）；缺省 → null。
fn parseGoal(args: std.process.Args, a: std.mem.Allocator) ?[]const u8 {
    var it = args.iterate();
    _ = it.next(); // argv[0]
    while (it.next()) |arg| {
        const prefix = "--goal=";
        if (std.mem.startsWith(u8, arg, prefix)) return arg[prefix.len..];
    }
    _ = a;
    return null;
}

/// 解析 `--mcp=<spec>`（MCP server 命令/路径，bash -lc 执行）；缺省 → null。
fn parseMcp(args: std.process.Args, a: std.mem.Allocator) ?[]const u8 {
    var it = args.iterate();
    _ = it.next(); // argv[0]
    while (it.next()) |arg| {
        const prefix = "--mcp=";
        if (std.mem.startsWith(u8, arg, prefix)) return arg[prefix.len..];
    }
    _ = a;
    return null;
}

/// MCP 接入：connect → 握手 → tools/list → 注册为工具（FR-4.3）。
/// 失败非致命：发 output 事件告知后返回 null（注册表保留内置工具）。
fn setupMcpTools(fw: *net.Stream.Writer, a: std.mem.Allocator, io: Io, spec: []const u8, reg: *tools.Registry, interrupt: *const std.atomic.Value(bool)) ?*mcp.Client {
    const argv = [_][]const u8{ "/bin/bash", "-lc", spec };
    const mc = a.create(mcp.Client) catch return null;
    mcp.Client.connect(mc, io, a, &argv, interrupt) catch |e| {
        _ = sendEvent(fw, a, .{ .output = .{ .text = mcpFailText(a, e) } });
        return null;
    };
    mc.initialize() catch |e| {
        mc.deinit();
        _ = sendEvent(fw, a, .{ .output = .{ .text = mcpFailText(a, e) } });
        return null;
    };
    const info = mc.listTools() catch |e| {
        mc.deinit();
        _ = sendEvent(fw, a, .{ .output = .{ .text = mcpFailText(a, e) } });
        return null;
    };
    for (info) |t| {
        const ctx = a.create(McpToolCtx) catch continue;
        ctx.* = .{ .client = mc, .name = t.name };
        reg.register(a, .{
            .name = t.name,
            .description = t.description,
            .ctx = @ptrCast(ctx),
            .exec = execMcpTool,
        }) catch {}; // 同名冲突（DuplicateTool 等）：容忍跳过
    }
    return mc;
}

fn mcpFailText(a: std.mem.Allocator, e: mcp.Error) []const u8 {
    return std.fmt.allocPrint(a, "MCP 接入失败：{s}", .{@errorName(e)}) catch "MCP 接入失败";
}

/// MCP 工具上下文：client + 工具名（exec 经 client.callTool 转发）。
const McpToolCtx = struct {
    client: *mcp.Client,
    name: []const u8,
};

/// MCP 工具 exec：转发 tools/call；RPC error 带服务端 message 回显。
fn execMcpTool(a: std.mem.Allocator, ctx: ?*anyopaque, args: std.json.ObjectMap) tools.ToolError!tools.ToolResult {
    const mc: *McpToolCtx = @ptrCast(@alignCast(ctx.?));
    const res = mc.client.callTool(mc.name, args) catch |e| {
        const text = if (e == error.RpcError and mc.client.rpc_error != null)
            std.fmt.allocPrint(a, "MCP 调用失败：{s}", .{mc.client.rpc_error.?.message}) catch "MCP 调用失败"
        else
            std.fmt.allocPrint(a, "MCP 调用失败：{s}", .{@errorName(e)}) catch "MCP 调用失败";
        return .{ .ok = false, .text = text };
    };
    return .{ .ok = !res.is_error, .text = res.text };
}

/// 任务目标 → 规划：--goal 优先（多步，含 '@工具' 步骤）；否则 --cmd 单步；
/// 再缺省默认命令。
fn makePlan(a: std.mem.Allocator, goal: ?[]const u8, cmd: ?[]const u8) !agent_loop.Plan {
    if (goal) |g| return agent_loop.parsePlan(a, g);
    const c = cmd orelse default_cmd;
    const steps = try a.alloc(agent_loop.Step, 1);
    steps[0] = .{ .shell = try a.dupe(u8, c) };
    return .{ .steps = steps };
}

test {
    _ = @import("instance_proto.zig");
    _ = @import("agent_loop.zig");
}
