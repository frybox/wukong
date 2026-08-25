// wukong（悟空）——tmux 式 client-server agent 外壳（架构设计 §13）
//
// 入口分派：`wukong --internal-daemon` → 守护进程（由 client-first 拉起）；
// `wukong --internal-instance` → agent 实例进程（由 daemon 拉起）；
// `wukong info|kill-server|task <sub>` → 客户端；裸 `wukong` 等价 `wukong info`。
// M2.5 ② 落地任务对象与 agent 实例骨架；M2.5 ⑥ 落地 session 模型 +
// attach/detach（session list/create、attach 事件流、嵌套识别）。

const std = @import("std");
const daemon = @import("daemon.zig");
const instance = @import("instance.zig");
const client = @import("client.zig");

pub fn main(init: std.process.Init) !void {
    const code = dispatch(&init);
    std.process.exit(code);
}

fn dispatch(root: *const std.process.Init) u8 {
    var it = root.minimal.args.iterate();
    _ = it.next(); // argv[0]
    const arg = it.next();

    const a = arg orelse return client.run(root, .info); // 裸 wukong → info
    if (std.mem.eql(u8, a, "--internal-daemon")) return daemon.run(root);
    if (std.mem.eql(u8, a, "--internal-instance")) return instance.run(root);
    if (std.mem.eql(u8, a, "info")) return client.run(root, .info);
    if (std.mem.eql(u8, a, "kill-server")) return client.run(root, .kill_server);
    if (std.mem.eql(u8, a, "task")) return taskCommand(root);
    if (std.mem.eql(u8, a, "session")) return sessionCommand(root);
    if (std.mem.eql(u8, a, "model")) return modelCommand(root);
    if (std.mem.eql(u8, a, "attach")) return attachCommand(root, false);
    if (std.mem.eql(u8, a, "tui")) return attachCommand(root, true);

    usage();
    return 2;
}

/// `wukong session list|create <name>`。
fn sessionCommand(root: *const std.process.Init) u8 {
    var it = root.minimal.args.iterate();
    _ = it.next(); // argv[0]
    _ = it.next(); // "session"
    const sub = it.next() orelse {
        usage();
        return 2;
    };

    if (std.mem.eql(u8, sub, "list")) return client.run(root, .session_list);
    if (std.mem.eql(u8, sub, "create")) {
        const name = it.next() orelse {
            usage();
            return 2;
        };
        if (it.next() != null) {
            usage();
            return 2;
        }
        return client.run(root, .{ .session_create = name });
    }
    usage();
    return 2;
}

/// `wukong attach|tui [会话] [--since N]`：进入会话事件流（回放 + 实时）。
/// attach = 纯文本流（stdin q/d/detach/exit 或 EOF 分离）；tui = vaxis 全屏
/// markdown/高亮渲染（q 分离）。会话参数可省略 → 嵌套会话或默认会话。
fn attachCommand(root: *const std.process.Init, tui_mode: bool) u8 {
    var it = root.minimal.args.iterate();
    _ = it.next(); // argv[0]
    _ = it.next(); // "attach"
    const session_ref = it.next(); // 可省略
    var since: u64 = 0;
    if (it.next()) |flag| {
        if (std.mem.eql(u8, flag, "--since")) {
            const n_str = it.next() orelse {
                usage();
                return 2;
            };
            since = std.fmt.parseInt(u64, n_str, 10) catch {
                usage();
                return 2;
            };
        } else {
            usage();
            return 2;
        }
    }
    if (it.next() != null) {
        usage();
        return 2;
    }
    if (tui_mode) {
        return client.run(root, .{ .tui = .{ .session = session_ref, .since = since } });
    }
    return client.run(root, .{ .attach = .{ .session = session_ref, .since = since } });
}

/// `wukong task <sub>`：spawn <name> / list / tree / events <id> [--since N] / kill <id>。
fn taskCommand(root: *const std.process.Init) u8 {
    var it = root.minimal.args.iterate();
    _ = it.next(); // argv[0]
    _ = it.next(); // "task"
    const sub = it.next() orelse {
        usage();
        return 2;
    };

    if (std.mem.eql(u8, sub, "spawn")) {
        // 语法：spawn <name...> [--session <id-or-name>] [--cmd <命令...> | --goal <目标...>]
        // [--mcp-server <spec>] [--brain <url>] [--brain-model <名>]。name 取到首个
        // --session/--cmd/--goal/--mcp-server/--brain 为止；--cmd/--goal 之后的剩余参数以
        // 空格拼接（--goal 为换行分隔步骤列表，多步经引号包裹的单个参数传入）。--cmd 与
        // --goal 互斥：--cmd 单步快捷、--goal 多步 plan（M2.5 ⑩）。--mcp-server 指定 MCP
        // server（FR-4.3，bash -lc 执行）。--brain 指定本地脑 base_url（FR-2：缺省 →
        // 参考决策；置值 → LLM 决策经真实 HTTP+SSE），--brain-model 指定模型名（缺省 →
        // 实例默认模型，mock 回显证明透传）。
        var name_parts: std.ArrayList([]const u8) = .empty;
        defer name_parts.deinit(root.gpa);
        var cmd_parts: std.ArrayList([]const u8) = .empty;
        defer cmd_parts.deinit(root.gpa);
        var goal_parts: std.ArrayList([]const u8) = .empty;
        defer goal_parts.deinit(root.gpa);
        var session_ref: ?[]const u8 = null;
        var mcp_ref: ?[]const u8 = null;
        var brain_ref: ?[]const u8 = null;
        var brain_model_ref: ?[]const u8 = null;
        var in_cmd = false;
        var in_goal = false;
        while (it.next()) |p| {
            if (in_cmd and std.mem.eql(u8, p, "--goal")) {
                usage(); // --cmd 与 --goal 互斥
                return 2;
            }
            if (in_goal and std.mem.eql(u8, p, "--cmd")) {
                usage(); // --cmd 与 --goal 互斥
                return 2;
            }
            if (!in_cmd and !in_goal and std.mem.eql(u8, p, "--cmd")) {
                in_cmd = true;
                continue;
            }
            if (!in_cmd and !in_goal and std.mem.eql(u8, p, "--goal")) {
                in_goal = true;
                continue;
            }
            if (!in_cmd and !in_goal and std.mem.eql(u8, p, "--session")) {
                session_ref = it.next() orelse {
                    usage();
                    return 2;
                };
                continue;
            }
            if (!in_cmd and !in_goal and std.mem.eql(u8, p, "--mcp-server")) {
                mcp_ref = it.next() orelse {
                    usage();
                    return 2;
                };
                continue;
            }
            if (!in_cmd and !in_goal and std.mem.startsWith(u8, p, "--mcp-server=")) {
                mcp_ref = p["--mcp-server=".len..];
                if (mcp_ref.?.len == 0) {
                    usage();
                    return 2;
                }
                continue;
            }
            // --brain-model 需在 --brain 之前判定（前者是后者前缀）
            if (!in_cmd and !in_goal and std.mem.eql(u8, p, "--brain-model")) {
                brain_model_ref = it.next() orelse {
                    usage();
                    return 2;
                };
                continue;
            }
            if (!in_cmd and !in_goal and std.mem.startsWith(u8, p, "--brain-model=")) {
                brain_model_ref = p["--brain-model=".len..];
                if (brain_model_ref.?.len == 0) {
                    usage();
                    return 2;
                }
                continue;
            }
            if (!in_cmd and !in_goal and std.mem.eql(u8, p, "--brain")) {
                brain_ref = it.next() orelse {
                    usage();
                    return 2;
                };
                continue;
            }
            if (!in_cmd and !in_goal and std.mem.startsWith(u8, p, "--brain=")) {
                brain_ref = p["--brain=".len..];
                if (brain_ref.?.len == 0) {
                    usage();
                    return 2;
                }
                continue;
            }
            if (in_cmd) {
                cmd_parts.append(root.gpa, p) catch return 3;
            } else if (in_goal) {
                goal_parts.append(root.gpa, p) catch return 3;
            } else {
                name_parts.append(root.gpa, p) catch return 3;
            }
        }
        if (name_parts.items.len == 0) {
            usage();
            return 2;
        }
        if (in_cmd and cmd_parts.items.len == 0) {
            usage(); // --cmd 后必须跟命令串
            return 2;
        }
        if (in_goal and goal_parts.items.len == 0) {
            usage(); // --goal 后必须跟目标文本
            return 2;
        }
        if (in_cmd and in_goal) {
            usage(); // --cmd 与 --goal 互斥
            return 2;
        }
        const name = std.mem.join(root.gpa, " ", name_parts.items) catch return 3;
        defer root.gpa.free(name);
        const cmd: ?[]const u8 = if (cmd_parts.items.len == 0)
            null
        else blk: {
            const c = std.mem.join(root.gpa, " ", cmd_parts.items) catch return 3;
            break :blk c;
        };
        defer if (cmd) |c| root.gpa.free(c);
        const goal: ?[]const u8 = if (goal_parts.items.len == 0)
            null
        else blk: {
            const g = std.mem.join(root.gpa, " ", goal_parts.items) catch return 3;
            break :blk g;
        };
        defer if (goal) |g| root.gpa.free(g);
        return client.run(root, .{ .task_spawn = .{ .name = name, .cmd = cmd, .goal = goal, .session = session_ref, .mcp = mcp_ref, .brain = brain_ref, .brain_model = brain_model_ref } });
    }
    if (std.mem.eql(u8, sub, "list")) {
        return client.run(root, .task_list);
    }
    if (std.mem.eql(u8, sub, "tree")) {
        return client.run(root, .task_tree);
    }
    if (std.mem.eql(u8, sub, "events")) {
        const id_str = it.next() orelse {
            usage();
            return 2;
        };
        const task_id = std.fmt.parseInt(u64, id_str, 10) catch {
            usage();
            return 2;
        };
        var since: u64 = 0;
        if (it.next()) |flag| {
            if (std.mem.eql(u8, flag, "--since")) {
                const n_str = it.next() orelse {
                    usage();
                    return 2;
                };
                since = std.fmt.parseInt(u64, n_str, 10) catch {
                    usage();
                    return 2;
                };
            } else {
                usage();
                return 2;
            }
        }
        return client.run(root, .{ .task_events = .{ .task_id = task_id, .since = since } });
    }
    if (std.mem.eql(u8, sub, "kill")) {
        const id_str = it.next() orelse {
            usage();
            return 2;
        };
        const task_id = std.fmt.parseInt(u64, id_str, 10) catch {
            usage();
            return 2;
        };
        return client.run(root, .{ .task_kill = task_id });
    }

    usage();
    return 2;
}

/// `wukong model serve|status`：本地脑托管（FR-2，M1c）。
/// serve [--bin <可执行>] [--port <端口>] [--crash-after <N>]：拉起并托管本地
/// 脑（缺省 bin → daemon 同目录 wukong-brain-mock；缺省 port → 脑自选临时
/// 端口并经 --port-file 回写，daemon 动态学习）。status：查询托管状态。
fn modelCommand(root: *const std.process.Init) u8 {
    var it = root.minimal.args.iterate();
    _ = it.next(); // argv[0]
    _ = it.next(); // "model"
    const sub = it.next() orelse {
        usage();
        return 2;
    };

    if (std.mem.eql(u8, sub, "status")) {
        if (it.next() != null) {
            usage();
            return 2;
        }
        return client.run(root, .model_status);
    }
    if (std.mem.eql(u8, sub, "list")) {
        if (it.next() != null) {
            usage();
            return 2;
        }
        return client.run(root, .model_list);
    }
    if (std.mem.eql(u8, sub, "recommend")) {
        if (it.next() != null) {
            usage();
            return 2;
        }
        return client.run(root, .model_recommend);
    }
    if (std.mem.eql(u8, sub, "serve")) {
        var bin: ?[]const u8 = null;
        var port: ?u16 = null;
        var crash_after: ?u64 = null;
        while (it.next()) |p| {
            if (std.mem.eql(u8, p, "--bin")) {
                bin = it.next() orelse {
                    usage();
                    return 2;
                };
            } else if (std.mem.eql(u8, p, "--bin=")) {
                bin = p["--bin=".len..];
                if (bin.?.len == 0) {
                    usage();
                    return 2;
                }
            } else if (std.mem.eql(u8, p, "--port")) {
                const n = it.next() orelse {
                    usage();
                    return 2;
                };
                port = std.fmt.parseInt(u16, n, 10) catch {
                    usage();
                    return 2;
                };
            } else if (std.mem.startsWith(u8, p, "--port=")) {
                port = std.fmt.parseInt(u16, p["--port=".len..], 10) catch {
                    usage();
                    return 2;
                };
            } else if (std.mem.eql(u8, p, "--crash-after")) {
                const n = it.next() orelse {
                    usage();
                    return 2;
                };
                crash_after = std.fmt.parseInt(u64, n, 10) catch {
                    usage();
                    return 2;
                };
            } else if (std.mem.startsWith(u8, p, "--crash-after=")) {
                crash_after = std.fmt.parseInt(u64, p["--crash-after=".len..], 10) catch {
                    usage();
                    return 2;
                };
            } else {
                usage();
                return 2;
            }
        }
        return client.run(root, .{ .model_serve = .{ .bin = bin, .port = port, .crash_after = crash_after } });
    }

    usage();
    return 2;
}

fn usage() void {
    std.debug.print(
        \\wukong — 悟空 agent 外壳
        \\用法：
        \\  wukong              查看守护进程信息（等价 wukong info）
        \\  wukong info         守护进程 pid / socket / 版本
        \\  wukong kill-server  停止守护进程
        \\  wukong task spawn <name> [--session <会话>] [--cmd <命令> | --goal <目标>] [--mcp-server <spec>] [--brain <url>] [--brain-model <名>]  派生任务到会话（--cmd 单步 / --goal 换行分隔多步 / --mcp-server 接入 MCP 工具 / --brain 本地脑 LLM 决策）
        \\  wukong task list           列出任务（id/名称/状态/会话/事件数）
        \\  wukong task tree           按嵌套父链树形列出任务（含子树记账）
        \\  wukong task events <id> [--since N]  回放任务事件
        \\  wukong task kill <id>      终止任务（SIGTERM）
        \\  wukong session list        列出会话（id/名称/任务数/事件数）
        \\  wukong session create <name>  新建会话
        \\  wukong model serve [--bin <可执行>] [--port <端口>] [--crash-after <N>]  拉起并托管本地脑（LLM 决策后端）
        \\  wukong model status        查询本地脑托管状态（运行/健康/重启次数）
        \\  wukong model list          列出内置模型目录（名称/家族/参数量/上下文/约略体积）
        \\  wukong model recommend     分级配脑：按本机内存/显存档位推荐模型与量化
        \\  wukong attach [会话] [--since N]  进入会话事件流（q/d/detach/exit 或 EOF 分离）
        \\  wukong tui [会话] [--since N]  进入会话事件流（vaxis 全屏 markdown/高亮渲染；q 分离）
        \\
    , .{});
}

test {
    _ = @import("ipc.zig");
    _ = @import("instance_proto.zig");
    _ = @import("agent_loop.zig");
    // 工具/MCP 模块仅被 instance 惰性引用：测试构建须显式 import 才会分析其测试
    _ = @import("tools.zig");
    _ = @import("jsonrpc.zig");
    _ = @import("mcp.zig");
    // brain.zig 测试（含真 HTTP+SSE 往返）须显式接入，否则 `zig build test`
    // 惰性分析不覆盖，解析类回归会漏网（实测：\r 未剥导致 health 解析失败）。
    _ = @import("brain.zig");
    // instance.zig 的 decideStep 测试（LLM 决策全链路 / 脑不可达兜底 / SIGTERM 直退）
    // 同样依赖惰性分析显式接入——顶层 import 在 test 构建中不会强制分析其测试块。
    _ = @import("instance.zig");
    // model.zig 分级配脑纯函数测试（daemon 顶层引用，显式接入双保险）。
    _ = @import("model.zig");
    // tui.zig 事件→缓冲单测 + 其引用的 markdown.zig/highlight.zig 测试
    // （惰性分析须显式 import 才会执行子模块测试块）。
    _ = @import("tui.zig");
}
