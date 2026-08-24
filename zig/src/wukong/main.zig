// wukong（悟空）——tmux 式 client-server agent 外壳（架构设计 §13）
//
// 入口分派：`wukong --internal-daemon` → 守护进程（由 client-first 拉起）；
// `wukong --internal-instance` → agent 实例进程（由 daemon 拉起）；
// `wukong info|kill-server|task <sub>` → 客户端；裸 `wukong` 等价 `wukong info`。
// M2.5 ② 落地任务对象与 agent 实例骨架；session/agent 拓扑后续落地。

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

    usage();
    return 2;
}

/// `wukong task <sub>`：spawn <name> / list / events <id> [--since N] / kill <id>。
fn taskCommand(root: *const std.process.Init) u8 {
    var it = root.minimal.args.iterate();
    _ = it.next(); // argv[0]
    _ = it.next(); // "task"
    const sub = it.next() orelse {
        usage();
        return 2;
    };

    if (std.mem.eql(u8, sub, "spawn")) {
        // 语法：spawn <name...> [--cmd <命令...>]。name 取到 --cmd 为止；
        // --cmd 之后的剩余参数以空格拼接为命令串（--cmd 缺命令 → 用法错误）。
        var name_parts: std.ArrayList([]const u8) = .empty;
        defer name_parts.deinit(root.gpa);
        var cmd_parts: std.ArrayList([]const u8) = .empty;
        defer cmd_parts.deinit(root.gpa);
        var in_cmd = false;
        while (it.next()) |p| {
            if (!in_cmd and std.mem.eql(u8, p, "--cmd")) {
                in_cmd = true;
                continue;
            }
            if (in_cmd) {
                cmd_parts.append(root.gpa, p) catch return 3;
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
        const name = std.mem.join(root.gpa, " ", name_parts.items) catch return 3;
        defer root.gpa.free(name);
        const cmd: ?[]const u8 = if (cmd_parts.items.len == 0)
            null
        else blk: {
            const c = std.mem.join(root.gpa, " ", cmd_parts.items) catch return 3;
            break :blk c;
        };
        defer if (cmd) |c| root.gpa.free(c);
        return client.run(root, .{ .task_spawn = .{ .name = name, .cmd = cmd } });
    }
    if (std.mem.eql(u8, sub, "list")) {
        return client.run(root, .task_list);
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

fn usage() void {
    std.debug.print(
        \\wukong — 悟空 agent 外壳
        \\用法：
        \\  wukong              查看守护进程信息（等价 wukong info）
        \\  wukong info         守护进程 pid / socket / 版本
        \\  wukong kill-server  停止守护进程
        \\  wukong task spawn <name> [--cmd <命令>]   派生任务，可选执行一条 shell 命令
        \\  wukong task list           列出任务（id/名称/状态/事件数）
        \\  wukong task events <id> [--since N]  回放任务事件
        \\  wukong task kill <id>      终止任务（SIGTERM）
        \\
    , .{});
}

test {
    _ = @import("ipc.zig");
    _ = @import("instance_proto.zig");
}
