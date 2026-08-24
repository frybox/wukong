// wukong（悟空）——tmux 式 client-server agent 外壳（架构设计 §13）
//
// 入口分派：`wukong --internal-daemon` → 守护进程（由 client-first 拉起）；
// `wukong info|kill-server` → 客户端；裸 `wukong` 等价 `wukong info`。
// M2.5 ① 只含守护进程生命周期 + client↔daemon IPC；session/agent 拓扑
// 在 M2.5 ②③ 落地。

const std = @import("std");
const daemon = @import("daemon.zig");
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
    if (std.mem.eql(u8, a, "info")) return client.run(root, .info);
    if (std.mem.eql(u8, a, "kill-server")) return client.run(root, .kill_server);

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
        \\
    , .{});
}

test {
    _ = @import("ipc.zig");
}
