// 练手项目 B（Zig 轨道）：echo server —— Rust 版 learning/rust/echo-server 的 Zig 镜像
//
// 学习要点（Rust / C++ 对照）：
//   - Io.net.IpAddress / listen / accept：0.16 网络三件套（旧版是 std.net.Address）
//   - std.Thread.spawn：每连接一个线程（对应 Rust thread::spawn）
//     差异：Zig 没有闭包，参数以 tuple 显式传入；没有 'static 约束检查器，
//     把栈上数据指针传给线程是未定义行为风险，全靠自觉（Rust 直接编译报错）
//   - detach vs join：detach 后不可再 join；对应 C++ std::thread::detach
//   - Stream.Reader / Stream.Writer：0.16 流读写接口，echo = 读一块写回一块
//   - while (true) + break：Zig 有 loop 标签（outer: while...break :outer）
//   - catch |err| 分支：错误处理不打断 accept 主循环
//
// 用法：
//   zig build run -- [端口]        # 默认 8080
//   另一终端：nc 127.0.0.1 8080
//   zig build test
//
// 双实现 footprint 对照（2026-08-20，同机 strip 后）：
//   见 learning/zig/cat 注释；本项目体量与 cat 同量级，正式对照以 M3 bench 为准

const std = @import("std");
const Io = std.Io;

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(arena);

    // 端口解析：parseInt 返回 error union，catch 兜底默认值（对照 Rust unwrap_or）
    const port: u16 = if (args.len > 1)
        std.fmt.parseInt(u16, args[1], 10) catch 8080
    else
        8080;

    const address = Io.net.IpAddress.parse("127.0.0.1", port) catch unreachable;
    // listen 返回 Server；deinit 释放监听 socket（defer 确定性收尾）
    var server = try address.listen(io, .{});
    defer server.deinit(io);

    std.debug.print("echo server 监听 127.0.0.1:{d}\n", .{port});

    while (true) {
        // accept 阻塞等待新连接；失败（如 fd 耗尽）只报错继续
        const stream = server.accept(io) catch |err| {
            std.debug.print("accept 错误: {s}\n", .{@errorName(err)});
            continue;
        };

        // 每连接一个线程：spawn(配置, 函数, 参数 tuple)。
        // stream 是值类型（内部就是一个 fd 句柄），move 语义天然成立。
        // spawn 失败时必须自己 close（没有 defer 帮忙——stream 尚未进入被调函数作用域）
        const thread = std.Thread.spawn(.{}, handleClient, .{ stream, io }) catch |err| {
            stream.close(io);
            std.debug.print("spawn 线程失败: {s}\n", .{@errorName(err)});
            continue;
        };
        thread.detach(); // 不 join：连接线程自生自灭，进程退出时随进程回收
    }
}

/// 单连接处理：读一块、原样写回，直到对端断开（read 返回 0）
fn handleClient(stream: Io.net.Stream, io: Io) void {
    // defer 在函数入口就挂上：后面任何 return/错误路径都会 close
    defer stream.close(io);

    var r_buf: [4096]u8 = undefined;
    var w_buf: [4096]u8 = undefined;
    var fr: Io.net.Stream.Reader = .init(stream, io, &r_buf);
    var fw: Io.net.Stream.Writer = .init(stream, io, &w_buf);

    var total: usize = 0;
    defer std.debug.print("客户端断开，共回显 {d} 字节\n", .{total});

    var chunk: [4096]u8 = undefined;
    while (true) {
        const n = fr.interface.readSliceShort(&chunk) catch |err| {
            std.debug.print("读错误: {s}\n", .{@errorName(err)});
            return;
        };
        if (n == 0) break; // 对端关闭
        fw.interface.writeAll(chunk[0..n]) catch |err| {
            std.debug.print("写错误: {s}\n", .{@errorName(err)});
            return;
        };
        fw.interface.flush() catch |err| {
            std.debug.print("flush 错误: {s}\n", .{@errorName(err)});
            return;
        };
        total += n;
    }
}

// ============================================================
// 测试
// ============================================================

test "回显核心逻辑：读一块写一块" {
    // 不碰网络：直接验证"拷贝即回显"的等价逻辑（内存 source/sink）
    // 真正的网络 echo 由集成验证（nc）覆盖，见项目注释用法
    var r: Io.Reader = .fixed("ping\npong\n");
    var sink: [64]u8 = undefined;
    var w: Io.Writer = .fixed(&sink);

    var total: usize = 0;
    var chunk: [4]u8 = undefined; // 故意用小块，验证多轮循环
    while (true) {
        const n = try r.readSliceShort(&chunk);
        if (n == 0) break;
        try w.writeAll(chunk[0..n]);
        total += n;
    }
    try std.testing.expectEqualStrings("ping\npong\n", w.buffered());
    try std.testing.expectEqual(@as(usize, 10), total);
}

test "端口解析：合法与非法输入" {
    try std.testing.expectEqual(@as(u16, 9000), try std.fmt.parseInt(u16, "9000", 10));
    // 非法端口兜底为默认值（与 main 中 catch 8080 同语义）
    try std.testing.expectEqual(@as(u16, 8080), std.fmt.parseInt(u16, "not-a-port", 10) catch 8080);
    try std.testing.expectEqual(@as(u16, 8080), std.fmt.parseInt(u16, "99999", 10) catch 8080);
}
