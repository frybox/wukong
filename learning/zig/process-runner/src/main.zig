// 练手项目 C（Zig 轨道）：process runner —— Rust 版 learning/rust/process-runner 的 Zig 镜像
//
// 学习要点（Rust / C++ 对照）：
//   - std.process.spawn(io, SpawnOptions)：0.16 新签名（旧版是 Child.init(argv, gpa) + child.spawn()）
//     argv / cwd / stdin / stdout / stderr 全在 SpawnOptions 一处声明，
//     对照 Rust Command builder 链式调用，对照 C++ 的 posix_spawn / fork+exec
//   - StdIo union：.inherit / .ignore / .pipe / .file / .close
//     （对照 Rust Stdio::inherit()/null()/piped()；.ignore 即 /dev/null）
//   - child.stdout: ?Io.File——spawn 成功后才是非 null；管道读取复用 cat 的 Io.File.Reader，
//     EOF = readSliceShort 返回 0（子进程退出 ⇒ 写端关闭 ⇒ 读端看到 EOF）
//   - "取走置空"（child.stdout = null）对照 Rust child.stdout.take()：
//     不置空的话 wait() 收尾会 close 这个 fd，读线程手里的 fd 就成了悬垂副本；
//     Rust 靠所有权系统强制 take-then-move，Zig 没有所有权检查，唯一性全靠纪律
//     （fd-guard 项目 F 的主题，也是 wukong runtime 里 fd 管理的日常）
//   - std.Thread：0.16 里线程函数必须返回 void、join() 也只返回 void——
//     线程结果必须经指针参数写出（对照 Rust move 闭包 + join().unwrap() 拿返回值）
//   - Term tagged union：.exited: u8 / .signal: SIG / .stopped / .unknown，
//     对照 Rust ExitStatus + status.code() -> Option<i32> 的两层拆包；
//     Zig 的 union(enum) 一个类型一步到位，switch 强制穷尽所有分支
//   - child.kill(io)：SIGKILL + 内部 wait 收尸 + 清理管道（之后 id == null，不可再 wait）；
//     0.16 没有 try_wait（Rust 有）——轮询/超时场景要么自己包一层，要么用
//     std.process.run 的 timeout 参数；run 内部用 Io.File.MultiReader 单线程复用
//     两个管道，是不开线程的 event-driven 写法（wukong 主线哲学）
//   - arena + ArrayList(u8)：对照 Rust read_to_end 的 Vec<u8>；arena 免去手动 free
//
// 用法：
//   zig build run -- ls -la
//   zig build run -- sh -c 'echo stdout; echo stderr >&2; exit 3'
//   zig build test
//
// 双实现 footprint 对照（2026-08-20，同机 strip 后）：
//   Rust  release (opt3)         457,136 B
//   Zig   ReleaseFast            524,168 B   ← 与 cat 同规律：比 Rust 默认 release 略大
//   Zig   ReleaseSmall           149,240 B   ← 约 Rust 的 33%
//   （Rust 侧是 learning/rust/process-runner 默认 release profile，非主仓 release-dist；仅供参考，
//     正式对照以 M3 统一 bench 套件为准——见产品方向第 6 节）

const std = @import("std");
const Io = std.Io;

pub fn main(init: std.process.Init) !void {
    // arena：子进程输出用 arena 收集，随进程退出整体回收
    const arena = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(arena);

    if (args.len < 2) {
        std.debug.print("用法: {s} <命令> [参数...]\n", .{args[0]});
        std.process.exit(1);
    }

    // 对照 Rust：Command::new(cmd).args(cmd_args)
    //   .stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()
    // argv[0] 不含 '/' 时按 PATH 解析（与 Rust Command 一致）
    var child = try std.process.spawn(io, .{
        .argv = args[1..],
        .stdin = .ignore,
        .stdout = .pipe,
        .stderr = .pipe,
    });
    const pid = child.id.?; // posix 下是 pid_t；wait/kill 之后会置 null
    std.debug.print("启动进程 PID={d}\n", .{pid});

    // 取走管道读端并置空原位（见头部注释：不置空则 wait() 收尾会重复 close）
    const stdout_file = child.stdout orelse return error.NoStdoutPipe;
    child.stdout = null;
    const stderr_file = child.stderr orelse return error.NoStderrPipe;
    child.stderr = null;

    // 两个读线程各持一个管道读端 + 一个结果 ArrayList 指针（并行读，防管道死锁）
    var stdout_data: std.ArrayList(u8) = .empty;
    var stderr_data: std.ArrayList(u8) = .empty;

    const stdout_thread = std.Thread.spawn(.{}, drainPipe, .{ stdout_file, io, arena, &stdout_data }) catch |err| {
        stdout_file.close(io); // spawn 失败时 fd 还没进被调函数，自己收
        return err;
    };
    const stderr_thread = std.Thread.spawn(.{}, drainPipe, .{ stderr_file, io, arena, &stderr_data }) catch |err| {
        stderr_file.close(io);
        stdout_thread.join(); // 等已启动的读线程自然结束，别在它写 out 时退出进程
        return err;
    };

    // 阻塞等待子进程退出；wait 收尾清理子进程本体资源（收尸）
    const term = try child.wait(io);

    // 子进程退出 ⇒ 管道写端关闭 ⇒ 读线程看到 EOF ⇒ join 立即返回
    stdout_thread.join();
    stderr_thread.join();

    // 回放：stdout / stderr 分流（与 Rust 版一致：数据归位，状态行与汇总走 stdout）
    var out_buf: [4096]u8 = undefined;
    var out_fw: Io.File.Writer = .init(.stdout(), io, &out_buf);
    const out = &out_fw.interface;

    var err_buf: [4096]u8 = undefined;
    var err_fw: Io.File.Writer = .init(.stderr(), io, &err_buf);
    const err = &err_fw.interface;

    try out.writeAll(stdout_data.items);
    try err.writeAll(stderr_data.items);

    // Term：tagged union，switch 穷尽四种退出方式（对照 Rust code() 是 Option 的两分支）
    try out.print("---\n进程 PID={d} 退出\n", .{pid});
    switch (term) {
        .exited => |code| try out.print("退出码: {d}\n", .{code}),
        .signal => |sig| try out.print("被信号终止 (signal {d})\n", .{@intFromEnum(sig)}),
        .stopped, .unknown => try out.print("异常终止: {s}\n", .{@tagName(term)}),
    }

    // 缓冲 writer 最后统一 flush（忘记 flush = 输出丢失，cat 项目的老教训）
    try out.flush();
    try err.flush();
}

/// 把一个管道读端的全部内容搬到 out（对照 Rust 线程闭包里的 read_to_end）。
/// 线程函数必须返回 void：结果经 out 指针写出；fd 由本函数关闭——
/// 它是取走后的唯一所有者，defer 保证正常/错误路径都关。
fn drainPipe(file: Io.File, io: Io, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) void {
    defer file.close(io);

    var r_buf: [4096]u8 = undefined;
    var fr: Io.File.Reader = .init(file, io, &r_buf);

    var chunk: [4096]u8 = undefined;
    while (true) {
        // 读错误：放弃剩余数据（对照 Rust 的 .ok() 吞错）
        const n = fr.interface.readSliceShort(&chunk) catch return;
        if (n == 0) break; // EOF：对端（子进程）已关闭写端
        out.appendSlice(alloc, chunk[0..n]) catch return; // OOM：同样放弃
    }
}

// ============================================================
// 测试（zig build test）
// ============================================================

test "退出码：子进程 exit 3 原样返回" {
    const io = std.testing.io;
    var child = try std.process.spawn(io, .{
        .argv = &.{ "sh", "-c", "exit 3" },
        .stdin = .ignore,
        .stdout = .pipe,
        .stderr = .pipe,
    });
    const term = try child.wait(io);
    // 已知 active 字段可直接 . 取值（safety 检查兜底，取错字段会 panic 而非 UB）
    try std.testing.expectEqual(@as(u8, 3), term.exited);
}

test "信号终止：kill -9 后 Term 是 .signal" {
    const io = std.testing.io;
    var child = try std.process.spawn(io, .{
        .argv = &.{ "sh", "-c", "kill -9 $$" },
        .stdin = .ignore,
        .stdout = .pipe,
        .stderr = .pipe,
    });
    const term = try child.wait(io);
    try std.testing.expect(term == .signal); // 运行时判别 active 字段（对照 if let / matches!）
    try std.testing.expectEqual(std.posix.SIG.KILL, term.signal);
}

test "kill()：SIGKILL + 收尸 + 清理，之后不可再 wait" {
    const io = std.testing.io;
    var child = try std.process.spawn(io, .{
        .argv = &.{ "sleep", "30" },
        .stdin = .ignore,
        .stdout = .pipe,
        .stderr = .pipe,
    });
    child.kill(io); // 立即返回：内部已 wait 收尸并把管道 fd 一并关闭
    // kill 之后：id 置 null、管道字段置 null——再 wait 会触发 assert（不可收尸两次）
    try std.testing.expect(child.id == null);
    try std.testing.expect(child.stdout == null and child.stderr == null);
}

test "端到端：take 置空 + 读线程捕获子进程 stdout" {
    const io = std.testing.io;
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();

    var child = try std.process.spawn(io, .{
        .argv = &.{ "sh", "-c", "echo captured" },
        .stdin = .ignore,
        .stdout = .pipe,
        .stderr = .pipe,
    });
    // 主路径同款：取走置空，读端所有权移交线程
    const stdout_file = child.stdout.?;
    child.stdout = null;
    const stderr_file = child.stderr.?;
    child.stderr = null;

    var got: std.ArrayList(u8) = .empty;
    const t = try std.Thread.spawn(.{}, drainPipe, .{ stdout_file, io, arena.allocator(), &got });
    _ = try child.wait(io);
    t.join();
    stderr_file.close(io); // 没读它，但取走了就得自己关

    try std.testing.expectEqualStrings("captured\n", got.items);
}

test "std.process.run：一次性收集（对照 Rust Command::output()）" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();

    // run = spawn + 双管道收集 + wait 一步到位；timeout 参数可做超时控制
    // （内部 Io.File.MultiReader 单线程复用两管道，不开线程）
    const result = try std.process.run(arena.allocator(), std.testing.io, .{
        .argv = &.{ "sh", "-c", "echo out; echo err 1>&2; exit 7" },
    });
    try std.testing.expectEqualStrings("out\n", result.stdout);
    try std.testing.expectEqualStrings("err\n", result.stderr);
    try std.testing.expectEqual(@as(u8, 7), result.term.exited);
}
