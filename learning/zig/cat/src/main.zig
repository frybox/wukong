// 练手项目 A（Zig 轨道）：cat —— Rust 版 learning/rust/cat 的 Zig 镜像
//
// 学习要点（Rust / C++ 对照）：
//   - const/var 与无隐藏控制流：Zig 没有 constructor/destructor/运算符重载，
//     控制流全部显式（对应 C++ 的 RAII → Zig 用 defer 手动声明）
//   - slice：[]const u8 / buf[0..n]，usize 长度（对应 Rust &[u8] / &str）
//   - error union：!T + try（对应 Rust Result<T,E> + ?）
//     差异：Zig 错误集合只有"错误码"没有 payload（Rust 的 E 可携带数据）
//   - defer：作用域结束确定性执行（对应 Rust Drop，但作用于词法作用域，
//     且没有类型系统强制"只能执行一次"——纪律靠人）
//   - optional：?T + orelse / if-let 风格（对应 Rust Option）
//   - std.process.Init：Zig 0.16 新 main 签名，args/environ/gpa/io 一站式
//   - Io.File.Writer / Reader：0.16 的统一 IO 接口，缓冲 writer 必须 flush
//   - Io.Writer.fixed / Io.Reader.fixed：内存 sink/source，单元测试不用碰文件
//
// 用法：
//   zig build run -- 文件1 文件2      # 拼接文件到 stdout
//   echo hi | zig build run           # 无参数时透传 stdin
//   zig build test                    # 运行底部测试
//
// 双实现 footprint 对照（2026-08-20，同机 strip 后的 trivial cat）：
//   Rust  release (opt3)         391,576 B
//   Zig   ReleaseFast            516,200 B   ← 竟比 Rust 大，"Zig 更小"不成立于此场景
//   Zig   ReleaseSmall           147,208 B   ← 约 Rust 的 37%
//   （Rust 侧是 learning/rust/cat 默认 release profile，非主仓 release-dist；仅供参考，
//     正式对照以 M3 统一 bench 套件为准——见产品方向第 6 节）

const std = @import("std");
const Io = std.Io;

pub fn main(init: std.process.Init) !void {
    // arena：进程生命周期分配器，随进程退出整体回收——
    // wukong 哲学"Linux 管可靠地死亡"在内存分配上的映射：短命进程可以豪放用 arena
    const arena = init.arena.allocator();
    const io = init.io;

    // 0.16：命令行参数来自 init（旧版是 std.process.args()）
    const args = try init.minimal.args.toSlice(arena);

    // stdout 走缓冲 writer，全部写完后 flush 一次（忘记 flush = 输出丢失）
    var out_buf: [4096]u8 = undefined;
    var out_fw: Io.File.Writer = .init(.stdout(), io, &out_buf);
    const out = &out_fw.interface;

    var had_error = false;

    if (args.len <= 1) {
        // 无参数：stdin 透传（管道场景：echo hi | cat）
        catStdin(io, out) catch |err| {
            had_error = true;
            std.debug.print("cat: <stdin>: {s}\n", .{@errorName(err)});
        };
    } else {
        // 逐个文件拼接；单个文件失败不中断后续（与 GNU cat 行为一致）
        for (args[1..]) |path| {
            catPath(path, io, out) catch |err| {
                had_error = true;
                std.debug.print("cat: {s}: {s}\n", .{ path, @errorName(err) });
            };
        }
    }

    try out.flush();

    // main 返回 error → 进程非零退出（对应 Rust main 返回 Err）
    if (had_error) return error.SomeFilesFailed;
}

/// "-" 读 stdin，否则打开文件；defer 保证 close（无论成功还是错误路径）
fn catPath(path: []const u8, io: Io, out: *Io.Writer) !void {
    if (std.mem.eql(u8, path, "-")) return catStdin(io, out);

    const file = try Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);

    try catFile(file, io, out);
}

fn catStdin(io: Io, out: *Io.Writer) !void {
    try catFile(.stdin(), io, out);
}

/// cat 核心：把一个文件逐块拷到 writer
fn catFile(file: Io.File, io: Io, out: *Io.Writer) !void {
    // initStreaming：流式读取，不做 stat 预取（cat 不关心文件大小）
    var r_buf: [64 * 1024]u8 = undefined;
    var fr: Io.File.Reader = .initStreaming(file, io, &r_buf);
    try copyChunks(&fr.interface, out);
    // 等价的一行版（0.16 内置 reader→writer 流拷贝）：
    //   _ = try fr.interface.streamRemaining(out);
}

/// 逐块拷贝循环：读到 EOF（n == 0）为止
///
/// 抽出来是为了单元测试：参数是接口（*Io.Reader / *Io.Writer），
/// 测试时用 .fixed 内存实现，不碰真实文件——对应 Rust 里用泛型 + Vec<u8> 做测试
fn copyChunks(r: *Io.Reader, w: *Io.Writer) !void {
    var chunk: [16 * 1024]u8 = undefined;
    while (true) {
        const n = try r.readSliceShort(&chunk);
        if (n == 0) break; // EOF
        try w.writeAll(chunk[0..n]);
    }
}

// ============================================================
// 测试（zig build test）
// ============================================================

test "copyChunks：基本拷贝与多字节循环" {
    // Reader.fixed：内存 source；Writer.fixed：内存 sink（满了报 WriteFailed）
    var r: Io.Reader = .fixed("hello, zig cat");
    var sink: [64]u8 = undefined;
    var w: Io.Writer = .fixed(&sink);

    try copyChunks(&r, &w);
    // buffered()：尚未 drain 的内容（fixed 模式 = 已写入的全部）
    try std.testing.expectEqualStrings("hello, zig cat", w.buffered());
}

test "copyChunks：跨多个 chunk 的大输入" {
    // 40KB > 16KB chunk，验证循环多轮拷贝与边界
    var src: [40 * 1024]u8 = undefined;
    for (&src, 0..) |*b, i| b.* = @intCast(i % 251);

    var r: Io.Reader = .fixed(&src);
    var sink: [40 * 1024]u8 = undefined;
    var w: Io.Writer = .fixed(&sink);

    try copyChunks(&r, &w);
    try std.testing.expectEqualSlices(u8, &src, w.buffered());
}

test "catPath：真实文件端到端" {
    // std.testing.io：测试专用的 Io 实例（0.16 里文件操作都要传 io）
    const io = std.testing.io;
    const path = "zig-cat-test.tmp";

    // 准备：创建文件并写入内容
    {
        const f = try Io.Dir.cwd().createFile(io, path, .{});
        defer f.close(io);
        var buf: [256]u8 = undefined;
        var fw: Io.File.Writer = .init(f, io, &buf);
        try fw.interface.writeAll("line1\nline2\n");
        try fw.interface.flush();
    }

    // 执行：catPath 到内存 sink
    var sink: [256]u8 = undefined;
    var w: Io.Writer = .fixed(&sink);
    try catPath(path, io, &w);
    try std.testing.expectEqualStrings("line1\nline2\n", w.buffered());

    // 收尾：删临时文件（defer 只管作用域内，测试收尾显式删）
    try Io.Dir.cwd().deleteFile(io, path);
}

test "catPath：不存在的文件报 FileNotFound" {
    const io = std.testing.io;
    var sink: [16]u8 = undefined;
    var w: Io.Writer = .fixed(&sink);
    // expectError：Zig 测试错误路径的标准写法（对应 #[should_panic] / Result 断言）
    try std.testing.expectError(error.FileNotFound, catPath("no/such/file", io, &w));
}
