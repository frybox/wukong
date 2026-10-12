//! 最小复现：怀疑 Zig 0.16.0 std.mem.findScalarPos（SIMD 路径）在特定
//! 长度/内容下不返回。houtou-spike selftest 的 SSE 行读取 livelock 现场
//! （gdb 抓包）正好是这个形态：seek=50 end=199 buffer[50]='\n'，
//! 线程卡死在 findScalarPos(contents, 50, '\n') 里出不来。
//!
//! 用途：独立验证 std bug 与我们的代码无关。若卡死 → 坐实 std 问题。
//! 运行：zig run src/findscalar_repro.zig（15 秒不输出即复现卡死）

const std = @import("std");

pub fn main() !void {
    // 还原现场：64KB 缓冲，前 50 字节是已消费的第一行 SSE 帧
    var buf: [65536]u8 = undefined;
    @memset(&buf, 'x');
    const line1 = "data: {\"choices\":[{\"delta\":{\"content\":\"本地\"}}]}";
    @memcpy(buf[0..line1.len], line1);
    buf[49] = '\n'; // 行1 结束（含）
    // 现场 dump：buffer[50..] = "\n\ndata: {\"choices\"...}\n\n..."
    buf[50] = '\n';
    buf[51] = '\n';
    const frame2 = "data: {\"choices\":[{\"delta\":{\"content\":\"脑\"}}]}";
    @memcpy(buf[52 .. 52 + frame2.len], frame2);
    buf[52 + frame2.len] = '\n';
    buf[53 + frame2.len] = '\n';

    const contents = buf[0 .. 54 + frame2.len]; // ≈ 现场 end=199 量级
    std.debug.print("before: len={d} contents[50]=0x{x}\n", .{ contents.len, contents[50] });

    // 现场调用形态：peekDelimiterInclusive 第一检查
    const found = std.mem.findScalarPos(u8, contents, 50, '\n');
    std.debug.print("after: found={any} (期望 50)\n", .{found});
}
