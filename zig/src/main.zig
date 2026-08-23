// haomao（毫毛）—— Zig 版薄执行单元（定位见 docs/产品方向.md 第 6 节）
//
// 只实现 Runtime 层语义 + JSONL 协议：不做 TUI / ACP / LLM / TLS，
// Linux-only，strip 后 ≤1MB（NFR-1 硬门槛）。
// 当前为骨架：仅打通构建链路；JSONL 协议与执行语义自 M1 起实现，
// Zig 练手项目见 learning/zig/。

const std = @import("std");
const Io = std.Io;

pub fn main(init: std.process.Init) !void {
    var out_buf: [256]u8 = undefined;
    var out_fw: Io.File.Writer = .init(.stdout(), init.io, &out_buf);
    const out = &out_fw.interface;

    try out.writeAll("haomao 0.1.0 (skeleton)\n");
    try out.flush();
}

test "骨架占位" {
    // 首个真实模块（JSONL 请求解析）落地后替换为实质测试。
    try std.testing.expect(true);
}
