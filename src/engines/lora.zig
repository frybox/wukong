//! LoRA 的引擎级公共约定（模型无关、后端无关）：推理 adapter 与训练共用。
//!
//! 布局与数值约定（与 `src/adapter.zig` 落盘格式、`src/backend.zig` 的
//! `LoraWeight`/`LoraHandle` 对齐）：
//!   A: [rank][in_dim] 行主序（a[r * in_dim + i]）
//!   B: [out_dim][rank] 行主序（b[o * rank + r]）
//!   增量 y = base(x) + scale * ((x A) B)，scale = alpha / rank。
//! 初始化：A 取 [-init_scale, init_scale) 的确定性小随机值，B 清零，
//! 因此初始化时低秩增量恒为 0（与基座逐值一致）。

const std = @import("std");

pub const init_scale: f32 = 0.02;

/// scale = alpha / rank。
pub fn scale(alpha: f32, rank: usize) f32 {
    return alpha / @as(f32, @floatFromInt(rank));
}

pub fn aLen(in_dim: usize, rank: usize) usize {
    return rank * in_dim;
}

pub fn bLen(out_dim: usize, rank: usize) usize {
    return out_dim * rank;
}

/// 用确定性 PRNG 填 A 并清零 B。
pub fn initWeights(a: []f32, b: []f32, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (a) |*v| v.* = (rnd.float(f32) * 2.0 - 1.0) * init_scale;
    @memset(b, 0);
}

test "LoRA 公共约定：scale 与初始化（B 为零、A 确定性）" {
    const a_alloc = std.testing.allocator;
    const a1 = try a_alloc.alloc(f32, aLen(4, 2));
    defer a_alloc.free(a1);
    const b1 = try a_alloc.alloc(f32, bLen(3, 2));
    defer a_alloc.free(b1);
    initWeights(a1, b1, 7);
    for (b1) |v| try std.testing.expectEqual(@as(f32, 0), v);
    const a2 = try a_alloc.alloc(f32, a1.len);
    defer a_alloc.free(a2);
    var b2 = [_]f32{ 1, 1, 1, 1, 1, 1 };
    initWeights(a2, b2[0..], 7);
    try std.testing.expectEqualSlices(f32, a1, a2);
    for (a1) |v| try std.testing.expect(@abs(v) <= init_scale);
    try std.testing.expectApproxEqAbs(@as(f32, 4), scale(16, 4), 0);
}
