//! LoRA 低秩层的训练态（f32 主权重 A/B + 前向/反向累加）。
//!
//! 几何/尺度/初始化约定来自 `engines/lora.zig`（推理与训练共享）；算子与
//! 缓冲分配经 `tune/train_ops.zig` 的 `TrainBackend`，不直接依赖具体后端。

const std = @import("std");
const train_ops = @import("../../tune/train_ops.zig");
const lora_common = @import("../lora.zig");
const B = train_ops.TrainBackend;

pub const Layer = struct {
    rank: usize,
    in_dim: usize,
    out_dim: usize,
    scale: f32,
    a: []f32, // [rank][in_dim]
    b: []f32, // [out_dim][rank]

    /// 初始化 LoRA 参数：A 用小随机值，B 置零（初始增量恒为 0）。
    /// A/B 由后端分配；主机随机数用 page_allocator 暂存后上传。
    pub fn init(b: B, rank: usize, in_dim: usize, out_dim: usize, alpha: f32, seed: u64) !Layer {
        if (rank == 0 or in_dim == 0 or out_dim == 0) return error.InvalidShape;
        const page = std.heap.page_allocator;
        const a_host = try page.alloc(f32, lora_common.aLen(in_dim, rank));
        defer page.free(a_host);
        const b_host = try page.alloc(f32, lora_common.bLen(out_dim, rank));
        defer page.free(b_host);
        lora_common.initWeights(a_host, b_host, seed);
        const a = try b.allocF32(a_host.len);
        errdefer b.freeF32(a);
        const b_buf = try b.allocF32(b_host.len);
        b.upload(a, a_host);
        b.upload(b_buf, b_host);
        return .{
            .rank = rank,
            .in_dim = in_dim,
            .out_dim = out_dim,
            .scale = lora_common.scale(alpha, rank),
            .a = a,
            .b = b_buf,
        };
    }

    /// 前向累加：`out[t * out_dim + o] += scale * (x[t] A) B`（行连续布局）。
    pub fn forwardAdd(self: *const Layer, b: B, out: []f32, x: []const f32, tokens: usize, out_stride: usize, x_stride: usize) void {
        if (tokens == 0) return;
        std.debug.assert(out_stride == self.out_dim and x_stride == self.in_dim);
        std.debug.assert(out.len >= tokens * out_stride and x.len >= tokens * x_stride);
        b.loraForwardAdd(out[0 .. tokens * out_stride], x[0 .. tokens * x_stride], self.a, self.b, tokens, self.in_dim, self.out_dim, self.rank, self.scale);
    }

    /// 反向累加：更新 `dx`、`dA`、`dB`（行连续布局）。
    pub fn backwardAdd(self: *const Layer, b: B, dx: []f32, dA: []f32, dB: []f32, x: []const f32, dy: []const f32, tokens: usize, x_stride: usize, dy_stride: usize, dx_stride: usize) void {
        if (tokens == 0) return;
        std.debug.assert(dA.len >= self.rank * self.in_dim);
        std.debug.assert(dB.len >= self.out_dim * self.rank);
        std.debug.assert(dx_stride == self.in_dim and x_stride == self.in_dim and dy_stride == self.out_dim);
        std.debug.assert(x.len >= tokens * x_stride and dy.len >= tokens * dy_stride and dx.len >= tokens * dx_stride);
        b.loraBackwardAdd(dx[0 .. tokens * dx_stride], dA, dB, x[0 .. tokens * x_stride], dy[0 .. tokens * dy_stride], self.a, self.b, tokens, self.in_dim, self.out_dim, self.rank, self.scale);
    }
};
