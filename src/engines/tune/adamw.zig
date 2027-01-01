//! AdamW 参数状态封装（FP32 主权重/一阶/二阶矩）；实际更新经
//! `tune/train_ops.zig` 的后端 `adamw` 算子，不直接依赖具体后端。

const std = @import("std");
const train_ops = @import("../../tune/train_ops.zig");
const B = train_ops.TrainBackend;

pub const Config = struct {
    lr: f32 = 2e-4,
    beta1: f32 = 0.9,
    beta2: f32 = 0.999,
    eps: f32 = 1e-8,
    weight_decay: f32 = 0.0,
};

pub const State = struct {
    b: B,
    w: []f32,
    m: []f32,
    v: []f32,
    step_count: i32 = 0,
    cfg: Config,

    pub fn init(b: B, n: usize, cfg: Config) !State {
        if (n == 0) return error.InvalidShape;
        const w = try b.allocZeroF32(n);
        errdefer b.freeF32(w);
        const m = try b.allocZeroF32(n);
        errdefer b.freeF32(m);
        const v = try b.allocZeroF32(n);
        return .{ .b = b, .w = w, .m = m, .v = v, .cfg = cfg };
    }

    pub fn deinit(self: *State) void {
        self.b.freeF32(self.w);
        self.b.freeF32(self.m);
        self.b.freeF32(self.v);
        self.* = undefined;
    }

    /// 在一个梯度上执行一步 AdamW；`grad` 长度必须等于参数长度。
    pub fn step(self: *State, grad: []const f32) void {
        std.debug.assert(grad.len == self.w.len);
        if (grad.len == 0) return;
        self.step_count += 1;
        self.b.adamw(self.w, grad, self.m, self.v, self.cfg.lr, self.cfg.beta1, self.cfg.beta2, self.cfg.eps, self.cfg.weight_decay, self.step_count);
    }
};
