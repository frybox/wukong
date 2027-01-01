//! MLP 块的训练前向/反向（CPU 参考实现）：
//!   out = Down( SwiGLU( Gate(h), Up(h) ) ) + LoRA 旁路
//!   h   = RMSNorm(x) * w
//! 基座权重冻结（`.f32` 或量化 `.quant`），只训练 gate/up/down 三个 LoRA。
//! 前向保存反向所需的激活（h、gate/up 的原始值、SwiGLU 输出），反向按
//! down → SwiGLU → gate/up → RMSNorm 的顺序回传，与推理前向的数学一致。

const std = @import("std");
const Allocator = std.mem.Allocator;
const backend = @import("../../backend.zig");
const backend_cpu = @import("../../backends/cpu/backend.zig");
const elementwise = @import("../../backends/cpu/elementwise.zig");
const host_ops = @import("../../backends/cpu/host_ops.zig");
const lora = @import("lora.zig");
const transpose = @import("../../backends/cpu/train_matmul.zig");

pub const MlpTrain = struct {
    hidden: usize,
    ff: usize,
    eps: f32,
    norm_w: []f32,
    gate_w: backend.LinearW,
    up_w: backend.LinearW,
    down_w: backend.LinearW,
    lora_gate: *lora.Layer,
    lora_up: *lora.Layer,
    lora_down: *lora.Layer,
};

/// 前向保存的激活与反向临时缓冲；`tokens` 固定，调用方持有生命周期。
pub const Cache = struct {
    x: []f32,
    h: []f32,
    gate: []f32,
    up: []f32,
    g_pre: []f32,
    u_pre: []f32,
    act: []f32,
    da: []f32,
    dg: []f32,
    du: []f32,
    dh: []f32,
    scratch: []f32,

    pub fn init(alloc: Allocator, tokens: usize, hidden: usize, ff: usize, rank: usize) !Cache {
        return .{
            .x = try alloc.alloc(f32, tokens * hidden),
            .h = try alloc.alloc(f32, tokens * hidden),
            .gate = try alloc.alloc(f32, tokens * ff),
            .up = try alloc.alloc(f32, tokens * ff),
            .g_pre = try alloc.alloc(f32, tokens * ff),
            .u_pre = try alloc.alloc(f32, tokens * ff),
            .act = try alloc.alloc(f32, tokens * ff),
            .da = try alloc.alloc(f32, tokens * ff),
            .dg = try alloc.alloc(f32, tokens * ff),
            .du = try alloc.alloc(f32, tokens * ff),
            .dh = try alloc.alloc(f32, tokens * hidden),
            .scratch = try alloc.alloc(f32, 2 * rank + 8),
        };
    }
};

pub const Grads = struct {
    dx: []f32,
    dA_gate: []f32,
    dB_gate: []f32,
    dA_up: []f32,
    dB_up: []f32,
    dA_down: []f32,
    dB_down: []f32,
};

fn zeroSlices(slices: []const []f32) void {
    for (slices) |s| @memset(s, 0);
}

/// 基座前向：out[t][o] = Σ_i W[o][i] * x[t][i]。量化权重逐行反量化后点积。
fn matvecBatch(alloc: Allocator, out: []f32, w: backend.LinearW, x: []const f32, tokens: usize, rows: usize, cols: usize) !void {
    switch (w) {
        .f32 => |m| {
            std.debug.assert(m.len == rows * cols);
            for (0..tokens) |t| {
                for (0..rows) |o| {
                    var acc: f32 = 0;
                    for (0..cols) |i| acc += m[o * cols + i] * x[t * cols + i];
                    out[t * rows + o] = acc;
                }
            }
        },
        .quant => |q| {
            std.debug.assert(q.rows == rows and q.cols() == cols);
            const row_buf = try alloc.alloc(f32, cols);
            defer alloc.free(row_buf);
            for (0..rows) |o| {
                backend_cpu.dequantRowInto(row_buf, q, o);
                for (0..tokens) |t| {
                    var acc: f32 = 0;
                    for (0..cols) |i| acc += row_buf[i] * x[t * cols + i];
                    out[t * rows + o] = acc;
                }
            }
        },
    }
}

pub fn forward(self: *const MlpTrain, alloc: Allocator, x: []const f32, out: []f32, cache: *Cache, tokens: usize) !void {
    const hidden = self.hidden;
    const ff = self.ff;
    @memcpy(cache.x[0 .. tokens * hidden], x[0 .. tokens * hidden]);
    for (0..tokens) |t| {
        elementwise.rmsNorm(cache.h[t * hidden ..][0..hidden], x[t * hidden ..][0..hidden], self.norm_w, self.eps);
    }
    try matvecBatch(alloc, cache.gate, self.gate_w, cache.h, tokens, ff, hidden);
    try matvecBatch(alloc, cache.up, self.up_w, cache.h, tokens, ff, hidden);
    // LoRA 旁路在基座输出上累加；scratch 需 rank 个 float。
    self.lora_gate.forwardAdd(cache.gate, cache.h, tokens, ff, hidden, cache.scratch);
    self.lora_up.forwardAdd(cache.up, cache.h, tokens, ff, hidden, cache.scratch);
    // SwiGLU 反向要原始 gate/up，先留一份。
    @memcpy(cache.g_pre[0 .. tokens * ff], cache.gate[0 .. tokens * ff]);
    @memcpy(cache.u_pre[0 .. tokens * ff], cache.up[0 .. tokens * ff]);
    @memcpy(cache.act[0 .. tokens * ff], cache.gate[0 .. tokens * ff]);
    for (0..tokens) |t| {
        host_ops.wk_host_swiglu(cache.act[t * ff ..].ptr, cache.up[t * ff ..].ptr, @intCast(ff));
    }
    try matvecBatch(alloc, out, self.down_w, cache.act, tokens, hidden, ff);
    self.lora_down.forwardAdd(out, cache.act, tokens, hidden, ff, cache.scratch);
}

pub fn backward(self: *const MlpTrain, alloc: Allocator, dy: []const f32, cache: *Cache, grads: *const Grads, tokens: usize) !void {
    const hidden = self.hidden;
    const ff = self.ff;
    // down：基座转置回传 + LoRA 回传，累加进 da。
    @memset(cache.da[0 .. tokens * ff], 0);
    try transpose.transposeMatvecBatchAdd(alloc, cache.da, dy, self.down_w, tokens, hidden, ff);
    self.lora_down.backwardAdd(cache.da, grads.dA_down, grads.dB_down, cache.act, dy, tokens, ff, hidden, ff, cache.scratch);
    // SwiGLU。
    for (0..tokens) |t| {
        host_ops.wk_host_swiglu_backward(
            cache.dg[t * ff ..].ptr,
            cache.du[t * ff ..].ptr,
            cache.g_pre[t * ff ..].ptr,
            cache.u_pre[t * ff ..].ptr,
            cache.da[t * ff ..].ptr,
            @intCast(ff),
        );
    }
    // gate / up：基座转置与 LoRA 回传都累加进 dh。
    @memset(cache.dh[0 .. tokens * hidden], 0);
    try transpose.transposeMatvecBatchAdd(alloc, cache.dh, cache.dg, self.gate_w, tokens, ff, hidden);
    try transpose.transposeMatvecBatchAdd(alloc, cache.dh, cache.du, self.up_w, tokens, ff, hidden);
    self.lora_gate.backwardAdd(cache.dh, grads.dA_gate, grads.dB_gate, cache.h, cache.dg, tokens, hidden, ff, hidden, cache.scratch);
    self.lora_up.backwardAdd(cache.dh, grads.dA_up, grads.dB_up, cache.h, cache.du, tokens, hidden, ff, hidden, cache.scratch);
    // RMSNorm。
    for (0..tokens) |t| {
        host_ops.wk_host_rms_norm_backward(
            grads.dx[t * hidden ..].ptr,
            cache.x[t * hidden ..].ptr,
            self.norm_w.ptr,
            cache.dh[t * hidden ..].ptr,
            @intCast(hidden),
            self.eps,
        );
    }
}

fn makeMlp(a: Allocator, hidden: usize, ff: usize, rank: usize, seed: u64) !MlpTrain {
    var prng = std.Random.DefaultPrng.init(seed);
    var rnd = prng.random();
    const mk = struct {
        fn w(self: *std.Random, n: usize, alloc: Allocator) ![]f32 {
            const v = try alloc.alloc(f32, n);
            for (v) |*p| p.* = (self.float(f32) * 2.0 - 1.0) * 0.3;
            return v;
        }
    }.w;
    const norm_w = try mk(&rnd, hidden, a);
    for (norm_w) |*p| p.* = 1.0 + 0.1 * (rnd.float(f32) * 2.0 - 1.0);
    const gate_w = try mk(&rnd, ff * hidden, a);
    const up_w = try mk(&rnd, ff * hidden, a);
    const down_w = try mk(&rnd, hidden * ff, a);
    const lg = try a.create(lora.Layer);
    errdefer a.destroy(lg);
    lg.* = try lora.Layer.init(a, rank, hidden, ff, 2.0 * @as(f32, @floatFromInt(rank)), seed);
    const lu = try a.create(lora.Layer);
    errdefer a.destroy(lu);
    lu.* = try lora.Layer.init(a, rank, hidden, ff, 2.0 * @as(f32, @floatFromInt(rank)), seed + 1);
    const ld = try a.create(lora.Layer);
    errdefer a.destroy(ld);
    ld.* = try lora.Layer.init(a, rank, ff, hidden, 2.0 * @as(f32, @floatFromInt(rank)), seed + 2);
    return .{
        .hidden = hidden,
        .ff = ff,
        .eps = 1e-5,
        .norm_w = norm_w,
        .gate_w = .{ .f32 = gate_w },
        .up_w = .{ .f32 = up_w },
        .down_w = .{ .f32 = down_w },
        .lora_gate = lg,
        .lora_up = lu,
        .lora_down = ld,
    };
}


/// 标量损失 L = Σ dy·out，只用于有限差分。
fn mlpLoss(mlp: *const MlpTrain, alloc: Allocator, xx: []const f32, cache: *Cache, tokens: usize, dy: []const f32) !f64 {
    const o = try alloc.alloc(f32, tokens * mlp.hidden);
    try forward(mlp, alloc, xx, o, cache, tokens);
    var l: f64 = 0;
    for (0..tokens * mlp.hidden) |j| l += @as(f64, dy[j]) * @as(f64, o[j]);
    return l;
}

test "MLP 训练步：全部梯度与有限差分一致" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const hidden = 4;
    const ff = 5;
    const rank = 2;
    const tokens = 2;
    var mlp = try makeMlp(alloc, hidden, ff, rank, 7);
    var cache = try Cache.init(alloc, tokens, hidden, ff, rank);
    const x = [_]f32{ 0.4, -1.1, 0.7, 2.0, -0.3, 0.9, -1.4, 0.2 };
    const dy = [_]f32{ 0.6, -0.2, 1.1, 0.4, -0.8, 0.3, 0.9, -1.2 };
    var out: [tokens * hidden]f32 = undefined;
    try forward(&mlp, alloc, &x, &out, &cache, tokens);

    const grads = Grads{
        .dx = try alloc.alloc(f32, tokens * hidden),
        .dA_gate = try alloc.alloc(f32, rank * hidden),
        .dB_gate = try alloc.alloc(f32, ff * rank),
        .dA_up = try alloc.alloc(f32, rank * hidden),
        .dB_up = try alloc.alloc(f32, ff * rank),
        .dA_down = try alloc.alloc(f32, rank * ff),
        .dB_down = try alloc.alloc(f32, hidden * rank),
    };
    zeroSlices(&.{ grads.dx, grads.dA_gate, grads.dB_gate, grads.dA_up, grads.dB_up, grads.dA_down, grads.dB_down });
    try backward(&mlp, alloc, &dy, &cache, &grads, tokens);

    const h: f32 = 1e-3;
    // dx：中心差分逐元素扰动输入。
    for (0..tokens * hidden) |i| {
        var xp = x;
        var xm = x;
        xp[i] += h;
        xm[i] -= h;
        const lp = try mlpLoss(&mlp, alloc, &xp, &cache, tokens, &dy);
        const lm = try mlpLoss(&mlp, alloc, &xm, &cache, tokens, &dy);
        const want = @as(f32, @floatCast((lp - lm) / (2.0 * h)));
        try std.testing.expectApproxEqAbs(want, grads.dx[i], 2e-2);
    }
    // LoRA 参数：A/B 各层。
    const checkParams = struct {
        fn run(m: *const MlpTrain, dup_alloc: Allocator, c: *Cache, n_tokens: usize, param: []f32, grad: []const f32, xx: []const f32, dyv: []const f32) !void {
            for (0..param.len) |i| {
                const orig = param[i];
                param[i] = orig + h;
                const lp = try mlpLoss(m, dup_alloc, xx, c, n_tokens, dyv);
                param[i] = orig - h;
                const lm = try mlpLoss(m, dup_alloc, xx, c, n_tokens, dyv);
                param[i] = orig;
                const want = @as(f32, @floatCast((lp - lm) / (2.0 * h)));
                try std.testing.expectApproxEqAbs(want, grad[i], 2e-2);
            }
        }
    }.run;
    try checkParams(&mlp, alloc, &cache, tokens, mlp.lora_gate.a, grads.dA_gate, &x, &dy);
    try checkParams(&mlp, alloc, &cache, tokens, mlp.lora_gate.b, grads.dB_gate, &x, &dy);
    try checkParams(&mlp, alloc, &cache, tokens, mlp.lora_up.a, grads.dA_up, &x, &dy);
    try checkParams(&mlp, alloc, &cache, tokens, mlp.lora_up.b, grads.dB_up, &x, &dy);
    try checkParams(&mlp, alloc, &cache, tokens, mlp.lora_down.a, grads.dA_down, &x, &dy);
    try checkParams(&mlp, alloc, &cache, tokens, mlp.lora_down.b, grads.dB_down, &x, &dy);
}

test "MLP 训练步：固定输入过拟合时 loss 下降" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const hidden = 4;
    const ff = 5;
    const rank = 2;
    const tokens = 2;
    var mlp = try makeMlp(alloc, hidden, ff, rank, 11);
    var cache = try Cache.init(alloc, tokens, hidden, ff, rank);
    const x = [_]f32{ 0.4, -1.1, 0.7, 2.0, -0.3, 0.9, -1.4, 0.2 };
    const target = [_]f32{ 0.5, -0.4, 0.9, 0.1, -0.6, 0.8, -0.2, 0.3 };
    const grads = Grads{
        .dx = try alloc.alloc(f32, tokens * hidden),
        .dA_gate = try alloc.alloc(f32, rank * hidden),
        .dB_gate = try alloc.alloc(f32, ff * rank),
        .dA_up = try alloc.alloc(f32, rank * hidden),
        .dB_up = try alloc.alloc(f32, ff * rank),
        .dA_down = try alloc.alloc(f32, rank * ff),
        .dB_down = try alloc.alloc(f32, hidden * rank),
    };
    const mA_g = try alloc.alloc(f32, rank * hidden);
    const vA_g = try alloc.alloc(f32, rank * hidden);
    const mB_g = try alloc.alloc(f32, ff * rank);
    const vB_g = try alloc.alloc(f32, ff * rank);
    const mA_u = try alloc.alloc(f32, rank * hidden);
    const vA_u = try alloc.alloc(f32, rank * hidden);
    const mB_u = try alloc.alloc(f32, ff * rank);
    const vB_u = try alloc.alloc(f32, ff * rank);
    const mA_d = try alloc.alloc(f32, rank * ff);
    const vA_d = try alloc.alloc(f32, rank * ff);
    const mB_d = try alloc.alloc(f32, hidden * rank);
    const vB_d = try alloc.alloc(f32, hidden * rank);
    zeroSlices(&.{ mA_g, vA_g, mB_g, vB_g, mA_u, vA_u, mB_u, vB_u, mA_d, vA_d, mB_d, vB_d });
    var out: [tokens * hidden]f32 = undefined;
    var first_loss: f64 = 0;
    var last_loss: f64 = 0;
    var step: c_int = 0;
    for (0..300) |_| {
        try forward(&mlp, alloc, &x, &out, &cache, tokens);
        var dy: [tokens * hidden]f32 = undefined;
        var loss: f64 = 0;
        for (0..tokens * hidden) |j| {
            const d = out[j] - target[j];
            dy[j] = d;
            loss += 0.5 * @as(f64, @floatCast(d * d));
        }
        if (step == 0) first_loss = loss;
        last_loss = loss;
        zeroSlices(&.{ grads.dx, grads.dA_gate, grads.dB_gate, grads.dA_up, grads.dB_up, grads.dA_down, grads.dB_down });
        try backward(&mlp, alloc, &dy, &cache, &grads, tokens);
        step += 1;
        host_ops.wk_host_adamw_f32(mlp.lora_gate.a.ptr, grads.dA_gate.ptr, mA_g.ptr, vA_g.ptr, @intCast(rank * hidden), 0.05, 0.9, 0.999, 1e-8, 0.0, step);
        host_ops.wk_host_adamw_f32(mlp.lora_gate.b.ptr, grads.dB_gate.ptr, mB_g.ptr, vB_g.ptr, @intCast(ff * rank), 0.05, 0.9, 0.999, 1e-8, 0.0, step);
        host_ops.wk_host_adamw_f32(mlp.lora_up.a.ptr, grads.dA_up.ptr, mA_u.ptr, vA_u.ptr, @intCast(rank * hidden), 0.05, 0.9, 0.999, 1e-8, 0.0, step);
        host_ops.wk_host_adamw_f32(mlp.lora_up.b.ptr, grads.dB_up.ptr, mB_u.ptr, vB_u.ptr, @intCast(ff * rank), 0.05, 0.9, 0.999, 1e-8, 0.0, step);
        host_ops.wk_host_adamw_f32(mlp.lora_down.a.ptr, grads.dA_down.ptr, mA_d.ptr, vA_d.ptr, @intCast(rank * ff), 0.05, 0.9, 0.999, 1e-8, 0.0, step);
        host_ops.wk_host_adamw_f32(mlp.lora_down.b.ptr, grads.dB_down.ptr, mB_d.ptr, vB_d.ptr, @intCast(hidden * rank), 0.05, 0.9, 0.999, 1e-8, 0.0, step);
    }
    try std.testing.expect(last_loss < first_loss * 0.2);
}
