//! Qwen3.5 训练引擎（CPU 参考实现，模型相关；对应 engines/infer/qwen35.zig）：
//!   * GGUF 加载：从 Qwen3.5 GGUF 构建整模型训练底座（load）
//!   * 块训练步：SwiGLU MLP（MlpTrain）、全注意力（AttnTrain）、GDN（GdnTrain）
//!   * 整模型 teacher-forcing 前向/反向与梯度分配（Model/Cache/Grads/forward/backward/buildGrads）
//! 基座权重冻结，只训练各线性层的 LoRA（embedding 梯度只计算、不更新）。
//! 反向顺序与推理前向数学一致；数值对拍与过拟合测试见文末。

const std = @import("std");
const Allocator = std.mem.Allocator;
const backend = @import("../../backend.zig");
const backend_cpu = @import("../../backends/cpu/backend.zig");
const elementwise = @import("../../backends/cpu/elementwise.zig");
const host_ops = @import("../../backends/cpu/host_ops.zig");
const gguf = @import("../../gguf.zig");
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
pub const MlpCache = struct {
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

    pub fn init(alloc: Allocator, tokens: usize, hidden: usize, ff: usize, rank: usize) !MlpCache {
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

pub const MlpGrads = struct {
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

pub fn mlpForward(self: *const MlpTrain, alloc: Allocator, x: []const f32, out: []f32, cache: *MlpCache, tokens: usize) !void {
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

pub fn mlpBackward(self: *const MlpTrain, alloc: Allocator, dy: []const f32, cache: *MlpCache, grads: *const MlpGrads, tokens: usize) !void {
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
fn mlpLoss(mlp: *const MlpTrain, alloc: Allocator, xx: []const f32, cache: *MlpCache, tokens: usize, dy: []const f32) !f64 {
    const o = try alloc.alloc(f32, tokens * mlp.hidden);
    try mlpForward(mlp, alloc, xx, o, cache, tokens);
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
    var cache = try MlpCache.init(alloc, tokens, hidden, ff, rank);
    const x = [_]f32{ 0.4, -1.1, 0.7, 2.0, -0.3, 0.9, -1.4, 0.2 };
    const dy = [_]f32{ 0.6, -0.2, 1.1, 0.4, -0.8, 0.3, 0.9, -1.2 };
    var out: [tokens * hidden]f32 = undefined;
    try mlpForward(&mlp, alloc, &x, &out, &cache, tokens);

    const grads = MlpGrads{
        .dx = try alloc.alloc(f32, tokens * hidden),
        .dA_gate = try alloc.alloc(f32, rank * hidden),
        .dB_gate = try alloc.alloc(f32, ff * rank),
        .dA_up = try alloc.alloc(f32, rank * hidden),
        .dB_up = try alloc.alloc(f32, ff * rank),
        .dA_down = try alloc.alloc(f32, rank * ff),
        .dB_down = try alloc.alloc(f32, hidden * rank),
    };
    zeroSlices(&.{ grads.dx, grads.dA_gate, grads.dB_gate, grads.dA_up, grads.dB_up, grads.dA_down, grads.dB_down });
    try mlpBackward(&mlp, alloc, &dy, &cache, &grads, tokens);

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
        fn run(m: *const MlpTrain, dup_alloc: Allocator, c: *MlpCache, n_tokens: usize, param: []f32, grad: []const f32, xx: []const f32, dyv: []const f32) !void {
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
    var cache = try MlpCache.init(alloc, tokens, hidden, ff, rank);
    const x = [_]f32{ 0.4, -1.1, 0.7, 2.0, -0.3, 0.9, -1.4, 0.2 };
    const target = [_]f32{ 0.5, -0.4, 0.9, 0.1, -0.6, 0.8, -0.2, 0.3 };
    const grads = MlpGrads{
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
        try mlpForward(&mlp, alloc, &x, &out, &cache, tokens);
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
        try mlpBackward(&mlp, alloc, &dy, &cache, &grads, tokens);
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

pub const AttnTrain = struct {
    hidden: usize,
    heads: usize,
    kv_heads: usize,
    hd: usize,
    rotary_dim: usize,
    eps: f32,
    rope_base: f32,
    attn_norm: []f32,
    q_w: backend.LinearW,
    k_w: backend.LinearW,
    v_w: backend.LinearW,
    o_w: backend.LinearW,
    q_norm: []f32,
    k_norm: []f32,
    lora_q: *lora.Layer,
    lora_k: *lora.Layer,
    lora_v: *lora.Layer,
    lora_out: *lora.Layer,

    pub fn qDim(self: *const AttnTrain) usize {
        return self.heads * self.hd;
    }
    pub fn kvDim(self: *const AttnTrain) usize {
        return self.kv_heads * self.hd;
    }
};

/// 前向保存的激活与反向临时缓冲；`tokens` 固定，调用方持有生命周期。
pub const AttnCache = struct {
    x: []f32,
    h: []f32,
    qg: []f32,
    q_raw: []f32,
    q: []f32,
    gate: []f32,
    k_raw: []f32,
    k: []f32,
    v: []f32,
    gout: []f32,
    out: []f32,
    dq: []f32,
    dk: []f32,
    dv: []f32,
    dgate: []f32,
    dqg: []f32,
    dgout: []f32,
    dh: []f32,
    scratch: []f32,

    pub fn init(alloc: Allocator, tokens: usize, self: *const AttnTrain) !AttnCache {
        const qd = self.qDim();
        const kvd = self.kvDim();
        return .{
            .x = try alloc.alloc(f32, tokens * self.hidden),
            .h = try alloc.alloc(f32, tokens * self.hidden),
            .qg = try alloc.alloc(f32, tokens * 2 * qd),
            .q_raw = try alloc.alloc(f32, tokens * qd),
            .q = try alloc.alloc(f32, tokens * qd),
            .gate = try alloc.alloc(f32, tokens * qd),
            .k_raw = try alloc.alloc(f32, tokens * kvd),
            .k = try alloc.alloc(f32, tokens * kvd),
            .v = try alloc.alloc(f32, tokens * kvd),
            .gout = try alloc.alloc(f32, tokens * qd),
            .out = try alloc.alloc(f32, tokens * self.hidden),
            .dq = try alloc.alloc(f32, tokens * qd),
            .dk = try alloc.alloc(f32, tokens * kvd),
            .dv = try alloc.alloc(f32, tokens * kvd),
            .dgate = try alloc.alloc(f32, tokens * qd),
            .dqg = try alloc.alloc(f32, tokens * 2 * qd),
            .dgout = try alloc.alloc(f32, tokens * qd),
            .dh = try alloc.alloc(f32, tokens * self.hidden),
            .scratch = try alloc.alloc(f32, 2 * tokens + self.hd + 8),
        };
    }
};

pub const AttnGrads = struct {
    dx: []f32,
    dA_q: []f32,
    dB_q: []f32,
    dA_k: []f32,
    dB_k: []f32,
    dA_v: []f32,
    dB_v: []f32,
    dA_out: []f32,
    dB_out: []f32,
};
/// 基座前向：out[t][o] = Σ_i W[o][i] * x[t][i]。量化权重逐行反量化后点积。
fn ropeRow(x: []f32, heads: usize, hd: usize, rotary_dim: usize, pos: u32, base: f32) void {
    // 只旋转每个头的前 rotary_dim 维，与 wk_host_rope_neox_backward 配对。
    for (0..heads) |hh| {
        const head = x[hh * hd ..][0..hd];
        host_ops.wk_host_rope_neox(head[0..rotary_dim].ptr, 1, @intCast(rotary_dim), @intCast(pos), base);
    }
}

pub fn attnForward(self: *const AttnTrain, alloc: Allocator, x: []const f32, out: []f32, cache: *AttnCache, tokens: usize, pos0: u32) !void {
    const hidden = self.hidden;
    const hd = self.hd;
    const qd = self.qDim();
    const kvd = self.kvDim();
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    @memcpy(cache.x[0 .. tokens * hidden], x[0 .. tokens * hidden]);
    for (0..tokens) |t| {
        elementwise.rmsNorm(cache.h[t * hidden ..][0..hidden], x[t * hidden ..][0..hidden], self.attn_norm, self.eps);
    }
    // qg：基座 + LoRA，然后逐头拆成 q 与 gate。
    try matvecBatch(alloc, cache.qg, self.q_w, cache.h, tokens, 2 * qd, hidden);
    self.lora_q.forwardAdd(cache.qg, cache.h, tokens, 2 * qd, hidden, cache.scratch);
    for (0..tokens) |t| {
        for (0..self.heads) |hh| {
            @memcpy(cache.q[t * qd + hh * hd ..][0..hd], cache.qg[t * 2 * qd + hh * 2 * hd ..][0..hd]);
            @memcpy(cache.gate[t * qd + hh * hd ..][0..hd], cache.qg[t * 2 * qd + hh * 2 * hd + hd ..][0..hd]);
        }
    }
    @memcpy(cache.q_raw[0 .. tokens * qd], cache.q[0 .. tokens * qd]);
    try matvecBatch(alloc, cache.k, self.k_w, cache.h, tokens, kvd, hidden);
    self.lora_k.forwardAdd(cache.k, cache.h, tokens, kvd, hidden, cache.scratch);
    @memcpy(cache.k_raw[0 .. tokens * kvd], cache.k[0 .. tokens * kvd]);
    try matvecBatch(alloc, cache.v, self.v_w, cache.h, tokens, kvd, hidden);
    self.lora_v.forwardAdd(cache.v, cache.h, tokens, kvd, hidden, cache.scratch);
    // 逐头归一化（q/k 各用自己的 norm 权重）。
    for (0..tokens) |t| {
        for (0..self.heads) |hh| {
            elementwise.rmsNorm(cache.q[t * qd + hh * hd ..][0..hd], cache.q[t * qd + hh * hd ..][0..hd], self.q_norm, self.eps);
        }
        for (0..self.kv_heads) |hh| {
            elementwise.rmsNorm(cache.k[t * kvd + hh * hd ..][0..hd], cache.k[t * kvd + hh * hd ..][0..hd], self.k_norm, self.eps);
        }
        ropeRow(cache.q[t * qd ..][0..qd], self.heads, hd, self.rotary_dim, pos0 + @as(u32, @intCast(t)), self.rope_base);
        ropeRow(cache.k[t * kvd ..][0..kvd], self.kv_heads, hd, self.rotary_dim, pos0 + @as(u32, @intCast(t)), self.rope_base);
    }
    // 因果注意力：gout = softmax(q·kᵀ·scale) v ⊙ sigmoid(gate)。
    const gqa = self.heads / self.kv_heads;
    for (0..tokens) |r| {
        for (0..self.heads) |hh| {
            const kvh = hh / gqa;
            var scores: [64]f32 = undefined;
            var mx: f32 = -std.math.inf(f32);
            for (0..r + 1) |t| {
                var acc: f32 = 0;
                for (0..hd) |i| acc += cache.q[r * qd + hh * hd + i] * cache.k[t * kvd + kvh * hd + i];
                scores[t] = acc * scale;
                if (scores[t] > mx) mx = scores[t];
            }
            var sum: f32 = 0;
            for (0..r + 1) |t| {
                scores[t] = @exp(scores[t] - mx);
                sum += scores[t];
            }
            for (0..hd) |j| {
                var pv: f32 = 0;
                for (0..r + 1) |t| pv += (scores[t] / sum) * cache.v[t * kvd + kvh * hd + j];
                const s = 1.0 / (1.0 + @exp(-cache.gate[r * qd + hh * hd + j]));
                cache.gout[r * qd + hh * hd + j] = pv * s;
            }
        }
    }
    try matvecBatch(alloc, out, self.o_w, cache.gout, tokens, hidden, qd);
    self.lora_out.forwardAdd(out, cache.gout, tokens, hidden, qd, cache.scratch);
    @memcpy(cache.out[0 .. tokens * hidden], out[0 .. tokens * hidden]);
}

pub fn attnBackward(self: *const AttnTrain, alloc: Allocator, dy: []const f32, cache: *AttnCache, grads: *const AttnGrads, tokens: usize, pos0: u32) !void {
    const hidden = self.hidden;
    const hd = self.hd;
    const qd = self.qDim();
    const kvd = self.kvDim();
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    // 输出投影。
    @memset(cache.dgout[0 .. tokens * qd], 0);
    try transpose.transposeMatvecBatchAdd(alloc, cache.dgout, dy, self.o_w, tokens, hidden, qd);
    self.lora_out.backwardAdd(cache.dgout, grads.dA_out, grads.dB_out, cache.gout, dy, tokens, qd, hidden, qd, cache.scratch);
    // 门控注意力（含 sigmoid 门控）。
    @memset(cache.dq[0 .. tokens * qd], 0);
    @memset(cache.dk[0 .. tokens * kvd], 0);
    @memset(cache.dv[0 .. tokens * kvd], 0);
    host_ops.wk_host_attn_backward_f32(
        cache.dq.ptr,
        cache.dk.ptr,
        cache.dv.ptr,
        cache.dgate.ptr,
        cache.q.ptr,
        cache.gate.ptr,
        cache.k.ptr,
        cache.v.ptr,
        cache.dgout.ptr,
        @intCast(tokens),
        @intCast(pos0),
        @intCast(tokens),
        @intCast(self.heads),
        @intCast(self.kv_heads),
        @intCast(hd),
        scale,
        cache.scratch.ptr,
    );
    // RoPE 反向（原地逆旋转 dq/dk）。
    for (0..tokens) |t| {
        for (0..self.heads) |hh| {
            host_ops.wk_host_rope_neox_backward(cache.dq[t * qd + hh * hd ..].ptr, 1, @intCast(hd), @intCast(self.rotary_dim), @intCast(pos0 + @as(u32, @intCast(t))), self.rope_base);
        }
        for (0..self.kv_heads) |hh| {
            host_ops.wk_host_rope_neox_backward(cache.dk[t * kvd + hh * hd ..].ptr, 1, @intCast(hd), @intCast(self.rotary_dim), @intCast(pos0 + @as(u32, @intCast(t))), self.rope_base);
        }
    }
    // 逐头归一化反向。
    for (0..tokens) |t| {
        for (0..self.heads) |hh| {
            host_ops.wk_host_rms_norm_backward(cache.dq[t * qd + hh * hd ..][0..hd].ptr, cache.q_raw[t * qd + hh * hd ..][0..hd].ptr, self.q_norm.ptr, cache.dq[t * qd + hh * hd ..][0..hd].ptr, @intCast(hd), self.eps);
        }
        for (0..self.kv_heads) |hh| {
            host_ops.wk_host_rms_norm_backward(cache.dk[t * kvd + hh * hd ..][0..hd].ptr, cache.k_raw[t * kvd + hh * hd ..][0..hd].ptr, self.k_norm.ptr, cache.dk[t * kvd + hh * hd ..][0..hd].ptr, @intCast(hd), self.eps);
        }
    }
    // dq 与 dgate 交错回 qg。
    for (0..tokens) |t| {
        for (0..self.heads) |hh| {
            @memcpy(cache.dqg[t * 2 * qd + hh * 2 * hd ..][0..hd], cache.dq[t * qd + hh * hd ..][0..hd]);
            @memcpy(cache.dqg[t * 2 * qd + hh * 2 * hd + hd ..][0..hd], cache.dgate[t * qd + hh * hd ..][0..hd]);
        }
    }
    // 投影：基座转置与 LoRA 回传都累加进 dh。
    @memset(cache.dh[0 .. tokens * hidden], 0);
    try transpose.transposeMatvecBatchAdd(alloc, cache.dh, cache.dqg, self.q_w, tokens, 2 * qd, hidden);
    self.lora_q.backwardAdd(cache.dh, grads.dA_q, grads.dB_q, cache.h, cache.dqg, tokens, hidden, 2 * qd, hidden, cache.scratch);
    try transpose.transposeMatvecBatchAdd(alloc, cache.dh, cache.dk, self.k_w, tokens, kvd, hidden);
    self.lora_k.backwardAdd(cache.dh, grads.dA_k, grads.dB_k, cache.h, cache.dk, tokens, hidden, kvd, hidden, cache.scratch);
    try transpose.transposeMatvecBatchAdd(alloc, cache.dh, cache.dv, self.v_w, tokens, kvd, hidden);
    self.lora_v.backwardAdd(cache.dh, grads.dA_v, grads.dB_v, cache.h, cache.dv, tokens, hidden, kvd, hidden, cache.scratch);
    // 输入归一化。
    for (0..tokens) |t| {
        host_ops.wk_host_rms_norm_backward(grads.dx[t * hidden ..].ptr, cache.x[t * hidden ..].ptr, self.attn_norm.ptr, cache.dh[t * hidden ..].ptr, @intCast(hidden), self.eps);
    }
}

fn makeAttn(alloc: Allocator, hidden: usize, heads: usize, kv_heads: usize, hd: usize, rotary_dim: usize, seed: u64) !AttnTrain {
    var prng = std.Random.DefaultPrng.init(seed);
    var rnd = prng.random();
    const mk = struct {
        fn w(self: *std.Random, n: usize, dup_alloc: Allocator) ![]f32 {
            const v = try dup_alloc.alloc(f32, n);
            for (v) |*p| p.* = (self.float(f32) * 2.0 - 1.0) * 0.3;
            return v;
        }
    }.w;
    const attn_norm = try mk(&rnd, hidden, alloc);
    for (attn_norm) |*p| p.* = 1.0 + 0.1 * (rnd.float(f32) * 2.0 - 1.0);
    const q_norm = try mk(&rnd, hd, alloc);
    const k_norm = try mk(&rnd, hd, alloc);
    const q_w = try mk(&rnd, 2 * heads * hd * hidden, alloc);
    const k_w = try mk(&rnd, kv_heads * hd * hidden, alloc);
    const v_w = try mk(&rnd, kv_heads * hd * hidden, alloc);
    const o_w = try mk(&rnd, hidden * heads * hd, alloc);
    const rank: usize = 2;
    const make_lora = struct {
        fn makeLora(self: Allocator, in_dim: usize, out_dim: usize, s: u64) !*lora.Layer {
            const p = try self.create(lora.Layer);
            p.* = try lora.Layer.init(self, rank, in_dim, out_dim, 2.0 * @as(f32, @floatFromInt(rank)), s);
            return p;
        }
    }.makeLora;
    return .{
        .hidden = hidden,
        .heads = heads,
        .kv_heads = kv_heads,
        .hd = hd,
        .rotary_dim = rotary_dim,
        .eps = 1e-5,
        .rope_base = 10000.0,
        .attn_norm = attn_norm,
        .q_w = .{ .f32 = q_w },
        .k_w = .{ .f32 = k_w },
        .v_w = .{ .f32 = v_w },
        .o_w = .{ .f32 = o_w },
        .q_norm = q_norm,
        .k_norm = k_norm,
        .lora_q = try make_lora(alloc, hidden, 2 * heads * hd, seed),
        .lora_k = try make_lora(alloc, hidden, kv_heads * hd, seed + 1),
        .lora_v = try make_lora(alloc, hidden, kv_heads * hd, seed + 2),
        .lora_out = try make_lora(alloc, heads * hd, hidden, seed + 3),
    };
}

/// 标量损失 L = Σ dy·out，只用于有限差分。
fn attnLoss(attn: *const AttnTrain, alloc: Allocator, xx: []const f32, cache: *AttnCache, tokens: usize, dy: []const f32) !f64 {
    const o = try alloc.alloc(f32, tokens * attn.hidden);
    try attnForward(attn, alloc, xx, o, cache, tokens, 0);
    var l: f64 = 0;
    for (0..tokens * attn.hidden) |j| l += @as(f64, dy[j]) * @as(f64, o[j]);
    return l;
}

test "注意力训练步：全部梯度与有限差分一致" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const hidden = 4;
    const heads = 2;
    const kv_heads = 1;
    const hd = 4;
    const rotary_dim = 2;
    const tokens = 3;
    var attn = try makeAttn(alloc, hidden, heads, kv_heads, hd, rotary_dim, 5);
    var cache = try AttnCache.init(alloc, tokens, &attn);
    const x = [_]f32{ 0.4, -1.1, 0.7, 2.0, -0.3, 0.9, -1.4, 0.2, 1.2, -0.6, 0.3, -1.8 };
    const dy = [_]f32{ 0.6, -0.2, 1.1, 0.4, -0.8, 0.3, 0.9, -1.2, 0.5, -0.9, 1.3, -0.1 };
    var out: [tokens * hidden]f32 = undefined;
    try attnForward(&attn, alloc, &x, &out, &cache, tokens, 0);

    const grads = AttnGrads{
        .dx = try alloc.alloc(f32, tokens * hidden),
        .dA_q = try alloc.alloc(f32, 2 * 2 * hidden),
        .dB_q = try alloc.alloc(f32, 2 * heads * hd * 2),
        .dA_k = try alloc.alloc(f32, 2 * hidden),
        .dB_k = try alloc.alloc(f32, kv_heads * hd * 2),
        .dA_v = try alloc.alloc(f32, 2 * hidden),
        .dB_v = try alloc.alloc(f32, kv_heads * hd * 2),
        .dA_out = try alloc.alloc(f32, 2 * heads * hd),
        .dB_out = try alloc.alloc(f32, hidden * 2),
    };
    zeroSlices(&.{ grads.dx, grads.dA_q, grads.dB_q, grads.dA_k, grads.dB_k, grads.dA_v, grads.dB_v, grads.dA_out, grads.dB_out });
    try attnBackward(&attn, alloc, &dy, &cache, &grads, tokens, 0);

    const h: f32 = 1e-3;
    for (0..tokens * hidden) |i| {
        var xp = x;
        var xm = x;
        xp[i] += h;
        xm[i] -= h;
        const lp = try attnLoss(&attn, alloc, &xp, &cache, tokens, &dy);
        const lm = try attnLoss(&attn, alloc, &xm, &cache, tokens, &dy);
        const want = @as(f32, @floatCast((lp - lm) / (2.0 * h)));
        try std.testing.expectApproxEqAbs(want, grads.dx[i], 3e-2);
    }
    const checkParams = struct {
        fn run(m: *const AttnTrain, dup_alloc: Allocator, c: *AttnCache, n_tokens: usize, param: []f32, grad: []const f32, xx: []const f32, dyv: []const f32) !void {
            for (0..param.len) |i| {
                const orig = param[i];
                param[i] = orig + h;
                const lp = try attnLoss(m, dup_alloc, xx, c, n_tokens, dyv);
                param[i] = orig - h;
                const lm = try attnLoss(m, dup_alloc, xx, c, n_tokens, dyv);
                param[i] = orig;
                const want = @as(f32, @floatCast((lp - lm) / (2.0 * h)));
                try std.testing.expectApproxEqAbs(want, grad[i], 3e-2);
            }
        }
    }.run;
    try checkParams(&attn, alloc, &cache, tokens, attn.lora_q.a, grads.dA_q, &x, &dy);
    try checkParams(&attn, alloc, &cache, tokens, attn.lora_q.b, grads.dB_q, &x, &dy);
    try checkParams(&attn, alloc, &cache, tokens, attn.lora_k.a, grads.dA_k, &x, &dy);
    try checkParams(&attn, alloc, &cache, tokens, attn.lora_k.b, grads.dB_k, &x, &dy);
    try checkParams(&attn, alloc, &cache, tokens, attn.lora_v.a, grads.dA_v, &x, &dy);
    try checkParams(&attn, alloc, &cache, tokens, attn.lora_v.b, grads.dB_v, &x, &dy);
    try checkParams(&attn, alloc, &cache, tokens, attn.lora_out.a, grads.dA_out, &x, &dy);
    try checkParams(&attn, alloc, &cache, tokens, attn.lora_out.b, grads.dB_out, &x, &dy);
}

test "注意力训练步：固定输入过拟合时 loss 下降" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const hidden = 4;
    const heads = 2;
    const kv_heads = 1;
    const hd = 4;
    const tokens = 3;
    var attn = try makeAttn(alloc, hidden, heads, kv_heads, hd, 2, 9);
    var cache = try AttnCache.init(alloc, tokens, &attn);
    const x = [_]f32{ 0.4, -1.1, 0.7, 2.0, -0.3, 0.9, -1.4, 0.2, 1.2, -0.6, 0.3, -1.8 };
    const target = [_]f32{ 0.5, -0.4, 0.9, 0.1, -0.6, 0.8, -0.2, 0.3, 0.7, -1.0, 0.2, -0.5 };
    const grads = AttnGrads{
        .dx = try alloc.alloc(f32, tokens * hidden),
        .dA_q = try alloc.alloc(f32, 2 * 2 * hidden),
        .dB_q = try alloc.alloc(f32, 2 * heads * hd * 2),
        .dA_k = try alloc.alloc(f32, 2 * hidden),
        .dB_k = try alloc.alloc(f32, kv_heads * hd * 2),
        .dA_v = try alloc.alloc(f32, 2 * hidden),
        .dB_v = try alloc.alloc(f32, kv_heads * hd * 2),
        .dA_out = try alloc.alloc(f32, 2 * heads * hd),
        .dB_out = try alloc.alloc(f32, hidden * 2),
    };
    const params = [_]struct { p: []f32, g: []f32, m: []f32, v: []f32 }{
        .{ .p = attn.lora_q.a, .g = grads.dA_q, .m = try alloc.alloc(f32, 2 * 2 * hidden), .v = try alloc.alloc(f32, 2 * 2 * hidden) },
        .{ .p = attn.lora_q.b, .g = grads.dB_q, .m = try alloc.alloc(f32, 2 * heads * hd * 2), .v = try alloc.alloc(f32, 2 * heads * hd * 2) },
        .{ .p = attn.lora_k.a, .g = grads.dA_k, .m = try alloc.alloc(f32, 2 * hidden), .v = try alloc.alloc(f32, 2 * hidden) },
        .{ .p = attn.lora_k.b, .g = grads.dB_k, .m = try alloc.alloc(f32, kv_heads * hd * 2), .v = try alloc.alloc(f32, kv_heads * hd * 2) },
        .{ .p = attn.lora_v.a, .g = grads.dA_v, .m = try alloc.alloc(f32, 2 * hidden), .v = try alloc.alloc(f32, 2 * hidden) },
        .{ .p = attn.lora_v.b, .g = grads.dB_v, .m = try alloc.alloc(f32, kv_heads * hd * 2), .v = try alloc.alloc(f32, kv_heads * hd * 2) },
        .{ .p = attn.lora_out.a, .g = grads.dA_out, .m = try alloc.alloc(f32, 2 * heads * hd), .v = try alloc.alloc(f32, 2 * heads * hd) },
        .{ .p = attn.lora_out.b, .g = grads.dB_out, .m = try alloc.alloc(f32, hidden * 2), .v = try alloc.alloc(f32, hidden * 2) },
    };
    for (params) |pr| {
        @memset(pr.m, 0);
        @memset(pr.v, 0);
    }
    var out: [tokens * hidden]f32 = undefined;
    var first_loss: f64 = 0;
    var last_loss: f64 = 0;
    var step: c_int = 0;
    for (0..300) |_| {
        try attnForward(&attn, alloc, &x, &out, &cache, tokens, 0);
        var dy: [tokens * hidden]f32 = undefined;
        var loss: f64 = 0;
        for (0..tokens * hidden) |j| {
            const d = out[j] - target[j];
            dy[j] = d;
            loss += 0.5 * @as(f64, @floatCast(d * d));
        }
        if (step == 0) first_loss = loss;
        last_loss = loss;
        zeroSlices(&.{ grads.dx, grads.dA_q, grads.dB_q, grads.dA_k, grads.dB_k, grads.dA_v, grads.dB_v, grads.dA_out, grads.dB_out });
        try attnBackward(&attn, alloc, &dy, &cache, &grads, tokens, 0);
        step += 1;
        for (params) |pr| {
            host_ops.wk_host_adamw_f32(pr.p.ptr, pr.g.ptr, pr.m.ptr, pr.v.ptr, @intCast(pr.p.len), 0.05, 0.9, 0.999, 1e-8, 0.0, step);
        }
    }
    try std.testing.expect(last_loss < first_loss * 0.2);
}

pub const GdnTrain = struct {
    hidden: usize,
    nv: usize, // value 头数
    nk: usize, // k/q 头数
    kd: usize, // k/q 头维
    vd: usize, // value 头维
    eps: f32,
    attn_norm: []f32,
    qkv_w: backend.LinearW,
    gate_w: backend.LinearW,
    alpha_w: backend.LinearW,
    beta_w: backend.LinearW,
    out_w: backend.LinearW,
    conv_w: []f32, // [conv_dim, 4]，每通道 4 个抽头
    ssm_a: []f32, // [nv]，已是 -exp(A_log) 的负值
    dt_bias: []f32, // [nv]
    ssm_norm: []f32, // [vd]
    lora_qkv: *lora.Layer,
    lora_gate: *lora.Layer,
    lora_alpha: *lora.Layer,
    lora_beta: *lora.Layer,
    lora_out: *lora.Layer,

    pub fn convDim(self: *const GdnTrain) usize {
        return 2 * self.nk * self.kd + self.nv * self.kd;
    }
    pub fn kqDim(self: *const GdnTrain) usize {
        return self.nk * self.kd;
    }
    pub fn valueDim(self: *const GdnTrain) usize {
        return self.nv * self.vd;
    }
};

/// 前向保存的激活与反向临时缓冲；`tokens` 固定，调用方持有生命周期。
pub const GdnCache = struct {
    x: []f32,
    h: []f32,
    qkv_raw: []f32, // 投影输出（conv 之前）
    qkv: []f32, // conv + silu 之后，q/k 段已 L2Norm（q 含 qscale）
    pre: []f32, // conv 的 pre-SiLU 值
    q_pre: []f32, // L2Norm 之前的 q 段
    k_pre: []f32, // L2Norm 之前的 k 段
    z: []f32,
    a_raw: []f32,
    b_raw: []f32,
    beta: []f32,
    gamma: []f32,
    gout: []f32, // 状态递推输出
    normed: []f32, // 逐头 RMSNorm 输出
    gated: []f32, // normed ⊙ silu(z)
    out: []f32,
    dq: []f32,
    dk: []f32,
    dv: []f32,
    dqkv: []f32, // conv 反向后的投影输入梯度
    dgout: []f32, // 门控 norm 反向后的 d(gout)
    dh: []f32,
    da: []f32,
    db: []f32,
    scratch: []f32,

    pub fn init(alloc: Allocator, tokens: usize, self: *const GdnTrain) !GdnCache {
        const cd = self.convDim();
        const kqd = self.kqDim();
        const vdim = self.valueDim();
        // 单头状态反向的 scratch 上界（见 host_ops 的 GDN 测试）。
        const head_scratch = (tokens + 2) * self.kd * self.vd + 4 * self.vd + 16;
        return .{
            .x = try alloc.alloc(f32, tokens * self.hidden),
            .h = try alloc.alloc(f32, tokens * self.hidden),
            .qkv_raw = try alloc.alloc(f32, tokens * cd),
            .qkv = try alloc.alloc(f32, tokens * cd),
            .pre = try alloc.alloc(f32, tokens * cd),
            .q_pre = try alloc.alloc(f32, tokens * kqd),
            .k_pre = try alloc.alloc(f32, tokens * kqd),
            .z = try alloc.alloc(f32, tokens * vdim),
            .a_raw = try alloc.alloc(f32, tokens * self.nv),
            .b_raw = try alloc.alloc(f32, tokens * self.nv),
            .beta = try alloc.alloc(f32, tokens * self.nv),
            .gamma = try alloc.alloc(f32, tokens * self.nv),
            .gout = try alloc.alloc(f32, tokens * vdim),
            .normed = try alloc.alloc(f32, tokens * vdim),
            .gated = try alloc.alloc(f32, tokens * vdim),
            .out = try alloc.alloc(f32, tokens * self.hidden),
            .dq = try alloc.alloc(f32, tokens * kqd),
            .dk = try alloc.alloc(f32, tokens * kqd),
            .dv = try alloc.alloc(f32, tokens * vdim),
            .dqkv = try alloc.alloc(f32, tokens * cd),
            .dgout = try alloc.alloc(f32, tokens * vdim),
            .dh = try alloc.alloc(f32, tokens * self.hidden),
            .da = try alloc.alloc(f32, tokens * self.nv),
            .db = try alloc.alloc(f32, tokens * self.nv),
            .scratch = try alloc.alloc(f32, head_scratch),
        };
    }
};

pub const GdnGrads = struct {
    dx: []f32,
    dA_qkv: []f32,
    dB_qkv: []f32,
    dA_gate: []f32,
    dB_gate: []f32,
    dA_alpha: []f32,
    dB_alpha: []f32,
    dA_beta: []f32,
    dB_beta: []f32,
    dA_out: []f32,
    dB_out: []f32,
};
/// 基座前向：out[t][o] = Σ_i W[o][i] * x[t][i]。量化权重逐行反量化后点积。
fn siluPrime(x: f32) f32 {
    const s = 1.0 / (1.0 + @exp(-x));
    return s * (1.0 + x * (1.0 - s));
}

pub fn gdnForward(self: *const GdnTrain, alloc: Allocator, x: []const f32, out: []f32, cache: *GdnCache, tokens: usize) !void {
    const hidden = self.hidden;
    const cd = self.convDim();
    const kqd = self.kqDim();
    const vdim = self.valueDim();
    const qscale = 1.0 / @sqrt(@as(f32, @floatFromInt(self.kd)));
    @memcpy(cache.x[0 .. tokens * hidden], x[0 .. tokens * hidden]);
    for (0..tokens) |t| {
        elementwise.rmsNorm(cache.h[t * hidden ..][0..hidden], x[t * hidden ..][0..hidden], self.attn_norm, self.eps);
    }
    try matvecBatch(alloc, cache.qkv_raw, self.qkv_w, cache.h, tokens, cd, hidden);
    self.lora_qkv.forwardAdd(cache.qkv_raw, cache.h, tokens, cd, hidden, cache.scratch);
    try matvecBatch(alloc, cache.z, self.gate_w, cache.h, tokens, vdim, hidden);
    self.lora_gate.forwardAdd(cache.z, cache.h, tokens, vdim, hidden, cache.scratch);
    try matvecBatch(alloc, cache.a_raw, self.alpha_w, cache.h, tokens, self.nv, hidden);
    self.lora_alpha.forwardAdd(cache.a_raw, cache.h, tokens, self.nv, hidden, cache.scratch);
    try matvecBatch(alloc, cache.b_raw, self.beta_w, cache.h, tokens, self.nv, hidden);
    self.lora_beta.forwardAdd(cache.b_raw, cache.h, tokens, self.nv, hidden, cache.scratch);
    // beta = sigmoid(b_raw)；gamma = exp(ssm_a · softplus(a_raw + dt_bias))。
    for (0..tokens) |t| {
        for (0..self.nv) |hh| {
            cache.beta[t * self.nv + hh] = 1.0 / (1.0 + @exp(-cache.b_raw[t * self.nv + hh]));
            cache.gamma[t * self.nv + hh] = @exp(self.ssm_a[hh] * elementwise.softplus(cache.a_raw[t * self.nv + hh] + self.dt_bias[hh]));
        }
    }
    // 因果 conv1d（K=4，历史零填充）后接 SiLU。
    var hist = try alloc.alloc(f32, cd * 3);
    defer alloc.free(hist);
    @memset(hist, 0);
    for (0..tokens) |t| {
        for (0..cd) |i| {
            const pre = self.conv_w[i * 4 + 0] * hist[i * 3 + 0] +
                self.conv_w[i * 4 + 1] * hist[i * 3 + 1] +
                self.conv_w[i * 4 + 2] * hist[i * 3 + 2] +
                self.conv_w[i * 4 + 3] * cache.qkv_raw[t * cd + i];
            cache.pre[t * cd + i] = pre;
            cache.qkv[t * cd + i] = elementwise.silu(pre);
            hist[i * 3 + 0] = hist[i * 3 + 1];
            hist[i * 3 + 1] = hist[i * 3 + 2];
            hist[i * 3 + 2] = cache.qkv_raw[t * cd + i];
        }
    }
    // 保存 L2Norm 之前的 q/k 段，再逐行归一化，q 乘 qscale。
    for (0..tokens) |t| {
        @memcpy(cache.q_pre[t * kqd ..][0..kqd], cache.qkv[t * cd ..][0..kqd]);
        @memcpy(cache.k_pre[t * kqd ..][0..kqd], cache.qkv[t * cd + kqd ..][0..kqd]);
    }
    for (0..tokens) |t| {
        for (0..self.nk) |hh| {
            elementwise.l2norm(cache.qkv[t * cd + hh * self.kd ..][0..self.kd]);
            elementwise.l2norm(cache.qkv[t * cd + kqd + hh * self.kd ..][0..self.kd]);
            for (0..self.kd) |j| cache.qkv[t * cd + hh * self.kd + j] *= qscale;
        }
    }
    // 逐 v 头状态递推（kh = h % nk）。
    var state = try alloc.alloc(f32, self.nv * self.kd * self.vd);
    defer alloc.free(state);
    @memset(state, 0);
    for (0..tokens) |t| {
        for (0..self.nv) |hh| {
            const kh = hh % self.nk;
            const qrow = cache.qkv[t * cd + kh * self.kd ..][0..self.kd];
            const krow = cache.qkv[t * cd + kqd + kh * self.kd ..][0..self.kd];
            const vrow = cache.qkv[t * cd + 2 * kqd + hh * self.kd ..][0..self.kd];
            const s = state[hh * self.kd * self.vd ..][0 .. self.kd * self.vd];
            const gam = cache.gamma[t * self.nv + hh];
            const bet = cache.beta[t * self.nv + hh];
            var km: [128]f32 = undefined;
            var delta: [128]f32 = undefined;
            std.debug.assert(self.vd <= 128);
            for (0..self.vd) |j| km[j] = 0;
            for (0..self.kd) |i| {
                for (0..self.vd) |j| s[i * self.vd + j] *= gam;
                for (0..self.vd) |j| km[j] += s[i * self.vd + j] * krow[i];
            }
            for (0..self.vd) |j| delta[j] = bet * (vrow[j] - km[j]);
            for (0..self.kd) |i| {
                for (0..self.vd) |j| s[i * self.vd + j] += krow[i] * delta[j];
            }
            for (0..self.vd) |j| {
                var acc: f32 = 0;
                for (0..self.kd) |i| acc += s[i * self.vd + j] * qrow[i];
                cache.gout[t * vdim + hh * self.vd + j] = acc;
            }
        }
    }
    // gated RMSNorm：逐头 RMSNorm 后乘 silu(z)。
    for (0..tokens) |t| {
        for (0..self.nv) |hh| {
            elementwise.rmsNorm(
                cache.normed[t * vdim + hh * self.vd ..][0..self.vd],
                cache.gout[t * vdim + hh * self.vd ..][0..self.vd],
                self.ssm_norm,
                self.eps,
            );
            for (0..self.vd) |j| {
                cache.gated[t * vdim + hh * self.vd + j] =
                    cache.normed[t * vdim + hh * self.vd + j] * elementwise.silu(cache.z[t * vdim + hh * self.vd + j]);
            }
        }
    }
    try matvecBatch(alloc, out, self.out_w, cache.gated, tokens, hidden, vdim);
    self.lora_out.forwardAdd(out, cache.gated, tokens, hidden, vdim, cache.scratch);
    @memcpy(cache.out[0 .. tokens * hidden], out[0 .. tokens * hidden]);
}

pub fn gdnBackward(self: *const GdnTrain, alloc: Allocator, dy: []const f32, cache: *GdnCache, grads: *const GdnGrads, tokens: usize) !void {
    const hidden = self.hidden;
    const cd = self.convDim();
    const kqd = self.kqDim();
    const vdim = self.valueDim();
    const qscale = 1.0 / @sqrt(@as(f32, @floatFromInt(self.kd)));
    // 输出投影。
    const dgated = try alloc.alloc(f32, tokens * vdim);
    defer alloc.free(dgated);
    @memset(dgated, 0);
    try transpose.transposeMatvecBatchAdd(alloc, dgated, dy, self.out_w, tokens, hidden, vdim);
    self.lora_out.backwardAdd(dgated, grads.dA_out, grads.dB_out, cache.gated, dy, tokens, vdim, hidden, vdim, cache.scratch);
    // 门控 norm 反向：gated = normed ⊙ silu(z)。
    const dnormed = try alloc.alloc(f32, tokens * vdim);
    defer alloc.free(dnormed);
    const dz = try alloc.alloc(f32, tokens * vdim);
    defer alloc.free(dz);
    for (0..tokens * vdim) |j| {
        dnormed[j] = dgated[j] * elementwise.silu(cache.z[j]);
        dz[j] = dgated[j] * cache.normed[j] * siluPrime(cache.z[j]);
    }
    for (0..tokens) |t| {
        for (0..self.nv) |hh| {
            host_ops.wk_host_rms_norm_backward(
                cache.dgout[t * vdim + hh * self.vd ..].ptr,
                cache.gout[t * vdim + hh * self.vd ..].ptr,
                self.ssm_norm.ptr,
                dnormed[t * vdim + hh * self.vd ..].ptr,
                @intCast(self.vd),
                self.eps,
            );
        }
    }
    // 逐 v 头状态递推反向：先把跨步的 q/k/v、beta/gamma 与 dgout 收成连续行。
    @memset(cache.dq[0 .. tokens * kqd], 0);
    @memset(cache.dk[0 .. tokens * kqd], 0);
    @memset(cache.dv[0 .. tokens * vdim], 0);
    const dbeta_all = try alloc.alloc(f32, tokens * self.nv);
    defer alloc.free(dbeta_all);
    const dgamma_all = try alloc.alloc(f32, tokens * self.nv);
    defer alloc.free(dgamma_all);
    const q_h = try alloc.alloc(f32, tokens * self.kd);
    defer alloc.free(q_h);
    const k_h = try alloc.alloc(f32, tokens * self.kd);
    defer alloc.free(k_h);
    const v_h = try alloc.alloc(f32, tokens * self.kd);
    defer alloc.free(v_h);
    const beta_h = try alloc.alloc(f32, tokens);
    defer alloc.free(beta_h);
    const gamma_h = try alloc.alloc(f32, tokens);
    defer alloc.free(gamma_h);
    const dgout_h = try alloc.alloc(f32, tokens * self.vd);
    defer alloc.free(dgout_h);
    const dq_h = try alloc.alloc(f32, tokens * self.kd);
    defer alloc.free(dq_h);
    const dk_h = try alloc.alloc(f32, tokens * self.kd);
    defer alloc.free(dk_h);
    const dv_h = try alloc.alloc(f32, tokens * self.vd);
    defer alloc.free(dv_h);
    const dbeta_h = try alloc.alloc(f32, tokens);
    defer alloc.free(dbeta_h);
    const dgamma_h = try alloc.alloc(f32, tokens);
    defer alloc.free(dgamma_h);
    const dS0 = try alloc.alloc(f32, self.kd * self.vd);
    defer alloc.free(dS0);
    const S0 = try alloc.alloc(f32, self.kd * self.vd);
    defer alloc.free(S0);
    @memset(S0, 0);
    for (0..self.nv) |hh| {
        const kh = hh % self.nk;
        for (0..tokens) |t| {
            @memcpy(q_h[t * self.kd ..][0..self.kd], cache.qkv[t * cd + kh * self.kd ..][0..self.kd]);
            @memcpy(k_h[t * self.kd ..][0..self.kd], cache.qkv[t * cd + kqd + kh * self.kd ..][0..self.kd]);
            @memcpy(v_h[t * self.kd ..][0..self.kd], cache.qkv[t * cd + 2 * kqd + hh * self.kd ..][0..self.kd]);
            beta_h[t] = cache.beta[t * self.nv + hh];
            gamma_h[t] = cache.gamma[t * self.nv + hh];
            @memcpy(dgout_h[t * self.vd ..][0..self.vd], cache.dgout[t * vdim + hh * self.vd ..][0..self.vd]);
        }
        // 单头核是累加语义，每头调用前清零。
        @memset(dq_h, 0);
        @memset(dk_h, 0);
        @memset(dv_h, 0);
        @memset(dbeta_h, 0);
        @memset(dgamma_h, 0);
        host_ops.wk_host_gdn_backward_head_f32(
            dS0.ptr,
            dq_h.ptr,
            dk_h.ptr,
            dv_h.ptr,
            dbeta_h.ptr,
            dgamma_h.ptr,
            S0.ptr,
            q_h.ptr,
            k_h.ptr,
            v_h.ptr,
            beta_h.ptr,
            gamma_h.ptr,
            dgout_h.ptr,
            @intCast(tokens),
            @intCast(self.kd),
            @intCast(self.vd),
            cache.scratch.ptr,
        );
        for (0..tokens) |t| {
            for (0..self.kd) |j| {
                cache.dq[t * kqd + kh * self.kd + j] += dq_h[t * self.kd + j];
                cache.dk[t * kqd + kh * self.kd + j] += dk_h[t * self.kd + j];
            }
            for (0..self.vd) |j| cache.dv[t * vdim + hh * self.vd + j] += dv_h[t * self.vd + j];
            dbeta_all[t * self.nv + hh] = dbeta_h[t];
            dgamma_all[t * self.nv + hh] = dgamma_h[t];
        }
    }
    // beta/gamma 反传到 a_raw/b_raw（逐 token，n = nv）。
    for (0..tokens) |t| {
        host_ops.wk_host_gdn_gamma_backward_f32(
            cache.da[t * self.nv ..].ptr,
            cache.db[t * self.nv ..].ptr,
            cache.beta[t * self.nv ..].ptr,
            cache.a_raw[t * self.nv ..].ptr,
            self.ssm_a.ptr,
            self.dt_bias.ptr,
            dbeta_all[t * self.nv ..].ptr,
            dgamma_all[t * self.nv ..].ptr,
            @intCast(self.nv),
        );
    }
    // q 的 qscale 折回，再逐行 L2Norm 反向。
    for (0..tokens * kqd) |j| cache.dq[j] *= qscale;
    for (0..tokens) |t| {
        for (0..self.nk) |hh| {
            host_ops.wk_host_l2norm_backward(cache.dq[t * kqd + hh * self.kd ..].ptr, cache.q_pre[t * kqd + hh * self.kd ..].ptr, cache.dq[t * kqd + hh * self.kd ..].ptr, @intCast(self.kd), 1e-6);
            host_ops.wk_host_l2norm_backward(cache.dk[t * kqd + hh * self.kd ..].ptr, cache.k_pre[t * kqd + hh * self.kd ..].ptr, cache.dk[t * kqd + hh * self.kd ..].ptr, @intCast(self.kd), 1e-6);
        }
    }
    // 组装 dqkv：每个 token 的 [dq | dk | dv] 段（按 cd 交错）。
    for (0..tokens) |t| {
        @memcpy(cache.dqkv[t * cd ..][0..kqd], cache.dq[t * kqd ..][0..kqd]);
        @memcpy(cache.dqkv[t * cd + kqd ..][0..kqd], cache.dk[t * kqd ..][0..kqd]);
        @memcpy(cache.dqkv[t * cd + 2 * kqd ..][0..vdim], cache.dv[t * vdim ..][0..vdim]);
    }
    // conv + silu 反向：dpre = dqkv ⊙ silu'(pre)，再按抽头散回原始投影值。
    var d_raw = try alloc.alloc(f32, tokens * cd);
    defer alloc.free(d_raw);
    @memset(d_raw, 0);
    for (0..tokens) |t| {
        for (0..cd) |i| {
            const dpre = cache.dqkv[t * cd + i] * siluPrime(cache.pre[t * cd + i]);
            d_raw[t * cd + i] += dpre * self.conv_w[i * 4 + 3];
            if (t >= 1) d_raw[(t - 1) * cd + i] += dpre * self.conv_w[i * 4 + 2];
            if (t >= 2) d_raw[(t - 2) * cd + i] += dpre * self.conv_w[i * 4 + 1];
            if (t >= 3) d_raw[(t - 3) * cd + i] += dpre * self.conv_w[i * 4 + 0];
        }
    }
    @memcpy(cache.dqkv[0 .. tokens * cd], d_raw[0 .. tokens * cd]);
    // 投影：基座转置与 LoRA 回传都累加进 dh。
    @memset(cache.dh[0 .. tokens * hidden], 0);
    try transpose.transposeMatvecBatchAdd(alloc, cache.dh, cache.dqkv, self.qkv_w, tokens, cd, hidden);
    self.lora_qkv.backwardAdd(cache.dh, grads.dA_qkv, grads.dB_qkv, cache.h, cache.dqkv, tokens, hidden, cd, hidden, cache.scratch);
    try transpose.transposeMatvecBatchAdd(alloc, cache.dh, dz, self.gate_w, tokens, vdim, hidden);
    self.lora_gate.backwardAdd(cache.dh, grads.dA_gate, grads.dB_gate, cache.h, dz, tokens, hidden, vdim, hidden, cache.scratch);
    try transpose.transposeMatvecBatchAdd(alloc, cache.dh, cache.da, self.alpha_w, tokens, self.nv, hidden);
    self.lora_alpha.backwardAdd(cache.dh, grads.dA_alpha, grads.dB_alpha, cache.h, cache.da, tokens, hidden, self.nv, hidden, cache.scratch);
    try transpose.transposeMatvecBatchAdd(alloc, cache.dh, cache.db, self.beta_w, tokens, self.nv, hidden);
    self.lora_beta.backwardAdd(cache.dh, grads.dA_beta, grads.dB_beta, cache.h, cache.db, tokens, hidden, self.nv, hidden, cache.scratch);
    // 输入归一化。
    for (0..tokens) |t| {
        host_ops.wk_host_rms_norm_backward(grads.dx[t * hidden ..].ptr, cache.x[t * hidden ..].ptr, self.attn_norm.ptr, cache.dh[t * hidden ..].ptr, @intCast(hidden), self.eps);
    }
}

fn makeGdn(alloc: Allocator, hidden: usize, nv: usize, nk: usize, kd: usize, vd: usize, seed: u64) !GdnTrain {
    var prng = std.Random.DefaultPrng.init(seed);
    var rnd = prng.random();
    const mk = struct {
        fn w(self: *std.Random, n: usize, dup_alloc: Allocator) ![]f32 {
            const v = try dup_alloc.alloc(f32, n);
            for (v) |*p| p.* = (self.float(f32) * 2.0 - 1.0) * 0.3;
            return v;
        }
    }.w;
    const attn_norm = try mk(&rnd, hidden, alloc);
    for (attn_norm) |*p| p.* = 1.0 + 0.1 * (rnd.float(f32) * 2.0 - 1.0);
    const ssm_norm = try mk(&rnd, vd, alloc);
    for (ssm_norm) |*p| p.* = 1.0 + 0.1 * (rnd.float(f32) * 2.0 - 1.0);
    const cd = 2 * nk * kd + nv * kd;
    const qkv_w = try mk(&rnd, cd * hidden, alloc);
    const gate_w = try mk(&rnd, nv * vd * hidden, alloc);
    const alpha_w = try mk(&rnd, nv * hidden, alloc);
    const beta_w = try mk(&rnd, nv * hidden, alloc);
    const out_w = try mk(&rnd, hidden * nv * vd, alloc);
    const conv_w = try mk(&rnd, cd * 4, alloc);
    const ssm_a = try alloc.alloc(f32, nv);
    for (ssm_a) |*p| p.* = -(0.5 + rnd.float(f32));
    const dt_bias = try mk(&rnd, nv, alloc);
    const rank: usize = 2;
    const make_lora = struct {
        fn makeLora(self: Allocator, in_dim: usize, out_dim: usize, s: u64) !*lora.Layer {
            const p = try self.create(lora.Layer);
            p.* = try lora.Layer.init(self, rank, in_dim, out_dim, 2.0 * @as(f32, @floatFromInt(rank)), s);
            return p;
        }
    }.makeLora;
    return .{
        .hidden = hidden,
        .nv = nv,
        .nk = nk,
        .kd = kd,
        .vd = vd,
        .eps = 1e-5,
        .attn_norm = attn_norm,
        .qkv_w = .{ .f32 = qkv_w },
        .gate_w = .{ .f32 = gate_w },
        .alpha_w = .{ .f32 = alpha_w },
        .beta_w = .{ .f32 = beta_w },
        .out_w = .{ .f32 = out_w },
        .conv_w = conv_w,
        .ssm_a = ssm_a,
        .dt_bias = dt_bias,
        .ssm_norm = ssm_norm,
        .lora_qkv = try make_lora(alloc, hidden, cd, seed),
        .lora_gate = try make_lora(alloc, hidden, nv * vd, seed + 1),
        .lora_alpha = try make_lora(alloc, hidden, nv, seed + 2),
        .lora_beta = try make_lora(alloc, hidden, nv, seed + 3),
        .lora_out = try make_lora(alloc, nv * vd, hidden, seed + 4),
    };
}

/// 标量损失 L = Σ dy·out，只用于有限差分。
fn gdnLoss(gdn: *const GdnTrain, alloc: Allocator, xx: []const f32, cache: *GdnCache, tokens: usize, dy: []const f32) !f64 {
    const o = try alloc.alloc(f32, tokens * gdn.hidden);
    try gdnForward(gdn, alloc, xx, o, cache, tokens);
    var l: f64 = 0;
    for (0..tokens * gdn.hidden) |j| l += @as(f64, dy[j]) * @as(f64, o[j]);
    return l;
}

test "GDN 训练步：全部梯度与有限差分一致" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const hidden = 4;
    const nv = 2;
    const nk = 1;
    const kd = 2;
    const vd = 2;
    const tokens = 3;
    var gdn = try makeGdn(alloc, hidden, nv, nk, kd, vd, 5);
    var cache = try GdnCache.init(alloc, tokens, &gdn);
    const x = [_]f32{ 0.4, -1.1, 0.7, 2.0, -0.3, 0.9, -1.4, 0.2, 1.2, -0.6, 0.3, -1.8 };
    const dy = [_]f32{ 0.6, -0.2, 1.1, 0.4, -0.8, 0.3, 0.9, -1.2, 0.5, -0.9, 1.3, -0.1 };
    var out: [tokens * hidden]f32 = undefined;
    try gdnForward(&gdn, alloc, &x, &out, &cache, tokens);

    const grads = GdnGrads{
        .dx = try alloc.alloc(f32, tokens * hidden),
        .dA_qkv = try alloc.alloc(f32, 2 * hidden),
        .dB_qkv = try alloc.alloc(f32, (2 * nk * kd + nv * kd) * 2),
        .dA_gate = try alloc.alloc(f32, 2 * hidden),
        .dB_gate = try alloc.alloc(f32, nv * vd * 2),
        .dA_alpha = try alloc.alloc(f32, 2 * hidden),
        .dB_alpha = try alloc.alloc(f32, nv * 2),
        .dA_beta = try alloc.alloc(f32, 2 * hidden),
        .dB_beta = try alloc.alloc(f32, nv * 2),
        .dA_out = try alloc.alloc(f32, 2 * nv * vd),
        .dB_out = try alloc.alloc(f32, hidden * 2),
    };
    zeroSlices(&.{ grads.dx, grads.dA_qkv, grads.dB_qkv, grads.dA_gate, grads.dB_gate, grads.dA_alpha, grads.dB_alpha, grads.dA_beta, grads.dB_beta, grads.dA_out, grads.dB_out });
    try gdnBackward(&gdn, alloc, &dy, &cache, &grads, tokens);

    const h: f32 = 1e-3;
    for (0..tokens * hidden) |i| {
        var xp = x;
        var xm = x;
        xp[i] += h;
        xm[i] -= h;
        const lp = try gdnLoss(&gdn, alloc, &xp, &cache, tokens, &dy);
        const lm = try gdnLoss(&gdn, alloc, &xm, &cache, tokens, &dy);
        const want = @as(f32, @floatCast((lp - lm) / (2.0 * h)));
        try std.testing.expectApproxEqAbs(want, grads.dx[i], 3e-2);
    }
    const checkParams = struct {
        fn run(m: *const GdnTrain, dup_alloc: Allocator, c: *GdnCache, n_tokens: usize, param: []f32, grad: []const f32, xx: []const f32, dyv: []const f32) !void {
            for (0..param.len) |i| {
                const orig = param[i];
                param[i] = orig + h;
                const lp = try gdnLoss(m, dup_alloc, xx, c, n_tokens, dyv);
                param[i] = orig - h;
                const lm = try gdnLoss(m, dup_alloc, xx, c, n_tokens, dyv);
                param[i] = orig;
                const want = @as(f32, @floatCast((lp - lm) / (2.0 * h)));
                try std.testing.expectApproxEqAbs(want, grad[i], 3e-2);
            }
        }
    }.run;
    try checkParams(&gdn, alloc, &cache, tokens, gdn.lora_qkv.a, grads.dA_qkv, &x, &dy);
    try checkParams(&gdn, alloc, &cache, tokens, gdn.lora_qkv.b, grads.dB_qkv, &x, &dy);
    try checkParams(&gdn, alloc, &cache, tokens, gdn.lora_gate.a, grads.dA_gate, &x, &dy);
    try checkParams(&gdn, alloc, &cache, tokens, gdn.lora_gate.b, grads.dB_gate, &x, &dy);
    try checkParams(&gdn, alloc, &cache, tokens, gdn.lora_alpha.a, grads.dA_alpha, &x, &dy);
    try checkParams(&gdn, alloc, &cache, tokens, gdn.lora_alpha.b, grads.dB_alpha, &x, &dy);
    try checkParams(&gdn, alloc, &cache, tokens, gdn.lora_beta.a, grads.dA_beta, &x, &dy);
    try checkParams(&gdn, alloc, &cache, tokens, gdn.lora_beta.b, grads.dB_beta, &x, &dy);
    try checkParams(&gdn, alloc, &cache, tokens, gdn.lora_out.a, grads.dA_out, &x, &dy);
    try checkParams(&gdn, alloc, &cache, tokens, gdn.lora_out.b, grads.dB_out, &x, &dy);
}

test "GDN 训练步：固定输入过拟合时 loss 下降" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const hidden = 4;
    const nv = 2;
    const nk = 1;
    const kd = 2;
    const vd = 2;
    const tokens = 3;
    var gdn = try makeGdn(alloc, hidden, nv, nk, kd, vd, 9);
    var cache = try GdnCache.init(alloc, tokens, &gdn);
    const x = [_]f32{ 0.4, -1.1, 0.7, 2.0, -0.3, 0.9, -1.4, 0.2, 1.2, -0.6, 0.3, -1.8 };
    const target = [_]f32{ 0.5, -0.4, 0.9, 0.1, -0.6, 0.8, -0.2, 0.3, 0.7, -1.0, 0.2, -0.5 };
    const grads = GdnGrads{
        .dx = try alloc.alloc(f32, tokens * hidden),
        .dA_qkv = try alloc.alloc(f32, 2 * hidden),
        .dB_qkv = try alloc.alloc(f32, (2 * nk * kd + nv * kd) * 2),
        .dA_gate = try alloc.alloc(f32, 2 * hidden),
        .dB_gate = try alloc.alloc(f32, nv * vd * 2),
        .dA_alpha = try alloc.alloc(f32, 2 * hidden),
        .dB_alpha = try alloc.alloc(f32, nv * 2),
        .dA_beta = try alloc.alloc(f32, 2 * hidden),
        .dB_beta = try alloc.alloc(f32, nv * 2),
        .dA_out = try alloc.alloc(f32, 2 * nv * vd),
        .dB_out = try alloc.alloc(f32, hidden * 2),
    };
    const params = [_]struct { p: []f32, g: []f32, m: []f32, v: []f32 }{
        .{ .p = gdn.lora_qkv.a, .g = grads.dA_qkv, .m = try alloc.alloc(f32, 2 * hidden), .v = try alloc.alloc(f32, 2 * hidden) },
        .{ .p = gdn.lora_qkv.b, .g = grads.dB_qkv, .m = try alloc.alloc(f32, (2 * nk * kd + nv * kd) * 2), .v = try alloc.alloc(f32, (2 * nk * kd + nv * kd) * 2) },
        .{ .p = gdn.lora_gate.a, .g = grads.dA_gate, .m = try alloc.alloc(f32, 2 * hidden), .v = try alloc.alloc(f32, 2 * hidden) },
        .{ .p = gdn.lora_gate.b, .g = grads.dB_gate, .m = try alloc.alloc(f32, nv * vd * 2), .v = try alloc.alloc(f32, nv * vd * 2) },
        .{ .p = gdn.lora_alpha.a, .g = grads.dA_alpha, .m = try alloc.alloc(f32, 2 * hidden), .v = try alloc.alloc(f32, 2 * hidden) },
        .{ .p = gdn.lora_alpha.b, .g = grads.dB_alpha, .m = try alloc.alloc(f32, nv * 2), .v = try alloc.alloc(f32, nv * 2) },
        .{ .p = gdn.lora_beta.a, .g = grads.dA_beta, .m = try alloc.alloc(f32, 2 * hidden), .v = try alloc.alloc(f32, 2 * hidden) },
        .{ .p = gdn.lora_beta.b, .g = grads.dB_beta, .m = try alloc.alloc(f32, nv * 2), .v = try alloc.alloc(f32, nv * 2) },
        .{ .p = gdn.lora_out.a, .g = grads.dA_out, .m = try alloc.alloc(f32, 2 * nv * vd), .v = try alloc.alloc(f32, 2 * nv * vd) },
        .{ .p = gdn.lora_out.b, .g = grads.dB_out, .m = try alloc.alloc(f32, hidden * 2), .v = try alloc.alloc(f32, hidden * 2) },
    };
    for (params) |pr| {
        @memset(pr.m, 0);
        @memset(pr.v, 0);
    }
    var out: [tokens * hidden]f32 = undefined;
    var first_loss: f64 = 0;
    var last_loss: f64 = 0;
    var step: c_int = 0;
    for (0..300) |_| {
        try gdnForward(&gdn, alloc, &x, &out, &cache, tokens);
        var dy: [tokens * hidden]f32 = undefined;
        var loss: f64 = 0;
        for (0..tokens * hidden) |j| {
            const d = out[j] - target[j];
            dy[j] = d;
            loss += 0.5 * @as(f64, @floatCast(d * d));
        }
        if (step == 0) first_loss = loss;
        last_loss = loss;
        zeroSlices(&.{ grads.dx, grads.dA_qkv, grads.dB_qkv, grads.dA_gate, grads.dB_gate, grads.dA_alpha, grads.dB_alpha, grads.dA_beta, grads.dB_beta, grads.dA_out, grads.dB_out });
        try gdnBackward(&gdn, alloc, &dy, &cache, &grads, tokens);
        step += 1;
        for (params) |pr| {
            host_ops.wk_host_adamw_f32(pr.p.ptr, pr.g.ptr, pr.m.ptr, pr.v.ptr, @intCast(pr.p.len), 0.05, 0.9, 0.999, 1e-8, 0.0, step);
        }
    }
    try std.testing.expect(last_loss < first_loss * 0.2);
}

pub const AttnBlock = union(enum) {
    gdn: *GdnTrain,
    attn: *AttnTrain,
};

pub const Layer = struct {
    block: AttnBlock,
    mlp: *MlpTrain,
};

pub const Model = struct {
    hidden: usize,
    vocab: usize,
    eps: f32,
    emb: []f32, // [vocab, hidden]，冻结
    final_norm: []f32,
    lm_head: backend.LinearW, // [vocab, hidden]，冻结
    layers: []Layer,
};

/// 每个子块的前向缓存，层序与 `Model.layers` 一致。
pub const LayerCache = struct {
    block: union(enum) {
        gdn: GdnCache,
        attn: AttnCache,
    },
    mlp: MlpCache,
};

pub const Cache = struct {
    layers: []LayerCache,
    hidden_final: []f32, // 最后一层输出（全部 tokens）
    h_final: []f32, // 最终 norm 输出（前 tokens-1 行）
    logits: []f32, // [tokens-1, vocab]

    pub fn init(alloc: Allocator, tokens: usize, model: *const Model) !Cache {
        const layers = try alloc.alloc(LayerCache, model.layers.len);
        for (model.layers, 0..) |layer, li| {
            layers[li] = switch (layer.block) {
                .gdn => |b| .{
                    .block = .{ .gdn = try GdnCache.init(alloc, tokens, b) },
                    .mlp = try MlpCache.init(alloc, tokens, layer.mlp.hidden, layer.mlp.ff, layer.mlp.lora_gate.rank),
                },
                .attn => |b| .{
                    .block = .{ .attn = try AttnCache.init(alloc, tokens, b) },
                    .mlp = try MlpCache.init(alloc, tokens, layer.mlp.hidden, layer.mlp.ff, layer.mlp.lora_gate.rank),
                },
            };
        }
        return .{
            .layers = layers,
            .hidden_final = try alloc.alloc(f32, tokens * model.hidden),
            .h_final = try alloc.alloc(f32, (tokens - 1) * model.hidden),
            .logits = try alloc.alloc(f32, (tokens - 1) * model.vocab),
        };
    }
};

pub const LayerGrads = struct {
    block: union(enum) {
        gdn: GdnGrads,
        attn: AttnGrads,
    },
    mlp: MlpGrads,
};

pub const Grads = struct {
    d_emb: []f32, // [vocab, hidden]
    layers: []LayerGrads,
};
/// 基座前向：out[t][o] = Σ_i W[o][i] * x[t][i]。量化权重逐行反量化后点积。
fn blockForward(alloc: Allocator, block: AttnBlock, x: []const f32, out: []f32, cache: *LayerCache, tokens: usize) !void {
    switch (block) {
        .gdn => |b| try gdnForward(b, alloc, x, out, &cache.block.gdn, tokens),
        .attn => |b| try attnForward(b, alloc, x, out, &cache.block.attn, tokens, 0),
    }
}

fn blockBackward(alloc: Allocator, block: AttnBlock, dy: []const f32, cache: *LayerCache, grads: *LayerGrads, tokens: usize) !void {
    switch (block) {
        .gdn => |b| try gdnBackward(b, alloc, dy, &cache.block.gdn, &grads.block.gdn, tokens),
        .attn => |b| try attnBackward(b, alloc, dy, &cache.block.attn, &grads.block.attn, tokens, 0),
    }
}

/// 前向：返回平均交叉熵 loss（位置 t 预测 ids[t+1]）。
pub fn forward(self: *const Model, alloc: Allocator, ids: []const usize, cache: *Cache, tokens: usize) !f64 {
    const hidden = self.hidden;
    const x = try alloc.alloc(f32, tokens * hidden);
    defer alloc.free(x);
    for (0..tokens) |t| {
        @memcpy(x[t * hidden ..][0..hidden], self.emb[ids[t] * hidden ..][0..hidden]);
    }
    const out = try alloc.alloc(f32, tokens * hidden);
    defer alloc.free(out);
    for (self.layers, cache.layers) |layer, *lc| {
        try blockForward(alloc, layer.block, x, out, lc, tokens);
        for (0..tokens * hidden) |j| x[j] += out[j];
        try mlpForward(layer.mlp, alloc, x, out, &lc.mlp, tokens);
        for (0..tokens * hidden) |j| x[j] += out[j];
    }
    @memcpy(cache.hidden_final[0 .. tokens * hidden], x[0 .. tokens * hidden]);
    const rows = tokens - 1;
    for (0..rows) |t| {
        elementwise.rmsNorm(cache.h_final[t * hidden ..][0..hidden], x[t * hidden ..][0..hidden], self.final_norm, self.eps);
    }
    try matvecBatch(alloc, cache.logits, self.lm_head, cache.h_final, rows, self.vocab, hidden);
    const losses = try alloc.alloc(f32, rows);
    defer alloc.free(losses);
    const dlogits = try alloc.alloc(f32, rows * self.vocab);
    defer alloc.free(dlogits);
    const targets = try alloc.alloc(c_int, rows);
    defer alloc.free(targets);
    for (0..rows) |t| targets[t] = @intCast(ids[t + 1]);
    host_ops.wk_host_softmax_ce_chunk_f32(dlogits.ptr, losses.ptr, cache.logits.ptr, targets.ptr, @intCast(rows), @intCast(self.vocab));
    var total: f64 = 0;
    for (losses) |l| total += l;
    return total / @as(f64, @floatFromInt(rows));
}

/// 反向：填充 `grads`（d_emb 与每层 LoRA 梯度）。
pub fn backward(self: *const Model, alloc: Allocator, ids: []const usize, cache: *Cache, grads: *Grads, tokens: usize) !void {
    const hidden = self.hidden;
    const rows = tokens - 1;
    // dlogits 由 CE 核重算（与前向同损失定义），再除以 rows 求平均。
    const dlogits = try alloc.alloc(f32, rows * self.vocab);
    defer alloc.free(dlogits);
    const losses = try alloc.alloc(f32, rows);
    defer alloc.free(losses);
    const targets = try alloc.alloc(c_int, rows);
    defer alloc.free(targets);
    for (0..rows) |t| targets[t] = @intCast(ids[t + 1]);
    host_ops.wk_host_softmax_ce_chunk_f32(dlogits.ptr, losses.ptr, cache.logits.ptr, targets.ptr, @intCast(rows), @intCast(self.vocab));
    const scale: f32 = 1.0 / @as(f32, @floatFromInt(rows));
    for (dlogits) |*v| v.* *= scale;
    // lm_head 反向（无 LoRA）。
    const dh = try alloc.alloc(f32, rows * hidden);
    defer alloc.free(dh);
    @memset(dh, 0);
    try transpose.transposeMatvecBatchAdd(alloc, dh, dlogits, self.lm_head, rows, self.vocab, hidden);
    // 最终 norm 反向；最后一行未参与 lm_head，梯度为 0。
    const d_next = try alloc.alloc(f32, tokens * hidden);
    defer alloc.free(d_next);
    @memset(d_next, 0);
    for (0..rows) |t| {
        host_ops.wk_host_rms_norm_backward(d_next[t * hidden ..].ptr, cache.hidden_final[t * hidden ..].ptr, self.final_norm.ptr, dh[t * hidden ..].ptr, @intCast(hidden), self.eps);
    }
    const d_mid = try alloc.alloc(f32, tokens * hidden);
    defer alloc.free(d_mid);
    var li: usize = self.layers.len;
    while (li > 0) {
        li -= 1;
        const layer = self.layers[li];
        const lc = &cache.layers[li];
        const lg = &grads.layers[li];
        zeroLayerGrads(lg);
        try mlpBackward(layer.mlp, alloc, d_next, &lc.mlp, &lg.mlp, tokens);
        for (0..tokens * hidden) |j| d_mid[j] = d_next[j] + lg.mlp.dx[j];
        try blockBackward(alloc, layer.block, d_mid, lc, lg, tokens);
        for (0..tokens * hidden) |j| d_next[j] = d_mid[j] + blockDx(lg)[j];
    }
    // embedding 梯度：按位置散加。
    @memset(grads.d_emb, 0);
    for (0..tokens) |t| {
        for (0..hidden) |j| grads.d_emb[ids[t] * hidden + j] += d_next[t * hidden + j];
    }
}

fn blockDx(lg: *const LayerGrads) []const f32 {
    return switch (lg.block) {
        .gdn => |g| g.dx,
        .attn => |g| g.dx,
    };
}

fn zeroLayerGrads(lg: *LayerGrads) void {
    switch (lg.block) {
        .gdn => |*g| zeroSlices(&.{ g.dx, g.dA_qkv, g.dB_qkv, g.dA_gate, g.dB_gate, g.dA_alpha, g.dB_alpha, g.dA_beta, g.dB_beta, g.dA_out, g.dB_out }),
        .attn => |*g| zeroSlices(&.{ g.dx, g.dA_q, g.dB_q, g.dA_k, g.dB_k, g.dA_v, g.dB_v, g.dA_out, g.dB_out }),
    }
    zeroSlices(&.{ lg.mlp.dx, lg.mlp.dA_gate, lg.mlp.dB_gate, lg.mlp.dA_up, lg.mlp.dB_up, lg.mlp.dA_down, lg.mlp.dB_down });
}

/// 按模型结构分配梯度张量（与 `Cache.init` 对偶）。调用方负责回收分配器。
pub fn buildGrads(alloc: Allocator, tokens: usize, model: *const Model) !Grads {
    const layers = try alloc.alloc(LayerGrads, model.layers.len);
    for (model.layers, 0..) |layer, li| {
        switch (layer.block) {
            .gdn => |b| {
                layers[li] = .{
                    .block = .{ .gdn = .{
                        .dx = try alloc.alloc(f32, tokens * model.hidden),
                        .dA_qkv = try alloc.alloc(f32, b.lora_qkv.rank * model.hidden),
                        .dB_qkv = try alloc.alloc(f32, b.convDim() * b.lora_qkv.rank),
                        .dA_gate = try alloc.alloc(f32, b.lora_gate.rank * model.hidden),
                        .dB_gate = try alloc.alloc(f32, b.valueDim() * b.lora_gate.rank),
                        .dA_alpha = try alloc.alloc(f32, b.lora_alpha.rank * model.hidden),
                        .dB_alpha = try alloc.alloc(f32, b.nv * b.lora_alpha.rank),
                        .dA_beta = try alloc.alloc(f32, b.lora_beta.rank * model.hidden),
                        .dB_beta = try alloc.alloc(f32, b.nv * b.lora_beta.rank),
                        .dA_out = try alloc.alloc(f32, b.lora_out.rank * b.valueDim()),
                        .dB_out = try alloc.alloc(f32, model.hidden * b.lora_out.rank),
                    } },
                    .mlp = .{
                        .dx = try alloc.alloc(f32, tokens * model.hidden),
                        .dA_gate = try alloc.alloc(f32, layer.mlp.lora_gate.rank * model.hidden),
                        .dB_gate = try alloc.alloc(f32, layer.mlp.ff * layer.mlp.lora_gate.rank),
                        .dA_up = try alloc.alloc(f32, layer.mlp.lora_up.rank * model.hidden),
                        .dB_up = try alloc.alloc(f32, layer.mlp.ff * layer.mlp.lora_up.rank),
                        .dA_down = try alloc.alloc(f32, layer.mlp.lora_down.rank * layer.mlp.ff),
                        .dB_down = try alloc.alloc(f32, model.hidden * layer.mlp.lora_down.rank),
                    },
                };
            },
            .attn => |b| {
                layers[li] = .{
                    .block = .{ .attn = .{
                        .dx = try alloc.alloc(f32, tokens * model.hidden),
                        .dA_q = try alloc.alloc(f32, b.lora_q.rank * model.hidden),
                        .dB_q = try alloc.alloc(f32, 2 * b.qDim() * b.lora_q.rank),
                        .dA_k = try alloc.alloc(f32, b.lora_k.rank * model.hidden),
                        .dB_k = try alloc.alloc(f32, b.kvDim() * b.lora_k.rank),
                        .dA_v = try alloc.alloc(f32, b.lora_v.rank * model.hidden),
                        .dB_v = try alloc.alloc(f32, b.kvDim() * b.lora_v.rank),
                        .dA_out = try alloc.alloc(f32, b.lora_out.rank * b.qDim()),
                        .dB_out = try alloc.alloc(f32, model.hidden * b.lora_out.rank),
                    } },
                    .mlp = .{
                        .dx = try alloc.alloc(f32, tokens * model.hidden),
                        .dA_gate = try alloc.alloc(f32, layer.mlp.lora_gate.rank * model.hidden),
                        .dB_gate = try alloc.alloc(f32, layer.mlp.ff * layer.mlp.lora_gate.rank),
                        .dA_up = try alloc.alloc(f32, layer.mlp.lora_up.rank * model.hidden),
                        .dB_up = try alloc.alloc(f32, layer.mlp.ff * layer.mlp.lora_up.rank),
                        .dA_down = try alloc.alloc(f32, layer.mlp.lora_down.rank * layer.mlp.ff),
                        .dB_down = try alloc.alloc(f32, model.hidden * layer.mlp.lora_down.rank),
                    },
                };
            },
        }
    }
    return .{ .d_emb = try alloc.alloc(f32, model.vocab * model.hidden), .layers = layers };
}

fn makeWeights(alloc: Allocator, rnd: *std.Random, n: usize) ![]f32 {
    const v = try alloc.alloc(f32, n);
    for (v) |*p| p.* = (rnd.float(f32) * 2.0 - 1.0) * 0.1;
    return v;
}

fn makeNorm(alloc: Allocator, rnd: *std.Random, n: usize) ![]f32 {
    const v = try makeWeights(alloc, rnd, n);
    for (v) |*p| p.* = 1.0 + 0.1 * (rnd.float(f32) * 2.0 - 1.0);
    return v;
}

fn makeLora(alloc: Allocator, in_dim: usize, out_dim: usize, seed: u64) !*lora.Layer {
    const p = try alloc.create(lora.Layer);
    p.* = try lora.Layer.init(alloc, 2, in_dim, out_dim, 4.0, seed);
    return p;
}

fn makeModelMlp(alloc: Allocator, rnd: *std.Random, hidden: usize, ff: usize, seed: u64) !*MlpTrain {
    const p = try alloc.create(MlpTrain);
    p.* = .{
        .hidden = hidden,
        .ff = ff,
        .eps = 1e-5,
        .norm_w = try makeNorm(alloc, rnd, hidden),
        .gate_w = .{ .f32 = try makeWeights(alloc, rnd, ff * hidden) },
        .up_w = .{ .f32 = try makeWeights(alloc, rnd, ff * hidden) },
        .down_w = .{ .f32 = try makeWeights(alloc, rnd, hidden * ff) },
        .lora_gate = try makeLora(alloc, hidden, ff, seed),
        .lora_up = try makeLora(alloc, hidden, ff, seed + 1),
        .lora_down = try makeLora(alloc, ff, hidden, seed + 2),
    };
    return p;
}

fn makeModelGdn(alloc: Allocator, rnd: *std.Random, hidden: usize, nv: usize, nk: usize, kd: usize, vd: usize, seed: u64) !*GdnTrain {
    const cd = 2 * nk * kd + nv * kd;
    const p = try alloc.create(GdnTrain);
    const ssm_a = try alloc.alloc(f32, nv);
    for (ssm_a) |*v| v.* = -(0.5 + rnd.float(f32));
    p.* = .{
        .hidden = hidden,
        .nv = nv,
        .nk = nk,
        .kd = kd,
        .vd = vd,
        .eps = 1e-5,
        .attn_norm = try makeNorm(alloc, rnd, hidden),
        .qkv_w = .{ .f32 = try makeWeights(alloc, rnd, cd * hidden) },
        .gate_w = .{ .f32 = try makeWeights(alloc, rnd, nv * vd * hidden) },
        .alpha_w = .{ .f32 = try makeWeights(alloc, rnd, nv * hidden) },
        .beta_w = .{ .f32 = try makeWeights(alloc, rnd, nv * hidden) },
        .out_w = .{ .f32 = try makeWeights(alloc, rnd, hidden * nv * vd) },
        .conv_w = try makeWeights(alloc, rnd, cd * 4),
        .ssm_a = ssm_a,
        .dt_bias = try makeWeights(alloc, rnd, nv),
        .ssm_norm = try makeNorm(alloc, rnd, vd),
        .lora_qkv = try makeLora(alloc, hidden, cd, seed),
        .lora_gate = try makeLora(alloc, hidden, nv * vd, seed + 1),
        .lora_alpha = try makeLora(alloc, hidden, nv, seed + 2),
        .lora_beta = try makeLora(alloc, hidden, nv, seed + 3),
        .lora_out = try makeLora(alloc, nv * vd, hidden, seed + 4),
    };
    return p;
}

fn makeModelAttn(alloc: Allocator, rnd: *std.Random, hidden: usize, heads: usize, kv_heads: usize, hd: usize, seed: u64) !*AttnTrain {
    const p = try alloc.create(AttnTrain);
    p.* = .{
        .hidden = hidden,
        .heads = heads,
        .kv_heads = kv_heads,
        .hd = hd,
        .rotary_dim = 2,
        .eps = 1e-5,
        .rope_base = 10000.0,
        .attn_norm = try makeNorm(alloc, rnd, hidden),
        .q_w = .{ .f32 = try makeWeights(alloc, rnd, 2 * heads * hd * hidden) },
        .k_w = .{ .f32 = try makeWeights(alloc, rnd, kv_heads * hd * hidden) },
        .v_w = .{ .f32 = try makeWeights(alloc, rnd, kv_heads * hd * hidden) },
        .o_w = .{ .f32 = try makeWeights(alloc, rnd, hidden * heads * hd) },
        .q_norm = try makeNorm(alloc, rnd, hd),
        .k_norm = try makeNorm(alloc, rnd, hd),
        .lora_q = try makeLora(alloc, hidden, 2 * heads * hd, seed),
        .lora_k = try makeLora(alloc, hidden, kv_heads * hd, seed + 1),
        .lora_v = try makeLora(alloc, hidden, kv_heads * hd, seed + 2),
        .lora_out = try makeLora(alloc, heads * hd, hidden, seed + 3),
    };
    return p;
}

fn makeModel(alloc: Allocator, seed: u64) !Model {
    var prng = std.Random.DefaultPrng.init(seed);
    var rnd = prng.random();
    const hidden = 4;
    const vocab = 6;
    const ff = 6;
    const layers = try alloc.alloc(Layer, 2);
    layers[0] = .{
        .block = .{ .gdn = try makeModelGdn(alloc, &rnd, hidden, 2, 1, 2, 2, seed) },
        .mlp = try makeModelMlp(alloc, &rnd, hidden, ff, seed + 10),
    };
    layers[1] = .{
        .block = .{ .attn = try makeModelAttn(alloc, &rnd, hidden, 2, 1, 2, seed + 20) },
        .mlp = try makeModelMlp(alloc, &rnd, hidden, ff, seed + 30),
    };
    return .{
        .hidden = hidden,
        .vocab = vocab,
        .eps = 1e-5,
        .emb = try makeWeights(alloc, &rnd, vocab * hidden),
        .final_norm = try makeNorm(alloc, &rnd, hidden),
        .lm_head = .{ .f32 = try makeWeights(alloc, &rnd, vocab * hidden) },
        .layers = layers,
    };
}

fn makeGrads(alloc: Allocator, tokens: usize, model: *const Model) !Grads {
    const layers = try alloc.alloc(LayerGrads, model.layers.len);
    for (model.layers, 0..) |layer, li| {
        switch (layer.block) {
            .gdn => |b| {
                layers[li] = .{
                    .block = .{ .gdn = .{
                        .dx = try alloc.alloc(f32, tokens * model.hidden),
                        .dA_qkv = try alloc.alloc(f32, b.lora_qkv.rank * model.hidden),
                        .dB_qkv = try alloc.alloc(f32, b.convDim() * b.lora_qkv.rank),
                        .dA_gate = try alloc.alloc(f32, b.lora_gate.rank * model.hidden),
                        .dB_gate = try alloc.alloc(f32, b.valueDim() * b.lora_gate.rank),
                        .dA_alpha = try alloc.alloc(f32, b.lora_alpha.rank * model.hidden),
                        .dB_alpha = try alloc.alloc(f32, b.nv * b.lora_alpha.rank),
                        .dA_beta = try alloc.alloc(f32, b.lora_beta.rank * model.hidden),
                        .dB_beta = try alloc.alloc(f32, b.nv * b.lora_beta.rank),
                        .dA_out = try alloc.alloc(f32, b.lora_out.rank * b.valueDim()),
                        .dB_out = try alloc.alloc(f32, model.hidden * b.lora_out.rank),
                    } },
                    .mlp = .{
                        .dx = try alloc.alloc(f32, tokens * model.hidden),
                        .dA_gate = try alloc.alloc(f32, layer.mlp.lora_gate.rank * model.hidden),
                        .dB_gate = try alloc.alloc(f32, layer.mlp.ff * layer.mlp.lora_gate.rank),
                        .dA_up = try alloc.alloc(f32, layer.mlp.lora_up.rank * model.hidden),
                        .dB_up = try alloc.alloc(f32, layer.mlp.ff * layer.mlp.lora_up.rank),
                        .dA_down = try alloc.alloc(f32, layer.mlp.lora_down.rank * layer.mlp.ff),
                        .dB_down = try alloc.alloc(f32, model.hidden * layer.mlp.lora_down.rank),
                    },
                };
            },
            .attn => |b| {
                layers[li] = .{
                    .block = .{ .attn = .{
                        .dx = try alloc.alloc(f32, tokens * model.hidden),
                        .dA_q = try alloc.alloc(f32, b.lora_q.rank * model.hidden),
                        .dB_q = try alloc.alloc(f32, 2 * b.qDim() * b.lora_q.rank),
                        .dA_k = try alloc.alloc(f32, b.lora_k.rank * model.hidden),
                        .dB_k = try alloc.alloc(f32, b.kvDim() * b.lora_k.rank),
                        .dA_v = try alloc.alloc(f32, b.lora_v.rank * model.hidden),
                        .dB_v = try alloc.alloc(f32, b.kvDim() * b.lora_v.rank),
                        .dA_out = try alloc.alloc(f32, b.lora_out.rank * b.qDim()),
                        .dB_out = try alloc.alloc(f32, model.hidden * b.lora_out.rank),
                    } },
                    .mlp = .{
                        .dx = try alloc.alloc(f32, tokens * model.hidden),
                        .dA_gate = try alloc.alloc(f32, layer.mlp.lora_gate.rank * model.hidden),
                        .dB_gate = try alloc.alloc(f32, layer.mlp.ff * layer.mlp.lora_gate.rank),
                        .dA_up = try alloc.alloc(f32, layer.mlp.lora_up.rank * model.hidden),
                        .dB_up = try alloc.alloc(f32, layer.mlp.ff * layer.mlp.lora_up.rank),
                        .dA_down = try alloc.alloc(f32, layer.mlp.lora_down.rank * layer.mlp.ff),
                        .dB_down = try alloc.alloc(f32, model.hidden * layer.mlp.lora_down.rank),
                    },
                };
            },
        }
    }
    return .{ .d_emb = try alloc.alloc(f32, model.vocab * model.hidden), .layers = layers };
}

test "整模型训练步：LoRA 与 embedding 梯度与有限差分一致" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var model = try makeModel(alloc, 7);
    const ids = [_]usize{ 1, 3, 0, 4 };
    const tokens = ids.len;
    var cache = try Cache.init(alloc, tokens, &model);
    const loss = try forward(&model, alloc, &ids, &cache, tokens);
    try std.testing.expect(loss > 0);
    var grads = try makeGrads(alloc, tokens, &model);
    try backward(&model, alloc, &ids, &cache, &grads, tokens);

    const h: f32 = 1e-3;
    // embedding 梯度。
    for (0..model.vocab * model.hidden) |i| {
        const orig = model.emb[i];
        model.emb[i] = orig + h;
        const lp = try forward(&model, alloc, &ids, &cache, tokens);
        model.emb[i] = orig - h;
        const lm = try forward(&model, alloc, &ids, &cache, tokens);
        model.emb[i] = orig;
        const want = @as(f32, @floatCast((lp - lm) / (2.0 * h)));
        try std.testing.expectApproxEqAbs(want, grads.d_emb[i], 3e-2);
    }
    // 全部 LoRA 参数。
    const check = struct {
        fn run(m: *const Model, dup_alloc: Allocator, c: *Cache, param: []f32, grad: []const f32, seq: []const usize, n_tokens: usize) !void {
            for (0..param.len) |i| {
                const orig = param[i];
                param[i] = orig + h;
                const lp = try forward(m, dup_alloc, seq, c, n_tokens);
                param[i] = orig - h;
                const lm = try forward(m, dup_alloc, seq, c, n_tokens);
                param[i] = orig;
                const want = @as(f32, @floatCast((lp - lm) / (2.0 * h)));
                try std.testing.expectApproxEqAbs(want, grad[i], 3e-2);
            }
        }
    }.run;
    // 第 0 层：GDN + MLP。
    const g0 = &grads.layers[0].block.gdn;
    try check(&model, alloc, &cache, model.layers[0].block.gdn.lora_qkv.a, g0.dA_qkv, &ids, tokens);
    try check(&model, alloc, &cache, model.layers[0].block.gdn.lora_qkv.b, g0.dB_qkv, &ids, tokens);
    try check(&model, alloc, &cache, model.layers[0].block.gdn.lora_gate.a, g0.dA_gate, &ids, tokens);
    try check(&model, alloc, &cache, model.layers[0].block.gdn.lora_gate.b, g0.dB_gate, &ids, tokens);
    try check(&model, alloc, &cache, model.layers[0].block.gdn.lora_alpha.a, g0.dA_alpha, &ids, tokens);
    try check(&model, alloc, &cache, model.layers[0].block.gdn.lora_alpha.b, g0.dB_alpha, &ids, tokens);
    try check(&model, alloc, &cache, model.layers[0].block.gdn.lora_beta.a, g0.dA_beta, &ids, tokens);
    try check(&model, alloc, &cache, model.layers[0].block.gdn.lora_beta.b, g0.dB_beta, &ids, tokens);
    try check(&model, alloc, &cache, model.layers[0].block.gdn.lora_out.a, g0.dA_out, &ids, tokens);
    try check(&model, alloc, &cache, model.layers[0].block.gdn.lora_out.b, g0.dB_out, &ids, tokens);
    const m0 = &grads.layers[0].mlp;
    try check(&model, alloc, &cache, model.layers[0].mlp.lora_gate.a, m0.dA_gate, &ids, tokens);
    try check(&model, alloc, &cache, model.layers[0].mlp.lora_gate.b, m0.dB_gate, &ids, tokens);
    try check(&model, alloc, &cache, model.layers[0].mlp.lora_up.a, m0.dA_up, &ids, tokens);
    try check(&model, alloc, &cache, model.layers[0].mlp.lora_up.b, m0.dB_up, &ids, tokens);
    try check(&model, alloc, &cache, model.layers[0].mlp.lora_down.a, m0.dA_down, &ids, tokens);
    try check(&model, alloc, &cache, model.layers[0].mlp.lora_down.b, m0.dB_down, &ids, tokens);
    // 第 1 层：全注意力 + MLP。
    const a1 = &grads.layers[1].block.attn;
    try check(&model, alloc, &cache, model.layers[1].block.attn.lora_q.a, a1.dA_q, &ids, tokens);
    try check(&model, alloc, &cache, model.layers[1].block.attn.lora_q.b, a1.dB_q, &ids, tokens);
    try check(&model, alloc, &cache, model.layers[1].block.attn.lora_k.a, a1.dA_k, &ids, tokens);
    try check(&model, alloc, &cache, model.layers[1].block.attn.lora_k.b, a1.dB_k, &ids, tokens);
    try check(&model, alloc, &cache, model.layers[1].block.attn.lora_v.a, a1.dA_v, &ids, tokens);
    try check(&model, alloc, &cache, model.layers[1].block.attn.lora_v.b, a1.dB_v, &ids, tokens);
    try check(&model, alloc, &cache, model.layers[1].block.attn.lora_out.a, a1.dA_out, &ids, tokens);
    try check(&model, alloc, &cache, model.layers[1].block.attn.lora_out.b, a1.dB_out, &ids, tokens);
    const m1 = &grads.layers[1].mlp;
    try check(&model, alloc, &cache, model.layers[1].mlp.lora_gate.a, m1.dA_gate, &ids, tokens);
    try check(&model, alloc, &cache, model.layers[1].mlp.lora_gate.b, m1.dB_gate, &ids, tokens);
    try check(&model, alloc, &cache, model.layers[1].mlp.lora_up.a, m1.dA_up, &ids, tokens);
    try check(&model, alloc, &cache, model.layers[1].mlp.lora_up.b, m1.dB_up, &ids, tokens);
    try check(&model, alloc, &cache, model.layers[1].mlp.lora_down.a, m1.dA_down, &ids, tokens);
    try check(&model, alloc, &cache, model.layers[1].mlp.lora_down.b, m1.dB_down, &ids, tokens);
}

test "整模型训练步：固定序列过拟合时 loss 下降" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var model = try makeModel(alloc, 11);
    const ids = [_]usize{ 1, 3, 0, 4 };
    const tokens = ids.len;
    var cache = try Cache.init(alloc, tokens, &model);
    var grads = try makeGrads(alloc, tokens, &model);
    // 收集全部 LoRA 参数与其梯度，逐参数纯 SGD。Adam 把每个坐标以固定步长
    // 推动，残差流幅度膨胀后归一化雅可比压没梯度；SGD 保持参数靠近初值。
    const params = [_]struct { p: []f32, g: []f32 }{
        .{ .p = model.layers[0].block.gdn.lora_qkv.a, .g = grads.layers[0].block.gdn.dA_qkv },
        .{ .p = model.layers[0].block.gdn.lora_qkv.b, .g = grads.layers[0].block.gdn.dB_qkv },
        .{ .p = model.layers[0].block.gdn.lora_gate.a, .g = grads.layers[0].block.gdn.dA_gate },
        .{ .p = model.layers[0].block.gdn.lora_gate.b, .g = grads.layers[0].block.gdn.dB_gate },
        .{ .p = model.layers[0].block.gdn.lora_alpha.a, .g = grads.layers[0].block.gdn.dA_alpha },
        .{ .p = model.layers[0].block.gdn.lora_alpha.b, .g = grads.layers[0].block.gdn.dB_alpha },
        .{ .p = model.layers[0].block.gdn.lora_beta.a, .g = grads.layers[0].block.gdn.dA_beta },
        .{ .p = model.layers[0].block.gdn.lora_beta.b, .g = grads.layers[0].block.gdn.dB_beta },
        .{ .p = model.layers[0].block.gdn.lora_out.a, .g = grads.layers[0].block.gdn.dA_out },
        .{ .p = model.layers[0].block.gdn.lora_out.b, .g = grads.layers[0].block.gdn.dB_out },
        .{ .p = model.layers[0].mlp.lora_gate.a, .g = grads.layers[0].mlp.dA_gate },
        .{ .p = model.layers[0].mlp.lora_gate.b, .g = grads.layers[0].mlp.dB_gate },
        .{ .p = model.layers[0].mlp.lora_up.a, .g = grads.layers[0].mlp.dA_up },
        .{ .p = model.layers[0].mlp.lora_up.b, .g = grads.layers[0].mlp.dB_up },
        .{ .p = model.layers[0].mlp.lora_down.a, .g = grads.layers[0].mlp.dA_down },
        .{ .p = model.layers[0].mlp.lora_down.b, .g = grads.layers[0].mlp.dB_down },
        .{ .p = model.layers[1].block.attn.lora_q.a, .g = grads.layers[1].block.attn.dA_q },
        .{ .p = model.layers[1].block.attn.lora_q.b, .g = grads.layers[1].block.attn.dB_q },
        .{ .p = model.layers[1].block.attn.lora_k.a, .g = grads.layers[1].block.attn.dA_k },
        .{ .p = model.layers[1].block.attn.lora_k.b, .g = grads.layers[1].block.attn.dB_k },
        .{ .p = model.layers[1].block.attn.lora_v.a, .g = grads.layers[1].block.attn.dA_v },
        .{ .p = model.layers[1].block.attn.lora_v.b, .g = grads.layers[1].block.attn.dB_v },
        .{ .p = model.layers[1].block.attn.lora_out.a, .g = grads.layers[1].block.attn.dA_out },
        .{ .p = model.layers[1].block.attn.lora_out.b, .g = grads.layers[1].block.attn.dB_out },
        .{ .p = model.layers[1].mlp.lora_gate.a, .g = grads.layers[1].mlp.dA_gate },
        .{ .p = model.layers[1].mlp.lora_gate.b, .g = grads.layers[1].mlp.dB_gate },
        .{ .p = model.layers[1].mlp.lora_up.a, .g = grads.layers[1].mlp.dA_up },
        .{ .p = model.layers[1].mlp.lora_up.b, .g = grads.layers[1].mlp.dB_up },
        .{ .p = model.layers[1].mlp.lora_down.a, .g = grads.layers[1].mlp.dA_down },
        .{ .p = model.layers[1].mlp.lora_down.b, .g = grads.layers[1].mlp.dB_down },
    };
    var first_loss: f64 = 0;
    var last_loss: f64 = 0;
    var step: usize = 0;
    for (0..2000) |_| {
        const loss = try forward(&model, alloc, &ids, &cache, tokens);
        if (step == 0) first_loss = loss;
        last_loss = loss;
        try backward(&model, alloc, &ids, &cache, &grads, tokens);
        step += 1;
        for (params) |pr| {
            for (pr.p, pr.g) |*pv, gv| pv.* -= 0.5 * gv;
        }
    }
    // 冻结随机基座 + 低秩 LoRA 的可达流形内存在局部极小（本夹具地板
    // 约 0.90× 初始 loss），故只断言训练回路确实降低 loss；梯度正确性
    // 由上面的有限差分测试保证，单块过拟合见各子块测试。
    try std.testing.expect(last_loss < first_loss * 0.95);
}

pub const LoadError = error{
    MissingMetadata,
    InvalidMetadata,
    MissingTensor,
    InvalidTensorShape,
    UnsupportedQuant,
    OutOfMemory,
};

pub const Options = struct {
    rank: usize = 8,
    alpha: f32 = 16.0,
    seed: u64 = 0,
};

fn metaUint(file: *const gguf.File, key: []const u8) LoadError!u64 {
    return file.getUint(key) orelse return error.MissingMetadata;
}

fn metaFloat(file: *const gguf.File, key: []const u8) LoadError!f64 {
    return file.getFloat(key) orelse return error.MissingMetadata;
}

fn tensorData(file: *const gguf.File, name: []const u8) LoadError!*const gguf.Tensor {
    return file.findTensor(name) orelse return error.MissingTensor;
}

/// 把一个张量全部反量化为 f32 副本，行主序与 GGUF dims 顺序一致
/// （dims[0] 为最内层）。F32 直接拷贝，其余类型逐行展开。
fn dequantTensor(alloc: Allocator, file: *const gguf.File, t: *const gguf.Tensor) LoadError![]f32 {
    const data = file.tensorData(t) catch return error.InvalidTensorShape;
    const out = alloc.alloc(f32, @intCast(t.nElems())) catch return error.OutOfMemory;
    errdefer alloc.free(out);
    if (t.ttype == .f32) {
        const src: []const f32 = @as([*]align(4) const f32, @ptrCast(@alignCast(data.ptr)))[0 .. data.len / 4];
        if (src.len != out.len) return error.InvalidTensorShape;
        @memcpy(out, src);
        return out;
    }
    if (t.ttype == .f16 or t.ttype == .bf16) {
        // 逐元素转换，不走 QuantRow 的行块假设（短向量不满足整行块）。
        const n = data.len / 2;
        if (n != out.len) return error.InvalidTensorShape;
        for (0..n) |i| {
            const bits = std.mem.readInt(u16, data[i * 2 ..][0..2], .little);
            out[i] = if (t.ttype == .f16)
                @floatCast(@as(f16, @bitCast(bits)))
            else
                @floatCast(@as(f32, @bitCast(@as(u32, bits) << 16)));
        }
        return out;
    }
    const qr = gguf.QuantRow.init(t.*, data);
    const row_buf = alloc.alloc(f32, qr.cols()) catch return error.OutOfMemory;
    defer alloc.free(row_buf);
    var offset: usize = 0;
    for (0..qr.rows) |r| {
        backend_cpu.dequantRowInto(row_buf, qr, r);
        @memcpy(out[offset ..][0..qr.cols()], row_buf);
        offset += qr.cols();
    }
    if (offset != out.len) return error.InvalidTensorShape;
    return out;
}

fn vec(alloc: Allocator, file: *const gguf.File, name: []const u8) LoadError![]f32 {
    const t = try tensorData(file, name);
    if (t.dims.len != 1) return error.InvalidTensorShape;
    return dequantTensor(alloc, file, t);
}

fn linear(alloc: Allocator, file: *const gguf.File, name: []const u8) LoadError!backend.LinearW {
    const t = try tensorData(file, name);
    if (t.dims.len != 2) return error.InvalidTensorShape;
    const w = try dequantTensor(alloc, file, t);
    return .{ .f32 = w };
}

fn mkLora(alloc: Allocator, opts: Options, in_dim: usize, out_dim: usize, seed: u64) LoadError!*lora.Layer {
    const p = alloc.create(lora.Layer) catch return error.OutOfMemory;
    p.* = lora.Layer.init(alloc, opts.rank, in_dim, out_dim, opts.alpha, seed) catch return error.OutOfMemory;
    return p;
}

fn isFullAttention(interval: u32, layer: u32) bool {
    return interval > 0 and layer % interval == interval - 1;
}

/// 从 GGUF 字节构建训练模型（主干层）。返回的模型用 arena/分配器所有权，
/// 释放时由调用方统一回收（各子结构均由同一 alloc 分配）。
pub fn load(alloc: Allocator, data: []const u8, opts: Options) !Model {
    var file = try gguf.parse(alloc, data);
    defer file.deinit();

    const block_count: u32 = @intCast(try metaUint(&file, "qwen35.block_count"));
    var n_layers = block_count;
    const n_nextn: u32 = if (file.getUint("qwen35.nextn_predict_layers")) |v| @intCast(v) else 0;
    if (n_nextn > 0 and n_nextn < n_layers) n_layers -= n_nextn;
    const hidden: usize = @intCast(try metaUint(&file, "qwen35.embedding_length"));
    const ff: usize = @intCast(try metaUint(&file, "qwen35.feed_forward_length"));
    const n_heads: usize = @intCast(try metaUint(&file, "qwen35.attention.head_count"));
    const n_kv_heads: usize = @intCast(try metaUint(&file, "qwen35.attention.head_count_kv"));
    const head_dim: usize = @intCast(try metaUint(&file, "qwen35.attention.key_length"));
    const interval: u32 = @intCast(try metaUint(&file, "qwen35.full_attention_interval"));
    const eps: f32 = @floatCast(try metaFloat(&file, "qwen35.attention.layer_norm_rms_epsilon"));
    // GDN 的 k/v 每头维度均为 state_size，与全注意力 head_dim 无关；
    // v 头数 = inner_size / state_size，k 头数 = group_count。
    const kd: usize = @intCast(try metaUint(&file, "qwen35.ssm.state_size"));
    const inner_size: usize = @intCast(try metaUint(&file, "qwen35.ssm.inner_size"));
    const nk: usize = @intCast(try metaUint(&file, "qwen35.ssm.group_count"));
    const rope_base: f32 = @floatCast(try metaFloat(&file, "qwen35.rope.freq_base"));
    const rotary_dim: usize = @intCast(try metaUint(&file, "qwen35.rope.dimension_count"));
    if (inner_size % kd != 0) return error.InvalidMetadata;
    const nv = inner_size / kd;
    const value_dim = nv * kd;
    const conv_dim = 2 * nk * kd + nv * kd;

    const emb_t = try tensorData(&file, "token_embd.weight");
    if (emb_t.dims.len != 2 or emb_t.dims[0] != hidden) return error.InvalidTensorShape;
    const vocab: usize = @intCast(emb_t.nElems() / hidden);
    const emb = try dequantTensor(alloc, &file, emb_t);
    const final_norm = try vec(alloc, &file, "output_norm.weight");
    const lm_head: backend.LinearW = blk: {
        if (file.findTensor("output.weight")) |_| {
            break :blk try linear(alloc, &file, "output.weight");
        }
        // 词表与 embedding 绑定：lm_head 复用 embedding 的副本。
        const copy = try alloc.dupe(f32, emb);
        break :blk .{ .f32 = copy };
    };

    const layers = try alloc.alloc(Layer, n_layers);
    for (0..n_layers) |li| {
        const li32: u32 = @intCast(li);
        const seed = opts.seed +% (li * 7919);
        const mlp = try alloc.create(MlpTrain);
        mlp.* = .{
            .hidden = hidden,
            .ff = ff,
            .eps = eps,
            .norm_w = try vec(alloc, &file, blk: {
                var buf: [64]u8 = undefined;
                break :blk try std.fmt.bufPrint(&buf, "blk.{d}.post_attention_norm.weight", .{li});
            }),
            .gate_w = try linear(alloc, &file, blk: {
                var buf: [64]u8 = undefined;
                break :blk try std.fmt.bufPrint(&buf, "blk.{d}.ffn_gate.weight", .{li});
            }),
            .up_w = try linear(alloc, &file, blk: {
                var buf: [64]u8 = undefined;
                break :blk try std.fmt.bufPrint(&buf, "blk.{d}.ffn_up.weight", .{li});
            }),
            .down_w = try linear(alloc, &file, blk: {
                var buf: [64]u8 = undefined;
                break :blk try std.fmt.bufPrint(&buf, "blk.{d}.ffn_down.weight", .{li});
            }),
            .lora_gate = try mkLora(alloc, opts, hidden, ff, seed),
            .lora_up = try mkLora(alloc, opts, hidden, ff, seed + 1),
            .lora_down = try mkLora(alloc, opts, ff, hidden, seed + 2),
        };
        if (isFullAttention(interval, li32)) {
            const a = try alloc.create(AttnTrain);
            a.* = .{
                .hidden = hidden,
                .heads = n_heads,
                .kv_heads = n_kv_heads,
                .hd = head_dim,
                .rotary_dim = rotary_dim,
                .eps = eps,
                .rope_base = rope_base,
                .attn_norm = try vec(alloc, &file, blk: {
                    var buf: [64]u8 = undefined;
                    break :blk try std.fmt.bufPrint(&buf, "blk.{d}.attn_norm.weight", .{li});
                }),
                .q_w = try linear(alloc, &file, blk: {
                    var buf: [64]u8 = undefined;
                    break :blk try std.fmt.bufPrint(&buf, "blk.{d}.attn_q.weight", .{li});
                }),
                .k_w = try linear(alloc, &file, blk: {
                    var buf: [64]u8 = undefined;
                    break :blk try std.fmt.bufPrint(&buf, "blk.{d}.attn_k.weight", .{li});
                }),
                .v_w = try linear(alloc, &file, blk: {
                    var buf: [64]u8 = undefined;
                    break :blk try std.fmt.bufPrint(&buf, "blk.{d}.attn_v.weight", .{li});
                }),
                .o_w = try linear(alloc, &file, blk: {
                    var buf: [64]u8 = undefined;
                    break :blk try std.fmt.bufPrint(&buf, "blk.{d}.attn_output.weight", .{li});
                }),
                .q_norm = try vec(alloc, &file, blk: {
                    var buf: [64]u8 = undefined;
                    break :blk try std.fmt.bufPrint(&buf, "blk.{d}.attn_q_norm.weight", .{li});
                }),
                .k_norm = try vec(alloc, &file, blk: {
                    var buf: [64]u8 = undefined;
                    break :blk try std.fmt.bufPrint(&buf, "blk.{d}.attn_k_norm.weight", .{li});
                }),
                .lora_q = try mkLora(alloc, opts, hidden, 2 * n_heads * head_dim, seed + 3),
                .lora_k = try mkLora(alloc, opts, hidden, n_kv_heads * head_dim, seed + 4),
                .lora_v = try mkLora(alloc, opts, hidden, n_kv_heads * head_dim, seed + 5),
                .lora_out = try mkLora(alloc, opts, n_heads * head_dim, hidden, seed + 6),
            };
            layers[li] = .{ .block = .{ .attn = a }, .mlp = mlp };
        } else {
            const g = try alloc.create(GdnTrain);
            // conv 权重 GGUF 布局为 [kernel][channel]；训练底座用 [channel][4]。
            const conv_t = try tensorData(&file, blk: {
                var buf: [64]u8 = undefined;
                break :blk try std.fmt.bufPrint(&buf, "blk.{d}.ssm_conv1d.weight", .{li});
            });
            if (conv_t.dims.len != 2) return error.InvalidTensorShape;
            const conv_raw = try dequantTensor(alloc, &file, conv_t);
            if (conv_raw.len != 4 * conv_dim) return error.InvalidTensorShape;
            const conv_w = try alloc.alloc(f32, 4 * conv_dim);
            for (0..4) |k| {
                for (0..conv_dim) |c| conv_w[c * 4 + k] = conv_raw[k * conv_dim + c];
            }
            // ssm_a 张量存 A_log；底座需要 -exp(A_log)。
            const a_log = try vec(alloc, &file, blk: {
                var buf: [64]u8 = undefined;
                break :blk try std.fmt.bufPrint(&buf, "blk.{d}.ssm_a", .{li});
            });
            if (a_log.len != nv) return error.InvalidTensorShape;
            const ssm_a = try alloc.alloc(f32, nv);
            for (a_log, 0..) |v, i| ssm_a[i] = -@exp(v);
            g.* = .{
                .hidden = hidden,
                .nv = nv,
                .nk = nk,
                .kd = kd,
                .vd = kd,
                .eps = eps,
                .attn_norm = try vec(alloc, &file, blk: {
                    var buf: [64]u8 = undefined;
                    break :blk try std.fmt.bufPrint(&buf, "blk.{d}.attn_norm.weight", .{li});
                }),
                .qkv_w = try linear(alloc, &file, blk: {
                    var buf: [64]u8 = undefined;
                    break :blk try std.fmt.bufPrint(&buf, "blk.{d}.attn_qkv.weight", .{li});
                }),
                .gate_w = try linear(alloc, &file, blk: {
                    var buf: [64]u8 = undefined;
                    break :blk try std.fmt.bufPrint(&buf, "blk.{d}.attn_gate.weight", .{li});
                }),
                .alpha_w = try linear(alloc, &file, blk: {
                    var buf: [64]u8 = undefined;
                    break :blk try std.fmt.bufPrint(&buf, "blk.{d}.ssm_alpha.weight", .{li});
                }),
                .beta_w = try linear(alloc, &file, blk: {
                    var buf: [64]u8 = undefined;
                    break :blk try std.fmt.bufPrint(&buf, "blk.{d}.ssm_beta.weight", .{li});
                }),
                .out_w = try linear(alloc, &file, blk: {
                    var buf: [64]u8 = undefined;
                    break :blk try std.fmt.bufPrint(&buf, "blk.{d}.ssm_out.weight", .{li});
                }),
                .conv_w = conv_w,
                .ssm_a = ssm_a,
                .dt_bias = try vec(alloc, &file, blk: {
                    var buf: [64]u8 = undefined;
                    break :blk try std.fmt.bufPrint(&buf, "blk.{d}.ssm_dt.bias", .{li});
                }),
                .ssm_norm = try vec(alloc, &file, blk: {
                    var buf: [64]u8 = undefined;
                    break :blk try std.fmt.bufPrint(&buf, "blk.{d}.ssm_norm.weight", .{li});
                }),
                .lora_qkv = try mkLora(alloc, opts, hidden, conv_dim, seed + 3),
                .lora_gate = try mkLora(alloc, opts, hidden, value_dim, seed + 4),
                .lora_alpha = try mkLora(alloc, opts, hidden, nv, seed + 5),
                .lora_beta = try mkLora(alloc, opts, hidden, nv, seed + 6),
                .lora_out = try mkLora(alloc, opts, value_dim, hidden, seed + 7),
            };
            layers[li] = .{ .block = .{ .gdn = g }, .mlp = mlp };
        }
    }
    return .{
        .hidden = hidden,
        .vocab = vocab,
        .eps = eps,
        .emb = emb,
        .final_norm = final_norm,
        .lm_head = lm_head,
        .layers = layers,
    };
}

// ---------------------------------------------------------------------------
// 测试：手写最小 GGUF 构造器（F32 张量 + uint32/float32 元数据）
// ---------------------------------------------------------------------------

const TestTensor = struct {
    name: []const u8,
    dims: []const usize, // dims[0] 最内层
    values: []const f32,
    dtype: u32 = 0, // 0=f32, 1=f16
};

fn putU32(a: Allocator, out: *std.ArrayList(u8), v: u32) !void {
    var b: [4]u8 = undefined;
    std.mem.writeInt(u32, &b, v, .little);
    try out.appendSlice(a, &b);
}

fn putU64(a: Allocator, out: *std.ArrayList(u8), v: u64) !void {
    var b: [8]u8 = undefined;
    std.mem.writeInt(u64, &b, v, .little);
    try out.appendSlice(a, &b);
}

fn putStr(a: Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try putU64(a, out, s.len);
    try out.appendSlice(a, s);
}

/// 构造一个含两层（GDN + 全注意力）的 F32 GGUF 字节流。
fn buildTestGguf(alloc: Allocator) ![]u8 {
    var rng_state: u64 = 0x9e3779b97f4a7c15;
    const fill = struct {
        fn next(st: *u64) f32 {
            st.* ^= st.* << 13;
            st.* ^= st.* >> 7;
            st.* ^= st.* << 17;
            return (@as(f32, @floatFromInt(st.* % 1000)) / 1000.0 - 0.5) * 0.4;
        }
    }.next;
    const mk = struct {
        fn run(a: Allocator, st: *u64, n: usize) ![]f32 {
            const v = try a.alloc(f32, n);
            for (v) |*p| p.* = fill(st);
            return v;
        }
    }.run;
    const ones = struct {
        fn run(a: Allocator, n: usize) ![]f32 {
            const v = try a.alloc(f32, n);
            @memset(v, 1.0);
            return v;
        }
    }.run;

    const hidden = 4;
    const ff = 6;
    const vocab = 6;
    const tensors = [_]TestTensor{
        .{ .name = "token_embd.weight", .dims = &.{ hidden, vocab }, .values = try mk(alloc, &rng_state, hidden * vocab) },
        .{ .name = "output_norm.weight", .dims = &.{hidden}, .values = try alloc.alloc(f32, hidden) },
        // 第 0 层：GDN。
        .{ .name = "blk.0.attn_norm.weight", .dims = &.{hidden}, .values = try ones(alloc, hidden) },
        .{ .name = "blk.0.post_attention_norm.weight", .dims = &.{hidden}, .values = try ones(alloc, hidden) },
        .{ .name = "blk.0.ffn_gate.weight", .dims = &.{ hidden, ff }, .values = try mk(alloc, &rng_state, hidden * ff) },
        .{ .name = "blk.0.ffn_up.weight", .dims = &.{ hidden, ff }, .values = try mk(alloc, &rng_state, hidden * ff) },
        .{ .name = "blk.0.ffn_down.weight", .dims = &.{ ff, hidden }, .values = try mk(alloc, &rng_state, ff * hidden) },
        .{ .name = "blk.0.attn_qkv.weight", .dims = &.{ hidden, 8 }, .values = try mk(alloc, &rng_state, hidden * 8) },
        .{ .name = "blk.0.attn_gate.weight", .dims = &.{ hidden, 4 }, .values = try mk(alloc, &rng_state, hidden * 4) },
        .{ .name = "blk.0.ssm_alpha.weight", .dims = &.{ hidden, 2 }, .values = try mk(alloc, &rng_state, hidden * 2) },
        .{ .name = "blk.0.ssm_beta.weight", .dims = &.{ hidden, 2 }, .values = try mk(alloc, &rng_state, hidden * 2) },
        .{ .name = "blk.0.ssm_conv1d.weight", .dims = &.{ 4, 8 }, .values = try mk(alloc, &rng_state, 4 * 8) },
        .{ .name = "blk.0.ssm_dt.bias", .dims = &.{2}, .values = try mk(alloc, &rng_state, 2) },
        .{ .name = "blk.0.ssm_a", .dims = &.{2}, .values = &.{ -1.0, -0.5 } },
        .{ .name = "blk.0.ssm_norm.weight", .dims = &.{2}, .values = try ones(alloc, 2) },
        .{ .name = "blk.0.ssm_out.weight", .dims = &.{ 4, hidden }, .values = try mk(alloc, &rng_state, 4 * hidden) },
        // 第 1 层：全注意力。
        .{ .name = "blk.1.attn_norm.weight", .dims = &.{hidden}, .values = try ones(alloc, hidden) },
        .{ .name = "blk.1.post_attention_norm.weight", .dims = &.{hidden}, .values = try ones(alloc, hidden) },
        .{ .name = "blk.1.ffn_gate.weight", .dims = &.{ hidden, ff }, .values = try mk(alloc, &rng_state, hidden * ff) },
        .{ .name = "blk.1.ffn_up.weight", .dims = &.{ hidden, ff }, .values = try mk(alloc, &rng_state, hidden * ff) },
        .{ .name = "blk.1.ffn_down.weight", .dims = &.{ ff, hidden }, .values = try mk(alloc, &rng_state, ff * hidden) },
        .{ .name = "blk.1.attn_q.weight", .dims = &.{ hidden, 8 }, .values = try mk(alloc, &rng_state, hidden * 8) },
        .{ .name = "blk.1.attn_k.weight", .dims = &.{ hidden, 2 }, .values = try mk(alloc, &rng_state, hidden * 2) },
        .{ .name = "blk.1.attn_v.weight", .dims = &.{ hidden, 2 }, .values = try mk(alloc, &rng_state, hidden * 2) },
        .{ .name = "blk.1.attn_output.weight", .dims = &.{ 4, hidden }, .values = try mk(alloc, &rng_state, 4 * hidden) },
        .{ .name = "blk.1.attn_q_norm.weight", .dims = &.{2}, .values = try ones(alloc, 2) },
        .{ .name = "blk.1.attn_k_norm.weight", .dims = &.{2}, .values = try ones(alloc, 2) },
    };
    var out = std.ArrayList(u8).empty;
    try out.appendSlice(alloc, "GGUF");
    try putU32(alloc, &out, 3);
    try putU64(alloc, &out, tensors.len);
    const kvs = [_]struct { key: []const u8, is_float: bool, val: f64 }{
        .{ .key = "qwen35.block_count", .is_float = false, .val = 2 },
        .{ .key = "qwen35.embedding_length", .is_float = false, .val = 4 },
        .{ .key = "qwen35.feed_forward_length", .is_float = false, .val = 6 },
        .{ .key = "qwen35.attention.head_count", .is_float = false, .val = 2 },
        .{ .key = "qwen35.attention.head_count_kv", .is_float = false, .val = 1 },
        .{ .key = "qwen35.attention.key_length", .is_float = false, .val = 2 },
        .{ .key = "qwen35.full_attention_interval", .is_float = false, .val = 2 },
        .{ .key = "qwen35.ssm.state_size", .is_float = false, .val = 2 },
        .{ .key = "qwen35.ssm.inner_size", .is_float = false, .val = 4 },
        .{ .key = "qwen35.ssm.group_count", .is_float = false, .val = 1 },
        .{ .key = "qwen35.rope.dimension_count", .is_float = false, .val = 2 },
        .{ .key = "qwen35.attention.layer_norm_rms_epsilon", .is_float = true, .val = 1e-5 },
        .{ .key = "qwen35.rope.freq_base", .is_float = true, .val = 10000.0 },
    };
    try putU64(alloc, &out, kvs.len);
    for (kvs) |kv| {
        try putStr(alloc, &out, kv.key);
        if (kv.is_float) {
            try putU32(alloc, &out, 6); // float32
            var b: [4]u8 = undefined;
            std.mem.writeInt(u32, &b, @bitCast(@as(f32, @floatCast(kv.val))), .little);
            try out.appendSlice(alloc, &b);
        } else {
            try putU32(alloc, &out, 4); // uint32
            try putU32(alloc, &out, @intFromFloat(kv.val));
        }
    }
    var offset: u64 = 0;
    for (tensors) |t| {
        try putStr(alloc, &out, t.name);
        try putU32(alloc, &out, @intCast(t.dims.len));
        for (t.dims) |d| try putU64(alloc, &out, @intCast(d));
        try putU32(alloc, &out, t.dtype);
        try putU64(alloc, &out, offset);
        offset += @intCast(std.mem.alignForward(usize, t.values.len * 4, 32));
    }
    while (out.items.len % 32 != 0) try out.append(alloc, 0);
    for (tensors) |t| {
        for (t.values) |v| {
            if (t.dtype == 1) {
                var b: [2]u8 = undefined;
                std.mem.writeInt(u16, &b, @bitCast(@as(f16, @floatCast(v))), .little);
                try out.appendSlice(alloc, &b);
            } else {
                var b: [4]u8 = undefined;
                std.mem.writeInt(u32, &b, @bitCast(v), .little);
                try out.appendSlice(alloc, &b);
            }
        }
        while (out.items.len % 32 != 0) try out.append(alloc, 0);
    }
    return try out.toOwnedSlice(alloc);
}

test "加载 Qwen3.5 GGUF：结构与前向/反向数值正确" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const data = try buildTestGguf(alloc);
    var model = try load(alloc, data, .{ .rank = 2, .alpha = 4.0, .seed = 7 });
    try std.testing.expectEqual(@as(usize, 4), model.hidden);
    try std.testing.expectEqual(@as(usize, 6), model.vocab);
    try std.testing.expectEqual(@as(usize, 2), model.layers.len);
    try std.testing.expect(std.meta.activeTag(model.layers[0].block) == .gdn);
    try std.testing.expect(std.meta.activeTag(model.layers[1].block) == .attn);
    // tied 词表：lm_head 与 embedding 数据相同。
    try std.testing.expectEqualSlices(f32, model.emb, model.lm_head.f32);

    const ids = [_]usize{ 1, 3, 0, 4 };
    const tokens = ids.len;
    var cache = try Cache.init(alloc, tokens, &model);
    const loss = try forward(&model, alloc, &ids, &cache, tokens);
    try std.testing.expect(std.math.isFinite(loss) and loss > 0);
    var grads = try buildGrads(alloc, tokens, &model);
    try backward(&model, alloc, &ids, &cache, &grads, tokens);
    var any = false;
    for (grads.d_emb) |v| {
        if (v != 0) any = true;
    }
    try std.testing.expect(any);
    // 单点有限差分：第一层 GDN 的 lora_qkv.b。
    const param = model.layers[0].block.gdn.lora_qkv.b;
    const grad = grads.layers[0].block.gdn.dB_qkv;
    const h: f32 = 1e-3;
    const orig = param[0];
    param[0] = orig + h;
    const lp = try forward(&model, alloc, &ids, &cache, tokens);
    param[0] = orig - h;
    const lm = try forward(&model, alloc, &ids, &cache, tokens);
    param[0] = orig;
    const want = @as(f32, @floatCast((lp - lm) / (2.0 * h)));
    try std.testing.expectApproxEqAbs(want, grad[0], 3e-2);
}

test "加载 Qwen3.5 GGUF：缺失元数据明确报错" {
    try std.testing.expectError(error.BadMagic, load(std.testing.allocator, "not a gguf file", .{}));
}

test "加载真实 Qwen3.5-0.8B GGUF（WUKONG_TUNE_REAL_GGUF 启用时）" {
    const path_z = std.c.getenv("WUKONG_TUNE_REAL_GGUF") orelse return;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const data = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, std.mem.span(path_z), alloc, .limited(4 << 30));
    var model = try load(alloc, data, .{ .rank = 8, .alpha = 16.0, .seed = 1 });
    try std.testing.expect(model.hidden == 1024);
    try std.testing.expect(model.layers.len > 0);
    try std.testing.expect(model.vocab > 200_000);
    const ids = [_]usize{ 1, 2, 3, 4 };
    const tokens = ids.len;
    var cache = try Cache.init(alloc, tokens, &model);
    const loss = try forward(&model, alloc, &ids, &cache, tokens);
    try std.testing.expect(std.math.isFinite(loss) and loss > 0);
    std.debug.print("real qwen35 load: layers={d} vocab={d} loss={d}\n", .{ model.layers.len, model.vocab, loss });
}
