//! 全注意力层的训练前向/反向（CPU 参考实现），对齐 `forwardFull`：
//!   h = RMSNorm(x)
//!   qg = Q(h) + LoRA，逐头拆成 q 与 gate（每头 [q | gate] 各 hd 维）
//!   k = K(h) + LoRA，v = V(h) + LoRA
//!   q/k 逐头 RMSNorm 后各旋前 rotary_dim 维 RoPE
//!   gout = softmax(q·kᵀ·scale) v ⊙ sigmoid(gate)（因果）
//!   out = O(gout) + LoRA
//! 前向保存反向所需的激活，反向按输出投影 → 注意力 → RoPE → 逐头 norm →
//! 投影 → 输入 norm 的顺序回传。基座权重冻结，只训练 q/k/v/o 四个 LoRA。

const std = @import("std");
const Allocator = std.mem.Allocator;
const backend = @import("../../../backend.zig");
const backend_cpu = @import("../../../backends/cpu/backend.zig");
const elementwise = @import("../../../backends/cpu/elementwise.zig");
const host_ops = @import("../../../backends/cpu/host_ops.zig");
const lora = @import("../lora.zig");
const transpose = @import("../../../backends/cpu/train_matmul.zig");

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
pub const Cache = struct {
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

    pub fn init(alloc: Allocator, tokens: usize, self: *const AttnTrain) !Cache {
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

pub const Grads = struct {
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

fn ropeRow(x: []f32, heads: usize, hd: usize, rotary_dim: usize, pos: u32, base: f32) void {
    // 只旋转每个头的前 rotary_dim 维，与 wk_host_rope_neox_backward 配对。
    for (0..heads) |hh| {
        const head = x[hh * hd ..][0..hd];
        host_ops.wk_host_rope_neox(head[0..rotary_dim].ptr, 1, @intCast(rotary_dim), @intCast(pos), base);
    }
}

pub fn forward(self: *const AttnTrain, alloc: Allocator, x: []const f32, out: []f32, cache: *Cache, tokens: usize, pos0: u32) !void {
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

pub fn backward(self: *const AttnTrain, alloc: Allocator, dy: []const f32, cache: *Cache, grads: *const Grads, tokens: usize, pos0: u32) !void {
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
fn attnLoss(attn: *const AttnTrain, alloc: Allocator, xx: []const f32, cache: *Cache, tokens: usize, dy: []const f32) !f64 {
    const o = try alloc.alloc(f32, tokens * attn.hidden);
    try forward(attn, alloc, xx, o, cache, tokens, 0);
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
    var cache = try Cache.init(alloc, tokens, &attn);
    const x = [_]f32{ 0.4, -1.1, 0.7, 2.0, -0.3, 0.9, -1.4, 0.2, 1.2, -0.6, 0.3, -1.8 };
    const dy = [_]f32{ 0.6, -0.2, 1.1, 0.4, -0.8, 0.3, 0.9, -1.2, 0.5, -0.9, 1.3, -0.1 };
    var out: [tokens * hidden]f32 = undefined;
    try forward(&attn, alloc, &x, &out, &cache, tokens, 0);

    const grads = Grads{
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
    try backward(&attn, alloc, &dy, &cache, &grads, tokens, 0);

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
        fn run(m: *const AttnTrain, dup_alloc: Allocator, c: *Cache, n_tokens: usize, param: []f32, grad: []const f32, xx: []const f32, dyv: []const f32) !void {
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
    var cache = try Cache.init(alloc, tokens, &attn);
    const x = [_]f32{ 0.4, -1.1, 0.7, 2.0, -0.3, 0.9, -1.4, 0.2, 1.2, -0.6, 0.3, -1.8 };
    const target = [_]f32{ 0.5, -0.4, 0.9, 0.1, -0.6, 0.8, -0.2, 0.3, 0.7, -1.0, 0.2, -0.5 };
    const grads = Grads{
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
        try forward(&attn, alloc, &x, &out, &cache, tokens, 0);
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
        try backward(&attn, alloc, &dy, &cache, &grads, tokens, 0);
        step += 1;
        for (params) |pr| {
            host_ops.wk_host_adamw_f32(pr.p.ptr, pr.g.ptr, pr.m.ptr, pr.v.ptr, @intCast(pr.p.len), 0.05, 0.9, 0.999, 1e-8, 0.0, step);
        }
    }
    try std.testing.expect(last_loss < first_loss * 0.2);
}
