//! GDN 层的训练前向/反向（CPU 参考实现），对齐 `forwardGdn`：
//!   h = RMSNorm(x)
//!   qkv = QKV(h) + LoRA（[Q|K|V] 连续排布），z = Gate(h) + LoRA
//!   a/b = Alpha/Beta(h) + LoRA，beta = sigmoid(b)，gamma = exp(ssm_a·softplus(a + dt_bias))
//!   qkv 过因果 conv1d（K=4）后接 SiLU；q/k 逐行 L2Norm，q 再乘 1/sqrt(kd)
//!   逐 v 头状态递推：S ← gamma·S + k·(beta·(v − Sᵀk))ᵀ，出 Sᵀq
//!   gated RMSNorm：逐头 RMSNorm 后乘 silu(z)，再过输出投影 + LoRA
//! 前向保存反向所需的激活（含 conv 的 pre-SiLU 值与归一化前 q/k），反向按
//! 输出投影 → 门控 norm → 状态递推 → L2Norm → conv → 投影 → 输入 norm 回传。
//! 基座权重冻结，只训练 qkv/gate/alpha/beta/out 五个 LoRA；初始状态 S0 = 0。

const std = @import("std");
const Allocator = std.mem.Allocator;
const backend = @import("../../../backend.zig");
const backend_cpu = @import("../../../backends/cpu/backend.zig");
const elementwise = @import("../../../backends/cpu/elementwise.zig");
const host_ops = @import("../../../backends/cpu/host_ops.zig");
const lora = @import("../lora.zig");
const transpose = @import("../../../backends/cpu/train_matmul.zig");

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
pub const Cache = struct {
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

    pub fn init(alloc: Allocator, tokens: usize, self: *const GdnTrain) !Cache {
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

pub const Grads = struct {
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

fn siluPrime(x: f32) f32 {
    const s = 1.0 / (1.0 + @exp(-x));
    return s * (1.0 + x * (1.0 - s));
}

pub fn forward(self: *const GdnTrain, alloc: Allocator, x: []const f32, out: []f32, cache: *Cache, tokens: usize) !void {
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

pub fn backward(self: *const GdnTrain, alloc: Allocator, dy: []const f32, cache: *Cache, grads: *const Grads, tokens: usize) !void {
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
fn gdnLoss(gdn: *const GdnTrain, alloc: Allocator, xx: []const f32, cache: *Cache, tokens: usize, dy: []const f32) !f64 {
    const o = try alloc.alloc(f32, tokens * gdn.hidden);
    try forward(gdn, alloc, xx, o, cache, tokens);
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
    var cache = try Cache.init(alloc, tokens, &gdn);
    const x = [_]f32{ 0.4, -1.1, 0.7, 2.0, -0.3, 0.9, -1.4, 0.2, 1.2, -0.6, 0.3, -1.8 };
    const dy = [_]f32{ 0.6, -0.2, 1.1, 0.4, -0.8, 0.3, 0.9, -1.2, 0.5, -0.9, 1.3, -0.1 };
    var out: [tokens * hidden]f32 = undefined;
    try forward(&gdn, alloc, &x, &out, &cache, tokens);

    const grads = Grads{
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
    try backward(&gdn, alloc, &dy, &cache, &grads, tokens);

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
        fn run(m: *const GdnTrain, dup_alloc: Allocator, c: *Cache, n_tokens: usize, param: []f32, grad: []const f32, xx: []const f32, dyv: []const f32) !void {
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
    var cache = try Cache.init(alloc, tokens, &gdn);
    const x = [_]f32{ 0.4, -1.1, 0.7, 2.0, -0.3, 0.9, -1.4, 0.2, 1.2, -0.6, 0.3, -1.8 };
    const target = [_]f32{ 0.5, -0.4, 0.9, 0.1, -0.6, 0.8, -0.2, 0.3, 0.7, -1.0, 0.2, -0.5 };
    const grads = Grads{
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
        try forward(&gdn, alloc, &x, &out, &cache, tokens);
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
        try backward(&gdn, alloc, &dy, &cache, &grads, tokens);
        step += 1;
        for (params) |pr| {
            host_ops.wk_host_adamw_f32(pr.p.ptr, pr.g.ptr, pr.m.ptr, pr.v.ptr, @intCast(pr.p.len), 0.05, 0.9, 0.999, 1e-8, 0.0, step);
        }
    }
    try std.testing.expect(last_loss < first_loss * 0.2);
}
