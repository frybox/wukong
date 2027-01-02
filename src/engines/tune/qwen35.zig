//! Qwen3.5 训练引擎（模型相关；对应 engines/infer/qwen35.zig）：
//!   * GGUF 加载：从 Qwen3.5 GGUF 构建训练底座（load）
//!   * 块训练步：SwiGLU MLP（MlpTrain）、全注意力（AttnTrain）、GDN（GdnTrain）
//!   * 整模型 teacher-forcing 前向/反向（Model/Cache/Grads）
//!
//! 后端隔离：本文件不依赖任何具体后端，算子与缓冲分配全部经 `tune/train_ops.zig`
//! 的 `TrainBackend` 接口（CPU/CUDA 各自实现）。
//!
//! 显存策略（面向消费级显存）：
//!   * 层检查点：前向只保存每层输入（残差流）；反向逐层重算整层前向后再反向，
//!     块级缓存（MlpCache/AttnCache/GdnCache）只保留单层工作区，跨层复用。
//!   * 反向重算廉价子激活：SwiGLU 激活由 gate/up 重算；RMSNorm 的 h 由 x 重算。
//!   * 分块交叉熵：不物化 [tokens-1, vocab] 的 logits/dlogits，只用固定小块缓冲。
//!   * 输入梯度按 token 位置保存 `d_input`（[tokens, hidden]），不再分配
//!     [vocab, hidden] 的 embedding 梯度表。

const std = @import("std");
const Allocator = std.mem.Allocator;
const backend = @import("../../backend.zig");
const gguf = @import("../../gguf.zig");
const lora = @import("lora.zig");
const train_ops = @import("../../tune/train_ops.zig");
const B = train_ops.TrainBackend;

/// 交叉熵分块大小（行）。缓冲占用 2 * ce_chunk_rows * vocab * 4 字节。
pub const ce_chunk_rows: usize = 8;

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

/// MLP 块的单层工作区（跨层复用）。
pub const MlpCache = struct {
    x: []f32, // [tokens, hidden] 层输入副本
    h: []f32, // [tokens, hidden] RMSNorm 输出（反向时由 x 重算）
    gate: []f32, // [tokens, ff] SwiGLU 门控原始值
    up: []f32, // [tokens, ff] up 原始值
    act: []f32, // [tokens, ff] swiglu(gate, up)（反向时重算）
    da: []f32, // [tokens, ff]
    dg: []f32, // [tokens, ff]
    du: []f32, // [tokens, ff]
    dh: []f32, // [tokens, hidden]

    pub fn init(b: B, tokens: usize, hidden: usize, ff: usize) !MlpCache {
        return .{
            .x = try b.allocF32(tokens * hidden),
            .h = try b.allocF32(tokens * hidden),
            .gate = try b.allocF32(tokens * ff),
            .up = try b.allocF32(tokens * ff),
            .act = try b.allocF32(tokens * ff),
            .da = try b.allocF32(tokens * ff),
            .dg = try b.allocF32(tokens * ff),
            .du = try b.allocF32(tokens * ff),
            .dh = try b.allocF32(tokens * hidden),
        };
    }
};

pub const MlpGrads = struct {
    dA_gate: []f32,
    dB_gate: []f32,
    dA_up: []f32,
    dB_up: []f32,
    dA_down: []f32,
    dB_down: []f32,
};

pub fn mlpForward(self: *const MlpTrain, b: B, x: []const f32, out: []f32, cache: *MlpCache, tokens: usize) void {
    const hidden = self.hidden;
    const ff = self.ff;
    b.copy(cache.x[0 .. tokens * hidden], x[0 .. tokens * hidden]);
    b.rmsNorm(cache.h[0 .. tokens * hidden], cache.x[0 .. tokens * hidden], self.norm_w, tokens, hidden, self.eps);
    b.linearForward(cache.gate[0 .. tokens * ff], cache.h[0 .. tokens * hidden], self.gate_w, tokens, ff, hidden);
    b.linearForward(cache.up[0 .. tokens * ff], cache.h[0 .. tokens * hidden], self.up_w, tokens, ff, hidden);
    self.lora_gate.forwardAdd(b, cache.gate[0 .. tokens * ff], cache.h[0 .. tokens * hidden], tokens, ff, hidden);
    self.lora_up.forwardAdd(b, cache.up[0 .. tokens * ff], cache.h[0 .. tokens * hidden], tokens, ff, hidden);
    b.copy(cache.act[0 .. tokens * ff], cache.gate[0 .. tokens * ff]);
    b.swiglu(cache.act[0 .. tokens * ff], cache.up[0 .. tokens * ff], tokens * ff);
    b.linearForward(out[0 .. tokens * hidden], cache.act[0 .. tokens * ff], self.down_w, tokens, hidden, ff);
    self.lora_down.forwardAdd(b, out[0 .. tokens * hidden], cache.act[0 .. tokens * ff], tokens, hidden, ff);
}

/// 反向：`dx` 覆写为该块对输入的梯度（不累加）。
pub fn mlpBackward(self: *const MlpTrain, b: B, dy: []const f32, cache: *MlpCache, grads: *const MlpGrads, dx: []f32, tokens: usize) void {
    const hidden = self.hidden;
    const ff = self.ff;
    const nff = tokens * ff;
    const nh = tokens * hidden;
    // 重算 SwiGLU 激活（供 down LoRA 反向取输入）。
    b.copy(cache.act[0..nff], cache.gate[0..nff]);
    b.swiglu(cache.act[0..nff], cache.up[0..nff], nff);
    b.zero(cache.da[0..nff]);
    b.linearBackwardAdd(cache.da[0..nff], dy[0..nh], self.down_w, tokens, hidden, ff);
    self.lora_down.backwardAdd(b, cache.da[0..nff], grads.dA_down, grads.dB_down, cache.act[0..nff], dy[0..nh], tokens, ff, hidden, ff);
    b.swigluBackward(cache.dg[0..nff], cache.du[0..nff], cache.gate[0..nff], cache.up[0..nff], cache.da[0..nff], nff);
    // 重算 h（供 gate/up LoRA 反向取输入）。
    b.rmsNorm(cache.h[0..nh], cache.x[0..nh], self.norm_w, tokens, hidden, self.eps);
    b.zero(cache.dh[0..nh]);
    b.linearBackwardAdd(cache.dh[0..nh], cache.dg[0..nff], self.gate_w, tokens, ff, hidden);
    b.linearBackwardAdd(cache.dh[0..nh], cache.du[0..nff], self.up_w, tokens, ff, hidden);
    self.lora_gate.backwardAdd(b, cache.dh[0..nh], grads.dA_gate, grads.dB_gate, cache.h[0..nh], cache.dg[0..nff], tokens, hidden, ff, hidden);
    self.lora_up.backwardAdd(b, cache.dh[0..nh], grads.dA_up, grads.dB_up, cache.h[0..nh], cache.du[0..nff], tokens, hidden, ff, hidden);
    b.rmsNormBackward(dx[0..nh], cache.x[0..nh], self.norm_w, cache.dh[0..nh], tokens, hidden, self.eps);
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

/// 全注意力块的单层工作区（跨层复用）。
pub const AttnCache = struct {
    x: []f32,
    h: []f32,
    qg: []f32,
    q_raw: []f32, // 逐头 RMSNorm 之前的 q（投影输出拆出的 q 段）
    q: []f32, // 逐头 norm + RoPE 后
    gate: []f32,
    k_raw: []f32,
    k: []f32,
    v: []f32,
    gout: []f32,
    dq: []f32,
    dk: []f32,
    dv: []f32,
    dgate: []f32,
    dqg: []f32,
    dgout: []f32,
    dh: []f32,

    pub fn init(b: B, tokens: usize, self: *const AttnTrain) !AttnCache {
        const qd = self.qDim();
        const kvd = self.kvDim();
        return .{
            .x = try b.allocF32(tokens * self.hidden),
            .h = try b.allocF32(tokens * self.hidden),
            .qg = try b.allocF32(tokens * 2 * qd),
            .q_raw = try b.allocF32(tokens * qd),
            .q = try b.allocF32(tokens * qd),
            .gate = try b.allocF32(tokens * qd),
            .k_raw = try b.allocF32(tokens * kvd),
            .k = try b.allocF32(tokens * kvd),
            .v = try b.allocF32(tokens * kvd),
            .gout = try b.allocF32(tokens * qd),
            .dq = try b.allocF32(tokens * qd),
            .dk = try b.allocF32(tokens * kvd),
            .dv = try b.allocF32(tokens * kvd),
            .dgate = try b.allocF32(tokens * qd),
            .dqg = try b.allocF32(tokens * 2 * qd),
            .dgout = try b.allocF32(tokens * qd),
            .dh = try b.allocF32(tokens * self.hidden),
        };
    }
};

pub const AttnGrads = struct {
    dA_q: []f32,
    dB_q: []f32,
    dA_k: []f32,
    dB_k: []f32,
    dA_v: []f32,
    dB_v: []f32,
    dA_out: []f32,
    dB_out: []f32,
};

pub fn attnForward(self: *const AttnTrain, b: B, x: []const f32, out: []f32, cache: *AttnCache, tokens: usize, pos0: u32) void {
    const hidden = self.hidden;
    const hd = self.hd;
    const qd = self.qDim();
    const kvd = self.kvDim();
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const nh = tokens * hidden;
    b.copy(cache.x[0..nh], x[0..nh]);
    b.rmsNorm(cache.h[0..nh], cache.x[0..nh], self.attn_norm, tokens, hidden, self.eps);
    b.linearForward(cache.qg[0 .. tokens * 2 * qd], cache.h[0..nh], self.q_w, tokens, 2 * qd, hidden);
    self.lora_q.forwardAdd(b, cache.qg[0 .. tokens * 2 * qd], cache.h[0..nh], tokens, 2 * qd, hidden);
    b.deinterleaveQg(cache.q[0 .. tokens * qd], cache.gate[0 .. tokens * qd], cache.qg[0 .. tokens * 2 * qd], tokens, self.heads, hd);
    b.copy(cache.q_raw[0 .. tokens * qd], cache.q[0 .. tokens * qd]);
    b.linearForward(cache.k[0 .. tokens * kvd], cache.h[0..nh], self.k_w, tokens, kvd, hidden);
    self.lora_k.forwardAdd(b, cache.k[0 .. tokens * kvd], cache.h[0..nh], tokens, kvd, hidden);
    b.copy(cache.k_raw[0 .. tokens * kvd], cache.k[0 .. tokens * kvd]);
    b.linearForward(cache.v[0 .. tokens * kvd], cache.h[0..nh], self.v_w, tokens, kvd, hidden);
    self.lora_v.forwardAdd(b, cache.v[0 .. tokens * kvd], cache.h[0..nh], tokens, kvd, hidden);
    b.rmsNorm(cache.q[0 .. tokens * qd], cache.q[0 .. tokens * qd], self.q_norm, tokens * self.heads, hd, self.eps);
    b.rmsNorm(cache.k[0 .. tokens * kvd], cache.k[0 .. tokens * kvd], self.k_norm, tokens * self.kv_heads, hd, self.eps);
    b.ropeNeoxRows(cache.q[0 .. tokens * qd], tokens, self.heads, hd, self.rotary_dim, pos0, self.rope_base);
    b.ropeNeoxRows(cache.k[0 .. tokens * kvd], tokens, self.kv_heads, hd, self.rotary_dim, pos0, self.rope_base);
    b.attnForward(cache.gout[0 .. tokens * qd], cache.q[0 .. tokens * qd], cache.gate[0 .. tokens * qd], cache.k[0 .. tokens * kvd], cache.v[0 .. tokens * kvd], tokens, pos0, tokens, self.heads, self.kv_heads, hd, scale);
    b.linearForward(out[0..nh], cache.gout[0 .. tokens * qd], self.o_w, tokens, hidden, qd);
    self.lora_out.forwardAdd(b, out[0..nh], cache.gout[0 .. tokens * qd], tokens, hidden, qd);
}

pub fn attnBackward(self: *const AttnTrain, b: B, dy: []const f32, cache: *AttnCache, grads: *const AttnGrads, dx: []f32, tokens: usize, pos0: u32) void {
    const hidden = self.hidden;
    const hd = self.hd;
    const qd = self.qDim();
    const kvd = self.kvDim();
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const nh = tokens * hidden;
    b.zero(cache.dgout[0 .. tokens * qd]);
    b.linearBackwardAdd(cache.dgout[0 .. tokens * qd], dy[0..nh], self.o_w, tokens, hidden, qd);
    self.lora_out.backwardAdd(b, cache.dgout[0 .. tokens * qd], grads.dA_out, grads.dB_out, cache.gout[0 .. tokens * qd], dy[0..nh], tokens, qd, hidden, qd);
    b.zero(cache.dq[0 .. tokens * qd]);
    b.zero(cache.dk[0 .. tokens * kvd]);
    b.zero(cache.dv[0 .. tokens * kvd]);
    b.attnBackward(cache.dq[0 .. tokens * qd], cache.dk[0 .. tokens * kvd], cache.dv[0 .. tokens * kvd], cache.dgate[0 .. tokens * qd], cache.q[0 .. tokens * qd], cache.gate[0 .. tokens * qd], cache.k[0 .. tokens * kvd], cache.v[0 .. tokens * kvd], cache.dgout[0 .. tokens * qd], tokens, pos0, tokens, self.heads, self.kv_heads, hd, scale);
    b.ropeNeoxRowsBackward(cache.dq[0 .. tokens * qd], tokens, self.heads, hd, self.rotary_dim, pos0, self.rope_base);
    b.ropeNeoxRowsBackward(cache.dk[0 .. tokens * kvd], tokens, self.kv_heads, hd, self.rotary_dim, pos0, self.rope_base);
    b.rmsNormBackward(cache.dq[0 .. tokens * qd], cache.q_raw[0 .. tokens * qd], self.q_norm, cache.dq[0 .. tokens * qd], tokens * self.heads, hd, self.eps);
    b.rmsNormBackward(cache.dk[0 .. tokens * kvd], cache.k_raw[0 .. tokens * kvd], self.k_norm, cache.dk[0 .. tokens * kvd], tokens * self.kv_heads, hd, self.eps);
    b.interleaveQg(cache.dqg[0 .. tokens * 2 * qd], cache.dq[0 .. tokens * qd], cache.dgate[0 .. tokens * qd], tokens, self.heads, hd);
    b.zero(cache.dh[0..nh]);
    b.linearBackwardAdd(cache.dh[0..nh], cache.dqg[0 .. tokens * 2 * qd], self.q_w, tokens, 2 * qd, hidden);
    self.lora_q.backwardAdd(b, cache.dh[0..nh], grads.dA_q, grads.dB_q, cache.h[0..nh], cache.dqg[0 .. tokens * 2 * qd], tokens, hidden, 2 * qd, hidden);
    b.linearBackwardAdd(cache.dh[0..nh], cache.dk[0 .. tokens * kvd], self.k_w, tokens, kvd, hidden);
    self.lora_k.backwardAdd(b, cache.dh[0..nh], grads.dA_k, grads.dB_k, cache.h[0..nh], cache.dk[0 .. tokens * kvd], tokens, hidden, kvd, hidden);
    b.linearBackwardAdd(cache.dh[0..nh], cache.dv[0 .. tokens * kvd], self.v_w, tokens, kvd, hidden);
    self.lora_v.backwardAdd(b, cache.dh[0..nh], grads.dA_v, grads.dB_v, cache.h[0..nh], cache.dv[0 .. tokens * kvd], tokens, hidden, kvd, hidden);
    b.rmsNormBackward(dx[0..nh], cache.x[0..nh], self.attn_norm, cache.dh[0..nh], tokens, hidden, self.eps);
}

pub const GdnTrain = struct {
    hidden: usize,
    nv: usize,
    nk: usize,
    kd: usize,
    vd: usize,
    eps: f32,
    attn_norm: []f32,
    qkv_w: backend.LinearW,
    gate_w: backend.LinearW,
    alpha_w: backend.LinearW,
    beta_w: backend.LinearW,
    out_w: backend.LinearW,
    conv_w: []f32,
    ssm_a: []f32,
    dt_bias: []f32,
    ssm_norm: []f32,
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

/// GDN 块的单层工作区（跨层复用）。大块暂存（递推状态/反向头 scratch 等）
/// 由后端在算子内部管理，不常驻在缓存里。
pub const GdnCache = struct {
    x: []f32,
    h: []f32,
    qkv_raw: []f32,
    qkv: []f32,
    pre: []f32,
    q_pre: []f32,
    k_pre: []f32,
    z: []f32,
    a_raw: []f32,
    b_raw: []f32,
    beta: []f32,
    gamma: []f32,
    gout: []f32,
    normed: []f32,
    gated: []f32,
    dq: []f32,
    dk: []f32,
    dv: []f32,
    dqkv: []f32,
    dgout: []f32,
    dgated: []f32,
    dnormed: []f32,
    dz: []f32,
    dh: []f32,
    da: []f32,
    db: []f32,
    dbeta: []f32,
    dgamma: []f32,

    pub fn init(b: B, tokens: usize, self: *const GdnTrain) !GdnCache {
        const cd = self.convDim();
        const kqd = self.kqDim();
        const vdim = self.valueDim();
        return .{
            .x = try b.allocF32(tokens * self.hidden),
            .h = try b.allocF32(tokens * self.hidden),
            .qkv_raw = try b.allocF32(tokens * cd),
            .qkv = try b.allocF32(tokens * cd),
            .pre = try b.allocF32(tokens * cd),
            .q_pre = try b.allocF32(tokens * kqd),
            .k_pre = try b.allocF32(tokens * kqd),
            .z = try b.allocF32(tokens * vdim),
            .a_raw = try b.allocF32(tokens * self.nv),
            .b_raw = try b.allocF32(tokens * self.nv),
            .beta = try b.allocF32(tokens * self.nv),
            .gamma = try b.allocF32(tokens * self.nv),
            .gout = try b.allocF32(tokens * vdim),
            .normed = try b.allocF32(tokens * vdim),
            .gated = try b.allocF32(tokens * vdim),
            .dq = try b.allocF32(tokens * kqd),
            .dk = try b.allocF32(tokens * kqd),
            .dv = try b.allocF32(tokens * vdim),
            .dqkv = try b.allocF32(tokens * cd),
            .dgout = try b.allocF32(tokens * vdim),
            .dgated = try b.allocF32(tokens * vdim),
            .dnormed = try b.allocF32(tokens * vdim),
            .dz = try b.allocF32(tokens * vdim),
            .dh = try b.allocF32(tokens * self.hidden),
            .da = try b.allocF32(tokens * self.nv),
            .db = try b.allocF32(tokens * self.nv),
            .dbeta = try b.allocF32(tokens * self.nv),
            .dgamma = try b.allocF32(tokens * self.nv),
        };
    }
};

pub const GdnGrads = struct {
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

pub fn gdnForward(self: *const GdnTrain, b: B, x: []const f32, out: []f32, cache: *GdnCache, tokens: usize) void {
    const hidden = self.hidden;
    const cd = self.convDim();
    const kqd = self.kqDim();
    const vdim = self.valueDim();
    const nh = tokens * hidden;
    const qscale = 1.0 / @sqrt(@as(f32, @floatFromInt(self.kd)));
    b.copy(cache.x[0..nh], x[0..nh]);
    b.rmsNorm(cache.h[0..nh], cache.x[0..nh], self.attn_norm, tokens, hidden, self.eps);
    b.linearForward(cache.qkv_raw[0 .. tokens * cd], cache.h[0..nh], self.qkv_w, tokens, cd, hidden);
    self.lora_qkv.forwardAdd(b, cache.qkv_raw[0 .. tokens * cd], cache.h[0..nh], tokens, cd, hidden);
    b.linearForward(cache.z[0 .. tokens * vdim], cache.h[0..nh], self.gate_w, tokens, vdim, hidden);
    self.lora_gate.forwardAdd(b, cache.z[0 .. tokens * vdim], cache.h[0..nh], tokens, vdim, hidden);
    b.linearForward(cache.a_raw[0 .. tokens * self.nv], cache.h[0..nh], self.alpha_w, tokens, self.nv, hidden);
    self.lora_alpha.forwardAdd(b, cache.a_raw[0 .. tokens * self.nv], cache.h[0..nh], tokens, self.nv, hidden);
    b.linearForward(cache.b_raw[0 .. tokens * self.nv], cache.h[0..nh], self.beta_w, tokens, self.nv, hidden);
    self.lora_beta.forwardAdd(b, cache.b_raw[0 .. tokens * self.nv], cache.h[0..nh], tokens, self.nv, hidden);
    b.gdnGammaBeta(cache.beta[0 .. tokens * self.nv], cache.gamma[0 .. tokens * self.nv], cache.a_raw[0 .. tokens * self.nv], cache.b_raw[0 .. tokens * self.nv], self.ssm_a, self.dt_bias, tokens, self.nv);
    b.gdnConvSilu(cache.qkv[0 .. tokens * cd], cache.pre[0 .. tokens * cd], cache.qkv_raw[0 .. tokens * cd], self.conv_w, tokens, cd);
    b.gdnL2NormQk(cache.qkv[0 .. tokens * cd], cache.q_pre[0 .. tokens * kqd], cache.k_pre[0 .. tokens * kqd], tokens, self.nk, self.kd, cd, qscale);
    b.gdnRecurrence(cache.gout[0 .. tokens * vdim], cache.qkv[0 .. tokens * cd], cache.beta[0 .. tokens * self.nv], cache.gamma[0 .. tokens * self.nv], tokens, self.nk, self.nv, self.kd, self.vd, cd);
    b.rmsNorm(cache.normed[0 .. tokens * vdim], cache.gout[0 .. tokens * vdim], self.ssm_norm, tokens * self.nv, self.vd, self.eps);
    b.mulSilu(cache.gated[0 .. tokens * vdim], cache.normed[0 .. tokens * vdim], cache.z[0 .. tokens * vdim], tokens * vdim);
    b.linearForward(out[0..nh], cache.gated[0 .. tokens * vdim], self.out_w, tokens, hidden, vdim);
    self.lora_out.forwardAdd(b, out[0..nh], cache.gated[0 .. tokens * vdim], tokens, hidden, vdim);
}

pub fn gdnBackward(self: *const GdnTrain, b: B, dy: []const f32, cache: *GdnCache, grads: *const GdnGrads, dx: []f32, tokens: usize) void {
    const hidden = self.hidden;
    const cd = self.convDim();
    const kqd = self.kqDim();
    const vdim = self.valueDim();
    const nh = tokens * hidden;
    const qscale = 1.0 / @sqrt(@as(f32, @floatFromInt(self.kd)));
    b.zero(cache.dgated[0 .. tokens * vdim]);
    b.linearBackwardAdd(cache.dgated[0 .. tokens * vdim], dy[0..nh], self.out_w, tokens, hidden, vdim);
    self.lora_out.backwardAdd(b, cache.dgated[0 .. tokens * vdim], grads.dA_out, grads.dB_out, cache.gated[0 .. tokens * vdim], dy[0..nh], tokens, vdim, hidden, vdim);
    b.mulSiluBackward(cache.dnormed[0 .. tokens * vdim], cache.dz[0 .. tokens * vdim], cache.dgated[0 .. tokens * vdim], cache.normed[0 .. tokens * vdim], cache.z[0 .. tokens * vdim], tokens * vdim);
    b.rmsNormBackward(cache.dgout[0 .. tokens * vdim], cache.gout[0 .. tokens * vdim], self.ssm_norm, cache.dnormed[0 .. tokens * vdim], tokens * self.nv, self.vd, self.eps);
    b.zero(cache.dq[0 .. tokens * kqd]);
    b.zero(cache.dk[0 .. tokens * kqd]);
    b.zero(cache.dv[0 .. tokens * vdim]);
    b.gdnRecurrenceBackward(cache.dq[0 .. tokens * kqd], cache.dk[0 .. tokens * kqd], cache.dv[0 .. tokens * vdim], cache.dbeta[0 .. tokens * self.nv], cache.dgamma[0 .. tokens * self.nv], cache.dgout[0 .. tokens * vdim], cache.qkv[0 .. tokens * cd], cache.beta[0 .. tokens * self.nv], cache.gamma[0 .. tokens * self.nv], tokens, self.nk, self.nv, self.kd, self.vd, cd);
    b.scale(cache.dq[0 .. tokens * kqd], qscale);
    b.l2NormBackward(cache.dq[0 .. tokens * kqd], cache.q_pre[0 .. tokens * kqd], cache.dq[0 .. tokens * kqd], tokens * self.nk, self.kd, 1e-6);
    b.l2NormBackward(cache.dk[0 .. tokens * kqd], cache.k_pre[0 .. tokens * kqd], cache.dk[0 .. tokens * kqd], tokens * self.nk, self.kd, 1e-6);
    b.gdnBuildDqkv(cache.dqkv[0 .. tokens * cd], cache.dq[0 .. tokens * kqd], cache.dk[0 .. tokens * kqd], cache.dv[0 .. tokens * vdim], tokens, kqd, vdim, cd);
    b.gdnGammaBackward(cache.da[0 .. tokens * self.nv], cache.db[0 .. tokens * self.nv], cache.beta[0 .. tokens * self.nv], cache.a_raw[0 .. tokens * self.nv], self.ssm_a, self.dt_bias, cache.dbeta[0 .. tokens * self.nv], cache.dgamma[0 .. tokens * self.nv], tokens, self.nv);
    b.gdnConvSiluBackward(cache.dqkv[0 .. tokens * cd], cache.pre[0 .. tokens * cd], self.conv_w, tokens, cd);
    b.zero(cache.dh[0..nh]);
    b.linearBackwardAdd(cache.dh[0..nh], cache.dqkv[0 .. tokens * cd], self.qkv_w, tokens, cd, hidden);
    self.lora_qkv.backwardAdd(b, cache.dh[0..nh], grads.dA_qkv, grads.dB_qkv, cache.h[0..nh], cache.dqkv[0 .. tokens * cd], tokens, hidden, cd, hidden);
    b.linearBackwardAdd(cache.dh[0..nh], cache.dz[0 .. tokens * vdim], self.gate_w, tokens, vdim, hidden);
    self.lora_gate.backwardAdd(b, cache.dh[0..nh], grads.dA_gate, grads.dB_gate, cache.h[0..nh], cache.dz[0 .. tokens * vdim], tokens, hidden, vdim, hidden);
    b.linearBackwardAdd(cache.dh[0..nh], cache.da[0 .. tokens * self.nv], self.alpha_w, tokens, self.nv, hidden);
    self.lora_alpha.backwardAdd(b, cache.dh[0..nh], grads.dA_alpha, grads.dB_alpha, cache.h[0..nh], cache.da[0 .. tokens * self.nv], tokens, hidden, self.nv, hidden);
    b.linearBackwardAdd(cache.dh[0..nh], cache.db[0 .. tokens * self.nv], self.beta_w, tokens, self.nv, hidden);
    self.lora_beta.backwardAdd(b, cache.dh[0..nh], grads.dA_beta, grads.dB_beta, cache.h[0..nh], cache.db[0 .. tokens * self.nv], tokens, hidden, self.nv, hidden);
    b.rmsNormBackward(dx[0..nh], cache.x[0..nh], self.attn_norm, cache.dh[0..nh], tokens, hidden, self.eps);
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

/// 单层工作区：块级缓存按模型实际出现的层型分配，跨层复用。
pub const LayerWork = struct {
    gdn: ?GdnCache = null,
    attn: ?AttnCache = null,
    mlp: MlpCache,
};

/// 整模型前向/反向的工作区与层检查点。
/// 前向只保存每层输入（`inputs`）与最终隐状态；反向逐层重算整层前向后反向。
pub const Cache = struct {
    tokens: usize,
    chunk: usize,
    inputs: []f32, // [layers][tokens, hidden]
    hidden_final: []f32, // [tokens, hidden]
    h_final: []f32, // [(tokens-1), hidden]
    work: LayerWork,
    x: []f32,
    out: []f32,
    x_mid: []f32,
    dx: []f32,
    d_next: []f32,
    d_mid: []f32,
    dh: []f32, // [(tokens-1), hidden]
    logits_chunk: []f32, // [chunk, vocab]
    dlogits_chunk: []f32, // [chunk, vocab]
    losses: []f32, // [chunk]
    targets: []c_int, // [chunk]

    pub fn init(b: B, tokens: usize, model: *const Model) !Cache {
        const hidden = model.hidden;
        const rows = tokens - 1;
        const chunk = @min(rows, ce_chunk_rows);
        const nh = tokens * hidden;
        var work = LayerWork{ .mlp = try MlpCache.init(b, tokens, hidden, model.layers[0].mlp.ff) };
        var has_gdn = false;
        var has_attn = false;
        for (model.layers) |layer| {
            switch (layer.block) {
                .gdn => |blk| {
                    if (!has_gdn) {
                        work.gdn = try GdnCache.init(b, tokens, blk);
                        has_gdn = true;
                    }
                },
                .attn => |blk| {
                    if (!has_attn) {
                        work.attn = try AttnCache.init(b, tokens, blk);
                        has_attn = true;
                    }
                },
            }
        }
        return .{
            .tokens = tokens,
            .chunk = chunk,
            .inputs = try b.allocF32(model.layers.len * nh),
            .hidden_final = try b.allocF32(nh),
            .h_final = try b.allocF32(rows * hidden),
            .work = work,
            .x = try b.allocF32(nh),
            .out = try b.allocF32(nh),
            .x_mid = try b.allocF32(nh),
            .dx = try b.allocF32(nh),
            .d_next = try b.allocF32(nh),
            .d_mid = try b.allocF32(nh),
            .dh = try b.allocF32(rows * hidden),
            .logits_chunk = try b.allocF32(chunk * model.vocab),
            .dlogits_chunk = try b.allocF32(chunk * model.vocab),
            .losses = try b.allocF32(chunk),
            .targets = blk: {
                const raw = try b.allocF32(chunk); // c_int 与 f32 同为 4 字节
                break :blk @as([*]c_int, @ptrCast(raw.ptr))[0..chunk];
            },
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
    d_input: []f32, // [tokens, hidden]：对 embedding 查表输出的梯度（按位置保存）
    layers: []LayerGrads,
};

fn zeroLayerGrads(b: B, lg: *LayerGrads) void {
    switch (lg.block) {
        .gdn => |*g| {
            b.zero(g.dA_qkv);
            b.zero(g.dB_qkv);
            b.zero(g.dA_gate);
            b.zero(g.dB_gate);
            b.zero(g.dA_alpha);
            b.zero(g.dB_alpha);
            b.zero(g.dA_beta);
            b.zero(g.dB_beta);
            b.zero(g.dA_out);
            b.zero(g.dB_out);
        },
        .attn => |*g| {
            b.zero(g.dA_q);
            b.zero(g.dB_q);
            b.zero(g.dA_k);
            b.zero(g.dB_k);
            b.zero(g.dA_v);
            b.zero(g.dB_v);
            b.zero(g.dA_out);
            b.zero(g.dB_out);
        },
    }
    b.zero(lg.mlp.dA_gate);
    b.zero(lg.mlp.dB_gate);
    b.zero(lg.mlp.dA_up);
    b.zero(lg.mlp.dB_up);
    b.zero(lg.mlp.dA_down);
    b.zero(lg.mlp.dB_down);
}

/// 按模型结构分配梯度缓冲（只含 LoRA 参数梯度与 per-token 输入梯度）。
pub fn buildGrads(b: B, tokens: usize, model: *const Model) !Grads {
    const layers = try b.host_alloc.alloc(LayerGrads, model.layers.len);
    for (model.layers, 0..) |layer, li| {
        const mlp_g = MlpGrads{
            .dA_gate = try b.allocF32(layer.mlp.lora_gate.rank * model.hidden),
            .dB_gate = try b.allocF32(layer.mlp.ff * layer.mlp.lora_gate.rank),
            .dA_up = try b.allocF32(layer.mlp.lora_up.rank * model.hidden),
            .dB_up = try b.allocF32(layer.mlp.ff * layer.mlp.lora_up.rank),
            .dA_down = try b.allocF32(layer.mlp.lora_down.rank * layer.mlp.ff),
            .dB_down = try b.allocF32(model.hidden * layer.mlp.lora_down.rank),
        };
        switch (layer.block) {
            .gdn => |blk| {
                layers[li] = .{
                    .block = .{ .gdn = .{
                        .dA_qkv = try b.allocF32(blk.lora_qkv.rank * model.hidden),
                        .dB_qkv = try b.allocF32(blk.convDim() * blk.lora_qkv.rank),
                        .dA_gate = try b.allocF32(blk.lora_gate.rank * model.hidden),
                        .dB_gate = try b.allocF32(blk.valueDim() * blk.lora_gate.rank),
                        .dA_alpha = try b.allocF32(blk.lora_alpha.rank * model.hidden),
                        .dB_alpha = try b.allocF32(blk.nv * blk.lora_alpha.rank),
                        .dA_beta = try b.allocF32(blk.lora_beta.rank * model.hidden),
                        .dB_beta = try b.allocF32(blk.nv * blk.lora_beta.rank),
                        .dA_out = try b.allocF32(blk.lora_out.rank * blk.valueDim()),
                        .dB_out = try b.allocF32(model.hidden * blk.lora_out.rank),
                    } },
                    .mlp = mlp_g,
                };
            },
            .attn => |blk| {
                layers[li] = .{
                    .block = .{ .attn = .{
                        .dA_q = try b.allocF32(blk.lora_q.rank * model.hidden),
                        .dB_q = try b.allocF32(2 * blk.qDim() * blk.lora_q.rank),
                        .dA_k = try b.allocF32(blk.lora_k.rank * model.hidden),
                        .dB_k = try b.allocF32(blk.kvDim() * blk.lora_k.rank),
                        .dA_v = try b.allocF32(blk.lora_v.rank * model.hidden),
                        .dB_v = try b.allocF32(blk.kvDim() * blk.lora_v.rank),
                        .dA_out = try b.allocF32(blk.lora_out.rank * blk.qDim()),
                        .dB_out = try b.allocF32(model.hidden * blk.lora_out.rank),
                    } },
                    .mlp = mlp_g,
                };
            },
        }
    }
    return .{ .d_input = try b.allocF32(tokens * model.hidden), .layers = layers };
}

/// 前向：返回平均交叉熵 loss（位置 t 预测 ids[t+1]）。分块计算 logits，不物化整段。
pub fn forward(b: B, self: *const Model, ids: []const usize, cache: *Cache, tokens: usize) f64 {
    return forwardImpl(b, self, ids, cache, tokens, null, tokens - 1);
}

/// 带 token 级 mask 的前向（prompt masking / SFT）：mask[t] != 0 的行计入 loss，
/// `denom` 是参与计数的行数（loss = Σ row_losses / denom）。
pub fn forwardMasked(b: B, self: *const Model, ids: []const usize, cache: *Cache, tokens: usize, mask: []const f32, denom: usize) f64 {
    std.debug.assert(mask.len >= tokens - 1 and denom > 0);
    return forwardImpl(b, self, ids, cache, tokens, mask, denom);
}

/// 整模型前向 + 逐层重算反向。前向只留每层输入；反向重算每层（块 + MLP）前向后回传。
pub fn backward(b: B, self: *const Model, ids: []const usize, cache: *Cache, grads: *Grads, tokens: usize) void {
    backwardImpl(b, self, ids, cache, grads, tokens, null, tokens - 1);
}

/// 带 mask 的反向（与 `forwardMasked` 对应）。
pub fn backwardMasked(b: B, self: *const Model, ids: []const usize, cache: *Cache, grads: *Grads, tokens: usize, mask: []const f32, denom: usize) void {
    std.debug.assert(mask.len >= tokens - 1 and denom > 0);
    backwardImpl(b, self, ids, cache, grads, tokens, mask, denom);
}

fn backwardImpl(b: B, self: *const Model, ids: []const usize, cache: *Cache, grads: *Grads, tokens: usize, mask: ?[]const f32, denom: usize) void {
    const hidden = self.hidden;
    const rows = tokens - 1;
    const nh = tokens * hidden;
    // 分块交叉熵反向：逐块重算 logits → dlogits → 累加到 dh。
    b.zero(cache.dh[0 .. rows * hidden]);
    var off: usize = 0;
    while (off < rows) {
        const cr = @min(cache.chunk, rows - off);
        const h_chunk = cache.h_final[off * hidden ..][0 .. cr * hidden];
        const logits = cache.logits_chunk[0 .. cr * self.vocab];
        const dlogits = cache.dlogits_chunk[0 .. cr * self.vocab];
        b.linearForward(logits, h_chunk, self.lm_head, cr, self.vocab, hidden);
        b.setTargets(cache.targets[0..cr], ids, off + 1);
        if (mask) |m| {
            b.ceChunkMasked(dlogits, cache.losses[0..cr], logits, cache.targets[0..cr], m[off..][0..cr], cr, self.vocab);
        } else {
            b.ceChunk(dlogits, cache.losses[0..cr], logits, cache.targets[0..cr], cr, self.vocab);
        }
        b.scale(dlogits, 1.0 / @as(f32, @floatFromInt(denom)));
        b.linearBackwardAdd(cache.dh[off * hidden ..][0 .. cr * hidden], dlogits, self.lm_head, cr, self.vocab, hidden);
        off += cr;
    }
    // 最终 norm 反向（最后一行未参与 lm_head，梯度为 0）。
    b.zero(cache.d_next[0..nh]);
    b.rmsNormBackward(cache.d_next[0 .. rows * hidden], cache.hidden_final[0 .. rows * hidden], self.final_norm, cache.dh[0 .. rows * hidden], rows, hidden, self.eps);

    var li: usize = self.layers.len;
    while (li > 0) {
        li -= 1;
        const layer = self.layers[li];
        const lg = &grads.layers[li];
        zeroLayerGrads(b, lg);
        const x_in = cache.inputs[li * nh ..][0..nh];
        // 重算块前向与 MLP 前向（层检查点）。
        switch (layer.block) {
            .gdn => |blk| gdnForward(blk, b, x_in, cache.out, &cache.work.gdn.?, tokens),
            .attn => |blk| attnForward(blk, b, x_in, cache.out, &cache.work.attn.?, tokens, 0),
        }
        b.copy(cache.x_mid[0..nh], x_in);
        b.add(cache.x_mid[0..nh], cache.out[0..nh]);
        mlpForward(layer.mlp, b, cache.x_mid[0..nh], cache.out, &cache.work.mlp, tokens);
        // MLP 反向 → d_mid = d_next + dx_mlp。
        mlpBackward(layer.mlp, b, cache.d_next[0..nh], &cache.work.mlp, &lg.mlp, cache.dx[0..nh], tokens);
        b.copy(cache.d_mid[0..nh], cache.d_next[0..nh]);
        b.add(cache.d_mid[0..nh], cache.dx[0..nh]);
        // 块反向 → d_next = d_mid + dx_block。
        switch (layer.block) {
            .gdn => |blk| gdnBackward(blk, b, cache.d_mid[0..nh], &cache.work.gdn.?, &lg.block.gdn, cache.dx[0..nh], tokens),
            .attn => |blk| attnBackward(blk, b, cache.d_mid[0..nh], &cache.work.attn.?, &lg.block.attn, cache.dx[0..nh], tokens, 0),
        }
        b.copy(cache.d_next[0..nh], cache.d_mid[0..nh]);
        b.add(cache.d_next[0..nh], cache.dx[0..nh]);
    }
    b.copy(grads.d_input[0..nh], cache.d_next[0..nh]);
}

fn forwardImpl(b: B, self: *const Model, ids: []const usize, cache: *Cache, tokens: usize, mask: ?[]const f32, denom: usize) f64 {
    const hidden = self.hidden;
    const rows = tokens - 1;
    const nh = tokens * hidden;
    b.embedGather(cache.x, self.emb, ids, hidden);
    for (self.layers, 0..) |layer, li| {
        b.copy(cache.inputs[li * nh ..][0..nh], cache.x[0..nh]);
        switch (layer.block) {
            .gdn => |blk| gdnForward(blk, b, cache.x[0..nh], cache.out[0..nh], &cache.work.gdn.?, tokens),
            .attn => |blk| attnForward(blk, b, cache.x[0..nh], cache.out[0..nh], &cache.work.attn.?, tokens, 0),
        }
        b.add(cache.x[0..nh], cache.out[0..nh]);
        mlpForward(layer.mlp, b, cache.x[0..nh], cache.out[0..nh], &cache.work.mlp, tokens);
        b.add(cache.x[0..nh], cache.out[0..nh]);
    }
    b.copy(cache.hidden_final[0..nh], cache.x[0..nh]);
    b.rmsNorm(cache.h_final[0 .. rows * hidden], cache.hidden_final[0 .. rows * hidden], self.final_norm, rows, hidden, self.eps);
    var total: f64 = 0;
    var off: usize = 0;
    while (off < rows) {
        const cr = @min(cache.chunk, rows - off);
        const h_chunk = cache.h_final[off * hidden ..][0 .. cr * hidden];
        const logits = cache.logits_chunk[0 .. cr * self.vocab];
        b.linearForward(logits, h_chunk, self.lm_head, cr, self.vocab, hidden);
        b.setTargets(cache.targets[0..cr], ids, off + 1);
        if (mask) |m| {
            b.ceChunkMasked(cache.dlogits_chunk[0 .. cr * self.vocab], cache.losses[0..cr], logits, cache.targets[0..cr], m[off..][0..cr], cr, self.vocab);
        } else {
            b.ceChunk(cache.dlogits_chunk[0 .. cr * self.vocab], cache.losses[0..cr], logits, cache.targets[0..cr], cr, self.vocab);
        }
        total += b.sum(cache.losses[0..cr]);
        off += cr;
    }
    return total / @as(f64, @floatFromInt(denom));
}

// ---------------------------------------------------------------------------
// GGUF 加载（权重经后端分配并上传；暂存用 page_allocator 即时释放）
// ---------------------------------------------------------------------------

pub const LoadError = error{
    BadMagic,
    UnsupportedVersion,
    MissingMetadata,
    InvalidMetadata,
    MissingTensor,
    InvalidTensorShape,
    UnsupportedTensorType,
    OutOfMemory,
};

pub const Options = struct {
    rank: usize = 8,
    alpha: f32 = 16.0,
    seed: u64 = 0,
};

fn metaUint(file: *const gguf.File, key: []const u8) LoadError!u64 {
    return file.getUint(key) orelse error.MissingMetadata;
}

fn metaFloat(file: *const gguf.File, key: []const u8) LoadError!f64 {
    return file.getFloat(key) orelse error.MissingMetadata;
}

fn tensorData(file: *const gguf.File, name: []const u8) LoadError!*const gguf.Tensor {
    return file.findTensor(name) orelse error.MissingTensor;
}

const page = std.heap.page_allocator;

/// 反量化一个张量为后端 f32 缓冲（暂存在主机 page_allocator，上传后释放）。
fn dequantTensor(b: B, file: *const gguf.File, t: *const gguf.Tensor) LoadError![]f32 {
    const data = file.tensorData(t) catch return error.InvalidTensorShape;
    const n: usize = @intCast(t.nElems());
    const out = page.alloc(f32, n) catch return error.OutOfMemory;
    defer page.free(out);
    if (t.ttype == .f32) {
        const src: []const f32 = @as([*]align(4) const f32, @ptrCast(@alignCast(data.ptr)))[0 .. data.len / 4];
        if (src.len != n) return error.InvalidTensorShape;
        @memcpy(out, src);
    } else if (t.ttype == .f16 or t.ttype == .bf16) {
        const count = data.len / 2;
        if (count != n) return error.InvalidTensorShape;
        for (0..count) |i| {
            const bits = std.mem.readInt(u16, data[i * 2 ..][0..2], .little);
            out[i] = if (t.ttype == .f16)
                @floatCast(@as(f16, @bitCast(bits)))
            else
                @floatCast(@as(f32, @bitCast(@as(u32, bits) << 16)));
        }
    } else {
        const qr = gguf.QuantRow.init(t.*, data);
        const row_buf = page.alloc(f32, qr.cols()) catch return error.OutOfMemory;
        defer page.free(row_buf);
        var offset: usize = 0;
        for (0..qr.rows) |r| {
            b.dequantRow(row_buf, &qr, r);
            @memcpy(out[offset..][0..qr.cols()], row_buf);
            offset += qr.cols();
        }
        if (offset != n) return error.InvalidTensorShape;
    }
    const dst = b.allocF32(n) catch return error.OutOfMemory;
    b.upload(dst, out);
    return dst;
}

fn vec(b: B, file: *const gguf.File, name: []const u8) LoadError![]f32 {
    const t = try tensorData(file, name);
    if (t.dims.len != 1) return error.InvalidTensorShape;
    return dequantTensor(b, file, t);
}

fn linear(b: B, file: *const gguf.File, name: []const u8) LoadError!backend.LinearW {
    const t = try tensorData(file, name);
    if (t.dims.len != 2) return error.InvalidTensorShape;
    const w = try dequantTensor(b, file, t);
    return .{ .f32 = w };
}

fn mkLora(b: B, opts: Options, in_dim: usize, out_dim: usize, seed: u64) LoadError!*lora.Layer {
    const p = b.host_alloc.create(lora.Layer) catch return error.OutOfMemory;
    p.* = lora.Layer.init(b, opts.rank, in_dim, out_dim, opts.alpha, seed) catch return error.OutOfMemory;
    return p;
}

fn isFullAttention(interval: u32, layer: u32) bool {
    return interval > 0 and layer % interval == interval - 1;
}

pub fn load(b: B, data: []const u8, opts: Options) !Model {
    var file = try gguf.parse(b.host_alloc, data);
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
    const emb = try dequantTensor(b, &file, emb_t);
    const final_norm = try vec(b, &file, "output_norm.weight");
    const lm_head: backend.LinearW = blk: {
        if (file.findTensor("output.weight")) |_| {
            break :blk try linear(b, &file, "output.weight");
        }
        const copy = b.allocF32(emb.len) catch return error.OutOfMemory;
        b.copy(copy, emb);
        break :blk .{ .f32 = copy };
    };

    const layers = try b.host_alloc.alloc(Layer, n_layers);
    for (0..n_layers) |li| {
        const li32: u32 = @intCast(li);
        const seed = opts.seed +% (li * 7919);
        const mlp = try b.host_alloc.create(MlpTrain);
        mlp.* = .{
            .hidden = hidden,
            .ff = ff,
            .eps = eps,
            .norm_w = try vec(b, &file, blk: {
                var buf: [64]u8 = undefined;
                break :blk try std.fmt.bufPrint(&buf, "blk.{d}.post_attention_norm.weight", .{li});
            }),
            .gate_w = try linear(b, &file, blk: {
                var buf: [64]u8 = undefined;
                break :blk try std.fmt.bufPrint(&buf, "blk.{d}.ffn_gate.weight", .{li});
            }),
            .up_w = try linear(b, &file, blk: {
                var buf: [64]u8 = undefined;
                break :blk try std.fmt.bufPrint(&buf, "blk.{d}.ffn_up.weight", .{li});
            }),
            .down_w = try linear(b, &file, blk: {
                var buf: [64]u8 = undefined;
                break :blk try std.fmt.bufPrint(&buf, "blk.{d}.ffn_down.weight", .{li});
            }),
            .lora_gate = try mkLora(b, opts, hidden, ff, seed),
            .lora_up = try mkLora(b, opts, hidden, ff, seed + 1),
            .lora_down = try mkLora(b, opts, ff, hidden, seed + 2),
        };
        if (isFullAttention(interval, li32)) {
            const a = try b.host_alloc.create(AttnTrain);
            a.* = .{
                .hidden = hidden,
                .heads = n_heads,
                .kv_heads = n_kv_heads,
                .hd = head_dim,
                .rotary_dim = rotary_dim,
                .eps = eps,
                .rope_base = rope_base,
                .attn_norm = try vec(b, &file, blk: {
                    var buf: [64]u8 = undefined;
                    break :blk try std.fmt.bufPrint(&buf, "blk.{d}.attn_norm.weight", .{li});
                }),
                .q_w = try linear(b, &file, blk: {
                    var buf: [64]u8 = undefined;
                    break :blk try std.fmt.bufPrint(&buf, "blk.{d}.attn_q.weight", .{li});
                }),
                .k_w = try linear(b, &file, blk: {
                    var buf: [64]u8 = undefined;
                    break :blk try std.fmt.bufPrint(&buf, "blk.{d}.attn_k.weight", .{li});
                }),
                .v_w = try linear(b, &file, blk: {
                    var buf: [64]u8 = undefined;
                    break :blk try std.fmt.bufPrint(&buf, "blk.{d}.attn_v.weight", .{li});
                }),
                .o_w = try linear(b, &file, blk: {
                    var buf: [64]u8 = undefined;
                    break :blk try std.fmt.bufPrint(&buf, "blk.{d}.attn_output.weight", .{li});
                }),
                .q_norm = try vec(b, &file, blk: {
                    var buf: [64]u8 = undefined;
                    break :blk try std.fmt.bufPrint(&buf, "blk.{d}.attn_q_norm.weight", .{li});
                }),
                .k_norm = try vec(b, &file, blk: {
                    var buf: [64]u8 = undefined;
                    break :blk try std.fmt.bufPrint(&buf, "blk.{d}.attn_k_norm.weight", .{li});
                }),
                .lora_q = try mkLora(b, opts, hidden, 2 * n_heads * head_dim, seed + 3),
                .lora_k = try mkLora(b, opts, hidden, n_kv_heads * head_dim, seed + 4),
                .lora_v = try mkLora(b, opts, hidden, n_kv_heads * head_dim, seed + 5),
                .lora_out = try mkLora(b, opts, n_heads * head_dim, hidden, seed + 6),
            };
            layers[li] = .{ .block = .{ .attn = a }, .mlp = mlp };
        } else {
            const g = try b.host_alloc.create(GdnTrain);
            const conv_t = try tensorData(&file, blk: {
                var buf: [64]u8 = undefined;
                break :blk try std.fmt.bufPrint(&buf, "blk.{d}.ssm_conv1d.weight", .{li});
            });
            if (conv_t.dims.len != 2) return error.InvalidTensorShape;
            const conv_raw = try dequantTensor(b, &file, conv_t);
            if (conv_raw.len != 4 * conv_dim) return error.InvalidTensorShape;
            const conv_host = page.alloc(f32, 4 * conv_dim) catch return error.OutOfMemory;
            defer page.free(conv_host);
            const conv_stage = page.alloc(f32, 4 * conv_dim) catch return error.OutOfMemory;
            defer page.free(conv_stage);
            b.download(conv_stage, conv_raw);
            for (0..4) |k| {
                for (0..conv_dim) |c| conv_host[c * 4 + k] = conv_stage[k * conv_dim + c];
            }
            const conv_w = b.allocF32(4 * conv_dim) catch return error.OutOfMemory;
            b.upload(conv_w, conv_host);
            const a_log = try vec(b, &file, blk: {
                var buf: [64]u8 = undefined;
                break :blk try std.fmt.bufPrint(&buf, "blk.{d}.ssm_a", .{li});
            });
            if (a_log.len != nv) return error.InvalidTensorShape;
            const a_host = page.alloc(f32, nv) catch return error.OutOfMemory;
            defer page.free(a_host);
            b.download(a_host, a_log);
            for (a_host) |*v| v.* = -@exp(v.*);
            const ssm_a = b.allocF32(nv) catch return error.OutOfMemory;
            b.upload(ssm_a, a_host);
            g.* = .{
                .hidden = hidden,
                .nv = nv,
                .nk = nk,
                .kd = kd,
                .vd = kd,
                .eps = eps,
                .attn_norm = try vec(b, &file, blk: {
                    var buf: [64]u8 = undefined;
                    break :blk try std.fmt.bufPrint(&buf, "blk.{d}.attn_norm.weight", .{li});
                }),
                .qkv_w = try linear(b, &file, blk: {
                    var buf: [64]u8 = undefined;
                    break :blk try std.fmt.bufPrint(&buf, "blk.{d}.attn_qkv.weight", .{li});
                }),
                .gate_w = try linear(b, &file, blk: {
                    var buf: [64]u8 = undefined;
                    break :blk try std.fmt.bufPrint(&buf, "blk.{d}.attn_gate.weight", .{li});
                }),
                .alpha_w = try linear(b, &file, blk: {
                    var buf: [64]u8 = undefined;
                    break :blk try std.fmt.bufPrint(&buf, "blk.{d}.ssm_alpha.weight", .{li});
                }),
                .beta_w = try linear(b, &file, blk: {
                    var buf: [64]u8 = undefined;
                    break :blk try std.fmt.bufPrint(&buf, "blk.{d}.ssm_beta.weight", .{li});
                }),
                .out_w = try linear(b, &file, blk: {
                    var buf: [64]u8 = undefined;
                    break :blk try std.fmt.bufPrint(&buf, "blk.{d}.ssm_out.weight", .{li});
                }),
                .conv_w = conv_w,
                .ssm_a = ssm_a,
                .dt_bias = try vec(b, &file, blk: {
                    var buf: [64]u8 = undefined;
                    break :blk try std.fmt.bufPrint(&buf, "blk.{d}.ssm_dt.bias", .{li});
                }),
                .ssm_norm = try vec(b, &file, blk: {
                    var buf: [64]u8 = undefined;
                    break :blk try std.fmt.bufPrint(&buf, "blk.{d}.ssm_norm.weight", .{li});
                }),
                .lora_qkv = try mkLora(b, opts, hidden, conv_dim, seed + 3),
                .lora_gate = try mkLora(b, opts, hidden, value_dim, seed + 4),
                .lora_alpha = try mkLora(b, opts, hidden, nv, seed + 5),
                .lora_beta = try mkLora(b, opts, hidden, nv, seed + 6),
                .lora_out = try mkLora(b, opts, value_dim, hidden, seed + 7),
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
