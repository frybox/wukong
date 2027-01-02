//! 训练后端接口（模型无关、后端无关）：训练引擎（`engines/tune/<model>.zig`）
//! 只通过这里调用算子与分配缓冲区，不直接依赖任何具体后端（cpu/cuda）。
//!
//! 内存约定（与推理 `src/backend.zig` 的 `Buf` 一致）：所有 `[]f32` 的底层
//! 指针由后端分配（`TrainBackend.allocF32`），CPU 后端指向主机内存、设备后端
//! 指向设备内存；引擎只把切片原样交给接口，不解引用。主机侧临时缓冲/暂存
//! 用 `TrainBackend.host_alloc`。

const std = @import("std");
const backend = @import("../backend.zig");
const gguf = @import("../gguf.zig");

pub const TrainOps = struct {
    // 内存
    allocF32: *const fn (ctx: *anyopaque, n: usize) anyerror![]f32,
    freeF32: *const fn (ctx: *anyopaque, buf: []f32) void,
    upload: *const fn (ctx: *anyopaque, dst: []f32, src: []const f32) void,
    download: *const fn (ctx: *anyopaque, dst: []f32, src: []const f32) void,
    // 基础张量操作
    zero: *const fn (ctx: *anyopaque, x: []f32) void,
    copy: *const fn (ctx: *anyopaque, dst: []f32, src: []const f32) void,
    add: *const fn (ctx: *anyopaque, dst: []f32, src: []const f32) void,
    scale: *const fn (ctx: *anyopaque, x: []f32, s: f32) void,
    sum: *const fn (ctx: *anyopaque, x: []const f32) f64,
    embedGather: *const fn (ctx: *anyopaque, out: []f32, emb: []const f32, ids: []const usize, hidden: usize) void,
    setTargets: *const fn (ctx: *anyopaque, targets: []c_int, ids: []const usize, offset: usize) void,
    dequantRow: *const fn (ctx: *anyopaque, dst: []f32, row: *const gguf.QuantRow, row_index: usize) void,
    // 线性层（基座冻结权重，f32 或量化）与 LoRA 旁路
    linearForward: *const fn (ctx: *anyopaque, out: []f32, x: []const f32, w: backend.LinearW, tokens: usize, rows: usize, cols: usize) void,
    linearBackwardAdd: *const fn (ctx: *anyopaque, dx: []f32, dy: []const f32, w: backend.LinearW, tokens: usize, rows: usize, cols: usize) void,
    loraForwardAdd: *const fn (ctx: *anyopaque, out: []f32, x: []const f32, a: []const f32, b: []const f32, tokens: usize, in_dim: usize, out_dim: usize, rank: usize, scale: f32) void,
    loraBackwardAdd: *const fn (ctx: *anyopaque, dx: []f32, dA: []f32, dB: []f32, x: []const f32, dy: []const f32, a: []const f32, b: []const f32, tokens: usize, in_dim: usize, out_dim: usize, rank: usize, scale: f32) void,
    // 优化器与损失
    adamw: *const fn (ctx: *anyopaque, w: []f32, g: []const f32, m: []f32, v: []f32, lr: f32, beta1: f32, beta2: f32, eps: f32, wd: f32, step: i32) void,
    ceChunk: *const fn (ctx: *anyopaque, dlogits: []f32, losses: []f32, logits: []const f32, targets: []const c_int, rows: usize, vocab: usize) void,
    ceChunkMasked: *const fn (ctx: *anyopaque, dlogits: []f32, losses: []f32, logits: []const f32, targets: []const c_int, mask: []const f32, rows: usize, vocab: usize) void,
    // 归一化 / 激活 / 旋转
    rmsNorm: *const fn (ctx: *anyopaque, dst: []f32, src: []const f32, w: []const f32, rows: usize, n: usize, eps: f32) void,
    rmsNormBackward: *const fn (ctx: *anyopaque, dx: []f32, x: []const f32, w: []const f32, dy: []const f32, rows: usize, n: usize, eps: f32) void,
    l2NormBackward: *const fn (ctx: *anyopaque, dx: []f32, x: []const f32, dy: []const f32, rows: usize, n: usize, eps: f32) void,
    swiglu: *const fn (ctx: *anyopaque, gate: []f32, up: []const f32, n: usize) void,
    swigluBackward: *const fn (ctx: *anyopaque, dgate: []f32, dup: []f32, gate: []const f32, up: []const f32, dy: []const f32, n: usize) void,
    mulSilu: *const fn (ctx: *anyopaque, out: []f32, x: []const f32, gate: []const f32, n: usize) void,
    mulSiluBackward: *const fn (ctx: *anyopaque, dx: []f32, dgate: []f32, dy: []const f32, x: []const f32, gate: []const f32, n: usize) void,
    ropeNeoxRows: *const fn (ctx: *anyopaque, x: []f32, rows: usize, heads: usize, hd: usize, rotary_dim: usize, pos0: usize, base: f32) void,
    ropeNeoxRowsBackward: *const fn (ctx: *anyopaque, x: []f32, rows: usize, heads: usize, hd: usize, rotary_dim: usize, pos0: usize, base: f32) void,
    deinterleaveQg: *const fn (ctx: *anyopaque, q: []f32, gate: []f32, qg: []const f32, tokens: usize, heads: usize, hd: usize) void,
    interleaveQg: *const fn (ctx: *anyopaque, qg: []f32, q: []const f32, gate: []const f32, tokens: usize, heads: usize, hd: usize) void,
    // 因果 GQA 门控注意力
    attnForward: *const fn (ctx: *anyopaque, gout: []f32, q: []const f32, gate: []const f32, k: []const f32, v: []const f32, rows: usize, pos0: usize, total_keys: usize, heads: usize, kv_heads: usize, hd: usize, scale: f32) void,
    attnBackward: *const fn (ctx: *anyopaque, dq: []f32, dk: []f32, dv: []f32, dgate: []f32, q: []const f32, gate: []const f32, k: []const f32, v: []const f32, dy: []const f32, rows: usize, pos0: usize, total_keys: usize, heads: usize, kv_heads: usize, hd: usize, scale: f32) void,
    // GDN（因果 conv1d + SiLU、L2Norm、delta-rule 递推、beta/gamma）
    gdnGammaBeta: *const fn (ctx: *anyopaque, beta: []f32, gamma: []f32, a_raw: []const f32, b_raw: []const f32, ssm_a: []const f32, dt_bias: []const f32, tokens: usize, nv: usize) void,
    gdnConvSilu: *const fn (ctx: *anyopaque, qkv: []f32, pre: []f32, qkv_raw: []const f32, conv_w: []const f32, tokens: usize, cd: usize) void,
    gdnL2NormQk: *const fn (ctx: *anyopaque, qkv: []f32, q_pre: []f32, k_pre: []f32, tokens: usize, nk: usize, kd: usize, cd: usize, qscale: f32) void,
    gdnRecurrence: *const fn (ctx: *anyopaque, gout: []f32, qkv: []const f32, beta: []const f32, gamma: []const f32, tokens: usize, nk: usize, nv: usize, kd: usize, vd: usize, cd: usize) void,
    gdnRecurrenceBackward: *const fn (ctx: *anyopaque, dq: []f32, dk: []f32, dv: []f32, dbeta: []f32, dgamma: []f32, dgout: []const f32, qkv: []const f32, beta: []const f32, gamma: []const f32, tokens: usize, nk: usize, nv: usize, kd: usize, vd: usize, cd: usize) void,
    gdnGammaBackward: *const fn (ctx: *anyopaque, da: []f32, db: []f32, beta: []const f32, a_raw: []const f32, ssm_a: []const f32, dt_bias: []const f32, dbeta: []const f32, dgamma: []const f32, tokens: usize, nv: usize) void,
    gdnConvSiluBackward: *const fn (ctx: *anyopaque, dqkv: []f32, pre: []const f32, conv_w: []const f32, tokens: usize, cd: usize) void,
    gdnBuildDqkv: *const fn (ctx: *anyopaque, dqkv: []f32, dq: []const f32, dk: []const f32, dv: []const f32, tokens: usize, kqd: usize, vdim: usize, cd: usize) void,
};

/// 后端句柄：算子表 + 后端状态 + 宿主分配器（引擎用 host_alloc 做暂存/读取结果）。
pub const TrainBackend = struct {
    ops: *const TrainOps,
    state: *anyopaque,
    host_alloc: std.mem.Allocator,

    pub fn allocF32(self: TrainBackend, n: usize) ![]f32 {
        return self.ops.allocF32(self.state, n);
    }
    pub fn allocZeroF32(self: TrainBackend, n: usize) ![]f32 {
        const buf = try self.allocF32(n);
        self.ops.zero(self.state, buf);
        return buf;
    }
    pub fn freeF32(self: TrainBackend, buf: []f32) void {
        self.ops.freeF32(self.state, buf);
    }
    pub fn upload(self: TrainBackend, dst: []f32, src: []const f32) void {
        self.ops.upload(self.state, dst, src);
    }
    pub fn download(self: TrainBackend, dst: []f32, src: []const f32) void {
        self.ops.download(self.state, dst, src);
    }
    pub fn zero(self: TrainBackend, x: []f32) void {
        self.ops.zero(self.state, x);
    }
    pub fn copy(self: TrainBackend, dst: []f32, src: []const f32) void {
        self.ops.copy(self.state, dst, src);
    }
    pub fn add(self: TrainBackend, dst: []f32, src: []const f32) void {
        self.ops.add(self.state, dst, src);
    }
    pub fn scale(self: TrainBackend, x: []f32, s: f32) void {
        self.ops.scale(self.state, x, s);
    }
    pub fn sum(self: TrainBackend, x: []const f32) f64 {
        return self.ops.sum(self.state, x);
    }
    pub fn embedGather(self: TrainBackend, out: []f32, emb: []const f32, ids: []const usize, hidden: usize) void {
        self.ops.embedGather(self.state, out, emb, ids, hidden);
    }
    pub fn setTargets(self: TrainBackend, targets: []c_int, ids: []const usize, offset: usize) void {
        self.ops.setTargets(self.state, targets, ids, offset);
    }
    pub fn dequantRow(self: TrainBackend, dst: []f32, row: *const gguf.QuantRow, row_index: usize) void {
        self.ops.dequantRow(self.state, dst, row, row_index);
    }
    pub fn linearForward(self: TrainBackend, out: []f32, x: []const f32, w: backend.LinearW, tokens: usize, rows: usize, cols: usize) void {
        self.ops.linearForward(self.state, out, x, w, tokens, rows, cols);
    }
    pub fn linearBackwardAdd(self: TrainBackend, dx: []f32, dy: []const f32, w: backend.LinearW, tokens: usize, rows: usize, cols: usize) void {
        self.ops.linearBackwardAdd(self.state, dx, dy, w, tokens, rows, cols);
    }
    pub fn loraForwardAdd(self: TrainBackend, out: []f32, x: []const f32, a: []const f32, b: []const f32, tokens: usize, in_dim: usize, out_dim: usize, rank: usize, scale_factor: f32) void {
        self.ops.loraForwardAdd(self.state, out, x, a, b, tokens, in_dim, out_dim, rank, scale_factor);
    }
    pub fn loraBackwardAdd(self: TrainBackend, dx: []f32, dA: []f32, dB: []f32, x: []const f32, dy: []const f32, a: []const f32, b: []const f32, tokens: usize, in_dim: usize, out_dim: usize, rank: usize, scale_factor: f32) void {
        self.ops.loraBackwardAdd(self.state, dx, dA, dB, x, dy, a, b, tokens, in_dim, out_dim, rank, scale_factor);
    }
    pub fn adamw(self: TrainBackend, w: []f32, g: []const f32, m: []f32, v: []f32, lr: f32, beta1: f32, beta2: f32, eps: f32, wd: f32, step: i32) void {
        self.ops.adamw(self.state, w, g, m, v, lr, beta1, beta2, eps, wd, step);
    }
    pub fn ceChunk(self: TrainBackend, dlogits: []f32, losses: []f32, logits: []const f32, targets: []const c_int, rows: usize, vocab: usize) void {
        self.ops.ceChunk(self.state, dlogits, losses, logits, targets, rows, vocab);
    }
    pub fn ceChunkMasked(self: TrainBackend, dlogits: []f32, losses: []f32, logits: []const f32, targets: []const c_int, mask: []const f32, rows: usize, vocab: usize) void {
        self.ops.ceChunkMasked(self.state, dlogits, losses, logits, targets, mask, rows, vocab);
    }
    pub fn rmsNorm(self: TrainBackend, dst: []f32, src: []const f32, w: []const f32, rows: usize, n: usize, eps: f32) void {
        self.ops.rmsNorm(self.state, dst, src, w, rows, n, eps);
    }
    pub fn rmsNormBackward(self: TrainBackend, dx: []f32, x: []const f32, w: []const f32, dy: []const f32, rows: usize, n: usize, eps: f32) void {
        self.ops.rmsNormBackward(self.state, dx, x, w, dy, rows, n, eps);
    }
    pub fn l2NormBackward(self: TrainBackend, dx: []f32, x: []const f32, dy: []const f32, rows: usize, n: usize, eps: f32) void {
        self.ops.l2NormBackward(self.state, dx, x, dy, rows, n, eps);
    }
    pub fn swiglu(self: TrainBackend, gate: []f32, up: []const f32, n: usize) void {
        self.ops.swiglu(self.state, gate, up, n);
    }
    pub fn swigluBackward(self: TrainBackend, dgate: []f32, dup: []f32, gate: []const f32, up: []const f32, dy: []const f32, n: usize) void {
        self.ops.swigluBackward(self.state, dgate, dup, gate, up, dy, n);
    }
    pub fn mulSilu(self: TrainBackend, out: []f32, x: []const f32, gate: []const f32, n: usize) void {
        self.ops.mulSilu(self.state, out, x, gate, n);
    }
    pub fn mulSiluBackward(self: TrainBackend, dx: []f32, dgate: []f32, dy: []const f32, x: []const f32, gate: []const f32, n: usize) void {
        self.ops.mulSiluBackward(self.state, dx, dgate, dy, x, gate, n);
    }
    pub fn ropeNeoxRows(self: TrainBackend, x: []f32, rows: usize, heads: usize, hd: usize, rotary_dim: usize, pos0: usize, base: f32) void {
        self.ops.ropeNeoxRows(self.state, x, rows, heads, hd, rotary_dim, pos0, base);
    }
    pub fn ropeNeoxRowsBackward(self: TrainBackend, x: []f32, rows: usize, heads: usize, hd: usize, rotary_dim: usize, pos0: usize, base: f32) void {
        self.ops.ropeNeoxRowsBackward(self.state, x, rows, heads, hd, rotary_dim, pos0, base);
    }
    pub fn deinterleaveQg(self: TrainBackend, q: []f32, gate: []f32, qg: []const f32, tokens: usize, heads: usize, hd: usize) void {
        self.ops.deinterleaveQg(self.state, q, gate, qg, tokens, heads, hd);
    }
    pub fn interleaveQg(self: TrainBackend, qg: []f32, q: []const f32, gate: []const f32, tokens: usize, heads: usize, hd: usize) void {
        self.ops.interleaveQg(self.state, qg, q, gate, tokens, heads, hd);
    }
    pub fn attnForward(self: TrainBackend, gout: []f32, q: []const f32, gate: []const f32, k: []const f32, v: []const f32, rows: usize, pos0: usize, total_keys: usize, heads: usize, kv_heads: usize, hd: usize, scale_factor: f32) void {
        self.ops.attnForward(self.state, gout, q, gate, k, v, rows, pos0, total_keys, heads, kv_heads, hd, scale_factor);
    }
    pub fn attnBackward(self: TrainBackend, dq: []f32, dk: []f32, dv: []f32, dgate: []f32, q: []const f32, gate: []const f32, k: []const f32, v: []const f32, dy: []const f32, rows: usize, pos0: usize, total_keys: usize, heads: usize, kv_heads: usize, hd: usize, scale_factor: f32) void {
        self.ops.attnBackward(self.state, dq, dk, dv, dgate, q, gate, k, v, dy, rows, pos0, total_keys, heads, kv_heads, hd, scale_factor);
    }
    pub fn gdnGammaBeta(self: TrainBackend, beta: []f32, gamma: []f32, a_raw: []const f32, b_raw: []const f32, ssm_a: []const f32, dt_bias: []const f32, tokens: usize, nv: usize) void {
        self.ops.gdnGammaBeta(self.state, beta, gamma, a_raw, b_raw, ssm_a, dt_bias, tokens, nv);
    }
    pub fn gdnConvSilu(self: TrainBackend, qkv: []f32, pre: []f32, qkv_raw: []const f32, conv_w: []const f32, tokens: usize, cd: usize) void {
        self.ops.gdnConvSilu(self.state, qkv, pre, qkv_raw, conv_w, tokens, cd);
    }
    pub fn gdnL2NormQk(self: TrainBackend, qkv: []f32, q_pre: []f32, k_pre: []f32, tokens: usize, nk: usize, kd: usize, cd: usize, qscale: f32) void {
        self.ops.gdnL2NormQk(self.state, qkv, q_pre, k_pre, tokens, nk, kd, cd, qscale);
    }
    pub fn gdnRecurrence(self: TrainBackend, gout: []f32, qkv: []const f32, beta: []const f32, gamma: []const f32, tokens: usize, nk: usize, nv: usize, kd: usize, vd: usize, cd: usize) void {
        self.ops.gdnRecurrence(self.state, gout, qkv, beta, gamma, tokens, nk, nv, kd, vd, cd);
    }
    pub fn gdnRecurrenceBackward(self: TrainBackend, dq: []f32, dk: []f32, dv: []f32, dbeta: []f32, dgamma: []f32, dgout: []const f32, qkv: []const f32, beta: []const f32, gamma: []const f32, tokens: usize, nk: usize, nv: usize, kd: usize, vd: usize, cd: usize) void {
        self.ops.gdnRecurrenceBackward(self.state, dq, dk, dv, dbeta, dgamma, dgout, qkv, beta, gamma, tokens, nk, nv, kd, vd, cd);
    }
    pub fn gdnGammaBackward(self: TrainBackend, da: []f32, db: []f32, beta: []const f32, a_raw: []const f32, ssm_a: []const f32, dt_bias: []const f32, dbeta: []const f32, dgamma: []const f32, tokens: usize, nv: usize) void {
        self.ops.gdnGammaBackward(self.state, da, db, beta, a_raw, ssm_a, dt_bias, dbeta, dgamma, tokens, nv);
    }
    pub fn gdnConvSiluBackward(self: TrainBackend, dqkv: []f32, pre: []const f32, conv_w: []const f32, tokens: usize, cd: usize) void {
        self.ops.gdnConvSiluBackward(self.state, dqkv, pre, conv_w, tokens, cd);
    }
    pub fn gdnBuildDqkv(self: TrainBackend, dqkv: []f32, dq: []const f32, dk: []const f32, dv: []const f32, tokens: usize, kqd: usize, vdim: usize, cd: usize) void {
        self.ops.gdnBuildDqkv(self.state, dqkv, dq, dk, dv, tokens, kqd, vdim, cd);
    }
};
