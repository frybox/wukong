//! 整模型的 teacher-forcing 训练前向/反向（CPU 参考实现）：
//!   x = embedding(ids)
//!   每层：x += 注意力块（GDN 或全注意力）(x)，再 x += MLP(x)
//!   h = RMSNorm(x)，logits = lm_head(h)（冻结基座）
//!   位置 t 的 logits 预测 ids[t+1]，用分块交叉熵核算 loss 与 dlogits。
//! 反向从 lm_head 经最终 norm 逐层回传：每个子块的训练步给出对输入的梯度，
//! 再加上残差直通项。基座权重冻结，只训练各块的 LoRA（与 embedding 的梯度，
//! 本步只计算、不更新）。

const std = @import("std");
const Allocator = std.mem.Allocator;
const backend = @import("../../../backend.zig");
const backend_cpu = @import("../../../backends/cpu/backend.zig");
const elementwise = @import("../../../backends/cpu/elementwise.zig");
const host_ops = @import("../../../backends/cpu/host_ops.zig");
const lora = @import("../lora.zig");
const transpose = @import("../../../backends/cpu/train_matmul.zig");
const attn_train = @import("attn.zig");
const gdn_train = @import("gdn.zig");
const mlp_train = @import("../mlp.zig");

pub const AttnBlock = union(enum) {
    gdn: *gdn_train.GdnTrain,
    attn: *attn_train.AttnTrain,
};

pub const Layer = struct {
    block: AttnBlock,
    mlp: *mlp_train.MlpTrain,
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
        gdn: gdn_train.Cache,
        attn: attn_train.Cache,
    },
    mlp: mlp_train.Cache,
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
                    .block = .{ .gdn = try gdn_train.Cache.init(alloc, tokens, b) },
                    .mlp = try mlp_train.Cache.init(alloc, tokens, layer.mlp.hidden, layer.mlp.ff, layer.mlp.lora_gate.rank),
                },
                .attn => |b| .{
                    .block = .{ .attn = try attn_train.Cache.init(alloc, tokens, b) },
                    .mlp = try mlp_train.Cache.init(alloc, tokens, layer.mlp.hidden, layer.mlp.ff, layer.mlp.lora_gate.rank),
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
        gdn: gdn_train.Grads,
        attn: attn_train.Grads,
    },
    mlp: mlp_train.Grads,
};

pub const Grads = struct {
    d_emb: []f32, // [vocab, hidden]
    layers: []LayerGrads,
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

fn blockForward(alloc: Allocator, block: AttnBlock, x: []const f32, out: []f32, cache: *LayerCache, tokens: usize) !void {
    switch (block) {
        .gdn => |b| try gdn_train.forward(b, alloc, x, out, &cache.block.gdn, tokens),
        .attn => |b| try attn_train.forward(b, alloc, x, out, &cache.block.attn, tokens, 0),
    }
}

fn blockBackward(alloc: Allocator, block: AttnBlock, dy: []const f32, cache: *LayerCache, grads: *LayerGrads, tokens: usize) !void {
    switch (block) {
        .gdn => |b| try gdn_train.backward(b, alloc, dy, &cache.block.gdn, &grads.block.gdn, tokens),
        .attn => |b| try attn_train.backward(b, alloc, dy, &cache.block.attn, &grads.block.attn, tokens, 0),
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
        try mlp_train.forward(layer.mlp, alloc, x, out, &lc.mlp, tokens);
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
        try mlp_train.backward(layer.mlp, alloc, d_next, &lc.mlp, &lg.mlp, tokens);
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

fn makeMlp(alloc: Allocator, rnd: *std.Random, hidden: usize, ff: usize, seed: u64) !*mlp_train.MlpTrain {
    const p = try alloc.create(mlp_train.MlpTrain);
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

fn makeGdn(alloc: Allocator, rnd: *std.Random, hidden: usize, nv: usize, nk: usize, kd: usize, vd: usize, seed: u64) !*gdn_train.GdnTrain {
    const cd = 2 * nk * kd + nv * kd;
    const p = try alloc.create(gdn_train.GdnTrain);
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

fn makeAttn(alloc: Allocator, rnd: *std.Random, hidden: usize, heads: usize, kv_heads: usize, hd: usize, seed: u64) !*attn_train.AttnTrain {
    const p = try alloc.create(attn_train.AttnTrain);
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
        .block = .{ .gdn = try makeGdn(alloc, &rnd, hidden, 2, 1, 2, 2, seed) },
        .mlp = try makeMlp(alloc, &rnd, hidden, ff, seed + 10),
    };
    layers[1] = .{
        .block = .{ .attn = try makeAttn(alloc, &rnd, hidden, 2, 1, 2, seed + 20) },
        .mlp = try makeMlp(alloc, &rnd, hidden, ff, seed + 30),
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
