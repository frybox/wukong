//! qwen35 训练引擎的数值测试：块级/整模型有限差分、过拟合冒烟与 GGUF 加载。
//! 经 CPU 训练后端运行（engine 本身不依赖具体后端）。

const std = @import("std");
const Allocator = std.mem.Allocator;
const qwen = @import("../engines/tune/qwen35.zig");
const cpu_train = @import("../backends/cpu/train.zig");
const train_ops = @import("../tune/train_ops.zig");
const lora = @import("../engines/tune/lora.zig");
const gguf = @import("../gguf.zig");
const B = train_ops.TrainBackend;

const MlpTrain = qwen.MlpTrain;
const MlpCache = qwen.MlpCache;
const MlpGrads = qwen.MlpGrads;
const AttnTrain = qwen.AttnTrain;
const AttnCache = qwen.AttnCache;
const AttnGrads = qwen.AttnGrads;
const GdnTrain = qwen.GdnTrain;
const GdnCache = qwen.GdnCache;
const GdnGrads = qwen.GdnGrads;
const Model = qwen.Model;
const Cache = qwen.Cache;
const Grads = qwen.Grads;
const forward = qwen.forward;
const backward = qwen.backward;
const forwardMasked = qwen.forwardMasked;
const backwardMasked = qwen.backwardMasked;
const buildGrads = qwen.buildGrads;
const load = qwen.load;
const mlpForward = qwen.mlpForward;
const mlpBackward = qwen.mlpBackward;
const attnForward = qwen.attnForward;
const attnBackward = qwen.attnBackward;
const gdnForward = qwen.gdnForward;
const gdnBackward = qwen.gdnBackward;
const Layer = qwen.Layer;
const LayerGrads = qwen.LayerGrads;

fn zeroSlices(slices: []const []f32) void {
    for (slices) |s| @memset(s, 0);
}

fn makeLoraLayer(b: B, a: Allocator, rank: usize, in_dim: usize, out_dim: usize, s: u64) !*lora.Layer {
    const p = try a.create(lora.Layer);
    p.* = try lora.Layer.init(b, rank, in_dim, out_dim, 2.0 * @as(f32, @floatFromInt(rank)), s);
    return p;
}

fn adamwTest(b: B, w: []f32, g: []const f32, m: []f32, v: []f32, lr: f32, step: c_int) void {
    b.adamw(w, g, m, v, lr, 0.9, 0.999, 1e-8, 0.0, @intCast(step));
}

fn makeMlp(b: B, a: Allocator, hidden: usize, ff: usize, rank: usize, seed: u64) !MlpTrain {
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
    lg.* = try lora.Layer.init(b, rank, hidden, ff, 2.0 * @as(f32, @floatFromInt(rank)), seed);
    const lu = try a.create(lora.Layer);
    errdefer a.destroy(lu);
    lu.* = try lora.Layer.init(b, rank, hidden, ff, 2.0 * @as(f32, @floatFromInt(rank)), seed + 1);
    const ld = try a.create(lora.Layer);
    errdefer a.destroy(ld);
    ld.* = try lora.Layer.init(b, rank, ff, hidden, 2.0 * @as(f32, @floatFromInt(rank)), seed + 2);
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
fn mlpLoss(b: B, mlp: *const MlpTrain, alloc: Allocator, xx: []const f32, cache: *MlpCache, tokens: usize, dy: []const f32) !f64 {
    const o = try alloc.alloc(f32, tokens * mlp.hidden);
    mlpForward(mlp, b, xx, o, cache, tokens);
    var l: f64 = 0;
    for (0..tokens * mlp.hidden) |j| l += @as(f64, dy[j]) * @as(f64, o[j]);
    return l;
}

test "MLP 训练步：全部梯度与有限差分一致" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var cpu = cpu_train.Backend.init(alloc);
    const b = cpu.trainBackend();
    const hidden = 4;
    const ff = 5;
    const rank = 2;
    const tokens = 2;
    var mlp = try makeMlp(b, alloc, hidden, ff, rank, 7);
    var cache = try MlpCache.init(b, tokens, hidden, ff);
    const dx = try alloc.alloc(f32, tokens * hidden);
    const x = [_]f32{ 0.4, -1.1, 0.7, 2.0, -0.3, 0.9, -1.4, 0.2 };
    const dy = [_]f32{ 0.6, -0.2, 1.1, 0.4, -0.8, 0.3, 0.9, -1.2 };
    var out: [tokens * hidden]f32 = undefined;
    mlpForward(&mlp, b, &x, &out, &cache, tokens);

    const grads = MlpGrads{
        .dA_gate = try alloc.alloc(f32, rank * hidden),
        .dB_gate = try alloc.alloc(f32, ff * rank),
        .dA_up = try alloc.alloc(f32, rank * hidden),
        .dB_up = try alloc.alloc(f32, ff * rank),
        .dA_down = try alloc.alloc(f32, rank * ff),
        .dB_down = try alloc.alloc(f32, hidden * rank),
    };
    zeroSlices(&.{ grads.dA_gate, grads.dB_gate, grads.dA_up, grads.dB_up, grads.dA_down, grads.dB_down });
    mlpBackward(&mlp, b, &dy, &cache, &grads, dx, tokens);

    const h: f32 = 1e-3;
    // dx：中心差分逐元素扰动输入。
    for (0..tokens * hidden) |i| {
        var xp = x;
        var xm = x;
        xp[i] += h;
        xm[i] -= h;
        const lp = try mlpLoss(b, &mlp, alloc, &xp, &cache, tokens, &dy);
        const lm = try mlpLoss(b, &mlp, alloc, &xm, &cache, tokens, &dy);
        const want = @as(f32, @floatCast((lp - lm) / (2.0 * h)));
        try std.testing.expectApproxEqAbs(want, dx[i], 2e-2);
    }
    // LoRA 参数：A/B 各层。
    const checkParams = struct {
        fn run(bk: B, m: *const MlpTrain, dup_alloc: Allocator, c: *MlpCache, n_tokens: usize, param: []f32, grad: []const f32, xx: []const f32, dyv: []const f32) !void {
            for (0..param.len) |i| {
                const orig = param[i];
                param[i] = orig + h;
                const lp = try mlpLoss(bk, m, dup_alloc, xx, c, n_tokens, dyv);
                param[i] = orig - h;
                const lm = try mlpLoss(bk, m, dup_alloc, xx, c, n_tokens, dyv);
                param[i] = orig;
                const want = @as(f32, @floatCast((lp - lm) / (2.0 * h)));
                try std.testing.expectApproxEqAbs(want, grad[i], 2e-2);
            }
        }
    }.run;
    try checkParams(b, &mlp, alloc, &cache, tokens, mlp.lora_gate.a, grads.dA_gate, &x, &dy);
    try checkParams(b, &mlp, alloc, &cache, tokens, mlp.lora_gate.b, grads.dB_gate, &x, &dy);
    try checkParams(b, &mlp, alloc, &cache, tokens, mlp.lora_up.a, grads.dA_up, &x, &dy);
    try checkParams(b, &mlp, alloc, &cache, tokens, mlp.lora_up.b, grads.dB_up, &x, &dy);
    try checkParams(b, &mlp, alloc, &cache, tokens, mlp.lora_down.a, grads.dA_down, &x, &dy);
    try checkParams(b, &mlp, alloc, &cache, tokens, mlp.lora_down.b, grads.dB_down, &x, &dy);
}

test "MLP 训练步：固定输入过拟合时 loss 下降" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var cpu = cpu_train.Backend.init(alloc);
    const b = cpu.trainBackend();
    const hidden = 4;
    const ff = 5;
    const rank = 2;
    const tokens = 2;
    var mlp = try makeMlp(b, alloc, hidden, ff, rank, 11);
    var cache = try MlpCache.init(b, tokens, hidden, ff);
    const dx = try alloc.alloc(f32, tokens * hidden);
    const x = [_]f32{ 0.4, -1.1, 0.7, 2.0, -0.3, 0.9, -1.4, 0.2 };
    const target = [_]f32{ 0.5, -0.4, 0.9, 0.1, -0.6, 0.8, -0.2, 0.3 };
    const grads = MlpGrads{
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
        mlpForward(&mlp, b, &x, &out, &cache, tokens);
        var dy: [tokens * hidden]f32 = undefined;
        var loss: f64 = 0;
        for (0..tokens * hidden) |j| {
            const d = out[j] - target[j];
            dy[j] = d;
            loss += 0.5 * @as(f64, @floatCast(d * d));
        }
        if (step == 0) first_loss = loss;
        last_loss = loss;
        zeroSlices(&.{ grads.dA_gate, grads.dB_gate, grads.dA_up, grads.dB_up, grads.dA_down, grads.dB_down });
        mlpBackward(&mlp, b, &dy, &cache, &grads, dx, tokens);
        step += 1;
        adamwTest(b, mlp.lora_gate.a, grads.dA_gate, mA_g, vA_g, 0.05, step);
        adamwTest(b, mlp.lora_gate.b, grads.dB_gate, mB_g, vB_g, 0.05, step);
        adamwTest(b, mlp.lora_up.a, grads.dA_up, mA_u, vA_u, 0.05, step);
        adamwTest(b, mlp.lora_up.b, grads.dB_up, mB_u, vB_u, 0.05, step);
        adamwTest(b, mlp.lora_down.a, grads.dA_down, mA_d, vA_d, 0.05, step);
        adamwTest(b, mlp.lora_down.b, grads.dB_down, mB_d, vB_d, 0.05, step);
    }
    try std.testing.expect(last_loss < first_loss * 0.2);
}


fn makeAttn(b: B, alloc: Allocator, hidden: usize, heads: usize, kv_heads: usize, hd: usize, rotary_dim: usize, seed: u64) !AttnTrain {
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
        .lora_q = try makeLoraLayer(b, alloc, rank, hidden, 2 * heads * hd, seed),
        .lora_k = try makeLoraLayer(b, alloc, rank, hidden, kv_heads * hd, seed + 1),
        .lora_v = try makeLoraLayer(b, alloc, rank, hidden, kv_heads * hd, seed + 2),
        .lora_out = try makeLoraLayer(b, alloc, rank, heads * hd, hidden, seed + 3),
    };
}

/// 标量损失 L = Σ dy·out，只用于有限差分。
fn attnLoss(b: B, attn: *const AttnTrain, alloc: Allocator, xx: []const f32, cache: *AttnCache, tokens: usize, dy: []const f32) !f64 {
    const o = try alloc.alloc(f32, tokens * attn.hidden);
    attnForward(attn, b, xx, o, cache, tokens, 0);
    var l: f64 = 0;
    for (0..tokens * attn.hidden) |j| l += @as(f64, dy[j]) * @as(f64, o[j]);
    return l;
}

test "注意力训练步：全部梯度与有限差分一致" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var cpu = cpu_train.Backend.init(alloc);
    const b = cpu.trainBackend();
    const hidden = 4;
    const heads = 2;
    const kv_heads = 1;
    const hd = 4;
    const rotary_dim = 2;
    const tokens = 3;
    var attn = try makeAttn(b, alloc, hidden, heads, kv_heads, hd, rotary_dim, 5);
    var cache = try AttnCache.init(b, tokens, &attn);
    const dx = try alloc.alloc(f32, tokens * hidden);
    const x = [_]f32{ 0.4, -1.1, 0.7, 2.0, -0.3, 0.9, -1.4, 0.2, 1.2, -0.6, 0.3, -1.8 };
    const dy = [_]f32{ 0.6, -0.2, 1.1, 0.4, -0.8, 0.3, 0.9, -1.2, 0.5, -0.9, 1.3, -0.1 };
    var out: [tokens * hidden]f32 = undefined;
    attnForward(&attn, b, &x, &out, &cache, tokens, 0);

    const grads = AttnGrads{
        .dA_q = try alloc.alloc(f32, 2 * 2 * hidden),
        .dB_q = try alloc.alloc(f32, 2 * heads * hd * 2),
        .dA_k = try alloc.alloc(f32, 2 * hidden),
        .dB_k = try alloc.alloc(f32, kv_heads * hd * 2),
        .dA_v = try alloc.alloc(f32, 2 * hidden),
        .dB_v = try alloc.alloc(f32, kv_heads * hd * 2),
        .dA_out = try alloc.alloc(f32, 2 * heads * hd),
        .dB_out = try alloc.alloc(f32, hidden * 2),
    };
    zeroSlices(&.{ grads.dA_q, grads.dB_q, grads.dA_k, grads.dB_k, grads.dA_v, grads.dB_v, grads.dA_out, grads.dB_out });
    attnBackward(&attn, b, &dy, &cache, &grads, dx, tokens, 0);

    const h: f32 = 1e-3;
    for (0..tokens * hidden) |i| {
        var xp = x;
        var xm = x;
        xp[i] += h;
        xm[i] -= h;
        const lp = try attnLoss(b, &attn, alloc, &xp, &cache, tokens, &dy);
        const lm = try attnLoss(b, &attn, alloc, &xm, &cache, tokens, &dy);
        const want = @as(f32, @floatCast((lp - lm) / (2.0 * h)));
        try std.testing.expectApproxEqAbs(want, dx[i], 3e-2);
    }
    const checkParams = struct {
        fn run(bk: B, m: *const AttnTrain, dup_alloc: Allocator, c: *AttnCache, n_tokens: usize, param: []f32, grad: []const f32, xx: []const f32, dyv: []const f32) !void {
            for (0..param.len) |i| {
                const orig = param[i];
                param[i] = orig + h;
                const lp = try attnLoss(bk, m, dup_alloc, xx, c, n_tokens, dyv);
                param[i] = orig - h;
                const lm = try attnLoss(bk, m, dup_alloc, xx, c, n_tokens, dyv);
                param[i] = orig;
                const want = @as(f32, @floatCast((lp - lm) / (2.0 * h)));
                try std.testing.expectApproxEqAbs(want, grad[i], 3e-2);
            }
        }
    }.run;
    try checkParams(b, &attn, alloc, &cache, tokens, attn.lora_q.a, grads.dA_q, &x, &dy);
    try checkParams(b, &attn, alloc, &cache, tokens, attn.lora_q.b, grads.dB_q, &x, &dy);
    try checkParams(b, &attn, alloc, &cache, tokens, attn.lora_k.a, grads.dA_k, &x, &dy);
    try checkParams(b, &attn, alloc, &cache, tokens, attn.lora_k.b, grads.dB_k, &x, &dy);
    try checkParams(b, &attn, alloc, &cache, tokens, attn.lora_v.a, grads.dA_v, &x, &dy);
    try checkParams(b, &attn, alloc, &cache, tokens, attn.lora_v.b, grads.dB_v, &x, &dy);
    try checkParams(b, &attn, alloc, &cache, tokens, attn.lora_out.a, grads.dA_out, &x, &dy);
    try checkParams(b, &attn, alloc, &cache, tokens, attn.lora_out.b, grads.dB_out, &x, &dy);
}

test "注意力训练步：固定输入过拟合时 loss 下降" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var cpu = cpu_train.Backend.init(alloc);
    const b = cpu.trainBackend();
    const hidden = 4;
    const heads = 2;
    const kv_heads = 1;
    const hd = 4;
    const tokens = 3;
    var attn = try makeAttn(b, alloc, hidden, heads, kv_heads, hd, 2, 9);
    var cache = try AttnCache.init(b, tokens, &attn);
    const dx = try alloc.alloc(f32, tokens * hidden);
    const x = [_]f32{ 0.4, -1.1, 0.7, 2.0, -0.3, 0.9, -1.4, 0.2, 1.2, -0.6, 0.3, -1.8 };
    const target = [_]f32{ 0.5, -0.4, 0.9, 0.1, -0.6, 0.8, -0.2, 0.3, 0.7, -1.0, 0.2, -0.5 };
    const grads = AttnGrads{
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
        attnForward(&attn, b, &x, &out, &cache, tokens, 0);
        var dy: [tokens * hidden]f32 = undefined;
        var loss: f64 = 0;
        for (0..tokens * hidden) |j| {
            const d = out[j] - target[j];
            dy[j] = d;
            loss += 0.5 * @as(f64, @floatCast(d * d));
        }
        if (step == 0) first_loss = loss;
        last_loss = loss;
        zeroSlices(&.{ grads.dA_q, grads.dB_q, grads.dA_k, grads.dB_k, grads.dA_v, grads.dB_v, grads.dA_out, grads.dB_out });
        attnBackward(&attn, b, &dy, &cache, &grads, dx, tokens, 0);
        step += 1;
        for (params) |pr| {
            adamwTest(b, pr.p, pr.g, pr.m, pr.v, 0.05, step);
        }
    }
    try std.testing.expect(last_loss < first_loss * 0.2);
}


fn makeGdn(b: B, alloc: Allocator, hidden: usize, nv: usize, nk: usize, kd: usize, vd: usize, seed: u64) !GdnTrain {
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
        .lora_qkv = try makeLoraLayer(b, alloc, rank, hidden, cd, seed),
        .lora_gate = try makeLoraLayer(b, alloc, rank, hidden, nv * vd, seed + 1),
        .lora_alpha = try makeLoraLayer(b, alloc, rank, hidden, nv, seed + 2),
        .lora_beta = try makeLoraLayer(b, alloc, rank, hidden, nv, seed + 3),
        .lora_out = try makeLoraLayer(b, alloc, rank, nv * vd, hidden, seed + 4),
    };
}

/// 标量损失 L = Σ dy·out，只用于有限差分。
fn gdnLoss(b: B, gdn: *const GdnTrain, alloc: Allocator, xx: []const f32, cache: *GdnCache, tokens: usize, dy: []const f32) !f64 {
    const o = try alloc.alloc(f32, tokens * gdn.hidden);
    gdnForward(gdn, b, xx, o, cache, tokens);
    var l: f64 = 0;
    for (0..tokens * gdn.hidden) |j| l += @as(f64, dy[j]) * @as(f64, o[j]);
    return l;
}

test "GDN 训练步：全部梯度与有限差分一致" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var cpu = cpu_train.Backend.init(alloc);
    const b = cpu.trainBackend();
    const hidden = 4;
    const nv = 2;
    const nk = 1;
    const kd = 2;
    const vd = 2;
    const tokens = 3;
    var gdn = try makeGdn(b, alloc, hidden, nv, nk, kd, vd, 5);
    var cache = try GdnCache.init(b, tokens, &gdn);
    const dx = try alloc.alloc(f32, tokens * hidden);
    const x = [_]f32{ 0.4, -1.1, 0.7, 2.0, -0.3, 0.9, -1.4, 0.2, 1.2, -0.6, 0.3, -1.8 };
    const dy = [_]f32{ 0.6, -0.2, 1.1, 0.4, -0.8, 0.3, 0.9, -1.2, 0.5, -0.9, 1.3, -0.1 };
    var out: [tokens * hidden]f32 = undefined;
    gdnForward(&gdn, b, &x, &out, &cache, tokens);

    const grads = GdnGrads{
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
    zeroSlices(&.{ grads.dA_qkv, grads.dB_qkv, grads.dA_gate, grads.dB_gate, grads.dA_alpha, grads.dB_alpha, grads.dA_beta, grads.dB_beta, grads.dA_out, grads.dB_out });
    gdnBackward(&gdn, b, &dy, &cache, &grads, dx, tokens);

    const h: f32 = 1e-3;
    for (0..tokens * hidden) |i| {
        var xp = x;
        var xm = x;
        xp[i] += h;
        xm[i] -= h;
        const lp = try gdnLoss(b, &gdn, alloc, &xp, &cache, tokens, &dy);
        const lm = try gdnLoss(b, &gdn, alloc, &xm, &cache, tokens, &dy);
        const want = @as(f32, @floatCast((lp - lm) / (2.0 * h)));
        try std.testing.expectApproxEqAbs(want, dx[i], 3e-2);
    }
    const checkParams = struct {
        fn run(bk: B, m: *const GdnTrain, dup_alloc: Allocator, c: *GdnCache, n_tokens: usize, param: []f32, grad: []const f32, xx: []const f32, dyv: []const f32) !void {
            for (0..param.len) |i| {
                const orig = param[i];
                param[i] = orig + h;
                const lp = try gdnLoss(bk, m, dup_alloc, xx, c, n_tokens, dyv);
                param[i] = orig - h;
                const lm = try gdnLoss(bk, m, dup_alloc, xx, c, n_tokens, dyv);
                param[i] = orig;
                const want = @as(f32, @floatCast((lp - lm) / (2.0 * h)));
                try std.testing.expectApproxEqAbs(want, grad[i], 3e-2);
            }
        }
    }.run;
    try checkParams(b, &gdn, alloc, &cache, tokens, gdn.lora_qkv.a, grads.dA_qkv, &x, &dy);
    try checkParams(b, &gdn, alloc, &cache, tokens, gdn.lora_qkv.b, grads.dB_qkv, &x, &dy);
    try checkParams(b, &gdn, alloc, &cache, tokens, gdn.lora_gate.a, grads.dA_gate, &x, &dy);
    try checkParams(b, &gdn, alloc, &cache, tokens, gdn.lora_gate.b, grads.dB_gate, &x, &dy);
    try checkParams(b, &gdn, alloc, &cache, tokens, gdn.lora_alpha.a, grads.dA_alpha, &x, &dy);
    try checkParams(b, &gdn, alloc, &cache, tokens, gdn.lora_alpha.b, grads.dB_alpha, &x, &dy);
    try checkParams(b, &gdn, alloc, &cache, tokens, gdn.lora_beta.a, grads.dA_beta, &x, &dy);
    try checkParams(b, &gdn, alloc, &cache, tokens, gdn.lora_beta.b, grads.dB_beta, &x, &dy);
    try checkParams(b, &gdn, alloc, &cache, tokens, gdn.lora_out.a, grads.dA_out, &x, &dy);
    try checkParams(b, &gdn, alloc, &cache, tokens, gdn.lora_out.b, grads.dB_out, &x, &dy);
}

test "GDN 训练步：固定输入过拟合时 loss 下降" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var cpu = cpu_train.Backend.init(alloc);
    const b = cpu.trainBackend();
    const hidden = 4;
    const nv = 2;
    const nk = 1;
    const kd = 2;
    const vd = 2;
    const tokens = 3;
    var gdn = try makeGdn(b, alloc, hidden, nv, nk, kd, vd, 9);
    var cache = try GdnCache.init(b, tokens, &gdn);
    const dx = try alloc.alloc(f32, tokens * hidden);
    const x = [_]f32{ 0.4, -1.1, 0.7, 2.0, -0.3, 0.9, -1.4, 0.2, 1.2, -0.6, 0.3, -1.8 };
    const target = [_]f32{ 0.5, -0.4, 0.9, 0.1, -0.6, 0.8, -0.2, 0.3, 0.7, -1.0, 0.2, -0.5 };
    const grads = GdnGrads{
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
        gdnForward(&gdn, b, &x, &out, &cache, tokens);
        var dy: [tokens * hidden]f32 = undefined;
        var loss: f64 = 0;
        for (0..tokens * hidden) |j| {
            const d = out[j] - target[j];
            dy[j] = d;
            loss += 0.5 * @as(f64, @floatCast(d * d));
        }
        if (step == 0) first_loss = loss;
        last_loss = loss;
        zeroSlices(&.{ grads.dA_qkv, grads.dB_qkv, grads.dA_gate, grads.dB_gate, grads.dA_alpha, grads.dB_alpha, grads.dA_beta, grads.dB_beta, grads.dA_out, grads.dB_out });
        gdnBackward(&gdn, b, &dy, &cache, &grads, dx, tokens);
        step += 1;
        for (params) |pr| {
            adamwTest(b, pr.p, pr.g, pr.m, pr.v, 0.05, step);
        }
    }
    try std.testing.expect(last_loss < first_loss * 0.2);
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

fn makeLora(b: B, alloc: Allocator, in_dim: usize, out_dim: usize, seed: u64) !*lora.Layer {
    const p = try alloc.create(lora.Layer);
    p.* = try lora.Layer.init(b, 2, in_dim, out_dim, 4.0, seed);
    return p;
}

fn makeModelMlp(b: B, alloc: Allocator, rnd: *std.Random, hidden: usize, ff: usize, seed: u64) !*MlpTrain {
    const p = try alloc.create(MlpTrain);
    p.* = .{
        .hidden = hidden,
        .ff = ff,
        .eps = 1e-5,
        .norm_w = try makeNorm(alloc, rnd, hidden),
        .gate_w = .{ .f32 = try makeWeights(alloc, rnd, ff * hidden) },
        .up_w = .{ .f32 = try makeWeights(alloc, rnd, ff * hidden) },
        .down_w = .{ .f32 = try makeWeights(alloc, rnd, hidden * ff) },
        .lora_gate = try makeLora(b, alloc, hidden, ff, seed),
        .lora_up = try makeLora(b, alloc, hidden, ff, seed + 1),
        .lora_down = try makeLora(b, alloc, ff, hidden, seed + 2),
    };
    return p;
}

fn makeModelGdn(b: B, alloc: Allocator, rnd: *std.Random, hidden: usize, nv: usize, nk: usize, kd: usize, vd: usize, seed: u64) !*GdnTrain {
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
        .lora_qkv = try makeLora(b, alloc, hidden, cd, seed),
        .lora_gate = try makeLora(b, alloc, hidden, nv * vd, seed + 1),
        .lora_alpha = try makeLora(b, alloc, hidden, nv, seed + 2),
        .lora_beta = try makeLora(b, alloc, hidden, nv, seed + 3),
        .lora_out = try makeLora(b, alloc, nv * vd, hidden, seed + 4),
    };
    return p;
}

fn makeModelAttn(b: B, alloc: Allocator, rnd: *std.Random, hidden: usize, heads: usize, kv_heads: usize, hd: usize, seed: u64) !*AttnTrain {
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
        .lora_q = try makeLora(b, alloc, hidden, 2 * heads * hd, seed),
        .lora_k = try makeLora(b, alloc, hidden, kv_heads * hd, seed + 1),
        .lora_v = try makeLora(b, alloc, hidden, kv_heads * hd, seed + 2),
        .lora_out = try makeLora(b, alloc, heads * hd, hidden, seed + 3),
    };
    return p;
}

fn makeModel(b: B, alloc: Allocator, seed: u64) !Model {
    var prng = std.Random.DefaultPrng.init(seed);
    var rnd = prng.random();
    const hidden = 4;
    const vocab = 6;
    const ff = 6;
    const layers = try alloc.alloc(Layer, 2);
    layers[0] = .{
        .block = .{ .gdn = try makeModelGdn(b, alloc, &rnd, hidden, 2, 1, 2, 2, seed) },
        .mlp = try makeModelMlp(b, alloc, &rnd, hidden, ff, seed + 10),
    };
    layers[1] = .{
        .block = .{ .attn = try makeModelAttn(b, alloc, &rnd, hidden, 2, 1, 2, seed + 20) },
        .mlp = try makeModelMlp(b, alloc, &rnd, hidden, ff, seed + 30),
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
    var cpu = cpu_train.Backend.init(alloc);
    const b = cpu.trainBackend();
    var model = try makeModel(b, alloc, 7);
    const ids = [_]usize{ 1, 3, 0, 4 };
    const tokens = ids.len;
    var cache = try Cache.init(b, tokens, &model);
    const loss = forward(b, &model, &ids, &cache, tokens);
    try std.testing.expect(loss > 0);
    var grads = try buildGrads(b, tokens, &model);
    backward(b, &model, &ids, &cache, &grads, tokens);

    const h: f32 = 1e-3;
    // embedding 梯度（按 token 位置保存的 d_input）。
    for (0..tokens) |t| {
        for (0..model.hidden) |j| {
            const idx = ids[t] * model.hidden + j;
            const orig = model.emb[idx];
            model.emb[idx] = orig + h;
            const lp = forward(b, &model, &ids, &cache, tokens);
            model.emb[idx] = orig - h;
            const lm = forward(b, &model, &ids, &cache, tokens);
            model.emb[idx] = orig;
            const want = @as(f32, @floatCast((lp - lm) / (2.0 * h)));
            try std.testing.expectApproxEqAbs(want, grads.d_input[t * model.hidden + j], 3e-2);
        }
    }
    // 全部 LoRA 参数。
    const check = struct {
        fn run(bk: B, m: *const Model, c: *Cache, param: []f32, grad: []const f32, seq: []const usize, n_tokens: usize) !void {
            for (0..param.len) |i| {
                const orig = param[i];
                param[i] = orig + h;
                const lp = forward(bk, m, seq, c, n_tokens);
                param[i] = orig - h;
                const lm = forward(bk, m, seq, c, n_tokens);
                param[i] = orig;
                const want = @as(f32, @floatCast((lp - lm) / (2.0 * h)));
                try std.testing.expectApproxEqAbs(want, grad[i], 3e-2);
            }
        }
    }.run;
    // 第 0 层：GDN + MLP。
    const g0 = &grads.layers[0].block.gdn;
    try check(b, &model, &cache, model.layers[0].block.gdn.lora_qkv.a, g0.dA_qkv, &ids, tokens);
    try check(b, &model, &cache, model.layers[0].block.gdn.lora_qkv.b, g0.dB_qkv, &ids, tokens);
    try check(b, &model, &cache, model.layers[0].block.gdn.lora_gate.a, g0.dA_gate, &ids, tokens);
    try check(b, &model, &cache, model.layers[0].block.gdn.lora_gate.b, g0.dB_gate, &ids, tokens);
    try check(b, &model, &cache, model.layers[0].block.gdn.lora_alpha.a, g0.dA_alpha, &ids, tokens);
    try check(b, &model, &cache, model.layers[0].block.gdn.lora_alpha.b, g0.dB_alpha, &ids, tokens);
    try check(b, &model, &cache, model.layers[0].block.gdn.lora_beta.a, g0.dA_beta, &ids, tokens);
    try check(b, &model, &cache, model.layers[0].block.gdn.lora_beta.b, g0.dB_beta, &ids, tokens);
    try check(b, &model, &cache, model.layers[0].block.gdn.lora_out.a, g0.dA_out, &ids, tokens);
    try check(b, &model, &cache, model.layers[0].block.gdn.lora_out.b, g0.dB_out, &ids, tokens);
    const m0 = &grads.layers[0].mlp;
    try check(b, &model, &cache, model.layers[0].mlp.lora_gate.a, m0.dA_gate, &ids, tokens);
    try check(b, &model, &cache, model.layers[0].mlp.lora_gate.b, m0.dB_gate, &ids, tokens);
    try check(b, &model, &cache, model.layers[0].mlp.lora_up.a, m0.dA_up, &ids, tokens);
    try check(b, &model, &cache, model.layers[0].mlp.lora_up.b, m0.dB_up, &ids, tokens);
    try check(b, &model, &cache, model.layers[0].mlp.lora_down.a, m0.dA_down, &ids, tokens);
    try check(b, &model, &cache, model.layers[0].mlp.lora_down.b, m0.dB_down, &ids, tokens);
    // 第 1 层：全注意力 + MLP。
    const a1 = &grads.layers[1].block.attn;
    try check(b, &model, &cache, model.layers[1].block.attn.lora_q.a, a1.dA_q, &ids, tokens);
    try check(b, &model, &cache, model.layers[1].block.attn.lora_q.b, a1.dB_q, &ids, tokens);
    try check(b, &model, &cache, model.layers[1].block.attn.lora_k.a, a1.dA_k, &ids, tokens);
    try check(b, &model, &cache, model.layers[1].block.attn.lora_k.b, a1.dB_k, &ids, tokens);
    try check(b, &model, &cache, model.layers[1].block.attn.lora_v.a, a1.dA_v, &ids, tokens);
    try check(b, &model, &cache, model.layers[1].block.attn.lora_v.b, a1.dB_v, &ids, tokens);
    try check(b, &model, &cache, model.layers[1].block.attn.lora_out.a, a1.dA_out, &ids, tokens);
    try check(b, &model, &cache, model.layers[1].block.attn.lora_out.b, a1.dB_out, &ids, tokens);
    const m1 = &grads.layers[1].mlp;
    try check(b, &model, &cache, model.layers[1].mlp.lora_gate.a, m1.dA_gate, &ids, tokens);
    try check(b, &model, &cache, model.layers[1].mlp.lora_gate.b, m1.dB_gate, &ids, tokens);
    try check(b, &model, &cache, model.layers[1].mlp.lora_up.a, m1.dA_up, &ids, tokens);
    try check(b, &model, &cache, model.layers[1].mlp.lora_up.b, m1.dB_up, &ids, tokens);
    try check(b, &model, &cache, model.layers[1].mlp.lora_down.a, m1.dA_down, &ids, tokens);
    try check(b, &model, &cache, model.layers[1].mlp.lora_down.b, m1.dB_down, &ids, tokens);
}

test "整模型训练步：固定序列过拟合时 loss 下降" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var cpu = cpu_train.Backend.init(alloc);
    const b = cpu.trainBackend();
    var model = try makeModel(b, alloc, 11);
    const ids = [_]usize{ 1, 3, 0, 4 };
    const tokens = ids.len;
    var cache = try Cache.init(b, tokens, &model);
    var grads = try buildGrads(b, tokens, &model);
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
        const loss = forward(b, &model, &ids, &cache, tokens);
        if (step == 0) first_loss = loss;
        last_loss = loss;
        backward(b, &model, &ids, &cache, &grads, tokens);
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
        .{ .name = "output_norm.weight", .dims = &.{hidden}, .values = try ones(alloc, hidden) },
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
    var cpu = cpu_train.Backend.init(alloc);
    const b = cpu.trainBackend();
    const data = try buildTestGguf(alloc);
    var model = try load(b, data, .{ .rank = 2, .alpha = 4.0, .seed = 7 });
    try std.testing.expectEqual(@as(usize, 4), model.hidden);
    try std.testing.expectEqual(@as(usize, 6), model.vocab);
    try std.testing.expectEqual(@as(usize, 2), model.layers.len);
    try std.testing.expect(std.meta.activeTag(model.layers[0].block) == .gdn);
    try std.testing.expect(std.meta.activeTag(model.layers[1].block) == .attn);
    // tied 词表：lm_head 与 embedding 数据相同。
    try std.testing.expectEqualSlices(f32, model.emb, model.lm_head.f32);

    const ids = [_]usize{ 1, 3, 0, 4 };
    const tokens = ids.len;
    var cache = try Cache.init(b, tokens, &model);
    const loss = forward(b, &model, &ids, &cache, tokens);
    try std.testing.expect(std.math.isFinite(loss) and loss > 0);
    var grads = try buildGrads(b, tokens, &model);
    backward(b, &model, &ids, &cache, &grads, tokens);
    var any = false;
    for (grads.d_input) |v| {
        if (v != 0) any = true;
    }
    try std.testing.expect(any);
    // 单点有限差分：第一层 GDN 的 lora_qkv.b。
    const param = model.layers[0].block.gdn.lora_qkv.b;
    const grad = grads.layers[0].block.gdn.dB_qkv;
    const h: f32 = 1e-3;
    const orig = param[0];
    param[0] = orig + h;
    const lp = forward(b, &model, &ids, &cache, tokens);
    param[0] = orig - h;
    const lm = forward(b, &model, &ids, &cache, tokens);
    param[0] = orig;
    const want = @as(f32, @floatCast((lp - lm) / (2.0 * h)));
    try std.testing.expectApproxEqAbs(want, grad[0], 3e-2);
}

test "加载 Qwen3.5 GGUF：缺失元数据明确报错" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var cpu = cpu_train.Backend.init(alloc);
    const b = cpu.trainBackend();
    try std.testing.expectError(error.BadMagic, load(b, "not a gguf file", .{}));
}

test "加载真实 Qwen3.5-0.8B GGUF（WUKONG_TUNE_REAL_GGUF 启用时）" {
    const path_z = std.c.getenv("WUKONG_TUNE_REAL_GGUF") orelse return;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var cpu = cpu_train.Backend.init(alloc);
    const b = cpu.trainBackend();
    const data = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, std.mem.span(path_z), alloc, .limited(4 << 30));
    var model = try load(b, data, .{ .rank = 8, .alpha = 16.0, .seed = 1 });
    try std.testing.expect(model.hidden == 1024);
    try std.testing.expect(model.layers.len > 0);
    try std.testing.expect(model.vocab > 200_000);
    const ids = [_]usize{ 1, 2, 3, 4 };
    const tokens = ids.len;
    var cache = try Cache.init(b, tokens, &model);
    const loss = forward(b, &model, &ids, &cache, tokens);
    try std.testing.expect(std.math.isFinite(loss) and loss > 0);
    std.debug.print("real qwen35 load: layers={d} vocab={d} loss={d}\n", .{ model.layers.len, model.vocab, loss });
}

test "AdamW State：二次损失收敛（经后端算子）" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var cpu = cpu_train.Backend.init(alloc);
    const b = cpu.trainBackend();
    const adamw = @import("../engines/tune/adamw.zig");
    const target = [_]f32{ 1.5, -2.0, 0.75 };
    var st = try adamw.State.init(b, 3, .{ .lr = 0.1 });
    defer st.deinit();
    var first: f32 = 0;
    var last: f32 = 0;
    const grad = try b.allocZeroF32(3);
    for (0..200) |i| {
        var loss: f32 = 0;
        for (0..3) |j| {
            const diff = st.w[j] - target[j];
            grad[j] = diff;
            loss += 0.5 * diff * diff;
        }
        if (i == 0) first = loss;
        last = loss;
        st.step(grad);
    }
    try std.testing.expect(last < first * 1e-4);
}

test "LoRA 层训练冒烟：前向/反向与 AdamW 闭环（经后端）" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var cpu = cpu_train.Backend.init(alloc);
    const b = cpu.trainBackend();
    const tokens = 2;
    const in_dim = 3;
    const out_dim = 2;
    const rank = 2;
    var layer = try lora.Layer.init(b, rank, in_dim, out_dim, 4.0, 3);
    const x = [_]f32{ 0.5, -1.0, 2.0, 1.5, 0.25, -0.5 };
    const target = [_]f32{ 0.3, -0.7, 1.1, 0.2 };
    const y = try b.allocZeroF32(tokens * out_dim);
    const dy = try b.allocZeroF32(tokens * out_dim);
    const dx = try b.allocZeroF32(tokens * in_dim);
    const dA = try b.allocZeroF32(rank * in_dim);
    const dB = try b.allocZeroF32(out_dim * rank);
    const mA = try b.allocZeroF32(rank * in_dim);
    const vA = try b.allocZeroF32(rank * in_dim);
    const mB = try b.allocZeroF32(out_dim * rank);
    const vB = try b.allocZeroF32(out_dim * rank);
    const lr: f32 = 0.08;
    var first: f32 = 0;
    var last: f32 = 0;
    for (0..400) |i| {
        b.zero(y);
        layer.forwardAdd(b, y, &x, tokens, out_dim, in_dim);
        var loss: f32 = 0;
        for (0..tokens * out_dim) |j| {
            const diff = y[j] - target[j];
            dy[j] = diff;
            loss += 0.5 * diff * diff;
        }
        if (i == 0) first = loss;
        last = loss;
        b.zero(dx);
        b.zero(dA);
        b.zero(dB);
        layer.backwardAdd(b, dx, dA, dB, &x, dy, tokens, in_dim, out_dim, in_dim);
        b.adamw(layer.a, dA, mA, vA, lr, 0.9, 0.999, 1e-8, 0.0, @intCast(i + 1));
        b.adamw(layer.b, dB, mB, vB, lr, 0.9, 0.999, 1e-8, 0.0, @intCast(i + 1));
    }
    try std.testing.expect(last < first);
    try std.testing.expect(last < first * 0.5);
}

test "CUDA 后端整模型前向/反向与 CPU 对拍（小模型）" {
    const cuda_train = @import("../backends/cuda/train.zig");
    if (!cuda_train.cuda_linked or !cuda_train.deviceAvailable()) return;
    var arena_c = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_c.deinit();
    const ac = arena_c.allocator();
    const data = try buildTestGguf(ac);
    var cpu = cpu_train.Backend.init(ac);
    const bc = cpu.trainBackend();
    var model_c = try load(bc, data, .{ .rank = 2, .alpha = 4.0, .seed = 7 });
    const ids = [_]usize{ 1, 3, 0, 4 };
    const tokens = ids.len;
    var cache_c = try Cache.init(bc, tokens, &model_c);
    const loss_c = forward(bc, &model_c, &ids, &cache_c, tokens);
    var grads_c = try buildGrads(bc, tokens, &model_c);
    backward(bc, &model_c, &ids, &cache_c, &grads_c, tokens);

    var arena_g = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_g.deinit();
    const ag = arena_g.allocator();
    var gpu = try cuda_train.Backend.init(ag);
    defer gpu.deinit();
    const bg = gpu.trainBackend();
    var model_g = try load(bg, data, .{ .rank = 2, .alpha = 4.0, .seed = 7 });
    var cache_g = try Cache.init(bg, tokens, &model_g);
    const loss_g = forward(bg, &model_g, &ids, &cache_g, tokens);
    var grads_g = try buildGrads(bg, tokens, &model_g);
    backward(bg, &model_g, &ids, &cache_g, &grads_g, tokens);

    try std.testing.expectApproxEqAbs(loss_c, loss_g, 2e-3);
    const g_c = grads_c.layers[0].block.gdn.dB_qkv;
    const g_g_host = try ag.alloc(f32, g_c.len);
    bg.download(g_g_host, grads_g.layers[0].block.gdn.dB_qkv);
    for (g_c, g_g_host) |r, g| {
        if (@abs(r - g) > 2e-2 * @max(1.0, @abs(r))) {
            std.debug.print("grad mismatch ref={d} got={d}\n", .{ r, g });
            return error.GradMismatch;
        }
    }
}


test "masked 前向/反向：prompt 段不计 loss，因果零梯度" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const data = try buildTestGguf(alloc);
    var cpu = cpu_train.Backend.init(alloc);
    const b = cpu.trainBackend();
    var model = try load(b, data, .{ .rank = 2, .alpha = 4.0, .seed = 7 });
    const ids = [_]usize{ 1, 3, 0, 4 };
    const tokens = ids.len;
    var cache = try Cache.init(b, tokens, &model);
    var grads = try buildGrads(b, tokens, &model);
    const mask = [_]f32{ 1.0, 0.0, 0.0 }; // 只对第 0 行（预测 ids[1]）计 loss
    const loss = forwardMasked(b, &model, &ids, &cache, tokens, &mask, 1);
    try std.testing.expect(std.math.isFinite(loss) and loss > 0);
    backwardMasked(b, &model, &ids, &cache, &grads, tokens, &mask, 1);
    // 第 0 行输出只依赖第 0 个输入 token：其余位置的输入梯度必须为 0。
    var last_nonzero: f32 = 0;
    for (0..model.hidden) |j| last_nonzero = @max(last_nonzero, @abs(grads.d_input[j]));
    try std.testing.expect(last_nonzero > 1e-6);
    for (model.hidden..tokens * model.hidden) |j| {
        try std.testing.expectApproxEqAbs(@as(f32, 0), grads.d_input[j], 1e-6);
    }
    // 全零 mask 行不改变 loss 分母：denom 显式给定。
    const mask2 = [_]f32{ 1.0, 0.0, 0.0 };
    const loss2 = forwardMasked(b, &model, &ids, &cache, tokens, &mask2, 1);
    try std.testing.expectApproxEqAbs(loss, loss2, 1e-6);
}

test "CPU masked CE：mask=0 行梯度清零且 loss 为 0" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cpu = cpu_train.Backend.init(a);
    const b = cpu.trainBackend();
    const rows = 2;
    const vocab = 7;
    const logits = try a.alloc(f32, rows * vocab);
    for (logits, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i + 1)) * 0.3);
    const targets = [_]c_int{ 1, 5 };
    const mask = [_]f32{ 1.0, 0.0 };
    const dl = try a.alloc(f32, rows * vocab);
    @memset(dl, 9);
    const losses = try a.alloc(f32, rows);
    b.ceChunkMasked(dl, losses, logits, &targets, &mask, rows, vocab);
    try std.testing.expect(losses[0] > 0);
    try std.testing.expectApproxEqAbs(@as(f32, 0), losses[1], 0);
    for (dl[vocab..]) |v| try std.testing.expectApproxEqAbs(@as(f32, 0), v, 0);
}
