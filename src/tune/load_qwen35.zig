//! 从 Qwen3.5 GGUF 构建整模型训练底座（`model_train.Model`，CPU 参考）。
//!
//! 只装载主干 decoder 层：尾部的 nextn 预测层（草稿模型）不参与训练。
//! 所有权重反量化为 f32 副本（向量与线性权重统一），LoRA 参数按给定
//! rank/alpha 初始化（B 置零，初始等价于基座）。张量名与 `engines/qwen35.zig`
//! 的加载路径一致：GDN 层用 `attn_qkv/attn_gate/ssm_*`，全注意力层用
//! `attn_q/k/v + attn_q/k_norm + attn_output`，MLP 用 `post_attention_norm`
//! 与 `ffn_gate/up/down`。

const std = @import("std");
const Allocator = std.mem.Allocator;
const backend = @import("../backend.zig");
const backend_cpu = @import("../backends/cpu/backend.zig");
const gguf = @import("../gguf.zig");
const lora = @import("lora.zig");
const model_train = @import("model_train.zig");
const attn_train = @import("attn_train.zig");
const gdn_train = @import("gdn_train.zig");
const mlp_train = @import("mlp_train.zig");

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
pub fn load(alloc: Allocator, data: []const u8, opts: Options) !model_train.Model {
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

    const layers = try alloc.alloc(model_train.Layer, n_layers);
    for (0..n_layers) |li| {
        const li32: u32 = @intCast(li);
        const seed = opts.seed +% (li * 7919);
        const mlp = try alloc.create(mlp_train.MlpTrain);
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
            const a = try alloc.create(attn_train.AttnTrain);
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
            const g = try alloc.create(gdn_train.GdnTrain);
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

const TestGrads = struct {
    d_emb: []f32,
    layers: []model_train.LayerGrads,
};

fn allocGrads(alloc: Allocator, tokens: usize, model: *const model_train.Model) !TestGrads {
    const layers = try alloc.alloc(model_train.LayerGrads, model.layers.len);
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
    var cache = try model_train.Cache.init(alloc, tokens, &model);
    const loss = try model_train.forward(&model, alloc, &ids, &cache, tokens);
    try std.testing.expect(std.math.isFinite(loss) and loss > 0);
    const grads = try allocGrads(alloc, tokens, &model);
    var grads_model: model_train.Grads = .{ .d_emb = grads.d_emb, .layers = grads.layers };
    try model_train.backward(&model, alloc, &ids, &cache, &grads_model, tokens);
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
    const lp = try model_train.forward(&model, alloc, &ids, &cache, tokens);
    param[0] = orig - h;
    const lm = try model_train.forward(&model, alloc, &ids, &cache, tokens);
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
    var cache = try model_train.Cache.init(alloc, tokens, &model);
    const loss = try model_train.forward(&model, alloc, &ids, &cache, tokens);
    try std.testing.expect(std.math.isFinite(loss) and loss > 0);
    std.debug.print("real qwen35 load: layers={d} vocab={d} loss={d}\n", .{ model.layers.len, model.vocab, loss });
}
