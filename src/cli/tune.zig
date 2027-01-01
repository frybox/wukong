//! `wukong tune`：在 Qwen3.5 基座上做 LoRA teacher-forcing 训练（CPU 参考
//! 路径），训练后导出 GGUF adapter。
//!
//! 数据为纯文本文件：分词后切成固定长度窗口逐窗口训练，循环复用直达步数。
//! 基座权重冻结，只更新各线性层的 LoRA（A/B）。

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const wk = @import("engine");
const gguf = wk.gguf;
const adapter_mod = wk.adapter;
const cpu_train = wk.cpu_train;
const cuda_train = wk.cuda_train;
const train_ops = wk.train_ops;
const tokenizer_mod = wk.tokenizer;
const qwen35_tune = wk.tune_qwen35;
const lora = wk.tune_lora;

fn usage(err_out: *Io.Writer) !void {
    try err_out.writeAll(
        \\usage: wukong tune --model FILE.gguf --data FILE.txt [--steps N] [--seq-len N]
        \\                   [--rank R] [--alpha A] [--lr F] [--seed N] [--out adapter.gguf]
        \\                   [--backend cpu|cuda]
        \\
    );
    try err_out.flush();
}

pub fn run(arena: Allocator, io: Io, args: []const [:0]const u8, out: *Io.Writer, err_out: *Io.Writer) !void {
    var model_path: ?[]const u8 = null;
    var data_path: ?[]const u8 = null;
    var out_path: []const u8 = "adapter.gguf";
    var steps: usize = 10;
    var seq_len: usize = 64;
    var rank: usize = 8;
    var alpha: f32 = 16.0;
    var lr: f32 = 0.001;
    var seed: u64 = 0;
    var backend_name: []const u8 = "cpu";
    var i: usize = 2;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) {
            try usage(err_out);
            return error.MissingArgument;
        }
        const next = blk: {
            i += 1;
            if (i >= args.len) {
                try usage(err_out);
                return error.MissingArgument;
            }
            break :blk args[i];
        };
        if (std.mem.eql(u8, a, "--model")) {
            model_path = next;
        } else if (std.mem.eql(u8, a, "--data")) {
            data_path = next;
        } else if (std.mem.eql(u8, a, "--out")) {
            out_path = next;
        } else if (std.mem.eql(u8, a, "--steps")) {
            steps = std.fmt.parseInt(usize, next, 10) catch {
                try usage(err_out);
                return error.InvalidArgument;
            };
        } else if (std.mem.eql(u8, a, "--seq-len")) {
            seq_len = std.fmt.parseInt(usize, next, 10) catch {
                try usage(err_out);
                return error.InvalidArgument;
            };
        } else if (std.mem.eql(u8, a, "--rank")) {
            rank = std.fmt.parseInt(usize, next, 10) catch {
                try usage(err_out);
                return error.InvalidArgument;
            };
        } else if (std.mem.eql(u8, a, "--alpha")) {
            alpha = std.fmt.parseFloat(f32, next) catch {
                try usage(err_out);
                return error.InvalidArgument;
            };
        } else if (std.mem.eql(u8, a, "--lr")) {
            lr = std.fmt.parseFloat(f32, next) catch {
                try usage(err_out);
                return error.InvalidArgument;
            };
        } else if (std.mem.eql(u8, a, "--seed")) {
            seed = std.fmt.parseInt(u64, next, 10) catch {
                try usage(err_out);
                return error.InvalidArgument;
            };
        } else if (std.mem.eql(u8, a, "--backend")) {
            backend_name = next;
        } else {
            try usage(err_out);
            return error.InvalidArgument;
        }
    }
    if (model_path == null or data_path == null or steps == 0 or seq_len < 2 or rank == 0) {
        try usage(err_out);
        return error.MissingArgument;
    }
    const use_cuda = std.mem.eql(u8, backend_name, "cuda");
    if (!use_cuda and !std.mem.eql(u8, backend_name, "cpu")) {
        try usage(err_out);
        return error.InvalidArgument;
    }

    const data = try std.Io.Dir.cwd().readFileAlloc(io, model_path.?, arena, .limited(8 << 30));
    var cpu_backend: cpu_train.Backend = undefined;
    var cuda_backend: cuda_train.Backend = undefined;
    const b = blk: {
        if (use_cuda) {
            cuda_backend = try cuda_train.Backend.init(arena);
            break :blk cuda_backend.trainBackend();
        }
        cpu_backend = cpu_train.Backend.init(arena);
        break :blk cpu_backend.trainBackend();
    };
    var model = try qwen35_tune.load(b, data, .{ .rank = rank, .alpha = alpha, .seed = seed });
    var gfile = try gguf.parse(arena, data);
    defer gfile.deinit();
    var tok = try tokenizer_mod.Tokenizer.initFromGguf(arena, &gfile);
    defer tok.deinit();
    const text = try std.Io.Dir.cwd().readFileAlloc(io, data_path.?, arena, .limited(1 << 30));
    const ids = try tok.encode(arena, text);
    if (ids.len < 2) return error.InvalidData;
    var chunks: std.ArrayList([]const u32) = .empty;
    var start: usize = 0;
    while (start + seq_len <= ids.len) : (start += seq_len) {
        try chunks.append(arena, ids[start .. start + seq_len]);
    }
    if (chunks.items.len == 0) {
        try chunks.append(arena, ids);
    }

    var states: std.AutoHashMap(usize, AdamState) = .init(arena);
    var step: i32 = 0;
    // 工作区按最大窗口一次性分配，跨步复用（避免每步分配泄漏）。
    const max_tokens = chunks.items[0].len;
    var cache = try qwen35_tune.Cache.init(b, max_tokens, &model);
    var grads = try qwen35_tune.buildGrads(b, max_tokens, &model);
    const ids_usize = try arena.alloc(usize, max_tokens);
    for (0..steps) |s| {
        const chunk = chunks.items[s % chunks.items.len];
        for (chunk, 0..) |id, j| ids_usize[j] = @intCast(id);
        const loss = qwen35_tune.forward(b, &model, ids_usize[0..chunk.len], &cache, chunk.len);
        qwen35_tune.backward(b, &model, ids_usize[0..chunk.len], &cache, &grads, chunk.len);
        step += 1;
        try applyAdam(b, arena, &model, &grads, &states, lr, step);
        try out.print("step {d} loss {d:.4}\n", .{ s, loss });
        try out.flush();
    }

    const layers = try exportLayers(b, arena, &model, alpha);
    const quant = if (gfile.getUint("general.file_type")) |ft| adapter_mod.fileTypeQuantName(ft) orelse "F32" else "F32";
    try adapter_mod.writeFile(arena, io, out_path, "qwen35", quant, null, alpha, .f32, layers.items);
    try out.print("adapter written: {s} ({d} layers, rank {d})\n", .{ out_path, layers.items.len, rank });
    try out.flush();
}

const AdamState = struct {
    m: []f32,
    v: []f32,
};

fn stepOne(b: train_ops.TrainBackend, states: *std.AutoHashMap(usize, AdamState), p: []f32, g: []f32, lr: f32, step: i32) !void {
    const key = @intFromPtr(p.ptr);
    const st = try states.getOrPut(key);
    if (!st.found_existing) {
        st.value_ptr.* = .{
            .m = try b.allocZeroF32(p.len),
            .v = try b.allocZeroF32(p.len),
        };
    }
    b.adamw(p, g, st.value_ptr.m, st.value_ptr.v, lr, 0.9, 0.999, 1e-8, 0.0, step);
}

fn stepLora(b: train_ops.TrainBackend, states: *std.AutoHashMap(usize, AdamState), layer: *const lora.Layer, dA: []f32, dB: []f32, lr: f32, step: i32) !void {
    try stepOne(b, states, layer.a, dA, lr, step);
    try stepOne(b, states, layer.b, dB, lr, step);
}

/// 与 `qwen35_tune.buildGrads` 相同的层序遍历，逐 LoRA 更新 A/B。
fn applyAdam(bk: train_ops.TrainBackend, arena: Allocator, model: *const qwen35_tune.Model, grads: *const qwen35_tune.Grads, states: *std.AutoHashMap(usize, AdamState), lr: f32, step: i32) !void {
    _ = arena;
    for (model.layers, grads.layers) |layer, *lg| {
        switch (layer.block) {
            .gdn => |blk| {
                const g = &lg.block.gdn;
                try stepLora(bk, states, blk.lora_qkv, g.dA_qkv, g.dB_qkv, lr, step);
                try stepLora(bk, states, blk.lora_gate, g.dA_gate, g.dB_gate, lr, step);
                try stepLora(bk, states, blk.lora_alpha, g.dA_alpha, g.dB_alpha, lr, step);
                try stepLora(bk, states, blk.lora_beta, g.dA_beta, g.dB_beta, lr, step);
                try stepLora(bk, states, blk.lora_out, g.dA_out, g.dB_out, lr, step);
            },
            .attn => |blk| {
                const g = &lg.block.attn;
                try stepLora(bk, states, blk.lora_q, g.dA_q, g.dB_q, lr, step);
                try stepLora(bk, states, blk.lora_k, g.dA_k, g.dB_k, lr, step);
                try stepLora(bk, states, blk.lora_v, g.dA_v, g.dB_v, lr, step);
                try stepLora(bk, states, blk.lora_out, g.dA_out, g.dB_out, lr, step);
            },
        }
        try stepLora(bk, states, layer.mlp.lora_gate, lg.mlp.dA_gate, lg.mlp.dB_gate, lr, step);
        try stepLora(bk, states, layer.mlp.lora_up, lg.mlp.dA_up, lg.mlp.dB_up, lr, step);
        try stepLora(bk, states, layer.mlp.lora_down, lg.mlp.dA_down, lg.mlp.dB_down, lr, step);
    }
}

fn pushLayer(bk: train_ops.TrainBackend, list: *std.ArrayList(adapter_mod.Layer), arena: Allocator, target: []const u8, layer: *const lora.Layer, alpha: f32) !void {
    // 从后端缓冲下载到主机内存（CPU 后端即拷贝，CUDA 后端为设备→主机）。
    const a_host = try arena.alloc(f32, layer.a.len);
    const b_host = try arena.alloc(f32, layer.b.len);
    bk.download(a_host, layer.a);
    bk.download(b_host, layer.b);
    try list.append(arena, .{
        .target = try arena.dupe(u8, target),
        .rank = layer.rank,
        .alpha = alpha,
        .scale = layer.scale,
        .in_dim = layer.in_dim,
        .out_dim = layer.out_dim,
        .a = a_host,
        .b = b_host,
    });
}

/// 按基座张量名导出全部 LoRA（层序与 `applyAdam` 一致）。
fn exportLayers(bk: train_ops.TrainBackend, arena: Allocator, model: *const qwen35_tune.Model, alpha: f32) !std.ArrayList(adapter_mod.Layer) {
    var list: std.ArrayList(adapter_mod.Layer) = .empty;
    for (model.layers, 0..) |layer, li| {
        switch (layer.block) {
            .gdn => |blk| {
                try pushLayer(bk, &list, arena, try std.fmt.allocPrint(arena, "blk.{d}.attn_qkv.weight", .{li}), blk.lora_qkv, alpha);
                try pushLayer(bk, &list, arena, try std.fmt.allocPrint(arena, "blk.{d}.attn_gate.weight", .{li}), blk.lora_gate, alpha);
                try pushLayer(bk, &list, arena, try std.fmt.allocPrint(arena, "blk.{d}.ssm_alpha.weight", .{li}), blk.lora_alpha, alpha);
                try pushLayer(bk, &list, arena, try std.fmt.allocPrint(arena, "blk.{d}.ssm_beta.weight", .{li}), blk.lora_beta, alpha);
                try pushLayer(bk, &list, arena, try std.fmt.allocPrint(arena, "blk.{d}.ssm_out.weight", .{li}), blk.lora_out, alpha);
            },
            .attn => |blk| {
                try pushLayer(bk, &list, arena, try std.fmt.allocPrint(arena, "blk.{d}.attn_q.weight", .{li}), blk.lora_q, alpha);
                try pushLayer(bk, &list, arena, try std.fmt.allocPrint(arena, "blk.{d}.attn_k.weight", .{li}), blk.lora_k, alpha);
                try pushLayer(bk, &list, arena, try std.fmt.allocPrint(arena, "blk.{d}.attn_v.weight", .{li}), blk.lora_v, alpha);
                try pushLayer(bk, &list, arena, try std.fmt.allocPrint(arena, "blk.{d}.attn_output.weight", .{li}), blk.lora_out, alpha);
            },
        }
        try pushLayer(bk, &list, arena, try std.fmt.allocPrint(arena, "blk.{d}.ffn_gate.weight", .{li}), layer.mlp.lora_gate, alpha);
        try pushLayer(bk, &list, arena, try std.fmt.allocPrint(arena, "blk.{d}.ffn_up.weight", .{li}), layer.mlp.lora_up, alpha);
        try pushLayer(bk, &list, arena, try std.fmt.allocPrint(arena, "blk.{d}.ffn_down.weight", .{li}), layer.mlp.lora_down, alpha);
    }
    return list;
}
