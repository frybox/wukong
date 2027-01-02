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
const dataset_mod = wk.tune_dataset;
const lora = wk.tune_lora;

fn usage(err_out: *Io.Writer) !void {
    try err_out.writeAll(
        \\usage: wukong tune --model FILE.gguf --data FILE.txt [--steps N] [--seq-len N]
        \\                   [--rank R] [--alpha A] [--lr F] [--seed N] [--out adapter.gguf]
        \\                   [--backend cpu|cuda] [--dataset DIR | --events FILE]
        \\                   [--val-ratio F] [--anchor FILE] [--anchor-ratio F]
        \\
    );
    try err_out.flush();
}

pub fn run(arena: Allocator, io: Io, args: []const [:0]const u8, out: *Io.Writer, err_out: *Io.Writer) !void {
    var model_path: ?[]const u8 = null;
    var data_path: ?[]const u8 = null;
    var dataset_dir: ?[]const u8 = null;
    var events_path: ?[]const u8 = null;
    var val_ratio: f64 = 0.1;
    var anchor_path: ?[]const u8 = null;
    var anchor_ratio: f64 = 0.2;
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
        } else if (std.mem.eql(u8, a, "--dataset")) {
            dataset_dir = next;
        } else if (std.mem.eql(u8, a, "--events")) {
            events_path = next;
        } else if (std.mem.eql(u8, a, "--val-ratio")) {
            val_ratio = std.fmt.parseFloat(f64, next) catch return error.InvalidArgument;
        } else if (std.mem.eql(u8, a, "--anchor")) {
            anchor_path = next;
        } else if (std.mem.eql(u8, a, "--anchor-ratio")) {
            anchor_ratio = std.fmt.parseFloat(f64, next) catch return error.InvalidArgument;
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
    const source_count: usize = @as(usize, @intFromBool(data_path != null)) +
        @as(usize, @intFromBool(dataset_dir != null)) + @as(usize, @intFromBool(events_path != null));
    if (model_path == null or source_count != 1 or steps == 0 or seq_len < 2 or rank == 0 or val_ratio < 0 or val_ratio >= 1 or anchor_ratio < 0) {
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

    // 训练样本：文本模式切固定窗口；数据集模式读 manifest + train.jsonl，
    // 每个样本为 prompt_tokens + output_tokens，CE 只在 output 段计 loss。
    var resolved_dataset_dir: ?[]const u8 = dataset_dir;
    if (events_path) |epath| {
        const rep = dataset_mod.build(arena, io, epath, .{
            .seed = seed,
            .val_ratio = val_ratio,
            .anchor_path = anchor_path,
            .anchor_ratio = anchor_ratio,
        }) catch |err| {
            try err_out.print("error: failed to build dataset from events: {s}\n", .{@errorName(err)});
            return err;
        };
        try out.print("dataset built: {s} train={d} val={d} anchors={d} rejected(malformed={d} unverified={d} verify_fail={d} verify_error={d} missing_tokens={d} empty={d} truncated={d} duplicate={d})\n", .{
            rep.dataset_id,
            rep.train,
            rep.val,
            rep.anchors,
            rep.rejected.malformed,
            rep.rejected.unverified,
            rep.rejected.verify_fail,
            rep.rejected.verify_error,
            rep.rejected.missing_tokens,
            rep.rejected.empty,
            rep.rejected.truncated,
            rep.rejected.duplicate,
        });
        try out.flush();
        if (rep.train == 0) {
            try err_out.writeAll("error: dataset has no training samples (need verified pass events with prompt/output tokens; WUKONG_TUNE_EVENTS=all)\n");
            return error.InvalidData;
        }
        resolved_dataset_dir = rep.dataset_dir;
    }

    var items: std.ArrayList(TrainItem) = .empty;
    if (resolved_dataset_dir) |dpath| {
        items = try loadDatasetItems(arena, io, dpath, seq_len);
        if (items.items.len == 0) return error.InvalidData;
        try out.print("dataset: {d} samples\n", .{items.items.len});
        try out.flush();
    } else {
        var tok = try tokenizer_mod.Tokenizer.initFromGguf(arena, &gfile);
        defer tok.deinit();
        const text = try std.Io.Dir.cwd().readFileAlloc(io, data_path.?, arena, .limited(1 << 30));
        const ids = try tok.encode(arena, text);
        if (ids.len < 2) return error.InvalidData;
        var start: usize = 0;
        while (start + seq_len <= ids.len) : (start += seq_len) {
            const slice = ids[start .. start + seq_len];
            const item_ids = try arena.alloc(usize, slice.len);
            for (slice, 0..) |id, j| item_ids[j] = @intCast(id);
            try items.append(arena, .{ .ids = item_ids, .mask = null, .denom = slice.len - 1 });
        }
        if (items.items.len == 0) {
            const item_ids = try arena.alloc(usize, ids.len);
            for (ids, 0..) |id, j| item_ids[j] = @intCast(id);
            try items.append(arena, .{ .ids = item_ids, .mask = null, .denom = ids.len - 1 });
        }
    }

    // 工作区按最大样本一次性分配、跨步复用。
    var max_tokens: usize = 2;
    for (items.items) |it| max_tokens = @max(max_tokens, it.ids.len);
    var cache = try qwen35_tune.Cache.init(b, max_tokens, &model);
    var grads = try qwen35_tune.buildGrads(b, max_tokens, &model);
    const ids_usize = try arena.alloc(usize, max_tokens);
    const mask_dev = try b.allocF32(max_tokens);
    var states: std.AutoHashMap(usize, AdamState) = .init(arena);
    var step: i32 = 0;
    for (0..steps) |s| {
        const item = items.items[s % items.items.len];
        const n = item.ids.len;
        for (item.ids, 0..) |id, j| ids_usize[j] = id;
        const loss = blk: {
            if (item.mask) |m| {
                b.upload(mask_dev[0 .. n - 1], m[0 .. n - 1]);
                const l = qwen35_tune.forwardMasked(b, &model, ids_usize[0..n], &cache, n, mask_dev[0 .. n - 1], item.denom);
                qwen35_tune.backwardMasked(b, &model, ids_usize[0..n], &cache, &grads, n, mask_dev[0 .. n - 1], item.denom);
                break :blk l;
            }
            const l = qwen35_tune.forward(b, &model, ids_usize[0..n], &cache, n);
            qwen35_tune.backward(b, &model, ids_usize[0..n], &cache, &grads, n);
            break :blk l;
        };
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

const TrainItem = struct {
    ids: []usize,
    mask: ?[]f32, // null = 全 token 参与 loss（纯文本模式）
    denom: usize,
};

fn arrayGetStr(v: std.json.Value, key: []const u8) ?[]const u8 {
    if (v != .object) return null;
    const f = v.object.get(key) orelse return null;
    return switch (f) {
        .string => |x| x,
        else => null,
    };
}

fn arrayGetU64(v: std.json.Value, key: []const u8, fallback: u64) u64 {
    if (v != .object) return fallback;
    const f = v.object.get(key) orelse return fallback;
    return switch (f) {
        .integer => |n| @intCast(n),
        else => fallback,
    };
}

fn parseTokenArray(a: Allocator, v: std.json.Value) !?[]u32 {
    if (v != .array) return null;
    const out = try a.alloc(u32, v.array.items.len);
    for (v.array.items, 0..) |it, i| {
        out[i] = switch (it) {
            .integer => |n| @intCast(n),
            else => return null,
        };
    }
    return out;
}

/// 读取并校验数据集目录：manifest.json 的 train 文件哈希/条数必须匹配，
/// 样本超过 `seq_len` 或为空会被跳过；返回 SFT 训练项（mask 仅覆盖 output 段）。
fn loadDatasetItems(a: Allocator, io: Io, dir_path: []const u8, seq_len: usize) !std.ArrayList(TrainItem) {
    const manifest_path = try std.fs.path.join(a, &.{ dir_path, "manifest.json" });
    const manifest_txt = try std.Io.Dir.cwd().readFileAlloc(io, manifest_path, a, .limited(64 << 20));
    const manifest = try std.json.parseFromSliceLeaky(std.json.Value, a, manifest_txt, .{});
    const files = manifest.object.get("files") orelse return error.InvalidDataset;
    const train_obj = files.object.get("train") orelse return error.InvalidDataset;
    const train_file = arrayGetStr(train_obj, "file") orelse "train.jsonl";
    const want_sha = arrayGetStr(train_obj, "sha256") orelse return error.InvalidDataset;
    const want_count = arrayGetU64(train_obj, "count", 0);
    const train_path = try std.fs.path.join(a, &.{ dir_path, train_file });
    const train_txt = try std.Io.Dir.cwd().readFileAlloc(io, train_path, a, .limited(1 << 30));
    const got_sha = wk.adapter_store.sha256Hex(train_txt);
    if (!std.ascii.eqlIgnoreCase(want_sha, got_sha[0..])) return error.DatasetHashMismatch;

    var items: std.ArrayList(TrainItem) = .empty;
    var lines = std.mem.splitScalar(u8, train_txt, '\n');
    var seen: u64 = 0;
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0) continue;
        seen += 1;
        const v = std.json.parseFromSliceLeaky(std.json.Value, a, line, .{}) catch continue;
        if (v != .object) continue;
        const ptv = v.object.get("prompt_tokens") orelse continue;
        const otv = v.object.get("output_tokens") orelse continue;
        const pt = (parseTokenArray(a, ptv) catch continue) orelse continue;
        const ot = (parseTokenArray(a, otv) catch continue) orelse continue;
        const p: usize = pt.len;
        const o: usize = ot.len;
        if (p == 0 or o == 0) continue;
        const total = p + o;
        if (total < 2 or total > seq_len) continue;
        const item_ids = try a.alloc(usize, total);
        for (pt, 0..) |id, j| item_ids[j] = @intCast(id);
        for (ot, 0..) |id, j| item_ids[p + j] = @intCast(id);
        const mask = try a.alloc(f32, total - 1);
        @memset(mask, 0);
        // 目标 ids[t+1] 属于 output 段从 t = p-1 开始（共 o 个位置）。
        for (p - 1 .. total - 1) |t| mask[t] = 1.0;
        try items.append(a, .{ .ids = item_ids, .mask = mask, .denom = o });
    }
    if (want_count != 0 and seen != want_count) return error.DatasetCountMismatch;
    return items;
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
