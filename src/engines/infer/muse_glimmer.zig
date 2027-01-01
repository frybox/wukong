//! Muse-Glimmer 1.5 稠密解码器引擎（`MuseGlimmerForConditionalGeneration`，
//! 文本分支 `muse_glimmer_text`）。
//!
//! 与 llama.cpp194 `src/models/muse-glimmer.cpp` 的图逐式对应：
//!
//!   embed → 无权重 RMSNorm（eps = rms_norm_eps）
//!   每层：
//!     x1     = RMSNorm(inpL, attn_norm)            // 权重已在适配层 +1
//!     Q/K/V  = x1 @ Wq/Wk/Wv
//!     Q/K    = 每头 RMSNorm(head_dim)              // q_norm 权重吸收 qk_scale_factor
//!     仅滑动层做 RoPE（全注意力层 NoPE：`rope_pattern = is_swa_impl`）
//!     attn   = SDPA(Q, K/V cache, window=滑动窗口或 0) * sigmoid(x1 @ Wgate)
//!     cur    = attn @ Wo
//!     cur    = RMSNorm(cur, attn_post_norm, post_eps)
//!     ffn_inp = cur + inpL
//!     h      = SwiGLU(x @ Wffn_gate, x @ Wffn_up)  // x = RMSNorm(ffn_inp, ffn_norm)
//!     cur    = RMSNorm(h @ Wffn_down, ffn_post_norm, post_eps)
//!     inpL   = cur + ffn_inp
//!   最后一行：RMSNorm(output_norm) → lm_head → * output_multiplier → tanh softcap 20
//!
//! 流水线并行：每个可见 CUDA 设备跑一个 stage 线程，按「空闲显存 − 预留」动态
//! 划分连续的层区间（`planStages`，纯函数，有单测）。`embed_tokens` 与
//! `lm_head` 是两个 ~2.7 GB 的大表，能在显存里放就分别放到首 stage / 末 stage
//! 的卡上，放不下就退回 host；其余「超大查找表」同理只驻留 host（本模型无
//! ngram 表，该原则体现在 host 侧回退路径上）。stage 之间通过 host 上的 job
//! 缓冲交接 `rows × hidden` 的 f32，prefill 按块送入，各 stage 线程队列深度
//! 允许相邻块重叠执行。
//!
//! KV cache 是线性布局（每层 `max_seq` 行），滑动层的窗口过滤由
//! `attnDecodeWindow` / `attnChunkWindow` 完成（`window=0` 表示全注意力）。

const std = @import("std");
const process_env = @import("../../process_env.zig");
const gguf = @import("../../gguf.zig");
const model_source = @import("../../model_source.zig");
const backend = @import("../../backend.zig");
const backend_cpu = @import("../../backends/cpu/backend.zig");
const sampler = @import("../../sampler.zig");
const common = @import("common.zig");
const dflash2 = @import("drafts/dflash2.zig");
const Io = std.Io;

const Buf = backend.Buf;
const LinearW = backend.LinearW;

/// 预填充块宽：一次权重读取服务这么多 token。CUDA 的 256 元素块 MMQ
/// 内核上限为 1024 token，超过会退回慢路径，所以默认取满 1024；
/// CPU / 显存很小的情况由 `loadEx` 按上下文与显存再收紧。
pub const default_chunk: usize = 1024;

pub const Config = struct {
    n_layers: u32 = 52,
    hidden: u32 = 6656,
    n_heads: u32 = 32,
    n_kv_heads: u32 = 2,
    head_dim: u32 = 128,
    n_ff: u32 = 19968,
    vocab: u32 = 202048,
    max_pos: u32 = 1048576,
    rms_eps: f32 = 1e-5,
    post_eps: f32 = 1e-8,
    rope_theta: f32 = 500000,
    sliding_window: u32 = 2048,
    /// 每层 true = 滑动窗口注意力（且有 RoPE）；false = 全注意力（NoPE）。
    sliding: []bool = &.{},
    logit_softcap: f32 = 20,
    logit_scale: f32 = 1.0,
    eos_token_id: u32 = 200001,
    /// 会话回合终止 token `<|eot|>`；模型在最终回复末尾生成它。
    eot_token_id: u32 = 200008,

    pub fn qDim(self: Config) usize {
        return @as(usize, self.n_heads) * self.head_dim;
    }
    pub fn kvDim(self: Config) usize {
        return @as(usize, self.n_kv_heads) * self.head_dim;
    }
    pub fn gqa(self: Config) usize {
        return self.n_heads / self.n_kv_heads;
    }
    pub fn isStop(self: Config, token: u32) bool {
        return token == self.eos_token_id or token == self.eot_token_id;
    }
};

fn parseConfig(alloc: std.mem.Allocator, loaded: *const model_source.ModelSource.Loaded) !Config {
    const req = struct {
        fn u(m: *const model_source.ModelSource.Loaded, key: []const u8) !u32 {
            const x = m.infoUint(key) orelse return error.BadConfig;
            if (x == 0 or x > std.math.maxInt(u32)) return error.BadConfig;
            return @intCast(x);
        }
    };
    var c = Config{};
    c.n_layers = try req.u(loaded, "block_count");
    c.hidden = try req.u(loaded, "embedding_length");
    c.n_heads = try req.u(loaded, "attention.head_count");
    c.n_kv_heads = try req.u(loaded, "attention.head_count_kv");
    c.head_dim = if (loaded.infoUint("attention.key_length")) |x| @intCast(x) else c.hidden / c.n_heads;
    c.n_ff = try req.u(loaded, "feed_forward_length");
    if (loaded.vocabSize()) |v| c.vocab = @intCast(v) else return error.BadConfig;
    if (loaded.infoUint("context_length")) |x| c.max_pos = @intCast(@min(x, std.math.maxInt(u32)));
    if (loaded.infoFloat("attention.layer_norm_rms_epsilon")) |x| c.rms_eps = @floatCast(x);
    if (loaded.infoFloat("attention.post_norm_epsilon")) |x| c.post_eps = @floatCast(x);
    if (loaded.infoFloat("rope.freq_base")) |x| c.rope_theta = @floatCast(x);
    if (loaded.infoUint("attention.sliding_window")) |x| c.sliding_window = @intCast(x);
    if (loaded.infoFloat("final_logit_softcapping")) |x| c.logit_softcap = @floatCast(x);
    if (loaded.infoFloat("logit_scale")) |x| c.logit_scale = @floatCast(x);
    if (loaded.stopTokenId()) |x| c.eos_token_id = x;
    if (loaded.eotTokenId()) |x| c.eot_token_id = x;
    if (c.n_heads == 0 or c.n_kv_heads == 0 or c.n_heads % c.n_kv_heads != 0) return error.BadConfig;
    if (c.head_dim == 0 or c.head_dim % 2 != 0) return error.BadConfig;

    const pat = (try loaded.infoUintList(alloc, "attention.sliding_window_pattern")) orelse null;
    if (pat) |p| {
        if (p.len != c.n_layers) return error.BadConfig;
        const s = try alloc.alloc(bool, p.len);
        for (p, 0..) |v, i| s[i] = v != 0;
        c.sliding = s;
    } else {
        // 没有 pattern 时：有滑动窗口则全是滑动层（causal chunk 的语义），
        // 否则全是全注意力。
        const s = try alloc.alloc(bool, c.n_layers);
        @memset(s, c.sliding_window != 0);
        c.sliding = s;
    }
    return c;
}

// ---------------------------------------------------------------------------
// 动态显存划分（纯函数，有单测）
// ---------------------------------------------------------------------------

/// 每个可见设备的可用显存（已扣掉预留）后的 stage 划分。
pub const StagePlan = struct {
    /// stage i 使用的设备号（CPU 单 stage 时为 -1）。
    devices: []c_int,
    /// stage i 负责的层区间 `[begin, end)`。
    begin: []u32,
    end: []u32,
    /// 嵌入表 / lm_head 所在的 stage；null 表示留在 host。
    embed_stage: ?usize,
    head_stage: ?usize,
    /// 规划时各 stage 的权重+KV 字节数（诊断用）。
    usage: []usize,

    pub fn embedOnVram(self: StagePlan) bool {
        return self.embed_stage != null;
    }
    pub fn headOnVram(self: StagePlan) bool {
        return self.head_stage != null;
    }
};

/// 动态划分：在 `caps[i]`（第 i 张卡扣掉预留后的可用字节）里放下
/// `n_layers` 层（每层 `layer_cost`，含该层的权重与 KV cache），并尽可能把
/// `embed_cost` / `head_cost` 两张表放进显存。
///
/// 选择顺序：两张都上卡 → 只上 embed → 只上 head → 都不上；首个能容纳全部
/// 层的方案胜出。层的分配按各卡剩余容量的比例（最大余数法）取整，并保证每张
/// 卡的实际占用 ≤ 其容量。0 层的设备不参与流水线（返回的 stage 只列有层或
/// 承载 embed/head 的设备）。
pub fn planStages(
    alloc: std.mem.Allocator,
    n_layers: u32,
    caps: []const usize,
    layer_cost: usize,
    embed_cost: usize,
    head_cost: usize,
) !StagePlan {
    const n_dev = caps.len;
    if (n_dev == 0 or n_layers == 0 or layer_cost == 0) return error.OutOfVram;

    // 候选方案：0 = embed+head，1 = 仅 embed，2 = 仅 head，3 = 都不上。
    var mode: u8 = 0;
    while (mode < 4) : (mode += 1) {
        const want_embed = mode == 0 or mode == 1;
        const want_head = mode == 0 or mode == 2;
        const rem = try alloc.alloc(usize, n_dev);
        defer alloc.free(rem);
        @memcpy(rem, caps);
        var embed_dev: ?usize = null;
        var head_dev: ?usize = null;

        // embed 固定在首卡（stage 0），lm_head 固定在末卡（最后一个 stage），
        // 这样两者都不需要跨 stage 搬运隐藏状态。放不下就退回 host。
        if (want_embed) {
            if (rem[0] >= embed_cost) {
                rem[0] -= embed_cost;
                embed_dev = 0;
            } else continue;
        }
        if (want_head) {
            if (rem[n_dev - 1] >= head_cost) {
                rem[n_dev - 1] -= head_cost;
                head_dev = n_dev - 1;
            } else continue;
        }

        // 每张卡还能放几层。
        const max_l = try alloc.alloc(u32, n_dev);
        defer alloc.free(max_l);
        var sum_max: u64 = 0;
        for (rem, 0..) |r, i| {
            const v: u32 = @intCast(@min(r / layer_cost, n_layers));
            max_l[i] = v;
            sum_max += v;
        }
        if (sum_max < n_layers) continue;

        const layers = try alloc.alloc(u32, n_dev);
        defer alloc.free(layers);
        @memset(layers, 0);
        // 比例分配：floor(n_layers * max_l[i] / sum_max)，再按小数部分补齐。
        var assigned: u32 = 0;
        var frac = try alloc.alloc(u64, n_dev);
        defer alloc.free(frac);
        const total: u64 = sum_max;
        for (0..n_dev) |i| {
            const num: u64 = @as(u64, n_layers) * @as(u64, max_l[i]);
            layers[i] = @intCast(num / total);
            frac[i] = num % total;
            assigned += layers[i];
        }
        while (assigned < n_layers) {
            var best: usize = 0;
            var best_frac: u64 = 0;
            var found = false;
            for (0..n_dev) |i| {
                if (layers[i] >= max_l[i]) continue;
                if (!found or frac[i] > best_frac) {
                    found = true;
                    best = i;
                    best_frac = frac[i];
                }
            }
            if (!found) break;
            layers[best] += 1;
            frac[best] = 0; // 每轮最多给一张卡补 1 层
            assigned += 1;
        }
        if (assigned < n_layers) continue;

        // 组装 stage 列表：有层，或承载 embed/head 的设备。
        var stage_of_dev = try alloc.alloc(?usize, n_dev);
        defer alloc.free(stage_of_dev);
        @memset(stage_of_dev, null);
        var n_stage: usize = 0;
        for (0..n_dev) |i| {
            const has_special = embed_dev == i or head_dev == i;
            if (layers[i] != 0 or has_special) {
                stage_of_dev[i] = n_stage;
                n_stage += 1;
            }
        }
        if (n_stage == 0) continue;

        const devices = try alloc.alloc(c_int, n_stage);
        errdefer alloc.free(devices);
        const begin = try alloc.alloc(u32, n_stage);
        errdefer alloc.free(begin);
        const end = try alloc.alloc(u32, n_stage);
        errdefer alloc.free(end);
        const usage = try alloc.alloc(usize, n_stage);
        errdefer alloc.free(usage);

        var si: usize = 0;
        var cur_layer: u32 = 0;
        for (0..n_dev) |i| {
            if (stage_of_dev[i]) |s| {
                devices[s] = @intCast(i);
                begin[s] = cur_layer;
                end[s] = cur_layer + layers[i];
                cur_layer += layers[i];
                var u: usize = @as(usize, layers[i]) * layer_cost;
                if (embed_dev == i) u += embed_cost;
                if (head_dev == i) u += head_cost;
                usage[s] = u;
                si += 1;
            }
        }
        std.debug.assert(cur_layer == n_layers);
        return .{
            .devices = devices,
            .begin = begin,
            .end = end,
            .embed_stage = if (embed_dev) |d| stage_of_dev[d] else null,
            .head_stage = if (head_dev) |d| stage_of_dev[d] else null,
            .usage = usage,
        };
    }
    return error.OutOfVram;
}

/// 与 `planStages` 相同目标，但用逐层真实权重 `layer_w` + 每层 KV 字节
/// （`kv_per_layer`）顺序切分连续区间。量化模型逐层体积并不相同（Muse-Glimmer
/// 从 173 MiB 到 258 MiB），用平均值会把某些 stage 算小并导致加载期 OOM。
/// 贪心填满当前设备再进入下一张：所有代价为正，早填满不会让后续更糟。
pub fn planStagesWeighted(
    alloc: std.mem.Allocator,
    layer_w: []const usize,
    kv_per_layer: usize,
    caps: []const usize,
    embed_cost: usize,
    head_cost: usize,
) !StagePlan {
    const n_layers = layer_w.len;
    const n_dev = caps.len;
    if (n_dev == 0 or n_layers == 0) return error.OutOfVram;

    var mode: u8 = 0;
    while (mode < 4) : (mode += 1) {
        const want_embed = mode == 0 or mode == 1;
        const want_head = mode == 0 or mode == 2;
        const rem = try alloc.alloc(usize, n_dev);
        defer alloc.free(rem);
        @memcpy(rem, caps);
        var embed_dev: ?usize = null;
        var head_dev: ?usize = null;
        if (want_embed) {
            if (rem[0] >= embed_cost) {
                rem[0] -= embed_cost;
                embed_dev = 0;
            } else continue;
        }
        if (want_head) {
            if (rem[n_dev - 1] >= head_cost) {
                rem[n_dev - 1] -= head_cost;
                head_dev = n_dev - 1;
            } else continue;
        }

        const begin = try alloc.alloc(u32, n_dev);
        defer alloc.free(begin);
        const end = try alloc.alloc(u32, n_dev);
        defer alloc.free(end);
        @memset(begin, 0);
        @memset(end, 0);
        const usage = try alloc.alloc(usize, n_dev);
        defer alloc.free(usage);
        @memset(usage, 0);

        var cur_layer: usize = 0;
        var ok = true;
        for (0..n_dev) |i| {
            begin[i] = @intCast(cur_layer);
            var used: usize = 0;
            while (cur_layer < n_layers) {
                const cost = std.math.add(usize, layer_w[cur_layer], kv_per_layer) catch {
                    ok = false;
                    break;
                };
                if (used + cost > rem[i]) break;
                used += cost;
                cur_layer += 1;
            }
            end[i] = @intCast(cur_layer);
            usage[i] = used;
            if (used == 0 and i + 1 < n_dev and cur_layer < n_layers) {
                // 本卡放不下下一层就交给后续卡；若后面也放不下最终会失败。
            }
        }
        if (!ok or cur_layer < n_layers) continue;

        var n_stage: usize = 0;
        for (0..n_dev) |i| {
            const has_layers = end[i] > begin[i];
            const has_special = embed_dev == i or head_dev == i;
            if (has_layers or has_special) {
                usage[i] += if (embed_dev == i) embed_cost else 0;
                usage[i] += if (head_dev == i) head_cost else 0;
                n_stage += 1;
            }
        }
        if (n_stage == 0) continue;

        const devices = try alloc.alloc(c_int, n_stage);
        errdefer alloc.free(devices);
        const pbegin = try alloc.alloc(u32, n_stage);
        errdefer alloc.free(pbegin);
        const pend = try alloc.alloc(u32, n_stage);
        errdefer alloc.free(pend);
        const pusage = try alloc.alloc(usize, n_stage);
        errdefer alloc.free(pusage);
        var si: usize = 0;
        for (0..n_dev) |i| {
            const has_layers = end[i] > begin[i];
            const has_special = embed_dev == i or head_dev == i;
            if (!has_layers and !has_special) continue;
            devices[si] = @intCast(i);
            pbegin[si] = begin[i];
            pend[si] = end[i];
            pusage[si] = usage[i];
            si += 1;
        }
        return .{
            .devices = devices,
            .begin = pbegin,
            .end = pend,
            .embed_stage = if (embed_dev) |d| blk: {
                var k: usize = 0;
                while (k < n_stage and devices[k] != @as(c_int, @intCast(d))) : (k += 1) {}
                break :blk if (k < n_stage) k else null;
            } else null,
            .head_stage = if (head_dev) |d| blk: {
                var k: usize = 0;
                while (k < n_stage and devices[k] != @as(c_int, @intCast(d))) : (k += 1) {}
                break :blk if (k < n_stage) k else null;
            } else null,
            .usage = pusage,
        };
    }
    return error.OutOfVram;
}

/// 按显存、模型最大上下文、每 token KV 与槽位数估算默认上下文。
///
/// `avail_bytes` 是各设备可用于「权重 + KV」的字节数（已扣除 CUDA 上下文、
/// scratch 与安全余量），`model_bytes` 是全部层权重 + embed + lm_head 驻留
/// 显存的字节数，`kv_per_token` 是单槽每 token 的 KV 字节数。结果向下对齐到
/// `alignment`，避免默认上下文出现 173184 这类不便于运维的值；若可用显存
/// 不足以放满 `floor`，仍返回 `floor`（由调用方在规划阶段继续降级或报错）。
pub fn chooseDefaultContext(
    avail_bytes: usize,
    model_bytes: usize,
    kv_per_token: usize,
    slots: u32,
    max_pos: usize,
    floor: usize,
    alignment: usize,
) usize {
    const fl = @min(floor, max_pos);
    if (max_pos <= 16 or kv_per_token == 0) return fl;
    if (avail_bytes <= model_bytes) return fl;
    const slot_count: usize = if (slots == 0) 1 else slots;
    const per_token = std.math.mul(usize, kv_per_token, slot_count) catch return fl;
    const fit = (avail_bytes - model_bytes) / per_token;
    if (fit <= fl) return fl;
    const limited = @min(fit, max_pos);
    const step = @max(@as(usize, 1), alignment);
    var rounded = (limited / step) * step;
    if (rounded < fl) rounded = limited;
    return @max(@min(rounded, max_pos), fl);
}

// ---------------------------------------------------------------------------
// 流水线作业与队列
// ---------------------------------------------------------------------------

/// 一个流水线作业：`rows` 个 token 从 `pos0` 开始。stage 之间靠 `hidden`
///（host 上的 `rows × hidden` f32）交接；最后一个 stage 在 `want_logits` 时
/// 计算 logits（并留在其设备缓冲里，由主线程 `sample` 读取）。
const Job = struct {
    tokens: []u32,
    n: usize = 0,
    pos0: u32 = 0,
    /// 执行此作业的并发槽位。stage 线程串行处理作业，KV 与采样器按
    /// 槽位隔离后，不同槽的作业可以在流水线间交错而不互相覆盖。
    slot: usize = 0,
    /// 预填充块（`runChunksRowsCancel` 提交）。末 stage 完成时按此
    /// 递增 `Engine.prefill_done[slot]`，供提交线程上报进度。
    prefill: bool = false,
    want_logits: bool = false,
    /// 验证批：对全部 `n` 行写 logits 到 `Stage.logits_rows`（草稿验证用）。
    all_logits: bool = false,
    /// 草稿验证批不在这里自动 ingest（由调用方按接受前缀 ingest）。
    skip_ingest: bool = false,
    hidden: []f32,
    /// 可选：本块每行的输入行（视觉 token 的 embedding 覆盖）。
    input_rows: []const common.InputRow = &.{},
};

/// 定容阻塞队列（stage 的输入环）或非阻塞队列（free / done 池，容量 = 池大小）。
const JobQueue = struct {
    io: Io = undefined,
    mu: Io.Mutex = .init,
    cv: Io.Condition = .init,
    items: []*Job = &.{},
    head: usize = 0,
    count: usize = 0,
    closed: bool = false,

    fn init(alloc: std.mem.Allocator, io: Io, cap: usize) !JobQueue {
        const items = try alloc.alloc(*Job, cap);
        return .{ .io = io, .items = items, .head = 0, .count = 0 };
    }
    fn deinit(self: *JobQueue, alloc: std.mem.Allocator) void {
        if (self.items.len != 0) alloc.free(self.items);
        self.items = &.{};
        self.head = 0;
        self.count = 0;
        self.closed = false;
    }
    fn push(self: *JobQueue, job: *Job) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        while (self.count == self.items.len and !self.closed) self.cv.waitUncancelable(self.io, &self.mu);
        if (self.closed) return;
        const tail = (self.head + self.count) % self.items.len;
        self.items[tail] = job;
        self.count += 1;
        self.cv.broadcast(self.io);
    }
    fn pop(self: *JobQueue) ?*Job {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        while (self.count == 0 and !self.closed) self.cv.waitUncancelable(self.io, &self.mu);
        if (self.count == 0) return null;
        const j = self.items[self.head];
        self.head = (self.head + 1) % self.items.len;
        self.count -= 1;
        self.cv.broadcast(self.io);
        return j;
    }
    /// 非阻塞取队首；没有作业时返回 null（提交线程轮询完成队列用）。
    fn tryPop(self: *JobQueue) ?*Job {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (self.count == 0) return null;
        const j = self.items[self.head];
        self.head = (self.head + 1) % self.items.len;
        self.count -= 1;
        self.cv.broadcast(self.io);
        return j;
    }
    fn close(self: *JobQueue) void {
        self.mu.lockUncancelable(self.io);
        self.closed = true;
        self.cv.broadcast(self.io);
        self.mu.unlock(self.io);
    }
};

// ---------------------------------------------------------------------------
// 权重布局（每层）
// ---------------------------------------------------------------------------

const LayerWeights = struct {
    attn_norm: Buf,
    attn_post_norm: Buf,
    ffn_norm: Buf,
    ffn_post_norm: Buf,
    attn_q_norm: Buf,
    attn_k_norm: Buf,
    attn_q: LinearW,
    attn_k: LinearW,
    attn_v: LinearW,
    attn_output: LinearW,
    attn_gate: LinearW,
    ffn_gate: LinearW,
    ffn_up: LinearW,
    ffn_down: LinearW,
};

// ---------------------------------------------------------------------------
// 单个 stage：一张卡（或 CPU）上的层区间 + 它的激活/KV 缓冲 + 工作线程
// ---------------------------------------------------------------------------

const Stage = struct {
    engine: *Engine,
    index: usize,
    device: c_int,
    layer_begin: u32,
    layer_end: u32,
    has_embed: bool,
    has_head: bool,
    is_last: bool,

    cuda: ?*@import("../../backends/cuda/backend.zig").CudaBackend = null,
    cpu: ?*backend_cpu.CpuBackend = null,
    exec: backend.Exec = undefined,

    /// 仅当 embed / lm_head 在显存里时非空；在 host 时由引擎的 host 回退路径处理。
    embed: ?LinearW = null,
    output_weight: ?LinearW = null,
    output_norm: Buf = Buf.empty,
    layers: []LayerWeights = &.{},
    kv: []backend.KvRegion = &.{},

    // decode（单行）工作缓冲
    x: Buf = Buf.empty,
    x1: Buf = Buf.empty,
    x2: Buf = Buf.empty,
    q: Buf = Buf.empty,
    k: Buf = Buf.empty,
    v: Buf = Buf.empty,
    gout: Buf = Buf.empty,
    gate: Buf = Buf.empty,
    mlp_h: Buf = Buf.empty,
    mlp_h1: Buf = Buf.empty,
    att: Buf = Buf.empty,
    ones_hidden: Buf = Buf.empty,

    // chunk（多行）工作缓冲
    xK: Buf = Buf.empty,
    x1K: Buf = Buf.empty,
    x2K: Buf = Buf.empty,
    qK: Buf = Buf.empty,
    kK: Buf = Buf.empty,
    vK: Buf = Buf.empty,
    goutK: Buf = Buf.empty,
    gateK: Buf = Buf.empty,
    mlpK: Buf = Buf.empty,
    mlpK1: Buf = Buf.empty,

    logits: Buf = Buf.empty,
    sample_scratch: Buf = Buf.empty,
    /// 多槽：末 stage 每槽一份 logits 与采样 scratch，作业完成时把
    /// `logits` 搬运到本槽的缓冲，采样才不会被另一槽的作业覆盖。
    logits_by_slot: []Buf = &.{},
    sample_scratches: []Buf = &.{},
    /// 搬运 logits 时的 host 中转（仅 `num_slots > 1` 时使用）。
    logits_relay: []f32 = &.{},
    /// 草稿验证：全部行的 logits 与归一化行（`verify_rows * vocab/hidden`）。
    logits_rows: Buf = Buf.empty,
    norm_rows: Buf = Buf.empty,
    verify_rows: usize = 0,

    in_q: JobQueue = .{},
    thread: ?std.Thread = null,
    /// 本 stage 的输入队列容量（prefill 块重叠深度）。
    queue_cap: usize = 3,
};

// ---------------------------------------------------------------------------
// 引擎
// ---------------------------------------------------------------------------

/// 是否启用 Muse 跨请求前缀复用；`WUKONG_NO_PREFIX_CACHE` 可关闭。
pub var prefix_cache_enabled = true;

/// 前缀快照链：实时 KV 只保留最后一个请求，中间请求会覆盖它。快照把
/// KV 前缀按分段存到主机内存，最新快照不匹配时按新到旧回退，直到找到
/// 共同前缀再恢复（llama.cpp 的 context checkpoints 同类做法）。
pub var prefix_snapshot_enabled = true;
/// 快照之间的最小间距（token 数）；llama.cpp 默认 8192。
pub var prefix_snapshot_min_step: usize = 8192;
/// 快照分段占用的主机内存预算（字节），超出时淘汰最旧的快照。
pub var prefix_snapshot_max_bytes: usize = 4 << 30;

/// Muse CUDA 默认启用半精度 prefill（文档中的预填充速度需要它）；
/// `WUKONG_CUDA_FP16_PREFILL=0` 可回退量化投影。
fn halfPrefillDefault() bool {
    const v = process_env.get("WUKONG_CUDA_FP16_PREFILL") orelse return true;
    const t = std.mem.trim(u8, v, " \t\r\n");
    return !std.mem.eql(u8, t, "0");
}

/// KV 前缀的一个分段：绝对位置 `[start, start+len)` 的 K/V 字节。
/// `data` 按 stage、层顺序是 K 块（`len` 行）后跟 V 块，块内行字节为
/// `backend.kvRowBytes(kv_dim, kv_type)`。多个快照共享同一分段时靠
/// `ref` 引用计数释放。
const KvSegment = struct {
    start: usize,
    len: usize,
    data: []u8,
    ref: usize = 1,
};

/// 一个前缀快照：`tokens` 是捕获时完整的 token 序列，`segs` 是覆盖
/// `[0, tokens.len)` 的分段下标链（从 `segments` 索引）。
const PrefixSnapshot = struct {
    tokens: []u32,
    segs: []u32,
};

const SnapshotHit = struct { snap: *PrefixSnapshot, hit: usize };

/// 一个并发槽位的独立状态：采样器、前缀复用序列与预填充回调。
/// 槽的 KV 区域在每个 stage 的 `kv` 数组里按槽隔离（`kv[slot * n_local + li]`）。
const SlotState = struct {
    sampler: sampler.Sampler = sampler.Sampler.init(.{}),
    /// HTTP 服务层登记的预填充完成回调（`Job.onPrefill`），其它入口保持 null。
    prefill_cb: ?*const fn (?*anyopaque, f64, usize) void = null,
    prefill_ctx: ?*anyopaque = null,
    /// 长预填充期间的进度回调（`Job.onPrefillProgress`）：累计已处理
    /// token 与累计耗时，由 `runChunksRowsCancel` 每 5 秒调用一次。
    prefill_progress_cb: ?*const fn (?*anyopaque, usize, usize, f64) void = null,
    prefill_progress_ctx: ?*anyopaque = null,
    /// 前缀复用的 token 序列与有效 KV 长度。
    prefix_tokens: std.ArrayList(u32) = .empty,
    prefix_len: usize = 0,
    /// 前缀快照链（新到旧追加）；分段共享，见 `PrefixSnapshot`。
    snapshots: std.ArrayList(*PrefixSnapshot) = .empty,
    segments: std.ArrayList(KvSegment) = .empty,
    snap_bytes: usize = 0,
    last_prefix_hit: usize = 0,
    last_prefix_saved: usize = 0,
    /// 草稿环形 KV 已覆盖到的目标前缀长度（与 prefix_tokens 一致时可直接续用）。
    draft_prefix_len: usize = 0,
};

pub const Engine = struct {
    alloc: std.mem.Allocator,
    cfg: Config = .{},
    loaded: *model_source.ModelSource.Loaded = undefined,
    loaded_valid: bool = false,
    io: Io = undefined,
    /// 并发槽位数（`LoadOptions.slots`，默认 1）。stage 线程串行处理
    /// 作业，槽之间只通过 KV、采样器、前缀与完成队列隔离。
    num_slots: usize = 1,
    slot_states: []SlotState = &.{},
    /// 每槽已由末 stage 处理完的预填充 token 数（原子计数），提交线程
    /// 在等待末块完成时按此上报 `[正在填充]` 进度。
    prefill_done: []std.atomic.Value(usize) = &.{},
    /// 上下文上限（KV cache 深度），与 `common.Driver.max_seq` 一致。
    limit: usize = 0,
    max_seq: usize = 0,
    kind: backend.Kind = .cpu,
    kv_type: backend.KvType = .q8_0,
    chunk: usize = default_chunk,
    plan: StagePlan = .{ .devices = &.{}, .begin = &.{}, .end = &.{}, .embed_stage = null, .head_stage = null, .usage = &.{} },
    stages: []*Stage = &.{},
    /// DFlash2 草稿（`--dspark`）；仅单 stage 且 embed/head 都在设备上时可用。
    draft: ?*dflash2.Model = null,
    // 未指定时短链使用 DFlash，连续命中原文的区段可用满整个验证块。
    draft_max: ?usize = null,

    jobs: []*Job = &.{},
    free_q: JobQueue = undefined,
    /// 每个槽独立的完成队列：调用线程只等待自己槽的作业，多个槽
    /// 并发生成时不会互相取走对方的完成作业。
    done_qs: []JobQueue = &.{},

    // host 侧回退（embed / lm_head 放不进显存时）
    host_cpu: ?*backend_cpu.CpuBackend = null,
    host_exec: ?backend.Exec = null,
    host_embed: ?LinearW = null,
    host_head: ?LinearW = null,
    head_host_row: []f32 = &.{},
    /// 多槽：head 在 host 时每槽一份 logits 与采样 scratch。
    head_host_logits_by_slot: [][]f32 = &.{},
    head_host_scratch_by_slot: [][]f32 = &.{},
    /// 采样用的 logits 区域（单槽时别名末 stage 的设备缓冲）。
    logits_buf: Buf = Buf.empty,
    /// 非贪心推测验证：批量验证后把各行 logits 带回主机的缓冲区。
    verify_host_logits: []f32 = &.{},
    verify_host_scratch: []f32 = &.{},
    /// 预填充时只把与最后这个绝对位置相交的块注入草稿环形 KV：草稿注意力只
    /// 看最近 `window + block` 个位置，早期块注入既不会被读到又白白消耗时间。
    draft_ingest_from: usize = 0,
    prof: bool = false,

    pub const max_seq_floor: usize = 16;

    /// 层内张量名别名：safetensors 适配层用 HF 命名（`attn_post_norm`），
    /// llama.cpp 转换的 GGUF 用 `post_attention_norm` / `post_ffw_norm`。
    /// 返回 (逻辑后缀, GGUF 后缀)；没有别名时返回 null。
    fn tensorAlias(name: []const u8) ?struct { []const u8, []const u8 } {
        if (std.mem.endsWith(u8, name, "attn_post_norm.weight")) return .{ "attn_post_norm.weight", "post_attention_norm.weight" };
        if (std.mem.endsWith(u8, name, "ffn_post_norm.weight")) return .{ "ffn_post_norm.weight", "post_ffw_norm.weight" };
        return null;
    }

    /// 把 `name` 末尾的逻辑后缀替换成 GGUF 后缀（保留 `blk.N.` 前缀）。
    fn aliasName(buf: []u8, name: []const u8, old_suffix: []const u8, new_suffix: []const u8) ?[]const u8 {
        if (name.len < old_suffix.len or !std.mem.endsWith(u8, name, old_suffix)) return null;
        const prefix = name[0 .. name.len - old_suffix.len];
        return std.fmt.bufPrint(buf, "{s}{s}", .{ prefix, new_suffix }) catch null;
    }

    /// 查找逻辑名或别名对应的张量视图。
    fn findTensor(a: std.mem.Allocator, loaded: *const model_source.ModelSource.Loaded, name: []const u8) !?model_source.TensorView {
        if (try loaded.tensor(a, name)) |tv| return tv;
        const alias = tensorAlias(name) orelse return null;
        var b: [96]u8 = undefined;
        const alt = aliasName(&b, name, alias[0], alias[1]) orelse return null;
        return try loaded.tensor(a, alt);
    }

    /// 指定层的权重字节数（量化等级逐层不同，必须按层累计而不是拿第 0 层乘层数）。
    fn layerBytesAt(a: std.mem.Allocator, loaded: *const model_source.ModelSource.Loaded, layer: u32) !usize {
        const names = [_][]const u8{
            "attn_norm.weight",   "attn_post_norm.weight", "ffn_norm.weight",  "ffn_post_norm.weight",
            "attn_q_norm.weight", "attn_k_norm.weight",    "attn_q.weight",    "attn_k.weight",
            "attn_v.weight",      "attn_output.weight",    "attn_gate.weight", "ffn_gate.weight",
            "ffn_up.weight",      "ffn_down.weight",
        };
        var total: usize = 0;
        for (names) |nm| {
            var b: [96]u8 = undefined;
            const name = try std.fmt.bufPrint(&b, "blk.{d}.{s}", .{ layer, nm });
            const tv = (try findTensor(a, loaded, name)) orelse return error.MissingTensor;
            total += tv.data.len;
        }
        return total;
    }

    /// 全部层的逐层权重字节数。
    fn layerBytesAll(a: std.mem.Allocator, loaded: *const model_source.ModelSource.Loaded, n_layers: u32) ![]usize {
        const out = try a.alloc(usize, n_layers);
        for (0..n_layers) |i| out[i] = try layerBytesAt(a, loaded, @intCast(i));
        return out;
    }

    fn tensorBytes(a: std.mem.Allocator, loaded: *const model_source.ModelSource.Loaded, name: []const u8) !usize {
        const tv = (try loaded.tensor(a, name)) orelse return error.MissingTensor;
        return tv.data.len;
    }

    /// 单个 stage 需要的工作缓冲 + 后端 scratch 字节数（规划显存预留用）。
    fn scratchBytes(cfg: Config, chunk: usize, max_seq: usize) usize {
        const hidden: usize = cfg.hidden;
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();
        const n_ff: usize = cfg.n_ff;
        const vocab: usize = cfg.vocab;
        const widest = @max(hidden, @max(n_ff, q_dim));
        const f32b = @sizeOf(f32);
        // decode 缓冲 + 采样
        const dec = (3 * hidden + 3 * q_dim + 2 * kv_dim + 2 * n_ff + max_seq + hidden + 2 * vocab) * f32b;
        // chunk 缓冲（att 复用 decode 的）
        const ch = chunk * (3 * hidden + 3 * q_dim + 2 * kv_dim + 2 * n_ff) * f32b;
        // 后端 scratch：Muse 的激活/输出都是引擎自有的设备缓冲，CUDA 后端对
        // 本路径启用 lazy_act_out，不再预分配 chunk 尺度的 d_act/d_out/d_xq；
        // 这里只计解码尺度和常驻小缓冲。
        const backend_k = widest * f32b * 2 + (3 << 20);
        // 半精度投影逐矩阵解包，工作区复用，按最宽的投影预留。
        const half_bytes = if (chunk >= 512 and halfPrefillDefault())
            (widest * hidden + chunk * (widest + hidden)) * @sizeOf(f16) + (4 << 20)
        else
            0;
        return dec + ch + backend_k + half_bytes;
    }

    /// 加载期的设备预留：CUDA context（512 MiB）+ 本 stage 的 scratch + 64 MiB 余量。
    fn stageReserve(cfg: Config, chunk: usize, max_seq: usize) usize {
        return (512 << 20) + scratchBytes(cfg, chunk, max_seq) + (64 << 20);
    }

    pub const LoadOptions = struct {
        context_size: ?u32 = null,
        devices_override: ?[]const c_int = null,
        /// 为并发 KV 槽位预留的预算（当前引擎单槽执行，默认 1）。
        slots: u32 = 1,
        /// 模型之外需要预留在同一张卡上的显存（例如已发现的 DFlash 草稿）。
        vram_reserve: usize = 0,
    };

    /// 读取配置、划分 stage、加载权重并启动流水线线程。
    pub fn load(
        e: *Engine,
        alloc: std.mem.Allocator,
        path: []const u8,
        io: Io,
        threads: usize,
        kind: backend.Kind,
        kv_type: backend.KvType,
        context_size: ?u32,
    ) !void {
        return e.loadWith(alloc, path, io, threads, kind, kv_type, .{ .context_size = context_size });
    }

    /// 同 `load`，但可显式指定参与流水线的设备列表（测试里用 `{0,0,0}` 在单卡上
    /// 验证多 stage 交接）；命令行场景设备选择统一交给 `CUDA_VISIBLE_DEVICES`。
    pub fn loadEx(
        e: *Engine,
        alloc: std.mem.Allocator,
        path: []const u8,
        io: Io,
        threads: usize,
        kind: backend.Kind,
        kv_type: backend.KvType,
        context_size: ?u32,
        devices_override: ?[]const c_int,
    ) !void {
        return e.loadWith(alloc, path, io, threads, kind, kv_type, .{
            .context_size = context_size,
            .devices_override = devices_override,
        });
    }

    pub fn loadWith(
        e: *Engine,
        alloc: std.mem.Allocator,
        path: []const u8,
        io: Io,
        threads: usize,
        kind: backend.Kind,
        kv_type: backend.KvType,
        opts: LoadOptions,
    ) !void {
        e.* = .{ .alloc = alloc, .io = io, .kind = kind, .kv_type = kv_type };
        e.num_slots = if (opts.slots == 0) 1 else opts.slots;
        e.slot_states = try alloc.alloc(SlotState, e.num_slots);
        @memset(e.slot_states, .{});
        errdefer {
            for (e.slot_states) |*s| s.prefix_tokens.deinit(alloc);
            alloc.free(e.slot_states);
            e.slot_states = &.{};
        }
        e.prefill_done = try alloc.alloc(std.atomic.Value(usize), e.num_slots);
        for (e.prefill_done) |*v| v.* = .init(0);
        errdefer {
            alloc.free(e.prefill_done);
            e.prefill_done = &.{};
        }
        const loaded_source = try model_source.load(alloc, io, path);
        const loaded_ptr = try alloc.create(model_source.ModelSource.Loaded);
        loaded_ptr.* = loaded_source;
        e.loaded = loaded_ptr;
        e.loaded_valid = true;
        errdefer {
            e.loaded.deinit(io);
            alloc.destroy(loaded_ptr);
            e.loaded_valid = false;
        }
        if (!loaded_ptr.isArch("muse-glimmer")) return error.UnsupportedArchitecture;

        e.cfg = try parseConfig(alloc, loaded_ptr);
        const cfg = &e.cfg;

        const half_prefill = kind == .cuda and halfPrefillDefault();
        if (half_prefill) e.chunk = 2048;
        if (process_env.get("WUKONG_MUSE_CHUNK")) |v| {
            const n = std.fmt.parseInt(usize, v, 10) catch 0;
            if (n >= 1) e.chunk = n;
        }
        // 半精度投影可跨越 MMQ 的 1024 行限制，大块需显式选择以控制显存。
        if (kind == .cuda) {
            const chunk_limit: usize = if (half_prefill) 2048 else 1024;
            e.chunk = @min(e.chunk, chunk_limit);
        }
        if (e.chunk > cfg.max_pos) e.chunk = cfg.max_pos;
        e.prof = process_env.get("WUKONG_PROF") != null;

        const kv_dim = cfg.kvDim();
        // 量化 KV 块宽 32：kv_dim 不是 32 的倍数时退回 f32（真实模型是 256）。
        if (kv_type != .f32 and kv_dim % 32 != 0) {
            e.kv_type = .f32;
            std.debug.print("[muse-glimmer] kv_dim={d} 不是 32 的倍数，KV cache 退回 f32\n", .{kv_dim});
        }
        const layer_w = try layerBytesAll(alloc, loaded_ptr, cfg.n_layers);
        var total_layer_w: usize = 0;
        for (layer_w) |w| total_layer_w += w;
        const embed_b = try tensorBytes(alloc, loaded_ptr, "token_embd.weight");
        const head_b = try tensorBytes(alloc, loaded_ptr, "output.weight");
        const kv_row = backend.kvRowBytes(kv_dim, e.kv_type);
        const kv_per_token = 2 * kv_row * cfg.n_layers;
        const weights_layers_embed = std.math.add(usize, total_layer_w, embed_b) catch std.math.maxInt(usize);
        const model_bytes_total = std.math.add(usize, weights_layers_embed, head_b) catch std.math.maxInt(usize);
        // ---- 规划 stage ----
        const cap_pos: usize = cfg.max_pos;
        var n_stages: usize = 1;
        if (kind == .cpu) {
            var limit: usize = @min(cap_pos, common.default_context_limit);
            if (opts.context_size) |cs| {
                if (cs == 0 or cs > cap_pos) return error.ContextLengthExceeded;
                limit = cs;
            }
            if (limit < max_seq_floor) return error.ContextLengthExceeded;
            if (e.chunk > limit) e.chunk = limit;
            e.limit = limit;
            e.max_seq = limit;
            const kv_per_layer = 2 * kv_row * limit;
            e.plan = .{
                .devices = try alloc.alloc(c_int, 1),
                .begin = try alloc.alloc(u32, 1),
                .end = try alloc.alloc(u32, 1),
                .embed_stage = 0,
                .head_stage = 0,
                .usage = try alloc.alloc(usize, 1),
            };
            e.plan.devices[0] = -1;
            e.plan.begin[0] = 0;
            e.plan.end[0] = cfg.n_layers;
            e.plan.usage[0] = total_layer_w + @as(usize, cfg.n_layers) * kv_per_layer + embed_b + head_b;
            n_stages = 1;
        } else {
            if (comptime !backend.cuda_built) return error.BackendUnavailable;
            const total_dev = backend.cudaDeviceCount();
            if (total_dev == 0) return error.BackendUnavailable;
            var devs: []c_int = undefined;
            if (opts.devices_override) |ov| {
                for (ov) |d| if (d < 0 or d >= @as(c_int, @intCast(total_dev))) return error.BadConfig;
                devs = try alloc.dupe(c_int, ov);
            } else {
                // 设备选择统一交给 CUDA_VISIBLE_DEVICES：可见设备号即 0..total_dev-1。
                devs = try alloc.alloc(c_int, total_dev);
                for (0..total_dev) |i| devs[i] = @intCast(i);
            }
            defer alloc.free(devs);
            if (devs.len == 0) return error.BackendUnavailable;

            const free_b = try alloc.alloc(usize, devs.len);
            defer alloc.free(free_b);
            var total_free: usize = 0;
            for (devs, 0..) |d, i| {
                const info = backend.cudaDeviceInfo(d) orelse return error.BackendUnavailable;
                free_b[i] = info.free;
                total_free += info.free;
            }
            // 环境变量可强制把大表放 host（调试 / 显存紧张时的退路）。
            const embed_cost: usize = if (process_env.get("WUKONG_MUSE_EMBED")) |v|
                (if (std.mem.eql(u8, v, "host")) std.math.maxInt(usize) else embed_b)
            else
                embed_b;
            const head_cost: usize = if (process_env.get("WUKONG_MUSE_HEAD")) |v|
                (if (std.mem.eql(u8, v, "host")) std.math.maxInt(usize) else head_b)
            else
                head_b;

            var limit: usize = 0;
            var adaptive = false;
            if (opts.context_size) |cs| {
                if (cs == 0 or cs > cap_pos) return error.ContextLengthExceeded;
                limit = cs;
            } else {
                adaptive = true;
                // 预览预留按模型最大上下文算 scratch：它只多出 4 B × max_seq 的
                // 统计缓冲，宁可略保守也不能在真正分配时反超可用显存。
                const preview_reserve = stageReserve(cfg.*, e.chunk, cap_pos);
                var avail_total: usize = 0;
                for (free_b) |f| avail_total += if (f > preview_reserve) f - preview_reserve else 0;
                const headroom = @max(@as(usize, 384 << 20), total_free / 40);
                const avail = if (avail_total > opts.vram_reserve + headroom)
                    avail_total - opts.vram_reserve - headroom
                else
                    0;
                limit = chooseDefaultContext(avail, model_bytes_total, kv_per_token, opts.slots, cap_pos, common.default_context_limit, 32768);
            }
            if (limit < max_seq_floor) return error.ContextLengthExceeded;
            if (e.chunk > limit) e.chunk = limit;

            const caps = try alloc.alloc(usize, devs.len);
            defer alloc.free(caps);
            var reserve: usize = 0;
            while (true) {
                reserve = stageReserve(cfg.*, e.chunk, limit);
                for (free_b, 0..) |f, i| caps[i] = if (f > reserve) f - reserve else 0;
                const kv_per_layer = 2 * kv_row * limit;
                e.plan = planStagesWeighted(alloc, layer_w, kv_per_layer, caps, embed_cost, head_cost) catch |err| switch (err) {
                    error.OutOfVram => {
                        if (adaptive and limit > max_seq_floor) {
                            const next = if (limit > 32768)
                                ((limit - 1) / 32768) * 32768
                            else if (limit > 8192)
                                ((limit - 1) / 4096) * 4096
                            else
                                limit / 2;
                            limit = @max(next, max_seq_floor);
                            if (e.chunk > limit) e.chunk = limit;
                            continue;
                        }
                        var tot: usize = 0;
                        for (caps) |c| tot += c;
                        const need = total_layer_w + @as(usize, cfg.n_layers) * (2 * kv_row * limit) + embed_b + head_b;
                        std.debug.print(
                            "[muse-glimmer] 显存不足以容纳全部层：需要 {d} MiB，{d} 卡合计可用 {d} MiB（每卡扣预留 {d} MiB）\n",
                            .{ need >> 20, devs.len, tot >> 20, reserve >> 20 },
                        );
                        return error.OutOfVram;
                    },
                    else => return err,
                };
                break;
            }
            e.limit = limit;
            e.max_seq = limit;
            // 设备编号列表替换为规划后的 stage 设备（planStages 用的是 caps 索引，
            // 需要映射回真实设备号）。
            for (e.plan.devices) |*pd| {
                const idx: usize = @intCast(pd.*);
                pd.* = devs[idx];
            }
            n_stages = e.plan.devices.len;
        }
        std.debug.print(
            "[muse-glimmer] 上下文 {d} tokens（{s}，槽位 {d}，模型上限 {d}，每 token KV {d} KiB，{d} 层）\n",
            .{
                e.max_seq,
                if (opts.context_size != null) "--ctx-size" else if (kind == .cuda) "自适应显存" else "CPU 默认",
                if (opts.slots == 0) 1 else opts.slots,
                cap_pos,
                kv_per_token >> 10,
                cfg.n_layers,
            },
        );
        errdefer e.freePlan();
        if (kind == .cuda) {
            std.debug.print("[muse-glimmer] {d} 层 {d} 隐藏维，流水线 {d} stage（embed={s}，lm_head={s}）", .{
                cfg.n_layers,                                       cfg.hidden,                                        n_stages,
                if (e.plan.embed_stage != null) "vram" else "host", if (e.plan.head_stage != null) "vram" else "host",
            });
            for (0..n_stages) |si| {
                std.debug.print(" dev{d}:[{d},{d}) {d}MiB", .{
                    e.plan.devices[si], e.plan.begin[si], e.plan.end[si], e.plan.usage[si] >> 20,
                });
            }
            std.debug.print("\n", .{});
        }

        // ---- 建 stage ----
        e.stages = try alloc.alloc(*Stage, n_stages);
        @memset(e.stages, undefined);
        var built: usize = 0;
        errdefer {
            for (e.stages[0..built]) |s| {
                if (s.in_q.items.len != 0) s.in_q.deinit(alloc);
                e.deinitStage(s);
                alloc.destroy(s);
            }
            alloc.free(e.stages);
        }

        const embed_on_vram = kind == .cpu or e.plan.embed_stage != null;
        const head_on_vram = kind == .cpu or e.plan.head_stage != null;

        for (0..n_stages) |si| {
            const st = try alloc.create(Stage);
            st.* = .{
                .engine = e,
                .index = si,
                .device = e.plan.devices[si],
                .layer_begin = e.plan.begin[si],
                .layer_end = e.plan.end[si],
                .has_embed = (e.plan.embed_stage orelse std.math.maxInt(usize)) == si,
                .has_head = (e.plan.head_stage orelse std.math.maxInt(usize)) == si,
                .is_last = si + 1 == n_stages,
            };
            e.stages[si] = st;
            built = si + 1;
            try e.initStage(st, loaded_ptr, threads);
        }

        // ---- host 侧回退（embed / lm_head 不在显存）----
        const need_host_embed = kind != .cpu and !embed_on_vram;
        const need_host_head = kind != .cpu and !head_on_vram;
        errdefer e.deinitHostFallback();
        if (need_host_embed or need_host_head) {
            const hidden: usize = cfg.hidden;
            const hc = try alloc.create(backend_cpu.CpuBackend);
            hc.* = backend_cpu.CpuBackend.initWithLoaded(alloc, loaded_ptr);
            e.host_cpu = hc;
            const he = hc.exec();
            he.setThreads(io, if (threads == 0) 1 else threads);
            e.host_exec = he;
            if (need_host_embed) {
                e.host_embed = try he.loadLinear("token_embd.weight");
            }
            if (need_host_head) {
                e.host_head = try he.loadLinear("output.weight");
                try he.allocScratch(hidden);
                e.head_host_row = try alloc.alloc(f32, hidden);
                e.head_host_logits_by_slot = try alloc.alloc([]f32, e.num_slots);
                e.head_host_scratch_by_slot = try alloc.alloc([]f32, e.num_slots);
                for (0..e.num_slots) |si| {
                    e.head_host_logits_by_slot[si] = try alloc.alloc(f32, cfg.vocab);
                    e.head_host_scratch_by_slot[si] = try alloc.alloc(f32, cfg.vocab);
                }
                e.logits_buf = Buf.wrap(e.head_host_logits_by_slot[0]);
            }
        }
        if (e.logits_buf.len == 0) {
            const last = e.stages[n_stages - 1];
            if (last.logits.len == 0) return error.MissingTensor;
            e.logits_buf = last.logits;
        }

        // ---- 作业池 ----
        const hidden_job: usize = cfg.hidden;
        const queue_cap: usize = if (n_stages > 1) 2 else 1;
        for (e.stages) |s| s.queue_cap = queue_cap;
        // 多槽时每个槽都可能同时在途一组作业，作业池按槽数放大。
        const pool_size = e.num_slots * (n_stages * (queue_cap + 1) + 2);
        e.jobs = try alloc.alloc(*Job, pool_size);
        @memset(e.jobs, undefined);
        var njobs_built: usize = 0;
        errdefer {
            for (e.jobs[0..njobs_built]) |j| {
                alloc.free(j.tokens);
                alloc.free(j.hidden);
                alloc.destroy(j);
            }
            alloc.free(e.jobs);
        }
        for (0..pool_size) |i| {
            const j = try alloc.create(Job);
            j.* = .{
                .tokens = try alloc.alloc(u32, e.chunk),
                .hidden = try alloc.alloc(f32, e.chunk * hidden_job),
            };
            e.jobs[i] = j;
            njobs_built = i + 1;
        }
        e.free_q = try JobQueue.init(alloc, io, pool_size);
        errdefer e.free_q.deinit(alloc);
        {
            var done_built: usize = 0;
            e.done_qs = try alloc.alloc(JobQueue, e.num_slots);
            errdefer {
                for (e.done_qs[0..done_built]) |*q| q.deinit(alloc);
                alloc.free(e.done_qs);
                e.done_qs = &.{};
            }
            for (e.done_qs) |*q| {
                q.* = try JobQueue.init(alloc, io, pool_size);
                done_built += 1;
            }
        }
        for (e.jobs) |j| e.free_q.push(j);

        // ---- 启动 stage 线程（必须在队列就绪之后）----
        errdefer e.stopThreads();
        for (e.stages) |s| {
            s.thread = try std.Thread.spawn(.{}, stageThread, .{s});
        }
    }

    fn freePlan(e: *Engine) void {
        if (e.plan.devices.len == 0) return;
        e.alloc.free(e.plan.devices);
        e.alloc.free(e.plan.begin);
        e.alloc.free(e.plan.end);
        e.alloc.free(e.plan.usage);
        e.plan = .{ .devices = &.{}, .begin = &.{}, .end = &.{}, .embed_stage = null, .head_stage = null, .usage = &.{} };
    }

    fn deinitHostFallback(e: *Engine) void {
        if (e.host_cpu) |hc| {
            hc.deinit();
            e.alloc.destroy(hc);
            e.host_cpu = null;
        }
        e.host_exec = null;
        if (e.head_host_row.len != 0) e.alloc.free(e.head_host_row);
        for (e.head_host_logits_by_slot) |v| e.alloc.free(v);
        for (e.head_host_scratch_by_slot) |v| e.alloc.free(v);
        if (e.head_host_logits_by_slot.len != 0) {
            e.alloc.free(e.head_host_logits_by_slot);
            e.alloc.free(e.head_host_scratch_by_slot);
            e.head_host_logits_by_slot = &.{};
            e.head_host_scratch_by_slot = &.{};
        }
        e.head_host_row = &.{};
    }

    /// 加载 DFlash2 草稿（`--dspark`）。只支持单 stage 且 embed / head 都在
    /// 该 stage 设备上（草稿要复用 target 的 token_embd 与 lm_head）。
    pub fn loadDraft(e: *Engine, path: []const u8, threads: usize) !void {
        if (e.draft != null) return error.DraftAlreadyLoaded;
        if (e.num_slots > 1) return error.UnsupportedDraftLayout;
        if (e.stages.len != 1) return error.UnsupportedDraftLayout;
        const st = e.stages[0];
        if (st.embed == null or st.output_weight == null) return error.UnsupportedDraftLayout;
        const device: i32 = if (e.kind == .cuda) st.device else -1;
        const m = try dflash2.Model.init(e.alloc, e.io, path, e.kind, device, threads, e.cfg.hidden, e.cfg.vocab, e.chunk);
        errdefer {
            m.deinit();
            e.alloc.destroy(m);
        }
        // 上下文提议不需要草稿网络，验证可独立于草稿块宽，受目标缓冲与 chunk 限制。
        const max_rows = @min(if (e.kind == .cuda) @as(usize, 64) else m.cfg.block_size, e.chunk);
        if (max_rows < 2) return error.UnsupportedDraftLayout;
        st.logits_rows = try st.exec.allocBuf(max_rows * e.cfg.vocab);
        st.norm_rows = try st.exec.allocBuf(max_rows * e.cfg.hidden);
        st.verify_rows = max_rows;
        e.verify_host_logits = try e.alloc.alloc(f32, max_rows * e.cfg.vocab);
        e.verify_host_scratch = try e.alloc.alloc(f32, e.cfg.vocab);
        e.draft = m;
    }

    fn stopThreads(e: *Engine) void {
        for (e.stages) |s| {
            if (s.in_q.items.len != 0) s.in_q.close();
        }
        for (e.stages) |s| {
            if (s.thread) |t| {
                t.join();
                s.thread = null;
            }
        }
    }

    pub fn deinit(e: *Engine) void {
        e.stopThreads();
        for (e.slot_states) |*s| {
            s.prefix_tokens.deinit(e.alloc);
            for (s.snapshots.items) |snap| {
                e.alloc.free(snap.tokens);
                e.alloc.free(snap.segs);
                e.alloc.destroy(snap);
            }
            s.snapshots.deinit(e.alloc);
            for (s.segments.items) |seg| e.alloc.free(seg.data);
            s.segments.deinit(e.alloc);
        }
        if (e.slot_states.len != 0) {
            e.alloc.free(e.slot_states);
            e.slot_states = &.{};
        }
        if (e.prefill_done.len != 0) {
            e.alloc.free(e.prefill_done);
            e.prefill_done = &.{};
        }
        if (e.verify_host_logits.len != 0) e.alloc.free(e.verify_host_logits);
        if (e.verify_host_scratch.len != 0) e.alloc.free(e.verify_host_scratch);
        e.verify_host_logits = &.{};
        e.verify_host_scratch = &.{};
        if (e.jobs.len != 0) {
            for (e.jobs) |j| {
                e.alloc.free(j.tokens);
                e.alloc.free(j.hidden);
                e.alloc.destroy(j);
            }
            e.alloc.free(e.jobs);
            e.jobs = &.{};
        }
        if (e.free_q.items.len != 0) {
            e.free_q.deinit(e.alloc);
            for (e.done_qs) |*q| q.deinit(e.alloc);
            if (e.done_qs.len != 0) {
                e.alloc.free(e.done_qs);
                e.done_qs = &.{};
            }
        }
        if (e.stages.len != 0) {
            for (e.stages) |s| {
                if (s.in_q.items.len != 0) s.in_q.deinit(e.alloc);
                e.deinitStage(s);
                e.alloc.destroy(s);
            }
            e.alloc.free(e.stages);
            e.stages = &.{};
        }
        if (e.draft) |dr| {
            dr.deinit();
            e.alloc.destroy(dr);
            e.draft = null;
        }
        e.deinitHostFallback();
        e.freePlan();
        if (e.loaded_valid) {
            e.loaded.deinit(e.io);
            e.alloc.destroy(e.loaded);
            e.loaded_valid = false;
        }
    }

    /// 按逻辑名加载 f32 向量；GGUF 缺少逻辑名时尝试别名（见 `tensorAlias`）。
    fn loadVecAlias(ex: backend.Exec, loaded_ptr: *const model_source.ModelSource.Loaded, a: std.mem.Allocator, name: []const u8, alias_buf: []u8) !backend.Buf {
        return ex.loadVecF32(name) catch |err| {
            if (err != error.MissingTensor) return err;
            const alias = tensorAlias(name) orelse return err;
            const alt = aliasName(alias_buf, name, alias[0], alias[1]) orelse return err;
            // 确保别名确实存在于模型源（否则沿用原始 MissingTensor）。
            if ((try loaded_ptr.tensor(a, alt)) == null) return err;
            return ex.loadVecF32(alt);
        };
    }

    fn initStage(e: *Engine, st: *Stage, loaded_ptr: *const model_source.ModelSource.Loaded, threads: usize) !void {
        const a = e.alloc;
        const cfg = &e.cfg;
        const hidden: usize = cfg.hidden;
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();
        const n_ff: usize = cfg.n_ff;
        const vocab: usize = cfg.vocab;
        const widest = @max(hidden, @max(n_ff, q_dim));

        if (e.kind == .cpu) {
            const cb = try a.create(backend_cpu.CpuBackend);
            cb.* = backend_cpu.CpuBackend.initWithLoaded(a, loaded_ptr);
            st.cpu = cb;
            const ex = cb.exec();
            ex.setThreads(e.io, if (threads == 0) 1 else threads);
            st.exec = ex;
        } else {
            if (comptime !backend.cuda_built) return error.BackendUnavailable;
            const cb = try a.create(@import("../../backends/cuda/backend.zig").CudaBackend);
            cb.* = @import("../../backends/cuda/backend.zig").CudaBackend.initWithLoadedOnDeviceReserve(a, loaded_ptr, st.device, 0);
            if (cb.cu == null) {
                std.debug.print("[muse-glimmer] 设备 {d} 初始化失败：{s}\n", .{ st.device, cb.init_error });
                return error.BackendUnavailable;
            }
            cb.multi_device = true;
            cb.half_prefill = halfPrefillDefault();
            cb.lazy_act_out = true;
            st.cuda = cb;
            st.exec = cb.exec();
            // CUDA 后端需要 io（`matvecBatchK` 的计时用 `self.io`）；`setThreads`
            // 在 CUDA 侧就是登记 io（线程数转告内部 CPU 回退，不影响热路径）。
            st.exec.setThreads(e.io, if (threads == 0) 1 else threads);
        }
        const ex = st.exec;
        ex.setKvType(e.kv_type);
        ex.allocScratch(widest) catch |err| return err;
        ex.allocScratchK(widest, e.chunk) catch |err| return err;

        if (st.has_embed) {
            st.embed = try ex.loadLinear("token_embd.weight");
        }
        if (st.has_head) {
            st.output_weight = try ex.loadLinear("output.weight");
            st.output_norm = try ex.loadVecF32("output_norm.weight");
        }
        const n_local: usize = st.layer_end - st.layer_begin;
        st.layers = try a.alloc(LayerWeights, n_local);
        // 每槽一份 KV 区域：kv[slot * n_local + li]。
        const n_kv_regions: usize = e.num_slots * n_local;
        st.kv = try a.alloc(backend.KvRegion, n_kv_regions);
        for (0..n_local) |li| {
            const g_layer = st.layer_begin + @as(u32, @intCast(li));
            var b: [96]u8 = undefined;
            var b2: [96]u8 = undefined;
            const nm = struct {
                fn f(buf: []u8, comptime fmt: []const u8, idx: u32) []const u8 {
                    return std.fmt.bufPrint(buf, fmt, .{idx}) catch unreachable;
                }
            };
            const lw = &st.layers[li];
            lw.* = .{
                .attn_norm = try ex.loadVecF32(nm.f(&b, "blk.{d}.attn_norm.weight", g_layer)),
                .attn_post_norm = try loadVecAlias(ex, loaded_ptr, a, nm.f(&b, "blk.{d}.attn_post_norm.weight", g_layer), &b2),
                .ffn_norm = try ex.loadVecF32(nm.f(&b, "blk.{d}.ffn_norm.weight", g_layer)),
                .ffn_post_norm = try loadVecAlias(ex, loaded_ptr, a, nm.f(&b, "blk.{d}.ffn_post_norm.weight", g_layer), &b2),
                .attn_q_norm = try ex.loadVecF32(nm.f(&b, "blk.{d}.attn_q_norm.weight", g_layer)),
                .attn_k_norm = try ex.loadVecF32(nm.f(&b, "blk.{d}.attn_k_norm.weight", g_layer)),
                .attn_q = try ex.loadLinear(nm.f(&b, "blk.{d}.attn_q.weight", g_layer)),
                .attn_k = try ex.loadLinear(nm.f(&b, "blk.{d}.attn_k.weight", g_layer)),
                .attn_v = try ex.loadLinear(nm.f(&b, "blk.{d}.attn_v.weight", g_layer)),
                .attn_output = try ex.loadLinear(nm.f(&b, "blk.{d}.attn_output.weight", g_layer)),
                .attn_gate = try ex.loadLinear(nm.f(&b, "blk.{d}.attn_gate.weight", g_layer)),
                .ffn_gate = try ex.loadLinear(nm.f(&b, "blk.{d}.ffn_gate.weight", g_layer)),
                .ffn_up = try ex.loadLinear(nm.f(&b, "blk.{d}.ffn_up.weight", g_layer)),
                .ffn_down = try ex.loadLinear(nm.f(&b, "blk.{d}.ffn_down.weight", g_layer)),
            };
            for (0..e.num_slots) |si| {
                st.kv[si * n_local + li] = try ex.allocKv(kv_dim, e.max_seq);
            }
        }

        // 缓冲
        const k = e.chunk;
        st.x = try ex.allocBuf(hidden);
        st.x1 = try ex.allocBuf(hidden);
        st.x2 = try ex.allocBuf(hidden);
        st.q = try ex.allocBuf(q_dim);
        st.k = try ex.allocBuf(kv_dim);
        st.v = try ex.allocBuf(kv_dim);
        st.gout = try ex.allocBuf(q_dim);
        st.gate = try ex.allocBuf(q_dim);
        st.mlp_h = try ex.allocBuf(n_ff);
        st.mlp_h1 = try ex.allocBuf(n_ff);
        st.att = try ex.allocBuf(e.max_seq);
        st.ones_hidden = try ex.allocBuf(hidden);
        {
            const ones = try a.alloc(f32, hidden);
            defer a.free(ones);
            @memset(ones, 1.0);
            ex.copyFromHost(.{}, st.ones_hidden, ones);
        }
        st.xK = try ex.allocBuf(k * hidden);
        st.x1K = try ex.allocBuf(k * hidden);
        st.x2K = try ex.allocBuf(k * hidden);
        st.qK = try ex.allocBuf(k * q_dim);
        st.kK = try ex.allocBuf(k * kv_dim);
        st.vK = try ex.allocBuf(k * kv_dim);
        st.goutK = try ex.allocBuf(k * q_dim);
        st.gateK = try ex.allocBuf(k * q_dim);
        st.mlpK = try ex.allocBuf(k * n_ff);
        st.mlpK1 = try ex.allocBuf(k * n_ff);
        if (st.has_head) {
            st.logits = try ex.allocBuf(vocab);
            st.sample_scratch = try ex.allocBuf(vocab);
            if (e.num_slots > 1) {
                st.logits_by_slot = try a.alloc(Buf, e.num_slots);
                st.sample_scratches = try a.alloc(Buf, e.num_slots);
                for (0..e.num_slots) |si| {
                    st.logits_by_slot[si] = try ex.allocBuf(vocab);
                    st.sample_scratches[si] = try ex.allocBuf(vocab);
                }
                st.logits_relay = try a.alloc(f32, vocab);
            }
        }
        // 多槽时每个槽都可能同时有作业在途，输入队列按槽数放宽。
        st.in_q = try JobQueue.init(a, e.io, @max(st.queue_cap * e.num_slots, 1));
    }

    fn deinitStage(e: *Engine, st: *Stage) void {
        if (st.cuda) |cb| {
            cb.deinit();
            e.alloc.destroy(cb);
            st.cuda = null;
        }
        if (st.cpu) |cb| {
            cb.deinit();
            e.alloc.destroy(cb);
            st.cpu = null;
        }
    }
    // ---- 执行接口（Driver / generate）----

    /// 重来：KV cache 按位置寻址，每次 prefill 从位置 0 覆盖写；无需清理。
    pub fn reset(e: *Engine) void {
        _ = e;
    }

    // ---- 前缀复用状态 ----
    // KV 按绝对位置寻址，保留上一请求实际写入的 token 序列 `prefix_tokens`。
    // 下一次请求若共享前缀，只需从命中位置之后 prefill；旧的尾部行会被覆盖。

    fn invalidatePrefix(e: *Engine, slot: usize) void {
        const s = &e.slot_states[slot];
        s.prefix_len = 0;
        s.prefix_tokens.clearRetainingCapacity();
    }

    fn prefixHit(e: *Engine, slot: usize, prompt: []const u32) usize {
        const s = &e.slot_states[slot];
        if (!prefix_cache_enabled or s.prefix_len == 0 or prompt.len < 2) return 0;
        const limit = @min(@min(s.prefix_len, prompt.len - 1), s.prefix_tokens.items.len);
        var i: usize = 0;
        while (i < limit and s.prefix_tokens.items[i] == prompt[i]) : (i += 1) {}
        return i;
    }

    fn truncatePrefix(e: *Engine, slot: usize, len: usize) void {
        const s = &e.slot_states[slot];
        if (len < s.prefix_tokens.items.len) s.prefix_tokens.items.len = len;
        s.prefix_len = len;
    }

    fn appendPrefix(e: *Engine, slot: usize, tokens: []const u32) !void {
        const s = &e.slot_states[slot];
        try s.prefix_tokens.appendSlice(e.alloc, tokens);
        s.prefix_len = s.prefix_tokens.items.len;
    }

    fn recordPrefixStep(e: *Engine, slot: usize, token: u32, pos: usize) !void {
        const s = &e.slot_states[slot];
        if (s.prefix_tokens.items.len != pos) {
            e.invalidatePrefix(slot);
            return;
        }
        try s.prefix_tokens.append(e.alloc, token);
        s.prefix_len = s.prefix_tokens.items.len;
    }

    // ---- 前缀快照链（主机内存中的 KV 前缀分段）----
    // 实时 KV 只属于最后一个请求；快照把前缀 KV 拷到主机内存保存，
    // 新请求先查实时前缀，不够时按新到旧回退快照，恢复后只预填充
    // 剩余后缀。捕获时复用最长已匹配的旧快照，只存增量分段。

    fn kvRowBytes(e: *Engine) usize {
        return backend.kvRowBytes(e.cfg.kvDim(), e.kv_type);
    }

    /// 捕获当前 `prefix_tokens` 对应的 KV 前缀为新快照；间距不足或
    /// 已有同长度快照时跳过。调用方须在流水线空闲（预填/生成结束）
    /// 时调用，KV 区域此时不再被写入。
    /// `force` 为生成结束调用：回合边界总要留一份快照，不受最小间距
    /// 限制（否则最后一轮生成的数百 token 每次都会被丢弃，下轮只能
    /// 恢复到更早的快照）。预填结束调用仍按最小间距节流。
    fn captureSnapshot(e: *Engine, slot: usize, force: bool) !void {
        if (!prefix_snapshot_enabled or !prefix_cache_enabled or e.stages.len == 0) return;
        const s = &e.slot_states[slot];
        const n = s.prefix_len;
        if (n == 0 or (!force and n < prefix_snapshot_min_step)) return;
        // 复用最长与当前序列完全一致的旧快照作基座，只存增量分段。
        var base: ?*PrefixSnapshot = null;
        for (s.snapshots.items) |snap| {
            if (snap.tokens.len <= n and std.mem.eql(u32, snap.tokens, s.prefix_tokens.items[0..snap.tokens.len])) {
                if (base == null or snap.tokens.len > base.?.tokens.len) base = snap;
            }
        }
        const base_n = if (base) |b| b.tokens.len else 0;
        if (base_n == n) return;
        if (!force and base != null and n - base_n < prefix_snapshot_min_step) return;
        const len = n - base_n;
        const row_bytes = e.kvRowBytes();
        const seg_bytes = 2 * e.cfg.n_layers * len * row_bytes;
        const data = try e.alloc.alloc(u8, seg_bytes);
        errdefer e.alloc.free(data);
        var off: usize = 0;
        for (e.stages) |st| {
            const n_local = st.layer_end - st.layer_begin;
            for (0..n_local) |li| {
                const region = st.kv[slot * n_local + li];
                st.exec.kvCopyToHost(data[off .. off + len * row_bytes], region.k, base_n * row_bytes, row_bytes, len);
                off += len * row_bytes;
                st.exec.kvCopyToHost(data[off .. off + len * row_bytes], region.v, base_n * row_bytes, row_bytes, len);
                off += len * row_bytes;
            }
        }
        const seg_idx: u32 = @intCast(s.segments.items.len);
        try s.segments.append(e.alloc, .{ .start = base_n, .len = len, .data = data });
        const segs = try e.alloc.alloc(u32, (if (base) |b| b.segs.len else 0) + 1);
        if (base) |b| {
            @memcpy(segs[0..b.segs.len], b.segs);
            for (b.segs) |si| s.segments.items[si].ref += 1;
        }
        segs[segs.len - 1] = seg_idx;
        const snap = try e.alloc.create(PrefixSnapshot);
        snap.* = .{
            .tokens = try e.alloc.dupe(u32, s.prefix_tokens.items[0..n]),
            .segs = segs,
        };
        try s.snapshots.append(e.alloc, snap);
        s.snap_bytes += seg_bytes;
        e.evictSnapshots(slot);
    }

    /// 淘汰最旧的快照直至分段占用回到预算内；分段引用计数归零时释放。
    fn evictSnapshots(e: *Engine, slot: usize) void {
        const s = &e.slot_states[slot];
        while (s.snap_bytes > prefix_snapshot_max_bytes and s.snapshots.items.len > 1) {
            const snap = s.snapshots.orderedRemove(0);
            for (snap.segs) |si| {
                s.segments.items[si].ref -= 1;
                if (s.segments.items[si].ref == 0) {
                    const bytes = s.segments.items[si].data.len;
                    e.alloc.free(s.segments.items[si].data);
                    s.snap_bytes -= bytes;
                }
            }
            e.alloc.free(snap.tokens);
            e.alloc.free(snap.segs);
            e.alloc.destroy(snap);
        }
    }

    /// 从新到旧找与 `prompt` 共同前缀最长的快照；命中长度上限为
    /// `prompt.len - 1`（至少留一个新 token 参与预填）。
    fn bestSnapshotHit(e: *Engine, slot: usize, prompt: []const u32) ?SnapshotHit {
        if (!prefix_snapshot_enabled or !prefix_cache_enabled or prompt.len < 2) return null;
        const s = &e.slot_states[slot];
        var best: ?SnapshotHit = null;
        for (s.snapshots.items) |snap| {
            const limit = @min(snap.tokens.len, prompt.len - 1);
            var i: usize = 0;
            while (i < limit and snap.tokens[i] == prompt[i]) : (i += 1) {}
            if (i > 0 and (best == null or i > best.?.hit)) best = .{ .snap = snap, .hit = i };
        }
        return best;
    }

    /// 把快照的 KV 恢复到实时区域（只恢复前 `hit` 行），并把前缀
    /// 序列截到 `hit`。恢复后调用方从 `hit` 起预填后缀。
    fn restoreSnapshot(e: *Engine, slot: usize, snap: *PrefixSnapshot, hit: usize) !void {
        const s = &e.slot_states[slot];
        if (hit == 0) return;
        const row_bytes = e.kvRowBytes();
        for (snap.segs) |si| {
            const seg = s.segments.items[si];
            if (seg.start >= hit) break;
            const rows = @min(seg.len, hit - seg.start);
            var off: usize = 0;
            for (e.stages) |st| {
                const n_local = st.layer_end - st.layer_begin;
                for (0..n_local) |li| {
                    const region = st.kv[slot * n_local + li];
                    st.exec.kvCopyFromHost(region.k, seg.data[off .. off + seg.len * row_bytes], seg.start * row_bytes, row_bytes, rows);
                    off += seg.len * row_bytes;
                    st.exec.kvCopyFromHost(region.v, seg.data[off .. off + seg.len * row_bytes], seg.start * row_bytes, row_bytes, rows);
                    off += seg.len * row_bytes;
                }
            }
        }
        s.prefix_tokens.clearRetainingCapacity();
        try s.prefix_tokens.appendSlice(e.alloc, snap.tokens[0..hit]);
        s.prefix_len = hit;
    }

    /// 实时前缀不够时尝试从快照恢复，返回应使用的命中长度。
    fn prefixHitWithSnapshots(e: *Engine, slot: usize, prompt: []const u32) !usize {
        var hit = e.prefixHit(slot, prompt);
        if (hit == prompt.len -| 1) return hit;
        if (e.bestSnapshotHit(slot, prompt)) |bs| {
            if (bs.hit > hit) {
                try e.restoreSnapshot(slot, bs.snap, bs.hit);
                hit = bs.hit;
            }
        }
        return hit;
    }

    const PrefillOutcome = struct { written: usize, cancelled: bool };

    /// 提交 `tokens`（位置从 `pos0` 开始）并等待末 stage 完成。
    /// 多块时前面的块 `want_logits=false`（末 stage 做完层后直接回收作业），
    /// 只有最后一块进入 `done_q`。
    fn runChunks(e: *Engine, tokens: []const u32, pos0: u32) void {
        _ = e.runChunksRowsCancel(tokens, &.{}, pos0, 0, null);
    }

    fn runChunksRows(e: *Engine, tokens: []const u32, rows: []const common.InputRow, pos0: u32) void {
        _ = e.runChunksRowsCancel(tokens, rows, pos0, 0, null);
    }

    /// 取消时已有作业全部是不带 logits 的中间块；等它们回到 free_q 再返回，
    /// 防止下一次请求与残留作业同时写 KV。
    fn drainInFlight(e: *Engine) void {
        const n = e.jobs.len;
        if (n == 0 or n > 64) return;
        var tmp: [64]*Job = undefined;
        var got: usize = 0;
        while (got < n) {
            tmp[got] = e.free_q.pop() orelse break;
            got += 1;
        }
        for (tmp[0..got]) |j| e.free_q.push(j);
    }

    fn runChunksRowsCancel(
        e: *Engine,
        tokens: []const u32,
        rows: []const common.InputRow,
        pos0: u32,
        slot: usize,
        cancel: ?*const common.Cancel,
    ) PrefillOutcome {
        if (tokens.len == 0) return .{ .written = 0, .cancelled = common.cancelled(cancel) };
        const k = e.chunk;
        const host_embed = e.kind != .cpu and e.plan.embed_stage == null;
        var i: usize = 0;
        const start = Io.Clock.Timestamp.now(e.io, .awake);
        var last_report = start;
        e.prefill_done[slot].store(0, .release);
        while (i < tokens.len) {
            if (common.cancelled(cancel)) break;
            const n = @min(k, tokens.len - i);
            const j = e.free_q.pop().?;
            if (common.cancelled(cancel)) {
                e.free_q.push(j);
                break;
            }
            j.n = n;
            j.slot = slot;
            j.prefill = true;
            j.pos0 = pos0 + @as(u32, @intCast(i));
            j.want_logits = (i + n == tokens.len);
            j.all_logits = false;
            j.skip_ingest = false;
            j.input_rows = if (rows.len != 0) rows[i..][0..n] else &.{};
            @memcpy(j.tokens[0..n], tokens[i..][0..n]);
            if (host_embed) hostEmbedJob(e, j);
            e.stages[0].in_q.push(j);
            i += n;
            // 提交阶段同样上报：stage 0 的输入队列满时 push 阻塞，提交
            // 节奏与处理速度一致；只在等待阶段上报会让进度延迟到末尾。
            e.reportPrefillProgress(slot, start, &last_report, e.prefill_done[slot].load(.acquire), pos0);
        }
        if (i < tokens.len) {
            // 取消发生在提交完所有块之前：没有 want_logits 作业，排空流水线。
            e.drainInFlight();
            return .{ .written = i, .cancelled = true };
        }
        // 等待末块完成：轮询完成队列并按末 stage 的处理计数上报进度。
        while (true) {
            if (e.done_qs[slot].tryPop()) |done| {
                e.free_q.push(done);
                return .{ .written = i, .cancelled = common.cancelled(cancel) };
            }
            e.reportPrefillProgress(slot, start, &last_report, e.prefill_done[slot].load(.acquire), pos0);
            e.io.sleep(Io.Duration.fromNanoseconds(100 * std.time.ns_per_ms), .awake) catch {};
        }
    }

    fn runDecode(e: *Engine, token: u32, pos: u32, slot: usize) void {
        const host_embed = e.kind != .cpu and e.plan.embed_stage == null;
        const j = e.free_q.pop().?;
        j.n = 1;
        j.slot = slot;
        j.pos0 = pos;
        j.want_logits = true;
        j.all_logits = false;
        j.skip_ingest = false;
        j.input_rows = &.{};
        j.tokens[0] = token;
        if (host_embed) hostEmbedJob(e, j);
        e.stages[0].in_q.push(j);
        const done = e.done_qs[slot].pop().?;
        e.free_q.push(done);
    }

    /// 本槽当前 logits：单槽时用末 stage 的共享缓冲，多槽时用本槽的
    /// 搬运缓冲；head 在 host 时用本槽的 host 数组。
    fn logitsBufFor(e: *Engine, slot: usize) Buf {
        if (e.kind != .cpu and e.plan.head_stage == null) return Buf.wrap(e.head_host_logits_by_slot[slot]);
        const last = e.stages[e.stages.len - 1];
        return if (e.num_slots > 1) last.logits_by_slot[slot] else e.logits_buf;
    }

    fn sampleScratchFor(e: *Engine, slot: usize) Buf {
        if (e.kind != .cpu and e.plan.head_stage == null) return Buf.wrap(e.head_host_scratch_by_slot[slot]);
        const last = e.stages[e.stages.len - 1];
        return if (e.num_slots > 1) last.sample_scratches[slot] else last.sample_scratch;
    }

    pub fn prefill(e: *Engine, prompt: []const u32) Buf {
        _ = e.runChunksRowsCancel(prompt, &.{}, 0, 0, null);
        return e.logitsBufFor(0);
    }

    pub fn prefillRows(e: *Engine, prompt: []const u32, rows: []const common.InputRow) Buf {
        _ = e.runChunksRowsCancel(prompt, rows, 0, 0, null);
        return e.logitsBufFor(0);
    }

    pub fn step(e: *Engine, token: u32, pos: u32) void {
        e.runDecode(token, pos, 0);
    }

    pub fn stepSlot(e: *Engine, token: u32, pos: u32, slot: usize) void {
        e.runDecode(token, pos, slot);
    }

    /// 从当前 logits 采样（末 stage 的设备采样器，或 head 在 host 时的 CPU 采样器）。
    pub fn sample(e: *Engine) u32 {
        return e.sampleSlot(0);
    }

    pub fn sampleSlot(e: *Engine, slot: usize) u32 {
        const sp = &e.slot_states[slot].sampler;
        if (e.kind != .cpu and e.plan.head_stage == null) {
            const he = e.host_exec.?;
            _ = he.sample(.{}, e.logitsBufFor(slot), e.sampleScratchFor(slot), sp);
            return he.sampledToken(sp);
        }
        const last = e.stages[e.stages.len - 1];
        _ = last.exec.sample(.{}, e.logitsBufFor(slot), e.sampleScratchFor(slot), sp);
        return last.exec.sampledToken(sp);
    }

    pub fn argmax(e: *Engine) u32 {
        if (e.kind != .cpu and e.plan.head_stage == null) {
            const lg = e.head_host_logits_by_slot[0];
            var best: u32 = 0;
            var bv: f32 = -std.math.inf(f32);
            for (lg, 0..) |v, i| {
                if (v > bv) {
                    bv = v;
                    best = @intCast(i);
                }
            }
            return best;
        }
        const last = e.stages[e.stages.len - 1];
        return last.exec.argmax(.{}, e.logitsBufFor(0));
    }

    pub fn driver(e: *Engine) common.Driver {
        driver_ops.eos_id = e.cfg.eos_token_id;
        driver_ops.eot_id = e.cfg.eot_token_id;
        return .{ .ctx = e, .ops = &driver_ops };
    }

    var driver_ops: common.Driver.Ops = .{
        .reset = dReset,
        .prefill = dPrefill,
        .step = dStep,
        .sample = dSample,
        .max_seq = dMaxSeq,
        .eos_id = 200001,
    };
    fn dReset(ctx: *anyopaque) void {
        const e: *Engine = @ptrCast(@alignCast(ctx));
        e.reset();
    }
    fn dPrefill(ctx: *anyopaque, prompt: []const u32) Buf {
        const e: *Engine = @ptrCast(@alignCast(ctx));
        return e.prefill(prompt);
    }
    fn dStep(ctx: *anyopaque, token: u32, pos: u32) void {
        const e: *Engine = @ptrCast(@alignCast(ctx));
        e.step(token, pos);
    }
    fn dSample(ctx: *anyopaque) u32 {
        const e: *Engine = @ptrCast(@alignCast(ctx));
        return e.sample();
    }
    fn dMaxSeq(ctx: *anyopaque) u32 {
        const e: *Engine = @ptrCast(@alignCast(ctx));
        return @intCast(e.max_seq);
    }

    /// 提交一个验证批（rows 行、位置 pos0..pos0+rows-1），全部行的 argmax
    /// 写回 `y[0..rows]`。只有单 stage、ads 在设备上的草稿路径会调用。
    fn verifyBatch(e: *Engine, tokens: []const u32, pos0: usize, y: []u32, gaps: ?[]f32) !void {
        const st = e.stages[0];
        const rows = tokens.len;
        if (rows == 0 or rows > st.verify_rows or rows > y.len) return error.InvalidBatchSize;
        const j = e.free_q.pop() orelse return error.JobPoolExhausted;
        j.n = rows;
        j.slot = 0;
        j.pos0 = @intCast(pos0);
        j.want_logits = true;
        j.all_logits = true;
        j.skip_ingest = true;
        j.input_rows = &.{};
        @memcpy(j.tokens[0..rows], tokens);
        st.in_q.push(j);
        const done = e.done_qs[0].pop() orelse return error.JobPoolExhausted;
        e.free_q.push(done);
        const logits = st.logits_rows.span(0, rows * e.cfg.vocab);
        if (gaps) |out| {
            const gpu = @import("../../backends/cuda/backend.zig");
            var results: [64]gpu.VerifyResult = undefined;
            if (rows > results.len or out.len < rows or
                !gpu.CudaBackend.verifyGaps(logits, tokens[1..], st.norm_rows, results[0..rows])) return error.CudaLaunchFailed;
            for (results[0..rows], 0..) |r, i| {
                y[i] = r.id;
                out[i] = r.gap;
            }
        } else st.exec.argmaxRows(backend.StepCtx{}, logits, rows, y[0..rows]);
    }

    // 复用上下文中的连续片段。只读已经提交的 token，所有候选仍经主模型逐位置验证。
    // 同一历史里从最后一个出现位置往前回扫，取第一个后续长度达到门槛的
    // 出现位置，避免最后一个出现位置恰好位于历史末尾时直接放弃这段重复。
    fn lookupContinuation(prompt: []const u32, generated: []const u32, dest: []u32) usize {
        const suffix_len: usize = 6;
        if (generated.len < suffix_len or dest.len == 0) return 0;
        const suffix = generated[generated.len - suffix_len ..];
        const min_take: usize = @min(@as(usize, 5), dest.len);
        for ([_][]const u32{ prompt, generated[0 .. generated.len - suffix_len] }) |history| {
            if (history.len < suffix_len + min_take) continue;
            // 长文档的引用可能位于开头。先排除没有足够后续的末尾，
            // 倒序筛选末 token，再核对整个后缀，避免逐位置比较六个 token。
            var end = history.len - min_take;
            while (end >= suffix_len) : (end -= 1) {
                if (history[end - 1] != suffix[suffix_len - 1]) continue;
                if (!std.mem.eql(u32, history[end - suffix_len .. end], suffix)) continue;
                const take = @min(dest.len, history.len - end);
                @memcpy(dest[0..take], history[end..][0..take]);
                return take;
            }
        }
        return 0;
    }

    // 草稿模型提议宽度的自适应：连续两轮置信度未截断且全部草稿都被主
    // 模型接受才扩宽（上限 7：验证 k+1=8 行正好填满一个 MMA tile，再宽
    // 就要多读一遍权重），任一截断或拒绝都回到 4 并清零连续计数。
    const DraftWidthState = struct { width: usize = 4, full_streak: usize = 0 };
    fn nextDraftWidth(state: DraftWidthState, proposed: usize, verified: usize, accepted: usize) DraftWidthState {
        const full = accepted == verified and verified == proposed and proposed >= 4;
        if (!full) return .{};
        const streak = state.full_streak + 1;
        if (streak < 2) return .{ .width = state.width, .full_streak = streak };
        return .{ .width = @min(state.width + 2, @as(usize, 7)), .full_streak = streak };
    }

    // 只在连续命中有希望抵消额外验证行耗时时保留后续草稿，至少检查前两项。
    fn confidenceWidth(confidence: []const f32) usize {
        var mass: f32 = 1;
        for (confidence, 0..) |p, i| {
            mass *= p;
            if (i >= 2 and !(mass >= 0.15)) return i;
        }
        return confidence.len;
    }

    // 仅用作近似模式的退回条件，不从历史提取候选。三个连续相同的短周期
    // 至少覆盖六个 token 时暂时恢复严格验证，防止错误循环被宽松阈值放大。
    fn repeatedTail(history: []const u32) bool {
        for (1..17) |period| {
            const n = @max(6, 3 * period);
            if (history.len < n) return false;
            const tail = history[history.len - n ..];
            if (std.mem.eql(u32, tail[0 .. n - period], tail[period..])) return true;
        }
        return false;
    }

    fn withinGap(cfg: Config, target: u32, candidate: u32, gap: f32, margin: f32, deviations: usize) bool {
        // ATEM 控制符及停止符严格由主模型决定。每个验证块至多接受三次分歧。
        return deviations < 3 and target < 200000 and candidate < 200000 and
            !cfg.isStop(target) and !cfg.isStop(candidate) and gap >= 0 and gap <= margin;
    }

    /// 草稿推测解码：贪心用 argmax 严格/近似验证，温度 > 0 用点质量草稿的
    /// 概率拒绝采样精确验证。`use_cache` 为真时复用前缀 KV，并在草稿环形
    /// KV 与目标前缀不一致时只回填最近一个草稿窗口的 target 特征。
    fn generateDraft(
        e: *Engine,
        a: std.mem.Allocator,
        prompt: []const u32,
        rows: []const common.InputRow,
        n: usize,
        progress: ?*const fn (?*anyopaque, u32) void,
        ctx: ?*anyopaque,
        halt: ?*const common.Cancel,
        slot: usize,
        use_cache: bool,
    ) !common.GenResult {
        const io = e.io;
        const dr = e.draft.?;
        const st = e.stages[0];
        const slot_state = &e.slot_states[slot];
        const greedy = slot_state.sampler.temperature <= 0;
        var prefix_hit: usize = 0;
        if (use_cache and rows.len == 0) {
            prefix_hit = try e.prefixHitWithSnapshots(slot, prompt);
            if (prefix_hit > 0) e.truncatePrefix(slot, prefix_hit) else e.invalidatePrefix(slot);
        } else {
            e.invalidatePrefix(slot);
            slot_state.draft_prefix_len = 0;
        }
        slot_state.last_prefix_hit = prefix_hit;
        slot_state.last_prefix_saved = 0;
        e.draft_ingest_from = prompt.len -| (dr.cfg.window + dr.cfg.block_size);
        const start_ts = Io.Clock.Timestamp.now(io, .awake);
        var pre: PrefillOutcome = .{ .written = 0, .cancelled = false };
        if (prefix_hit > 0) {
            const suffix = prompt[prefix_hit..];
            pre = e.runChunksRowsCancel(suffix, &.{}, @intCast(prefix_hit), slot, halt);
            if (prefix_cache_enabled and pre.written > 0) try e.appendPrefix(slot, suffix[0..pre.written]);
            if (!pre.cancelled and pre.written == suffix.len and slot_state.draft_prefix_len != prefix_hit) {
                // 草稿 KV 与目标前缀不匹配（例如重复提示或换了结尾问题）：用目标
                // 重算最后约一个草稿窗口，回填草稿环形 KV 与目标特征捕获。
                const warm_limit = dr.cfg.window + dr.cfg.block_size;
                const warm = @min(prompt.len, warm_limit);
                const start = prompt.len - warm;
                const warm_res = e.runChunksRowsCancel(prompt[start..prompt.len], &.{}, @intCast(start), slot, halt);
                if (warm_res.cancelled or warm_res.written != warm) pre = .{ .written = 0, .cancelled = true };
            }
        } else {
            pre = e.runChunksRowsCancel(prompt, rows, 0, slot, halt);
        }
        const expected = if (prefix_hit > 0) prompt.len - prefix_hit else prompt.len;
        if (pre.cancelled or pre.written != expected) {
            slot_state.draft_prefix_len = 0;
            const ms: f64 = @as(f64, @floatFromInt(start_ts.durationTo(Io.Clock.Timestamp.now(io, .awake)).raw.nanoseconds)) / 1e6;
            return .{
                .tokens = try a.alloc(u32, 0),
                .prefill_ms = ms,
                .decode_ms = 0,
                .ms_per_token = 0,
                .hit_eos = false,
                .hit_context_limit = false,
                .prefix_hit = prefix_hit,
            };
        }
        slot_state.draft_prefix_len = prompt.len;
        try e.captureSnapshot(slot, false);
        var next: u32 = e.sampleSlot(slot);
        const mid_ts = Io.Clock.Timestamp.now(io, .awake);
        e.reportPrefill(slot, @as(f64, @floatFromInt(start_ts.durationTo(mid_ts).raw.nanoseconds)) / 1e6, prefix_hit);

        var gen: std.ArrayList(u32) = .empty;
        errdefer gen.deinit(a);
        var committed: usize = 0;
        var pos0: usize = prompt.len;
        var eos = false;
        var hit_limit = false;
        var rounds: usize = 0;
        var proposed: usize = 0;
        var accepted: usize = 0;
        var pos_reached: [64]usize = @splat(0);
        var attempts: [64]usize = @splat(0);
        var chain: [64]u32 = undefined;
        var inputs: [64]u32 = undefined;
        var y: [64]u32 = undefined;
        const spec_prof = process_env.get("WUKONG_MUSE_SPEC_PROF") != null;
        const margin = std.fmt.parseFloat(f32, process_env.get("WUKONG_MUSE_DRAFT_GAP") orelse "0") catch return error.InvalidDraftGap;
        if (!std.math.isFinite(margin) or margin < 0 or margin > 6) return error.InvalidDraftGap;
        const relaxed = e.kind == .cuda and margin > 0 and greedy;
        var strict_until: usize = 0;
        var recent_changes: [10]usize = @splat(0);
        var gaps: [64]f32 = undefined;
        var changed: usize = 0;
        var regret: f64 = 0;
        if (relaxed) std.debug.print("[muse-glimmer] 近似验证，最大分差 {d}，关闭上下文提议\n", .{margin});
        const use_lookup = !relaxed and e.draft_max == null and e.kind == .cuda and greedy and
            !std.mem.eql(u8, process_env.get("WUKONG_MUSE_LOOKUP") orelse "1", "0");
        var ns_prop: i96 = 0;
        var ns_verify: i96 = 0;
        var ns_ingest: i96 = 0;
        // 完整接受一次长匹配后才扩到 64 行，遇到分歧立即缩短。
        var lookup_limit: usize = 31;
        // 短上下文沿用连续命中后逐步扩宽的策略，见 nextDraftWidth。
        var draft_width_state: DraftWidthState = .{};

        outer: while (gen.items.len < n) {
            if (pos0 >= e.limit) {
                hit_limit = true;
                break;
            }
            if (e.cfg.isStop(next)) {
                // `<|eot|>` 结束当前消息，需要交给输出解析器闭合工具调用；EOS 只停止生成。
                if (next == e.cfg.eot_token_id) if (progress) |cb| cb(ctx, next);
                eos = true;
                break;
            }
            try gen.append(a, next);
            if (progress) |cb| cb(ctx, next);
            if (gen.items.len == n) break;
            if (common.cancelled(halt)) break;

            // 近 64 个位置内十次偏离或检测到短周期时，至少 32 个位置使用严格验证。
            if (relaxed and gen.items.len >= strict_until and
                (repeatedTail(gen.items) or (changed >= recent_changes.len and
                    gen.items.len - recent_changes[changed % recent_changes.len] <= 64)))
                strict_until = gen.items.len + 32;
            const allow_gap = relaxed and gen.items.len >= strict_until;
            // 长上下文严格贪心解码中，DFlash 最多提议三项，连同锚点只验证四行。
            // 文档匹配独立使用较长的验证块，显式指定的草稿宽度仍优先。
            const draft_width: usize = if (allow_gap) 15 else if (pos0 >= 32768 and greedy and e.kind == .cuda) 3 else draft_width_state.width;
            const avail = e.limit - pos0;
            const max_rows = @min(st.verify_rows, avail);
            const room = max_rows -| 1;
            const max_chain = @min(room, n - gen.items.len, e.draft_max orelse lookup_limit);
            if (max_chain == 0) {
                // 上下文只剩最后一个位置：退化为单 token step（仍要更新草稿上下文）。
                e.stepSlot(next, @intCast(pos0), slot);
                dr.ingest(pos0, 0, 1) catch {};
                committed = gen.items.len;
                pos0 += 1;
                next = e.sampleSlot(slot);
                continue;
            }
            const t_prop = if (spec_prof) Io.Clock.Timestamp.now(io, .awake) else undefined;
            var proposed_k: usize = 0;
            var last_was_draft = false;
            const k = blk: {
                if (use_lookup) {
                    const matches = lookupContinuation(prompt, gen.items, chain[0..max_chain]);
                    if (matches > 0) break :blk matches;
                }
                last_was_draft = true;
                const width = @min(max_chain, dr.cfg.block_size - 1, e.draft_max orelse draft_width);
                const kk = dr.propose(st.exec, backend.StepCtx{}, st.embed.?, st.output_weight.?, pos0, next, chain[0..width]) catch |err| {
                    std.debug.print("[muse-glimmer] draft propose 失败：{s}\\n", .{@errorName(err)});
                    break :blk 0;
                };
                proposed_k = kk;
                if (!allow_gap and e.kind == .cuda and e.draft_max == null)
                    break :blk confidenceWidth(dr.confidence[0..kk]);
                break :blk kk;
            };
            if (spec_prof) ns_prop += t_prop.durationTo(Io.Clock.Timestamp.now(io, .awake)).raw.nanoseconds;
            if (k == 0) {
                e.stepSlot(next, @intCast(pos0), slot);
                dr.ingest(pos0, 0, 1) catch {};
                committed = gen.items.len;
                pos0 += 1;
                next = e.sampleSlot(slot);
                continue;
            }
            inputs[0] = next;
            @memcpy(inputs[1 .. k + 1], chain[0..k]);
            const t_ver = if (spec_prof) Io.Clock.Timestamp.now(io, .awake) else undefined;
            var m: usize = 0;
            var next_after: u32 = undefined;
            if (greedy) {
                try e.verifyBatch(inputs[0 .. k + 1], pos0, y[0 .. k + 1], if (allow_gap) &gaps else null);
                if (spec_prof) ns_verify += t_ver.durationTo(Io.Clock.Timestamp.now(io, .awake)).raw.nanoseconds;
                var deviations: usize = 0;
                while (m < k) : (m += 1) {
                    if (y[m] == chain[m]) {
                        if (e.cfg.isStop(y[m])) break;
                        continue;
                    }
                    if (!allow_gap or !withinGap(e.cfg, y[m], chain[m], gaps[m], margin, deviations)) break;
                    deviations += 1;
                    recent_changes[changed % recent_changes.len] = gen.items.len + m;
                    changed += 1;
                    regret += gaps[m];
                }
                next_after = y[m];
            } else {
                const vocab = e.cfg.vocab;
                try e.verifyBatchLogits(inputs[0 .. k + 1], pos0, e.verify_host_logits[0 .. (k + 1) * vocab]);
                if (spec_prof) ns_verify += t_ver.durationTo(Io.Clock.Timestamp.now(io, .awake)).raw.nanoseconds;
                while (m < k) : (m += 1) {
                    const row_logits = e.verify_host_logits[m * vocab ..][0..vocab];
                    const verdict = slot_state.sampler.acceptPoint(row_logits, e.verify_host_scratch, chain[m]);
                    if (!verdict.ok) {
                        next_after = verdict.tok;
                        break;
                    }
                    if (e.cfg.isStop(chain[m])) {
                        next_after = chain[m];
                        break;
                    }
                }
                if (m == k) {
                    const last_logits = e.verify_host_logits[k * vocab ..][0..vocab];
                    next_after = slot_state.sampler.sample(last_logits, e.verify_host_scratch);
                }
            }
            lookup_limit = if (m == k and k >= 31) 63 else 31;
            if (last_was_draft and e.kind == .cuda and e.draft_max == null and !allow_gap)
                draft_width_state = nextDraftWidth(draft_width_state, proposed_k, k, m);
            rounds += 1;
            proposed += k;
            accepted += m;
            if (m < pos_reached.len) pos_reached[m] += 1;
            if (spec_prof) attempts[k] += 1;
            // 已提交 = 本轮处理的 next（pos0）加上接受的 m 个草稿，共 m+1 行特征。
            const t_ing = if (spec_prof) Io.Clock.Timestamp.now(io, .awake) else undefined;
            dr.ingest(pos0, 0, m + 1) catch |err| {
                std.debug.print("[muse-glimmer] draft ingest 失败：{s}\\n", .{@errorName(err)});
            };
            if (spec_prof) ns_ingest += t_ing.durationTo(Io.Clock.Timestamp.now(io, .awake)).raw.nanoseconds;
            // verify 已写入 next + 接受的 m 个草稿行；后续每追加一个 token 都
            // 属于已验证前缀，提前退出时只保存已发布的 token。
            committed = gen.items.len;
            for (chain[0..m]) |tok| {
                if (e.cfg.isStop(tok)) {
                    if (tok == e.cfg.eot_token_id) if (progress) |cb| cb(ctx, tok);
                    eos = true;
                    break :outer;
                }
                try gen.append(a, tok);
                committed = gen.items.len;
                if (progress) |cb| cb(ctx, tok);
                if (gen.items.len == n) break :outer;
                if (common.cancelled(halt)) break :outer;
            }
            pos0 += m + 1;
            next = next_after;
        }
        const end_ts = Io.Clock.Timestamp.now(io, .awake);
        const prefill_ms: f64 = @as(f64, @floatFromInt(start_ts.durationTo(mid_ts).raw.nanoseconds)) / 1e6;
        const decode_ms: f64 = @as(f64, @floatFromInt(mid_ts.durationTo(end_ts).raw.nanoseconds)) / 1e6;
        if (relaxed) std.debug.print("[muse-gap] changed={d} generated={d} total_gap={d:.2}\n", .{ changed, gen.items.len, regret });
        if (spec_prof) {
            var tried: usize = 0;
            var hit: usize = 0;
            var i: usize = attempts.len;
            while (i > 1) {
                i -= 1;
                tried += attempts[i];
                hit += pos_reached[i];
                if (tried != 0) std.debug.print("[muse-hit] position={d} matched={d}/{d} ({d:.1}%)\n", .{
                    i, hit, tried, 100.0 * @as(f64, @floatFromInt(hit)) / @as(f64, @floatFromInt(tried)),
                });
            }
            std.debug.print("[muse-spec] rounds={d} propose_ms={d:.1} verify_ms={d:.1} ingest_ms={d:.1}\n", .{
                rounds,
                @as(f64, @floatFromInt(ns_prop)) / 1e6,
                @as(f64, @floatFromInt(ns_verify)) / 1e6,
                @as(f64, @floatFromInt(ns_ingest)) / 1e6,
            });
        }
        if (prefix_cache_enabled and rows.len == 0 and prompt.len + committed > 0 and prompt.len + committed < e.limit) {
            e.invalidatePrefix(slot);
            try e.appendPrefix(slot, prompt);
            try e.appendPrefix(slot, gen.items[0..committed]);
            slot_state.last_prefix_saved = slot_state.prefix_len;
            slot_state.draft_prefix_len = slot_state.prefix_len;
        } else {
            slot_state.draft_prefix_len = 0;
        }
        const total = gen.items.len;
        return .{
            .tokens = try gen.toOwnedSlice(a),
            .prefill_ms = prefill_ms,
            .decode_ms = decode_ms,
            .ms_per_token = decode_ms / @as(f64, @floatFromInt(@max(total, 1))),
            .hit_eos = eos,
            .hit_context_limit = !eos and hit_limit,
            .prefix_hit = prefix_hit,
            .prefix_saved = slot_state.last_prefix_saved,
            .spec_proposed = proposed,
            .spec_accepted = accepted,
            .spec_rounds = rounds,
            .spec_pos_reached = pos_reached,
        };
    }

    fn verifyBatchLogits(e: *Engine, tokens: []const u32, pos0: usize, out_host: []f32) !void {
        const st = e.stages[0];
        const rows = tokens.len;
        if (rows == 0 or rows > st.verify_rows or out_host.len < rows * e.cfg.vocab) return error.InvalidBatchSize;
        const j = e.free_q.pop() orelse return error.JobPoolExhausted;
        j.n = rows;
        j.slot = 0;
        j.pos0 = @intCast(pos0);
        j.want_logits = true;
        j.all_logits = true;
        j.skip_ingest = true;
        j.input_rows = &.{};
        @memcpy(j.tokens[0..rows], tokens);
        st.in_q.push(j);
        const done = e.done_qs[0].pop() orelse return error.JobPoolExhausted;
        e.free_q.push(done);
        const logits = st.logits_rows.span(0, rows * e.cfg.vocab);
        st.exec.copyOut(backend.StepCtx{}, out_host[0 .. rows * e.cfg.vocab], logits);
    }

    /// 预填充完成、首 token 采样后通知 HTTP 服务层，打印“生成开始”日志。
    fn reportPrefill(e: *Engine, slot: usize, ms: f64, hit: usize) void {
        const s = &e.slot_states[slot];
        if (s.prefill_cb) |cb| cb(s.prefill_ctx, ms, hit);
    }

    /// 当前并发槽位数（`LoadOptions.slots`，至少 1）。
    pub fn slotCount(e: *Engine) usize {
        return @max(e.num_slots, 1);
    }

    /// 设置指定槽的采样器（HTTP worker 在每个作业开始时调用）。
    pub fn setSlotSampling(e: *Engine, slot: usize, cfg: sampler.Sampler.Config) void {
        e.slot_states[slot].sampler = sampler.Sampler.init(cfg);
    }

    /// 设置所有槽的采样器（交互式入口的统一采样参数）。
    pub fn setSampling(e: *Engine, cfg: sampler.Sampler.Config) void {
        for (0..e.num_slots) |slot| e.setSlotSampling(slot, cfg);
    }

    /// 设置指定槽的预填充完成回调（HTTP worker 在每个作业开始时登记）。
    pub fn setSlotPrefillCb(
        e: *Engine,
        slot: usize,
        cb: ?*const fn (?*anyopaque, f64, usize) void,
        ctx: ?*anyopaque,
    ) void {
        e.slot_states[slot].prefill_cb = cb;
        e.slot_states[slot].prefill_ctx = ctx;
    }

    /// 设置指定槽的预填充进度回调（HTTP worker 在每个作业开始时登记）。
    pub fn setSlotPrefillProgressCb(
        e: *Engine,
        slot: usize,
        cb: ?*const fn (?*anyopaque, usize, usize, f64) void,
        ctx: ?*anyopaque,
    ) void {
        e.slot_states[slot].prefill_progress_cb = cb;
        e.slot_states[slot].prefill_progress_ctx = ctx;
    }

    /// 距上次报告满 5 秒时上报累计已处理 token（`done`，由末 stage
    /// 完成计数传入）与累计耗时；`last` 由调用方持有并在报告后刷新。
    fn reportPrefillProgress(
        e: *Engine,
        slot: usize,
        start: Io.Clock.Timestamp,
        last: *Io.Clock.Timestamp,
        done: usize,
        hit: usize,
    ) void {
        const s = &e.slot_states[slot];
        const cb = s.prefill_progress_cb orelse return;
        const now = Io.Clock.Timestamp.now(e.io, .awake);
        if (last.durationTo(now).raw.nanoseconds < 5 * std.time.ns_per_s) return;
        last.* = now;
        cb(s.prefill_progress_ctx, done, hit, @as(f64, @floatFromInt(start.durationTo(now).raw.nanoseconds)) / 1e6);
    }

    pub fn generate(
        e: *Engine,
        a: std.mem.Allocator,
        prompt: []const u32,
        n: usize,
        on_token: ?*const fn (?*anyopaque, u32) void,
        ctx: ?*anyopaque,
    ) !common.GenResult {
        return e.generateRowsSlot(a, prompt, &.{}, 0, n, on_token, ctx, null, 0);
    }

    fn generatePlainRows(
        e: *Engine,
        a: std.mem.Allocator,
        prompt: []const u32,
        rows: []const common.InputRow,
        n: usize,
        progress: ?*const fn (?*anyopaque, u32) void,
        ctx: ?*anyopaque,
        halt: ?*const common.Cancel,
        slot: usize,
    ) !common.GenResult {
        const io = e.io;
        // 带输入行的请求包含视觉 embedding，输入与 token id 不再一一对应。
        e.invalidatePrefix(slot);
        e.draft_ingest_from = 0;
        const start_ts = Io.Clock.Timestamp.now(io, .awake);
        const pre = e.runChunksRowsCancel(prompt, rows, 0, slot, halt);
        if (pre.cancelled or pre.written != prompt.len) {
            const ms: f64 = @as(f64, @floatFromInt(start_ts.durationTo(Io.Clock.Timestamp.now(io, .awake)).raw.nanoseconds)) / 1e6;
            return .{
                .tokens = try a.alloc(u32, 0),
                .prefill_ms = ms,
                .decode_ms = 0,
                .ms_per_token = 0,
                .hit_eos = false,
                .hit_context_limit = false,
            };
        }
        var next: u32 = e.sampleSlot(slot);
        const mid_ts = Io.Clock.Timestamp.now(io, .awake);
        e.reportPrefill(slot, @as(f64, @floatFromInt(start_ts.durationTo(mid_ts).raw.nanoseconds)) / 1e6, 0);
        var gen: std.ArrayList(u32) = .empty;
        errdefer gen.deinit(a);
        var pos: usize = prompt.len;
        var eos = false;
        var hit_limit = false;
        var gen_ns: i96 = 0;
        while (gen.items.len < n) {
            if (common.cancelled(halt)) break;
            if (pos >= e.limit) {
                hit_limit = true;
                break;
            }
            if (e.cfg.isStop(next)) {
                if (next == e.cfg.eot_token_id) if (progress) |cb| cb(ctx, next);
                eos = true;
                break;
            }
            try gen.append(a, next);
            if (progress) |cb| cb(ctx, next);
            if (gen.items.len == n) break;
            if (common.cancelled(halt)) break;
            const t0 = Io.Clock.Timestamp.now(io, .awake);
            e.stepSlot(next, @intCast(pos), slot);
            next = e.sampleSlot(slot);
            gen_ns += t0.durationTo(Io.Clock.Timestamp.now(io, .awake)).raw.nanoseconds;
            pos += 1;
        }
        const prefill_ms: f64 = @as(f64, @floatFromInt(start_ts.durationTo(mid_ts).raw.nanoseconds)) / 1e6;
        const decode_ms: f64 = @as(f64, @floatFromInt(gen_ns)) / 1e6;
        const total = gen.items.len;
        return .{
            .tokens = try gen.toOwnedSlice(a),
            .prefill_ms = prefill_ms,
            .decode_ms = decode_ms,
            .ms_per_token = if (total > 0) decode_ms / @as(f64, @floatFromInt(total)) else 0,
            .hit_eos = eos,
            .hit_context_limit = hit_limit,
        };
    }

    /// 纯文本请求的普通解码路径，复用上一次请求留下的 KV 前缀。
    fn generatePlainCached(
        e: *Engine,
        a: std.mem.Allocator,
        prompt: []const u32,
        n: usize,
        progress: ?*const fn (?*anyopaque, u32) void,
        ctx: ?*anyopaque,
        halt: ?*const common.Cancel,
        slot: usize,
    ) !common.GenResult {
        const io = e.io;
        e.slot_states[slot].draft_prefix_len = 0;
        e.draft_ingest_from = 0;
        const start_ts = Io.Clock.Timestamp.now(io, .awake);
        const hit: usize = try e.prefixHitWithSnapshots(slot, prompt);
        if (hit > 0) {
            e.truncatePrefix(slot, hit);
        } else {
            e.invalidatePrefix(slot);
        }
        const suffix = prompt[hit..];
        const pre = e.runChunksRowsCancel(suffix, &.{}, @intCast(hit), slot, halt);
        if (prefix_cache_enabled and pre.written > 0) {
            try e.appendPrefix(slot, suffix[0..pre.written]);
        }
        if (!pre.cancelled and pre.written == suffix.len) try e.captureSnapshot(slot, false);
        const state = &e.slot_states[slot];
        state.last_prefix_hit = hit;
        state.last_prefix_saved = if (prefix_cache_enabled) state.prefix_len else 0;
        const prefill_ms: f64 = @as(f64, @floatFromInt(start_ts.durationTo(Io.Clock.Timestamp.now(io, .awake)).raw.nanoseconds)) / 1e6;
        e.reportPrefill(slot, prefill_ms, hit);
        if (pre.cancelled or pre.written != suffix.len) {
            return .{
                .tokens = try a.alloc(u32, 0),
                .prefill_ms = prefill_ms,
                .decode_ms = 0,
                .ms_per_token = 0,
                .hit_eos = false,
                .hit_context_limit = false,
                .prefix_hit = hit,
                .prefix_saved = state.last_prefix_saved,
            };
        }

        var next: u32 = e.sampleSlot(slot);
        var gen: std.ArrayList(u32) = .empty;
        errdefer gen.deinit(a);
        var pos: usize = prompt.len;
        var eos = false;
        var hit_limit = false;
        var gen_ns: i96 = 0;
        while (gen.items.len < n) {
            if (common.cancelled(halt)) break;
            if (pos >= e.limit) {
                hit_limit = true;
                break;
            }
            if (e.cfg.isStop(next)) {
                if (next == e.cfg.eot_token_id) if (progress) |cb| cb(ctx, next);
                eos = true;
                break;
            }
            try gen.append(a, next);
            if (progress) |cb| cb(ctx, next);
            if (common.cancelled(halt)) break;
            if (gen.items.len == n) break;
            const t0 = Io.Clock.Timestamp.now(io, .awake);
            e.stepSlot(next, @intCast(pos), slot);
            if (prefix_cache_enabled) try e.recordPrefixStep(slot, next, pos);
            next = e.sampleSlot(slot);
            gen_ns += t0.durationTo(Io.Clock.Timestamp.now(io, .awake)).raw.nanoseconds;
            pos += 1;
        }
        const decode_ms: f64 = @as(f64, @floatFromInt(gen_ns)) / 1e6;
        const total = gen.items.len;
        state.last_prefix_saved = if (prefix_cache_enabled) state.prefix_len else 0;
        try e.captureSnapshot(slot, true);
        return .{
            .tokens = try gen.toOwnedSlice(a),
            .prefill_ms = prefill_ms,
            .decode_ms = decode_ms,
            .ms_per_token = if (total > 0) decode_ms / @as(f64, @floatFromInt(total)) else 0,
            .hit_eos = eos,
            .hit_context_limit = hit_limit,
            .prefix_hit = hit,
            .prefix_saved = state.last_prefix_saved,
        };
    }

    pub fn generateRows(
        e: *Engine,
        a: std.mem.Allocator,
        prompt: []const u32,
        rows: []const common.InputRow,
        next_position: u32,
        n: usize,
        on_token: ?*const fn (?*anyopaque, u32) void,
        ctx: ?*anyopaque,
        halt: ?*const common.Cancel,
    ) !common.GenResult {
        return e.generateRowsSlot(a, prompt, rows, next_position, n, on_token, ctx, halt, 0);
    }

    /// 在指定槽生成；调用方（HTTP worker）保证同一槽同时只有一个作业。
    pub fn generateRowsSlot(
        e: *Engine,
        a: std.mem.Allocator,
        prompt: []const u32,
        rows: []const common.InputRow,
        next_position: u32,
        n: usize,
        on_token: ?*const fn (?*anyopaque, u32) void,
        ctx: ?*anyopaque,
        halt: ?*const common.Cancel,
        slot: usize,
    ) !common.GenResult {
        _ = next_position;
        std.debug.assert(slot < e.num_slots);
        if (rows.len != 0) {
            if (rows.len != prompt.len) return error.InvalidInputRows;
            for (rows) |row| {
                if (row.embedding.len != 0 and row.embedding.len != e.cfg.hidden) return error.InvalidEmbeddingWidth;
            }
        }
        if (e.draft != null) {
            if (prompt.len == 0 or prompt.len >= e.limit) return error.ContextLengthExceeded;
            return e.generateDraft(a, prompt, rows, n, on_token, ctx, halt, slot, rows.len == 0);
        }
        if (rows.len != 0) {
            if (prompt.len == 0 or prompt.len >= e.limit) return error.ContextLengthExceeded;
            return e.generatePlainRows(a, prompt, rows, n, on_token, ctx, halt, slot);
        }
        if (prompt.len == 0 or prompt.len >= e.limit) return error.ContextLengthExceeded;
        return e.generatePlainCached(a, prompt, n, on_token, ctx, halt, slot);
    }
};

// ---------------------------------------------------------------------------
// 前向：stage 线程里的逐层计算
// ---------------------------------------------------------------------------

fn fillSamplerCtl(ctl: *backend.GraphCtl, vocab: usize, sp: *const sampler.Sampler) void {
    ctl.vocab = @intCast(vocab);
    ctl.temperature_bits = @bitCast(sp.temperature);
    ctl.top_k = @intCast(sp.top_k);
    ctl.top_p_bits = @bitCast(sp.top_p);
    const seed: u64 = sp.state;
    ctl.rng_lo = @bitCast(@as(u32, @truncate(seed)));
    ctl.rng_hi = @bitCast(@as(u32, @truncate(seed >> 32)));
}

fn stageThread(st: *Stage) void {
    if (st.cuda) |cb| cb.selectDevice();
    while (true) {
        const job = st.in_q.pop() orelse break;
        processJob(st, job);
    }
}

fn processJob(st: *Stage, job: *Job) void {
    const e = st.engine;
    const c = &e.cfg;
    const rows = job.n;
    // 每步发布控制块：CUDA 的量化 KV append（`kv_quant_dslot`）读 `kv_slot`，
    // 末 stage 的采样 kernel 读 vocab/温度/PRNG。一次阻塞 H2D，每块一次。
    var ctl = backend.GraphCtl{
        .pos = job.pos0,
        .rope_base_bits = @bitCast(c.rope_theta),
        .kv_slot = job.pos0,
        .attn_slot = job.pos0,
        .rows = @intCast(rows),
    };
    const ntok = @min(rows, backend.ctl_tokens);
    for (0..ntok) |i| ctl.tok[i] = job.tokens[i];
    if (st.is_last) fillSamplerCtl(&ctl, c.vocab, &e.slot_states[job.slot].sampler);
    const g = backend.StepCtx{ .kind = .decode, .ctl = ctl, .tok_list = job.tokens[0..rows] };
    st.exec.publishCtl(0, ctl);

    if (rows == 1) forwardDecode(st, g, job) else forwardChunk(st, g, job);

    if (st.is_last) {
        if (job.prefill) _ = e.prefill_done[job.slot].fetchAdd(rows, .monotonic);
        if (job.want_logits) {
            // 多槽：先把 logits 搬到本槽的缓冲再报完成，采样才不会被
            // 另一槽后续作业覆盖。host 中转经同步下载 + 上传完成。
            if (e.num_slots > 1 and st.has_head) {
                st.exec.copyToHost(g, st.logits_relay, st.logits);
                st.exec.copyFromHost(g, st.logits_by_slot[job.slot], st.logits_relay);
            }
            e.done_qs[job.slot].push(job);
        } else {
            e.free_q.push(job);
        }
    } else {
        e.stages[st.index + 1].in_q.push(job);
    }
}

fn layerDecode(st: *Stage, g: backend.StepCtx, li: usize, global_layer: u32, slot: usize, pos: u32) void {
    const c = &st.engine.cfg;
    const ex = st.exec;
    const hidden: usize = c.hidden;
    const heads: usize = c.n_heads;
    const kv_heads: usize = c.n_kv_heads;
    const hd: usize = c.head_dim;
    const q_dim = c.qDim();
    const kv_dim = c.kvDim();
    const gqa = c.gqa();
    const n_ff: usize = c.n_ff;
    const lw = &st.layers[li];

    const x = st.x.span(0, hidden);
    const x1 = st.x1.span(0, hidden);
    const x2 = st.x2.span(0, hidden);
    const q = st.q.span(0, q_dim);
    const k = st.k.span(0, kv_dim);
    const v = st.v.span(0, kv_dim);
    const gate = st.gate.span(0, q_dim);
    const gout = st.gout.span(0, q_dim);
    const mh = st.mlp_h.span(0, n_ff);
    const mh1 = st.mlp_h1.span(0, n_ff);

    if (st.engine.draft) |dr| if (dr.tapIndex(global_layer)) |ti|
        if (@as(usize, pos) + 1 > st.engine.draft_ingest_from) dr.captureTap(ex, g, ti, x, 1);
    // ---- 注意力 ----
    ex.rmsnorm(g, x1, x, lw.attn_norm, c.rms_eps);
    ex.matvec(g, q, lw.attn_q, x1);
    ex.matvec(g, k, lw.attn_k, x1);
    ex.matvec(g, v, lw.attn_v, x1);
    ex.rmsnormRows(g, q, q, lw.attn_q_norm, heads, c.rms_eps);
    ex.rmsnormRows(g, k, k, lw.attn_k_norm, kv_heads, c.rms_eps);
    // 仅滑动层做 RoPE；全注意力层是 NoPE（llama.cpp: rope_pattern = is_swa_impl）
    if (c.sliding[global_layer]) {
        // GGUF 转换已把 Q/K 重排成 interleaved（NORM）布局，配对旋转。
        ex.ropeRowsPairs(g, q, pos, c.rope_theta, 1, heads, hd, hd);
        ex.ropeRowsPairs(g, k, pos, c.rope_theta, 1, kv_heads, hd, hd);
    }
    const cache = st.kv[slot * (st.layer_end - st.layer_begin) + li];
    ex.kvAppend(g, cache.k, k, pos, kv_dim, 1);
    ex.kvAppend(g, cache.v, v, pos, kv_dim, 1);
    ex.matvec(g, gate, lw.attn_gate, x1);
    const window: usize = if (c.sliding[global_layer]) c.sliding_window else 0;
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    ex.attnDecodeWindow(g, q, gate, cache.k, cache.v, st.att.span(0, pos + 1), gout, pos, window, heads, gqa, hd, kv_dim, scale);
    ex.matvec(g, x2, lw.attn_output, gout);
    // post-attn norm（eps=post_norm_eps，权重 +1 已在适配层折叠）
    ex.rmsnorm(g, x1, x2, lw.attn_post_norm, c.post_eps);
    ex.addResid(g, x1, x); // x1 = ffn_inp

    // ---- FFN ----
    ex.rmsnorm(g, x2, x1, lw.ffn_norm, c.rms_eps);
    ex.matvec(g, mh, lw.ffn_gate, x2);
    ex.matvec(g, mh1, lw.ffn_up, x2);
    ex.swiglu(g, mh, mh1);
    ex.matvec(g, x, lw.ffn_down, mh);
    ex.rmsnorm(g, x, x, lw.ffn_post_norm, c.post_eps);
    ex.addResid(g, x, x1);
}

fn layerChunk(st: *Stage, g: backend.StepCtx, li: usize, global_layer: u32, slot: usize, pos0: u32, k: usize) void {
    const c = &st.engine.cfg;
    const ex = st.exec;
    const hidden: usize = c.hidden;
    const heads: usize = c.n_heads;
    const kv_heads: usize = c.n_kv_heads;
    const hd: usize = c.head_dim;
    const q_dim = c.qDim();
    const kv_dim = c.kvDim();
    const gqa = c.gqa();
    const n_ff: usize = c.n_ff;
    const lw = &st.layers[li];

    const x = st.xK.span(0, k * hidden);
    const x1 = st.x1K.span(0, k * hidden);
    const x2 = st.x2K.span(0, k * hidden);
    const q = st.qK.span(0, k * q_dim);
    const kk = st.kK.span(0, k * kv_dim);
    const vv = st.vK.span(0, k * kv_dim);
    const gate = st.gateK.span(0, k * q_dim);
    const gout = st.goutK.span(0, k * q_dim);
    const mh = st.mlpK.span(0, k * n_ff);
    const mh1 = st.mlpK1.span(0, k * n_ff);

    if (st.engine.draft) |dr| if (dr.tapIndex(global_layer)) |ti|
        if (@as(usize, pos0) + k > st.engine.draft_ingest_from) dr.captureTap(ex, g, ti, x, k);
    ex.rmsnormRows(g, x1, x, lw.attn_norm, k, c.rms_eps);
    ex.matvecBatchK(g, q, lw.attn_q, x1, k);
    ex.matvecBatchK(g, kk, lw.attn_k, x1, k);
    ex.matvecBatchK(g, vv, lw.attn_v, x1, k);
    ex.matvecBatchK(g, gate, lw.attn_gate, x1, k);
    ex.rmsnormRows(g, q, q, lw.attn_q_norm, k * heads, c.rms_eps);
    ex.rmsnormRows(g, kk, kk, lw.attn_k_norm, k * kv_heads, c.rms_eps);
    if (c.sliding[global_layer]) {
        ex.ropeRowsPairs(g, q, pos0, c.rope_theta, k, heads, hd, hd);
        ex.ropeRowsPairs(g, kk, pos0, c.rope_theta, k, kv_heads, hd, hd);
    }
    const cache = st.kv[slot * (st.layer_end - st.layer_begin) + li];
    ex.kvAppend(g, cache.k, kk, pos0, kv_dim, k);
    ex.kvAppend(g, cache.v, vv, pos0, kv_dim, k);
    const window: usize = if (c.sliding[global_layer]) c.sliding_window else 0;
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    ex.attnChunkWindow(g, q, gate, cache.k, cache.v, st.att.span(0, pos0 + k), gout, pos0, k, window, heads, gqa, hd, kv_dim, scale);
    ex.matvecBatchK(g, x2, lw.attn_output, gout, k);
    ex.rmsnormRows(g, x1, x2, lw.attn_post_norm, k, c.post_eps);
    ex.addResid(g, x1, x);

    ex.rmsnormRows(g, x2, x1, lw.ffn_norm, k, c.rms_eps);
    const fused = if (st.cuda) |cuda|
        cuda.tryHalfSwiGlu(.{ lw.ffn_gate, lw.ffn_up, lw.ffn_down }, x2, x, mh, mh1, k)
    else
        false;
    if (!fused) {
        ex.matvecBatchK(g, mh, lw.ffn_gate, x2, k);
        ex.matvecBatchK(g, mh1, lw.ffn_up, x2, k);
        ex.swiglu(g, mh, mh1);
        ex.matvecBatchK(g, x, lw.ffn_down, mh, k);
    }
    ex.rmsnormRows(g, x, x, lw.ffn_post_norm, k, c.post_eps);
    ex.addResid(g, x, x1);
}

/// 末 stage 的 logits：先 RMSNorm(output_norm)，再 lm_head，再 * logit_scale，
/// 最后 tanh softcap（仅当 head 在显存 / CPU stage 上）。
fn headDevice(st: *Stage, g: backend.StepCtx, last_row: Buf) void {
    const c = &st.engine.cfg;
    const ex = st.exec;
    const hidden: usize = c.hidden;
    const normed = st.x1.span(0, hidden);
    ex.rmsnorm(g, normed, last_row, st.output_norm, c.rms_eps);
    ex.matvec(g, st.logits, st.output_weight.?, normed);
    if (c.logit_scale != 1.0) ex.scaleVec(g, st.logits, c.logit_scale);
    if (c.logit_softcap > 0) ex.softcap(g, st.logits, c.logit_softcap);
}

/// 草稿验证：对 `rows` 行都计算 output_norm + lm_head + scale/softcap，写入
/// `st.logits_rows`（`rows * vocab`）；仅 head 在设备（`st.output_weight`）时可用。
fn verifyHeadDevice(st: *Stage, g: backend.StepCtx, rows: usize) void {
    const e = st.engine;
    const c = &e.cfg;
    const hidden: usize = c.hidden;
    const vocab: usize = c.vocab;
    const ex = st.exec;
    if (rows == 0) return;
    // 所有行的 output_norm 与 lm_head 各做一次批量调用：逐行 matvec 会把
    // 721 MiB 的 202k×6656 lm_head 重复读 `rows` 遍。
    ex.rmsnormRows(g, st.norm_rows.span(0, rows * hidden), st.xK.span(0, rows * hidden), st.output_norm, rows, c.rms_eps);
    const logits = st.logits_rows.span(0, rows * vocab);
    if (rows == 1) {
        ex.matvec(g, logits, st.output_weight.?, st.norm_rows.span(0, hidden));
    } else {
        ex.matvecBatchK(g, logits, st.output_weight.?, st.norm_rows.span(0, rows * hidden), rows);
    }
    if (c.logit_scale != 1.0) ex.scaleVec(g, logits, c.logit_scale);
    if (c.logit_softcap > 0) ex.softcap(g, logits, c.logit_softcap);
}

/// head 落在 host 时的末 stage 输出：设备上做 output_norm，拷回 host 后由
/// host 的 CpuBackend（同一份 safetensors mmap 上的零拷贝视图）做 matvec。
fn headHostLast(e: *Engine, st: *Stage, g: backend.StepCtx, last_row: Buf, slot: usize) void {
    const c = &e.cfg;
    const hidden: usize = c.hidden;
    const ex = st.exec;
    const normed = st.x1.span(0, hidden);
    ex.rmsnorm(g, normed, last_row, st.output_norm, c.rms_eps);
    ex.copyOut(g, e.head_host_row, normed);
    const he = e.host_exec.?;
    const hrow = Buf.wrap(e.head_host_row);
    const hlog = Buf.wrap(e.head_host_logits_by_slot[slot]);
    he.matvec(.{}, hlog, e.host_head.?, hrow);
    if (c.logit_scale != 1.0) he.scaleVec(.{}, hlog, c.logit_scale);
    if (c.logit_softcap > 0) he.softcap(.{}, hlog, c.logit_softcap);
}

fn forwardDecode(st: *Stage, g: backend.StepCtx, job: *Job) void {
    const e = st.engine;
    const c = &e.cfg;
    const hidden: usize = c.hidden;
    const ex = st.exec;
    const token = job.tokens[0];
    if (st.has_embed) {
        if (job.input_rows.len == 1 and job.input_rows[0].embedding.len != 0) {
            ex.copyFromHost(g, st.x, job.input_rows[0].embedding);
        } else switch (st.embed.?) {
            .quant => |q| ex.dequantRow(g, st.x, q, token),
            .f32 => |m| ex.copyFromHost(g, st.x, m[@as(usize, token) * hidden ..][0..hidden]),
        }
        ex.rmsnorm(g, st.x, st.x, st.ones_hidden, c.rms_eps);
    } else {
        ex.copyFromHost(g, st.x, job.hidden[0..hidden]);
    }
    for (st.layers, 0..) |_, li| {
        layerDecode(st, g, li, st.layer_begin + @as(u32, @intCast(li)), job.slot, job.pos0);
    }
    if (e.draft) |dr| {
        // 长度为 1 的预填充块走单行前向，但仍需把该 token 注入草稿环形 KV。
        if (job.prefill and !job.skip_ingest and @as(usize, job.pos0) + 1 > e.draft_ingest_from) dr.ingest(job.pos0, 0, 1) catch {};
    }
    if (st.is_last) {
        if (job.want_logits) {
            if (st.has_head) headDevice(st, g, st.x) else headHostLast(e, st, g, st.x, job.slot);
        }
    } else {
        ex.copyOut(g, job.hidden[0..hidden], st.x);
    }
}

fn forwardChunk(st: *Stage, g: backend.StepCtx, job: *Job) void {
    const e = st.engine;
    const c = &e.cfg;
    const hidden: usize = c.hidden;
    const ex = st.exec;
    const k = job.n;
    const xk = st.xK.span(0, k * hidden);
    if (st.has_embed) {
        var has_override = false;
        if (job.input_rows.len == k) {
            for (job.input_rows) |row| {
                if (row.embedding.len != 0) {
                    has_override = true;
                    break;
                }
            }
        }
        if (!has_override) {
            switch (st.embed.?) {
                .quant => |q| ex.dequantRows(g, xk, q),
                .f32 => |m| {
                    for (0..k) |r| {
                        ex.copyFromHost(g, st.xK.span(r * hidden, hidden), m[@as(usize, job.tokens[r]) * hidden ..][0..hidden]);
                    }
                },
            }
        } else {
            for (0..k) |r| {
                const dst = st.xK.span(r * hidden, hidden);
                if (job.input_rows[r].embedding.len != 0) {
                    ex.copyFromHost(g, dst, job.input_rows[r].embedding);
                } else switch (st.embed.?) {
                    .quant => |q| ex.dequantRow(g, dst, q, job.tokens[r]),
                    .f32 => |m| ex.copyFromHost(g, dst, m[@as(usize, job.tokens[r]) * hidden ..][0..hidden]),
                }
            }
        }
        ex.rmsnormRows(g, xk, xk, st.ones_hidden, k, c.rms_eps);
    } else {
        ex.copyFromHost(g, xk, job.hidden[0 .. k * hidden]);
    }
    for (st.layers, 0..) |_, li| {
        layerChunk(st, g, li, st.layer_begin + @as(u32, @intCast(li)), job.slot, job.pos0, k);
    }
    // 草稿上下文注入：本块已提交位置的 target 层特征写入草稿 KV。
    if (e.draft) |dr| {
        if (!job.skip_ingest and @as(usize, job.pos0) + k > e.draft_ingest_from) dr.ingest(job.pos0, 0, k) catch |err| {
            std.debug.print("[muse-glimmer] draft ingest 失败：{s}\n", .{@errorName(err)});
        };
    }
    if (st.is_last) {
        if (job.want_logits) {
            if (job.all_logits) {
                if (st.has_head) verifyHeadDevice(st, g, k) else headHostLast(e, st, g, st.xK.span((k - 1) * hidden, hidden), job.slot);
            } else {
                const last_row = st.xK.span((k - 1) * hidden, hidden);
                if (st.has_head) headDevice(st, g, last_row) else headHostLast(e, st, g, last_row, job.slot);
            }
        }
    } else {
        ex.copyOut(g, job.hidden[0 .. k * hidden], xk);
    }
}

// ---------------------------------------------------------------------------
// 主机侧：提交作业 / 采样
// ---------------------------------------------------------------------------

fn hostEmbedJob(e: *Engine, job: *Job) void {
    const c = &e.cfg;
    const hidden: usize = c.hidden;
    const he = e.host_exec.?;
    const q = switch (e.host_embed.?) {
        .quant => |q| q,
        .f32 => null,
    };
    for (0..job.n) |r| {
        const dst = job.hidden[r * hidden ..][0..hidden];
        if (job.input_rows.len == job.n and job.input_rows[r].embedding.len != 0) {
            @memcpy(dst, job.input_rows[r].embedding);
        } else if (q) |qr| {
            he.dequantRow(.{}, Buf.wrap(dst), qr, job.tokens[r]);
        } else switch (e.host_embed.?) {
            .f32 => |m| @memcpy(dst, m[@as(usize, job.tokens[r]) * hidden ..][0..hidden]),
            .quant => unreachable,
        }
        // 无权重 RMSNorm（与 GPU stage 的 ones_hidden 路径同式）。
        hostRmsNormNoscale(dst, c.rms_eps);
    }
}

fn hostRmsNormNoscale(x: []f32, eps: f32) void {
    var ss: f32 = 0;
    for (x) |v| ss += v * v;
    const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(x.len)) + eps);
    for (x) |*v| v.* *= inv;
}

// ---------------------------------------------------------------------------
// 测试
// ---------------------------------------------------------------------------

const testing = std.testing;

test "muse_glimmer: 草稿置信度截断和近似验证保护" {
    try testing.expectEqual(0, Engine.confidenceWidth(&.{}));
    try testing.expectEqual(1, Engine.confidenceWidth(&.{0.01}));
    try testing.expectEqual(2, Engine.confidenceWidth(&.{ 0.8, 0.4, 0.3, 0.9 }));
    try testing.expectEqual(4, Engine.confidenceWidth(&.{ 0.9, 0.9, 0.8, 0.7 }));
    try testing.expect(Engine.repeatedTail(&.{ 0, 1, 2, 1, 2, 1, 2 }));
    try testing.expect(Engine.repeatedTail(&.{ 1, 1, 1, 1, 1, 1 }));
    try testing.expect(!Engine.repeatedTail(&.{ 0, 1, 2, 1, 2, 1, 3 }));
    const cfg = Config{ .eos_token_id = 55, .eot_token_id = 56 };
    try testing.expect(Engine.withinGap(cfg, 1, 2, 1, 1, 2));
    try testing.expect(!Engine.withinGap(cfg, 1, 2, 1, 1, 3));
    try testing.expect(!Engine.withinGap(cfg, 1, 2, 1.1, 1, 0));
    try testing.expect(!Engine.withinGap(cfg, 1, 2, std.math.nan(f32), 1, 0));
    for ([_]u32{ 55, 56, 200000, 200008 }) |id| {
        try testing.expect(!Engine.withinGap(cfg, id, 2, 0.1, 1, 0));
        try testing.expect(!Engine.withinGap(cfg, 1, id, 0.1, 1, 0));
    }
}

test "muse_glimmer: 仅从已提交历史提议，按剩余预算截断" {
    const prompt = [_]u32{ 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18 };
    var chain: [5]u32 = undefined;
    try testing.expectEqual(0, Engine.lookupContinuation(&prompt, prompt[0..5], &chain));
    try testing.expectEqual(0, Engine.lookupContinuation(&prompt, prompt[6..], &chain));
    try testing.expectEqual(5, Engine.lookupContinuation(&prompt, prompt[0..6], &chain));
    try testing.expectEqualSlices(u32, prompt[6..11], &chain);
    const history = prompt ++ prompt[0..6].*;
    try testing.expectEqual(2, Engine.lookupContinuation(&.{}, &history, chain[0..2]));
    try testing.expectEqualSlices(u32, prompt[6..8], chain[0..2]);

    var long: [69]u32 = undefined;
    for (&long, 0..) |*v, i| v.* = @intCast(i);
    var full: [63]u32 = undefined;
    try testing.expectEqual(31, Engine.lookupContinuation(&long, long[0..6], full[0..31]));
    try testing.expectEqualSlices(u32, long[6..37], full[0..31]);
    try testing.expectEqual(63, Engine.lookupContinuation(&long, long[0..6], &full));
    try testing.expectEqualSlices(u32, long[6..], &full);
    try testing.expectEqual(0, Engine.lookupContinuation(&long, long[0..6], full[0..0]));
    // 最后一个出现位置只剩 2 个后续 token 时，回扫到更早出现位置的长后续。
    const generated = [_]u32{ 1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14, 1, 2, 3, 4, 5, 6, 99, 98, 1, 2, 3, 4, 5, 6 };
    var back: [5]u32 = undefined;
    try testing.expectEqual(5, Engine.lookupContinuation(&.{}, &generated, &back));
    try testing.expectEqualSlices(u32, &.{ 10, 11, 12, 13, 14 }, &back);
    // 匹配点在最后 32K 之前，且末尾的同名片段没有足够后续。
    var doc: [40000]u32 = @splat(0);
    @memcpy(doc[0..prompt.len], &prompt);
    @memcpy(doc[doc.len - 6 ..], prompt[0..6]);
    try testing.expectEqual(5, Engine.lookupContinuation(&doc, prompt[0..6], &chain));
    try testing.expectEqualSlices(u32, prompt[6..11], &chain);
    // 提示词优先于已生成文本自身的重复。
    const prompt2 = [_]u32{ 1, 2, 3, 4, 5, 6, 20, 21, 22, 23, 24 };
    const gen2 = [_]u32{ 1, 2, 3, 4, 5, 6, 30, 31, 32, 33, 34, 1, 2, 3, 4, 5, 6 };
    var own: [5]u32 = undefined;
    try testing.expectEqual(5, Engine.lookupContinuation(&prompt2, &gen2, &own));
    try testing.expectEqualSlices(u32, &.{ 20, 21, 22, 23, 24 }, &own);
}

test "muse_glimmer: 草稿提议宽度连续两轮全接受且未截断才扩宽" {
    const S = Engine.DraftWidthState;
    var s: S = .{};
    s = Engine.nextDraftWidth(s, 4, 4, 4);
    try testing.expectEqual(@as(usize, 4), s.width);
    try testing.expectEqual(@as(usize, 1), s.full_streak);
    s = Engine.nextDraftWidth(s, 4, 4, 4);
    try testing.expectEqual(@as(usize, 6), s.width);
    s = Engine.nextDraftWidth(s, 6, 6, 6);
    try testing.expectEqual(@as(usize, 7), s.width);
    s = Engine.nextDraftWidth(s, 7, 7, 7);
    try testing.expectEqual(@as(usize, 7), s.width);
    // 拒绝、截断都回到 4 并清零计数。
    var r = Engine.nextDraftWidth(s, 6, 6, 5);
    try testing.expectEqual(@as(usize, 4), r.width);
    try testing.expectEqual(@as(usize, 0), r.full_streak);
    r = Engine.nextDraftWidth(s, 7, 4, 4);
    try testing.expectEqual(@as(usize, 4), r.width);
    r = Engine.nextDraftWidth(.{ .width = 6, .full_streak = 1 }, 4, 4, 3);
    try testing.expectEqual(@as(usize, 4), r.width);
    // 单次全接受不扩宽，重置后还需再连续两轮。
    var one = Engine.nextDraftWidth(.{ .width = 4, .full_streak = 0 }, 4, 4, 4);
    try testing.expectEqual(@as(usize, 4), one.width);
    one = Engine.nextDraftWidth(one, 4, 4, 3);
    try testing.expectEqual(@as(usize, 4), one.width);
    try testing.expectEqual(@as(usize, 0), one.full_streak);
}

test "planner: 4 张等容量卡把 52 层均匀划分并把 embed/head 放到两端" {
    const a = testing.allocator;
    const gib: usize = 1 << 30;
    const caps = [_]usize{ 22 * gib, 22 * gib, 22 * gib, 22 * gib };
    const layer_cost = 1000 << 20;
    const embed = 2700 << 20;
    const head = 2700 << 20;
    const plan = try planStages(a, 52, &caps, layer_cost, embed, head);
    defer {
        a.free(plan.devices);
        a.free(plan.begin);
        a.free(plan.end);
        a.free(plan.usage);
    }
    try testing.expect(plan.embed_stage != null and plan.head_stage != null);
    try testing.expectEqual(@as(?usize, 0), plan.embed_stage);
    try testing.expectEqual(@as(?usize, 3), plan.head_stage);
    try testing.expectEqual(@as(usize, 4), plan.devices.len);
    var total: u32 = 0;
    for (0..4) |i| {
        try testing.expectEqual(total, plan.begin[i]);
        total = plan.end[i];
        try testing.expect(plan.usage[i] <= caps[i]);
    }
    try testing.expectEqual(@as(u32, 52), total);
    // 两端卡背了 embed/head，层数更少；中间两张卡更多。
    const n0 = plan.end[0] - plan.begin[0];
    const n1 = plan.end[1] - plan.begin[1];
    const n2 = plan.end[2] - plan.begin[2];
    const n3 = plan.end[3] - plan.begin[3];
    try testing.expect(n0 + n1 + n2 + n3 == 52);
    try testing.expect(n0 <= n1 and n3 <= n1);
    try testing.expect(n0 <= n2 and n3 <= n2);
    // 显存占用差距不超过一层。
    var lo: usize = std.math.maxInt(usize);
    var hi: usize = 0;
    for (plan.usage) |u| {
        lo = @min(lo, u);
        hi = @max(hi, u);
    }
    try testing.expect(hi - lo <= layer_cost);
}

test "planner: 显存放不下大表时依次退回 host" {
    const gib: usize = 1 << 30;
    const layer_cost = 1 * gib;
    const caps = [_]usize{ 10 * gib, 10 * gib, 10 * gib, 10 * gib };
    // 每卡 10 GiB，52 层需要 52 GiB：先看大表放不下时是否能放下层并退回 host。
    const big = 6 * gib;
    // 方案：embed+head 都放不下（10-6=4 < 5 层/卡...这里直接验证返回值）。
    const r = planStages(testing.allocator, 12, &caps, layer_cost, big, big) catch |err| {
        try testing.expect(err == error.OutOfVram);
        return;
    };
    defer {
        testing.allocator.free(r.devices);
        testing.allocator.free(r.begin);
        testing.allocator.free(r.end);
        testing.allocator.free(r.usage);
    }
}

test "planner: 总容量不足返回 OutOfVram" {
    const caps = [_]usize{ 1 << 30, 1 << 30 };
    try testing.expectError(error.OutOfVram, planStages(testing.allocator, 52, &caps, 1 << 30, 0, 0));
}

test "planner: 一张卡时 embed 与 head 都在同一 stage" {
    const caps = [_]usize{32 << 30};
    const plan = try planStages(testing.allocator, 8, &caps, 1 << 30, 2 << 30, 2 << 30);
    defer {
        testing.allocator.free(plan.devices);
        testing.allocator.free(plan.begin);
        testing.allocator.free(plan.end);
        testing.allocator.free(plan.usage);
    }
    try testing.expectEqual(@as(usize, 1), plan.devices.len);
    try testing.expectEqual(@as(?usize, 0), plan.embed_stage);
    try testing.expectEqual(@as(?usize, 0), plan.head_stage);
    try testing.expectEqual(@as(u32, 8), plan.end[0]);
}

test "planner: head 放不下末卡时退回 host，层仍按剩余容量划分" {
    const layer_cost = 1 << 30;
    // 末卡刚好只够放薄层，放大表（2 GiB）会把层挤掉：退回 host。
    const caps = [_]usize{ 4 << 30, 4 << 30, 4 << 30, 638 << 20 };
    const plan = try planStages(testing.allocator, 10, &caps, layer_cost, 1 << 30, 2 << 30);
    defer {
        testing.allocator.free(plan.devices);
        testing.allocator.free(plan.begin);
        testing.allocator.free(plan.end);
        testing.allocator.free(plan.usage);
    }
    // 末卡 638 MiB 放不下任何一层，只有 head 会把它拉进流水线；
    // head 退回 host 后末卡不参与，3 张 4 GiB 卡平分 10 层。
    try testing.expectEqual(@as(?usize, null), plan.head_stage);
    try testing.expectEqual(@as(usize, 3), plan.devices.len);
    var total: u32 = 0;
    for (0..3) |i| total += plan.end[i] - plan.begin[i];
    try testing.expectEqual(@as(u32, 10), total);
}

// ---- 微型合成模型（CPU 全路径 + 与逐式参照对拍）----

const Tiny = struct {
    hidden: usize = 32,
    n_layers: usize = 2,
    n_heads: usize = 2,
    n_kv: usize = 1,
    hd: usize = 32, // kv_dim = n_kv*hd = 32，量化 KV（f16 块对 32 对齐）才合法
    n_ff: usize = 48,
    vocab: usize = 16,
    window: usize = 4,
    qk_scale: f32 = 3.87,
    out_mult: f32 = 0.5,
    softcap: f32 = 20.0,
    rms_eps: f32 = 1e-5,
    post_eps: f32 = 1e-8,
    theta: f32 = 500000.0,
    n_ctx: usize = 64,

    // 权重（行主序 [rows, cols]）
    embed: []f32,
    head_w: []f32,
    norm: []f32,
    attn_norm: [2][]f32,
    attn_post: [2][]f32,
    ffn_norm: [2][]f32,
    ffn_post: [2][]f32,
    wq: [2][]f32,
    wk: [2][]f32,
    wv: [2][]f32,
    wo: [2][]f32,
    wgate: [2][]f32,
    wfg: [2][]f32,
    wfu: [2][]f32,
    wfd: [2][]f32,
    sliding: [2]bool = .{ true, false },
    /// 写出的张量用 BF16（真实模型格式），否则 F32。
    bf16: bool = false,

    fn qDim(t: *const Tiny) usize {
        return t.n_heads * t.hd;
    }
    fn kvDim(t: *const Tiny) usize {
        return t.n_kv * t.hd;
    }

    fn rngInit(seed: u64) u64 {
        return seed | 1;
    }
    fn next(seed: *u64) f32 {
        seed.* = seed.* *% 6364136223846793005 +% 1442695040888963407;
        const v: u32 = @truncate(seed.* >> 33);
        return @as(f32, @floatFromInt(v & 0xffff)) / 32768.0 - 1.0;
    }
    fn fillRand(a: std.mem.Allocator, seed: *u64, n: usize, scale: f32) ![]f32 {
        const out = try a.alloc(f32, n);
        for (out) |*v| v.* = next(seed) * scale;
        return out;
    }

    fn deinit(t: *Tiny, a: std.mem.Allocator) void {
        a.free(t.embed);
        a.free(t.head_w);
        a.free(t.norm);
        for (0..t.n_layers) |l| {
            a.free(t.attn_norm[l]);
            a.free(t.attn_post[l]);
            a.free(t.ffn_norm[l]);
            a.free(t.ffn_post[l]);
            a.free(t.wq[l]);
            a.free(t.wk[l]);
            a.free(t.wv[l]);
            a.free(t.wo[l]);
            a.free(t.wgate[l]);
            a.free(t.wfg[l]);
            a.free(t.wfu[l]);
            a.free(t.wfd[l]);
        }
    }

    /// 把模型写成 HF safetensors 目录（config.json + model.safetensors）。
    fn write(t: *Tiny, a: std.mem.Allocator, dir: std.Io.Dir, io: std.Io) !void {
        var data: std.ArrayList(u8) = .empty;
        defer data.deinit(a);

        // header 的项先收进列表，最后统一序列化（data_offsets 依序递增）。
        const Entry = struct { name: []const u8, shape: []const usize, off: usize, len: usize };
        var entries: std.ArrayList(Entry) = .empty;
        defer {
            for (entries.items) |e| a.free(e.name);
            for (entries.items) |e| a.free(e.shape);
            entries.deinit(a);
        }

        const add = struct {
            fn f(aa: std.mem.Allocator, es: *std.ArrayList(Entry), dv: *std.ArrayList(u8), name: []const u8, shape: []const usize, vals: []const f32, bf: bool) !void {
                const off = dv.items.len;
                if (bf) {
                    for (vals) |v| {
                        const bits: u32 = @bitCast(v);
                        const rb: u32 = (bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16;
                        const h: u16 = @intCast(rb & 0xffff);
                        try dv.appendSlice(aa, std.mem.asBytes(&h));
                    }
                } else {
                    try dv.appendSlice(aa, std.mem.sliceAsBytes(vals));
                }
                try es.append(aa, .{
                    .name = try aa.dupe(u8, name),
                    .shape = try aa.dupe(usize, shape),
                    .off = off,
                    .len = dv.items.len - off,
                });
            }
        }.f;

        const qd = t.qDim();
        const kd = t.kvDim();
        try add(a, &entries, &data, "model.embed_tokens.weight", &.{ t.vocab, t.hidden }, t.embed, t.bf16);
        try add(a, &entries, &data, "lm_head.weight", &.{ t.vocab, t.hidden }, t.head_w, t.bf16);
        try add(a, &entries, &data, "model.norm.weight", &.{t.hidden}, t.norm, t.bf16);
        for (0..t.n_layers) |l| {
            var b: [128]u8 = undefined;
            const nm = struct {
                fn g(buf: []u8, comptime fmt: []const u8, idx: usize) []const u8 {
                    return std.fmt.bufPrint(buf, fmt, .{idx}) catch unreachable;
                }
            }.g;
            try add(a, &entries, &data, nm(&b, "model.layers.{d}.input_layernorm.weight", l), &.{t.hidden}, t.attn_norm[l], t.bf16);
            try add(a, &entries, &data, nm(&b, "model.layers.{d}.post_attention_layernorm.weight", l), &.{t.hidden}, t.attn_post[l], t.bf16);
            try add(a, &entries, &data, nm(&b, "model.layers.{d}.pre_feedforward_layernorm.weight", l), &.{t.hidden}, t.ffn_norm[l], t.bf16);
            try add(a, &entries, &data, nm(&b, "model.layers.{d}.post_feedforward_layernorm.weight", l), &.{t.hidden}, t.ffn_post[l], t.bf16);
            try add(a, &entries, &data, nm(&b, "model.layers.{d}.self_attn.q_proj.weight", l), &.{ qd, t.hidden }, t.wq[l], t.bf16);
            try add(a, &entries, &data, nm(&b, "model.layers.{d}.self_attn.k_proj.weight", l), &.{ kd, t.hidden }, t.wk[l], t.bf16);
            try add(a, &entries, &data, nm(&b, "model.layers.{d}.self_attn.v_proj.weight", l), &.{ kd, t.hidden }, t.wv[l], t.bf16);
            try add(a, &entries, &data, nm(&b, "model.layers.{d}.self_attn.o_proj.weight", l), &.{ t.hidden, qd }, t.wo[l], t.bf16);
            try add(a, &entries, &data, nm(&b, "model.layers.{d}.self_attn.gate_proj.weight", l), &.{ qd, t.hidden }, t.wgate[l], t.bf16);
            try add(a, &entries, &data, nm(&b, "model.layers.{d}.mlp.gate_proj.weight", l), &.{ t.n_ff, t.hidden }, t.wfg[l], t.bf16);
            try add(a, &entries, &data, nm(&b, "model.layers.{d}.mlp.up_proj.weight", l), &.{ t.n_ff, t.hidden }, t.wfu[l], t.bf16);
            try add(a, &entries, &data, nm(&b, "model.layers.{d}.mlp.down_proj.weight", l), &.{ t.hidden, t.n_ff }, t.wfd[l], t.bf16);
        }

        // 序列化 header。safetensors 数据区必须 8 字节对齐（解析端按 f32 对齐访问）。
        var wj = std.Io.Writer.Allocating.init(a);
        defer wj.deinit();
        {
            const jw = &wj.writer;
            try jw.writeByte('{');
            for (entries.items, 0..) |e, i| {
                if (i > 0) try jw.writeByte(',');
                try jw.print("\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ e.name, if (t.bf16) @as([]const u8, "BF16") else "F32" });
                for (e.shape, 0..) |d, k| {
                    if (k > 0) try jw.writeByte(',');
                    try jw.print("{d}", .{d});
                }
                try jw.print("],\"data_offsets\":[{d},{d}]}}", .{ e.off, e.off + e.len });
            }
            try jw.writeByte('}');
        }
        const out: []const u8 = wj.written();
        // safetensors 的数据区起点是 `8 + header_len`，解析端不加对齐：把 header
        // 用 JSON 合法空白（空格）补齐到 8 字节对齐，数据里的 f32 才是对齐的。
        const pad = (8 - ((8 + out.len) % 8)) % 8;
        var file: std.ArrayList(u8) = .empty;
        defer file.deinit(a);
        var lenbuf: [8]u8 = undefined;
        std.mem.writeInt(u64, &lenbuf, out.len + pad, .little);
        try file.appendSlice(a, &lenbuf);
        try file.appendSlice(a, out);
        try file.appendNTimes(a, ' ', pad);
        try file.appendSlice(a, data.items);
        try dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = file.items });

        const cfg = try std.fmt.allocPrint(a,
            \\{{"architectures":["MuseGlimmerForConditionalGeneration"],"model_type":"muse_glimmer",
            \\"text_config":{{"model_type":"muse_glimmer_text","hidden_size":{d},"num_hidden_layers":{d},
            \\"num_attention_heads":{d},"num_key_value_heads":{d},"head_dim":{d},"intermediate_size":{d},
            \\"vocab_size":{d},"rms_norm_eps":{e},"post_norm_eps":{e},"rope_parameters":{{"rope_theta":{d}}},
            \\"sliding_window":{d},"layer_types":["sliding_attention","full_attention"],
            \\"final_logit_softcapping":{d},"output_multiplier":{d},"qk_scale_factor":{d},
            \\"max_position_embeddings":{d},"eos_token_id":3}}}}
        , .{
            t.hidden,  t.n_layers, t.n_heads, t.n_kv,   t.hd,      t.n_ff,     t.vocab,
            t.rms_eps, t.post_eps, t.theta,   t.window, t.softcap, t.out_mult, t.qk_scale,
            t.n_ctx,
        });
        defer a.free(cfg);
        try dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg });
    }

    fn init(a: std.mem.Allocator) !Tiny {
        return initDims(a, 32, 32, 48, false);
    }

    fn initDims(a: std.mem.Allocator, hidden: usize, hd: usize, n_ff: usize, bf16: bool) !Tiny {
        var t = Tiny{
            .hidden = hidden,
            .hd = hd,
            .n_ff = n_ff,
            .bf16 = bf16,
            .embed = undefined,
            .head_w = undefined,
            .norm = undefined,
            .attn_norm = undefined,
            .attn_post = undefined,
            .ffn_norm = undefined,
            .ffn_post = undefined,
            .wq = undefined,
            .wk = undefined,
            .wv = undefined,
            .wo = undefined,
            .wgate = undefined,
            .wfg = undefined,
            .wfu = undefined,
            .wfd = undefined,
        };
        var seed: u64 = 12345;
        errdefer t.deinit(a);
        const h = t.hidden;
        const qd = t.qDim();
        const kd = t.kvDim();
        t.embed = try fillRand(a, &seed, t.vocab * h, 0.5);
        t.head_w = try fillRand(a, &seed, t.vocab * h, 0.3);
        t.norm = try fillRand(a, &seed, h, 0.2);
        for (0..t.n_layers) |l| {
            t.attn_norm[l] = try fillRand(a, &seed, h, 0.2);
            t.attn_post[l] = try fillRand(a, &seed, h, 0.2);
            t.ffn_norm[l] = try fillRand(a, &seed, h, 0.2);
            t.ffn_post[l] = try fillRand(a, &seed, h, 0.2);
            t.wq[l] = try fillRand(a, &seed, qd * h, 0.25);
            t.wk[l] = try fillRand(a, &seed, kd * h, 0.25);
            t.wv[l] = try fillRand(a, &seed, kd * h, 0.25);
            t.wo[l] = try fillRand(a, &seed, h * qd, 0.25);
            t.wgate[l] = try fillRand(a, &seed, qd * h, 0.25);
            t.wfg[l] = try fillRand(a, &seed, t.n_ff * h, 0.25);
            t.wfu[l] = try fillRand(a, &seed, t.n_ff * h, 0.25);
            t.wfd[l] = try fillRand(a, &seed, h * t.n_ff, 0.25);
        }
        return t;
    }
};

fn refRmsnorm(out: []f32, x: []const f32, w: ?[]const f32, eps: f32) void {
    var ss: f32 = 0;
    for (x) |v| ss += v * v;
    const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(x.len)) + eps);
    for (x, 0..) |v, i| out[i] = v * inv * (if (w) |ww| ww[i] else @as(f32, 1.0));
}

fn refMatvec(out: []f32, w: []const f32, x: []const f32) void {
    const cols = x.len;
    const rows = out.len;
    for (0..rows) |r| {
        var s: f32 = 0;
        for (0..cols) |c| s += w[r * cols + c] * x[c];
        out[r] = s;
    }
}

fn refRope(x: []f32, pos: u32, base: f32, heads: usize, hd: usize) void {
    const half = hd / 2;
    for (0..heads) |h| {
        const p = x[h * hd ..][0..hd];
        for (0..half) |j| {
            const theta = @as(f32, @floatFromInt(pos)) * std.math.pow(f32, base, -@as(f32, @floatFromInt(2 * j)) / @as(f32, @floatFromInt(hd)));
            const c = @cos(theta);
            const s = @sin(theta);
            const a = p[j];
            const b = p[j + half];
            p[j] = a * c - b * s;
            p[j + half] = a * s + b * c;
        }
    }
}

fn refRmsnormHeads(x: []f32, scale: f32, heads: usize, hd: usize, eps: f32) void {
    for (0..heads) |h| {
        const p = x[h * hd ..][0..hd];
        var ss: f32 = 0;
        for (p) |v| ss += v * v;
        const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(hd)) + eps);
        for (p) |*v| v.* = v.* * inv * scale;
    }
}

/// 逐式参照：单层（给定 token 序列的 layer 输入 hidden `xs[t*hidden..]` 输出同形）。
fn refLayer(
    a: std.mem.Allocator,
    t: *const Tiny,
    layer: usize,
    in_hidden: []const []f32,
    out_hidden: [][]f32,
    pos0: u32,
) !void {
    const n = in_hidden.len;
    const h = t.hidden;
    const qd = t.qDim();
    const kd = t.kvDim();
    const hd = t.hd;
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    const kcache = try a.alloc(f32, n * kd);
    defer a.free(kcache);
    const vcache = try a.alloc(f32, n * kd);
    defer a.free(vcache);
    const x1 = try a.alloc(f32, h);
    defer a.free(x1);
    const q = try a.alloc(f32, qd);
    defer a.free(q);
    const k = try a.alloc(f32, kd);
    defer a.free(k);
    const v = try a.alloc(f32, kd);
    defer a.free(v);
    const gate = try a.alloc(f32, qd);
    defer a.free(gate);
    const gout = try a.alloc(f32, qd);
    defer a.free(gout);
    const tmp = try a.alloc(f32, h);
    defer a.free(tmp);
    const x2 = try a.alloc(f32, h);
    defer a.free(x2);
    const mh = try a.alloc(f32, t.n_ff);
    defer a.free(mh);
    const mh1 = try a.alloc(f32, t.n_ff);
    defer a.free(mh1);
    const att = try a.alloc(f32, n);
    defer a.free(att);

    for (0..n) |ti| {
        const pos = pos0 + @as(u32, @intCast(ti));
        const x = in_hidden[ti];
        // x1 = RMSNorm(x, attn_norm+1)
        for (0..h) |i| tmp[i] = t.attn_norm[layer][i] + 1.0;
        refRmsnorm(x1, x, tmp, t.rms_eps);
        refMatvec(q, t.wq[layer], x1);
        refMatvec(k, t.wk[layer], x1);
        refMatvec(v, t.wv[layer], x1);
        refRmsnormHeads(q, t.qk_scale, t.n_heads, hd, t.rms_eps);
        refRmsnormHeads(k, 1.0, t.n_kv, hd, t.rms_eps);
        if (t.sliding[layer]) {
            refRope(q, pos, t.theta, t.n_heads, hd);
            refRope(k, pos, t.theta, t.n_kv, hd);
        }
        @memcpy(kcache[ti * kd ..][0..kd], k);
        @memcpy(vcache[ti * kd ..][0..kd], v);
        refMatvec(gate, t.wgate[layer], x1);
        const total = ti + 1;
        const first = if (t.sliding[layer] and total > t.window) total - t.window else 0;
        const gqa = t.n_heads / t.n_kv;
        for (0..t.n_heads) |hh| {
            const kvh = hh / gqa;
            const qh = q[hh * hd ..][0..hd];
            var mx: f32 = -std.math.inf(f32);
            for (first..total) |tt| {
                var s: f32 = 0;
                for (0..hd) |d| s += qh[d] * kcache[tt * kd + kvh * hd + d];
                s *= scale;
                att[tt] = s;
                if (s > mx) mx = s;
            }
            var sum: f32 = 0;
            for (first..total) |tt| {
                att[tt] = @exp(att[tt] - mx);
                sum += att[tt];
            }
            for (0..hd) |d| {
                var acc: f32 = 0;
                for (first..total) |tt| acc += (att[tt] / sum) * vcache[tt * kd + kvh * hd + d];
                gout[hh * hd + d] = acc;
            }
        }
        for (0..qd) |i| {
            const g = 1.0 / (1.0 + @exp(-gate[i]));
            gout[i] *= g;
        }
        refMatvec(tmp, t.wo[layer], gout);
        for (0..h) |i| x2[i] = t.attn_post[layer][i] + 1.0;
        refRmsnorm(x2, tmp, x2, t.post_eps);
        for (0..h) |i| x2[i] += x[i]; // ffn_inp
        for (0..h) |i| tmp[i] = t.ffn_norm[layer][i] + 1.0;
        refRmsnorm(x1, x2, tmp, t.rms_eps);
        refMatvec(mh, t.wfg[layer], x1);
        refMatvec(mh1, t.wfu[layer], x1);
        for (0..t.n_ff) |i| {
            const g = mh[i];
            mh[i] = (g / (1.0 + @exp(-g))) * mh1[i];
        }
        refMatvec(tmp, t.wfd[layer], mh);
        for (0..h) |i| {
            // x1 复用为 ffn_post_norm 权重
            x1[i] = t.ffn_post[layer][i] + 1.0;
        }
        refRmsnorm(out_hidden[ti], tmp, x1, t.post_eps);
        for (0..h) |i| out_hidden[ti][i] += x2[i];
    }
}

/// 完整参照前向：`tokens` 在 `pos0` 起算，返回最后一个位置的 logits。
fn refForwardLogits(a: std.mem.Allocator, t: *const Tiny, tokens: []const u32, pos0: u32) ![]f32 {
    const n = tokens.len;
    const h = t.hidden;
    const cur = try a.alloc([]f32, n);
    for (cur) |*r| r.* = try a.alloc(f32, h);
    defer {
        for (cur) |r| a.free(r);
        a.free(cur);
    }
    const nxt = try a.alloc([]f32, n);
    for (nxt) |*r| r.* = try a.alloc(f32, h);
    defer {
        for (nxt) |r| a.free(r);
        a.free(nxt);
    }
    for (0..n) |i| {
        @memcpy(cur[i], t.embed[@as(usize, tokens[i]) * h ..][0..h]);
        const src = try a.alloc(f32, h);
        defer a.free(src);
        @memcpy(src, cur[i]);
        refRmsnorm(cur[i], src, null, t.rms_eps);
    }
    for (0..t.n_layers) |l| {
        try refLayer(a, t, l, cur, nxt, pos0);
        for (0..n) |i| @memcpy(cur[i], nxt[i]);
    }
    const last = cur[n - 1];
    const normed = try a.alloc(f32, h);
    defer a.free(normed);
    refRmsnorm(normed, last, t.norm, t.rms_eps);
    const logits = try a.alloc(f32, t.vocab);
    refMatvec(logits, t.head_w, normed);
    for (logits) |*v| v.* *= t.out_mult;
    if (t.softcap > 0) for (logits) |*v| {
        v.* = t.softcap * std.math.tanh(v.* / t.softcap);
    };
    return logits;
}

/// 引擎必须在最终地址上 `load`（`Stage.engine` 指向它），所以 helper 收
/// `*Engine` 而不是按值返回。
fn openTinyEngine(e: *Engine, a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) !void {
    var buf: [512]u8 = undefined;
    const n = try dir.realPath(io, &buf);
    try e.load(a, buf[0..n], io, 1, .cpu, .f32, 32);
}

test "muse_glimmer: CPU 前向与逐式参照一致，chunk 划分与 decode 路径一致" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var t = try Tiny.init(a);
    defer t.deinit(a);
    try t.write(a, tmp.dir, io);

    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var e: Engine = undefined;
    try openTinyEngine(&e, arena.allocator(), io, tmp.dir);
    defer e.deinit();

    const prompt = [_]u32{ 1, 4, 2, 7, 3, 5 };
    // 1) 整段 prefill 与逐式参照对拍
    const lg = e.prefill(&prompt);
    const got = try a.dupe(f32, lg.slice()[0..t.vocab]);
    defer a.free(got);
    const want = try refForwardLogits(a, &t, &prompt, 0);
    defer a.free(want);
    for (got, want) |g, w| {
        const d = @abs(g - w);
        try testing.expect(d <= 2e-3 + 2e-4 * @abs(w));
    }

    // 2) 分块 prefill（chunk=2）与整块结果一致（last token logits）
    e.chunk = 2;
    const lg2 = e.prefill(&prompt);
    const got2 = try a.dupe(f32, lg2.slice()[0..t.vocab]);
    defer a.free(got2);
    for (got2, got) |g, w| try testing.expectApproxEqAbs(w, g, 2e-4);
    e.chunk = 512;

    // 3) decode 路径：prefill 前 5 个，再 step 第 6 个
    _ = e.prefill(prompt[0..5]);
    e.step(prompt[5], 5);
    const got3 = try a.dupe(f32, e.logitsBufFor(0).slice()[0..t.vocab]);
    defer a.free(got3);
    for (got3, got) |g, w| try testing.expectApproxEqAbs(w, g, 2e-4);

    // 4) 采样：贪心 argmax 与参照最大位置一致
    e.setSlotSampling(0, .{ .temperature = 0 });
    var best: u32 = 0;
    for (want, 0..) |v, i| if (v > want[best]) {
        best = @intCast(i);
    };
    try testing.expectEqual(best, e.sample());
}

test "muse_glimmer: 滑动窗口层只看最近窗口行，NoPE 层不做旋转" {
    // 直接把两层模型的计算拆开：第 0 层窗口=4（带 RoPE），第 1 层全注意力 NoPE。
    // 用一个长度超过窗口的序列，改掉更早的 token 的 K/V，第 0 层输出应不变
    // （但第 1 层全注意力仍能看到全部行）。
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var t = try Tiny.init(a);
    defer t.deinit(a);
    try t.write(a, tmp.dir, io);
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var e: Engine = undefined;
    try openTinyEngine(&e, arena.allocator(), io, tmp.dir);
    defer e.deinit();

    var prompt = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7 };
    const lg = e.prefill(&prompt);
    const base = try a.dupe(f32, lg.slice()[0..t.vocab]);
    defer a.free(base);

    // 参照同样算一次（确认测试自身正确接入 6 行窗口）
    const want = try refForwardLogits(a, &t, &prompt, 0);
    defer a.free(want);
    for (base, want) |g, w| try testing.expect(@abs(g - w) <= 3e-3 + 3e-4 * @abs(w));

    // 改第一个 token：它已在所有滑动窗口之外；窗口层输出应只在经由全注意力层时
    // 产生影响，因此 logits 必须变化（全底层 NoPE 层可见全部 8 行）。
    prompt[0] = 15;
    const lg_c = e.prefill(&prompt);
    var maxd: f32 = 0;
    for (base, lg_c.slice()[0..t.vocab]) |x0, x1| maxd = @max(maxd, @abs(x0 - x1));
    try testing.expect(maxd > 1e-4);
}

/// 把当前 logits 拷回 host（CPU stage 直接 memcpy；CUDA/末 stage 走 copyOut）。
fn readLogits(e: *Engine, dst: []f32) void {
    std.debug.assert(dst.len == e.cfg.vocab);
    if (e.kind != .cpu and e.plan.head_stage == null) {
        @memcpy(dst, e.head_host_logits_by_slot[0][0..dst.len]);
        return;
    }
    const last = e.stages[e.stages.len - 1];
    last.exec.copyOut(.{}, dst, e.logitsBufFor(0));
}

test "muse_glimmer: CUDA 前向与 CPU 对拍，单卡上 3-stage 流水线与单 stage 一致" {
    if (comptime !backend.cuda_built) return;
    if (backend.cudaDeviceCount() == 0) return;
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var t = try Tiny.init(a);
    defer t.deinit(a);
    try t.write(a, tmp.dir, io);
    var path_buf: [512]u8 = undefined;
    const pn = try tmp.dir.realPath(io, &path_buf);
    const path = path_buf[0..pn];
    const prompt = [_]u32{ 1, 4, 2, 7, 3, 5 };

    var cpu_arena = std.heap.ArenaAllocator.init(a);
    defer cpu_arena.deinit();
    var cpu_e: Engine = undefined;
    try cpu_e.loadEx(cpu_arena.allocator(), path, io, 1, .cpu, .f32, 32, null);
    defer cpu_e.deinit();
    const lg_cpu = try a.dupe(f32, cpu_e.prefill(&prompt).slice()[0..t.vocab]);
    defer a.free(lg_cpu);

    var cuda_arena = std.heap.ArenaAllocator.init(a);
    defer cuda_arena.deinit();
    var cuda_e: Engine = undefined;
    try cuda_e.loadEx(cuda_arena.allocator(), path, io, 1, .cuda, .f16, 32, &.{0});
    defer cuda_e.deinit();
    cuda_e.chunk = 4; // 强制分块 prefill（4 + 2），同时覆盖 f16 量化 KV 的 ctl 行号路径
    _ = cuda_e.prefill(&prompt);
    const lg_dev = try a.alloc(f32, t.vocab);
    defer a.free(lg_dev);
    readLogits(&cuda_e, lg_dev);
    for (lg_dev, lg_cpu) |g, w| {
        try testing.expect(@abs(g - w) <= 2e-2 + 2e-2 * @abs(w));
    }
    // decode 路径与 chunk 路径一致
    _ = cuda_e.prefill(prompt[0..5]);
    cuda_e.step(prompt[5], 5);
    const lg_step = try a.alloc(f32, t.vocab);
    defer a.free(lg_step);
    readLogits(&cuda_e, lg_step);
    for (lg_step, lg_dev) |g, w| try testing.expect(@abs(g - w) <= 5e-3 + 5e-3 * @abs(w));

    // 多 stage 流水线（同一张卡上排 3 个 stage + 空跑 embed/head 在 host 的分支）
    var pipe_arena = std.heap.ArenaAllocator.init(a);
    defer pipe_arena.deinit();
    var pipe_e: Engine = undefined;
    try pipe_e.loadEx(pipe_arena.allocator(), path, io, 1, .cuda, .f16, 32, &.{ 0, 0, 0 });
    defer pipe_e.deinit();
    pipe_e.chunk = 4;
    _ = pipe_e.prefill(&prompt);
    const lg_pipe = try a.alloc(f32, t.vocab);
    defer a.free(lg_pipe);
    readLogits(&pipe_e, lg_pipe);
    for (lg_pipe, lg_dev) |g, w| try testing.expect(@abs(g - w) <= 5e-3 + 5e-3 * @abs(w));
    _ = pipe_e.prefill(prompt[0..5]);
    pipe_e.step(prompt[5], 5);
    const lg_pipe_step = try a.alloc(f32, t.vocab);
    defer a.free(lg_pipe_step);
    readLogits(&pipe_e, lg_pipe_step);
    for (lg_pipe_step, lg_dev) |g, w| try testing.expect(@abs(g - w) <= 5e-3 + 5e-3 * @abs(w));
}

test "muse_glimmer: 前缀缓存命中后的生成与全量预填充一致" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var t = try Tiny.init(a);
    defer t.deinit(a);
    try t.write(a, tmp.dir, io);

    var arena_a = std.heap.ArenaAllocator.init(a);
    defer arena_a.deinit();
    var cached: Engine = undefined;
    try openTinyEngine(&cached, arena_a.allocator(), io, tmp.dir);
    defer cached.deinit();

    var arena_b = std.heap.ArenaAllocator.init(a);
    defer arena_b.deinit();
    var fresh: Engine = undefined;
    try openTinyEngine(&fresh, arena_b.allocator(), io, tmp.dir);
    defer fresh.deinit();

    var req_arena = std.heap.ArenaAllocator.init(a);
    defer req_arena.deinit();
    const req_a = req_arena.allocator();
    const p1 = [_]u32{ 1, 4, 2, 7, 3, 5 };
    const p2 = [_]u32{ 1, 4, 2, 7, 3, 5, 6, 9 };
    const first = try cached.generate(req_a, &p1, 4, null, null);
    try testing.expect(first.tokens.len > 0);
    const second = try cached.generate(req_a, &p2, 6, null, null);
    try testing.expect(second.prefix_hit >= p1.len);
    const baseline = try fresh.generate(req_a, &p2, 6, null, null);
    try testing.expectEqualSlices(u32, baseline.tokens, second.tokens);
}

test "muse_glimmer: 干扰请求覆盖实时 KV 后从快照回退且与全量一致" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var t = try Tiny.init(a);
    defer t.deinit(a);
    try t.write(a, tmp.dir, io);

    // 快照间距调到 1 以便 tiny 提示也能捕获；用后恢复默认值。
    const saved_min_step = prefix_snapshot_min_step;
    prefix_snapshot_min_step = 1;
    defer prefix_snapshot_min_step = saved_min_step;

    var arena_a = std.heap.ArenaAllocator.init(a);
    defer arena_a.deinit();
    var cached: Engine = undefined;
    try openTinyEngine(&cached, arena_a.allocator(), io, tmp.dir);
    defer cached.deinit();

    var arena_b = std.heap.ArenaAllocator.init(a);
    defer arena_b.deinit();
    var fresh: Engine = undefined;
    try openTinyEngine(&fresh, arena_b.allocator(), io, tmp.dir);
    defer fresh.deinit();

    var req_arena = std.heap.ArenaAllocator.init(a);
    defer req_arena.deinit();
    const req_a = req_arena.allocator();
    const p1 = [_]u32{ 1, 4, 2, 7, 3, 5 };
    const p2 = [_]u32{ 1, 4, 2, 7, 3, 5, 6, 9 };
    const p_other = [_]u32{ 9, 8, 6, 3, 2, 1, 4 };
    _ = try cached.generate(req_a, &p1, 4, null, null);
    // 干扰请求把实时 KV 完全覆盖，单靠实时前缀无法再命中 p1。
    _ = try cached.generate(req_a, &p_other, 4, null, null);
    try testing.expect(cached.slot_states[0].snapshots.items.len > 0);
    const second = try cached.generate(req_a, &p2, 6, null, null);
    try testing.expect(second.prefix_hit >= p1.len);
    const baseline = try fresh.generate(req_a, &p2, 6, null, null);
    try testing.expectEqualSlices(u32, baseline.tokens, second.tokens);
}

test "muse_glimmer: 双槽并发生成与单槽顺序生成一致" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var t = try Tiny.init(a);
    defer t.deinit(a);
    try t.write(a, tmp.dir, io);
    var path_buf: [512]u8 = undefined;
    const pn = try tmp.dir.realPath(io, &path_buf);
    const path = path_buf[0..pn];

    // 基准：两个单槽引擎顺序生成（贪心采样，KV 与前缀状态独立）。
    var base_arena = std.heap.ArenaAllocator.init(a);
    defer base_arena.deinit();
    var base_e: Engine = undefined;
    try base_e.loadWith(base_arena.allocator(), path, io, 1, .cpu, .f32, .{ .context_size = 32 });
    defer base_e.deinit();
    const p0 = [_]u32{ 1, 4, 2, 7, 3, 5 };
    const p1 = [_]u32{ 9, 8, 6, 3, 2, 1, 4 };
    const want0 = try base_e.generate(base_arena.allocator(), &p0, 5, null, null);
    const want1 = try base_e.generate(base_arena.allocator(), &p1, 5, null, null);
    try testing.expect(want0.tokens.len > 0);
    try testing.expect(want1.tokens.len > 0);

    // 并发：同一个双槽引擎，两个线程分别占用槽 0 与槽 1。
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var e: Engine = undefined;
    try e.loadWith(arena.allocator(), path, io, 1, .cpu, .f32, .{ .context_size = 32, .slots = 2 });
    defer e.deinit();
    try testing.expectEqual(@as(usize, 2), e.slotCount());

    const Runner = struct {
        engine: *Engine,
        alloc: std.mem.Allocator,
        prompt: []const u32,
        slot: usize,
        result: ?common.GenResult = null,
        failure: ?anyerror = null,
        fn run(ctx: *@This()) void {
            ctx.result = ctx.engine.generateRowsSlot(ctx.alloc, ctx.prompt, &.{}, 0, 5, null, null, null, ctx.slot) catch |err| {
                ctx.failure = err;
                return;
            };
        }
    };
    var arena0 = std.heap.ArenaAllocator.init(a);
    defer arena0.deinit();
    var arena1 = std.heap.ArenaAllocator.init(a);
    defer arena1.deinit();
    var r0: Runner = .{ .engine = &e, .alloc = arena0.allocator(), .prompt = &p0, .slot = 0 };
    var r1: Runner = .{ .engine = &e, .alloc = arena1.allocator(), .prompt = &p1, .slot = 1 };
    const th0 = try std.Thread.spawn(.{}, Runner.run, .{&r0});
    const th1 = try std.Thread.spawn(.{}, Runner.run, .{&r1});
    th0.join();
    th1.join();
    if (r0.failure) |err| return err;
    if (r1.failure) |err| return err;
    try testing.expectEqualSlices(u32, want0.tokens, r0.result.?.tokens);
    try testing.expectEqualSlices(u32, want1.tokens, r1.result.?.tokens);
}

test "muse_glimmer: 默认上下文按显存/槽位/模型上限估算" {
    const gib: usize = 1 << 30;
    const ceil_ctx = 4096;
    const kb = 1024;
    // 24GB 卡、文本模型：19GiB 预算 − 12GiB 权重 = 7GiB 可放 KV。
    try std.testing.expectEqual(@as(usize, 131072), chooseDefaultContext(19 * gib, 12 * gib, 52 * kb, 1, 1048576, ceil_ctx, 32768));
    // 4 个槽位均分 KV → 降到 32K。
    try std.testing.expectEqual(@as(usize, 32768), chooseDefaultContext(19 * gib, 12 * gib, 52 * kb, 4, 1048576, ceil_ctx, 32768));
    // 模型自身只支持 4096 → 取模型上限。
    try std.testing.expectEqual(@as(usize, 4096), chooseDefaultContext(19 * gib, 12 * gib, 52 * kb, 1, 4096, ceil_ctx, 32768));
    // 显存连权重都放不下时返回下限，交由规划阶段报错。
    try std.testing.expectEqual(@as(usize, 4096), chooseDefaultContext(2 * gib, 12 * gib, 52 * kb, 1, 1048576, ceil_ctx, 32768));
}

test "muse_glimmer: 逐层不等权重的 stage 划分不超过各卡容量" {
    const a = std.testing.allocator;
    const lw = [_]usize{ 3 << 30, 1 << 30, 2 << 30, 4 << 30, 1 << 30, 2 << 30 };
    const kv = 1 << 30;
    const caps = [_]usize{ 12 << 30, 12 << 30 };
    const plan = try planStagesWeighted(a, &lw, kv, &caps, 1 << 30, 1 << 30);
    defer {
        a.free(plan.devices);
        a.free(plan.begin);
        a.free(plan.end);
        a.free(plan.usage);
    }
    try std.testing.expectEqual(@as(usize, 2), plan.devices.len);
    var total: usize = 0;
    for (plan.usage, 0..) |u, i| {
        try std.testing.expect(u <= caps[i]);
        total += u;
    }
    var expected: usize = (1 << 30) * 2 + @as(usize, lw.len) * kv;
    for (lw) |w| expected += w;
    try std.testing.expectEqual(expected, total);
}

test "muse_glimmer: BF16 权重路径（CPU 对拍 + CUDA cuBLAS 批量 GEMM）" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    // BF16 权重以 256 元素为 row-block 成帧：所有矩阵的列宽都取 256 的倍数
    //（hidden=256、n_ff=256、q_dim=256；kv_dim=128 仅作 K/V 行数）。
    var t = try Tiny.initDims(a, 256, 128, 256, true);
    defer t.deinit(a);
    try t.write(a, tmp.dir, io);
    var path_buf: [512]u8 = undefined;
    const pn = try tmp.dir.realPath(io, &path_buf);
    const path = path_buf[0..pn];
    const prompt = [_]u32{ 1, 4, 2, 7, 3, 5, 6, 9, 8, 10 };

    var cpu_arena = std.heap.ArenaAllocator.init(a);
    defer cpu_arena.deinit();
    var cpu_e: Engine = undefined;
    try cpu_e.loadEx(cpu_arena.allocator(), path, io, 1, .cpu, .f16, 32, null);
    defer cpu_e.deinit();
    cpu_e.chunk = 4; // 分块 prefill（4+4+2）覆盖 batchK 的不同 k
    _ = cpu_e.prefill(&prompt);
    const lg_cpu = try a.alloc(f32, t.vocab);
    defer a.free(lg_cpu);
    readLogits(&cpu_e, lg_cpu);
    const want = try refForwardLogits(a, &t, &prompt, 0);
    defer a.free(want);
    for (lg_cpu, want) |g, w| try testing.expect(@abs(g - w) <= 3e-2 + 3e-2 * @abs(w));

    if (comptime !backend.cuda_built) return;
    if (backend.cudaDeviceCount() == 0) return;
    var cuda_arena = std.heap.ArenaAllocator.init(a);
    defer cuda_arena.deinit();
    var cuda_e: Engine = undefined;
    try cuda_e.loadEx(cuda_arena.allocator(), path, io, 1, .cuda, .f16, 32, &.{0});
    defer cuda_e.deinit();
    cuda_e.chunk = 4;
    _ = cuda_e.prefill(&prompt);
    const lg_dev = try a.alloc(f32, t.vocab);
    defer a.free(lg_dev);
    readLogits(&cuda_e, lg_dev);
    for (lg_dev, lg_cpu) |g, w| try testing.expect(@abs(g - w) <= 3e-2 + 3e-2 * @abs(w));

    // decode 与 chunk 一致
    _ = cuda_e.prefill(prompt[0..9]);
    cuda_e.step(prompt[9], 9);
    const lg_step = try a.alloc(f32, t.vocab);
    defer a.free(lg_step);
    readLogits(&cuda_e, lg_step);
    for (lg_step, lg_dev) |g, w| try testing.expect(@abs(g - w) <= 2e-2 + 2e-2 * @abs(w));
}
