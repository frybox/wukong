const std = @import("std");
const Io = std.Io;
const wk = @import("engine");
const chat = @import("chat_template.zig");
const spec = @import("qwen35_spec.zig");

const StreamCtx = struct {
    out: *Io.Writer,
    tok: *const wk.tokenizer.Tokenizer,
    arena: std.mem.Allocator,

    fn onToken(ctx: ?*anyopaque, token: u32) void {
        const self: *StreamCtx = @ptrCast(@alignCast(ctx orelse return));
        if (wk.pool.stat_on) {
            const s = wk.pool.snapshot();
            wk.pool.reset();
            std.debug.print("STATS tok={d} k256={d} k32={d} ksc={d} kq8={d} kf32={d} total={d}\n", .{
                token, s.k256, s.k32, s.ksc, s.kq8, s.kf32, s.k256 + s.k32 + s.ksc + s.kq8 + s.kf32,
            });
        }
        const piece = self.tok.decode(self.arena, &.{token}) catch null;
        if (piece) |s| {
            if (s.len > 0) {
                self.out.print("{s}", .{s}) catch {};
            } else {
                self.out.print("[{d}]", .{token}) catch {};
            }
        } else {
            // 无法解码时仍显示词元编号。
            self.out.print("[{d}]", .{token}) catch {};
        }
        self.out.flush() catch {};
    }
};
pub const Options = struct {
    mode: enum { run, chat, serve },
    path: []const u8,
    text: []const u8,
    n_predict: usize = 0,
    load: wk.engine.Options = .{},
    speculate: bool = true,
    timings: bool = false,
    tokens_file: ?[]const u8 = null,
    projector: ?[]const u8 = null,
    host: []const u8 = "127.0.0.1",
    port: u16 = 8080,
    model: []const u8,
};

pub const Companions = struct { draft: ?[]const u8 = null, projector: ?[]const u8 = null };

fn startsWithIgnoreCase(text: []const u8, prefix: []const u8) bool {
    return text.len >= prefix.len and std.ascii.eqlIgnoreCase(text[0..prefix.len], prefix);
}

fn endsWithIgnoreCase(text: []const u8, suffix: []const u8) bool {
    return text.len >= suffix.len and std.ascii.eqlIgnoreCase(text[text.len - suffix.len ..], suffix);
}

/// 在模型同目录下寻找 Muse-Glimmer 随附的 `dflash*.gguf` 与 `mmproj*.gguf`。
/// 找不到不是错误；调用方保留显式 `--dspark` / `--mmproj` 的优先级。
pub fn discoverCompanions(arena: std.mem.Allocator, io: Io, model_path: []const u8) !Companions {
    const dir_path = std.fs.path.dirname(model_path) orelse ".";
    var dir = Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true }) catch return .{};
    defer dir.close(io);
    var draft: ?[]const u8 = null;
    var projector: ?[]const u8 = null;
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind == .directory or !endsWithIgnoreCase(entry.name, ".gguf")) continue;
        if (draft == null and startsWithIgnoreCase(entry.name, "dflash")) {
            draft = try std.fs.path.join(arena, &.{ dir_path, entry.name });
        } else if (projector == null and startsWithIgnoreCase(entry.name, "mmproj")) {
            projector = try std.fs.path.join(arena, &.{ dir_path, entry.name });
        }
    }
    return .{ .draft = draft, .projector = projector };
}

/// 为同卡驻留的草稿权重预留显存（权重文件 + 约 384 MiB 工作缓冲/CUDA 开销）。
pub fn draftVramReserve(io: Io, draft_path: []const u8) usize {
    const st = Io.Dir.cwd().statFile(io, draft_path, .{}) catch return 384 << 20;
    return @as(usize, @intCast(st.size)) + (384 << 20);
}

/// 为 CUDA 视觉编码器预留显存（mmproj 权重 + 工作缓冲/cuBLAS workspace）。
pub fn projectorVramReserve(io: Io, projector_path: []const u8) usize {
    const st = Io.Dir.cwd().statFile(io, projector_path, .{}) catch return 896 << 20;
    return @as(usize, @intCast(st.size)) + (896 << 20);
}

/// 从环境变量读取 Muse 并发槽位预算（默认 1）。
pub fn applySlotBudget(load: *wk.engine.Options) void {
    const raw = wk.process_env.get("WUKONG_SLOTS") orelse return;
    const n = std.fmt.parseInt(u32, std.mem.trim(u8, raw, " \t\r\n"), 10) catch return;
    if (n > 0) load.context_slots = n;
}

pub fn configure(map: *const std.process.Environ.Map) void {
    wk.process_env.map = map;
    if (map.get("WUKONG_SIMD_TIER")) |t| wk.engines.qwen35.Engine.setSimdTier(t);
    if (map.get("WUKONG_NO_BATCH") != null) wk.engines.qwen35.no_batch = true;
    if (map.get("WUKONG_NO_PREFIX_CACHE") != null) {
        wk.engines.qwen35.prefix_cache_enabled = false;
        wk.engines.muse_glimmer.prefix_cache_enabled = false;
    }
    if (map.get("WUKONG_PREFIX_STAT") != null) wk.engines.qwen35.prefix_stat = true;
    if (map.get("WUKONG_PREFIX_SLOTS")) |raw| {
        // 先按有符号解析，避免负数转 usize 回绕成巨大值；
        // 0 等价于关闭复用，上限设 64 防止误配吃掉过多显存。
        if (std.fmt.parseInt(i64, std.mem.trim(u8, raw, " \t\r\n"), 10)) |n| {
            if (n <= 0) {
                wk.engines.qwen35.prefix_slots = 0;
                wk.engines.qwen35.prefix_cache_enabled = false;
            } else {
                wk.engines.qwen35.prefix_slots = @min(@as(usize, @intCast(n)), 64);
            }
        } else |_| {}
    }
    if (map.get("WUKONG_PROF") != null) {
        wk.engines.qwen35.prof = true;
        wk.backend_cpu.prof = true;
    }
    if (map.get("WUKONG_PROF_POST") != null) wk.pool.prof_post_only = true;
    if (map.get("WUKONG_STAT") != null) wk.pool.stat_on = true;
    wk.engines.qwen35.cudart_debug_rollback =
        map.get("WUKONG_SPEC_RBDBG") != null;
    if (map.get("WUKONG_SPEC_FASTROLLBACK")) |v| {
        wk.engines.qwen35.spec_fast_rollback =
            !std.mem.eql(u8, std.mem.trim(u8, v, " \t\r\n"), "0");
    }
    wk.engines.qwen35.spec_dummy_alloc =
        map.get("WUKONG_SPEC_DUMMYALLOC") != null;
}

pub fn run(arena: std.mem.Allocator, io: Io, opts: Options, out: *Io.Writer, err_out: *Io.Writer) !void {
    const arch = switch (wk.engine.probeArch(arena, io, opts.path) catch |err| {
        try err_out.print("error: failed to probe '{s}': {s}\n", .{ opts.path, @errorName(err) });
        return err;
    }) {
        .known => |arch| arch,
        .unknown => |name| {
            defer arena.free(name);
            try err_out.print("error: '{s}' declares unsupported architecture = \"{s}\"\n", .{ opts.path, name });
            return error.UnsupportedArchitecture;
        },
    };
    if (arch == .qwen3 and opts.mode != .run) {
        try err_out.writeAll("chat: structured generation supports qwen35, qwen4exp, inkling2_loop, deepseek41 and muse_glimmer\n");
        return error.UnsupportedArchitecture;
    }
    if (arch == .qwen4exp and opts.projector != null) return error.UnsupportedImageInput;
    if (opts.load.max_vram != null and (arch != .qwen4exp or opts.load.backend_kind != .cuda or !wk.backend.cuda_built)) {
        try err_out.writeAll("error: --max-vram requires Qwen4exp with the CUDA backend\n");
        return error.UnsupportedVramLimit;
    }
    var load = opts.load;
    var projector = opts.projector;
    applySlotBudget(&load);
    load.mtp = (arch == .qwen35 or arch == .qwen4exp) and opts.speculate and !std.mem.eql(u8, wk.process_env.get("WUKONG_SPEC_MTP") orelse "1", "0");
    if (!opts.speculate and (load.draft_path != null or load.draft_max != null)) {
        try err_out.writeAll("推测解码已关闭，无法使用 --dspark 或 --draft-max\n");
        return error.UnsupportedOption;
    }
    if (arch == .inkling2_loop) {
        if (opts.projector != null) {
            try err_out.writeAll("Inkling 不支持 --mmproj\n");
            return error.UnsupportedOption;
        }
        if (opts.speculate and load.draft_path == null) {
            load.draft_path = try std.fs.path.join(arena, &.{ std.fs.path.dirname(opts.path) orelse ".", "dspark-Inkling-2-Mini-Q8_0.gguf" });
            std.Io.Dir.cwd().access(io, load.draft_path.?, .{}) catch |err| {
                try err_out.print("无法访问草稿模型 {s} ({s})，可用 --dspark FILE 指定路径或 --no-spec 关闭推测解码\n", .{ load.draft_path.?, @errorName(err) });
                return err;
            };
        }
        if (load.draft_path) |draft| load.vram_reserve = draftVramReserve(io, draft);
    }
    if (arch == .muse_glimmer) {
        const need_draft = opts.speculate and load.draft_path == null;
        const need_projector = opts.mode == .serve and projector == null;
        if (need_draft or need_projector) {
            const companions = discoverCompanions(arena, io, opts.path) catch Companions{};
            if (need_draft and companions.draft != null) {
                const draft = companions.draft.?;
                load.draft_path = draft;
                std.debug.print("[muse-glimmer] 自动发现草稿模型 {s}\n", .{draft});
            }
            if (need_projector and companions.projector != null) {
                const proj = companions.projector.?;
                projector = proj;
                std.debug.print("[muse-glimmer] 自动发现 mmproj {s}\n", .{proj});
            }
        }
        if (load.draft_path) |draft| load.vram_reserve = draftVramReserve(io, draft);
        if (opts.mode == .serve and projector != null and load.backend_kind == .cuda) {
            load.vram_reserve += projectorVramReserve(io, projector.?);
        }
    }
    var engine: wk.engine.Engine = undefined;
    engine.load(arch, arena, io, opts.path, load) catch |err| {
        try err_out.print("error: failed to load '{s}': {s}\n", .{ opts.path, @errorName(err) });
        return err;
    };
    defer engine.deinit();
    var tok = if (engine.loadedSource()) |src| try wk.tokenizer.Tokenizer.initFromSource(arena, io, src) else try wk.tokenizer.Tokenizer.initFromGguf(arena, engine.metadata() orelse return error.MissingTokenizerData);
    defer tok.deinit();
    if (opts.mode != .run) switch (engine) {
        .qwen3 => unreachable,
        inline else => |*e| {
            if (opts.mode == .chat) return runStructuredChat(arena, io, e, &tok, opts.text, opts.n_predict, opts.timings, out, err_out, engine.chatTemplate()) catch |err| {
                try err_out.print("chat: {s}\n", .{@errorName(err)});
                return err;
            };
            const vision = @import("../server/vision.zig");
            const supports_vision = @TypeOf(e.*) == wk.engines.qwen35.Engine or @TypeOf(e.*) == wk.engines.muse_glimmer.Engine;
            const encoder = if (supports_vision and projector != null)
                vision.Encoder.open(arena, io, projector.?, opts.load.threads, e.cfg.hidden, opts.load.backend_kind == .cuda) catch |err| {
                    try err_out.print("vision encoder: {s}\n", .{@errorName(err)});
                    try err_out.flush();
                    return err;
                }
            else
                null;
            defer if (encoder) |v| v.close();
            return @import("../server/http.zig").serve(arena, io, e, &tok, opts.model, opts.host, opts.port, encoder, opts.path, opts.load.adapter_path) catch |err| {
                try err_out.print("serve: {s}\n", .{@errorName(err)});
                return err;
            };
        },
    };
    // token 文件用于与其他引擎逐 ID 对齐，不经过对话模板或再次分词。
    const prompt = if (opts.tokens_file) |path| prompt: {
        const data = try std.Io.Dir.cwd().readFileAlloc(io, path, arena, .limited(16 << 20));
        var ids: std.ArrayList(u32) = .empty;
        var it = std.mem.tokenizeAny(u8, data, ", \t\r\n");
        const vocab_len: u32 = @intCast(tok.vocab_size);
        while (it.next()) |item| {
            const id = std.fmt.parseInt(u32, item, 10) catch return error.InvalidTokenId;
            if (id >= vocab_len) return error.InvalidTokenId;
            try ids.append(arena, id);
        }
        if (ids.items.len == 0) return error.EmptyPrompt;
        break :prompt try ids.toOwnedSlice(arena);
    } else if (arch == .deepseek41) prompt: {
        const context = try std.json.Stringify.valueAlloc(arena, .{ .messages = .{.{ .role = "user", .content = opts.text }}, .add_generation_prompt = true, .enable_thinking = false }, .{});
        const value = try std.json.parseFromSliceLeaky(std.json.Value, arena, context, .{});
        const parts = wk.chat_template.renderDeepseek41(arena, value) catch |err| {
            try err_out.print("chat: {s}\n", .{@errorName(err)});
            return err;
        };
        break :prompt try tok.encodeParts(arena, parts);
    } else if (arch == .muse_glimmer) prompt: {
        const context = try std.json.Stringify.valueAlloc(arena, .{ .messages = .{.{ .role = "user", .content = opts.text }}, .add_generation_prompt = true }, .{});
        const value = try std.json.parseFromSliceLeaky(std.json.Value, arena, context, .{});
        const bos: []const u8 = if (engine.loadedSource()) |src| (src.tokenizer_bos_token orelse "") else "";
        const parts = wk.chat_template.renderMuse(arena, value, bos) catch |err| {
            try err_out.print("chat: {s}\n", .{@errorName(err)});
            return err;
        };
        break :prompt try tok.encodeParts(arena, parts);
    } else if (arch != .qwen3 and engine.chatTemplate() != null) prompt: {
        const context = try std.json.Stringify.valueAlloc(arena, .{ .messages = .{.{ .role = "user", .content = opts.text }}, .add_generation_prompt = true }, .{});
        var value = try std.json.parseFromSliceLeaky(std.json.Value, arena, context, .{});
        if (arch == .qwen35) try value.object.put(arena, "enable_thinking", .{ .bool = false });
        break :prompt try tok.encodeParts(arena, try chat.render(arena, engine.chatTemplate().?, value, err_out));
    } else if (arch == .inkling2_loop) return error.MissingChatTemplate else try tok.encode(arena, try wk.tokenizer.Tokenizer.renderChatTurn(arena, opts.text, false));
    if (arch != .inkling2_loop) try out.print("[prompt: {d} tokens]\n", .{prompt.len});
    switch (engine) {
        .qwen3 => |*e| {
            try out.print(
                "[qwen3: layers={d} hidden={d} heads={d}/{d} hd={d} rotary={d} ff={d}]\n",
                .{ e.cfg.n_layers, e.cfg.hidden, e.cfg.n_heads, e.cfg.n_kv_heads, e.cfg.head_dim, e.cfg.rotary_dim, e.cfg.n_ff },
            );
            try out.flush();
        },
        .qwen35 => |*e| {
            try spec.check(e, arena, prompt, out, err_out);
            try out.writeAll("Output: ");
        },
        .qwen4exp, .inkling2_loop, .deepseek41, .muse_glimmer => {},
    }
    try out.flush();
    var stream = StreamCtx{ .out = out, .tok = &tok, .arena = arena };
    const n_predict = if (opts.n_predict == 0) engine.maxContext() else opts.n_predict;
    const res = engine.generate(arena, prompt, n_predict, StreamCtx.onToken, &stream, out) catch |err| {
        if (wk.process_env.get("WUKONG_DEBUG_ERR") != null) try err_out.print("generate error: {s}\n", .{@errorName(err)});
        return err;
    };
    if (arch == .qwen35 and wk.engines.qwen35.prefix_stat) {
        try err_out.print("PREFIX hit={d} saved={d} prompt={d}\n", .{ res.prefix_hit, res.prefix_saved, prompt.len });
        try err_out.flush();
    }
    if (arch == .inkling2_loop) {
        try out.print("\nPrefill: {d} tokens in {d:.3} s\nGenerate: {d} tokens in {d:.3} s\n", .{ prompt.len, res.prefill_ms / 1000, res.tokens.len, res.decode_ms / 1000 });
        if (res.spec_rounds > 0) try out.print("Spec: rounds={d} proposed={d} accepted={d}\n", .{ res.spec_rounds, res.spec_proposed, res.spec_accepted });
        return;
    }
    if (arch == .qwen3) {
        if (wk.process_env.get("WUKONG_DUMP_IDS") != null) {
            try out.print("IDS:", .{});
            for (res.tokens) |id| try out.print(" {d}", .{id});
            try out.print("\n", .{});
        }

        try out.print("\n\n-------------------\n", .{});
        try out.print("Prefill: {d} tokens in {d:.3} s\n", .{ prompt.len, res.prefill_ms / 1000.0 });
        try out.print("Generate: {d} tokens in {d:.3} s  ({d:.2} tok/s)\n", .{
            res.tokens.len,
            res.decode_ms / 1000.0,
            if (res.decode_ms > 0) @as(f64, @floatFromInt(res.tokens.len)) / (res.decode_ms / 1000.0) else 0.0,
        });
        try out.print("{s}\n", .{if (res.hit_eos)
            "Stop reason: EOS"
        else if (res.hit_context_limit)
            "Stop reason: context limit reached"
        else
            "Stop reason: max tokens reached"});
        if (res.spec_rounds > 0) {
            try out.print(
                "Spec: rounds={d} proposed={d} accepted={d} ({d:.3} per round) -> acceptance length {d:.3}\n",
                .{
                    res.spec_rounds,
                    res.spec_proposed,
                    res.spec_accepted,
                    @as(f64, @floatFromInt(res.spec_accepted)) / @as(f64, @floatFromInt(res.spec_rounds)),
                    // 接受长度包含目标每轮额外生成的一个词元。
                    1.0 + @as(f64, @floatFromInt(res.spec_accepted)) / @as(f64, @floatFromInt(res.spec_rounds)),
                },
            );
        }
        return;
    }
    try out.print("\n\n-------------------\n", .{});
    try printTimings(out, prompt.len, res);
    if (wk.process_env.get("WUKONG_DUMP_IDS") != null) {
        try out.print("IDS:", .{});
        for (res.tokens) |id| try out.print(" {d}", .{id});
        try out.print("\n", .{});
    }
    if (arch == .qwen35 and wk.engines.qwen35.prof) {
        engine.qwen35.profBackendReport();
        wk.engines.qwen35.profReport();
        wk.backend_cpu.profReportMatvec();
    }
    try out.flush();
}

const ChatStream = struct {
    parser: wk.chat_output.Parser,
    tokenizer: *const wk.tokenizer.Tokenizer,
    failure: ?anyerror = null,

    fn consume(ctx: ?*anyopaque, token: u32) void {
        const self: *ChatStream = @ptrCast(@alignCast(ctx.?));
        if (self.failure != null) return;
        self.push(token) catch |err| {
            self.failure = err;
        };
    }

    fn push(self: *ChatStream, token: u32) !void {
        try self.parser.feedToken(self.tokenizer, token);
    }
};

fn printTimings(out: *Io.Writer, input_tokens: usize, res: wk.engines.common.GenResult) !void {
    try out.print("Prefill: {d} tokens in {d:.3} s  ({d:.2} tok/s)\n", .{
        input_tokens,
        res.prefill_ms / 1000.0,
        if (res.prefill_ms > 0) @as(f64, @floatFromInt(input_tokens)) / (res.prefill_ms / 1000.0) else 0.0,
    });
    try out.print("Generate: {d} tokens in {d:.3} s  ({d:.2} tok/s)\n", .{
        res.tokens.len,
        res.decode_ms / 1000.0,
        if (res.decode_ms > 0) @as(f64, @floatFromInt(res.tokens.len)) / (res.decode_ms / 1000.0) else 0.0,
    });
    if (res.spec_rounds > 0) {
        try out.print(
            "Spec: rounds={d} proposed={d} accepted={d}  accept-rate={d:.1}%  mean-accepted={d:.2}  [{d:.2} tokens/round]\n",
            .{
                res.spec_rounds,
                res.spec_proposed,
                res.spec_accepted,
                if (res.spec_proposed > 0) 100.0 * @as(f64, @floatFromInt(res.spec_accepted)) / @as(f64, @floatFromInt(res.spec_proposed)) else 0.0,
                if (res.spec_rounds > 0) @as(f64, @floatFromInt(res.spec_accepted)) / @as(f64, @floatFromInt(res.spec_rounds)) else 0.0,
                if (res.spec_rounds > 0) @as(f64, @floatFromInt(res.spec_accepted + res.spec_rounds)) / @as(f64, @floatFromInt(res.spec_rounds)) else 0.0,
            },
        );
        if (wk.process_env.get("WUKONG_SPEC_POSSTAT") != null) {
            try out.print("Spec-pos:", .{});
            for (res.spec_pos_reached, 0..) |n, k| {
                if (n == 0) continue;
                try out.print(" acc{d}={d}", .{ k, n });
            }
            try out.print("\n", .{});
        }
    }
    try out.print("{s}\n", .{if (res.hit_eos)
        "Stop reason: EOS"
    else if (res.hit_context_limit)
        "Stop reason: context limit reached"
    else
        "Stop reason: max tokens reached"});
}

fn runStructuredChat(arena: std.mem.Allocator, io: Io, e: anytype, tok: *wk.tokenizer.Tokenizer, path: []const u8, n_predict: usize, timings: bool, out: *Io.Writer, err_out: *Io.Writer, template_source: ?[]const u8) !void {
    const data = try Io.Dir.cwd().readFileAlloc(io, path, arena, .unlimited);
    var context = try std.json.parseFromSliceLeaky(std.json.Value, arena, data, .{});
    if (context != .object) return error.ExpectedChatContext;
    try context.object.put(arena, "add_generation_prompt", .{ .bool = true });
    const tools = context.object.get("tools") orelse std.json.Value.null;
    if (tools != .array and tools != .null) return error.ExpectedToolArray;
    const muse_bos: []const u8 = if (@TypeOf(e.*) == wk.engines.muse_glimmer.Engine) (e.loaded.tokenizer_bos_token orelse "") else "";
    const parts = if (@TypeOf(e.*) == wk.engines.deepseek41.Engine)
        try wk.chat_template.renderDeepseek41(arena, context)
    else if (@TypeOf(e.*) == wk.engines.muse_glimmer.Engine)
        try wk.chat_template.renderMuse(arena, context, muse_bos)
    else
        try chat.render(arena, template_source orelse return error.MissingChatTemplate, context, err_out);
    const prompt = try tok.encodeParts(arena, parts);
    const thinking = context.object.get("enable_thinking") orelse std.json.Value.null;
    var nonce: [16]u8 = undefined;
    io.random(&nonce);
    const prefix = try std.fmt.allocPrint(arena, "call_{x}", .{&nonce});
    const family: wk.chat_output.Family = if (@TypeOf(e.*) == wk.engines.inkling2_loop.Engine)
        .inkling
    else if (@TypeOf(e.*) == wk.engines.muse_glimmer.Engine)
        .muse
    else if (@TypeOf(e.*) == wk.engines.deepseek41.Engine)
        .deepseek
    else
        .qwen35;
    var stream = ChatStream{ .parser = wk.chat_output.Parser.init(arena, family, tools, prefix, if (@TypeOf(e.*) == wk.engines.qwen4exp.Engine or @TypeOf(e.*) == wk.engines.deepseek41.Engine) tok.endsInThinking(prompt) else thinking == .bool and thinking.bool), .tokenizer = tok };
    const limit = if (n_predict == 0) @as(usize, @intCast(e.limit)) else n_predict;
    const result = try e.generate(arena, prompt, limit, ChatStream.consume, &stream);
    if (timings) {
        try printTimings(err_out, prompt.len, result);
        try err_out.flush();
    }
    if (stream.failure) |err| return err;
    const message = try stream.parser.finish(!result.hit_eos);
    const reason: []const u8 = if (!result.hit_eos) "length" else if (message.tool_calls.len != 0) "tool_calls" else "stop";
    try std.json.Stringify.value(.{ .message = message, .finish_reason = reason }, .{}, out);
    try out.writeByte('\n');
    try out.flush();
}
