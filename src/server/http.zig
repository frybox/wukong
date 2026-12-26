const std = @import("std");
const wk = @import("engine");
const messages_api = @import("messages.zig");
const responses = @import("responses.zig");
const Allocator = std.mem.Allocator;
const Bytes = []const u8;
const Io = std.Io;
const Request = std.http.Server.Request;
const Engine = wk.engines.qwen35.Engine;
const Tokenizer = wk.tokenizer.Tokenizer;
const eq = std.mem.eql;

const chat = @import("chat_completions.zig");
const Input = chat.Input;
const get = @import("json.zig").get;
const vision = @import("vision.zig");

fn jsonReply(req: *Request, a: Allocator, status: std.http.Status, obj: anytype) !void {
    try req.respond(try std.json.Stringify.valueAlloc(a, obj, .{}), .{ .status = status, .keep_alive = false, .extra_headers = &.{.{ .name = "content-type", .value = "application/json" }} });
}
fn problem(req: *Request, a: Allocator, status: std.http.Status, msg: Bytes, anthropic: bool) !void {
    if (anthropic) return jsonReply(req, a, status, .{ .type = "error", .@"error" = .{ .message = msg, .type = switch (status) {
        .not_found => @as(Bytes, "not_found_error"),
        .payload_too_large => @as(Bytes, "request_too_large"),
        .internal_server_error => @as(Bytes, "api_error"),
        else => @as(Bytes, "invalid_request_error"),
    } } });
    try jsonReply(req, a, status, .{ .@"error" = .{ .message = msg, .type = if (status == .internal_server_error) @as(Bytes, "server_error") else @as(Bytes, "invalid_request_error"), .code = if (status == .not_found) @as(Bytes, "not_found") else @as(Bytes, @tagName(status)) } });
}
// 保留可能跨 token 的停止串前缀，保证普通响应和 SSE 的可见文本相同。
fn stopBoundary(text: Bytes, stops: []const Bytes) struct { visible: usize, stop: bool, sequence: ?Bytes = null } {
    var match: usize = text.len;
    var hold: usize = 0;
    var sequence: ?Bytes = null;
    for (stops) |needle| {
        if (std.mem.indexOf(u8, text, needle)) |i| {
            if (i < match) {
                match = i;
                sequence = needle;
            }
        }
        var n = @min(text.len, needle.len - 1);
        while (n > hold) : (n -= 1) {
            if (std.mem.endsWith(u8, text, needle[0..n])) {
                hold = n;
                break;
            }
        }
    }
    return if (match < text.len) .{ .visible = match, .stop = true, .sequence = sequence } else .{ .visible = text.len - hold, .stop = false };
}
/// 当前 HTTP 接口实际使用的上下文窗口（输入 + 输出）。
fn contextLimit(e: anytype) usize {
    return if (@TypeOf(e.*) == Engine) Engine.max_seq else e.limit;
}
const Run = struct {
    arena: Allocator,
    model: Bytes,
    id: Bytes,
    created: i64,
    parser: wk.chat_output.Parser,
    tok: *Tokenizer,
    body: ?*std.http.BodyWriter = null,
    stops: []const Bytes,
    response: ?*responses.Session = null,
    anthropic: ?*messages_api.Session = null,
    matched_stop: ?Bytes = null,
    sent: usize = 0,
    reasoning_sent: usize = 0,
    call_count: usize = 0,
    failure: ?anyerror = null,
    halt: bool = false,
    fn chatResponse(self: *const Run) chat.Response {
        return .{ .id = self.id, .model = self.model, .created = self.created };
    }
    fn consume(ctx: ?*anyopaque, id: u32) void {
        const self: *Run = @ptrCast(@alignCast(ctx.?));
        self.push(id) catch |err| {
            self.failure = err;
            self.halt = true;
        };
    }
    fn push(self: *Run, id: u32) !void {
        try self.parser.feedToken(self.tok, id);
        // Chat Completions 的思考内容单独通过 reasoning_content 增量下发。
        if (self.body != null and self.anthropic == null and self.response == null) {
            const pending_reasoning = self.parser.reasoning.items[self.reasoning_sent..];
            if (pending_reasoning.len != 0 and std.unicode.utf8ValidateSlice(pending_reasoning)) {
                try self.chatResponse().event(self.body.?, .{ .reasoning_content = pending_reasoning }, null);
                self.reasoning_sent += pending_reasoning.len;
            }
        }
        const pending = self.parser.content.items[self.sent..];
        const boundary = stopBoundary(pending, self.stops);
        if (boundary.stop) {
            self.halt = true;
            self.matched_stop = boundary.sequence;
            self.parser.content.items.len = self.sent + boundary.visible;
        }
        const text = pending[0..boundary.visible];
        if (text.len != 0 and std.unicode.utf8ValidateSlice(text)) {
            if (self.anthropic) |m| try m.delta(text) else if (self.response) |r| try r.delta(text) else if (self.body != null) try self.chatResponse().event(self.body.?, .{ .content = text }, null);
            self.sent += text.len;
        }
        if ((self.anthropic != null or self.response != null or self.body != null) and self.call_count < self.parser.calls.items.len) {
            const parsed = self.parser.calls.items[self.call_count];
            if (self.anthropic) |m| {
                try m.call(parsed.id, parsed.function.name, parsed.function.arguments);
                self.call_count += 1;
                return;
            }
            const call = try chat.wire(self.arena, parsed);
            if (self.response) |r| try r.call(call.id, call.function.name, call.function.arguments) else try self.chatResponse().event(self.body.?, .{ .tool_calls = .{.{ .index = self.call_count, .type = call.type, .id = call.id, .function = call.function }} }, null);
            self.call_count += 1;
        }
    }
};
const Service = struct {
    encoder: ?*vision.Encoder,
    tok: *Tokenizer,
    template: ?wk.chat_template.Template,
    deepseek41: bool = false,
    muse: bool = false,
    muse_bos: Bytes = "",
    model: Bytes,
    created: i64,
    io: Io,
    store: responses.Store = .{},
    fn handle(s: *Service, e: anytype, req: *Request, a: Allocator) !void {
        const target = req.head.target;
        wk.logger.info("请求开始：{s} {s} model={s}", .{ @tagName(req.head.method), target, s.model });
        if (eq(u8, target, "/v1/models")) {
            if (req.head.method != .GET) return problem(req, a, .method_not_allowed, "expected GET", false);
            // 不同 OpenAI 兼容客户端读取的上下文字段名不一致，同时给出常见别名；
            // Grok 读取 context_window / contextWindow 并据此设置自动压缩阈值。
            const limit = contextLimit(e);
            return jsonReply(req, a, .ok, .{ .object = "list", .data = .{.{
                .id = s.model,
                .object = "model",
                .created = s.created,
                .owned_by = "wukong",
                .context_window = limit,
                .contextWindow = limit,
                .context_length = limit,
                .max_model_len = limit,
            }} });
        }
        const anthropic = eq(u8, target, "/v1/messages");
        const route_prefix = "/v1/responses/";
        if (std.mem.startsWith(u8, target, route_prefix)) {
            const key = target[route_prefix.len..];
            const result = s.store.response(key) orelse return problem(req, a, .not_found, "unknown response ID", anthropic);
            switch (req.head.method) {
                .GET => return req.respond(result, .{ .keep_alive = false, .extra_headers = &.{.{ .name = "content-type", .value = "application/json" }} }),
                .DELETE => {
                    _ = s.store.remove(key);
                    return jsonReply(req, a, .ok, .{ .id = key, .object = "response.deleted", .deleted = true });
                },
                else => return problem(req, a, .method_not_allowed, "expected GET or DELETE", anthropic),
            }
        }
        const is_response = eq(u8, target, "/v1/responses");
        if (!anthropic and !is_response and !eq(u8, target, "/v1/chat/completions")) return problem(req, a, .not_found, "unknown endpoint", anthropic);
        if (req.head.method != .POST) return problem(req, a, .method_not_allowed, "expected POST", anthropic);
        if (anthropic) {
            var headers = req.iterateHeaders();
            var version: ?Bytes = null;
            while (headers.next()) |h| {
                if (std.ascii.eqlIgnoreCase(h.name, "anthropic-version")) version = h.value;
            }
            if (version == null or !eq(u8, version.?, "2023-06-01")) return problem(req, a, .bad_request, "expected anthropic-version: 2023-06-01", true);
        }
        const reader = try req.readerExpectContinue(&.{});
        const data = reader.allocRemaining(a, .limited(8 * 1024 * 1024)) catch |err| return problem(req, a, if (err == error.StreamTooLong) .payload_too_large else .bad_request, @errorName(err), anthropic);
        var anth: messages_api.Session = undefined;
        if (anthropic) anth = messages_api.Session.init(a, data) catch |err| return problem(req, a, .bad_request, @errorName(err), true);
        var session: responses.Session = undefined;
        if (is_response) session = responses.Session.init(a, &s.store, data) catch |err| return problem(req, a, if (err == error.ResponseNotFound) .not_found else .bad_request, @errorName(err), anthropic);
        var input = (if (anthropic) Input.fromValue(a, anth.chat, s.model) else if (is_response) Input.fromValue(a, session.chat, s.model) else Input.parse(a, data, s.model)) catch |err| return problem(req, a, if (err == error.ModelNotFound) .not_found else .bad_request, @errorName(err), anthropic);
        if (@TypeOf(e.*) == Engine and input.context.object.contains("reasoning_effort")) return problem(req, a, .bad_request, "UnsupportedRequestField", anthropic);
        // Responses 与 Anthropic Messages 暂不输出思考块，沿用关闭思考的请求语义。
        if (anthropic or is_response) try input.context.object.put(a, "enable_thinking", .{ .bool = false });
        if (@TypeOf(e.*) == wk.engines.qwen4exp.Engine) {
            // Qwen4 的模板自行协调 effort 与 enable_thinking，包括默认的 high。
            _ = input.context.object.swapRemove("enable_thinking");
        }
        var diag: wk.chat_template.Diagnostic = .{};
        const parts = if (s.template) |tpl| tpl.render(a, input.context, &diag) catch return problem(req, a, .bad_request, diag.message, anthropic) else blk: {
            const fallback = if (s.muse)
                wk.chat_template.renderMuse(a, input.context, s.muse_bos) catch |err| return problem(req, a, .bad_request, @errorName(err), anthropic)
            else
                wk.chat_template.renderDeepseek41(a, input.context) catch |err| return problem(req, a, .bad_request, @errorName(err), anthropic);
            break :blk fallback;
        };
        const ids = try s.tok.encodeParts(a, parts);
        const context_limit: usize = contextLimit(e);
        if (input.limit == 0) input.limit = context_limit;
        const prepared = vision.prepare(a, s.encoder, ids, input.images, s.tok, context_limit) catch |err| return problem(req, a, .bad_request, @errorName(err), anthropic);
        const prompt = prepared.ids;
        if (prompt.len == 0 or prompt.len >= context_limit) return problem(req, a, .bad_request, "prompt exceeds model context", anthropic);
        var nonce: [16]u8 = undefined;
        s.io.random(&nonce);
        const id = try std.fmt.allocPrint(a, "{s}{x}", .{ if (anthropic) @as(Bytes, "msg_") else if (is_response) @as(Bytes, "resp_") else @as(Bytes, "chatcmpl-"), &nonce });
        wk.logger.info("生成开始：id={s} prompt_tokens={d} max_tokens={d} stream={} images={d} stops={d} temp={d:.3} top_p={d:.3}", .{ id, prompt.len, input.limit, input.stream, input.images.len, input.stops.len, input.temperature, input.top_p });
        e.sampler = wk.engine.Sampler.init(.{ .temperature = input.temperature, .top_p = input.top_p, .seed = if (get(input.context, "seed") == .null) std.mem.readInt(u64, nonce[0..8], .little) else input.seed, .top_k = if (anthropic) anth.top_k else 0 });
        const prefix = try std.fmt.allocPrint(a, "{s}{x}", .{ if (anthropic) @as(Bytes, "toolu_") else @as(Bytes, "call_"), &nonce });
        const family: wk.chat_output.Family = if (@TypeOf(e.*) == wk.engines.inkling2_loop.Engine)
            .inkling
        else if (@TypeOf(e.*) == wk.engines.muse_glimmer.Engine)
            .muse
        else if (@TypeOf(e.*) == wk.engines.deepseek41.Engine)
            .deepseek
        else
            .qwen35;
        var run: Run = .{ .stops = input.stops, .arena = a, .id = id, .model = s.model, .created = Io.Timestamp.now(s.io, .real).toSeconds(), .tok = s.tok, .parser = wk.chat_output.Parser.init(a, family, get(input.context, "tools"), prefix, (@TypeOf(e.*) == wk.engines.qwen4exp.Engine or @TypeOf(e.*) == wk.engines.deepseek41.Engine) and s.tok.endsInThinking(prompt)) };
        if (is_response) {
            session.id = id;
            session.created = run.created;
            run.response = &session;
        }
        if (anthropic) {
            anth.id = id;
            anth.input_tokens = prompt.len;
            run.anthropic = &anth;
        }
        var body: std.http.BodyWriter = undefined;
        var buf: [4096]u8 = undefined;
        if (input.stream) {
            body = try req.respondStreaming(&buf, .{ .respond_options = .{ .keep_alive = false, .extra_headers = &.{ .{ .name = "content-type", .value = "text/event-stream" }, .{ .name = "cache-control", .value = "no-cache" } } } });
            run.body = &body;
            if (anthropic) try anth.start(&body) else if (is_response) try session.start(&body) else try run.chatResponse().event(&body, .{ .role = "assistant", .content = "" }, null);
        }
        generate(e, req, a, input, prepared, &run) catch |err| {
            if (err == error.WriteFailed) return err;
            if (!input.stream) return problem(req, a, .internal_server_error, @errorName(err), anthropic);
            if (anthropic) {
                try anth.failed(@errorName(err));
                try body.end();
                return;
            }
            if (is_response) {
                try session.failed(@errorName(err));
                try body.end();
                return;
            }
            try body.writer.writeAll("data: ");
            try std.json.Stringify.value(.{ .@"error" = .{ .type = "server_error", .message = @errorName(err) } }, .{}, &body.writer);
            try body.writer.writeAll("\n\ndata: [DONE]\n\n");
            try body.end();
        };
    }
    fn generate(e: anytype, req: *Request, a: Allocator, input: Input, prepared: vision.Prompt, run: *Run) !void {
        const prompt = prepared.ids;
        const res = try e.generateRows(a, prompt, prepared.rows, prepared.next, input.limit, Run.consume, run, &run.halt);
        {
            const pre_tps: f64 = if (res.prefill_ms > 0) @as(f64, @floatFromInt(prompt.len)) * 1000.0 / res.prefill_ms else 0;
            const dec_tps: f64 = if (res.decode_ms > 0) @as(f64, @floatFromInt(res.tokens.len)) * 1000.0 / res.decode_ms else 0;
            wk.logger.info("生成完成：id={s} prompt_tokens={d} generated_tokens={d} prefill_ms={d:.1} prefill_tok_s={d:.1} decode_ms={d:.1} decode_tok_s={d:.1} ms_per_token={d:.2} hit_eos={} hit_context_limit={} prefix_hit={d} prefix_saved={d} spec_rounds={d} spec_accepted={d}/{d}", .{
                run.id, prompt.len, res.tokens.len, res.prefill_ms, pre_tps, res.decode_ms, dec_tps, res.ms_per_token, res.hit_eos, res.hit_context_limit, res.prefix_hit, res.prefix_saved, res.spec_rounds, res.spec_accepted, res.spec_proposed,
            });
        }
        if (@TypeOf(e.*) == wk.engines.qwen35.Engine and wk.engines.qwen35.prefix_stat) {
            std.debug.print("PREFIX hit={d} saved={d} prompt={d}\n", .{ e.last_prefix_hit, e.last_prefix_len, prompt.len });
        }
        if (run.failure) |err| return err;
        const msg = try run.parser.finish(!res.hit_eos);
        const reason: Bytes = if (run.halt) "stop" else if (!res.hit_eos) "length" else if (msg.tool_calls.len > 0) "tool_calls" else "stop";
        const completion = res.tokens.len + @intFromBool(res.hit_eos);
        const usage: chat.Usage = .{ .prompt_tokens = prompt.len, .completion_tokens = completion, .total_tokens = prompt.len + completion };
        if (run.anthropic) |m| {
            if (msg.content.len > run.sent) try m.delta(msg.content[run.sent..]);
            const result = try m.finish(!res.hit_eos, run.matched_stop, msg.tool_calls.len != 0, completion);
            if (run.body) |body| try body.end() else try jsonReply(req, a, .ok, result);
            return;
        }
        if (run.response) |r| {
            if (msg.content.len > run.sent) try r.delta(msg.content[run.sent..]);
            const result = try r.finish(eq(u8, reason, "length"), prompt.len, completion);
            if (run.body) |body| try body.end() else try jsonReply(req, a, .ok, result);
            return;
        }
        try run.chatResponse().finish(a, req, run.body, run.sent, run.reasoning_sent, msg, reason, usage, input.include_usage);
    }
};

pub fn serve(a: Allocator, io: Io, e: anytype, tok: *Tokenizer, model: Bytes, host: Bytes, port: u16, encoder: ?*vision.Encoder) !void {
    var diag: wk.chat_template.Diagnostic = .{};
    const is_ds41 = @TypeOf(e.*) == wk.engines.deepseek41.Engine;
    const is_muse = @TypeOf(e.*) == wk.engines.muse_glimmer.Engine;
    const template_source: ?[]const u8 = if (@hasField(@TypeOf(e.*), "loaded"))
        e.loaded.chat_template
    else
        e.g.getString("tokenizer.chat_template");
    const template: ?wk.chat_template.Template = if (is_ds41 or is_muse) null else try wk.chat_template.Template.compile(a, template_source orelse return error.MissingChatTemplate, &diag);
    const muse_bos: Bytes = if (is_muse) (e.loaded.tokenizer_bos_token orelse "") else "";
    var service: Service = .{ .encoder = encoder, .io = io, .tok = tok, .model = model, .created = Io.Timestamp.now(io, .real).toSeconds(), .template = template, .deepseek41 = is_ds41, .muse = is_muse, .muse_bos = muse_bos };
    defer service.store.deinit();
    const addr = try Io.net.IpAddress.parse(host, port);
    var listener = try addr.listen(io, .{ .reuse_address = true });
    defer listener.deinit(io);
    wk.logger.info("服务启动：{s} on {s}:{d}", .{ model, host, port });
    while (true) {
        const conn = try listener.accept(io);
        defer conn.close(io);
        var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer arena.deinit();
        var rb: [16384]u8 = undefined;
        var wb: [8192]u8 = undefined;
        var r = conn.reader(io, &rb);
        var w = conn.writer(io, &wb);
        var http = std.http.Server.init(&r.interface, &w.interface);
        var req = http.receiveHead() catch continue;
        service.handle(e, &req, arena.allocator()) catch |err| {
            if (err != error.WriteFailed) wk.logger.errLog("HTTP 处理失败：{s}", .{@errorName(err)});
        };
    }
}

test "停止串跨片段时保留前缀，命中后取第一个停止位置" {
    const stops = &[_]Bytes{ "杭州晴", "晴天" };
    try std.testing.expectEqual(@as(usize, 1), stopBoundary("A杭州", stops).visible);
    const match = stopBoundary("A杭州晴天", stops);
    try std.testing.expect(match.stop and match.visible == 1);
}

test {
    _ = chat;
    _ = responses;
    _ = messages_api;
}
