const std = @import("std");
const builtin = @import("builtin");
const wk = @import("engine");
const messages_api = @import("messages.zig");
const responses = @import("responses.zig");
const Allocator = std.mem.Allocator;
const Bytes = []const u8;
const Io = std.Io;
const Request = std.http.Server.Request;
const Engine = wk.engines.qwen35.Engine;
const common = wk.engines.common;
const Tokenizer = wk.tokenizer.Tokenizer;
const eq = std.mem.eql;

const chat = @import("chat_completions.zig");
const Input = chat.Input;
const get = @import("json.zig").get;
const vision = @import("vision.zig");

fn nowNs(io: Io) i96 {
    return Io.Clock.Timestamp.now(io, .awake).raw.nanoseconds;
}

fn envU64(name: []const u8, fallback: u64) u64 {
    const raw = wk.process_env.get(name) orelse return fallback;
    return std.fmt.parseInt(u64, std.mem.trim(u8, raw, " \t\r\n"), 10) catch fallback;
}

/// SSE 静默期间的心跳间隔（秒）；0 表示关闭。默认 10 秒，低于代理和
/// 客户端常见的 30 秒空闲超时。
fn ssePingNs() i96 {
    const raw = wk.process_env.get("WUKONG_SSE_PING_INTERVAL") orelse return 10 * std.time.ns_per_s;
    const n = std.fmt.parseInt(i64, std.mem.trim(u8, raw, " \t\r\n"), 10) catch return 10 * std.time.ns_per_s;
    if (n <= 0) return 0;
    return @as(i96, n) * std.time.ns_per_s;
}

fn connectionTimeout() Io.Timeout {
    const secs = envU64("WUKONG_CONNECTION_TIMEOUT", 60);
    if (secs == 0) return .none;
    return .{ .duration = .{ .raw = Io.Duration.fromSeconds(@intCast(secs)), .clock = .awake } };
}

/// 带 60 秒读/写超时的连接包装。直接设置 SO_RCVTIMEO 会让 Zig 的
/// `Io.Threaded.netRead` 把 EAGAIN 当成内部错误并在 Debug 构建 panic，
/// 因此这里通过 `operateTimeout` 在单次网络操作上设置超时。
const TimedStreamReader = struct {
    const Self = @This();
    io: Io,
    stream: Io.net.Stream,
    timeout: Io.Timeout,
    interface: Io.Reader,
    err: ?anyerror = null,

    fn init(stream: Io.net.Stream, io: Io, buffer: []u8) Self {
        return .{
            .io = io,
            .stream = stream,
            .timeout = connectionTimeout(),
            .interface = .{
                .vtable = &.{ .stream = streamImpl, .readVec = readVec },
                .buffer = buffer,
                .seek = 0,
                .end = 0,
            },
        };
    }
    fn streamImpl(io_r: *Io.Reader, io_w: *Io.Writer, limit: Io.Limit) Io.Reader.StreamError!usize {
        const dest = limit.slice(try io_w.writableSliceGreedy(1));
        var data: [1][]u8 = .{dest};
        const n = try readVec(io_r, &data);
        io_w.advance(n);
        return n;
    }
    fn readVec(io_r: *Io.Reader, data: [][]u8) Io.Reader.Error!usize {
        const r: *Self = @alignCast(@fieldParentPtr("interface", io_r));
        var iovecs_buffer: [8][]u8 = undefined;
        const dest_n, const data_size = try io_r.writableVector(&iovecs_buffer, data);
        const dest = iovecs_buffer[0..dest_n];
        const result = r.io.operateTimeout(.{ .net_read = .{
            .socket_handle = r.stream.socket.handle,
            .data = dest,
        } }, r.timeout) catch |err| {
            r.err = err;
            return error.ReadFailed;
        };
        const read_result = result.net_read catch |err| {
            r.err = err;
            return error.ReadFailed;
        };
        const n = read_result.data_len;
        if (n == 0) return error.EndOfStream;
        if (n > data_size) {
            r.interface.end += n - data_size;
            return data_size;
        }
        return n;
    }
};

const TimedStreamWriter = struct {
    const Self = @This();
    io: Io,
    stream: Io.net.Stream,
    timeout: Io.Timeout,
    interface: Io.Writer,
    err: ?anyerror = null,

    fn init(stream: Io.net.Stream, io: Io, buffer: []u8) Self {
        return .{
            .io = io,
            .stream = stream,
            .timeout = connectionTimeout(),
            .interface = .{
                .vtable = &.{ .drain = drain },
                .buffer = buffer,
            },
        };
    }
    fn drain(io_w: *Io.Writer, data: []const []const u8, splat: usize) Io.Writer.Error!usize {
        const w: *Self = @alignCast(@fieldParentPtr("interface", io_w));
        const result = w.io.operateTimeout(.{ .net_write = .{
            .socket_handle = w.stream.socket.handle,
            .header = io_w.buffered(),
            .data = data,
            .splat = splat,
        } }, w.timeout) catch |err| {
            w.err = err;
            return error.WriteFailed;
        };
        const n = result.net_write catch |err| {
            w.err = err;
            return error.WriteFailed;
        };
        return io_w.consume(n);
    }
};

fn connectionClosed(sock: Io.net.Socket.Handle) bool {
    if (comptime builtin.os.tag == .linux) {
        const poll_rdhup: i16 = 0x2000;
        var fds = [_]std.posix.pollfd{.{ .fd = sock, .events = std.posix.POLL.IN | poll_rdhup, .revents = 0 }};
        const ready = std.posix.poll(&fds, 0) catch return false;
        if (ready == 0) return false;
        const ev = fds[0].revents;
        return (ev & (std.posix.POLL.HUP | std.posix.POLL.ERR | poll_rdhup | std.posix.POLL.NVAL)) != 0;
    } else {
        std.mem.doNotOptimizeAway(sock);
        return false;
    }
}

/// 单个生成任务：HTTP 线程提交，推理 worker 执行，token 队列回传给 HTTP 线程。
/// 任务对象位于 HTTP 线程栈上，在 worker 标记 finished 之前不会释放。
const Job = struct {
    io: Io,
    mu: Io.Mutex = .init,
    cv: Io.Condition = .init,
    id: []const u8 = "",
    prompt: []const u32 = &.{},
    rows: []const common.InputRow = &.{},
    next: u32 = 0,
    n_predict: usize = 0,
    sampling: wk.engine.Sampler.Config = .{},
    cancel: common.Cancel = .{},
    tokens: std.ArrayList(u32) = .empty,
    finished: bool = false,
    result: ?common.GenResult = null,
    failure: ?anyerror = null,
    gen_arena: std.heap.ArenaAllocator,
    enqueued_ns: i96 = 0,
    started_ns: ?i96 = null,
    first_token_ns: ?i96 = null,
    prefill_ms: ?f64 = null,
    prefill_hit: usize = 0,
    /// 上次预填进度上报的新算 token 数与累计耗时，区间速度的基准。
    last_prefill_done: usize = 0,
    last_prefill_elapsed_ms: f64 = 0,

    fn init(io: Io) Job {
        return .{ .io = io, .gen_arena = .init(std.heap.page_allocator) };
    }
    /// 引擎在预填充完成、第一个 token 采样后回调：只记录一次，供 HTTP 线程
    /// 在首 token 到达时打印“生成开始”日志（此时 prefill 耗时已完整可知）。
    fn onPrefill(ctx: ?*anyopaque, ms: f64, hit: usize) void {
        const self: *Job = @ptrCast(@alignCast(ctx orelse return));
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (self.prefill_ms == null) {
            self.prefill_ms = ms;
            self.prefill_hit = hit;
        }
    }
    fn prefillInfo(self: *Job) ?struct { ms: f64, hit: usize } {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (self.prefill_ms) |ms| return .{ .ms = ms, .hit = self.prefill_hit };
        return null;
    }
    /// 长预填充期间引擎每 5 秒回调一次，报告累计新算 token 与耗时，
    /// 以及本次命中缓存的 token 数：`prefill/cache` 显示的合计含缓存。
    /// speed 取上次上报以来的区间平均速度，而非从头到尾的平均。
    fn onPrefillProgress(ctx: ?*anyopaque, done: usize, hit: usize, elapsed_ms: f64) void {
        const self: *Job = @ptrCast(@alignCast(ctx orelse return));
        const interval_ms = elapsed_ms - self.last_prefill_elapsed_ms;
        const speed: f64 = if (interval_ms > 0)
            @as(f64, @floatFromInt(done - self.last_prefill_done)) / (interval_ms / 1000.0)
        else if (elapsed_ms > 0)
            @as(f64, @floatFromInt(done)) / (elapsed_ms / 1000.0)
        else
            0;
        self.last_prefill_done = done;
        self.last_prefill_elapsed_ms = elapsed_ms;
        wk.logger.info("[正在填充] id: {s}, prefill/cache: {d}/{d}, time: {d:.1}s, speed: {d:.1} tok/s", .{
            self.id,
            hit + done,
            hit,
            elapsed_ms / 1000.0,
            speed,
        });
    }
    fn deinit(self: *Job) void {
        self.tokens.deinit(std.heap.page_allocator);
        self.gen_arena.deinit();
    }
    fn onToken(ctx: ?*anyopaque, token: u32) void {
        const self: *Job = @ptrCast(@alignCast(ctx orelse return));
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (self.first_token_ns == null) self.first_token_ns = nowNs(self.io);
        self.tokens.append(std.heap.page_allocator, token) catch {
            if (self.failure == null) self.failure = error.OutOfMemory;
            self.cancel.request();
            return;
        };
        self.cv.broadcast(self.io);
    }
    fn take(self: *Job, buf: []u32) usize {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        const n = @min(buf.len, self.tokens.items.len);
        if (n > 0) {
            @memcpy(buf[0..n], self.tokens.items[0..n]);
            const remain = self.tokens.items.len - n;
            if (remain > 0) std.mem.copyForwards(u32, self.tokens.items[0..remain], self.tokens.items[n..]);
            self.tokens.items.len = remain;
        }
        return n;
    }
    fn wait(self: *Job, timeout_ns: i64) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (self.tokens.items.len > 0 or self.finished) return;
        self.cv.waitTimeout(self.io, &self.mu, .{ .duration = .{ .raw = Io.Duration.fromNanoseconds(timeout_ns), .clock = .awake } }) catch {};
    }
    fn isFinished(self: *Job) bool {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        return self.finished;
    }
    fn finish(self: *Job, result: ?common.GenResult, failure: ?anyerror) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (result) |r| self.result = r;
        if (failure) |f| self.failure = f;
        self.finished = true;
        self.cv.broadcast(self.io);
    }
};

/// 推理调度器：按引擎槽位数启动同等数量的 worker 线程，每个线程固定
/// 占用一个槽位取任务执行；多槽引擎（如 muse_glimmer）上不同请求可
/// 并行生成，单槽引擎仍退化为单线程串行。
fn InferenceWorker(comptime E: type) type {
    return struct {
        const Self = @This();
        io: Io,
        engine: *E,
        mu: Io.Mutex = .init,
        cv: Io.Condition = .init,
        jobs: std.ArrayList(*Job) = .empty,
        pending: std.atomic.Value(usize) = .init(0),
        active: std.atomic.Value(usize) = .init(0),
        stopping: bool = false,
        threads: []std.Thread = &.{},

        fn init(io: Io, engine: *E) Self {
            return .{ .io = io, .engine = engine };
        }
        fn start(self: *Self) !void {
            const n: usize = if (@hasDecl(E, "slotCount")) self.engine.slotCount() else 1;
            self.threads = try std.heap.page_allocator.alloc(std.Thread, @max(n, 1));
            var started: usize = 0;
            errdefer {
                self.threads = self.threads[0..started];
                self.stop();
            }
            for (0..@max(n, 1)) |slot| {
                self.threads[started] = try std.Thread.spawn(.{}, run, .{ self, slot });
                started += 1;
            }
        }
        fn run(self: *Self, slot: usize) void {
            while (true) {
                self.mu.lockUncancelable(self.io);
                while (self.jobs.items.len == 0 and !self.stopping) self.cv.waitUncancelable(self.io, &self.mu);
                if (self.stopping and self.jobs.items.len == 0) {
                    self.mu.unlock(self.io);
                    break;
                }
                const job = self.jobs.orderedRemove(0);
                _ = self.pending.fetchSub(1, .acq_rel);
                _ = self.active.fetchAdd(1, .acq_rel);
                self.mu.unlock(self.io);
                self.execute(job, slot);
                _ = self.active.fetchSub(1, .acq_rel);
            }
        }
        fn execute(self: *Self, job: *Job, slot: usize) void {
            job.mu.lockUncancelable(self.io);
            job.started_ns = nowNs(self.io);
            job.mu.unlock(self.io);
            if (job.cancel.isRequested()) {
                job.finish(null, error.Canceled);
                return;
            }
            // 与 TUI 的界面生成共用同一把生成锁：内嵌 serve 时两者串行，
            // 避免同一引擎的槽位状态被并发访问。
            wk.engine.generation_gate.lockUncancelable(self.io);
            defer wk.engine.generation_gate.unlock(self.io);
            var gen_res: ?common.GenResult = null;
            var gen_err: ?anyerror = null;
            if (comptime (@hasDecl(E, "generateRowsSlot") and @hasDecl(E, "setSlotSampling") and @hasDecl(E, "setSlotPrefillCb"))) {
                self.engine.setSlotSampling(slot, job.sampling);
                // 预填充完成时引擎回调 `Job.onPrefill`，HTTP 线程据此打印“生成开始”；
                // 结束时清除，避免回调作用在已释放的 Job 上。
                self.engine.setSlotPrefillCb(slot, Job.onPrefill, job);
                if (comptime @hasDecl(E, "setSlotPrefillProgressCb")) {
                    self.engine.setSlotPrefillProgressCb(slot, Job.onPrefillProgress, job);
                }
                if (self.engine.generateRowsSlot(job.gen_arena.allocator(), job.prompt, job.rows, job.next, job.n_predict, Job.onToken, job, &job.cancel, slot)) |r| {
                    gen_res = r;
                } else |err| {
                    gen_err = err;
                }
                self.engine.setSlotPrefillCb(slot, null, null);
                if (comptime @hasDecl(E, "setSlotPrefillProgressCb")) {
                    self.engine.setSlotPrefillProgressCb(slot, null, null);
                }
            } else {
                self.engine.sampler = wk.engine.Sampler.init(job.sampling);
                // 预填充完成时引擎回调 `Job.onPrefill`，HTTP 线程据此打印“生成开始”；
                // 结束时清除，避免回调作用在已释放的 Job 上。
                self.engine.prefill_cb = Job.onPrefill;
                self.engine.prefill_ctx = job;
                if (self.engine.generateRows(job.gen_arena.allocator(), job.prompt, job.rows, job.next, job.n_predict, Job.onToken, job, &job.cancel)) |r| {
                    gen_res = r;
                } else |err| {
                    gen_err = err;
                }
                self.engine.prefill_cb = null;
                self.engine.prefill_ctx = null;
            }
            if (gen_err) |err| {
                job.finish(null, err);
                return;
            }
            job.finish(gen_res, null);
        }
        fn submit(self: *Self, job: *Job) !void {
            job.enqueued_ns = nowNs(self.io);
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);
            if (self.stopping) return error.ServerStopping;
            try self.jobs.append(std.heap.page_allocator, job);
            _ = self.pending.fetchAdd(1, .release);
            self.cv.broadcast(self.io);
        }
        fn stop(self: *Self) void {
            self.mu.lockUncancelable(self.io);
            self.stopping = true;
            self.cv.broadcast(self.io);
            self.mu.unlock(self.io);
            for (self.threads) |t| t.join();
            if (self.threads.len != 0) {
                std.heap.page_allocator.free(self.threads);
                self.threads = &.{};
            }
            self.jobs.deinit(std.heap.page_allocator);
        }
    };
}

fn jsonReply(req: *Request, a: Allocator, status: std.http.Status, obj: anytype) !void {
    try req.respond(try std.json.Stringify.valueAlloc(a, obj, .{}), .{ .status = status, .keep_alive = true, .extra_headers = &.{.{ .name = "content-type", .value = "application/json" }} });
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
/// 预填充完成后打印“填充完成”：prompt、缓存命中与 prefill 耗时/速率，参数同请求。
fn logGenerationStart(id: Bytes, prompt_len: usize, prefill_ms: f64, prefix_hit: usize, input: Input) void {
    // 速率按本次新填充的 token 数计算：命中前缀缓存的 token 未重新前向，
    // 计入分子的有效填充数只取 prompt 减去命中数。
    const cached: usize = @min(prefix_hit, prompt_len);
    const new_tokens: usize = prompt_len - cached;
    const pre_tps: f64 = if (prefill_ms > 0) @as(f64, @floatFromInt(new_tokens)) * 1000.0 / prefill_ms else 0;
    const hit_pct: f64 = if (prompt_len > 0) @as(f64, @floatFromInt(cached)) * 100.0 / @as(f64, @floatFromInt(prompt_len)) else 0;
    wk.logger.info("[填充完成] id: {s}, prompt/cache: {d}/{d}, hit: {d:.1}%, prefill time: {d:.1}s, prefill speed: {d:.1} tok/s, stream: {}, images: {d}", .{ id, prompt_len, cached, hit_pct, prefill_ms / 1000.0, pre_tps, input.stream, input.images.len });
}
/// 上下文超限时给出当前提示词 token 数与模型可用上下文，便于定位是
/// 上下文上限问题还是请求本身过长。
fn promptTooLong(req: *Request, a: Allocator, prompt_tokens: usize, context_limit: usize, anthropic: bool) !void {
    const msg = try std.fmt.allocPrint(a, "prompt exceeds model context: prompt_tokens={d} context_length={d}", .{ prompt_tokens, context_limit });
    return problem(req, a, .bad_request, msg, anthropic);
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
    if (@hasField(@TypeOf(e.*), "limit")) return e.limit;
    return e.max_seq;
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
    stopped: bool = false,
    cancelled: bool = false,
    job: ?*Job = null,
    fn chatResponse(self: *const Run) chat.Response {
        return .{ .id = self.id, .model = self.model, .created = self.created };
    }
    fn consume(ctx: ?*anyopaque, id: u32) void {
        const self: *Run = @ptrCast(@alignCast(ctx.?));
        self.push(id) catch |err| {
            if (self.failure == null) self.failure = err;
            self.stopped = true;
            self.cancelled = true;
            if (self.job) |j| j.cancel.request();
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
            self.stopped = true;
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
    vision_mu: Io.Mutex = .init,
    active_connections: std.atomic.Value(usize) = .init(0),
    requests_total: std.atomic.Value(u64) = .init(0),
    requests_completed: std.atomic.Value(u64) = .init(0),
    requests_failed: std.atomic.Value(u64) = .init(0),
    requests_canceled: std.atomic.Value(u64) = .init(0),
    tokens_generated: std.atomic.Value(u64) = .init(0),
    cached_prompt_tokens: std.atomic.Value(u64) = .init(0),
    events: ?wk.tune_events.Recorder = null,

    fn handle(s: *Service, worker: anytype, req: *Request, a: Allocator, sock: Io.net.Socket.Handle) !void {
        const e = worker.engine;
        const E = @TypeOf(e.*);
        const target = req.head.target;
        if (eq(u8, target, "/health") or eq(u8, target, "/healthz") or eq(u8, target, "/v1/health")) {
            if (req.head.method != .GET) return problem(req, a, .method_not_allowed, "expected GET", false);
            return jsonReply(req, a, .ok, .{
                .status = "ok",
                .model = s.model,
                .queue_depth = worker.pending.load(.acquire),
                .active = worker.active.load(.acquire) > 0,
                .connections = s.active_connections.load(.acquire),
                .requests_total = s.requests_total.load(.acquire),
                .requests_completed = s.requests_completed.load(.acquire),
                .requests_failed = s.requests_failed.load(.acquire),
                .requests_canceled = s.requests_canceled.load(.acquire),
                .tokens_generated = s.tokens_generated.load(.acquire),
                .cached_prompt_tokens = s.cached_prompt_tokens.load(.acquire),
            });
        }
        if (eq(u8, target, "/metrics")) {
            if (req.head.method != .GET) return problem(req, a, .method_not_allowed, "expected GET", false);
            const body = try std.fmt.allocPrint(a,
                \\# HELP wukong_queue_depth Number of queued inference jobs.
                \\# TYPE wukong_queue_depth gauge
                \\wukong_queue_depth {d}
                \\# HELP wukong_active Inference worker busy (0/1).
                \\# TYPE wukong_active gauge
                \\wukong_active {d}
                \\# HELP wukong_active_connections Current HTTP connections.
                \\# TYPE wukong_active_connections gauge
                \\wukong_active_connections {d}
                \\# HELP wukong_requests_total Inference requests accepted.
                \\# TYPE wukong_requests_total counter
                \\wukong_requests_total {d}
                \\# HELP wukong_requests_completed_total Inference requests completed.
                \\# TYPE wukong_requests_completed_total counter
                \\wukong_requests_completed_total {d}
                \\# HELP wukong_requests_failed_total Inference requests failed.
                \\# TYPE wukong_requests_failed_total counter
                \\wukong_requests_failed_total {d}
                \\# HELP wukong_requests_canceled_total Inference requests canceled by client.
                \\# TYPE wukong_requests_canceled_total counter
                \\wukong_requests_canceled_total {d}
                \\# HELP wukong_tokens_generated_total Generated tokens across completed jobs.
                \\# TYPE wukong_tokens_generated_total counter
                \\wukong_tokens_generated_total {d}
                \\# HELP wukong_cached_prompt_tokens_total Reused prefix tokens across completed jobs.
                \\# TYPE wukong_cached_prompt_tokens_total counter
                \\wukong_cached_prompt_tokens_total {d}
                \\
            , .{
                worker.pending.load(.acquire),
                @intFromBool(worker.active.load(.acquire) > 0),
                s.active_connections.load(.acquire),
                s.requests_total.load(.acquire),
                s.requests_completed.load(.acquire),
                s.requests_failed.load(.acquire),
                s.requests_canceled.load(.acquire),
                s.tokens_generated.load(.acquire),
                s.cached_prompt_tokens.load(.acquire),
            });
            return req.respond(body, .{ .status = .ok, .keep_alive = true, .extra_headers = &.{.{ .name = "content-type", .value = "text/plain; version=0.0.4; charset=utf-8" }} });
        }
        wk.logger.info("[请求开始] {s} {s}, model: {s}", .{ @tagName(req.head.method), target, s.model });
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
            switch (req.head.method) {
                .GET => {
                    const result = (s.store.responseCopy(a, key) catch return problem(req, a, .internal_server_error, "OutOfMemory", anthropic)) orelse
                        return problem(req, a, .not_found, "unknown response ID", anthropic);
                    return req.respond(result, .{ .keep_alive = true, .extra_headers = &.{.{ .name = "content-type", .value = "application/json" }} });
                },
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
        var input = (if (anthropic) Input.fromValue(a, anth.chat) else if (is_response) Input.fromValue(a, session.chat) else Input.parse(a, data)) catch |err| return problem(req, a, .bad_request, @errorName(err), anthropic);
        if (E == Engine and input.context.object.contains("reasoning_effort")) return problem(req, a, .bad_request, "UnsupportedRequestField", anthropic);
        // Responses 与 Anthropic Messages 暂不输出思考块，沿用关闭思考的请求语义。
        if (anthropic or is_response) try input.context.object.put(a, "enable_thinking", .{ .bool = false });
        if (E == wk.engines.qwen4exp.Engine) {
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
        if (ids.len == 0 or ids.len >= context_limit) return promptTooLong(req, a, ids.len, context_limit, anthropic);
        const prepared = blk: {
            s.vision_mu.lockUncancelable(s.io);
            defer s.vision_mu.unlock(s.io);
            break :blk vision.prepare(a, s.encoder, ids, input.images, s.tok, context_limit) catch |err| switch (err) {
                error.ContextLengthExceeded => return promptTooLong(req, a, ids.len, context_limit, anthropic),
                else => return problem(req, a, .bad_request, @errorName(err), anthropic),
            };
        };
        const prompt = prepared.ids;
        if (prompt.len == 0 or prompt.len >= context_limit) return promptTooLong(req, a, prompt.len, context_limit, anthropic);
        var nonce: [16]u8 = undefined;
        s.io.random(&nonce);
        const id = try std.fmt.allocPrint(a, "{s}{x}", .{ if (anthropic) @as(Bytes, "msg_") else if (is_response) @as(Bytes, "resp_") else @as(Bytes, "chatcmpl-"), &nonce });
        // “生成开始”在预填充完成、首 token 到达时由 generate() 打印，带上
        // prefill 耗时与速率；此处只提交任务。
        const sampling: wk.engine.Sampler.Config = .{
            .temperature = input.temperature,
            .top_p = input.top_p,
            .seed = if (get(input.context, "seed") == .null) std.mem.readInt(u64, nonce[0..8], .little) else input.seed,
            .top_k = if (anthropic) anth.top_k else 0,
        };
        const prefix = try std.fmt.allocPrint(a, "{s}{x}", .{ if (anthropic) @as(Bytes, "toolu_") else @as(Bytes, "call_"), &nonce });
        const family: wk.chat_output.Family = if (E == wk.engines.inkling2_loop.Engine)
            .inkling
        else if (E == wk.engines.muse_glimmer.Engine)
            .muse
        else if (E == wk.engines.deepseek41.Engine)
            .deepseek
        else
            .qwen35;
        var run: Run = .{ .stops = input.stops, .arena = a, .id = id, .model = s.model, .created = Io.Timestamp.now(s.io, .real).toSeconds(), .tok = s.tok, .parser = wk.chat_output.Parser.init(a, family, get(input.context, "tools"), prefix, (E == wk.engines.qwen4exp.Engine or E == wk.engines.deepseek41.Engine) and s.tok.endsInThinking(prompt)) };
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
            body = try req.respondStreaming(&buf, .{ .respond_options = .{ .keep_alive = true, .extra_headers = &.{ .{ .name = "content-type", .value = "text/event-stream" }, .{ .name = "cache-control", .value = "no-cache" } } } });
            run.body = &body;
            if (anthropic) try anth.start(&body) else if (is_response) try session.start(&body) else try run.chatResponse().event(&body, .{ .role = "assistant", .content = "" }, null);
        }
        _ = s.requests_total.fetchAdd(1, .monotonic);
        s.generate(worker, req, a, input, prepared, &run, sampling, sock) catch |err| {
            if (err == error.WriteFailed) {
                _ = s.requests_canceled.fetchAdd(1, .monotonic);
                return err;
            }
            _ = s.requests_failed.fetchAdd(1, .monotonic);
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
        _ = s.requests_completed.fetchAdd(1, .monotonic);
    }

    fn generate(
        s: *Service,
        worker: anytype,
        req: *Request,
        a: Allocator,
        input: Input,
        prepared: vision.Prompt,
        run: *Run,
        sampling: wk.engine.Sampler.Config,
        sock: Io.net.Socket.Handle,
    ) !void {
        const io = s.io;
        const e = worker.engine;
        const prompt = prepared.ids;
        if (s.events) |*ev| ev.logRequest(a, run.id, prompt);
        var job = Job.init(io);
        defer job.deinit();
        job.id = run.id;
        job.prompt = prompt;
        job.rows = prepared.rows;
        job.next = prepared.next;
        job.n_predict = input.limit;
        job.sampling = sampling;
        run.job = &job;
        try worker.submit(&job);

        const ping_ns = ssePingNs();
        var last_write = nowNs(io);
        var tok_buf: [64]u32 = undefined;
        var start_logged = false;
        var decode_start_ns: i96 = 0;
        var last_progress_ns: i96 = 0;
        var last_progress_tok: usize = 0;
        var gen_tok: usize = 0;
        while (true) {
            job.wait(std.time.ns_per_s);
            // 预填充完成回调已登记耗时时打印“生成开始”；无 token 的请求
            // 在完成结算处用 GenResult 兜底。
            if (!start_logged) {
                if (job.prefillInfo()) |info| {
                    logGenerationStart(run.id, prompt.len, info.ms, info.hit, input);
                    start_logged = true;
                    decode_start_ns = nowNs(io);
                    last_progress_ns = decode_start_ns;
                    last_progress_tok = 0;
                }
            }
            while (true) {
                const n = job.take(&tok_buf);
                if (n == 0) break;
                for (tok_buf[0..n]) |id| {
                    if (run.stopped) break;
                    Run.consume(run, id);
                    gen_tok += 1;
                    last_write = nowNs(io);
                }
                if (run.stopped) job.cancel.request();
                if (run.failure != null) job.cancel.request();
            }
            // 长解码期间每 5 秒报告累计已生成 token 与解码耗时；
            // speed 取上次上报以来的区间平均速度，而非从头到尾的平均。
            if (start_logged and !job.isFinished()) {
                const now = nowNs(io);
                if (now - last_progress_ns >= 5 * std.time.ns_per_s) {
                    const prev_ns = last_progress_ns;
                    const prev_tok = last_progress_tok;
                    last_progress_ns = now;
                    last_progress_tok = gen_tok;
                    const decode_ms: f64 = @as(f64, @floatFromInt(now - decode_start_ns)) / 1e6;
                    const interval_ms: f64 = @as(f64, @floatFromInt(now - prev_ns)) / 1e6;
                    wk.logger.info("[正在生成] id: {s}, tokens: {d}, time: {d:.1}s, speed: {d:.1} tok/s", .{
                        run.id,
                        gen_tok,
                        decode_ms / 1000.0,
                        if (interval_ms > 0) @as(f64, @floatFromInt(gen_tok - prev_tok)) / (interval_ms / 1000.0) else 0,
                    });
                }
            }
            if (job.isFinished()) {
                while (true) {
                    const n = job.take(&tok_buf);
                    if (n == 0) break;
                    for (tok_buf[0..n]) |id| {
                        if (run.stopped) break;
                        Run.consume(run, id);
                        last_write = nowNs(io);
                    }
                }
                break;
            }
            if (run.cancelled) {
                job.cancel.request();
                continue;
            }
            if (run.failure != null) {
                job.cancel.request();
                continue;
            }
            if (run.stopped) {
                job.cancel.request();
                continue;
            }
            if (run.body != null and ping_ns > 0) {
                const now = nowNs(io);
                if (now - last_write >= ping_ns) {
                    const body = run.body.?;
                    body.writer.writeAll(":\n\n") catch |err| {
                        if (run.failure == null) run.failure = err;
                        run.cancelled = true;
                        run.stopped = true;
                        job.cancel.request();
                    };
                    if (run.failure == null) body.writer.flush() catch |err| {
                        if (run.failure == null) run.failure = err;
                        run.cancelled = true;
                        run.stopped = true;
                        job.cancel.request();
                    };
                    if (run.failure == null) body.flush() catch |err| {
                        if (run.failure == null) run.failure = err;
                        run.cancelled = true;
                        run.stopped = true;
                        job.cancel.request();
                    };
                    last_write = now;
                }
            }
            if (run.failure == null and connectionClosed(sock)) {
                run.failure = error.WriteFailed;
                run.cancelled = true;
                run.stopped = true;
                job.cancel.request();
            }
        }
        job.mu.lockUncancelable(io);
        const result = job.result;
        const job_failure = job.failure;
        const started_ns = job.started_ns;
        const first_token_ns = job.first_token_ns;
        job.mu.unlock(io);
        run.job = null;
        if (run.failure) |err| {
            if (s.events) |*ev| ev.logResponse(a, run.id, prompt, &[_]u32{}, .{ .stop_reason = "error", .error_kind = @errorName(err) });
            return err;
        }
        if (job_failure) |err| {
            if (s.events) |*ev| ev.logResponse(a, run.id, prompt, &[_]u32{}, .{ .stop_reason = "error", .error_kind = @errorName(err) });
            return err;
        }
        const res = result orelse return error.NoResult;
        run.stopped = run.stopped or run.cancelled;
        if (!start_logged) logGenerationStart(run.id, prompt.len, res.prefill_ms, res.prefix_hit, input);
        {
            const dec_tps: f64 = if (res.decode_ms > 0) @as(f64, @floatFromInt(res.tokens.len)) * 1000.0 / res.decode_ms else 0;
            const queue_ms: f64 = if (started_ns) |st| @as(f64, @floatFromInt(st - job.enqueued_ns)) / 1e6 else 0;
            const wait_ms: f64 = if (first_token_ns) |ft| blk: {
                const base = started_ns orelse job.enqueued_ns;
                break :blk @as(f64, @floatFromInt(ft - base)) / 1e6;
            } else 0;
            wk.logger.info("[生成完成] id: {s}, gen: {d}, queue: {d:.1}ms, ttft: {d:.1}ms, gen time: {d:.1}s, gen speed: {d:.1} tok/s, hit_eos: {}, hit_context_limit: {}, prefix_hit: {d}, prefix_saved: {d}, spec_rounds: {d}, spec_accepted: {d}/{d}", .{
                run.id, res.tokens.len, queue_ms, wait_ms, res.decode_ms / 1000.0, dec_tps, res.hit_eos, res.hit_context_limit, res.prefix_hit, res.prefix_saved, res.spec_rounds, res.spec_accepted, res.spec_proposed,
            });
        }
        if (@TypeOf(e.*) == wk.engines.qwen35.Engine and wk.engines.qwen35.prefix_stat) {
            std.debug.print("PREFIX hit={d} saved={d} prompt={d}\n", .{ e.last_prefix_hit, e.last_prefix_len, prompt.len });
        }
        if (run.failure) |err| return err;
        _ = s.tokens_generated.fetchAdd(res.tokens.len, .monotonic);
        _ = s.cached_prompt_tokens.fetchAdd(res.prefix_hit, .monotonic);
        const msg = try run.parser.finish(!res.hit_eos);
        const reason: Bytes = if (run.stopped) "stop" else if (!res.hit_eos) "length" else if (msg.tool_calls.len > 0) "tool_calls" else "stop";
        const completion = res.tokens.len + @intFromBool(res.hit_eos);
        const usage: chat.Usage = .{ .prompt_tokens = prompt.len, .completion_tokens = completion, .total_tokens = prompt.len + completion, .prompt_tokens_details = .{ .cached_tokens = res.prefix_hit } };
        if (s.events) |*ev| ev.logResponse(a, run.id, prompt, res.tokens, .{
            .duration_ms = res.prefill_ms + res.decode_ms,
            .prefill_ms = res.prefill_ms,
            .decode_ms = res.decode_ms,
            .stop_reason = reason,
        });
        if (run.anthropic) |m| {
            if (msg.content.len > run.sent) try m.delta(msg.content[run.sent..]);
            const final_result = try m.finish(!res.hit_eos, run.matched_stop, msg.tool_calls.len != 0, completion);
            if (run.body) |body| try body.end() else try jsonReply(req, a, .ok, final_result);
            return;
        }
        if (run.response) |r| {
            if (msg.content.len > run.sent) try r.delta(msg.content[run.sent..]);
            r.cached_tokens = res.prefix_hit;
            const final_result = try r.finish(eq(u8, reason, "length"), prompt.len, completion);
            if (run.body) |body| try body.end() else try jsonReply(req, a, .ok, final_result);
            return;
        }
        try run.chatResponse().finish(a, req, run.body, run.sent, run.reasoning_sent, msg, reason, usage, input.include_usage);
    }
};

fn Connection(comptime E: type) type {
    return struct {
        fn main(service: *Service, worker: *InferenceWorker(E), conn: Io.net.Stream) void {
            const io = service.io;
            defer {
                conn.close(io);
                _ = service.active_connections.fetchSub(1, .monotonic);
            }
            var rb: [16384]u8 = undefined;
            var wb: [8192]u8 = undefined;
            var r = TimedStreamReader.init(conn, io, &rb);
            var w = TimedStreamWriter.init(conn, io, &wb);
            var http = std.http.Server.init(&r.interface, &w.interface);
            while (true) {
                var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
                defer arena.deinit();
                var req = http.receiveHead() catch return;
                const reuse = req.head.keep_alive;
                service.handle(worker, &req, arena.allocator(), conn.socket.handle) catch |err| {
                    if (err != error.WriteFailed) wk.logger.errLog("[HTTP 处理失败] error: {s}", .{@errorName(err)});
                    if (err == error.WriteFailed) return;
                };
                if (!reuse) return;
            }
        }
    };
}

/// HTTP 服务：监听、连接线程与推理 worker 的组合。
/// `serve()` 是前台阻塞入口；TUI 内嵌时在后台线程里 `run()`，
/// 退出时 `stop()` 关闭监听并等待 worker 结束。
pub fn Server(comptime E: type) type {
    return struct {
        const Self = @This();
        io: Io,
        service: Service,
        worker: InferenceWorker(E),
        listener: Io.net.Server,
        host: Bytes,
        port: u16,
        stopping: std.atomic.Value(bool) = .init(false),
        stopped: std.atomic.Value(bool) = .init(false),

        pub fn init(io: Io, a: Allocator, e: *E, tok: *Tokenizer, model: Bytes, host: Bytes, port: u16, encoder: ?*vision.Encoder, model_file: Bytes, adapter_path: ?Bytes) !Self {
            var diag: wk.chat_template.Diagnostic = .{};
            const is_ds41 = E == wk.engines.deepseek41.Engine;
            const is_muse = E == wk.engines.muse_glimmer.Engine;
            const template_source: ?[]const u8 = if (@hasField(E, "loaded"))
                e.loaded.chat_template
            else
                e.g.getString("tokenizer.chat_template");
            const template: ?wk.chat_template.Template = if (is_ds41 or is_muse) null else try wk.chat_template.Template.compile(a, template_source orelse return error.MissingChatTemplate, &diag);
            const muse_bos: Bytes = if (is_muse) (e.loaded.tokenizer_bos_token orelse "") else "";
            const events: ?wk.tune_events.Recorder = if (model_file.len > 0)
                wk.tune_events.Recorder.init(a, io, model, model_file, adapter_path) catch null
            else
                null;
            var self: Self = .{
                .io = io,
                .service = .{ .encoder = encoder, .io = io, .tok = tok, .model = model, .created = Io.Timestamp.now(io, .real).toSeconds(), .template = template, .deepseek41 = is_ds41, .muse = is_muse, .muse_bos = muse_bos, .events = events },
                .worker = InferenceWorker(E).init(io, e),
                .listener = undefined,
                .host = host,
                .port = port,
            };
            errdefer self.service.store.deinit();
            const addr = try Io.net.IpAddress.parse(host, port);
            self.listener = try addr.listen(io, .{ .reuse_address = true });
            wk.logger.info("[服务启动] model: {s}, addr: {s}:{d}, context_length: {d}", .{ model, host, port, contextLimit(e) });
            return self;
        }

        /// 启动推理 worker 线程。必须在 `Server` 的地址稳定后调用
        /// （`init` 返回值仍可能被拷贝），worker 线程捕获 `self` 的地址。
        pub fn start(self: *Self) !void {
            try self.worker.start();
        }

        pub fn run(self: *Self) void {
            const max_connections: usize = @intCast(@max(@as(u64, 1), envU64("WUKONG_MAX_CONNECTIONS", 128)));
            while (!self.stopping.load(.acquire)) {
                const conn = self.listener.accept(self.io) catch |err| {
                    if (self.stopping.load(.acquire)) return;
                    wk.logger.warn("[accept 失败] error: {s}", .{@errorName(err)});
                    continue;
                };
                if (self.service.active_connections.load(.acquire) >= max_connections) {
                    conn.close(self.io);
                    continue;
                }
                _ = self.service.active_connections.fetchAdd(1, .acq_rel);
                const thread = std.Thread.spawn(.{}, Connection(E).main, .{ &self.service, &self.worker, conn }) catch |err| {
                    _ = self.service.active_connections.fetchSub(1, .acq_rel);
                    conn.close(self.io);
                    wk.logger.errLog("[启动连接线程失败] error: {s}", .{@errorName(err)});
                    continue;
                };
                thread.detach();
            }
        }

        /// 停止接受新连接；`run()` 在监听被关闭后退出。幂等。
        pub fn stop(self: *Self) void {
            if (self.stopped.swap(true, .acq_rel)) return;
            self.stopping.store(true, .release);
            // 先自连一次唤醒阻塞中的 accept()：Linux 上从另一线程关闭监听
            // 套接字不一定能打断它。连接失败（如监听已关）时忽略。
            if (Io.net.IpAddress.parse(self.host, self.port)) |addr| {
                if (addr.connect(self.io, .{ .mode = .stream })) |stream| {
                    stream.close(self.io);
                } else |_| {}
            } else |_| {}
            self.listener.deinit(self.io);
        }

        pub fn deinit(self: *Self) void {
            self.worker.stop();
            self.service.store.deinit();
        }
    };
}

pub fn serve(a: Allocator, io: Io, e: anytype, tok: *Tokenizer, model: Bytes, host: Bytes, port: u16, encoder: ?*vision.Encoder, model_file: Bytes, adapter_path: ?Bytes) !void {
    const E = @TypeOf(e.*);
    var server = try Server(E).init(io, a, e, tok, model, host, port, encoder, model_file, adapter_path);
    const server_ptr = &server;
    try server_ptr.start();
    defer server_ptr.deinit();
    server_ptr.run();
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
