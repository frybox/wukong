const std = @import("std");
const wk = @import("engine");
const Allocator = std.mem.Allocator;
const Bytes = []const u8;
const Value = std.json.Value;
const json = @import("json.zig");
const get = json.get;
const string = json.string;
const is = json.is;
const eq = std.mem.eql;

fn flag(v: Value) !bool {
    return switch (v) {
        .null => false,
        .bool => v.bool,
        else => error.ExpectedBoolean,
    };
}
fn number(v: Value, default: f32, max: f32) !f32 {
    const n: f64 = switch (v) {
        .null => return default,
        .integer => @floatFromInt(v.integer),
        .float => v.float,
        else => return error.InvalidNumber,
    };
    if (n < 0 or n > max or !std.math.isFinite(n)) return error.InvalidNumber;
    return @floatCast(n);
}
fn positive(v: Value) !usize {
    if (v != .integer or v.integer <= 0) return error.ExpectedPositiveInteger;
    return @intCast(v.integer);
}
fn namedFunction(v: Value) !Value {
    if (!is(get(v, "type"), "function")) return error.ExpectedFunction;
    const f = get(v, "function");
    if ((try string(get(f, "name"))).len == 0) return error.EmptyFunctionName;
    return f;
}

pub const Input = struct {
    images: []const Bytes,
    context: Value,
    stops: []const Bytes,
    stream: bool,
    include_usage: bool,
    limit: usize,
    temperature: f32,
    top_p: f32,
    seed: u64,
    pub fn parse(a: Allocator, raw: Bytes) !Input {
        return fromValue(a, try std.json.parseFromSliceLeaky(Value, a, raw, .{}));
    }
    pub fn fromValue(a: Allocator, value: Value) !Input {
        var obj = value;
        if (obj != .object) return error.ExpectedRequestObject;
        for (obj.object.keys()) |key| {
            for ([_]Bytes{ "model", "messages", "tools", "tool_choice", "temperature", "top_p", "seed", "stream", "stream_options", "max_tokens", "max_completion_tokens", "n", "stop", "reasoning_effort" }) |allowed| {
                if (eq(u8, key, allowed)) break;
            } else return error.UnsupportedRequestField;
        }
        // 服务只运行一个模型，任意模型名都路由到当前模型，仅校验字段类型。
        _ = try string(get(obj, "model"));
        const stream = try flag(get(obj, "stream"));
        const options = get(obj, "stream_options");
        if (options != .null and (!stream or options != .object or options.object.count() > 1 or (options.object.count() == 1 and !options.object.contains("include_usage")))) return error.InvalidStreamOptions;
        const n = get(obj, "n");
        if (n != .null and try positive(n) != 1) return error.OnlyOneChoiceSupported;
        const messages = get(obj, "messages");
        if (messages != .array or messages.array.items.len == 0) return error.ExpectedMessages;
        var images: std.ArrayList(Bytes) = .empty;
        var pending: std.StringHashMapUnmanaged(void) = .empty;
        for (messages.array.items) |*msg| {
            const role = try string(get(msg.*, "role"));
            const assistant = eq(u8, role, "assistant");
            const tool = eq(u8, role, "tool");
            if (!assistant and !tool and !eq(u8, role, "user") and !eq(u8, role, "system")) return error.UnsupportedRole;
            if (tool) {
                const id = try string(get(msg.*, "tool_call_id"));
                if (!pending.remove(id)) return error.UnknownToolCallId;
            } else if (pending.count() != 0) return error.MissingToolResult;
            const calls = get(msg.*, "tool_calls");
            if (calls != .null) {
                if (!assistant or calls != .array or calls.array.items.len == 0) return error.InvalidToolCalls;
                for (calls.array.items) |*call| {
                    const id = try string(get(call.*, "id"));
                    if (id.len == 0 or pending.contains(id)) return error.InvalidToolCallId;
                    try pending.put(a, id, {});
                    var f = try namedFunction(call.*);
                    const args = try std.json.parseFromSliceLeaky(Value, a, try string(get(f, "arguments")), .{});
                    if (args != .object) return error.ExpectedArgumentObject;
                    try f.object.put(a, "arguments", args);
                    try call.object.put(a, "function", f);
                }
            }
            const content = get(msg.*, "content");
            switch (content) {
                .string => {},
                .null => {
                    if (!assistant or calls == .null) return error.ExpectedContent;
                    try msg.object.put(a, "content", .{ .string = "" });
                },
                .array => {
                    var text: std.ArrayList(u8) = .empty;
                    var blocks = json.array(a);
                    const before = images.items.len;
                    for (content.array.items) |part| {
                        if (is(get(part, "type"), "text")) {
                            const item = try string(get(part, "text"));
                            try text.appendSlice(a, item);
                            try blocks.array.append(try json.object(a, .{ .type = "text", .text = item }));
                        } else if (is(get(part, "type"), "image_url") and eq(u8, role, "user")) {
                            const image = get(part, "image_url");
                            const detail = get(image, "detail");
                            if (detail != .null and !is(detail, "auto")) return error.UnsupportedImageDetail;
                            try images.append(a, try string(get(image, "url")));
                            try blocks.array.append(try json.object(a, .{ .type = "image" }));
                        } else return error.UnsupportedContentPart;
                    }
                    try msg.object.put(a, "content", if (before != images.items.len) blocks else json.str(text.items));
                },
                else => return error.ExpectedContent,
            }
        }
        if (pending.count() != 0) return error.MissingToolResult;
        const tools = get(obj, "tools");
        if (tools != .null) {
            if (tools != .array) return error.ExpectedTools;
            for (tools.array.items) |tool| {
                const f = try namedFunction(tool);
                const params = get(f, "parameters");
                if (params != .null and params != .object) return error.InvalidToolParameters;
            }
        }
        const choice = get(obj, "tool_choice");
        if (is(choice, "none")) {
            _ = obj.object.swapRemove("tools");
        } else if (choice != .null and !is(choice, "auto")) return error.UnsupportedToolChoice;
        const old = get(obj, "max_tokens");
        const new = get(obj, "max_completion_tokens");
        if (old != .null and new != .null) return error.ConflictingTokenLimits;
        const seed = get(obj, "seed");
        if (seed != .null and seed != .integer) return error.InvalidSeed;
        const stop = get(obj, "stop");
        var stops: std.ArrayList(Bytes) = .empty;
        switch (stop) {
            .null => {},
            .string => try stops.append(a, stop.string),
            .array => {
                if (stop.array.items.len > 4) return error.InvalidStopSequences;
                for (stop.array.items) |item| try stops.append(a, try string(item));
            },
            else => return error.InvalidStopSequences,
        }
        for (stops.items) |item| if (item.len == 0) return error.InvalidStopSequences;
        try obj.object.put(a, "add_generation_prompt", .{ .bool = true });
        return .{ .images = images.items, .stops = stops.items, .context = obj, .stream = stream, .include_usage = try flag(get(options, "include_usage")), .limit = if (new != .null) try positive(new) else if (old != .null) try positive(old) else 0, .temperature = try number(get(obj, "temperature"), 1, 2), .top_p = try number(get(obj, "top_p"), 1, 1), .seed = if (seed == .integer) @bitCast(seed.integer) else 0 };
    }
};

pub const WireCall = struct { id: Bytes, type: Bytes = "function", function: struct { name: Bytes, arguments: Bytes } };
pub fn wire(a: Allocator, c: wk.chat_output.Call) !WireCall {
    return .{ .id = c.id, .function = .{ .name = c.function.name, .arguments = try std.json.Stringify.valueAlloc(a, c.function.arguments, .{}) } };
}
pub const PromptTokensDetails = struct { cached_tokens: usize };
pub const Usage = struct {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
    prompt_tokens_details: PromptTokensDetails = .{ .cached_tokens = 0 },
};
test "任意模型名都路由到当前服务模型" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const input = try Input.parse(a,
        \\{"model":"any-other-model","messages":[{"role":"user","content":"hi"}]}
    );
    try std.testing.expectEqualStrings("any-other-model", get(input.context, "model").string);
    try std.testing.expectError(error.ExpectedString, Input.parse(a,
        \\{"model":123,"messages":[{"role":"user","content":"hi"}]}
    ));
}

test "助手历史的 reasoning_content 进入模板上下文且不强制关闭思考" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const input = try Input.parse(a,
        \\{"model":"m","messages":[{"role":"user","content":"查天气"},{"role":"assistant","reasoning_content":"先想一下","content":"","tool_calls":[{"id":"a","type":"function","function":{"name":"f","arguments":"{}"}}]},{"role":"tool","tool_call_id":"a","content":"ok"}]}
    );
    const msgs = get(input.context, "messages").array.items;
    try std.testing.expectEqualStrings("先想一下", get(msgs[1], "reasoning_content").string);
    try std.testing.expect(!input.context.object.contains("enable_thinking"));
}

test "工具历史缺少配对结果或携带无效参数时返回请求错误" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try std.testing.expectError(error.UnknownToolCallId, Input.parse(a,
        \\{"model":"q","messages":[{"role":"tool","tool_call_id":"missing","content":"ok"}]}
    ));
    try std.testing.expectError(error.ExpectedArgumentObject, Input.parse(a,
        \\{"model":"q","messages":[{"role":"assistant","tool_calls":[{"id":"a","type":"function","function":{"name":"f","arguments":"[]"}}]}]}
    ));
}

pub const Response = struct {
    id: Bytes,
    model: Bytes,
    created: i64,
    pub fn event(self: Response, body: *std.http.BodyWriter, delta: anytype, reason: ?Bytes) !void {
        const w = &body.writer;
        try w.writeAll("data: ");
        try std.json.Stringify.value(.{ .id = self.id, .object = "chat.completion.chunk", .created = self.created, .model = self.model, .choices = .{.{ .index = 0, .delta = delta, .finish_reason = reason }} }, .{}, w);
        try w.writeAll("\n\n");
        try body.writer.flush();
        try body.flush();
    }
    pub fn finish(self: Response, a: Allocator, req: *std.http.Server.Request, stream: ?*std.http.BodyWriter, sent: usize, reasoning_sent: usize, msg: wk.chat_output.Message, reason: Bytes, usage: Usage, include_usage: bool) !void {
        if (stream) |body| {
            if (msg.reasoning_content.len > reasoning_sent) try self.event(body, .{ .reasoning_content = msg.reasoning_content[reasoning_sent..] }, null);
            if (msg.content.len > sent) try self.event(body, .{ .content = msg.content[sent..] }, null);
            try self.event(body, @as(struct {}, .{}), reason);
            if (include_usage) {
                try body.writer.writeAll("data: ");
                try std.json.Stringify.value(.{ .id = self.id, .object = "chat.completion.chunk", .created = self.created, .model = self.model, .choices = [_]Value{}, .usage = usage }, .{}, &body.writer);
                try body.writer.writeAll("\n\n");
            }
            try body.writer.writeAll("data: [DONE]\n\n");
            try body.end();
            return;
        }
        const calls = try a.alloc(WireCall, msg.tool_calls.len);
        for (msg.tool_calls, calls) |c, *out| out.* = try wire(a, c);
        const message = .{ .role = "assistant", .content = if (msg.content.len == 0 and calls.len > 0) @as(?Bytes, null) else msg.content, .reasoning_content = msg.reasoning_content, .tool_calls = if (calls.len > 0) @as(?[]const WireCall, calls) else null };
        const result = .{ .id = self.id, .object = "chat.completion", .created = self.created, .model = self.model, .choices = .{.{ .index = 0, .message = message, .finish_reason = reason }}, .usage = usage };
        try req.respond(try std.json.Stringify.valueAlloc(a, result, .{}), .{ .keep_alive = true, .extra_headers = &.{.{ .name = "content-type", .value = "application/json" }} });
    }
};
