//! `wukong eval`：在调用方提供的只读 Golden Set 上做确定性（贪心）评测，
//! 输出 JSON 指标（生成健康度、参考精确匹配/token 准确率、耗时与吞吐）。
//!
//! 用法：
//!   wukong eval MODEL.gguf --golden DIR|FILE [--adapter FILE|active] [--json]
//!        [--max-new N] [--limit N] [--threads N] [--ctx-size N] [--backend cpu|cuda]

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const wk = @import("engine");
const eval_mod = wk.tune_eval;

fn usage(err_out: *Io.Writer) !void {
    try err_out.writeAll(
        \\usage: wukong eval MODEL.gguf --golden DIR|FILE [--adapter FILE|active] [--json]
        \\                   [--max-new N] [--limit N] [--threads N] [--ctx-size N]
        \\                   [--backend cpu|cuda]
        \\
    );
    try err_out.flush();
}

pub fn run(arena: Allocator, io: Io, args: []const [:0]const u8, out: *Io.Writer, err_out: *Io.Writer) !void {
    if (args.len < 3) {
        try usage(err_out);
        return error.MissingArgument;
    }
    const model_path: []const u8 = args[2];
    var golden_path: ?[]const u8 = null;
    var adapter_opt: ?[]const u8 = null;
    var json_out = false;
    var max_new: usize = 64;
    var limit: usize = 0;
    var threads: usize = 0;
    var ctx_size: ?u32 = null;
    var backend_name: []const u8 = if (wk.backend.cuda_built) "cuda" else "cpu";
    var i: usize = 3;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) {
            try usage(err_out);
            return error.MissingArgument;
        }
        if (std.mem.eql(u8, a, "--json")) {
            json_out = true;
            continue;
        }
        i += 1;
        if (i >= args.len) {
            try usage(err_out);
            return error.MissingArgument;
        }
        const next = args[i];
        if (std.mem.eql(u8, a, "--golden")) {
            golden_path = next;
        } else if (std.mem.eql(u8, a, "--adapter")) {
            adapter_opt = next;
        } else if (std.mem.eql(u8, a, "--max-new")) {
            max_new = std.fmt.parseInt(usize, next, 10) catch return error.InvalidArgument;
            if (max_new == 0) return error.InvalidArgument;
        } else if (std.mem.eql(u8, a, "--limit")) {
            limit = std.fmt.parseInt(usize, next, 10) catch return error.InvalidArgument;
        } else if (std.mem.eql(u8, a, "--threads")) {
            threads = std.fmt.parseInt(usize, next, 10) catch return error.InvalidArgument;
        } else if (std.mem.eql(u8, a, "--ctx-size")) {
            const v = std.fmt.parseInt(u32, next, 10) catch return error.InvalidArgument;
            ctx_size = v;
        } else if (std.mem.eql(u8, a, "--backend")) {
            backend_name = next;
        } else {
            try usage(err_out);
            return error.InvalidArgument;
        }
    }
    const gpath = golden_path orelse {
        try usage(err_out);
        return error.MissingArgument;
    };
    const use_cuda = std.mem.eql(u8, backend_name, "cuda");
    if (!use_cuda and !std.mem.eql(u8, backend_name, "cpu")) return error.InvalidArgument;
    if (use_cuda and !wk.backend.cuda_built) {
        try err_out.writeAll("error: current build has no CUDA support\n");
        return error.CudaNotBuilt;
    }
    const backend_kind: wk.backend.Kind = if (use_cuda) .cuda else .cpu;

    var adapter_path: ?[]const u8 = null;
    if (adapter_opt) |ap| {
        if (std.mem.eql(u8, ap, "active")) {
            const root = wk.adapter_store.resolveRoot(arena, null) catch |err| {
                try err_out.print("error: failed to resolve tuning root: {s}\n", .{@errorName(err)});
                return err;
            };
            adapter_path = wk.adapter_store.activeAdapterFile(arena, io, root) catch |err| {
                try err_out.print("error: failed to resolve active adapter: {s}\n", .{@errorName(err)});
                return err;
            };
        } else {
            adapter_path = ap;
        }
    }

    const golden = eval_mod.loadGolden(arena, io, gpath) catch |err| {
        try err_out.print("error: failed to load golden set '{s}': {s}\n", .{ gpath, @errorName(err) });
        return err;
    };
    const ncases = if (limit > 0 and limit < golden.cases.len) limit else golden.cases.len;

    const arch = switch (wk.engine.probeArch(arena, io, model_path) catch |err| {
        try err_out.print("error: failed to probe '{s}': {s}\n", .{ model_path, @errorName(err) });
        return err;
    }) {
        .known => |a| a,
        .unknown => |name| {
            defer arena.free(name);
            try err_out.print("error: unsupported architecture = \"{s}\"\n", .{name});
            return error.UnsupportedArchitecture;
        },
    };
    var engine: wk.engine.Engine = undefined;
    const load_opts = wk.engine.Options{
        .context_size = ctx_size,
        .threads = threads,
        .backend_kind = backend_kind,
        .adapter_path = adapter_path,
        .mtp = false,
    };
    engine.load(arch, arena, io, model_path, load_opts) catch |err| {
        try err_out.print("error: failed to load '{s}': {s}\n", .{ model_path, @errorName(err) });
        return err;
    };
    defer engine.deinit();
    // 固定 greedy，保证评测可复现。
    engine.setSampling(.{ .temperature = 0 });
    var tok = if (engine.loadedSource()) |src|
        try wk.tokenizer.Tokenizer.initFromSource(arena, io, src)
    else
        try wk.tokenizer.Tokenizer.initFromGguf(arena, engine.metadata() orelse return error.MissingTokenizerData);
    defer tok.deinit();

    const outcomes = try arena.alloc(eval_mod.CaseOutcome, ncases);
    const max_ctx = engine.maxContext();
    for (golden.cases[0..ncases], 0..) |c, ci| {
        var case_arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer case_arena.deinit();
        const ca = case_arena.allocator();
        const want = c.max_new_tokens orelse max_new;
        const room = if (max_ctx > c.prompt_tokens.len) max_ctx - c.prompt_tokens.len else 0;
        const n_limit = @min(want, room);
        if (n_limit == 0) {
            outcomes[ci] = .{ .id = c.id, .error_kind = "context_limit" };
            continue;
        }
        const res = engine.generateWithHalt(ca, c.prompt_tokens, n_limit, null, null, null) catch |err| {
            outcomes[ci] = .{ .id = c.id, .error_kind = @errorName(err) };
            continue;
        };
        var o = eval_mod.CaseOutcome{
            .id = c.id,
            .generated = res.tokens.len,
            .hit_eos = res.hit_eos,
            .hit_context_limit = res.hit_context_limit,
            .empty = res.tokens.len == 0,
            .truncated = !res.hit_eos and res.tokens.len >= n_limit,
            .repeat_rate = eval_mod.repeatRate(res.tokens),
            .prefill_ms = res.prefill_ms,
            .decode_ms = res.decode_ms,
            .ms = res.prefill_ms + res.decode_ms,
        };
        if (tok.decode(ca, res.tokens)) |text| {
            o.invalid_utf8 = !std.unicode.utf8ValidateSlice(text);
        } else |_| {
            o.invalid_utf8 = true;
        }
        if (c.expected_tokens) |exp| {
            const cmp = eval_mod.compareReference(res.tokens, exp);
            o.exact_match = cmp.exact;
            o.token_accuracy = cmp.accuracy;
        }
        outcomes[ci] = o;
    }
    const metrics = eval_mod.aggregate(outcomes);

    const AdapterInfo = struct { path: []const u8 };
    const adapter_info: ?AdapterInfo = if (adapter_path) |ap| .{ .path = ap } else null;
    const result_json = try std.json.Stringify.valueAlloc(arena, .{
        .schema = @as(u32, 1),
        .evaluated_at = Io.Timestamp.now(io, .real).toSeconds(),
        .model = .{ .path = model_path, .arch = @tagName(arch) },
        .adapter = adapter_info,
        .golden = .{ .path = golden.path, .sha256 = golden.sha256[0..], .cases = golden.cases.len },
        .config = .{ .max_new_tokens = max_new, .greedy = true, .backend = @tagName(backend_kind) },
        .metrics = metrics,
        .cases = outcomes[0..ncases],
    }, .{ .whitespace = .indent_2, .emit_null_optional_fields = false });

    if (json_out) {
        try out.print("{s}\n", .{result_json});
    } else {
        const m = metrics;
        try out.print("eval: {d} cases ({d} failed) golden={s} adapter={s}\n", .{
            m.cases,
            m.failed_cases,
            golden.path,
            adapter_path orelse "-",
        });
        try out.print("  empty_rate={d:.4} truncation_rate={d:.4} invalid_utf8_rate={d:.4} repeat_rate={d:.4}\n", .{ m.empty_rate, m.truncation_rate, m.invalid_utf8_rate, m.repeat_rate });
        if (m.exact_match_rate) |em| {
            try out.print("  reference_cases={d} exact_match_rate={d:.4} token_accuracy={d:.4}\n", .{ m.reference_cases, em, m.token_accuracy orelse 0 });
        }
        try out.print("  output_tokens={d} avg={d:.1} decode_tps={d:.1} total_ms={d:.1}\n", .{ m.total_output_tokens, m.avg_output_tokens, m.decode_tps, m.total_ms });
    }
    try out.flush();
}
