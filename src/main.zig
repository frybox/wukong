const std = @import("std");
const Io = std.Io;

const wk = @import("engine");
const detectCli = @import("detect/cli.zig");
const inspect = @import("cli/inspect.zig");
const inference_args = @import("cli/inference_args.zig");
const caps = @import("cli/caps.zig");
const adapter_cli = @import("cli/adapter.zig");
const tune_cli = @import("cli/tune.zig");

const inference = @import("cli/inference.zig");

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;

pub fn main(init: std.process.Init) !void {
    // 提前加载 CUDA 模块，避免 cuBLAS 首个 GEMM 的惰性加载阻塞在预填充中。
    if (comptime @import("builtin").os.tag != .windows) {
        if (init.environ_map.get("CUDA_MODULE_LOADING") == null)
            _ = setenv("CUDA_MODULE_LOADING", "EAGER", 1);
    }
    inference.configure(init.environ_map);
    const arena: std.mem.Allocator = init.arena.allocator();
    const io = init.io;
    // 初始化处理日志（~/.wukong/logs/wukong-*.log，按日期与大小轮转）。
    // 失败时只影响日志，继续运行。
    if (wk.logger.Logger.init(io, init.arena, init.arena.allocator())) |l| {
        wk.logger.g_logger = l;
    } else |_| {}

    var stdout_buffer: [1 << 16]u8 = undefined;
    var stdout_file_writer: Io.File.Writer = .init(.stdout(), io, &stdout_buffer);
    const out = &stdout_file_writer.interface;

    var stderr_buffer: [4096]u8 = undefined;
    var stderr_file_writer: Io.File.Writer = .init(.stderr(), io, &stderr_buffer);
    const err_out = &stderr_file_writer.interface;

    // `run` reports failures through `err_out` and returns an error; catching it
    // here keeps the exit status meaningful without dumping a Zig stack trace
    // over the diagnostics the user actually needs.
    const args = try init.minimal.args.toSlice(arena);
    run(arena, io, args, out, err_out) catch |e| {
        // `run` already printed a human-readable message; only add the error
        // name when it did not (e.g. an out-of-memory during printing).
        if (e == error.WriteFailed) err_out.print("error: {s}\n", .{@errorName(e)}) catch {};
        err_out.flush() catch {};
        std.process.exit(1);
    };
    out.flush() catch {};
}

fn run(
    arena: std.mem.Allocator,
    io: Io,
    args: []const [:0]const u8,
    out: *Io.Writer,
    err_out: *Io.Writer,
) !void {
    if (args.len < 2 or isHelp(args[1])) {
        try err_out.writeAll("usage: wukong <file.gguf> ... | run | chat | serve | tui | caps | adapter | detect | plan\n");
        try err_out.flush();
        return error.MissingArgument;
    }

    const cmd = args[1];
    if (std.mem.eql(u8, cmd, "detect") or std.mem.eql(u8, cmd, "plan")) {
        // 硬件探测与选型命令输出到标准输出，退出码由返回值决定。
        if (std.mem.eql(u8, cmd, "detect")) {
            return runDetectCommand(arena, io, args);
        }
        return runPlanCommand(arena, io, args);
    }
    if (std.mem.eql(u8, cmd, "run") or std.mem.eql(u8, cmd, "chat") or std.mem.eql(u8, cmd, "serve") or std.mem.eql(u8, cmd, "tui")) {
        return inference_args.run(arena, io, args, out, err_out);
    }
    if (std.mem.eql(u8, cmd, "caps")) {
        return caps.run(args, out, err_out);
    }
    if (std.mem.eql(u8, cmd, "adapter")) {
        return adapter_cli.run(arena, io, args, out, err_out);
    }
    if (std.mem.eql(u8, cmd, "tune")) {
        return tune_cli.run(arena, io, args, out, err_out);
    }
    if (std.mem.eql(u8, cmd, "eval")) {
        try err_out.print("error: `wukong {s}` is not implemented yet\n", .{cmd});
        try err_out.flush();
        return error.InvalidArgument;
    }
    return inspect.run(arena, io, args, out, err_out);
}

fn runDetectCommand(a: std.mem.Allocator, io: Io, args: []const [:0]const u8) !void {
    var json = false;
    var i: usize = 2;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--json")) {
            json = true;
        } else return badArgs();
    }
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try detectCli.runDetect(io, a, &out, json);
    try Io.File.stdout().writeStreamingAll(io, out.items);
}

fn runPlanCommand(a: std.mem.Allocator, io: Io, args: []const [:0]const u8) !void {
    const str_args: []const []const u8 = try a.dupe([]const u8, @as([]const []const u8, args));
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    _ = detectCli.runPlan(io, a, &out, str_args) catch |err| switch (err) {
        error.BadArgs => return badArgs(),
        error.Reported => return error.Reported,
        else => return err,
    };
    try Io.File.stdout().writeStreamingAll(io, out.items);
}

fn badArgs() error{BadArguments} {
    std.debug.print("wukong: 无效参数\n", .{});
    return error.BadArguments;
}

fn isHelp(arg: []const u8) bool {
    return std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "help");
}

test {
    // 汇总 HTTP 协议入口与输出解析的单元测试。
    _ = @import("server/http.zig");
    // `-Dcuda=true` 时测试二进制链接 iq_tables_host.o，它引用 engine 模块
    // iq_tables.zig 的导出表；从测试根模块引用一次，保证这些符号被发射。
    std.testing.refAllDecls(wk.iq_tables);
}
