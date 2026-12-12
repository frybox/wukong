const std = @import("std");
const bc = @import("bytecode.zig");
const Verify = @import("verify.zig").Verify;
const packages = @import("packages.zig");
const vm = @import("vm.zig");
const Dir = std.Io.Dir;
const File = std.Io.File;
const Text = []const u8;

const usage =
    \\ruyi verify [SOURCE|-]                  Check a file or stream source on stdin
    \\ruyi compile SOURCE [-o PROGRAM.rbc]    Compile to Ruyi VM bytecode
    \\ruyi run SOURCE|PROGRAM.rbc [--entry FUNCTION]    Run () -> i32 (default: start)
;

pub fn main(init: std.process.Init) void {
    const status = run(init) catch |err| {
        if (err != error.Reported) std.debug.print("ruyi: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
    if (status != 0) std.process.exit(status);
}

fn run(init: std.process.Init) !u8 {
    const a = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(a);
    if (args.len == 2 and std.mem.eql(u8, args[1], "--help")) {
        try File.stdout().writeStreamingAll(io, usage ++ "\n");
        return 0;
    }
    if (args.len < 2) return badArgs();
    const command = std.meta.stringToEnum(enum { verify, compile, run }, args[1]) orelse return badArgs();
    var diag: Text = "";
    if (command == .verify) {
        if (args.len > 3) return badArgs();
        const path = if (args.len == 3) args[2] else "-";
        verifyStream(a, io, path, &diag) catch |err| return report(path, diag, err);
        return 0;
    }
    if (args.len != 3 and args.len != 5) return badArgs();
    const path = args[2];
    const option: Text = if (command == .compile) "-o" else "--entry";
    if (args.len == 5 and !std.mem.eql(u8, args[3], option)) return badArgs();
    const input = try Dir.cwd().readFileAlloc(io, path, a, .unlimited);
    if (command == .compile) {
        const prefix = path[0 .. path.len - std.fs.path.extension(path).len];
        const dest = if (args.len == 5) args[4] else try std.mem.concat(a, u8, &.{ prefix, ".rbc" });
        const tree = packages.resolveTree(a, path, input, &diag) catch |err| return report(path, diag, err);
        const bytes = bc.compile(a, tree, &diag) catch |err| return report(path, diag, err);
        try writeArtifact(a, io, path, dest, bytes);
        return 0;
    }
    const program = if (std.mem.endsWith(u8, path, ".rbc") or std.mem.startsWith(u8, input, bc.magic))
        bc.load(a, input, &diag) catch |err| return report(path, diag, err)
    else program: {
        const tree = packages.resolveTree(a, path, input, &diag) catch |err| return report(path, diag, err);
        const image = bc.compile(a, tree, &diag) catch |err| return report(path, diag, err);
        break :program bc.load(a, image, &diag) catch |err| return report(path, diag, err);
    };
    const heap = std.heap.smp_allocator;
    const result = vm.run(heap, program, if (args.len == 5) args[4] else "start", &diag) catch |err| {
        defer heap.free(diag);
        return report(path, diag, err);
    };
    return @truncate(@as(u32, @bitCast(result)));
}

fn verifyStream(a: std.mem.Allocator, io: std.Io, path: Text, diag: *Text) !void {
    const stdin = std.mem.eql(u8, path, "-");
    const file = if (stdin) File.stdin() else try Dir.cwd().openFile(io, path, .{});
    defer if (!stdin) file.close(io);
    var verifier = Verify.init(std.heap.smp_allocator, if (stdin) "stdin.ruyi" else path);
    defer verifier.deinit();
    var detail: Text = "";
    errdefer diag.* = a.dupe(u8, detail) catch "verification failed";
    var buffer: [8192]u8 = undefined;
    var offset: usize = 0;
    while (true) {
        const n = file.readStreaming(io, &.{&buffer}) catch |err| switch (err) {
            error.EndOfStream => break,
            else => return err,
        };
        if (n == 0) continue;
        try verifier.feed(buffer[0..n], &detail);
        offset += n;
        if (stdin) try writePrefix(a, io, &verifier, offset);
    }
    try verifier.finish(&detail);
    if (stdin) try File.stdout().writeStreamingAll(io, "{\"status\":\"complete\"}\n");
}

fn appendJsonString(a: std.mem.Allocator, out: *std.ArrayList(u8), text: Text) !void {
    try out.append(a, '"');
    for (text) |ch| switch (ch) {
        '"' => try out.appendSlice(a, "\\\""),
        '\\' => try out.appendSlice(a, "\\\\"),
        '\n' => try out.appendSlice(a, "\\n"),
        '\r' => try out.appendSlice(a, "\\r"),
        '\t' => try out.appendSlice(a, "\\t"),
        0...8, 11...12, 14...0x1f => {
            var escaped: [6]u8 = undefined;
            try out.appendSlice(a, try std.fmt.bufPrint(&escaped, "\\u{x:0>4}", .{ch}));
        },
        else => try out.append(a, ch),
    };
    try out.append(a, '"');
}

fn appendJsonBool(a: std.mem.Allocator, out: *std.ArrayList(u8), value: bool) !void {
    try out.appendSlice(a, if (value) "true" else "false");
}

fn appendNumber(a: std.mem.Allocator, out: *std.ArrayList(u8), value: usize) !void {
    var buffer: [32]u8 = undefined;
    try out.appendSlice(a, try std.fmt.bufPrint(&buffer, "{d}", .{value}));
}

/// 输出一行流式校验结果，包含光标处的期望类型和下一步补全候选。
fn writePrefix(a: std.mem.Allocator, io: std.Io, verifier: *Verify, offset: usize) !void {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    var completions = try verifier.completions(a);
    defer completions.deinit(a);
    const feedback = verifier.feedback();
    try out.appendSlice(a, "{\"status\":\"prefix\",\"bytes\":");
    try appendNumber(a, &out, offset);
    try out.appendSlice(a, ",\"checked_bytes\":");
    try appendNumber(a, &out, feedback.checked_bytes);
    try out.appendSlice(a, ",\"deferred_import\":");
    try appendJsonBool(a, &out, feedback.deferred_import);
    try out.appendSlice(a, ",\"focus_kind\":");
    try appendJsonString(a, &out, feedback.focus_kind);
    try out.appendSlice(a, ",\"expected\":");
    try appendJsonString(a, &out, feedback.expected);
    try out.appendSlice(a, ",\"expected_error\":");
    try appendJsonString(a, &out, feedback.expected_error);
    try out.appendSlice(a, ",\"required_suffix\":");
    try appendJsonString(a, &out, feedback.required_suffix);
    try out.appendSlice(a, ",\"unresolved\":");
    try appendJsonBool(a, &out, feedback.unresolved);
    try out.appendSlice(a, ",\"snapshot_ready\":");
    try appendJsonBool(a, &out, feedback.snapshot_ready);
    try out.appendSlice(a, ",\"completions\":[");
    for (completions.items, 0..) |item, i| {
        if (i > 0) try out.append(a, ',');
        try out.appendSlice(a, "{\"text\":");
        try appendJsonString(a, &out, item.text);
        try out.appendSlice(a, ",\"kind\":");
        try appendJsonString(a, &out, @tagName(item.kind));
        try out.appendSlice(a, ",\"detail\":");
        try appendJsonString(a, &out, item.detail);
        try out.append(a, '}');
    }
    try out.appendSlice(a, "]}\n");
    try File.stdout().writeStreamingAll(io, out.items);
}

fn writeArtifact(a: std.mem.Allocator, io: std.Io, source: Text, dest: Text, bytes: Text) !void {
    const cwd = Dir.cwd();
    const existing = cwd.realPathFileAlloc(io, dest, a) catch |err| switch (err) {
        error.FileNotFound => null,
        else => return err,
    };
    if (existing) |target| {
        if (std.mem.eql(u8, target, try cwd.realPathFileAlloc(io, source, a))) return error.OutputIsSource;
    }
    var file = try cwd.createFileAtomic(io, dest, .{ .replace = true });
    defer file.deinit(io);
    try file.file.writeStreamingAll(io, bytes);
    try file.replace(io);
}

fn badArgs() error{Reported} {
    std.debug.print("{s}\n", .{usage});
    return error.Reported;
}

fn report(path: Text, diag: Text, err: anyerror) error{Reported} {
    std.debug.print("ruyi: {s}: {s}\n", .{ path, if (diag.len > 0) diag else @errorName(err) });
    return error.Reported;
}
