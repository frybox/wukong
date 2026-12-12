const std = @import("std");
const compiler = @import("compiler.zig");
const packages = @import("packages.zig");
const sexpr = @import("sexpr.zig");
const Text = []const u8;
const Allocator = std.mem.Allocator;

pub const Status = enum { incomplete, complete, invalid };
const Mode = enum { between, atom, string, escape, after_string };
const Frame = struct {
    start: usize,
    count: usize = 0,
    head_start: usize = 0,
    head_end: usize = 0,
};
const Checkpoint = struct { end: usize, depth: usize, function: ?usize };

/// Path is borrowed. Diagnostics from feed/finish are borrowed until deinit.
pub const Verify = struct {
    a: Allocator,
    path: Text,
    source: std.ArrayList(u8) = .empty,
    frames: std.ArrayList(Frame) = .empty,
    saved_frames: std.ArrayList(Frame) = .empty,
    mode: Mode = .between,
    token: usize = 0,
    module_name: struct { start: usize, end: usize } = .{ .start = 0, .end = 0 },
    utf8_left: u3 = 0,
    utf8_min: u8 = 0x80,
    utf8_max: u8 = 0xbf,
    closed: bool = false,
    checkpoint: ?Checkpoint = null,
    checked_bytes: usize = 0,
    deferred_import: bool = false,
    failure: ?anyerror = null,
    detail: Text = "",

    pub fn init(a: Allocator, path: Text) Verify {
        return .{ .a = a, .path = path };
    }

    pub fn deinit(v: *Verify) void {
        v.a.free(v.detail);
        v.source.deinit(v.a);
        v.frames.deinit(v.a);
        v.saved_frames.deinit(v.a);
    }

    pub fn status(v: *const Verify) Status {
        return if (v.failure != null) .invalid else if (v.closed) .complete else .incomplete;
    }

    pub const Feedback = struct {
        status: Status,
        open_lists: usize,
        in_string: bool,
        checked_bytes: usize,
        deferred_import: bool,
        // 忽略可选空白后，首个由语法唯一确定的字节序列。空串表示暂未确定。
        required_suffix: Text,
    };

    /// checked_bytes 是最近一个通过语义检查的位置。
    pub fn feedback(v: *const Verify) Feedback {
        return .{
            .status = v.status(),
            .open_lists = v.frames.items.len,
            .in_string = v.mode == .string or v.mode == .escape,
            .checked_bytes = v.checked_bytes,
            .deferred_import = v.deferred_import,
            .required_suffix = v.requiredSuffix(),
        };
    }

    fn requiredSuffix(v: *const Verify) Text {
        if (v.status() != .incomplete or v.deferred_import) return "";
        if (v.mode != .between and v.mode != .after_string) return "";
        const frame = v.frames.getLastOrNull() orelse return "";
        if (v.tagged(frame, "if")) {
            if (frame.count != 4) return "";
        } else {
            const arity = v.fixedArity(frame) orelse return "";
            if (frame.count != arity) return "";
        }
        for (v.source.items[v.checked_bytes..]) |byte| {
            if (!isSpace(byte)) return "";
        }
        return ")";
    }

    fn reject(v: *Verify, err: anyerror, message: Text) anyerror {
        v.detail = try v.a.dupe(u8, message);
        v.failure = err;
        return err;
    }

    fn syntax(v: *Verify, offset: usize, message: Text) anyerror {
        v.detail = try std.fmt.allocPrint(v.a, "{s}:byte {d}: {s}", .{ v.path, offset, message });
        v.failure = error.InvalidSyntax;
        return error.InvalidSyntax;
    }

    fn head(v: *const Verify, frame: Frame) Text {
        return v.source.items[frame.head_start..frame.head_end];
    }

    fn tagged(v: *const Verify, frame: Frame, name: Text) bool {
        return std.mem.eql(u8, v.head(frame), name);
    }

    fn fixedArity(v: *const Verify, f: Frame) ?usize {
        if (v.tagged(f, "let") or v.tagged(f, "var")) return 4;
        if (v.tagged(f, "set") or v.tagged(f, "while")) return 3;
        if (v.tagged(f, "return")) return 2;
        if (v.tagged(f, "for") or v.tagged(f, "match")) return 4;
        if (v.tagged(f, "int") or v.tagged(f, "float") or v.tagged(f, "convert")) return 3;
        if (v.tagged(f, "at") or v.tagged(f, "field") or v.tagged(f, ".")) return 3;
        if (v.tagged(f, "ok") or v.tagged(f, "err") or v.tagged(f, "try")) return 2;
        if (v.tagged(f, "read_byte") or v.tagged(f, "utf8_bytes") or v.tagged(f, "len") or v.tagged(f, "error")) return 2;
        for ([_][]const u8{ "+", "-", "*", "/", "%", "=", "<", ">", "<=", ">=" }) |op| {
            if (v.tagged(f, op)) return 3;
        }
        return null;
    }

    // 在此处补闭括号不会改变已有子节点的含义。
    fn ready(v: *const Verify, f: Frame) bool {
        if (v.tagged(f, "if")) return f.count == 4;
        if (v.fixedArity(f)) |arity| return f.count == arity;
        return false;
    }

    fn mark(v: *Verify, end: usize) void {
        const stack = v.frames.items;
        if (stack.len == 1 and stack[0].count < 2) return;
        if (stack.len >= 2) {
            const f = stack[1];
            if (!v.tagged(f, "fn") or f.count < 4) return;
            for (stack[2..], 2..) |open, i| {
                // Each open list contributes one pending child to its parent.
                var projected = open;
                if (i + 1 < stack.len) projected.count += 1;
                if (!v.ready(projected)) return;
            }
        }
        v.checkpoint = .{ .end = end, .depth = stack.len, .function = if (stack.len >= 2) stack[1].start else null };
    }

    fn child(v: *Verify, start: usize, end: usize, atom: bool) !void {
        const depth = v.frames.items.len;
        if (depth == 0) {
            v.closed = true;
        } else {
            const f = &v.frames.items[depth - 1];
            if (f.count == 0 and atom) {
                f.head_start = start;
                f.head_end = end;
            }
            f.count += 1;
            if (depth == 1) {
                if (f.count == 1 and !v.tagged(f.*, "module")) return v.syntax(start, "expected module");
                if (f.count == 2) {
                    if (!atom or !sexpr.identifier(v.source.items[start..end])) return v.syntax(start, "invalid module name");
                    v.module_name = .{ .start = start, .end = end };
                }
                if (f.count > 2 and atom) return v.syntax(start, "expected declaration");
            }
            if (depth == 2 and f.count == 1 and !(v.tagged(f.*, "fn") or v.tagged(f.*, "import") or v.tagged(f.*, "errorcode"))) return v.syntax(start, "expected fn, errorcode or import");
        }
        v.mark(end);
    }

    fn stringByte(v: *Verify, b: u8, pos: usize) !void {
        if (v.utf8_left > 0) {
            if (b < v.utf8_min or b > v.utf8_max) return v.syntax(pos, "invalid UTF-8 string");
            v.utf8_left -= 1;
            v.utf8_min = 0x80;
            v.utf8_max = 0xbf;
        } else switch (b) {
            '"' => {
                v.mode = .after_string;
                try v.child(v.token, pos + 1, true);
            },
            '\\' => v.mode = .escape,
            0...0x1f => return v.syntax(pos, "unescaped control byte in string"),
            0x20...0x21, 0x23...0x5b, 0x5d...0x7f => {},
            0xc2...0xdf => v.utf8_left = 1,
            0xe0...0xef => {
                v.utf8_left = 2;
                if (b == 0xe0) v.utf8_min = 0xa0;
                if (b == 0xed) v.utf8_max = 0x9f;
            },
            0xf0...0xf4 => {
                v.utf8_left = 3;
                if (b == 0xf0) v.utf8_min = 0x90;
                if (b == 0xf4) v.utf8_max = 0x8f;
            },
            else => return v.syntax(pos, "invalid UTF-8 string"),
        }
    }

    fn isSpace(b: u8) bool {
        return b == ' ' or (b >= 9 and b <= 13);
    }

    fn scan(v: *Verify, pos: usize, b: u8) !void {
        const space = isSpace(b);
        const delimiter = space or b == '(' or b == ')';
        switch (v.mode) {
            .string => return v.stringByte(b, pos),
            .escape => {
                if (std.mem.indexOfScalar(u8, "\"\\nrt", b) == null) return v.syntax(pos, "invalid string escape");
                v.mode = .string;
                return;
            },
            .atom => {
                if (!delimiter) return;
                try v.child(v.token, pos, true);
            },
            .after_string => if (!delimiter) return v.syntax(pos, "expected delimiter after string"),
            .between => {},
        }
        v.mode = .between;
        if (space) return;
        if (v.closed) return v.syntax(pos, "unexpected input after module");
        switch (b) {
            '(' => try v.frames.append(v.a, .{ .start = pos }),
            ')' => {
                const f = v.frames.pop() orelse return v.syntax(pos, "unmatched ')'");
                try v.child(f.start, pos + 1, false);
            },
            else => {
                if (v.frames.items.len == 0) return v.syntax(pos, "expected module");
                v.token = pos;
                v.mode = if (b == '"') .string else .atom;
            },
        }
    }

    fn check(v: *Verify, cp: Checkpoint) !void {
        var arena = std.heap.ArenaAllocator.init(v.a);
        defer arena.deinit();
        const a = arena.allocator();
        const bytes = try a.alloc(u8, cp.end + cp.depth);
        @memcpy(bytes[0..cp.end], v.source.items[0..cp.end]);
        @memset(bytes[cp.end..], ')');
        var detail: Text = "";
        const root = packages.resolveTree(a, v.path, bytes, &detail) catch |err| {
            if (cp.depth != 0 and err == error.InvalidPackage) {
                const module = v.source.items[v.module_name.start..v.module_name.end];
                const missing = try std.fmt.allocPrint(a, "module '{s}' did not import '", .{module});
                if (std.mem.startsWith(u8, detail, missing)) {
                    v.deferred_import = true;
                    return;
                }
            }
            return v.reject(err, detail);
        };
        v.deferred_import = false;
        compiler.validatePrefix(a, root, &detail, cp.function) catch |err| {
            return v.reject(err, detail);
        };
        v.checked_bytes = cp.end;
    }

    pub fn feed(v: *Verify, chunk: Text, diag: *Text) !void {
        diag.* = "";
        errdefer diag.* = v.detail;
        if (v.failure) |err| return err;
        const pos = v.source.items.len;
        try v.source.appendSlice(v.a, chunk);
        for (chunk, pos..) |b, i| try v.scan(i, b);
        if (v.checkpoint) |cp| {
            try v.check(cp);
            v.checkpoint = null;
        }
    }

    pub const CandidateMode = enum { probe, commit };
    pub const Candidate = struct {
        accepted_tokens: usize,
        feedback: Feedback,
    };

    /// 逐个试跑模型 token 解码出的字节片段，返回首个被拒 token 之前的状态。
    /// probe 总是恢复原状态；commit 仅在整批通过后保留状态。
    /// incomplete 表示尚未到达完整模块，接受的 token 仍可能有待检查的语义。
    pub fn candidate(v: *Verify, chunks: []const Text, mode: CandidateMode) !Candidate {
        if (v.failure) |err| return err;
        v.saved_frames.clearRetainingCapacity();
        try v.saved_frames.appendSlice(v.a, v.frames.items);
        const saved = v.*;
        var commit = false;
        defer if (!commit) v.restore(saved);

        var accepted: Candidate = .{ .accepted_tokens = 0, .feedback = v.feedback() };
        var diag: Text = "";
        for (chunks) |chunk| {
            v.feed(chunk, &diag) catch |err| switch (err) {
                error.InvalidSyntax, error.InvalidSource, error.InvalidPackage => return accepted,
                else => return err,
            };
            accepted.accepted_tokens += 1;
            accepted.feedback = v.feedback();
        }
        commit = mode == .commit;
        return accepted;
    }

    fn restore(v: *Verify, saved: Verify) void {
        // 保留试跑中扩容的缓冲区，仅恢复长度和被改写的解析帧。
        v.a.free(v.detail);
        var source = v.source;
        source.items.len = saved.source.items.len;
        var frames = v.frames;
        frames.items.len = saved.saved_frames.items.len;
        @memcpy(frames.items, saved.saved_frames.items);
        v.* = saved;
        v.source = source;
        v.frames = frames;
    }

    pub fn finish(v: *Verify, diag: *Text) !void {
        diag.* = "";
        errdefer diag.* = v.detail;
        if (v.failure) |err| return err;
        if (!v.closed) try v.check(.{ .end = v.source.items.len, .depth = 0, .function = null });
    }
};

test "feed rejects completed mistyped expressions and bindings before EOF" {
    const cases = [_]struct { Text, Text }{
        .{ "(module app (fn f () i32 (let x bool (int i32 1)", "expected bool, got i32" },
        .{ "(module app (fn f () i32 (let x bool 42)", "integer" },
        .{ "(module app (fn f () i32 (return false ", "expected i32, got bool" },
        .{ "(module app (fn f () i32 (let x i32 1) (set x 2)", "immutable" },
        .{ "(module app (fn f () i32 (if true (return false))", "expected i32, got bool" },
        .{ "(module app (fn f () i32 1) (fn g () i32 (let x bool (f)", "expected bool, got i32" },
        .{ "(module app (fn f () i32)", "function body has type unit" },
    };
    for (cases) |case| {
        var v = Verify.init(std.testing.allocator, "input.ruyi");
        defer v.deinit();
        var diag: Text = "";
        try std.testing.expectError(error.InvalidSource, v.feed(case[0], &diag));
        try std.testing.expect(std.mem.indexOf(u8, diag, case[1]) != null);
        try std.testing.expect(std.mem.startsWith(u8, diag, "input.ruyi:byte "));
        try std.testing.expectEqual(Status.invalid, v.status());
    }
}

test "candidate batches restore closed frames and preserve only committed input" {
    var v = Verify.init(std.testing.allocator, "app.ruyi");
    defer v.deinit();
    var diag: Text = "";
    try v.feed("(module app (fn start () i32 (let price i32 101) (if (>= pr", &diag);
    const initial = v.feedback();

    const rejected = try v.candidate(&.{ "ice ", "true) 1 0)))" }, .commit);
    try std.testing.expectEqual(@as(usize, 1), rejected.accepted_tokens);
    try std.testing.expectEqual(initial, v.feedback());

    const valid = &.{ "ice ", "100) 1 0)", "))" };
    const probed = try v.candidate(valid, .probe);
    try std.testing.expectEqual(@as(usize, 3), probed.accepted_tokens);
    try std.testing.expectEqual(Status.complete, probed.feedback.status);
    try std.testing.expectEqual(initial, v.feedback());

    const trailing = try v.candidate(&.{ "ice ", "100) 1 0))))(" }, .probe);
    try std.testing.expectEqual(@as(usize, 1), trailing.accepted_tokens);
    try std.testing.expectEqual(initial, v.feedback());

    const committed = try v.candidate(valid, .commit);
    try std.testing.expectEqual(probed, committed);
    try v.finish(&diag);
    try std.testing.expectEqual(committed.feedback, v.feedback());
}

test "candidate rollback restores partial UTF-8 sequences and string escapes" {
    var v = Verify.init(std.testing.allocator, "app.ruyi");
    defer v.deinit();
    var diag: Text = "";
    try v.feed("(module app (fn text () string (return \"\xf0\x9f", &diag);

    const utf8_rejected = try v.candidate(&.{"\x99\""}, .commit);
    try std.testing.expectEqual(@as(usize, 0), utf8_rejected.accepted_tokens);
    const escape_rejected = try v.candidate(&.{ "\x99\x82\\", "q" }, .probe);
    try std.testing.expectEqual(@as(usize, 1), escape_rejected.accepted_tokens);

    const accepted = try v.candidate(&.{ "\x99", "\x82\\", "n\")))" }, .commit);
    try std.testing.expectEqual(@as(usize, 3), accepted.accepted_tokens);
    try v.finish(&diag);
}

test "candidate feedback only forces closure of a checked fixed-arity statement" {
    var v = Verify.init(std.testing.allocator, "app.ruyi");
    defer v.deinit();
    var diag: Text = "";
    try v.feed("(module app (fn start () i32 (var price i32 10", &diag);
    try std.testing.expectEqualStrings("", v.feedback().required_suffix);

    const delimited = try v.candidate(&.{"0 "}, .commit);
    try std.testing.expectEqualStrings(")", delimited.feedback.required_suffix);
    const loop = try v.candidate(&.{") (while true "}, .probe);
    try std.testing.expectEqual(@as(usize, 1), loop.accepted_tokens);
    try std.testing.expectEqualStrings("", loop.feedback.required_suffix);
    try std.testing.expectEqualStrings(")", v.feedback().required_suffix);

    const complete = try v.candidate(&.{ ")", " price))" }, .commit);
    try std.testing.expectEqual(Status.complete, complete.feedback.status);
    try std.testing.expectEqualStrings("", complete.feedback.required_suffix);
    try v.finish(&diag);
}

test "all byte boundaries preserve lexical and semantic continuations including late imports" {
    const source = "(module app (fn f () i32 (let s string \"🙂(\\\"\\\\\\t)\") (std.math.square_i32 4)) (import std.math))";
    for (0..source.len + 1) |i| {
        var v = Verify.init(std.testing.allocator, "input.ruyi");
        defer v.deinit();
        var diag: Text = "";
        try v.feed(source[0..i], &diag);
        try std.testing.expectEqual(if (i == source.len) Status.complete else Status.incomplete, v.status());
        try v.feed(source[i..], &diag);
        try v.finish(&diag);
    }
    var v = Verify.init(std.testing.allocator, "input.ruyi");
    defer v.deinit();
    var diag: Text = "";
    for (0..source.len) |i| try v.feed(source[i..][0..1], &diag);
    try std.testing.expectEqual(Status.complete, v.status());
    try std.testing.expectEqual(source.len, v.feedback().checked_bytes);
}

test "malformed lexical prefixes fail when the first impossible byte arrives" {
    const cases = [_]Text{ "\\q", "\"a", "\x01", "\xed\xa0", "\xf4\x90", "\xc0", "\xe2\"" };
    for (cases) |bad| {
        var v = Verify.init(std.testing.allocator, "s.ruyi");
        defer v.deinit();
        var diag: Text = "";
        try v.feed("(module app (fn f () string \"", &diag);
        try v.feed(bad[0 .. bad.len - 1], &diag);
        try std.testing.expectError(error.InvalidSyntax, v.feed(bad[bad.len - 1 ..], &diag));
    }
}

test "finish rejects incomplete input and a closed module rejects trailing input" {
    var diag: Text = "";
    var v = Verify.init(std.testing.allocator, "s.ruyi");
    defer v.deinit();
    try v.feed("(module app (fn f () string \"a\\", &diag);
    try std.testing.expect(v.feedback().in_string);
    try std.testing.expectError(error.InvalidSyntax, v.finish(&diag));
    var closed = Verify.init(std.testing.allocator, "s.ruyi");
    defer closed.deinit();
    try closed.feed("(module app)", &diag);
    try closed.feed(" \n", &diag);
    try std.testing.expectError(error.InvalidSyntax, closed.feed("(", &diag));
}

test "origin path locates pinned imports declared after use" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(dir);
    const path = try std.fs.path.join(a, &.{ dir, "root.ruyi" });
    defer a.free(path);
    const lib = "(module lib (fn answer () i32 (return 42)))";
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(lib, &digest, .{});
    const manifest = try std.fmt.allocPrint(a, "(packages (root app (lib)) (pkg lib lib.ruyi {s} ()))", .{std.fmt.bytesToHex(digest, .lower)});
    defer a.free(manifest);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "lib.ruyi", .data = lib });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "ruyi.pkg", .data = manifest });
    var v = Verify.init(a, path);
    defer v.deinit();
    var diag: Text = "";
    try v.feed("(module app (fn run () i32 (lib.answer))", &diag);
    try std.testing.expect(v.feedback().deferred_import);
    const deferred = v.feedback();
    const trial = try v.candidate(&.{" (import lib)"}, .probe);
    try std.testing.expectEqual(@as(usize, 1), trial.accepted_tokens);
    try std.testing.expect(!trial.feedback.deferred_import);
    try std.testing.expectEqual(deferred, v.feedback());
    try v.feed(" (import lib)", &diag);
    try std.testing.expect(!v.feedback().deferred_import);
    try v.feed(")", &diag);
    try v.finish(&diag);
}
