const std = @import("std");
const compiler = @import("compiler.zig");
const packages = @import("packages.zig");
const sexpr = @import("sexpr.zig");
const Text = []const u8;
const Allocator = std.mem.Allocator;
const Node = sexpr.Node;

pub const Status = enum { incomplete, complete, invalid };
const Mode = enum { between, atom, string, escape, after_string };

/// 一个仍在输入中的列表。已完成的子节点不可变；试跑只需保存长度和已提交帧的副本。
const Frame = struct {
    start: usize,
    count: usize = 0,
    head_start: usize = 0,
    head_end: usize = 0,
    /// 首个子节点是原子时保留其文本，避免依赖会扩容的源码缓冲区。
    head: Text = "",
    children: std.ArrayList(Node) = .empty,
};

const Checkpoint = struct { end: usize, depth: usize, function: ?usize };

/// Path is borrowed. Diagnostics from feed/finish are borrowed until deinit.
pub const Verify = struct {
    a: Allocator,
    path: Text,
    /// 已提交 AST 节点和自己的文本；跨 feed 保留。
    ast_a: std.heap.ArenaAllocator,
    /// 最近一次语义快照和带洞视图；每次 feed 后重建。
    sem_a: std.heap.ArenaAllocator,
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
    root: ?Node = null,
    view: ?Node = null,
    snapshot: compiler.Snapshot = .{},
    snapshot_ready: bool = false,
    snapshot_error: bool = false,
    final_checked: bool = false,
    checkpoint: ?Checkpoint = null,
    checked_bytes: usize = 0,
    deferred_import: bool = false,
    failure: ?anyerror = null,
    detail: Text = "",

    pub fn init(a: Allocator, path: Text) Verify {
        return .{
            .a = a,
            .path = path,
            .ast_a = std.heap.ArenaAllocator.init(a),
            .sem_a = std.heap.ArenaAllocator.init(a),
        };
    }

    pub fn deinit(v: *Verify) void {
        v.a.free(v.detail);
        v.source.deinit(v.a);
        v.frames.deinit(v.a);
        v.saved_frames.deinit(v.a);
        v.sem_a.deinit();
        v.ast_a.deinit();
    }

    pub fn status(v: *const Verify) Status {
        return if (v.failure != null) .invalid else if (v.closed) .complete else .incomplete;
    }

    /// 当前 AST：模块未闭合时包含未完成列表和光标洞；切片在下次 feed 前有效。
    pub fn ast(v: *const Verify) ?Node {
        return v.view orelse v.root;
    }

    /// 最近一次检查点上的符号表和类型。切片在下次 feed 前有效。
    pub fn semantic(v: *const Verify) compiler.Snapshot {
        return v.snapshot;
    }

    pub const Feedback = struct {
        status: Status,
        open_lists: usize,
        in_string: bool,
        checked_bytes: usize,
        deferred_import: bool,
        // 忽略可选空白后，首个由语法唯一确定的字节序列。空串表示暂未确定。
        required_suffix: Text,
        focus_kind: Text,
        expected: Text,
        expected_error: Text,
        unresolved: bool,
        snapshot_ready: bool,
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
            .focus_kind = v.snapshot.focus_kind,
            .expected = v.snapshot.expected,
            .expected_error = v.snapshot.expected_error,
            .unresolved = v.snapshot.unresolved,
            .snapshot_ready = v.snapshot_ready,
        };
    }

    fn requiredSuffix(v: *const Verify) Text {
        if (v.status() != .incomplete or v.deferred_import) return "";
        if (v.mode != .between and v.mode != .after_string) return "";
        const frame = v.frames.getLastOrNull() orelse return "";
        if (v.tagged(frame, "if")) {
            if (frame.count != 4) return "";
        } else {
            const arity = v.arityAt(v.frames.items.len - 1) orelse return "";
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

    fn tagged(v: *const Verify, frame: Frame, name: Text) bool {
        _ = v;
        return std.mem.eql(u8, frame.head, name);
    }

    fn fixedArityName(head: Text) ?usize {
        if (same(head, "let") or same(head, "var")) return 4;
        if (same(head, "set") or same(head, "while")) return 3;
        if (same(head, "return")) return 2;
        if (same(head, "for")) return 4;
        if (same(head, "match")) return null;
        if (same(head, "int") or same(head, "float") or same(head, "convert")) return 3;
        if (same(head, "at") or same(head, "field") or same(head, ".")) return 3;
        if (same(head, "vec_push") or same(head, "sb_append") or same(head, "sb_append_byte") or same(head, "json_get") or same(head, "json_index") or same(head, "json_validate")) return 3;
        if (same(head, "vec_set")) return 4;
        if (same(head, "vec_pop") or same(head, "vec_clear") or same(head, "vec_new") or same(head, "sb_build") or same(head, "sb_len") or same(head, "json_parse") or same(head, "json_serialize") or same(head, "json_type") or same(head, "json_len") or same(head, "json_as_string") or same(head, "json_as_int") or same(head, "json_as_float") or same(head, "json_as_bool") or same(head, "json_of_string") or same(head, "json_of_int") or same(head, "json_of_float") or same(head, "json_of_bool") or same(head, "to_string")) return 2;
        if (same(head, "ok") or same(head, "err") or same(head, "try")) return 2;
        if (same(head, "read_byte") or same(head, "utf8_bytes") or same(head, "len") or same(head, "tool_list")) return 2;
        if (same(head, "tool_call")) return 3;
        for ([_][]const u8{ "+", "-", "*", "/", "%", "=", "<", ">", "<=", ">=" }) |op| {
            if (same(head, op)) return 3;
        }
        return null;
    }

    /// 错误构造 (err tag) 与 match 臂 (err name expr) 的头部相同，按父帧区分元数。
    fn arityAt(v: *const Verify, index: usize) ?usize {
        const f = v.frames.items[index];
        if (index > 0 and (same(f.head, "ok") or same(f.head, "err")) and v.tagged(v.frames.items[index - 1], "match"))
            return 3;
        return fixedArityName(f.head);
    }

    /// 补洞时至少要凑够的子节点数，包括列表头。未知形式返回 null。
    fn minArity(head: Text) ?usize {
        if (same(head, "module") or same(head, "import") or same(head, "errtype")) return 2;
        if (same(head, "fn")) return 4;
        if (same(head, "if")) return 3;
        if (same(head, "type")) return 3;
        if (same(head, "tool")) return 3;
        if (same(head, "enum") or same(head, "record")) return 2;
        if (same(head, "match")) return 3;
        if (same(head, "result") or same(head, "slice")) return 2;
        if (same(head, "array")) return 3;
        return fixedArityName(head);
    }

    /// 在此处补闭括号不会改变已有子节点的含义。
    fn ready(v: *const Verify, f: Frame, arity: ?usize) bool {
        if (v.tagged(f, "if")) return f.count == 4;
        if (v.tagged(f, "match")) return f.count >= 3;
        if (v.tagged(f, "type")) return f.count == 3;
        if (v.tagged(f, "enum") or v.tagged(f, "record")) return f.count >= 2;
        if (arity) |count| return f.count == count;
        return false;
    }

    fn mark(v: *Verify, end: usize) !void {
        const stack = v.frames.items;
        if (stack.len == 1 and stack[0].count < 2) return;
        if (stack.len >= 2) {
            const f = stack[1];
            if (!v.tagged(f, "fn") or f.count < 4) return;
            for (stack[2..], 2..) |open, i| {
                // Each open list contributes one pending child to its parent.
                var projected = open;
                if (i + 1 < stack.len) projected.count += 1;
                if (!v.ready(projected, v.arityAt(i))) return;
            }
        }
        const cp: Checkpoint = .{ .end = end, .depth = stack.len, .function = if (stack.len >= 2) stack[1].start else null };
        v.checkpoint = cp;
        try v.check(cp);
    }

    fn hole(v: *Verify, focus: bool) Node {
        return .{
            .atom = null,
            .children = &.{},
            .origin = v.path,
            .offset = v.source.items.len,
            .hole = true,
            .focus = focus,
        };
    }

    fn listNode(v: *Verify, a: Allocator, items: []const Node, offset: usize) !Node {
        return .{
            .atom = null,
            .children = try a.dupe(Node, items),
            .origin = v.path,
            .offset = offset,
        };
    }

    fn atomNode(v: *Verify, start: usize, end: usize) !Node {
        return .{
            .atom = try v.ast_a.allocator().dupe(u8, v.source.items[start..end]),
            .children = &.{},
            .origin = v.path,
            .offset = start,
        };
    }

    fn closeNode(v: *Verify, f: Frame) !Node {
        return v.listNode(v.ast_a.allocator(), f.children.items, f.start);
    }

    /// 把已完成子节点挂到父帧，并做模块/声明层级的语法检查。
    fn pushChild(v: *Verify, start: usize, end: usize, node: Node) !void {
        const depth = v.frames.items.len;
        if (depth == 0) {
            v.closed = true;
            v.root = node;
            try v.check(.{ .end = end, .depth = 0, .function = null });
            v.final_checked = true;
            return;
        }
        const f = &v.frames.items[depth - 1];
        if (f.count == 0 and node.atom != null) {
            f.head_start = start;
            f.head_end = end;
            f.head = node.atom.?;
        }
        try f.children.append(v.ast_a.allocator(), node);
        f.count += 1;
        if (depth == 1) {
            if (f.count == 1 and !v.tagged(f.*, "module")) return v.syntax(start, "expected module");
            if (f.count == 2) {
                if (node.atom == null or !sexpr.identifier(node.atom.?)) return v.syntax(start, "invalid module name");
                v.module_name = .{ .start = start, .end = end };
            }
            if (f.count > 2 and node.atom != null) return v.syntax(start, "expected declaration");
        }
        if (depth == 2 and f.count == 1 and !(v.tagged(f.*, "fn") or v.tagged(f.*, "import") or v.tagged(f.*, "errtype") or v.tagged(f.*, "type") or v.tagged(f.*, "tool"))) return v.syntax(start, "expected fn, errtype, type, tool or import");
        try v.mark(end);
    }

    fn child(v: *Verify, start: usize, end: usize) !void {
        try v.pushChild(start, end, try v.atomNode(start, end));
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
                try v.child(v.token, pos + 1);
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
                try v.child(v.token, pos);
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
                var f = v.frames.pop() orelse return v.syntax(pos, "unmatched ')'");
                const node = try v.closeNode(f);
                // 关闭后帧不再持有子节点；缓冲区留在 AST arena 中复用。
                f.children = .empty;
                try v.pushChild(f.start, pos + 1, node);
            },
            else => {
                if (v.frames.items.len == 0) return v.syntax(pos, "expected module");
                v.token = pos;
                v.mode = if (b == '"') .string else .atom;
            },
        }
    }

    fn buildStrict(v: *const Verify, a: Allocator, index: usize) !Node {
        const f = v.frames.items[index];
        var kids: std.ArrayList(Node) = .empty;
        defer kids.deinit(v.a);
        try kids.appendSlice(v.a, f.children.items);
        if (index + 1 < v.frames.items.len) try kids.append(v.a, try v.buildStrict(a, index + 1));
        return v.listNodeConst(a, kids.items, f.start);
    }

    fn listNodeConst(v: *const Verify, a: Allocator, items: []const Node, offset: usize) !Node {
        return .{
            .atom = null,
            .children = try a.dupe(Node, items),
            .origin = v.path,
            .offset = offset,
        };
    }

    const Built = struct { node: Node, focus_used: bool };

    /// 把打开中的帧变成带洞 AST。第一个未填满的帧获得光标洞，其余缺口用普通洞补齐。
    fn buildView(v: *Verify, a: Allocator, index: usize) !Built {
        const f = v.frames.items[index];
        var kids: std.ArrayList(Node) = .empty;
        defer kids.deinit(v.a);
        try kids.appendSlice(v.a, f.children.items);
        var focus_used = false;
        if (index + 1 < v.frames.items.len) {
            const child_view = try v.buildView(a, index + 1);
            try kids.append(v.a, child_view.node);
            focus_used = child_view.focus_used;
        }
        const complete = f.children.items.len;
        const exact = v.arityAt(index);
        if (!focus_used and (exact == null or complete < exact.?)) {
            try kids.append(v.a, v.hole(true));
            focus_used = true;
        }
        if (focus_used) {
            const min = v.minArityAt(index) orelse 0;
            while (kids.items.len < min) try kids.append(v.a, v.hole(false));
        }
        return .{ .node = try v.listNode(a, kids.items, f.start), .focus_used = focus_used };
    }

    fn minArityAt(v: *const Verify, index: usize) ?usize {
        const f = v.frames.items[index];
        if (index > 0 and (same(f.head, "ok") or same(f.head, "err")) and v.tagged(v.frames.items[index - 1], "match"))
            return 3;
        return minArity(f.head);
    }

    fn openFunction(v: *const Verify) ?usize {
        if (v.frames.items.len < 2) return null;
        for (v.frames.items[1..]) |f| if (v.tagged(f, "fn")) return f.start;
        return null;
    }

    fn check(v: *Verify, cp: Checkpoint) !void {
        var arena = std.heap.ArenaAllocator.init(v.a);
        defer arena.deinit();
        const a = arena.allocator();
        const root = if (v.closed) v.root orelse return v.syntax(v.source.items.len, "expected module") else try v.buildStrict(a, 0);
        var detail: Text = "";
        const resolved = packages.resolveParsed(a, v.path, root, &detail, false) catch |err| {
            if (!v.closed and cp.depth != 0 and err == error.InvalidPackage) {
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
        if (v.closed) {
            compiler.validatePrefix(a, resolved, &detail, null) catch |err| {
                return v.reject(err, detail);
            };
            v.final_checked = true;
        } else if (cp.function) |open| {
            // 检查点仍允许后置错误类型；只重查正在输入的函数体。
            _ = compiler.validateIncremental(a, resolved, &detail, null, open) catch |err| {
                return v.reject(err, detail);
            };
        } else {
            // 模块层检查点可能刚闭合一个函数，需要覆盖所有函数体。
            _ = compiler.validatePartial(a, resolved, &detail, null, null) catch |err| {
                return v.reject(err, detail);
            };
        }
        v.checked_bytes = cp.end;
    }

    /// 在已提交帧上重建带洞视图和语义快照。部分语义失败只清空快照，不拒绝输入。
    fn refresh(v: *Verify) !void {
        _ = v.sem_a.reset(.retain_capacity);
        v.view = null;
        v.snapshot = .{};
        v.snapshot_ready = false;
        v.snapshot_error = false;
        if (v.failure != null) return;
        const a = v.sem_a.allocator();
        const root = if (v.closed)
            v.root orelse return
        else if (v.frames.items.len == 0)
            return
        else
            (try v.buildView(a, 0)).node;
        var detail: Text = "";
        const resolved = packages.resolveParsed(a, v.path, root, &detail, true) catch {
            v.snapshot_error = true;
            return;
        };
        v.view = resolved;
        const open = v.openFunction();
        v.snapshot = if (open) |offset|
            compiler.validateIncremental(a, resolved, &detail, v.source.items.len, offset) catch {
                v.snapshot_error = true;
                return;
            }
        else
            compiler.validatePartial(a, resolved, &detail, v.source.items.len, null) catch {
                v.snapshot_error = true;
                return;
            };
        v.snapshot_ready = true;
    }

    pub fn feed(v: *Verify, chunk: Text, diag: *Text) !void {
        diag.* = "";
        errdefer diag.* = v.detail;
        if (v.failure) |err| return err;
        const pos = v.source.items.len;
        try v.source.appendSlice(v.a, chunk);
        for (chunk, pos..) |b, i| try v.scan(i, b);
        try v.refresh();
    }

    pub const CandidateMode = enum { probe, commit };
    pub const Candidate = struct {
        accepted_tokens: usize,
        feedback: Feedback,
    };

    fn saveFrames(v: *Verify) !void {
        v.saved_frames.clearRetainingCapacity();
        for (v.frames.items) |f| {
            var copy = f;
            copy.children = .empty;
            try copy.children.appendSlice(v.ast_a.allocator(), f.children.items);
            try v.saved_frames.append(v.a, copy);
        }
    }

    /// 逐个试跑模型 token 解码出的字节片段，返回首个被拒 token 之前的状态。
    /// probe 总是恢复原状态；commit 仅在整批通过后保留状态。
    /// incomplete 表示尚未到达完整模块，接受的 token 仍可能有待检查的语义。
    pub fn candidate(v: *Verify, chunks: []const Text, mode: CandidateMode) !Candidate {
        if (v.failure) |err| return err;
        try v.saveFrames();
        const saved = v.*;
        var commit = false;
        defer if (!commit) v.rollback(saved);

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

    fn rollback(v: *Verify, saved: Verify) void {
        if (v.detail.ptr != saved.detail.ptr) v.a.free(v.detail);
        // 两个 arena 都不能随快照回退：试跑已经推进了分配状态，回退到旧状态会丢缓冲区。
        const ast_a = v.ast_a;
        const sem_a = v.sem_a;
        var source = v.source;
        source.items.len = saved.source.items.len;
        var frames = v.frames;
        frames.items.len = saved.saved_frames.items.len;
        @memcpy(frames.items, saved.saved_frames.items);
        v.* = saved;
        v.ast_a = ast_a;
        v.sem_a = sem_a;
        v.source = source;
        v.frames = frames;
        v.snapshot = .{};
        v.snapshot_ready = false;
        v.view = null;
        v.refresh() catch {};
    }

    pub fn finish(v: *Verify, diag: *Text) !void {
        diag.* = "";
        errdefer diag.* = v.detail;
        if (v.failure) |err| return err;
        if (!v.closed) return v.syntax(v.source.items.len, "incomplete module");
        if (!v.final_checked) try v.check(.{ .end = v.source.items.len, .depth = 0, .function = null });
    }

    pub const CompletionKind = enum { local, function, error_tag, type_name, form, constant, field };
    pub const Completion = struct { text: Text, kind: CompletionKind, detail: Text = "" };
    pub const Completions = struct {
        focus_kind: Text,
        expected: Text,
        expected_error: Text,
        required_suffix: Text,
        items: []const Completion,

        pub fn deinit(self: Completions, a: Allocator) void {
            for (self.items) |item| {
                a.free(item.text);
                a.free(item.detail);
            }
            a.free(self.items);
            a.free(self.focus_kind);
            a.free(self.expected);
            a.free(self.expected_error);
            a.free(self.required_suffix);
        }
    };

    /// 为光标位置生成补全候选。结果分配在调用者的 allocator 中。
    pub fn completions(v: *Verify, a: Allocator) !Completions {
        var items: std.ArrayList(Completion) = .empty;
        const syntactic = v.syntacticFocus();
        const kind = if (v.snapshot.focus_kind.len > 0) v.snapshot.focus_kind else syntactic;
        const prefix = if (v.mode == .atom) v.source.items[v.token..] else "";
        const expected = v.snapshot.expected;
        const expected_error = v.snapshot.expected_error;

        switch (completionClass(kind)) {
            .types => {
                try v.addTypeCompletions(a, &items, prefix);
            },
            .tags => {
                if (expected_error.len > 0) {
                    try v.addTags(a, &items, expected_error, prefix, true);
                } else {
                    try v.addAllTags(a, &items, prefix);
                }
            },
            .declaration => {
                for ([_][]const u8{ "fn", "errtype", "type", "tool", "import" }) |text| try add(a, &items, text, .form, "", prefix);
            },
            .type_form => {
                for ([_][]const u8{ "record", "enum" }) |text| try add(a, &items, text, .form, "", prefix);
            },
            .root => {
                try add(a, &items, "module", .form, "", prefix);
            },
            .module_name => {},
            .effect => {
                for (effectNames) |text| try add(a, &items, text, .constant, "", prefix);
            },
            .tag_decl => {
                try add(a, &items, "includes", .form, "", prefix);
            },
            .suffix, .none => {},
            .expression => {
                if (expected.len > 0) {
                    for (v.snapshot.locals) |local| {
                        if (same(local.typ, expected)) try add(a, &items, local.name, .local, local.typ, prefix);
                    }
                }
                for (v.snapshot.locals) |local| try add(a, &items, local.name, .local, local.typ, prefix);
                for (v.snapshot.functions) |function| try add(a, &items, function.name, .function, function.result, prefix);
                if (expected_error.len > 0) try v.addTags(a, &items, expected_error, prefix, true);
                try add(a, &items, "true", .constant, "bool", prefix);
                try add(a, &items, "false", .constant, "bool", prefix);
                for (expressionForms) |text| try add(a, &items, text, .form, "", prefix);
            },
        }
        return .{
            .focus_kind = try a.dupe(u8, kind),
            .expected = try a.dupe(u8, expected),
            .expected_error = try a.dupe(u8, expected_error),
            .required_suffix = try a.dupe(u8, v.requiredSuffix()),
            .items = try items.toOwnedSlice(a),
        };
    }

    const Class = enum { expression, types, tags, declaration, type_form, root, module_name, effect, tag_decl, suffix, none };

    fn completionClass(kind: Text) Class {
        if (same(kind, "type")) return .types;
        if (same(kind, "tag")) return .tags;
        if (same(kind, "declaration")) return .declaration;
        if (same(kind, "type-form")) return .type_form;
        if (same(kind, "root")) return .root;
        if (same(kind, "module-name")) return .module_name;
        if (same(kind, "effect")) return .effect;
        if (same(kind, "tag-decl")) return .tag_decl;
        if (same(kind, "suffix")) return .suffix;
        if (same(kind, "string") or same(kind, "name") or same(kind, "params") or same(kind, "field")) return .none;
        return .expression;
    }

    fn syntacticFocus(v: *const Verify) Text {
        if (v.mode == .string or v.mode == .escape) return "string";
        const f = v.frames.getLastOrNull() orelse return "root";
        if (f.count == 0 or f.head.len == 0) return "expression";
        if (v.tagged(f, "if")) {
            return if (f.count >= 4) "suffix" else "expression";
        }
        if (v.arityAt(v.frames.items.len - 1)) |arity| if (f.count >= arity) return "suffix";
        const head = f.head;
        if (same(head, "module")) return if (f.count == 1) "name" else "declaration";
        if (same(head, "import")) return if (f.count == 1) "module-name" else "suffix";
        if (same(head, "fn")) {
            if (f.count == 1) return "name";
            if (f.count == 2) return "params";
            if (f.count == 3) return "type";
            return "expression";
        }
        if (same(head, "errtype")) return if (f.count == 1) "name" else "tag-decl";
        if (same(head, "type")) {
            if (f.count == 1) return "name";
            if (f.count == 2) return "type-form";
            return "types";
        }
        if (same(head, "tool")) {
            if (f.count == 1) return "name";
            if (f.count == 2) return "string";
            return "suffix";
        }
        if (same(head, "enum") or same(head, "record")) return "none";
        if (same(head, "let") or same(head, "var")) {
            if (f.count == 1) return "name";
            if (f.count == 2) return "type";
            return "expression";
        }
        if (same(head, "set")) return if (f.count == 1) "name" else "expression";
        if (same(head, "for")) {
            if (f.count == 1) return "name";
            if (f.count == 2) return "expression";
            return "expression";
        }
        if (same(head, "int") or same(head, "float") or same(head, "convert")) return if (f.count == 1) "type" else "expression";
        if (same(head, "result") or same(head, "slice")) return if (f.count < 2) "type" else "suffix";
        if (same(head, "array")) return if (f.count == 2) "type" else "suffix";
        if (same(head, "field") or same(head, ".")) return if (f.count == 2) "field" else "expression";
        if (same(head, "effects")) return "effect";
        if (same(head, "ok") or same(head, "err")) {
            if (v.frames.items.len >= 2 and v.tagged(v.frames.items[v.frames.items.len - 2], "match")) {
                if (f.count == 1) return "name";
                if (f.count == 2) return "expression";
                return "suffix";
            }
        }
        return "expression";
    }

    fn addTypeCompletions(v: *const Verify, a: Allocator, items: *std.ArrayList(Completion), prefix: Text) !void {
        for ([_][]const u8{ "bool", "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "usize", "f32", "f64", "float", "string", "unit", "IoReadCap", "NetConn", "NetListener", "ProcHandle", "StringBuilder", "Json", "Error", "result", "slice", "array", "vec", "record", "fn" }) |text| {
            try add(a, items, text, .type_name, "", prefix);
        }
        for (v.snapshot.errors) |error_type| {
            if (!same(error_type.name, "Error")) try add(a, items, error_type.name, .type_name, "", prefix);
        }
        for (v.snapshot.types) |name| try add(a, items, name, .type_name, "", prefix);
    }

    fn addTags(v: *const Verify, a: Allocator, items: *std.ArrayList(Completion), owner: Text, prefix: Text, bare: bool) !void {
        const info = v.findError(owner) orelse return;
        try v.addErrorTags(a, items, info, prefix, bare);
        for (info.members) |member| {
            const included = v.findError(member) orelse continue;
            try v.addErrorTags(a, items, included, prefix, bare);
        }
    }

    fn addErrorTags(v: *const Verify, a: Allocator, items: *std.ArrayList(Completion), info: compiler.ErrorInfo, prefix: Text, bare: bool) !void {
        _ = v;
        for (info.tags) |tag| {
            const text = if (bare) try std.fmt.allocPrint(a, ".{s}", .{tag}) else try std.fmt.allocPrint(a, "{s}.{s}", .{ info.name, tag });
            try addOwned(a, items, text, .error_tag, info.name, prefix);
        }
    }

    fn addAllTags(v: *const Verify, a: Allocator, items: *std.ArrayList(Completion), prefix: Text) !void {
        for (v.snapshot.errors) |info| try v.addErrorTags(a, items, info, prefix, false);
    }

    fn findError(v: *const Verify, name: Text) ?compiler.ErrorInfo {
        for (v.snapshot.errors) |info| if (same(info.name, name)) return info;
        return null;
    }
};

const expressionForms = [_][]const u8{
    "if",             "block",        "let",           "var",            "set",         "while",          "for",
    "return",         "match",        "try",           "ok",             "err",         "int",            "float",
    "array_of",       "record_of",    "field",         "len",            "at",          "convert",        "utf8_bytes",
    "read_byte",      "write_out",    "write_err",     "host_args",      "host_env",    "stdin_cap",      "clock_mono_ns",
    "clock_wall_ns",  "random_u64",   "fs_read_text",  "fs_read_bytes",  "fs_write",    "fs_append",      "fs_remove",
    "fs_rename",      "fs_list",      "fs_cwd",        "fs_exists",      "proc_run",    "proc_run_with",  "net_connect",
    "net_dns",        "net_read",     "net_write",     "net_close",      "net_listen",  "net_accept",     "vec_new",
    "vec_of",         "vec_push",     "vec_set",       "vec_pop",        "vec_clear",   "format",         "text_join",
    "to_string",      "sb_new",       "sb_append",     "sb_append_byte", "sb_build",    "sb_len",         "json_parse",
    "json_serialize", "json_type",    "json_get",      "json_index",     "json_len",    "json_as_string", "json_as_int",
    "json_as_float",  "json_as_bool", "json_null",     "json_of_string", "json_of_int", "json_of_float",  "json_of_bool",
    "json_array",     "json_object",  "json_validate", "tool_list",      "tool_call",
};

const effectNames = [_][]const u8{
    "file.read",   "io.read",     "io.write",   "env.read",
    "clock.read",  "random.read", "file.write", "process.exec",
    "net.connect", "net.listen",  "tool.call",
};

fn same(x: Text, y: Text) bool {
    return std.mem.eql(u8, x, y);
}

fn add(a: Allocator, items: *std.ArrayList(Verify.Completion), text: Text, kind: Verify.CompletionKind, detail: Text, prefix: Text) !void {
    if (prefix.len > 0 and !std.mem.startsWith(u8, text, prefix)) return;
    for (items.items) |item| {
        if (same(item.text, text)) return;
    }
    try items.append(a, .{
        .text = try a.dupe(u8, text),
        .kind = kind,
        .detail = try a.dupe(u8, detail),
    });
}

/// 与 add 相同，但接管已分配的 text；重复或前缀不匹配时释放它。
fn addOwned(a: Allocator, items: *std.ArrayList(Verify.Completion), text: Text, kind: Verify.CompletionKind, detail: Text, prefix: Text) !void {
    if (prefix.len > 0 and !std.mem.startsWith(u8, text, prefix)) {
        a.free(text);
        return;
    }
    for (items.items) |item| {
        if (same(item.text, text)) {
            a.free(text);
            return;
        }
    }
    try items.append(a, .{
        .text = text,
        .kind = kind,
        .detail = try a.dupe(u8, detail),
    });
}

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

test "retained AST and semantic snapshot expose types at the cursor" {
    var v = Verify.init(std.testing.allocator, "app.ruyi");
    defer v.deinit();
    var diag: Text = "";
    try v.feed("(module app (fn start () i32 (let x i32 1) (let y i32 ", &diag);

    const root = v.ast() orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("module", root.children[0].atom.?);
    const literal = findAtom(root, "1") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("i32", literal.typ);

    const snapshot = v.semantic();
    try std.testing.expectEqualStrings("expression", snapshot.focus_kind);
    try std.testing.expectEqualStrings("i32", snapshot.expected);
    try std.testing.expectEqual(@as(usize, 1), snapshot.locals.len);
    try std.testing.expectEqualStrings("x", snapshot.locals[0].name);

    const completions = try v.completions(std.testing.allocator);
    defer completions.deinit(std.testing.allocator);
    try std.testing.expectEqualStrings("i32", completions.expected);
    try std.testing.expect(hasCompletion(completions.items, "x"));
    try std.testing.expect(hasCompletion(completions.items, "start"));
    try std.testing.expect(hasCompletion(completions.items, "if"));
}

test "completion follows syntactic type and error tag positions" {
    var v = Verify.init(std.testing.allocator, "app.ruyi");
    defer v.deinit();
    var diag: Text = "";
    try v.feed("(module app (errtype AppError NotFound Denied) (fn start () (result i32 AppError) (err ", &diag);
    const tags = try v.completions(std.testing.allocator);
    defer tags.deinit(std.testing.allocator);
    try std.testing.expectEqualStrings("tag", tags.focus_kind);
    try std.testing.expectEqualStrings("AppError", tags.expected_error);
    try std.testing.expect(hasCompletion(tags.items, ".NotFound"));
    try std.testing.expect(hasCompletion(tags.items, ".Denied"));
    try std.testing.expect(!hasCompletion(tags.items, ".Io"));

    var types = Verify.init(std.testing.allocator, "app.ruyi");
    defer types.deinit();
    try types.feed("(module app (errtype AppError NotFound) (fn start () i32 (let x ", &diag);
    const type_items = try types.completions(std.testing.allocator);
    defer type_items.deinit(std.testing.allocator);
    try std.testing.expectEqualStrings("type", type_items.focus_kind);
    try std.testing.expect(hasCompletion(type_items.items, "i32"));
    try std.testing.expect(hasCompletion(type_items.items, "AppError"));
    try std.testing.expect(hasCompletion(type_items.items, "result"));
}

test "effect completions cover the full host surface" {
    var v = Verify.init(std.testing.allocator, "app.ruyi");
    defer v.deinit();
    var diag: Text = "";
    try v.feed("(module app (fn start () i32 (effects ", &diag);
    const items = try v.completions(std.testing.allocator);
    defer items.deinit(std.testing.allocator);
    try std.testing.expectEqualStrings("effect", items.focus_kind);
    for (effectNames) |name| try std.testing.expect(hasCompletion(items.items, name));
}

test "forward error types stay unresolved until the declaration arrives" {
    var v = Verify.init(std.testing.allocator, "app.ruyi");
    defer v.deinit();
    var diag: Text = "";
    try v.feed("(module app (fn f () (result i32 AppError) (err .NotFound))", &diag);
    try std.testing.expect(v.semantic().unresolved);
    try std.testing.expect(findErrorForTest(&v, "AppError") == null);

    try v.feed(" (errtype AppError NotFound))", &diag);
    try std.testing.expect(!v.semantic().unresolved);
    const info = findErrorForTest(&v, "AppError") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("NotFound", info.tags[0]);
    try v.finish(&diag);
}

test "candidate rollback restores the AST view and semantic snapshot" {
    var v = Verify.init(std.testing.allocator, "app.ruyi");
    defer v.deinit();
    var diag: Text = "";
    try v.feed("(module app (fn start () i32 (let x i32 1) (if true ", &diag);
    const before = v.feedback();
    const before_expected = try std.testing.allocator.dupe(u8, v.semantic().expected);
    defer std.testing.allocator.free(before_expected);

    const rejected = try v.candidate(&.{"false)"}, .probe);
    try std.testing.expectEqual(@as(usize, 0), rejected.accepted_tokens);
    try std.testing.expectEqual(before, v.feedback());
    try std.testing.expectEqualStrings(before_expected, v.semantic().expected);
    try std.testing.expect(v.ast() != null);
}

fn findAtom(node: Node, atom: Text) ?Node {
    if (node.atom) |text| {
        if (std.mem.eql(u8, text, atom)) return node;
        return null;
    }
    for (node.children) |child| if (findAtom(child, atom)) |found| return found;
    return null;
}

fn hasCompletion(items: []const Verify.Completion, text: Text) bool {
    for (items) |item| if (std.mem.eql(u8, item.text, text)) return true;
    return false;
}

fn findErrorForTest(v: *const Verify, name: Text) ?compiler.ErrorInfo {
    for (v.semantic().errors) |info| if (std.mem.eql(u8, info.name, name)) return info;
    return null;
}
