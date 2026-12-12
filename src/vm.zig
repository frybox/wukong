const std = @import("std");
const bytecode = @import("bytecode.zig");
const Text = []const u8;
const Allocator = std.mem.Allocator;
const Program = bytecode.Program;
const Op = bytecode.Op;

pub const max_call_depth = 64;
pub const ErrorCode = enum { Denied, Io, Invalid, EndOfInput };
pub const ReadResult = union(enum) { ok: u8, err: ErrorCode };
pub const FileReadGrant = struct { context: *anyopaque, read: *const fn (*anyopaque) ReadResult };

const Aggregate = struct { refs: usize = 1, values: []Value = &.{}, bytes: []u8 = &.{}, success: bool = false };
const Value = union(enum) { integer: i128, float: f64, boolean: bool, code: Text, cap, unit, function: u32, string: *Aggregate, bytes: *Aggregate, array: *Aggregate, record: *Aggregate, result: *Aggregate };

fn builtinError(e: ErrorCode) Text {
    return switch (e) {
        .Denied => "Error.Denied",
        .Io => "Error.Io",
        .Invalid => "Error.Invalid",
        .EndOfInput => "Error.EndOfInput",
    };
}

fn aggregate(v: Value) ?*Aggregate {
    return switch (v) {
        .string, .bytes, .array, .record, .result => |p| p,
        else => null,
    };
}
fn retain(v: Value) Value {
    if (aggregate(v)) |p| p.refs += 1;
    return v;
}
fn release(v: Value, a: Allocator) void {
    const p = aggregate(v) orelse return;
    p.refs -= 1;
    if (p.refs != 0) return;
    for (p.values) |item| release(item, a);
    a.free(p.values);
    a.free(p.bytes);
    a.destroy(p);
}
fn makeAggregate(a: Allocator, values: []const Value, success: bool) !Value {
    const p = try a.create(Aggregate);
    errdefer a.destroy(p);
    p.* = .{ .values = try a.alloc(Value, values.len), .success = success };
    for (values, p.values) |v, *dest| dest.* = retain(v);
    return if (success) .{ .result = p } else .{ .array = p };
}
fn makeString(a: Allocator, bytes: []const u8) !Value {
    const p = try a.create(Aggregate);
    errdefer a.destroy(p);
    p.* = .{ .bytes = try a.dupe(u8, bytes) };
    return .{ .string = p };
}
fn makeBytes(a: Allocator, bytes: []const u8) !Value {
    const p = try a.create(Aggregate);
    errdefer a.destroy(p);
    p.* = .{ .bytes = try a.dupe(u8, bytes) };
    return .{ .bytes = p };
}
fn ok(a: Allocator, v: Value) !Value {
    return makeAggregate(a, &.{v}, true);
}
fn failure(a: Allocator, e: ErrorCode) !Value {
    const p = try a.create(Aggregate);
    p.* = .{ .success = false, .values = try a.alloc(Value, 1) };
    p.values[0] = .{ .code = builtinError(e) };
    return .{ .result = p };
}
fn fits(t: Text, n: i128) bool {
    inline for (.{ i8, i16, i32, i64, u8, u16, u32, u64, usize }) |T| if (std.mem.eql(u8, t, @typeName(T))) return std.math.cast(T, n) != null;
    return true;
}
fn parseLiteral(t: Text, s: Text) !Value {
    if (std.mem.eql(u8, t, "unit")) return .{ .unit = {} };
    if (std.mem.eql(u8, t, "bool")) return .{ .boolean = std.mem.eql(u8, s, "true") };
    if (std.mem.eql(u8, t, "f32") or std.mem.eql(u8, t, "f64")) return .{ .float = std.fmt.parseFloat(f64, s) catch return error.InvalidBytecode };
    const n = std.fmt.parseInt(i128, s, 10) catch return error.InvalidBytecode;
    if (!fits(t, n)) return error.IntegerOverflow;
    return .{ .integer = n };
}
fn binary(type_flags: u8, op: u8, x: Value, y: Value) !Value {
    if (x == .float and y == .float) {
        const a: f64 = if (type_flags == 2) @floatCast(@as(f32, @floatCast(x.float))) else x.float;
        const b: f64 = if (type_flags == 2) @floatCast(@as(f32, @floatCast(y.float))) else y.float;
        return switch (op) {
            5 => .{ .boolean = a == b },
            6 => .{ .boolean = a < b },
            7 => .{ .boolean = a > b },
            8 => .{ .boolean = a <= b },
            9 => .{ .boolean = a >= b },
            0 => .{ .float = a + b },
            1 => .{ .float = a - b },
            2 => .{ .float = a * b },
            3 => .{ .float = a / b },
            else => error.InvalidBytecode,
        };
    }
    if (op == 5 and x == .code and y == .code) return .{ .boolean = std.mem.eql(u8, x.code, y.code) };
    if (x != .integer or y != .integer) return error.InvalidBytecode;
    const a = x.integer;
    const b = y.integer;
    if ((op == 3 or op == 4) and b == 0) return error.DivisionByZero;
    if (op == 3 and type_flags == 12 and a == -2147483648 and b == -1) return error.IntegerOverflow;
    const result: Value = switch (op) {
        5 => .{ .boolean = a == b },
        6 => .{ .boolean = a < b },
        7 => .{ .boolean = a > b },
        8 => .{ .boolean = a <= b },
        9 => .{ .boolean = a >= b },
        0 => .{ .integer = std.math.add(i128, a, b) catch return error.IntegerOverflow },
        1 => .{ .integer = std.math.sub(i128, a, b) catch return error.IntegerOverflow },
        2 => .{ .integer = std.math.mul(i128, a, b) catch return error.IntegerOverflow },
        3 => .{ .integer = @divTrunc(a, b) },
        4 => .{ .integer = @mod(a, @as(i128, @intCast(@abs(b)))) },
        else => return error.InvalidBytecode,
    };
    if (result == .integer) switch (type_flags) {
        12 => if (result.integer < -2147483648 or result.integer > 2147483647) return error.IntegerOverflow,
        17 => if (result.integer < 0 or result.integer > 18446744073709551615) return error.IntegerOverflow,
        14 => if (result.integer < 0 or result.integer > 255) return error.IntegerOverflow,
        else => {},
    };
    return result;
}

const VM = struct {
    a: Allocator,
    program: Program,
    grant: ?FileReadGrant,
    calls: usize = 0,
    fn constant(vm: *VM, index: u32, kind: bytecode.ConstantKind) !Text {
        if (index >= vm.program.constants.len or vm.program.constants[index].kind != kind) return error.InvalidBytecode;
        return vm.program.constants[index].bytes;
    }
    fn function(vm: *VM, name: Text) !usize {
        for (vm.program.functions, 0..) |f, i| if (std.mem.eql(u8, try vm.constant(f.name, .symbol), name)) return i;
        return error.UnknownEntry;
    }
    fn invoke(vm: *VM, index: usize, args: []const Value) !Value {
        if (vm.calls >= max_call_depth or index >= vm.program.functions.len) return error.RecursionLimit;
        const f = vm.program.functions[index];
        if (args.len != f.params or f.registers < f.params) return error.InvalidBytecode;
        vm.calls += 1;
        defer vm.calls -= 1;
        var regs = try vm.a.alloc(Value, f.registers);
        defer vm.a.free(regs);
        for (regs) |*r| r.* = .{ .integer = 0 };
        defer for (regs) |r| release(r, vm.a);
        for (args, 0..) |arg, i| {
            release(regs[i], vm.a);
            regs[i] = retain(arg);
        }
        var pc: usize = f.code_start;
        const end = pc + f.code_len;
        while (pc < end) : (pc += 1) {
            const ins = vm.program.code[pc];
            const op: Op = @fromBackingInt(@intCast(ins.op));
            switch (op) {
                .load_const => {
                    const raw = try vm.constant(ins.a, .atom);
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = try parseLiteral(try vm.typeFor(ins.flags), raw);
                },
                .make_error => {
                    const name = try vm.constant(ins.a, .symbol);
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = .{ .code = name };
                },
                .make_string => {
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = try makeString(vm.a, try vm.constant(ins.a, .string));
                },
                .load_local, .move => {
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = retain(regs[ins.a]);
                },
                .load_function => {
                    if (ins.a >= vm.program.functions.len) return error.InvalidBytecode;
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = .{ .function = ins.a };
                },
                .store_local => {
                    release(regs[ins.a], vm.a);
                    regs[ins.a] = retain(regs[ins.b]);
                },
                .add, .sub, .mul, .div, .rem, .compare => {
                    const v = try binary(ins.flags, @intCast(ins.c), regs[ins.a], regs[ins.b]);
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = v;
                },
                .jump => {
                    pc = ins.c - 1;
                },
                .jump_if => {
                    if (regs[ins.a] != .boolean) return error.InvalidBytecode;
                    if (!regs[ins.a].boolean) pc = ins.c - 1;
                },
                .invoke => {
                    const count: usize = ins.c;
                    if (ins.b + count > regs.len) return error.InvalidBytecode;
                    const call_args = try vm.a.alloc(Value, count);
                    defer vm.a.free(call_args);
                    for (call_args, 0..) |*arg, i| arg.* = regs[ins.b + i];
                    const v = try vm.invoke(ins.a, call_args);
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = v;
                },
                .call_indirect => {
                    if (regs[ins.a] != .function) return error.InvalidBytecode;
                    const count: usize = ins.c;
                    if (ins.b + count > regs.len) return error.InvalidBytecode;
                    const call_args = try vm.a.alloc(Value, count);
                    defer vm.a.free(call_args);
                    for (call_args, 0..) |*arg, i| arg.* = regs[ins.b + i];
                    const v = try vm.invoke(regs[ins.a].function, call_args);
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = v;
                },
                .return_reg => return retain(regs[ins.a]),
                .result_ok => {
                    const v = try ok(vm.a, regs[ins.a]);
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = v;
                },
                .result_err => {
                    const v = regs[ins.a];
                    if (v != .code) return error.InvalidBytecode;
                    const p = try vm.a.create(Aggregate);
                    p.* = .{ .success = false };
                    p.values = try vm.a.alloc(Value, 1);
                    p.values[0] = .{ .code = v.code };
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = .{ .result = p };
                },
                .result_match => {
                    if (regs[ins.a] != .result) return error.InvalidBytecode;
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = .{ .boolean = regs[ins.a].result.success };
                },
                .result_value => {
                    if (regs[ins.a] != .result or regs[ins.a].result.values.len == 0) return error.InvalidBytecode;
                    const item = regs[ins.a].result.values[0];
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = retain(item);
                },
                .record_field => {
                    if (regs[ins.a] != .array or ins.c >= regs[ins.a].array.values.len) return error.InvalidBytecode;
                    const item = regs[ins.a].array.values[ins.c];
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = retain(item);
                },
                .result_try => {
                    const v = regs[ins.a];
                    if (v != .result) return error.InvalidBytecode;
                    if (v.result.success) {
                        const inner = v.result.values[0];
                        release(regs[ins.dst], vm.a);
                        regs[ins.dst] = retain(inner);
                    } else return retain(v);
                },
                .make_array, .make_record => {
                    const count: usize = ins.b;
                    const vals = try vm.a.alloc(Value, count);
                    defer vm.a.free(vals);
                    for (vals, 0..) |*v, i| v.* = regs[ins.a + i];
                    const out = try makeAggregate(vm.a, vals, false);
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = out;
                },
                .make_bytes => {
                    const v = regs[ins.a];
                    if (v != .string) return error.InvalidBytecode;
                    const out = try makeBytes(vm.a, v.string.bytes);
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = out;
                },
                .array_len => {
                    const v = regs[ins.a];
                    if (v != .array and v != .bytes) return error.InvalidBytecode;
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = .{ .integer = if (v == .bytes) v.bytes.bytes.len else v.array.values.len };
                },
                .array_at => {
                    const v = regs[ins.a];
                    if (regs[ins.b] != .integer) return error.InvalidBytecode;
                    const i = std.math.cast(usize, regs[ins.b].integer) orelse return error.IndexOutOfBounds;
                    const item = if (v == .bytes) if (i < v.bytes.bytes.len) Value{ .integer = v.bytes.bytes[i] } else return error.IndexOutOfBounds else if (v == .array and i < v.array.values.len) v.array.values[i] else return error.IndexOutOfBounds;
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = retain(item);
                },
                .convert => {
                    const v = regs[ins.a];
                    if (v != .integer) return error.InvalidBytecode;
                    const t = try vm.constant(ins.b, .type_name);
                    const out = if (fits(t, v.integer)) try ok(vm.a, v) else try failure(vm.a, .Invalid);
                    release(regs[ins.dst], vm.a);
                    regs[ins.dst] = out;
                },
                .read_byte => {
                    if (regs[ins.a] != .cap or vm.grant == null) {
                        release(regs[ins.dst], vm.a);
                        regs[ins.dst] = try failure(vm.a, .Denied);
                    } else switch (vm.grant.?.read(vm.grant.?.context)) {
                        .ok => |b| regs[ins.dst] = try ok(vm.a, .{ .integer = b }),
                        .err => |e| regs[ins.dst] = try failure(vm.a, e),
                    }
                },
                else => return error.InvalidBytecode,
            }
        }
        return error.InvalidBytecode;
    }
    fn typeFor(_: *VM, flags: u8) !Text {
        return switch (@as(u8, flags)) {
            2 => "f32",
            3 => "f64",
            4 => "bool",
            7 => "unit",
            10 => "i8",
            11 => "i16",
            12 => "i32",
            13 => "i64",
            14 => "u8",
            15 => "u16",
            16 => "u32",
            17 => "u64",
            18 => "usize",
            else => "i128",
        };
    }
};

pub fn run(a: Allocator, program: Program, entry: Text, diag: *Text) !i32 {
    return runWithGrant(a, program, entry, null, diag);
}
pub fn runWithFileRead(a: Allocator, program: Program, entry: Text, grant: FileReadGrant, diag: *Text) !i32 {
    return runWithGrant(a, program, entry, grant, diag);
}
fn runWithGrant(a: Allocator, program: Program, entry: Text, grant: ?FileReadGrant, diag: *Text) !i32 {
    diag.* = "";
    var vm: VM = .{ .a = a, .program = program, .grant = grant };
    const idx = try vm.function(entry);
    const f = program.functions[idx];
    if (f.params != @intFromBool(grant != null) or !std.mem.eql(u8, try vm.constant(f.result_type, .type_name), "i32")) return error.InvalidEntrySignature;
    const v = try vm.invoke(idx, if (grant != null) &.{.{ .cap = {} }} else &.{});
    defer release(v, a);
    if (v != .integer) return error.InvalidBytecode;
    return std.math.cast(i32, v.integer) orelse error.InvalidBytecode;
}

fn testTree(a: Allocator, source: Text) !Program {
    var diag: Text = "";
    const tree = try @import("sexpr.zig").parse(a, source, &diag);
    const blob = try bytecode.compile(a, tree, &diag);
    return bytecode.load(a, blob, &diag);
}

fn testRun(source: Text) !i32 {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const program = try testTree(arena.allocator(), source);
    var diag: Text = "";
    return run(std.testing.allocator, program, "main", &diag);
}

test "for snapshots arrays; while scopes and returns unwind; if is lazy" {
    try std.testing.expectEqual(9, try testRun(
        \\(module m (fn main () i32
        \\  (var xs (array 3 i32) (array_of i32 1 2 3)) (var total i32 0)
        \\  (for x xs (block (set xs (array_of i32 0 0 0)) (set total (+ total x))))
        \\  (while (> total 3) (block (let x i32 total) (set total (- x 1))))
        \\  (for x (array_of i32 4 5 6)
        \\    (while (= x (int i32 6)) (return (if true (+ total x) (/ 1 0)))))
        \\  0))
    ));
}

test "function values, block values, match and if expressions compose" {
    try std.testing.expectEqual(25, try testRun(
        \\(module m
        \\  (fn add3 ((x i32)) i32 (+ x 3))
        \\  (fn apply ((f (fn (i32) i32)) (x i32)) i32 (f x))
        \\  (fn pick ((n i32)) i32 (block (let y i32 (* n 2)) (if (> y 10) (- y 1) (+ y 1))))
        \\  (fn get ((take bool)) (result i32) (if take (ok 7) (err .Invalid)))
        \\  (fn main () i32
        \\    (let a i32 (apply add3 4))
        \\    (let b i32 (pick 6))
        \\    (let c i32 (match (get true) (ok v v) (err e 0)))
        \\    (+ a (+ b c))))
    ));
}

test "try in a partially constructed aggregate exits its function from a loop" {
    try std.testing.expectEqual(17, try testRun(
        \\(module m (fn f () (result i32)
        \\  (for x (array_of i32 1 2) (block
        \\    (let vals (array 2 string) (array_of string "allocated" (try (err .Io))))
        \\    (return (ok 99))))
        \\  (return (ok 99)))
        \\ (fn main () i32 (match (f) (ok n n)
        \\  (err e (if (= e .Io) 17 0)))))
    ));
}

test "named error values keep their owner type through try and comparison" {
    try std.testing.expectEqual(7, try testRun(
        \\(module m
        \\  (errtype IoError NotFound)
        \\  (errtype NetError Timeout)
        \\  (errtype AppError (includes IoError) (includes NetError) InvalidPath)
        \\  (fn io () (result i32 IoError) (err .NotFound))
        \\  (fn fail () (result i32 AppError) (err .NotFound))
        \\  (fn main () i32
        \\    (match (fail)
        \\      (ok n n)
        \\      (err e (if (= e IoError.NotFound) 7 0)))))
    ));
}

test "built-in Error can be included and propagated as a direct member" {
    try std.testing.expectEqual(9, try testRun(
        \\(module m
        \\  (errtype AppError (includes Error) InvalidPath)
        \\  (fn io () (result i32 Error) (err .Io))
        \\  (fn load () (result i32 AppError) (let n i32 (try (io))) (ok n))
        \\  (fn main () i32
        \\    (match (load)
        \\      (ok n n)
        \\      (err e (if (= e .Io) 9 0)))))
    ));
}

test "checked arithmetic, byte bounds, array bounds and recursion traps" {
    try std.testing.expectError(error.IndexOutOfBounds, testRun("(module m (fn main () i32 (at (array_of i32) 0)))"));
    try std.testing.expectError(error.IndexOutOfBounds, testRun("(module m (fn main () i32 (let x u8 (at (utf8_bytes \"abc\") 3)) 0))"));
    try std.testing.expectError(error.IntegerOverflow, testRun("(module m (fn main () i32 (/ -2147483648 -1)))"));
    try std.testing.expectError(error.IntegerOverflow, testRun("(module m (fn main () i32 (let x u64 (* 18446744073709551615 18446744073709551615)) 0))"));
    try std.testing.expectError(error.DivisionByZero, testRun("(module m (fn main () i32 (% 1 0)))"));
    try std.testing.expectError(error.RecursionLimit, testRun("(module m (fn main () i32 (let s string \"frame\") (main)))"));
    try std.testing.expectEqual(2, try testRun("(module m (fn main () i32 (+ (% -2147483648 -1) (% -7 -3))))"));
}

test "returned aggregate survives recursive frame cleanup; byte slices preserve escapes" {
    try std.testing.expectEqual(10, try testRun(
        \\(module m (fn f ((n i32)) (record (text string))
        \\  (if (> n 0) (f (- n 1)) (record_of ((text string "é\n")))))
        \\ (fn main () i32 (let bytes (slice u8) (utf8_bytes (field (f 12) text)))
        \\  (match (convert i32 (at bytes 2)) (ok x x) (err e 0))))
    ));
}

test "f32 arithmetic rounds each operation and floating zero division follows IEEE" {
    try std.testing.expectEqual(1, try testRun(
        \\(module m (fn main () i32 (let x f32 (+ (float f32 16777216) (float f32 1)))
        \\  (let inf f64 (/ (float f64 1) (float f64 0)))
        \\  (if (= x (float f32 16777216)) (if (> inf (float f64 1)) 1 2) 3)))
    ));
}

test "read authority enters only through host binding and preserves read order" {
    const Reader = struct {
        next: u8 = 0,
        fn read(ptr: *anyopaque) ReadResult {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.next += 1;
            return if (self.next > 2) .{ .err = .Denied } else .{ .ok = self.next };
        }
    };
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const program = try testTree(arena.allocator(),
        \\(module m (fn digits ((x u8) (y u8)) u8 (+ (* x 10) y))
        \\ (fn get ((c FileReadCap)) (result u8) (effects file.read)
        \\  (ok (digits (try (read_byte c)) (try (read_byte c)))))
        \\ (fn main ((c FileReadCap)) i32 (effects file.read)
        \\  (match (get c) (ok x (match (read_byte c) (ok b 0)
        \\    (err e (if (= e .Denied) (if (= x 12) 12 0) 0)))) (err e 0))))
    );
    var reader: Reader = .{};
    var diag: Text = "";
    try std.testing.expectError(error.InvalidEntrySignature, run(std.testing.allocator, program, "main", &diag));
    std.testing.allocator.free(diag);
    try std.testing.expectEqual(12, try runWithFileRead(std.testing.allocator, program, "main", .{ .context = &reader, .read = Reader.read }, &diag));
    try std.testing.expectEqual(3, reader.next);
}

fn allocationTrial(a: Allocator, program: bytecode.Program) !void {
    var diag: Text = "";
    defer a.free(diag);
    try std.testing.expectEqual(2, try run(a, program, "main", &diag));
}

test "allocation failures unwind call arguments, scopes, and partially initialized values" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const program = try testTree(arena.allocator(),
        \\(module m (fn wrap ((xs (array 2 string))) (result (record (item string)))
        \\ (ok (record_of ((item string (at xs 1))))))
        \\ (fn main () i32 (match (wrap (array_of string "abc" "é"))
        \\ (ok r (match (convert i32 (len (utf8_bytes (field r item)))) (ok x x) (err e 0)))
        \\ (err e 0))))
    );
    try std.testing.checkAllAllocationFailures(std.testing.allocator, allocationTrial, .{program});
}
