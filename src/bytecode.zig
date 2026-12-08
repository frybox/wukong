const std = @import("std");
const sexpr = @import("sexpr.zig");
const compiler = @import("compiler.zig");
const data = @import("data_types.zig");

const Node = sexpr.Node;
const Text = []const u8;
const Allocator = std.mem.Allocator;

pub const magic = "RUYI";
pub const version: u16 = 1;
pub const language_major: u8 = 0;
pub const language_minor: u8 = 4;
pub const target_host: u8 = 0;
pub const pointer_width: u8 = @sizeOf(usize);
pub const header_size: usize = 42;
pub const instruction_size: usize = 16;
pub const function_size: usize = 28;
pub const max_code = 1_000_000;
pub const max_constants = 1_000_000;

/// RUYI v1 uses fixed numeric values. Values below 128 are reserved for
/// future compatibility. The executable instruction space starts at 128.
pub const Op = enum(u8) {
    load_const = 128,
    load_local = 129,
    store_local = 130,
    add = 131,
    sub = 132,
    mul = 133,
    div = 134,
    rem = 135,
    compare = 136,
    jump = 137,
    jump_if = 138,
    invoke = 139,
    return_reg = 140,
    result_ok = 141,
    result_err = 142,
    result_try = 143,
    result_match = 144,
    make_array = 145,
    make_record = 146,
    make_string = 147,
    read_byte = 148,
    make_bytes = 149,
    make_error = 150,
    convert = 151,
    array_at = 152,
    array_len = 153,
    record_field = 154,
    move = 155,
    result_value = 157,
    halt = 158,
};

pub const ConstantKind = enum(u8) { atom = 1, string = 2, symbol = 3, type_name = 4 };
pub const Constant = struct { kind: ConstantKind, bytes: []const u8 };
pub const TypeField = struct { name: u32, type_name: u32 };
pub const RecordType = struct { name: u32, field_start: u32, field_count: u16, flags: u16 };
pub const Instruction = extern struct { op: u8, flags: u8, dst: u16, a: u32, b: u32, c: u32 };
pub const Function = struct {
    name: u32,
    result_type: u32,
    code_start: u32,
    code_len: u32,
    registers: u16,
    params: u16,
    flags: u16,
};
pub const Program = struct {
    constants: []const Constant,
    types: []const RecordType,
    fields: []const TypeField,
    functions: []const Function,
    code: []const Instruction,
};

pub fn prepare(a: Allocator, root: Node, diag: *Text) !Node {
    compiler.validateTree(a, root, diag) catch |err| return err;
    return root;
}

const TypeCode = enum(u8) { inferred = 0, integer = 1, f32 = 2, f64 = 3, boolean = 4, error_code = 5, capability = 6, i8 = 10, i16 = 11, i32 = 12, i64 = 13, u8 = 14, u16 = 15, u32 = 16, u64 = 17, usize = 18 };
fn typeCode(t: Text) TypeCode {
    if (std.mem.eql(u8, t, "i8")) return @fromBackingInt(@intCast(10));
    if (std.mem.eql(u8, t, "i16")) return @fromBackingInt(@intCast(11));
    if (std.mem.eql(u8, t, "i32")) return @fromBackingInt(@intCast(12));
    if (std.mem.eql(u8, t, "i64")) return @fromBackingInt(@intCast(13));
    if (std.mem.eql(u8, t, "u8")) return @fromBackingInt(@intCast(14));
    if (std.mem.eql(u8, t, "u16")) return @fromBackingInt(@intCast(15));
    if (std.mem.eql(u8, t, "u32")) return @fromBackingInt(@intCast(16));
    if (std.mem.eql(u8, t, "u64")) return @fromBackingInt(@intCast(17));
    if (std.mem.eql(u8, t, "usize")) return @fromBackingInt(@intCast(18));
    if (std.mem.eql(u8, t, "f32")) return .f32;
    if (std.mem.eql(u8, t, "f64")) return .f64;
    if (std.mem.eql(u8, t, "bool")) return .boolean;
    if (std.mem.eql(u8, t, "errorcode")) return .error_code;
    if (std.mem.eql(u8, t, "FileReadCap")) return .capability;
    return .integer;
}
fn head(n: Node) Text {
    return if (n.children.len > 0) n.children[0].atom orelse "" else "";
}
fn isHead(n: Node, s: Text) bool {
    return std.mem.eql(u8, head(n), s);
}

const Lower = struct {
    a: Allocator,
    constants: std.ArrayList(Constant) = .empty,
    types: std.ArrayList(RecordType) = .empty,
    fields: std.ArrayList(TypeField) = .empty,
    code: std.ArrayList(Instruction) = .empty,
    functions: std.ArrayList(Function) = .empty,

    const Local = struct { name: Text, slot: u16 };
    const Fn = struct { index: usize, locals: std.ArrayList(Local) = .empty, registers: u16 = 0, params: u16 = 0, result_type: u32 = std.math.maxInt(u32) };

    fn constant(l: *Lower, kind: ConstantKind, bytes: Text) !u32 {
        for (l.constants.items, 0..) |c, i| if (c.kind == kind and std.mem.eql(u8, c.bytes, bytes)) return @intCast(i);
        try l.constants.append(l.a, .{ .kind = kind, .bytes = try l.a.dupe(u8, bytes) });
        return @intCast(l.constants.items.len - 1);
    }
    fn recordType(l: *Lower, n: Node) !u32 {
        const type_name = n.typ;
        if (type_name.len == 0) return std.math.maxInt(u32);
        const name = try l.constant(.type_name, type_name);
        for (l.types.items, 0..) |item, i| if (item.name == name) return @intCast(i);
        const rows = if (n.children.len == 2) n.children[1].children else return error.InvalidBytecode;
        const start: u32 = @intCast(l.fields.items.len);
        for (rows) |row| {
            if (row.children.len < 3) return error.InvalidBytecode;
            try l.fields.append(l.a, .{ .name = try l.constant(.symbol, row.children[0].atom orelse return error.InvalidBytecode), .type_name = try l.constant(.type_name, row.children[1].atom orelse row.children[1].typ) });
        }
        try l.types.append(l.a, .{ .name = name, .field_start = start, .field_count = @intCast(rows.len), .flags = 0 });
        return @intCast(l.types.items.len - 1);
    }

    fn fieldIndex(l: *Lower, type_index: u32, field_name: Text) ?u32 {
        if (type_index >= l.types.items.len) return null;
        const t = l.types.items[type_index];
        for (l.fields.items[t.field_start .. t.field_start + t.field_count], 0..) |field, i| if (field.name < l.constants.items.len and std.mem.eql(u8, l.constants.items[field.name].bytes, field_name)) return @intCast(i);
        return null;
    }

    fn emit(l: *Lower, op: Op, flags: u8, dst: u16, a: u32, b: u32, c: u32) !usize {
        if (l.code.items.len >= max_code) return error.InvalidBytecode;
        try l.code.append(l.a, .{ .op = @backingInt(op), .flags = flags, .dst = dst, .a = a, .b = b, .c = c });
        return l.code.items.len - 1;
    }
    fn patch(l: *Lower, at: usize, target: usize) void {
        l.code.items[at].c = @intCast(target);
    }
    fn local(f: *Fn, l: *Lower, name: Text) !u16 {
        for (f.locals.items) |item| if (std.mem.eql(u8, item.name, name)) return item.slot;
        const slot: u16 = f.registers;
        f.registers += 1;
        try f.locals.append(l.a, .{ .name = try l.a.dupe(u8, name), .slot = slot });
        return slot;
    }
    fn lookup(f: *Fn, name: Text) ?u16 {
        var i = f.locals.items.len;
        while (i > 0) {
            i -= 1;
            if (std.mem.eql(u8, f.locals.items[i].name, name)) return f.locals.items[i].slot;
        }
        return null;
    }
    fn temp(f: *Fn) !u16 {
        const r = f.registers;
        f.registers += 1;
        return r;
    }

    fn expr(l: *Lower, f: *Fn, n: Node) !u16 {
        if (n.atom) |s| {
            const r = try Lower.temp(f);
            if (s.len > 0 and s[0] == '"') {
                const idx = try l.constant(.string, try decodeString(l.a, s));
                _ = try l.emit(.make_string, 0, r, idx, 0, 0);
            } else if (std.mem.eql(u8, s, "true") or std.mem.eql(u8, s, "false")) {
                const idx = try l.constant(.atom, s);
                _ = try l.emit(.load_const, @backingInt(TypeCode.boolean), r, idx, 0, 0);
            } else if (Lower.lookup(f, s)) |slot| _ = try l.emit(.load_local, 0, r, slot, 0, 0) else {
                const idx = try l.constant(.atom, s);
                _ = try l.emit(.load_const, @backingInt(typeCode(n.typ)), r, idx, 0, 0);
            }
            return r;
        }
        if (n.children.len < 2) return error.InvalidBytecode;
        const op = head(n);
        if (std.mem.eql(u8, op, "if") and n.children.len == 4) {
            const cond = try l.expr(f, n.children[1]);
            const out = try Lower.temp(f);
            const jump = try l.emit(.jump_if, 0, 0, cond, 0, 0);
            const then_r = try l.expr(f, n.children[2]);
            _ = try l.emit(.move, 0, out, then_r, 0, 0);
            const end = try l.emit(.jump, 0, 0, 0, 0, 0);
            l.patch(jump, l.code.items.len);
            const else_r = try l.expr(f, n.children[3]);
            _ = try l.emit(.move, 0, out, else_r, 0, 0);
            l.patch(end, l.code.items.len);
            return out;
        }
        if (std.mem.eql(u8, op, "int") and n.children.len == 3) {
            const r = try Lower.temp(f);
            const idx = try l.constant(.atom, n.children[2].atom orelse return error.InvalidBytecode);
            _ = try l.emit(.load_const, @backingInt(typeCode(n.children[1].atom orelse "")), r, idx, 0, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "float") and n.children.len == 3) {
            const r = try Lower.temp(f);
            const idx = try l.constant(.atom, n.children[2].atom orelse return error.InvalidBytecode);
            _ = try l.emit(.load_const, @backingInt(typeCode(n.children[1].atom orelse "")), r, idx, 0, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "error") and n.children.len == 2) {
            const r = try Lower.temp(f);
            const idx = try l.constant(.symbol, n.children[1].atom orelse return error.InvalidBytecode);
            _ = try l.emit(.make_error, 0, r, idx, 0, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "ok") or std.mem.eql(u8, op, "err")) {
            const r = try Lower.temp(f);
            const value = if (std.mem.eql(u8, op, "err") and n.children[1].atom != null) blk: {
                const error_code = try l.constant(.symbol, n.children[1].atom.?);
                const code_reg = try Lower.temp(f);
                _ = try l.emit(.make_error, 0, code_reg, error_code, 0, 0);
                break :blk code_reg;
            } else try l.expr(f, n.children[1]);
            _ = try l.emit(if (std.mem.eql(u8, op, "ok")) .result_ok else .result_err, 0, r, value, 0, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "try")) {
            const r = try Lower.temp(f);
            const value = try l.expr(f, n.children[1]);
            _ = try l.emit(.result_try, 0, r, value, 0, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "call")) {
            const r = try Lower.temp(f);
            const name = n.children[1].atom orelse return error.InvalidBytecode;
            const fn_idx = l.findFunction(name) orelse return error.InvalidBytecode;
            const base = try Lower.temp(f);
            for (n.children[2..], 0..) |arg, i| {
                const ar = try l.expr(f, arg);
                _ = try l.emit(.move, 0, base + @as(u16, @intCast(i)), ar, 0, 0);
            }
            _ = try l.emit(.invoke, 0, r, @intCast(fn_idx), base, @intCast(n.children.len - 2));
            return r;
        }
        if (std.mem.eql(u8, op, "array_of") or std.mem.eql(u8, op, "record_of")) {
            if (std.mem.eql(u8, op, "record_of")) _ = try l.recordType(n);
            const r = try Lower.temp(f);
            const base = try Lower.temp(f);
            const start: usize = if (std.mem.eql(u8, op, "array_of")) 2 else 1;
            var count: u32 = 0;
            const record_rows = if (std.mem.eql(u8, op, "record_of")) n.children[1].children else n.children[start..];
            for (record_rows) |child| {
                const ar = try l.expr(f, if (std.mem.eql(u8, op, "record_of")) child.children[2] else child);
                _ = try l.emit(.move, 0, base + @as(u16, @intCast(count)), ar, 0, 0);
                count += 1;
            }
            _ = try l.emit(if (std.mem.eql(u8, op, "array_of")) .make_array else .make_record, 0, r, base, count, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "len")) {
            const r = try Lower.temp(f);
            const x = try l.expr(f, n.children[1]);
            _ = try l.emit(.array_len, 0, r, x, 0, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "at")) {
            const r = try Lower.temp(f);
            const x = try l.expr(f, n.children[1]);
            const i = try l.expr(f, n.children[2]);
            _ = try l.emit(.array_at, 0, r, x, i, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "utf8_bytes")) {
            const r = try Lower.temp(f);
            const x = try l.expr(f, n.children[1]);
            _ = try l.emit(.make_bytes, 0, r, x, 0, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "convert")) {
            const r = try Lower.temp(f);
            const x = try l.expr(f, n.children[2]);
            const idx = try l.constant(.type_name, n.children[1].atom orelse return error.InvalidBytecode);
            _ = try l.emit(.convert, 0, r, x, idx, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "read_byte")) {
            const r = try Lower.temp(f);
            const x = try l.expr(f, n.children[1]);
            _ = try l.emit(.read_byte, 0, r, x, 0, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "field") and n.children.len == 3) {
            const r = try Lower.temp(f);
            const x = try l.expr(f, n.children[1]);
            const field_name = n.children[2].atom orelse return error.InvalidBytecode;
            const type_index = for (l.types.items, 0..) |record, i| {
                if (record.name < l.constants.items.len and std.mem.eql(u8, l.constants.items[record.name].bytes, n.children[1].typ)) break @as(u32, @intCast(i));
            } else return error.InvalidBytecode;
            const field_index = l.fieldIndex(type_index, field_name) orelse return error.InvalidBytecode;
            _ = try l.emit(.record_field, 0, r, x, type_index, field_index);
            return r;
        }
        const binary = [_][]const u8{ "+", "-", "*", "/", "%", "=", "<", ">", "<=", ">=" };
        for (binary, 0..) |symbol, i| if (std.mem.eql(u8, op, symbol)) {
            const r = try Lower.temp(f);
            const x = try l.expr(f, n.children[1]);
            const y = try l.expr(f, n.children[2]);
            _ = try l.emit(if (i < 5) @as(Op, @fromBackingInt(@intCast(131 + i))) else .compare, @backingInt(typeCode(n.children[1].typ)), r, x, y, @intCast(i));
            return r;
        };
        return error.InvalidBytecode;
    }

    fn statement(l: *Lower, f: *Fn, n: Node) !void {
        if (n.children.len < 2) return error.InvalidBytecode;
        const op = head(n);
        if (std.mem.eql(u8, op, "return")) {
            const r = try l.expr(f, n.children[1]);
            _ = try l.emit(.return_reg, 0, 0, r, 0, 0);
            return;
        }
        if (std.mem.eql(u8, op, "let") or std.mem.eql(u8, op, "var")) {
            const slot = try Lower.local(f, l, n.children[1].atom orelse return error.InvalidBytecode);
            const r = try l.expr(f, n.children[3]);
            _ = try l.emit(.store_local, @intFromBool(std.mem.eql(u8, op, "var")), 0, slot, r, 0);
            return;
        }
        if (std.mem.eql(u8, op, "set")) {
            const slot = Lower.lookup(f, n.children[1].atom orelse return error.InvalidBytecode) orelse return error.InvalidBytecode;
            const r = try l.expr(f, n.children[2]);
            _ = try l.emit(.store_local, 1, 0, slot, r, 0);
            return;
        }
        if (std.mem.eql(u8, op, "if")) {
            const cond = try l.expr(f, n.children[1]);
            const jump = try l.emit(.jump_if, 0, 0, cond, 0, 0);
            for (n.children[2].children[1..]) |item| try l.statement(f, item);
            const end = try l.emit(.jump, 0, 0, 0, 0, 0);
            l.patch(jump, l.code.items.len);
            if (n.children.len == 4) for (n.children[3].children[1..]) |item| try l.statement(f, item);
            l.patch(end, l.code.items.len);
            return;
        }
        if (std.mem.eql(u8, op, "for") and n.children.len >= 3) {
            const sequence = try l.expr(f, n.children[2]);
            const index = try Lower.temp(f);
            const zero = try l.constant(.atom, "0");
            _ = try l.emit(.load_const, 0, index, zero, 0, 0);
            const start = l.code.items.len;
            const length = try Lower.temp(f);
            _ = try l.emit(.array_len, 0, length, sequence, 0, 0);
            const cond = try Lower.temp(f);
            _ = try l.emit(.compare, 0, cond, index, length, 6);
            const done = try l.emit(.jump_if, 0, 0, cond, 0, 0);
            const item = try Lower.temp(f);
            _ = try l.emit(.array_at, 0, item, sequence, index, 0);
            const slot = try Lower.local(f, l, n.children[1].atom orelse return error.InvalidBytecode);
            _ = try l.emit(.store_local, 0, 0, slot, item, 0);
            for (n.children[3..]) |item_node| try l.statement(f, item_node);
            const one = try l.constant(.atom, "1");
            const one_reg = try Lower.temp(f);
            _ = try l.emit(.load_const, 0, one_reg, one, 0, 0);
            _ = try l.emit(.add, 0, index, index, one_reg, 0);
            _ = try l.emit(.jump, 0, 0, 0, 0, @intCast(start));
            l.patch(done, l.code.items.len);
            return;
        }
        if (std.mem.eql(u8, op, "match") and n.children.len == 4) {
            const value = try l.expr(f, n.children[1]);
            const match_test = try Lower.temp(f);
            _ = try l.emit(.result_match, 0, match_test, value, 0, 0);
            const no_success = try l.emit(.jump_if, 0, 0, match_test, 0, 0);
            const ok_arm = n.children[2];
            const ok_slot = try Lower.local(f, l, ok_arm.children[1].atom orelse return error.InvalidBytecode);
            const ok_value = try Lower.temp(f);
            _ = try l.emit(.result_value, 1, ok_value, value, 0, 0);
            _ = try l.emit(.store_local, 0, 0, ok_slot, ok_value, 0);
            for (ok_arm.children[2..]) |item| try l.statement(f, item);
            const end = try l.emit(.jump, 0, 0, 0, 0, 0);
            l.patch(no_success, l.code.items.len);
            const err_arm = n.children[3];
            const err_slot = try Lower.local(f, l, err_arm.children[1].atom orelse return error.InvalidBytecode);
            const err_value = try Lower.temp(f);
            _ = try l.emit(.result_value, 0, err_value, value, 0, 0);
            _ = try l.emit(.store_local, 0, 0, err_slot, err_value, 0);
            for (err_arm.children[2..]) |item| try l.statement(f, item);
            l.patch(end, l.code.items.len);
            return;
        }
        if (std.mem.eql(u8, op, "while")) {
            const start = l.code.items.len;
            const cond = try l.expr(f, n.children[1]);
            const jump = try l.emit(.jump_if, 0, 0, cond, 0, 0);
            for (n.children[2..]) |item| try l.statement(f, item);
            _ = try l.emit(.jump, 0, 0, 0, 0, @intCast(start));
            l.patch(jump, l.code.items.len);
            return;
        }
        _ = try l.expr(f, n);
    }

    fn findFunction(l: *Lower, name: Text) ?usize {
        for (l.functions.items, 0..) |fun, i| if (fun.name < l.constants.items.len and std.mem.eql(u8, l.constants.items[fun.name].bytes, name)) return i;
        return null;
    }

    fn function(l: *Lower, n: Node, index: usize) !void {
        if (n.children.len < 4) return error.InvalidBytecode;
        var f: Fn = .{ .index = index, .result_type = try l.constant(.type_name, n.children[3].atom orelse "") };
        for (n.children[2].children) |param| {
            if (param.children.len != 2) return error.InvalidBytecode;
            _ = try Lower.local(&f, l, param.children[0].atom orelse return error.InvalidBytecode);
            f.params += 1;
        }
        const start = l.code.items.len;
        const body_start: usize = 4 + @as(usize, @intFromBool(n.children.len > 4 and isHead(n.children[4], "effects")));
        for (n.children[body_start..]) |item| try l.statement(&f, item);
        const name = try l.constant(.symbol, n.children[1].atom orelse return error.InvalidBytecode);
        l.functions.items[index] = .{ .name = name, .result_type = f.result_type, .code_start = @intCast(start), .code_len = @intCast(l.code.items.len - start), .registers = f.registers, .params = f.params, .flags = 0 };
    }
};

fn decodeString(a: Allocator, quoted: Text) !Text {
    var out: std.ArrayList(u8) = .empty;
    if (quoted.len < 2) return error.InvalidBytecode;
    var i: usize = 1;
    while (i + 1 < quoted.len) : (i += 1) {
        if (quoted[i] != '\\') try out.append(a, quoted[i]) else {
            i += 1;
            try out.append(a, switch (quoted[i]) {
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                else => quoted[i],
            });
        }
    }
    return out.toOwnedSlice(a);
}
fn appendInt(out: *std.ArrayList(u8), a: Allocator, comptime T: type, value: T) !void {
    var b: [@sizeOf(T)]u8 = undefined;
    std.mem.writeInt(T, &b, value, .little);
    try out.appendSlice(a, &b);
}
fn readInt(bytes: []const u8, pos: *usize, comptime T: type) !T {
    if (bytes.len - pos.* < @sizeOf(T)) return error.InvalidBytecode;
    const p: *const [@sizeOf(T)]u8 = @ptrCast(bytes.ptr + pos.*);
    const v = std.mem.readInt(T, p, .little);
    pos.* += @sizeOf(T);
    return v;
}

pub fn compile(a: Allocator, root: Node, diag: *Text) ![]u8 {
    diag.* = "";
    var l: Lower = .{ .a = a };
    try compiler.validateTree(a, root, diag);
    if (!isHead(root, "module") or root.children.len < 2) return error.InvalidBytecode;
    for (root.children[2..]) |fun| {
        if (isHead(fun, "fn")) {
            const name = fun.children[1].atom orelse return error.InvalidBytecode;
            const name_index = try l.constant(.symbol, name);
            try l.functions.append(a, .{ .name = name_index, .result_type = 0, .code_start = 0, .code_len = 0, .registers = 0, .params = 0, .flags = 0 });
        }
    }
    var function_index: usize = 0;
    for (root.children[2..]) |fun| {
        if (isHead(fun, "fn")) {
            try l.function(fun, function_index);
            function_index += 1;
        }
    }
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, magic);
    try appendInt(&out, a, u16, version);
    try out.appendSlice(a, &.{ target_host, pointer_width, language_major, language_minor });
    try appendInt(&out, a, u16, 256);
    try appendInt(&out, a, u16, 0);
    try appendInt(&out, a, u32, @intCast(l.constants.items.len));
    try appendInt(&out, a, u32, @intCast(l.functions.items.len));
    try appendInt(&out, a, u32, @intCast(l.code.items.len));
    try appendInt(&out, a, u32, @intCast(l.types.items.len));
    try appendInt(&out, a, u32, @intCast(l.fields.items.len));
    try appendInt(&out, a, u32, header_size);
    try appendInt(&out, a, u32, header_size);
    for (l.constants.items) |c| {
        try out.append(a, @backingInt(c.kind));
        try appendInt(&out, a, u32, @intCast(c.bytes.len));
        try out.appendSlice(a, c.bytes);
    }
    for (l.types.items) |t| {
        try appendInt(&out, a, u32, t.name);
        try appendInt(&out, a, u32, t.field_start);
        try appendInt(&out, a, u16, t.field_count);
        try appendInt(&out, a, u16, t.flags);
    }
    for (l.fields.items) |field| {
        try appendInt(&out, a, u32, field.name);
        try appendInt(&out, a, u32, field.type_name);
    }
    for (l.functions.items) |f| {
        try appendInt(&out, a, u32, f.name);
        try appendInt(&out, a, u32, f.result_type);
        try appendInt(&out, a, u32, f.code_start);
        try appendInt(&out, a, u32, f.code_len);
        try appendInt(&out, a, u16, f.registers);
        try appendInt(&out, a, u16, f.params);
        try appendInt(&out, a, u16, f.flags);
        try appendInt(&out, a, u16, 0);
    }
    for (l.code.items) |ins| {
        try out.append(a, ins.op);
        try out.append(a, ins.flags);
        try appendInt(&out, a, u16, ins.dst);
        try appendInt(&out, a, u32, ins.a);
        try appendInt(&out, a, u32, ins.b);
        try appendInt(&out, a, u32, ins.c);
    }
    return out.toOwnedSlice(a);
}

pub fn load(a: Allocator, bytes: []const u8, diag: *Text) !Program {
    diag.* = "invalid bytecode header or version";
    if (bytes.len < header_size or !std.mem.eql(u8, bytes[0..4], magic)) return error.InvalidBytecode;
    var p: usize = 4;
    if (try readInt(bytes, &p, u16) != version) return error.InvalidBytecode;
    if (bytes[p] != target_host or bytes[p + 1] != pointer_width or bytes[p + 2] != language_major or bytes[p + 3] != language_minor) return error.InvalidBytecode;
    p += 4;
    if (try readInt(bytes, &p, u16) != 256) return error.InvalidBytecode;
    _ = try readInt(bytes, &p, u16);
    const cc = try readInt(bytes, &p, u32);
    const fc = try readInt(bytes, &p, u32);
    const ic = try readInt(bytes, &p, u32);
    const tc = try readInt(bytes, &p, u32);
    const field_count = try readInt(bytes, &p, u32);
    if (try readInt(bytes, &p, u32) != header_size) return error.InvalidBytecode;
    _ = try readInt(bytes, &p, u32);
    if (cc > max_constants or ic > max_code) return error.InvalidBytecode;
    const constants = try a.alloc(Constant, cc);
    for (constants) |*c| {
        c.kind = @fromBackingInt(@intCast(try readInt(bytes, &p, u8)));
        const len = try readInt(bytes, &p, u32);
        if (len > bytes.len - p) return error.InvalidBytecode;
        c.bytes = try a.dupe(u8, bytes[p .. p + len]);
        p += len;
    }
    const types = try a.alloc(RecordType, tc);
    for (types) |*t| {
        t.name = try readInt(bytes, &p, u32);
        t.field_start = try readInt(bytes, &p, u32);
        t.field_count = try readInt(bytes, &p, u16);
        t.flags = try readInt(bytes, &p, u16);
        if (t.name >= cc or t.field_start + t.field_count > field_count) return error.InvalidBytecode;
    }
    const fields = try a.alloc(TypeField, field_count);
    for (fields) |*field| {
        field.name = try readInt(bytes, &p, u32);
        field.type_name = try readInt(bytes, &p, u32);
        if (field.name >= cc or field.type_name >= cc) return error.InvalidBytecode;
    }
    const functions = try a.alloc(Function, fc);
    for (functions) |*f| {
        f.name = try readInt(bytes, &p, u32);
        f.result_type = try readInt(bytes, &p, u32);
        f.code_start = try readInt(bytes, &p, u32);
        f.code_len = try readInt(bytes, &p, u32);
        f.registers = try readInt(bytes, &p, u16);
        f.params = try readInt(bytes, &p, u16);
        f.flags = try readInt(bytes, &p, u16);
        _ = try readInt(bytes, &p, u16);
        if (f.name >= cc or f.code_start + f.code_len > ic) return error.InvalidBytecode;
    }
    if (bytes.len - p != ic * instruction_size) return error.InvalidBytecode;
    const code = try a.alloc(Instruction, ic);
    for (code) |*ins| {
        ins.* = .{ .op = try readInt(bytes, &p, u8), .flags = try readInt(bytes, &p, u8), .dst = try readInt(bytes, &p, u16), .a = try readInt(bytes, &p, u32), .b = try readInt(bytes, &p, u32), .c = try readInt(bytes, &p, u32) };
        if (ins.op < 128 or ins.op == 156 or ins.op > @backingInt(Op.halt)) return error.InvalidBytecode;
    }
    diag.* = "";
    return .{ .constants = constants, .types = types, .fields = fields, .functions = functions, .code = code };
}
