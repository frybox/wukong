const std = @import("std");
const sexpr = @import("sexpr.zig");
const compiler = @import("compiler.zig");
const data = @import("data_types.zig");

const Node = sexpr.Node;
const Text = []const u8;
const Allocator = std.mem.Allocator;

pub const magic = "RUYI";
pub const version: u16 = 2;
pub const language_major: u8 = 0;
pub const language_minor: u8 = 6;
pub const target_host: u8 = 0;
pub const pointer_width: u8 = @sizeOf(usize);
pub const header_size: usize = 42;
pub const instruction_size: usize = 16;
pub const function_size: usize = 28;
pub const max_code = 1_000_000;
pub const max_constants = 1_000_000;

/// RUYI v2 uses fixed numeric values. Values below 128 are reserved for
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
    load_function = 159,
    call_indirect = 160,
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

const TypeCode = enum(u8) { inferred = 0, integer = 1, f32 = 2, f64 = 3, boolean = 4, error_code = 5, capability = 6, unit = 7, i8 = 10, i16 = 11, i32 = 12, i64 = 13, u8 = 14, u16 = 15, u32 = 16, u64 = 17, usize = 18 };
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
    if (std.mem.eql(u8, t, "unit")) return .unit;
    if (std.mem.startsWith(u8, t, "RFn")) return .inferred;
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
    fn local(f: *Fn, l: *Lower, name: Text) anyerror!u16 {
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
    fn temp(f: *Fn) anyerror!u16 {
        const r = f.registers;
        f.registers += 1;
        return r;
    }

    fn unitValue(l: *Lower, f: *Fn) anyerror!u16 {
        const r = try Lower.temp(f);
        const idx = try l.constant(.atom, "unit");
        _ = try l.emit(.load_const, @backingInt(TypeCode.unit), r, idx, 0, 0);
        return r;
    }

    fn scoped(l: *Lower, f: *Fn, n: Node) anyerror!u16 {
        const count = f.locals.items.len;
        defer f.locals.shrinkRetainingCapacity(count);
        return l.expr(f, n);
    }

    fn typeText(n: Node) Text {
        return if (n.typ.len > 0) n.typ else n.atom orelse "";
    }

    /// 错误值用 Owner.Tag 全限定符号表示；标签本身仍由所属类型限定。
    fn tagName(a: Allocator, owner: Text, atom: Text) !Text {
        const split = std.mem.lastIndexOfScalar(u8, atom, '.');
        const name = if (split) |i| atom[i + 1 ..] else atom;
        return std.fmt.allocPrint(a, "{s}.{s}", .{ owner, name });
    }

    fn ifLower(l: *Lower, f: *Fn, n: Node) anyerror!u16 {
        const p = n.children;
        if (p.len != 3 and p.len != 4) return error.InvalidBytecode;
        const cond = try l.scoped(f, p[1]);
        if (p.len == 3) {
            const out = try l.unitValue(f);
            const jump = try l.emit(.jump_if, 0, 0, cond, 0, 0);
            _ = try l.scoped(f, p[2]);
            l.patch(jump, l.code.items.len);
            return out;
        }
        const out = try Lower.temp(f);
        const jump = try l.emit(.jump_if, 0, 0, cond, 0, 0);
        const yes = try l.scoped(f, p[2]);
        _ = try l.emit(.move, 0, out, yes, 0, 0);
        const end = try l.emit(.jump, 0, 0, 0, 0, 0);
        l.patch(jump, l.code.items.len);
        const no = try l.scoped(f, p[3]);
        _ = try l.emit(.move, 0, out, no, 0, 0);
        l.patch(end, l.code.items.len);
        return out;
    }

    fn blockLower(l: *Lower, f: *Fn, n: Node) anyerror!u16 {
        const count = f.locals.items.len;
        defer f.locals.shrinkRetainingCapacity(count);
        var last: ?u16 = null;
        for (n.children[1..]) |item| last = try l.expr(f, item);
        return last orelse l.unitValue(f);
    }

    fn letLower(l: *Lower, f: *Fn, n: Node) anyerror!u16 {
        const p = n.children;
        if (p.len != 4) return error.InvalidBytecode;
        const name = p[1].atom orelse return error.InvalidBytecode;
        const init = try l.scoped(f, p[3]);
        const slot = try Lower.local(f, l, name);
        _ = try l.emit(.store_local, @intFromBool(isHead(n, "var")), 0, slot, init, 0);
        return l.unitValue(f);
    }

    fn setLower(l: *Lower, f: *Fn, n: Node) anyerror!u16 {
        const p = n.children;
        if (p.len != 3) return error.InvalidBytecode;
        const slot = Lower.lookup(f, p[1].atom orelse return error.InvalidBytecode) orelse return error.InvalidBytecode;
        const value = try l.scoped(f, p[2]);
        _ = try l.emit(.store_local, 1, 0, slot, value, 0);
        return l.unitValue(f);
    }

    fn whileLower(l: *Lower, f: *Fn, n: Node) anyerror!u16 {
        const p = n.children;
        if (p.len != 3) return error.InvalidBytecode;
        const count = f.locals.items.len;
        defer f.locals.shrinkRetainingCapacity(count);
        const start = l.code.items.len;
        const cond = try l.scoped(f, p[1]);
        const jump = try l.emit(.jump_if, 0, 0, cond, 0, 0);
        _ = try l.expr(f, p[2]);
        _ = try l.emit(.jump, 0, 0, 0, 0, @intCast(start));
        l.patch(jump, l.code.items.len);
        return l.unitValue(f);
    }

    fn forLower(l: *Lower, f: *Fn, n: Node) anyerror!u16 {
        const p = n.children;
        if (p.len != 4) return error.InvalidBytecode;
        const count = f.locals.items.len;
        defer f.locals.shrinkRetainingCapacity(count);
        const sequence = try l.scoped(f, p[2]);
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
        const slot = try Lower.local(f, l, p[1].atom orelse return error.InvalidBytecode);
        _ = try l.emit(.store_local, 0, 0, slot, item, 0);
        _ = try l.expr(f, p[3]);
        const one = try l.constant(.atom, "1");
        const one_reg = try Lower.temp(f);
        _ = try l.emit(.load_const, 0, one_reg, one, 0, 0);
        _ = try l.emit(.add, 0, index, index, one_reg, 0);
        _ = try l.emit(.jump, 0, 0, 0, 0, @intCast(start));
        l.patch(done, l.code.items.len);
        return l.unitValue(f);
    }

    fn returnLower(l: *Lower, f: *Fn, n: Node) anyerror!u16 {
        const p = n.children;
        if (p.len != 2) return error.InvalidBytecode;
        const value = try l.scoped(f, p[1]);
        _ = try l.emit(.return_reg, 0, 0, value, 0, 0);
        return Lower.temp(f);
    }

    fn matchLower(l: *Lower, f: *Fn, n: Node) anyerror!u16 {
        const p = n.children;
        if (p.len != 4) return error.InvalidBytecode;
        const value = try l.scoped(f, p[1]);
        const matched = try Lower.temp(f);
        _ = try l.emit(.result_match, 0, matched, value, 0, 0);
        const no_success = try l.emit(.jump_if, 0, 0, matched, 0, 0);
        const out = try Lower.temp(f);

        const ok_count = f.locals.items.len;
        const ok_arm = p[2];
        const ok_slot = try Lower.local(f, l, ok_arm.children[1].atom orelse return error.InvalidBytecode);
        const ok_value = try Lower.temp(f);
        _ = try l.emit(.result_value, 1, ok_value, value, 0, 0);
        _ = try l.emit(.store_local, 0, 0, ok_slot, ok_value, 0);
        const ok_result = try l.expr(f, ok_arm.children[2]);
        _ = try l.emit(.move, 0, out, ok_result, 0, 0);
        f.locals.shrinkRetainingCapacity(ok_count);
        const end = try l.emit(.jump, 0, 0, 0, 0, 0);

        l.patch(no_success, l.code.items.len);
        const err_count = f.locals.items.len;
        const err_arm = p[3];
        const err_slot = try Lower.local(f, l, err_arm.children[1].atom orelse return error.InvalidBytecode);
        const err_value = try Lower.temp(f);
        _ = try l.emit(.result_value, 0, err_value, value, 0, 0);
        _ = try l.emit(.store_local, 0, 0, err_slot, err_value, 0);
        const err_result = try l.expr(f, err_arm.children[2]);
        _ = try l.emit(.move, 0, out, err_result, 0, 0);
        f.locals.shrinkRetainingCapacity(err_count);
        l.patch(end, l.code.items.len);
        return out;
    }

    fn applyLower(l: *Lower, f: *Fn, n: Node) anyerror!u16 {
        const p = n.children;
        if (p.len == 0) return l.unitValue(f);
        const out = try Lower.temp(f);
        var direct: ?usize = null;
        if (p[0].atom) |name| {
            if (Lower.lookup(f, name) == null) direct = l.findFunction(name);
        }
        if (direct) |index| {
            const base = try Lower.temp(f);
            for (p[1..], 0..) |arg, i| {
                const r = try l.scoped(f, arg);
                _ = try l.emit(.move, 0, base + @as(u16, @intCast(i)), r, 0, 0);
            }
            _ = try l.emit(.invoke, 0, out, @intCast(index), base, @intCast(p.len - 1));
            return out;
        }
        const callee_reg = try l.scoped(f, p[0]);
        const base = try Lower.temp(f);
        for (p[1..], 0..) |arg, i| {
            const r = try l.scoped(f, arg);
            _ = try l.emit(.move, 0, base + @as(u16, @intCast(i)), r, 0, 0);
        }
        _ = try l.emit(.call_indirect, 0, out, callee_reg, base, @intCast(p.len - 1));
        return out;
    }

    fn expr(l: *Lower, f: *Fn, n: Node) anyerror!u16 {
        if (n.atom) |s| {
            const r = try Lower.temp(f);
            if (s.len > 0 and s[0] == '"') {
                const idx = try l.constant(.string, try decodeString(l.a, s));
                _ = try l.emit(.make_string, 0, r, idx, 0, 0);
            } else if (std.mem.eql(u8, s, "true") or std.mem.eql(u8, s, "false")) {
                const idx = try l.constant(.atom, s);
                _ = try l.emit(.load_const, @backingInt(TypeCode.boolean), r, idx, 0, 0);
            } else if (Lower.lookup(f, s)) |slot| {
                _ = try l.emit(.load_local, 0, r, slot, 0, 0);
            } else if (l.findFunction(s)) |index| {
                _ = try l.emit(.load_function, 0, r, @intCast(index), 0, 0);
            } else {
                const idx = try l.constant(.atom, s);
                _ = try l.emit(.load_const, @backingInt(typeCode(n.typ)), r, idx, 0, 0);
            }
            return r;
        }
        const p = n.children;
        if (p.len == 0) return l.unitValue(f);
        const op = head(n);
        if (std.mem.eql(u8, op, "if")) return l.ifLower(f, n);
        if (std.mem.eql(u8, op, "block")) return l.blockLower(f, n);
        if (std.mem.eql(u8, op, "let") or std.mem.eql(u8, op, "var")) return l.letLower(f, n);
        if (std.mem.eql(u8, op, "set")) return l.setLower(f, n);
        if (std.mem.eql(u8, op, "while")) return l.whileLower(f, n);
        if (std.mem.eql(u8, op, "for")) return l.forLower(f, n);
        if (std.mem.eql(u8, op, "return")) return l.returnLower(f, n);
        if (std.mem.eql(u8, op, "match")) return l.matchLower(f, n);
        if (std.mem.eql(u8, op, "int") and p.len == 3) {
            const r = try Lower.temp(f);
            const idx = try l.constant(.atom, p[2].atom orelse return error.InvalidBytecode);
            _ = try l.emit(.load_const, @backingInt(typeCode(typeText(p[1]))), r, idx, 0, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "float") and p.len == 3) {
            const r = try Lower.temp(f);
            const idx = try l.constant(.atom, p[2].atom orelse return error.InvalidBytecode);
            _ = try l.emit(.load_const, @backingInt(typeCode(typeText(p[1]))), r, idx, 0, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "error") and p.len == 2) {
            const r = try Lower.temp(f);
            const full = try Lower.tagName(l.a, n.typ, p[1].atom orelse return error.InvalidBytecode);
            const idx = try l.constant(.symbol, full);
            _ = try l.emit(.make_error, 0, r, idx, 0, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "ok") or std.mem.eql(u8, op, "err")) {
            const r = try Lower.temp(f);
            const value = if (std.mem.eql(u8, op, "err") and p[1].atom != null) blk: {
                const parts = data.resultParts(n.typ) orelse return error.InvalidBytecode;
                const owner = if (p[1].typ.len > 0) p[1].typ else parts.err;
                const full = try Lower.tagName(l.a, owner, p[1].atom.?);
                const error_code = try l.constant(.symbol, full);
                const code_reg = try Lower.temp(f);
                _ = try l.emit(.make_error, 0, code_reg, error_code, 0, 0);
                break :blk code_reg;
            } else try l.scoped(f, p[1]);
            _ = try l.emit(if (std.mem.eql(u8, op, "ok")) .result_ok else .result_err, 0, r, value, 0, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "try")) {
            const r = try Lower.temp(f);
            const value = try l.scoped(f, p[1]);
            _ = try l.emit(.result_try, 0, r, value, 0, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "array_of") or std.mem.eql(u8, op, "record_of")) {
            if (std.mem.eql(u8, op, "record_of")) _ = try l.recordType(n);
            const r = try Lower.temp(f);
            const base = try Lower.temp(f);
            var count: u32 = 0;
            const rows = if (std.mem.eql(u8, op, "record_of")) p[1].children else p[2..];
            for (rows) |row| {
                const item = if (std.mem.eql(u8, op, "record_of")) row.children[2] else row;
                const ar = try l.scoped(f, item);
                _ = try l.emit(.move, 0, base + @as(u16, @intCast(count)), ar, 0, 0);
                count += 1;
            }
            _ = try l.emit(if (std.mem.eql(u8, op, "array_of")) .make_array else .make_record, 0, r, base, count, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "len")) {
            const r = try Lower.temp(f);
            const x = try l.scoped(f, p[1]);
            _ = try l.emit(.array_len, 0, r, x, 0, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "at")) {
            const r = try Lower.temp(f);
            const x = try l.scoped(f, p[1]);
            const i = try l.scoped(f, p[2]);
            _ = try l.emit(.array_at, 0, r, x, i, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "utf8_bytes")) {
            const r = try Lower.temp(f);
            const x = try l.scoped(f, p[1]);
            _ = try l.emit(.make_bytes, 0, r, x, 0, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "convert")) {
            const r = try Lower.temp(f);
            const x = try l.scoped(f, p[2]);
            const idx = try l.constant(.type_name, typeText(p[1]));
            _ = try l.emit(.convert, 0, r, x, idx, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "read_byte")) {
            const r = try Lower.temp(f);
            const x = try l.scoped(f, p[1]);
            _ = try l.emit(.read_byte, 0, r, x, 0, 0);
            return r;
        }
        if ((std.mem.eql(u8, op, "field") or std.mem.eql(u8, op, ".")) and p.len == 3) {
            const r = try Lower.temp(f);
            const x = try l.scoped(f, p[1]);
            const field_name = p[2].atom orelse return error.InvalidBytecode;
            const type_index = for (l.types.items, 0..) |record, i| {
                if (record.name < l.constants.items.len and std.mem.eql(u8, l.constants.items[record.name].bytes, p[1].typ)) break @as(u32, @intCast(i));
            } else return error.InvalidBytecode;
            const field_index = l.fieldIndex(type_index, field_name) orelse return error.InvalidBytecode;
            _ = try l.emit(.record_field, 0, r, x, type_index, field_index);
            return r;
        }
        const binary = [_][]const u8{ "+", "-", "*", "/", "%", "=", "<", ">", "<=", ">=" };
        for (binary, 0..) |symbol, i| if (std.mem.eql(u8, op, symbol)) {
            const r = try Lower.temp(f);
            const x = try l.scoped(f, p[1]);
            const y = try l.scoped(f, p[2]);
            _ = try l.emit(if (i < 5) @as(Op, @fromBackingInt(@intCast(131 + i))) else .compare, @backingInt(typeCode(p[1].typ)), r, x, y, @intCast(i));
            return r;
        };
        return l.applyLower(f, n);
    }

    fn findFunction(l: *Lower, name: Text) ?usize {
        for (l.functions.items, 0..) |fun, i| if (fun.name < l.constants.items.len and std.mem.eql(u8, l.constants.items[fun.name].bytes, name)) return i;
        return null;
    }

    fn function(l: *Lower, n: Node, index: usize) anyerror!void {
        if (n.children.len < 4) return error.InvalidBytecode;
        var f: Fn = .{ .index = index, .result_type = try l.constant(.type_name, typeText(n.children[3])) };
        for (n.children[2].children) |param| {
            if (param.children.len != 2) return error.InvalidBytecode;
            _ = try Lower.local(&f, l, param.children[0].atom orelse return error.InvalidBytecode);
            f.params += 1;
        }
        const start = l.code.items.len;
        const body_start: usize = 4 + @as(usize, @intFromBool(n.children.len > 4 and isHead(n.children[4], "effects")));
        var last: ?u16 = null;
        for (n.children[body_start..]) |item| last = try l.expr(&f, item);
        const result = if (last) |r| r else try l.unitValue(&f);
        _ = try l.emit(.return_reg, 0, 0, result, 0, 0);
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
        if (ins.op < 128 or ins.op == 156 or ins.op > @backingInt(Op.call_indirect)) return error.InvalidBytecode;
    }
    diag.* = "";
    return .{ .constants = constants, .types = types, .fields = fields, .functions = functions, .code = code };
}
