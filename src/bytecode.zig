const std = @import("std");
const sexpr = @import("sexpr.zig");
const compiler = @import("compiler.zig");
const data_types = @import("data_types.zig");

const Node = sexpr.Node;
const Text = []const u8;
const Allocator = std.mem.Allocator;

pub const magic = "RUYI";
pub const version: u16 = 3;
pub const language_major: u8 = 0;
pub const language_minor: u8 = 6;
pub const target_host: u8 = 0;
pub const pointer_width: u8 = @sizeOf(usize);
pub const header_size: usize = 42;
pub const instruction_size: usize = 16;
pub const function_size: usize = 24;
pub const max_code = 1_000_000;
pub const max_constants = 1_000_000;

/// RUYI v3 uses fixed numeric values. Values below 128 are reserved for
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
    write_out = 161,
    write_err = 162,
    host_args = 163,
    host_env = 164,
    stdin_cap = 165,
    clock_mono_ns = 166,
    clock_wall_ns = 167,
    random_u64 = 168,
    fs_read_text = 169,
    fs_read_bytes = 170,
    fs_write = 171,
    fs_append = 172,
    fs_remove = 173,
    fs_rename = 174,
    fs_list = 175,
    fs_cwd = 176,
    fs_exists = 177,
    proc_run = 178,
    proc_run_with = 179,
    net_connect = 180,
    net_dns = 181,
    net_read = 182,
    net_write = 183,
    net_close = 184,
    net_listen = 185,
    net_accept = 186,
    vec_new = 187,
    vec_of = 188,
    vec_push = 189,
    vec_set = 190,
    vec_pop = 191,
    vec_clear = 192,
    format = 193,
    join = 194,
    to_string = 195,
    sb_new = 196,
    sb_append = 197,
    sb_append_byte = 198,
    sb_build = 199,
    sb_len = 200,
    json_parse = 201,
    json_serialize = 202,
    json_type = 203,
    json_get = 204,
    json_index = 205,
    json_len = 206,
    json_as_string = 207,
    json_as_int = 208,
    json_as_float = 209,
    json_as_bool = 210,
    json_null = 211,
    json_of_string = 212,
    json_of_int = 213,
    json_of_float = 214,
    json_of_bool = 215,
    json_array = 216,
    json_object = 217,
    json_validate = 218,
    enum_new = 219,
    enum_tag = 220,
    enum_value = 221,
    tool_call = 222,
    tool_list = 223,
    fs_mkdir = 224,
    fs_stat = 225,
    bit_and = 226,
    bit_or = 227,
    bit_xor = 228,
    shl = 229,
    shr = 230,
    proc_spawn = 231,
    proc_read_out = 232,
    proc_read_err = 233,
    proc_write_in = 234,
    proc_wait = 235,
    proc_kill = 236,
    proc_close = 237,
};

pub const ConstantKind = enum(u8) { atom = 1, string = 2, symbol = 3, type_name = 4 };
/// 工具清单以符号常量存放，旧版加载器忽略未知符号，字节码头保持不变。
pub const manifest_prefix = "__ruyi_tools:";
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
    /// 与 functions 一一对应；顺序相同，每项是函数的 Effect 掩码。
    effects: []const u16,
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
    if (std.mem.eql(u8, t, "Error")) return .error_code;
    if (std.mem.eql(u8, t, "IoReadCap")) return .capability;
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
/// 从已通过编译器检查的函数节点取出 Effect 掩码。
fn functionEffectMask(n: Node) !u16 {
    if (n.children.len <= 4 or !isHead(n.children[4], "effects")) return 0;
    var out = data_types.Effects.empty;
    for (n.children[4].children[1..]) |effect| {
        const name = effect.atom orelse return error.InvalidBytecode;
        const one = data_types.Effects.fromName(name) orelse return error.InvalidBytecode;
        out = out.merge(one);
    }
    return out.mask();
}
fn isEnumType(t: Text) bool {
    return std.mem.startsWith(u8, t, "REnum");
}

const Lower = struct {
    a: Allocator,
    manifest: Text = "",
    constants: std.ArrayList(Constant) = .empty,
    types: std.ArrayList(RecordType) = .empty,
    fields: std.ArrayList(TypeField) = .empty,
    code: std.ArrayList(Instruction) = .empty,
    functions: std.ArrayList(Function) = .empty,
    effects: std.ArrayList(u16) = .empty,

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
        const rows = try l.orderedRows(n);
        const start: u32 = @intCast(l.fields.items.len);
        for (rows) |row| {
            if (row.children.len < 3) return error.InvalidBytecode;
            try l.fields.append(l.a, .{ .name = try l.constant(.symbol, row.children[0].atom orelse return error.InvalidBytecode), .type_name = try l.constant(.type_name, row.children[1].atom orelse row.children[1].typ) });
        }
        try l.types.append(l.a, .{ .name = name, .field_start = start, .field_count = @intCast(rows.len), .flags = 0 });
        return @intCast(l.types.items.len - 1);
    }

    fn lessFieldRow(_: void, left: Node, right: Node) bool {
        const a = left.children[0].atom orelse "";
        const b = right.children[0].atom orelse "";
        return std.mem.lessThan(u8, a, b);
    }

    /// 记录字段按名称排序，使同一声明类型的运行期布局与编译器一致。
    fn orderedRows(l: *Lower, n: Node) ![]Node {
        if (n.children.len != 2) return error.InvalidBytecode;
        const rows = try l.a.dupe(Node, n.children[1].children);
        std.mem.sort(Node, rows, {}, lessFieldRow);
        return rows;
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
        return Lower.temps(f, 1);
    }

    fn temps(f: *Fn, count: u16) anyerror!u16 {
        const r = f.registers;
        if (count > std.math.maxInt(u16) - r) return error.InvalidBytecode;
        f.registers += count;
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
        const value = try l.scoped(f, p[1]);
        return switch (p[0].opcode) {
            1 => l.boolMatchLower(f, n, value),
            2 => l.enumMatchLower(f, n, value),
            else => l.resultMatchLower(f, n, value),
        };
    }

    fn boolMatchLower(l: *Lower, f: *Fn, n: Node, value: u16) anyerror!u16 {
        const p = n.children;
        var yes: ?Node = null;
        var no: ?Node = null;
        for (p[2..]) |arm| {
            if (arm.children.len != 2) return error.InvalidBytecode;
            if (std.mem.eql(u8, arm.children[0].atom orelse "", "true")) yes = arm else no = arm;
        }
        const yes_arm = yes orelse return error.InvalidBytecode;
        const no_arm = no orelse return error.InvalidBytecode;
        const out = try Lower.temp(f);
        const jump = try l.emit(.jump_if, 0, 0, value, 0, 0);
        const held = try l.scoped(f, yes_arm.children[1]);
        _ = try l.emit(.move, 0, out, held, 0, 0);
        const end = try l.emit(.jump, 0, 0, 0, 0, 0);
        l.patch(jump, l.code.items.len);
        const rejected = try l.scoped(f, no_arm.children[1]);
        _ = try l.emit(.move, 0, out, rejected, 0, 0);
        l.patch(end, l.code.items.len);
        return out;
    }

    fn enumMatchLower(l: *Lower, f: *Fn, n: Node, value: u16) anyerror!u16 {
        const out = try Lower.temp(f);
        const tag = try Lower.temp(f);
        _ = try l.emit(.enum_tag, 0, tag, value, 0, 0);
        var ends: std.ArrayList(usize) = .empty;
        defer ends.deinit(l.a);
        for (n.children[2..]) |arm| {
            if (arm.children.len < 2) return error.InvalidBytecode;
            const lit = try Lower.temp(f);
            const number = try std.fmt.allocPrint(l.a, "{d}", .{arm.field_index});
            const idx = try l.constant(.atom, number);
            _ = try l.emit(.load_const, 0, lit, idx, 0, 0);
            const equal = try Lower.temp(f);
            _ = try l.emit(.compare, 0, equal, tag, lit, 5);
            const next = try l.emit(.jump_if, 0, 0, equal, 0, 0);
            const count = f.locals.items.len;
            if (arm.children.len == 3) {
                const slot = try Lower.local(f, l, arm.children[1].atom orelse return error.InvalidBytecode);
                const payload = try Lower.temp(f);
                _ = try l.emit(.enum_value, 0, payload, value, 0, 0);
                _ = try l.emit(.store_local, 0, 0, slot, payload, 0);
            }
            const body = arm.children[arm.children.len - 1];
            const held = try l.expr(f, body);
            _ = try l.emit(.move, 0, out, held, 0, 0);
            f.locals.shrinkRetainingCapacity(count);
            try ends.append(l.a, try l.emit(.jump, 0, 0, 0, 0, 0));
            l.patch(next, l.code.items.len);
        }
        for (ends.items) |jump| l.patch(jump, l.code.items.len);
        return out;
    }

    fn enumConstructLower(l: *Lower, f: *Fn, n: Node) anyerror!u16 {
        const head_node = n.children[0];
        const tag: u32 = head_node.field_index;
        const out = try Lower.temp(f);
        if (n.children.len == 1) {
            _ = try l.emit(.enum_new, 0, out, tag, 0, 0);
        } else if (n.children.len == 2) {
            const payload = try l.scoped(f, n.children[1]);
            _ = try l.emit(.enum_new, 1, out, tag, payload, 0);
        } else return error.InvalidBytecode;
        return out;
    }

    fn resultMatchLower(l: *Lower, f: *Fn, n: Node, value: u16) anyerror!u16 {
        const p = n.children;
        if (p.len != 4) return error.InvalidBytecode;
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
            } else if ((s.len > 1 and s[0] == '.') or
                (std.mem.indexOfScalar(u8, s, '.') != null and !std.ascii.isDigit(s[0]) and s[0] != '-'))
            {
                const full = try Lower.tagName(l.a, n.typ, s);
                const idx = try l.constant(.symbol, full);
                _ = try l.emit(.make_error, 0, r, idx, 0, 0);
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
        if (std.mem.eql(u8, op, "ok") or std.mem.eql(u8, op, "err")) {
            const r = try Lower.temp(f);
            const value = try l.scoped(f, p[1]);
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
            const is_record = std.mem.eql(u8, op, "record_of");
            if (is_record) _ = try l.recordType(n);
            const r = try Lower.temp(f);
            const rows = if (is_record) p[1].children else p[2..];
            const count: u16 = @intCast(rows.len);
            if (!is_record) {
                const base = try Lower.temps(f, count);
                for (rows, 0..) |row, i| {
                    const ar = try l.scoped(f, row);
                    _ = try l.emit(.move, 0, base + @as(u16, @intCast(i)), ar, 0, 0);
                }
                _ = try l.emit(.make_array, 0, r, base, count, 0);
                return r;
            }
            // 记录字段按名称排序存放，但初始化式仍按书写顺序求值。
            const dest = try Lower.temps(f, count);
            const vals = try Lower.temps(f, count);
            for (rows, 0..) |row, i| {
                if (row.children.len < 3) return error.InvalidBytecode;
                const ar = try l.scoped(f, row.children[2]);
                _ = try l.emit(.move, 0, vals + @as(u16, @intCast(i)), ar, 0, 0);
            }
            const ordered = try l.orderedRows(n);
            for (ordered, 0..) |row, j| {
                const name = row.children[0].atom orelse return error.InvalidBytecode;
                const source_index = for (rows, 0..) |candidate, i| {
                    if (std.mem.eql(u8, candidate.children[0].atom orelse "", name)) break @as(u16, @intCast(i));
                } else return error.InvalidBytecode;
                _ = try l.emit(.move, 0, dest + @as(u16, @intCast(j)), vals + source_index, 0, 0);
            }
            _ = try l.emit(.make_record, 0, r, dest, count, 0);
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
        if (std.mem.eql(u8, op, "write_out") or std.mem.eql(u8, op, "write_err")) {
            const r = try Lower.temp(f);
            const x = try l.scoped(f, p[1]);
            _ = try l.emit(if (std.mem.eql(u8, op, "write_out")) .write_out else .write_err, 0, r, x, 0, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "fs_read_text") or std.mem.eql(u8, op, "fs_read_bytes") or std.mem.eql(u8, op, "fs_remove") or std.mem.eql(u8, op, "fs_list") or std.mem.eql(u8, op, "fs_exists")) {
            const tag: Op = if (std.mem.eql(u8, op, "fs_read_text")) .fs_read_text else if (std.mem.eql(u8, op, "fs_read_bytes")) .fs_read_bytes else if (std.mem.eql(u8, op, "fs_remove")) .fs_remove else if (std.mem.eql(u8, op, "fs_list")) .fs_list else .fs_exists;
            const r = try Lower.temp(f);
            const x = try l.scoped(f, p[1]);
            _ = try l.emit(tag, 0, r, x, 0, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "fs_write") or std.mem.eql(u8, op, "fs_append") or std.mem.eql(u8, op, "fs_rename")) {
            const tag: Op = if (std.mem.eql(u8, op, "fs_write")) .fs_write else if (std.mem.eql(u8, op, "fs_append")) .fs_append else .fs_rename;
            const r = try Lower.temp(f);
            const x = try l.scoped(f, p[1]);
            const y = try l.scoped(f, p[2]);
            _ = try l.emit(tag, 0, r, x, y, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "fs_cwd")) {
            const r = try Lower.temp(f);
            _ = try l.emit(.fs_cwd, 0, r, 0, 0, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "fs_mkdir") or std.mem.eql(u8, op, "fs_stat")) {
            const tag: Op = if (std.mem.eql(u8, op, "fs_mkdir")) .fs_mkdir else .fs_stat;
            const r = try Lower.temp(f);
            const x = try l.scoped(f, p[1]);
            _ = try l.emit(tag, 0, r, x, 0, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "proc_run") or std.mem.eql(u8, op, "proc_run_with")) {
            const tag: Op = if (std.mem.eql(u8, op, "proc_run")) .proc_run else .proc_run_with;
            const r = try Lower.temp(f);
            const program = try l.scoped(f, p[1]);
            const args = try l.scoped(f, p[2]);
            const options = if (p.len == 4) try l.scoped(f, p[3]) else 0;
            _ = try l.emit(tag, 0, r, program, args, options);
            return r;
        }
        if (std.mem.eql(u8, op, "proc_spawn")) {
            const r = try Lower.temp(f);
            const program = try l.scoped(f, p[1]);
            const args = try l.scoped(f, p[2]);
            const options = try l.scoped(f, p[3]);
            _ = try l.emit(.proc_spawn, 0, r, program, args, options);
            return r;
        }
        if (std.mem.eql(u8, op, "proc_read_out") or std.mem.eql(u8, op, "proc_read_err")) {
            const tag: Op = if (std.mem.eql(u8, op, "proc_read_out")) .proc_read_out else .proc_read_err;
            const r = try Lower.temp(f);
            const handle = try l.scoped(f, p[1]);
            const count = try l.scoped(f, p[2]);
            _ = try l.emit(tag, 0, r, handle, count, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "proc_write_in")) {
            const r = try Lower.temp(f);
            const handle = try l.scoped(f, p[1]);
            const data = try l.scoped(f, p[2]);
            _ = try l.emit(.proc_write_in, 0, r, handle, data, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "proc_wait") or std.mem.eql(u8, op, "proc_kill") or std.mem.eql(u8, op, "proc_close")) {
            const tag: Op = if (std.mem.eql(u8, op, "proc_wait")) .proc_wait else if (std.mem.eql(u8, op, "proc_kill")) .proc_kill else .proc_close;
            const r = try Lower.temp(f);
            const handle = try l.scoped(f, p[1]);
            _ = try l.emit(tag, 0, r, handle, 0, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "net_connect") or std.mem.eql(u8, op, "net_listen")) {
            const tag: Op = if (std.mem.eql(u8, op, "net_connect")) .net_connect else .net_listen;
            const r = try Lower.temp(f);
            const host = try l.scoped(f, p[1]);
            const port = try l.scoped(f, p[2]);
            _ = try l.emit(tag, 0, r, host, port, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "net_read")) {
            const r = try Lower.temp(f);
            const conn = try l.scoped(f, p[1]);
            const count = try l.scoped(f, p[2]);
            _ = try l.emit(.net_read, 0, r, conn, count, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "net_write")) {
            const r = try Lower.temp(f);
            const conn = try l.scoped(f, p[1]);
            const data = try l.scoped(f, p[2]);
            _ = try l.emit(.net_write, 0, r, conn, data, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "net_close")) {
            const r = try Lower.temp(f);
            const conn = try l.scoped(f, p[1]);
            _ = try l.emit(.net_close, 0, r, conn, 0, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "net_accept")) {
            const r = try Lower.temp(f);
            const listener = try l.scoped(f, p[1]);
            _ = try l.emit(.net_accept, 0, r, listener, 0, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "net_dns")) {
            const r = try Lower.temp(f);
            const host = try l.scoped(f, p[1]);
            _ = try l.emit(.net_dns, 0, r, host, 0, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "vec_new")) {
            const r = try Lower.temp(f);
            _ = try l.emit(.vec_new, 0, r, 0, 0, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "vec_of")) {
            const r = try Lower.temp(f);
            const count: u16 = @intCast(p.len - 2);
            const base = try Lower.temps(f, count);
            for (p[2..], 0..) |item, i| {
                const value = try l.scoped(f, item);
                _ = try l.emit(.move, 0, base + @as(u16, @intCast(i)), value, 0, 0);
            }
            _ = try l.emit(.vec_of, 0, r, base, count, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "vec_push") or std.mem.eql(u8, op, "vec_clear")) {
            const r = try Lower.temp(f);
            const seq = try l.scoped(f, p[1]);
            if (std.mem.eql(u8, op, "vec_push")) {
                const value = try l.scoped(f, p[2]);
                _ = try l.emit(.vec_push, 0, r, seq, value, 0);
            } else {
                _ = try l.emit(.vec_clear, 0, r, seq, 0, 0);
            }
            return r;
        }
        if (std.mem.eql(u8, op, "vec_set")) {
            const r = try Lower.temp(f);
            const seq = try l.scoped(f, p[1]);
            const index = try l.scoped(f, p[2]);
            const value = try l.scoped(f, p[3]);
            _ = try l.emit(.vec_set, 0, r, seq, index, value);
            return r;
        }
        if (std.mem.eql(u8, op, "vec_pop")) {
            const r = try Lower.temp(f);
            const seq = try l.scoped(f, p[1]);
            _ = try l.emit(.vec_pop, 0, r, seq, 0, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "sb_new")) {
            const r = try Lower.temp(f);
            _ = try l.emit(.sb_new, 0, r, 0, 0, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "sb_append") or std.mem.eql(u8, op, "sb_append_byte")) {
            const r = try Lower.temp(f);
            const builder = try l.scoped(f, p[1]);
            const value = try l.scoped(f, p[2]);
            _ = try l.emit(if (std.mem.eql(u8, op, "sb_append")) .sb_append else .sb_append_byte, 0, r, builder, value, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "sb_build") or std.mem.eql(u8, op, "sb_len")) {
            const r = try Lower.temp(f);
            const builder = try l.scoped(f, p[1]);
            _ = try l.emit(if (std.mem.eql(u8, op, "sb_build")) .sb_build else .sb_len, 0, r, builder, 0, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "format")) {
            const r = try Lower.temp(f);
            const template = try l.scoped(f, p[1]);
            const count: u16 = @intCast(p.len - 2);
            const base = try Lower.temps(f, count);
            for (p[2..], 0..) |item, i| {
                const value = try l.scoped(f, item);
                _ = try l.emit(.move, 0, base + @as(u16, @intCast(i)), value, 0, 0);
            }
            _ = try l.emit(.format, 0, r, template, base, count);
            return r;
        }
        if (std.mem.eql(u8, op, "text_join")) {
            const r = try Lower.temp(f);
            const separator = try l.scoped(f, p[1]);
            const items = try l.scoped(f, p[2]);
            _ = try l.emit(.join, 0, r, separator, items, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "to_string")) {
            const r = try Lower.temp(f);
            const value = try l.scoped(f, p[1]);
            _ = try l.emit(.to_string, 0, r, value, 0, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "json_parse") or std.mem.eql(u8, op, "json_serialize") or std.mem.eql(u8, op, "json_type") or std.mem.eql(u8, op, "json_len") or
            std.mem.eql(u8, op, "json_as_string") or std.mem.eql(u8, op, "json_as_int") or std.mem.eql(u8, op, "json_as_float") or std.mem.eql(u8, op, "json_as_bool") or
            std.mem.eql(u8, op, "json_of_string") or std.mem.eql(u8, op, "json_of_int") or std.mem.eql(u8, op, "json_of_float") or std.mem.eql(u8, op, "json_of_bool"))
        {
            const tag: Op = if (std.mem.eql(u8, op, "json_parse")) .json_parse else if (std.mem.eql(u8, op, "json_serialize")) .json_serialize else if (std.mem.eql(u8, op, "json_type")) .json_type else if (std.mem.eql(u8, op, "json_len")) .json_len else if (std.mem.eql(u8, op, "json_as_string")) .json_as_string else if (std.mem.eql(u8, op, "json_as_int")) .json_as_int else if (std.mem.eql(u8, op, "json_as_float")) .json_as_float else if (std.mem.eql(u8, op, "json_as_bool")) .json_as_bool else if (std.mem.eql(u8, op, "json_of_string")) .json_of_string else if (std.mem.eql(u8, op, "json_of_int")) .json_of_int else if (std.mem.eql(u8, op, "json_of_float")) .json_of_float else .json_of_bool;
            const r = try Lower.temp(f);
            const value = try l.scoped(f, p[1]);
            _ = try l.emit(tag, 0, r, value, 0, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "json_get") or std.mem.eql(u8, op, "json_index") or std.mem.eql(u8, op, "json_validate")) {
            const r = try Lower.temp(f);
            const first = try l.scoped(f, p[1]);
            const second = try l.scoped(f, p[2]);
            _ = try l.emit(if (std.mem.eql(u8, op, "json_get")) .json_get else if (std.mem.eql(u8, op, "json_index")) .json_index else .json_validate, 0, r, first, second, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "json_null")) {
            const r = try Lower.temp(f);
            _ = try l.emit(.json_null, 0, r, 0, 0, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "json_array")) {
            const r = try Lower.temp(f);
            const count: u16 = @intCast(p.len - 1);
            const base = try Lower.temps(f, count);
            for (p[1..], 0..) |item, i| {
                const value = try l.scoped(f, item);
                _ = try l.emit(.move, 0, base + @as(u16, @intCast(i)), value, 0, 0);
            }
            _ = try l.emit(.json_array, 0, r, base, count, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "json_object")) {
            const r = try Lower.temp(f);
            const pairs: u16 = @intCast((p.len - 1) / 2);
            const base = try Lower.temps(f, pairs * 2);
            for (p[1..], 0..) |item, i| {
                const value = try l.scoped(f, item);
                _ = try l.emit(.move, 0, base + @as(u16, @intCast(i)), value, 0, 0);
            }
            _ = try l.emit(.json_object, 0, r, base, pairs, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "clock_mono_ns") or std.mem.eql(u8, op, "clock_wall_ns") or std.mem.eql(u8, op, "random_u64")) {
            const tag: Op = if (std.mem.eql(u8, op, "clock_mono_ns")) .clock_mono_ns else if (std.mem.eql(u8, op, "clock_wall_ns")) .clock_wall_ns else .random_u64;
            const r = try Lower.temp(f);
            _ = try l.emit(tag, 0, r, 0, 0, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "stdin_cap")) {
            const r = try Lower.temp(f);
            _ = try l.emit(.stdin_cap, 0, r, 0, 0, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "host_args")) {
            const r = try Lower.temp(f);
            _ = try l.emit(.host_args, 0, r, 0, 0, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "host_env")) {
            const r = try Lower.temp(f);
            const x = try l.scoped(f, p[1]);
            _ = try l.emit(.host_env, 0, r, x, 0, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "tool_call") and p.len == 3) {
            const r = try Lower.temp(f);
            const name = try l.scoped(f, p[1]);
            const args = try l.scoped(f, p[2]);
            _ = try l.emit(.tool_call, 0, r, name, args, 0);
            return r;
        }
        if (std.mem.eql(u8, op, "tool_list") and p.len == 1) {
            const r = try Lower.temp(f);
            _ = try l.emit(.tool_list, 0, r, 0, 0, 0);
            return r;
        }
        if ((std.mem.eql(u8, op, "field") or std.mem.eql(u8, op, ".")) and p.len == 3) {
            const r = try Lower.temp(f);
            const x = try l.scoped(f, p[1]);
            // 记录字段已按名称排序，类型检查阶段写入了字段序号。
            _ = try l.emit(.record_field, 0, r, x, 0, p[2].field_index);
            return r;
        }
        // 枚举构造 (Type.Variant) 和 (Type.Variant payload) 由类型检查标记。
        if (p[0].opcode == 1) return l.enumConstructLower(f, n);
        if (std.mem.eql(u8, op, "=") and p.len == 3 and isEnumType(p[1].typ)) {
            const r = try Lower.temp(f);
            const x = try l.scoped(f, p[1]);
            const y = try l.scoped(f, p[2]);
            const xt = try Lower.temp(f);
            const yt = try Lower.temp(f);
            _ = try l.emit(.enum_tag, 0, xt, x, 0, 0);
            _ = try l.emit(.enum_tag, 0, yt, y, 0, 0);
            _ = try l.emit(.compare, 0, r, xt, yt, 5);
            return r;
        }
        if (std.mem.eql(u8, op, "not") and p.len == 2) {
            const r = try Lower.temp(f);
            const x = try l.scoped(f, p[1]);
            const idx = try l.constant(.atom, "false");
            const flipped = try Lower.temp(f);
            _ = try l.emit(.load_const, @backingInt(TypeCode.boolean), flipped, idx, 0, 0);
            _ = try l.emit(.compare, @backingInt(TypeCode.boolean), r, x, flipped, 5);
            return r;
        }
        // and/or 短路求值：右操作数只在需要时执行。
        if (std.mem.eql(u8, op, "and") and p.len == 3) {
            const r = try Lower.temp(f);
            const left = try l.scoped(f, p[1]);
            const skip = try l.emit(.jump_if, 0, 0, left, 0, 0);
            const right = try l.scoped(f, p[2]);
            _ = try l.emit(.move, 0, r, right, 0, 0);
            const end = try l.emit(.jump, 0, 0, 0, 0, 0);
            l.patch(skip, l.code.items.len);
            const idx = try l.constant(.atom, "false");
            _ = try l.emit(.load_const, @backingInt(TypeCode.boolean), r, idx, 0, 0);
            l.patch(end, l.code.items.len);
            return r;
        }
        if (std.mem.eql(u8, op, "or") and p.len == 3) {
            const r = try Lower.temp(f);
            const left = try l.scoped(f, p[1]);
            // jump_if 在条件为 false 时跳转，因此先取反：left 为 true 时直接走 true 分支。
            const inverse = try Lower.temp(f);
            const false_idx = try l.constant(.atom, "false");
            const false_reg = try Lower.temp(f);
            _ = try l.emit(.load_const, @backingInt(TypeCode.boolean), false_reg, false_idx, 0, 0);
            _ = try l.emit(.compare, @backingInt(TypeCode.boolean), inverse, left, false_reg, 5);
            const skip = try l.emit(.jump_if, 0, 0, inverse, 0, 0);
            const right = try l.scoped(f, p[2]);
            _ = try l.emit(.move, 0, r, right, 0, 0);
            const end = try l.emit(.jump, 0, 0, 0, 0, 0);
            l.patch(skip, l.code.items.len);
            const true_idx = try l.constant(.atom, "true");
            _ = try l.emit(.load_const, @backingInt(TypeCode.boolean), r, true_idx, 0, 0);
            l.patch(end, l.code.items.len);
            return r;
        }
        const binary = [_][]const u8{ "+", "-", "*", "/", "%", "=", "<", ">", "<=", ">=", "&", "|", "^", "<<", ">>" };
        for (binary, 0..) |symbol, i| if (std.mem.eql(u8, op, symbol)) {
            const r = try Lower.temp(f);
            const x = try l.scoped(f, p[1]);
            const y = try l.scoped(f, p[2]);
            const tag: Op = switch (i) {
                0...4 => @fromBackingInt(@intCast(131 + i)),
                5...9 => .compare,
                10 => .bit_and,
                11 => .bit_or,
                12 => .bit_xor,
                13 => .shl,
                else => .shr,
            };
            _ = try l.emit(tag, @backingInt(typeCode(p[1].typ)), r, x, y, @intCast(i));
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
        const effects = try functionEffectMask(n);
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
        // 入口函数可以接收宿主参数；只有唯一参数声明为字符串切片时才置位。
        const accepts_args: u16 = if (n.children[2].children.len == 1 and n.children[2].children[0].children.len == 2 and
            std.mem.eql(u8, typeText(n.children[2].children[0].children[1]), "[]const RString")) 1 else 0;
        l.functions.items[index] = .{ .name = name, .result_type = f.result_type, .code_start = @intCast(start), .code_len = @intCast(l.code.items.len - start), .registers = f.registers, .params = f.params, .flags = accepts_args };
        l.effects.items[index] = effects;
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
    var manifest_text: Text = "";
    try compiler.validateForCompile(a, root, diag, &manifest_text);
    var l: Lower = .{ .a = a, .manifest = manifest_text };
    if (!isHead(root, "module") or root.children.len < 2) return error.InvalidBytecode;
    for (root.children[2..]) |fun| {
        if (isHead(fun, "fn")) {
            const name = fun.children[1].atom orelse return error.InvalidBytecode;
            const name_index = try l.constant(.symbol, name);
            try l.functions.append(a, .{ .name = name_index, .result_type = 0, .code_start = 0, .code_len = 0, .registers = 0, .params = 0, .flags = 0 });
            try l.effects.append(a, 0);
        }
    }
    var function_index: usize = 0;
    for (root.children[2..]) |fun| {
        if (isHead(fun, "fn")) {
            try l.function(fun, function_index);
            function_index += 1;
        }
    }
    if (l.manifest.len > 0) {
        const encoded = try std.fmt.allocPrint(a, "{s}{s}", .{ manifest_prefix, l.manifest });
        _ = try l.constant(.symbol, encoded);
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
    // Effect 表紧跟在函数表之后，条数由函数表决定。
    for (l.effects.items) |effects| try appendInt(&out, a, u16, effects);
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

fn verifyRegister(f: Function, reg: u32) !void {
    if (reg >= f.registers) return error.InvalidBytecode;
}

fn verifyRange(f: Function, start: u32, count: u64) !void {
    if (@as(u64, start) + count > f.registers) return error.InvalidBytecode;
}

/// 跳转目标必须落在当前函数内，并且不能让 VM 用目标减一造成下溢。
fn verifyJump(f: Function, target: u32) !void {
    if (target == 0) return error.InvalidBytecode;
    const end = @as(u64, f.code_start) + f.code_len;
    if (target < f.code_start or @as(u64, target) > end) return error.InvalidBytecode;
}

/// 指令直接需要的 Effect。调用链上的 Effect 由函数掩码表达，这里只看 opcode 本身。
fn opEffect(op: Op) u16 {
    const file_read = (data_types.Effects{ .file_read = true }).mask();
    const io_read = (data_types.Effects{ .io_read = true }).mask();
    const io_write = (data_types.Effects{ .io_write = true }).mask();
    const env_read = (data_types.Effects{ .env_read = true }).mask();
    const clock_read = (data_types.Effects{ .clock_read = true }).mask();
    const random_read = (data_types.Effects{ .random_read = true }).mask();
    const file_write = (data_types.Effects{ .file_write = true }).mask();
    const process_exec = (data_types.Effects{ .process_exec = true }).mask();
    const net_connect = (data_types.Effects{ .net_connect = true }).mask();
    const net_listen = (data_types.Effects{ .net_listen = true }).mask();
    const tool_call = (data_types.Effects{ .tool_call = true }).mask();
    return switch (op) {
        .read_byte, .stdin_cap => io_read,
        .write_out, .write_err => io_write,
        .host_args, .host_env => env_read,
        .clock_mono_ns, .clock_wall_ns => clock_read,
        .random_u64 => random_read,
        .fs_read_text, .fs_read_bytes, .fs_list, .fs_cwd, .fs_exists, .fs_stat => file_read,
        .fs_write, .fs_append, .fs_remove, .fs_rename, .fs_mkdir => file_write,
        .proc_run, .proc_run_with, .proc_spawn, .proc_read_out, .proc_read_err, .proc_write_in, .proc_wait, .proc_kill, .proc_close => process_exec,
        .net_connect, .net_dns, .net_read, .net_write, .net_close => net_connect,
        .net_listen, .net_accept => net_listen,
        .tool_call, .tool_list => tool_call,
        else => 0,
    };
}

fn verifyInstruction(p: Program, f: Function, effects: u16, ins: Instruction) !void {
    const op: Op = @fromBackingInt(@intCast(ins.op));
    if ((opEffect(op) & ~effects) != 0) return error.InvalidBytecode;
    const writes_dst = switch (op) {
        .jump, .jump_if, .store_local, .return_reg, .halt => false,
        else => true,
    };
    if (writes_dst) try verifyRegister(f, ins.dst);
    switch (op) {
        .load_const => if (@as(usize, ins.a) >= p.constants.len) return error.InvalidBytecode,
        .load_local, .move => try verifyRegister(f, ins.a),
        .store_local => {
            try verifyRegister(f, ins.a);
            try verifyRegister(f, ins.b);
        },
        .add, .sub, .mul, .div, .rem, .bit_and, .bit_or, .bit_xor, .shl, .shr => {
            try verifyRegister(f, ins.a);
            try verifyRegister(f, ins.b);
        },
        .compare => {
            try verifyRegister(f, ins.a);
            try verifyRegister(f, ins.b);
            if (ins.c > 9) return error.InvalidBytecode;
        },
        .jump => try verifyJump(f, ins.c),
        .jump_if => {
            try verifyRegister(f, ins.a);
            try verifyJump(f, ins.c);
        },
        .invoke => {
            try verifyRange(f, ins.b, ins.c);
            if (@as(usize, ins.a) >= p.functions.len) return error.InvalidBytecode;
            if ((p.effects[ins.a] & ~effects) != 0) return error.InvalidBytecode;
        },
        .return_reg => try verifyRegister(f, ins.a),
        .result_ok, .result_err, .result_try, .result_match, .result_value => try verifyRegister(f, ins.a),
        .make_array, .make_record => try verifyRange(f, ins.a, ins.b),
        .make_string => {
            if (@as(usize, ins.a) >= p.constants.len or p.constants[ins.a].kind != .string) return error.InvalidBytecode;
        },
        .read_byte => try verifyRegister(f, ins.a),
        .make_bytes => try verifyRegister(f, ins.a),
        .make_error => {
            if (@as(usize, ins.a) >= p.constants.len or p.constants[ins.a].kind != .symbol) return error.InvalidBytecode;
        },
        .convert => {
            try verifyRegister(f, ins.a);
            if (@as(usize, ins.b) >= p.constants.len or p.constants[ins.b].kind != .type_name) return error.InvalidBytecode;
        },
        .array_at => {
            try verifyRegister(f, ins.a);
            try verifyRegister(f, ins.b);
        },
        .array_len => try verifyRegister(f, ins.a),
        .record_field => try verifyRegister(f, ins.a),
        .halt => {},
        .load_function => if (@as(usize, ins.a) >= p.functions.len) return error.InvalidBytecode,
        .call_indirect => {
            try verifyRegister(f, ins.a);
            try verifyRange(f, ins.b, ins.c);
        },
        .write_out, .write_err => try verifyRegister(f, ins.a),
        .host_args => {},
        .host_env => try verifyRegister(f, ins.a),
        .stdin_cap => {},
        .clock_mono_ns, .clock_wall_ns, .random_u64 => {},
        .fs_read_text, .fs_read_bytes, .fs_remove, .fs_exists, .fs_list, .fs_stat, .fs_mkdir => try verifyRegister(f, ins.a),
        .fs_write, .fs_append, .fs_rename => {
            try verifyRegister(f, ins.a);
            try verifyRegister(f, ins.b);
        },
        .fs_cwd => {},
        .proc_run => {
            try verifyRegister(f, ins.a);
            try verifyRegister(f, ins.b);
        },
        .proc_run_with => {
            try verifyRegister(f, ins.a);
            try verifyRegister(f, ins.b);
            try verifyRegister(f, ins.c);
        },
        .proc_spawn => {
            try verifyRegister(f, ins.a);
            try verifyRegister(f, ins.b);
            try verifyRegister(f, ins.c);
        },
        .proc_read_out, .proc_read_err, .proc_write_in => {
            try verifyRegister(f, ins.a);
            try verifyRegister(f, ins.b);
        },
        .proc_wait, .proc_kill, .proc_close => try verifyRegister(f, ins.a),
        .net_connect, .net_read, .net_write, .net_listen => {
            try verifyRegister(f, ins.a);
            try verifyRegister(f, ins.b);
        },
        .net_dns, .net_close, .net_accept => try verifyRegister(f, ins.a),
        .vec_new => {},
        .vec_of => try verifyRange(f, ins.a, ins.b),
        .vec_push => {
            try verifyRegister(f, ins.a);
            try verifyRegister(f, ins.b);
        },
        .vec_set => {
            try verifyRegister(f, ins.a);
            try verifyRegister(f, ins.b);
            try verifyRegister(f, ins.c);
        },
        .vec_pop, .vec_clear => try verifyRegister(f, ins.a),
        .format => {
            try verifyRegister(f, ins.a);
            try verifyRange(f, ins.b, ins.c);
        },
        .join => {
            try verifyRegister(f, ins.a);
            try verifyRegister(f, ins.b);
        },
        .to_string => try verifyRegister(f, ins.a),
        .sb_new => {},
        .sb_append, .sb_append_byte => {
            try verifyRegister(f, ins.a);
            try verifyRegister(f, ins.b);
        },
        .sb_build, .sb_len => try verifyRegister(f, ins.a),
        .json_parse, .json_serialize, .json_type, .json_len, .json_as_string, .json_as_int, .json_as_float, .json_as_bool, .json_of_string, .json_of_int, .json_of_float, .json_of_bool => try verifyRegister(f, ins.a),
        .json_get, .json_index, .json_validate => {
            try verifyRegister(f, ins.a);
            try verifyRegister(f, ins.b);
        },
        .json_null => {},
        .json_array => try verifyRange(f, ins.a, ins.b),
        .json_object => try verifyRange(f, ins.a, @as(u64, ins.b) * 2),
        .enum_new => switch (ins.flags) {
            0 => {},
            1 => try verifyRegister(f, ins.b),
            else => return error.InvalidBytecode,
        },
        .enum_tag, .enum_value => try verifyRegister(f, ins.a),
        .tool_call => {
            try verifyRegister(f, ins.a);
            try verifyRegister(f, ins.b);
        },
        .tool_list => {},
    }
}

fn verifyProgram(p: Program) !void {
    if (p.effects.len != p.functions.len) return error.InvalidBytecode;
    for (p.functions, 0..) |f, index| {
        if (f.registers < f.params) return error.InvalidBytecode;
        if (@as(usize, f.name) >= p.constants.len or p.constants[f.name].kind != .symbol) return error.InvalidBytecode;
        if (@as(usize, f.result_type) >= p.constants.len or p.constants[f.result_type].kind != .type_name) return error.InvalidBytecode;
        const end = @as(u64, f.code_start) + f.code_len;
        if (end > p.code.len) return error.InvalidBytecode;
        const effects = p.effects[index];
        for (p.code[f.code_start..@intCast(end)]) |ins| try verifyInstruction(p, f, effects, ins);
    }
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
    if (cc > max_constants or ic > max_code or tc > max_constants or field_count > max_constants or fc > max_constants) return error.InvalidBytecode;
    const constants = try a.alloc(Constant, cc);
    for (constants) |*c| {
        c.kind = std.enums.fromInt(ConstantKind, try readInt(bytes, &p, u8)) orelse return error.InvalidBytecode;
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
        if (t.name >= cc or @as(u64, t.field_start) + t.field_count > field_count) return error.InvalidBytecode;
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
        if (f.name >= cc or @as(u64, f.code_start) + f.code_len > ic) return error.InvalidBytecode;
    }
    const effects = try a.alloc(u16, fc);
    for (effects) |*effects_mask| {
        effects_mask.* = try readInt(bytes, &p, u16);
        if ((effects_mask.* & ~data_types.Effects.known_mask) != 0) return error.InvalidBytecode;
    }
    if (bytes.len - p != ic * instruction_size) return error.InvalidBytecode;
    const code = try a.alloc(Instruction, ic);
    for (code) |*ins| {
        ins.* = .{ .op = try readInt(bytes, &p, u8), .flags = try readInt(bytes, &p, u8), .dst = try readInt(bytes, &p, u16), .a = try readInt(bytes, &p, u32), .b = try readInt(bytes, &p, u32), .c = try readInt(bytes, &p, u32) };
        if (ins.op < 128 or ins.op == 156 or ins.op > @backingInt(Op.proc_close)) return error.InvalidBytecode;
    }
    diag.* = "";
    const program: Program = .{ .constants = constants, .types = types, .fields = fields, .functions = functions, .effects = effects, .code = code };
    try verifyProgram(program);
    return program;
}

/// 从已加载程序的符号常量里取出工具清单；没有声明工具时返回 null。
pub fn manifest(program: Program) ?Text {
    for (program.constants) |c| {
        if (c.kind == .symbol and std.mem.startsWith(u8, c.bytes, manifest_prefix))
            return c.bytes[manifest_prefix.len..];
    }
    return null;
}

test "bytecode stores per-function effect masks" {
    const source =
        "(module effect_test " ++
        "(fn pure () i32 0) " ++
        "(fn writes () i32 (effects io.write) 0) " ++
        "(fn calls_tool () i32 (effects tool.call) 0))";
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var diag: Text = "";
    const tree = try sexpr.parse(arena.allocator(), source, &diag);
    const blob = try compile(arena.allocator(), tree, &diag);
    const program = try load(arena.allocator(), blob, &diag);
    try std.testing.expectEqual(@as(usize, 3), program.effects.len);
    try std.testing.expectEqual(@as(u16, 0), program.effects[0]);
    try std.testing.expectEqual((data_types.Effects{ .io_write = true }).mask(), program.effects[1]);
    try std.testing.expectEqual((data_types.Effects{ .tool_call = true }).mask(), program.effects[2]);
}

test "bytecode loader rejects unknown effect bits and a short effect table" {
    const source = "(module effect_bits (fn main () i32 (effects io.write) 0))";
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var diag: Text = "";
    const tree = try sexpr.parse(arena.allocator(), source, &diag);
    const blob = try compile(arena.allocator(), tree, &diag);

    // 按头部和常量区定位函数表之后的 Effect 表。
    var pos: usize = 4;
    _ = try readInt(blob, &pos, u16);
    pos += 4;
    _ = try readInt(blob, &pos, u16);
    _ = try readInt(blob, &pos, u16);
    const constant_count = try readInt(blob, &pos, u32);
    const function_count = try readInt(blob, &pos, u32);
    _ = try readInt(blob, &pos, u32);
    const type_count = try readInt(blob, &pos, u32);
    const field_count = try readInt(blob, &pos, u32);
    _ = try readInt(blob, &pos, u32);
    _ = try readInt(blob, &pos, u32);
    for (0..constant_count) |_| {
        pos += 1; // kind
        const len = try readInt(blob, &pos, u32);
        pos += len;
    }
    // 记录类型 12 字节，类型字段 8 字节，函数记录 function_size 字节。
    pos += type_count * 12 + field_count * 8 + function_count * function_size;

    const bad_mask = try arena.allocator().dupe(u8, blob);
    try std.testing.expectEqual((data_types.Effects{ .io_write = true }).mask(), try readInt(bad_mask, &pos, u16));
    bad_mask[pos - 2] = 0;
    bad_mask[pos - 1] = 0x08;
    try std.testing.expectError(error.InvalidBytecode, load(arena.allocator(), bad_mask, &diag));

    const short = try arena.allocator().alloc(u8, blob.len - 2);
    @memcpy(short[0 .. pos - 2], blob[0 .. pos - 2]);
    @memcpy(short[pos - 2 ..], blob[pos..]);
    try std.testing.expectError(error.InvalidBytecode, load(arena.allocator(), short, &diag));
}

test "verifier rejects bad registers, jumps, and effects" {
    const constants = [_]Constant{
        .{ .kind = .symbol, .bytes = "main" },
        .{ .kind = .type_name, .bytes = "i32" },
    };
    const types = [_]RecordType{};
    const fields = [_]TypeField{};
    const functions = [_]Function{
        .{ .name = 0, .result_type = 1, .code_start = 0, .code_len = 1, .registers = 1, .params = 0, .flags = 0 },
    };
    var effects = [_]u16{0};
    var code = [_]Instruction{
        .{ .op = @backingInt(Op.write_out), .flags = 0, .dst = 0, .a = 0, .b = 0, .c = 0 },
    };
    const program = Program{
        .constants = &constants,
        .types = &types,
        .fields = &fields,
        .functions = &functions,
        .effects = &effects,
        .code = &code,
    };

    // io.write 未列入函数掩码。
    try std.testing.expectError(error.InvalidBytecode, verifyProgram(program));

    effects[0] = (data_types.Effects{ .io_write = true }).mask();
    try verifyProgram(program);

    // 读取寄存器越界。
    code[0].a = 1;
    try std.testing.expectError(error.InvalidBytecode, verifyProgram(program));

    // 跳转目标为零或超出代码区间。
    code[0] = .{ .op = @backingInt(Op.jump), .flags = 0, .dst = 0, .a = 0, .b = 0, .c = 0 };
    try std.testing.expectError(error.InvalidBytecode, verifyProgram(program));
    code[0].c = 2;
    try std.testing.expectError(error.InvalidBytecode, verifyProgram(program));
    code[0].c = 1;
    try verifyProgram(program);
}

test "bytecode loader rejects mutations without panicking" {
    const source =
        "(module fuzz " ++
        "(fn add ((x i32) (y i32)) i32 (+ x y)) " ++
        "(fn start () i32 (add 1 2)))";
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var diag: Text = "";
    const tree = try sexpr.parse(arena.allocator(), source, &diag);
    const blob = try compile(arena.allocator(), tree, &diag);

    const mutated = try std.testing.allocator.dupe(u8, blob);
    defer std.testing.allocator.free(mutated);
    for (0..blob.len) |index| {
        mutated[index] ^= 0xA5;
        var probe = std.heap.ArenaAllocator.init(std.testing.allocator);
        var probe_diag: Text = "";
        _ = load(probe.allocator(), mutated, &probe_diag) catch {};
        probe.deinit();
        mutated[index] ^= 0xA5;
    }
}
