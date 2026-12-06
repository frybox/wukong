//! 自写词法高亮（spike-lite）：覆盖 agent 输出最常见的 10 类语言，
//! 只识别 关键字/类型/字符串/注释/数字/预处理 —— 不求语法级精确。
//! 生产规模方案仍是 tree-sitter；本文件回答的是「自写词法够不够看」。

const std = @import("std");

pub const Kind = enum {
    plain,
    keyword,
    type_,
    string,
    comment,
    number,
    preproc, // C 的 # 行 / bash 的 $var
    // unified diff 行分类（整行一个 kind）
    add,
    del,
    hunk,
    meta, // diff --git / index / --- / +++ / mode / rename 等
};

pub const Span = struct {
    kind: Kind,
    begin: u32,
    end: u32,
};

pub const Lang = enum { zig, c, cpp, python, js, ts, json, bash, rust, go, diff };

/// fence 信息串 → 语言；不认识的返回 null（调用方按 plain 渲染）。
pub fn langOf(tag: []const u8) ?Lang {
    const map = std.StaticStringMap(Lang).initComptime(.{
        .{ "zig", .zig },
        .{ "c", .c },
        .{ "cpp", .cpp }, .{ "c++", .cpp }, .{ "cc", .cpp },
        .{ "python", .python }, .{ "py", .python },
        .{ "js", .js }, .{ "javascript", .js },
        .{ "ts", .ts }, .{ "typescript", .ts },
        .{ "json", .json },
        .{ "bash", .bash }, .{ "sh", .bash }, .{ "shell", .bash }, .{ "zsh", .bash },
        .{ "rust", .rust }, .{ "rs", .rust },
        .{ "go", .go }, .{ "golang", .go },
        .{ "diff", .diff }, .{ "patch", .diff }, .{ "udiff", .diff },
    });
    return map.get(tag);
}

/// unified diff 单行分类（agent 输出的 diff 块；标记必须出现在第 0 列）。
pub fn diffLineKind(line: []const u8) Kind {
    const metas = [_][]const u8{
        "diff ",     "index ",    "--- ",      "+++ ",        "old mode",
        "new mode",  "new file",  "deleted file", "similarity",
        "rename from", "rename to", "Binary files", "GIT binary",
        "\\ No newline",
    };
    for (metas) |m| if (std.mem.startsWith(u8, line, m)) return .meta;
    if (line.len == 0) return .plain;
    return switch (line[0]) {
        '@' => .hunk,
        '+' => .add,
        '-' => .del,
        else => .plain, // 上下文行（' ' 开头）与残行
    };
}

/// `@@ -old[,n] +new[,m] @@ …` → 起始行号；残缺（流式半截）返回 null。
pub const HunkHead = struct { old_start: usize, new_start: usize };

pub fn parseHunkHeader(line: []const u8) ?HunkHead {
    if (!std.mem.startsWith(u8, line, "@@ -")) return null;
    var i: usize = 4;
    const old = parseNum(line, &i) orelse return null;
    if (i < line.len and line[i] == ',') {
        i += 1;
        _ = parseNum(line, &i) orelse return null;
    }
    if (i + 2 > line.len or line[i] != ' ' or line[i + 1] != '+') return null;
    i += 2;
    const new = parseNum(line, &i) orelse return null;
    return .{ .old_start = old, .new_start = new };
}

fn parseNum(src: []const u8, i: *usize) ?usize {
    var v: usize = 0;
    var any = false;
    while (i.* < src.len and src[i.*] >= '0' and src[i.*] <= '9') {
        v = v * 10 + (src[i.*] - '0');
        i.* += 1;
        any = true;
    }
    return if (any) v else null;
}

const Cfg = struct {
    slash_line: bool = false, // // 行注释
    hash_line: bool = false, // # 行注释
    block: bool = false, // /* */ 块注释
    triple: bool = false, // python """ '''
    backtick: bool = false, // ` 模板字符串
    preproc: bool = false, // C 预处理行
    dollar: bool = false, // bash $var
    single_no_escape: bool = false, // bash 单引号不转义
};

fn cfgOf(lang: Lang) Cfg {
    return switch (lang) {
        .zig, .rust, .go => .{ .slash_line = true, .block = true },
        .js, .ts => .{ .slash_line = true, .block = true, .backtick = true },
        .c, .cpp => .{ .slash_line = true, .block = true, .preproc = true },
        .python => .{ .hash_line = true, .triple = true },
        .json, .diff => .{},
        .bash => .{ .hash_line = true, .dollar = true, .single_no_escape = true },
    };
}

const zig_kw = std.StaticStringMap(void).initComptime(.{
    .{ "fn", {} },      .{ "pub", {} },       .{ "const", {} },    .{ "var", {} },
    .{ "struct", {} },  .{ "enum", {} },      .{ "union", {} },    .{ "if", {} },
    .{ "else", {} },    .{ "for", {} },       .{ "while", {} },    .{ "switch", {} },
    .{ "return", {} },  .{ "try", {} },       .{ "catch", {} },    .{ "defer", {} },
    .{ "errdefer", {} }, .{ "comptime", {} }, .{ "inline", {} },   .{ "export", {} },
    .{ "extern", {} },  .{ "test", {} },      .{ "error", {} },    .{ "break", {} },
    .{ "continue", {} }, .{ "async", {} },    .{ "await", {} },    .{ "suspend", {} },
    .{ "resume", {} },  .{ "nosuspend", {} }, .{ "anytype", {} },  .{ "orelse", {} },
    .{ "unreachable", {} }, .{ "align", {} }, .{ "callconv", {} },
});
const zig_ty = std.StaticStringMap(void).initComptime(.{
    .{ "bool", {} },     .{ "f16", {} },   .{ "f32", {} },   .{ "f64", {} },
    .{ "f80", {} },      .{ "f128", {} },  .{ "usize", {} }, .{ "isize", {} },
    .{ "void", {} },     .{ "noreturn", {} }, .{ "type", {} }, .{ "anyerror", {} },
    .{ "comptime_int", {} }, .{ "comptime_float", {} },
});

const c_kw = std.StaticStringMap(void).initComptime(.{
    .{ "if", {} },     .{ "else", {} },  .{ "for", {} },     .{ "while", {} }, .{ "do", {} },
    .{ "switch", {} }, .{ "case", {} },  .{ "default", {} }, .{ "return", {} }, .{ "break", {} },
    .{ "continue", {} }, .{ "goto", {} }, .{ "struct", {} }, .{ "union", {} }, .{ "enum", {} },
    .{ "typedef", {} }, .{ "static", {} }, .{ "extern", {} }, .{ "const", {} }, .{ "volatile", {} },
    .{ "register", {} }, .{ "auto", {} }, .{ "inline", {} }, .{ "sizeof", {} }, .{ "restrict", {} },
});
const c_ty = std.StaticStringMap(void).initComptime(.{
    .{ "int", {} },   .{ "char", {} }, .{ "long", {} },  .{ "short", {} }, .{ "float", {} },
    .{ "double", {} }, .{ "void", {} }, .{ "unsigned", {} }, .{ "signed", {} }, .{ "size_t", {} },
    .{ "bool", {} }, .{ "FILE", {} },
});

const cpp_extra_kw = std.StaticStringMap(void).initComptime(.{
    .{ "class", {} },     .{ "public", {} },   .{ "private", {} },  .{ "protected", {} },
    .{ "namespace", {} }, .{ "template", {} }, .{ "using", {} },    .{ "new", {} },
    .{ "delete", {} },    .{ "this", {} },     .{ "virtual", {} },  .{ "override", {} },
    .{ "final", {} },     .{ "try", {} },      .{ "catch", {} },    .{ "throw", {} },
    .{ "nullptr", {} },   .{ "constexpr", {} }, .{ "operator", {} }, .{ "noexcept", {} },
    .{ "explicit", {} },  .{ "friend", {} },   .{ "typename", {} },
});
const cpp_extra_ty = std.StaticStringMap(void).initComptime(.{
    .{ "string", {} }, .{ "vector", {} }, .{ "map", {} }, .{ "set", {} }, .{ "unique_ptr", {} },
    .{ "shared_ptr", {} },
});

const python_kw = std.StaticStringMap(void).initComptime(.{
    .{ "def", {} },   .{ "class", {} }, .{ "if", {} },    .{ "elif", {} }, .{ "else", {} },
    .{ "for", {} },   .{ "while", {} }, .{ "return", {} }, .{ "import", {} }, .{ "from", {} },
    .{ "as", {} },    .{ "with", {} },  .{ "try", {} },  .{ "except", {} }, .{ "finally", {} },
    .{ "lambda", {} }, .{ "yield", {} }, .{ "pass", {} }, .{ "raise", {} }, .{ "async", {} },
    .{ "await", {} }, .{ "global", {} }, .{ "nonlocal", {} }, .{ "assert", {} }, .{ "del", {} },
    .{ "in", {} },    .{ "is", {} },    .{ "not", {} },  .{ "and", {} },  .{ "or", {} },
    .{ "match", {} }, .{ "case", {} },  .{ "break", {} }, .{ "continue", {} },
});
const python_ty = std.StaticStringMap(void).initComptime(.{
    .{ "None", {} }, .{ "True", {} }, .{ "False", {} }, .{ "self", {} }, .{ "cls", {} },
    .{ "int", {} },  .{ "str", {} },  .{ "float", {} }, .{ "bool", {} }, .{ "list", {} },
    .{ "dict", {} }, .{ "tuple", {} }, .{ "set", {} },  .{ "bytes", {} }, .{ "object", {} },
    .{ "print", {} }, .{ "range", {} }, .{ "len", {} }, .{ "open", {} },
});

const js_kw = std.StaticStringMap(void).initComptime(.{
    .{ "function", {} }, .{ "const", {} },  .{ "let", {} },    .{ "var", {} },   .{ "if", {} },
    .{ "else", {} },     .{ "for", {} },    .{ "while", {} },  .{ "do", {} },    .{ "switch", {} },
    .{ "case", {} },     .{ "default", {} }, .{ "return", {} }, .{ "break", {} }, .{ "continue", {} },
    .{ "class", {} },    .{ "extends", {} }, .{ "new", {} },   .{ "typeof", {} }, .{ "instanceof", {} },
    .{ "in", {} },       .{ "of", {} },     .{ "delete", {} }, .{ "throw", {} }, .{ "try", {} },
    .{ "catch", {} },    .{ "finally", {} }, .{ "async", {} }, .{ "await", {} }, .{ "yield", {} },
    .{ "import", {} },   .{ "export", {} }, .{ "from", {} },   .{ "as", {} },    .{ "void", {} },
    .{ "this", {} },     .{ "super", {} },  .{ "static", {} }, .{ "get", {} },   .{ "set", {} },
});
const js_ty = std.StaticStringMap(void).initComptime(.{
    .{ "null", {} },   .{ "undefined", {} }, .{ "true", {} },  .{ "false", {} },
    .{ "number", {} }, .{ "string", {} },    .{ "boolean", {} }, .{ "any", {} },
    .{ "never", {} },  .{ "unknown", {} },   .{ "object", {} }, .{ "console", {} },
    .{ "Math", {} },   .{ "JSON", {} },      .{ "Promise", {} },
});

const ts_extra_kw = std.StaticStringMap(void).initComptime(.{
    .{ "interface", {} }, .{ "type", {} },     .{ "implements", {} }, .{ "readonly", {} },
    .{ "namespace", {} }, .{ "declare", {} },  .{ "private", {} },    .{ "public", {} },
    .{ "protected", {} }, .{ "abstract", {} }, .{ "keyof", {} },      .{ "infer", {} },
    .{ "is", {} },        .{ "asserts", {} },  .{ "enum", {} },       .{ "satisfies", {} },
});

const json_kw = std.StaticStringMap(void).initComptime(.{
    .{ "true", {} }, .{ "false", {} }, .{ "null", {} },
});

const bash_kw = std.StaticStringMap(void).initComptime(.{
    .{ "if", {} },     .{ "then", {} }, .{ "elif", {} }, .{ "else", {} },  .{ "fi", {} },
    .{ "for", {} },    .{ "while", {} }, .{ "until", {} }, .{ "do", {} }, .{ "done", {} },
    .{ "case", {} },   .{ "esac", {} }, .{ "function", {} }, .{ "return", {} }, .{ "select", {} },
    .{ "in", {} },     .{ "local", {} }, .{ "export", {} }, .{ "readonly", {} }, .{ "declare", {} },
    .{ "typeset", {} }, .{ "unset", {} }, .{ "shift", {} }, .{ "trap", {} }, .{ "exit", {} },
    .{ "source", {} }, .{ "alias", {} }, .{ "echo", {} },  .{ "printf", {} }, .{ "cd", {} },
    .{ "set", {} },    .{ "eval", {} },  .{ "exec", {} },  .{ "read", {} }, .{ "command", {} },
});

const rust_kw = std.StaticStringMap(void).initComptime(.{
    .{ "fn", {} },     .{ "let", {} },    .{ "mut", {} },    .{ "pub", {} },   .{ "use", {} },
    .{ "mod", {} },    .{ "struct", {} }, .{ "enum", {} },   .{ "trait", {} }, .{ "impl", {} },
    .{ "for", {} },    .{ "while", {} },  .{ "loop", {} },   .{ "if", {} },    .{ "else", {} },
    .{ "match", {} },  .{ "return", {} }, .{ "break", {} },  .{ "continue", {} }, .{ "as", {} },
    .{ "in", {} },     .{ "ref", {} },    .{ "move", {} },   .{ "async", {} }, .{ "await", {} },
    .{ "dyn", {} },    .{ "where", {} },  .{ "unsafe", {} }, .{ "extern", {} }, .{ "crate", {} },
    .{ "self", {} },   .{ "Self", {} },   .{ "super", {} },  .{ "type", {} },  .{ "const", {} },
    .{ "static", {} }, .{ "union", {} },  .{ "box", {} },    .{ "Some", {} },
    .{ "None", {} },   .{ "Ok", {} },     .{ "Err", {} },
});
const rust_ty = std.StaticStringMap(void).initComptime(.{
    .{ "bool", {} },   .{ "char", {} },  .{ "str", {} },    .{ "String", {} }, .{ "Vec", {} },
    .{ "Option", {} }, .{ "Result", {} }, .{ "Box", {} },   .{ "Rc", {} },    .{ "Arc", {} },
    .{ "HashMap", {} }, .{ "HashSet", {} }, .{ "BTreeMap", {} }, .{ "f32", {} }, .{ "f64", {} },
    .{ "usize", {} },  .{ "isize", {} },
});

const go_kw = std.StaticStringMap(void).initComptime(.{
    .{ "func", {} },   .{ "var", {} },     .{ "const", {} },  .{ "type", {} },  .{ "struct", {} },
    .{ "interface", {} }, .{ "map", {} },  .{ "chan", {} },   .{ "go", {} },    .{ "defer", {} },
    .{ "select", {} }, .{ "switch", {} },  .{ "case", {} },   .{ "default", {} }, .{ "if", {} },
    .{ "else", {} },   .{ "for", {} },     .{ "range", {} },  .{ "return", {} }, .{ "break", {} },
    .{ "continue", {} }, .{ "goto", {} },  .{ "fallthrough", {} }, .{ "import", {} }, .{ "package", {} },
});
const go_ty = std.StaticStringMap(void).initComptime(.{
    .{ "int", {} },     .{ "int8", {} },   .{ "int16", {} },  .{ "int32", {} }, .{ "int64", {} },
    .{ "uint", {} },    .{ "uint8", {} },  .{ "uint16", {} }, .{ "uint32", {} }, .{ "uint64", {} },
    .{ "uintptr", {} }, .{ "float32", {} }, .{ "float64", {} }, .{ "complex64", {} }, .{ "complex128", {} },
    .{ "string", {} },  .{ "bool", {} },   .{ "byte", {} },   .{ "rune", {} },  .{ "error", {} },
    .{ "any", {} },
});

/// zig/rust 的 i8..i128 / u8..uN / fNN 类型模式。
fn isNumericTypeWord(word: []const u8) bool {
    if (word.len < 2) return false;
    if (word[0] != 'i' and word[0] != 'u' and word[0] != 'f') return false;
    for (word[1..]) |ch| if (ch < '0' or ch > '9') return false;
    return true;
}

fn lookup(lang: Lang, word: []const u8) ?Kind {
    switch (lang) {
        .zig => {
            if (zig_ty.has(word) or isNumericTypeWord(word)) return .type_;
            if (zig_kw.has(word)) return .keyword;
        },
        .c => {
            if (c_ty.has(word)) return .type_;
            if (c_kw.has(word)) return .keyword;
        },
        .cpp => {
            if (cpp_extra_ty.has(word) or c_ty.has(word)) return .type_;
            if (cpp_extra_kw.has(word) or c_kw.has(word)) return .keyword;
        },
        .python => {
            if (python_ty.has(word)) return .type_;
            if (python_kw.has(word)) return .keyword;
        },
        .js => {
            if (js_ty.has(word)) return .type_;
            if (js_kw.has(word)) return .keyword;
        },
        .ts => {
            if (js_ty.has(word)) return .type_;
            if (js_kw.has(word) or ts_extra_kw.has(word)) return .keyword;
        },
        .json => {
            if (json_kw.has(word)) return .keyword;
        },
        .bash => {
            if (bash_kw.has(word)) return .keyword;
        },
        .rust => {
            if (rust_ty.has(word) or isNumericTypeWord(word)) return .type_;
            if (rust_kw.has(word)) return .keyword;
        },
        .go => {
            if (go_ty.has(word)) return .type_;
            if (go_kw.has(word)) return .keyword;
        },
        .diff => {}, // 行分类在 highlightDiff，无词法
    }
    return null;
}

fn isIdStart(b: u8) bool {
    return (b >= 'a' and b <= 'z') or (b >= 'A' and b <= 'Z') or b == '_';
}
fn isIdCont(b: u8) bool {
    return isIdStart(b) or (b >= '0' and b <= '9');
}
fn isDigit(b: u8) bool {
    return b >= '0' and b <= '9';
}

fn lineEnd(src: []const u8, from: usize) usize {
    var i = from;
    while (i < src.len and src[i] != '\n') : (i += 1) {}
    return i;
}

fn isQuoteFor(b: u8, conf: Cfg) bool {
    return switch (b) {
        '"', '\'' => true,
        '`' => conf.backtick,
        else => false,
    };
}

fn findFrom(src: []const u8, from: usize, needle: []const u8) ?usize {
    if (from >= src.len) return null;
    return std.mem.indexOfPos(u8, src, from, needle);
}

/// 主入口。spans 按 begin 升序、相邻不重叠；全部覆盖 src（plain 也是显式 span）。
/// 未闭合字符串/注释一律吞到行尾或文本末 —— 流式半成品必须不崩、不丢字。
pub fn highlight(arena: std.mem.Allocator, lang: Lang, src: []const u8) []Span {
    if (lang == .diff) return highlightDiff(arena, src);
    var spans: std.ArrayList(Span) = .empty;
    const conf = cfgOf(lang);
    var plain_start: usize = 0;

    var i: usize = 0;
    while (i < src.len) {
        const b = src[i];

        if (b >= 0x80) { // 非 ASCII：plain
            i += 1;
            continue;
        }

        // 行注释
        if (conf.slash_line and b == '/' and i + 1 < src.len and src[i + 1] == '/') {
            emit(&spans, arena, src, &plain_start, .comment, i, lineEnd(src, i));
            i = plain_start;
            continue;
        }
        if (conf.hash_line and b == '#') {
            emit(&spans, arena, src, &plain_start, .comment, i, lineEnd(src, i));
            i = plain_start;
            continue;
        }

        // 块注释
        if (conf.block and b == '/' and i + 1 < src.len and src[i + 1] == '*') {
            const close = findFrom(src, i + 2, "*/");
            const end = if (close) |p| @min(p + 2, src.len) else src.len;
            emit(&spans, arena, src, &plain_start, .comment, i, end);
            i = plain_start;
            continue;
        }

        // python 三引号（f-string 前缀等留在 plain，无碍）
        if (conf.triple and (b == '"' or b == '\'') and
            i + 2 < src.len and src[i + 1] == b and src[i + 2] == b)
        {
            const triple = [_]u8{ b, b, b };
            const close = findFrom(src, i + 3, &triple);
            const end = if (close) |p| @min(p + 3, src.len) else src.len;
            emit(&spans, arena, src, &plain_start, .string, i, end);
            i = plain_start;
            continue;
        }

        // 字符串
        if (isQuoteFor(b, conf)) {
            var j = i + 1;
            while (j < src.len) {
                if (src[j] == '\n') break;
                if (src[j] == '\\' and !conf.single_no_escape and j + 1 < src.len) {
                    j += 2;
                    continue;
                }
                if (src[j] == b) {
                    j += 1;
                    break;
                }
                j += 1;
            }
            emit(&spans, arena, src, &plain_start, .string, i, j);
            i = plain_start;
            continue;
        }

        // bash $var / ${...}
        if (conf.dollar and b == '$' and i + 1 < src.len and
            (isIdStart(src[i + 1]) or src[i + 1] == '{'))
        {
            var j = i + 1;
            if (src[j] == '{') {
                while (j < src.len and src[j] != '}' and src[j] != '\n') : (j += 1) {}
                if (j < src.len and src[j] == '}') j += 1;
            } else {
                while (j < src.len and isIdCont(src[j])) : (j += 1) {}
            }
            emit(&spans, arena, src, &plain_start, .preproc, i, j);
            i = plain_start;
            continue;
        }

        // C 预处理行
        if (conf.preproc and b == '#' and atLineStartIgnoringSpace(src, i)) {
            emit(&spans, arena, src, &plain_start, .preproc, i, lineEnd(src, i));
            i = plain_start;
            continue;
        }

        // 数字（标识符内的数字不算，如 foo2）
        if (isDigit(b) and !(i > 0 and isIdCont(src[i - 1]))) {
            var j = i;
            const hex = b == '0' and i + 1 < src.len and (src[i + 1] == 'x' or src[i + 1] == 'X');
            if (hex) j += 2;
            while (j < src.len and (isDigit(src[j]) or src[j] == '_' or
                (hex and ((src[j] >= 'a' and src[j] <= 'f') or (src[j] >= 'A' and src[j] <= 'F'))))) : (j += 1)
            {}
            if (!hex and j < src.len and src[j] == '.' and j + 1 < src.len and isDigit(src[j + 1])) {
                j += 1;
                while (j < src.len and (isDigit(src[j]) or src[j] == '_')) : (j += 1) {}
            }
            emit(&spans, arena, src, &plain_start, .number, i, j);
            i = plain_start;
            continue;
        }

        // 标识符 → 关键字/类型
        if (isIdStart(b)) {
            var j = i;
            while (j < src.len and isIdCont(src[j])) : (j += 1) {}
            if (lookup(lang, src[i..j])) |kind| {
                emit(&spans, arena, src, &plain_start, kind, i, j);
            }
            i = j;
            continue;
        }

        i += 1;
    }
    emit(&spans, arena, src, &plain_start, .plain, plain_start, src.len);
    return spans.items;
}

fn emit(spans: *std.ArrayList(Span), arena: std.mem.Allocator, src: []const u8, plain_start: *usize, kind: Kind, begin: usize, end: usize) void {
    _ = src;
    if (begin > plain_start.*) {
        spans.append(arena, .{ .kind = .plain, .begin = @intCast(plain_start.*), .end = @intCast(begin) }) catch return;
    }
    spans.append(arena, .{ .kind = kind, .begin = @intCast(begin), .end = @intCast(end) }) catch return;
    plain_start.* = end;
}

fn atLineStartIgnoringSpace(src: []const u8, i: usize) bool {
    var j = i;
    while (j > 0) : (j -= 1) {
        const ch = src[j - 1];
        if (ch == '\n') return true;
        if (ch != ' ' and ch != '\t') return false;
    }
    return true;
}

/// diff：按行分类，整行一个 span（含行尾 '\n'）。流式半截的 +/- 行照常分类。
fn highlightDiff(arena: std.mem.Allocator, src: []const u8) []Span {
    var spans: std.ArrayList(Span) = .empty;
    var plain_start: usize = 0;
    var i: usize = 0;
    while (i < src.len) {
        const eol = lineEnd(src, i);
        const end = @min(eol + 1, src.len); // 吃进换行符，硬折行的续行保持同色
        emit(&spans, arena, src, &plain_start, diffLineKind(src[i..eol]), i, end);
        i = end;
    }
    if (plain_start < src.len) {
        spans.append(arena, .{ .kind = .plain, .begin = @intCast(plain_start), .end = @intCast(src.len) }) catch {};
    }
    return spans.items;
}

// ──────────────────────────── tests ────────────────────────────

fn kindAt(spans: []const Span, idx: usize) ?Kind {
    for (spans) |sp| {
        if (idx >= sp.begin and idx < sp.end) return sp.kind;
    }
    return null;
}

test "zig: keyword/type/string/comment/number" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const src = "const x: u32 = 42; // note";
    const spans = highlight(arena_state.allocator(), .zig, src);
    try std.testing.expectEqual(Kind.keyword, kindAt(spans, 0)); // const
    try std.testing.expectEqual(Kind.type_, kindAt(spans, 9)); // u32
    try std.testing.expectEqual(Kind.number, kindAt(spans, 15)); // 42
    try std.testing.expectEqual(Kind.comment, kindAt(spans, 19)); // // note
    try std.testing.expectEqual(Kind.plain, kindAt(spans, 5)); // x
}

test "zig: string with escape" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const src = "try w.print(\"a\\\"b\", .{})";
    const spans = highlight(arena_state.allocator(), .zig, src);
    try std.testing.expectEqual(Kind.string, kindAt(spans, 13));
    try std.testing.expectEqual(Kind.string, kindAt(spans, 16));
}

test "python: unclosed triple string survives (streaming half-done)" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const src = "s = \"\"\"still streaming";
    const spans = highlight(arena_state.allocator(), .python, src);
    try std.testing.expectEqual(Kind.string, kindAt(spans, 4));
    try std.testing.expectEqual(Kind.string, kindAt(spans, src.len - 1));
}

test "bash: dollar var + hash comment" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const src = "echo $HOME # done";
    const spans = highlight(arena_state.allocator(), .bash, src);
    try std.testing.expectEqual(Kind.keyword, kindAt(spans, 0)); // echo
    try std.testing.expectEqual(Kind.preproc, kindAt(spans, 6)); // $HOME
    try std.testing.expectEqual(Kind.comment, kindAt(spans, 12)); // # done
}

test "json: literals and numbers" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const src = "{\"n\": 3, \"ok\": true}";
    const spans = highlight(arena_state.allocator(), .json, src);
    try std.testing.expectEqual(Kind.string, kindAt(spans, 1));
    try std.testing.expectEqual(Kind.number, kindAt(spans, 6));
    try std.testing.expectEqual(Kind.keyword, kindAt(spans, 15));
}

test "langOf mapping" {
    try std.testing.expectEqual(Lang.zig, langOf("zig").?);
    try std.testing.expectEqual(Lang.bash, langOf("sh").?);
    try std.testing.expect(langOf("brainfuck") == null); // brainfuck 为语言名，与产品命名无关
}

test "c: block comment and preproc" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const src = "#include <stdio.h>\n/* hi */ int main(void) { return 0; }";
    const spans = highlight(arena_state.allocator(), .c, src);
    try std.testing.expectEqual(Kind.preproc, kindAt(spans, 1));
    try std.testing.expectEqual(Kind.comment, kindAt(spans, 21));
    try std.testing.expectEqual(Kind.type_, kindAt(spans, 28)); // int
    try std.testing.expectEqual(Kind.keyword, kindAt(spans, 45)); // return
}

test "identifier containing digits stays plain-typed correctly" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const src = "foo2 42x";
    const spans = highlight(arena_state.allocator(), .zig, src);
    try std.testing.expectEqual(Kind.plain, kindAt(spans, 0));
    try std.testing.expectEqual(Kind.number, kindAt(spans, 5));
}

test "diff: line classification (meta/hunk/add/del/context)" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const src =
        "diff --git a/main.zig b/main.zig\n" ++
        "index 0a1b2c..3d4e5f 100644\n" ++
        "--- a/main.zig\n" ++
        "+++ b/main.zig\n" ++
        "@@ -10,4 +10,5 @@ pub fn main\n" ++
        " context line\n" ++
        "-removed line\n" ++
        "+added line\n" ++
        "+\\ No newline check starts-with meta\n" ++
        "\\ No newline at end of file\n";
    try std.testing.expectEqual(Kind.meta, diffLineKind("diff --git a/x b/x"));
    try std.testing.expectEqual(Kind.meta, diffLineKind("--- a/x"));
    try std.testing.expectEqual(Kind.meta, diffLineKind("+++ b/x"));
    try std.testing.expectEqual(Kind.hunk, diffLineKind("@@ -1,2 +1,3 @@"));
    try std.testing.expectEqual(Kind.add, diffLineKind("+new"));
    try std.testing.expectEqual(Kind.del, diffLineKind("-old"));
    try std.testing.expectEqual(Kind.plain, diffLineKind(" ctx"));
    try std.testing.expectEqual(Kind.plain, diffLineKind(""));

    const spans = highlight(arena_state.allocator(), .diff, src);
    try std.testing.expectEqual(Kind.meta, kindAt(spans, 0)); // diff --git
    try std.testing.expectEqual(Kind.meta, kindAt(spans, src.len - 2)); // \ No newline 行
    var hunk_at: ?usize = null;
    for (src, 0..) |ch, i| {
        if (ch == '@' and hunk_at == null) hunk_at = i;
    }
    try std.testing.expectEqual(Kind.hunk, kindAt(spans, hunk_at.?));
    const plus = std.mem.indexOf(u8, src, "+added").?;
    try std.testing.expectEqual(Kind.add, kindAt(spans, plus));
    const minus = std.mem.indexOf(u8, src, "-removed").?;
    try std.testing.expectEqual(Kind.del, kindAt(spans, minus));
    const ctx = std.mem.indexOf(u8, src, " context line").?;
    try std.testing.expectEqual(Kind.plain, kindAt(spans, ctx));
}

test "diff: streaming half-done (+ 行截断 / @@ 头半截)" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const src = "@@ -5,3 +5,4 @@\n ctx\n+added but cut mid-l";
    const spans = highlight(arena_state.allocator(), .diff, src);
    try std.testing.expectEqual(Kind.hunk, kindAt(spans, 0));
    try std.testing.expectEqual(Kind.hunk, kindAt(spans, 15)); // '@' 结尾仍属 hunk span
    try std.testing.expectEqual(Kind.plain, kindAt(spans, 17)); // ctx（16 是 '\n'，属 hunk span）
    try std.testing.expectEqual(Kind.add, kindAt(spans, src.len - 1)); // 截断的 + 行仍是 add

    try std.testing.expect(parseHunkHeader("@@ -5,3 +5,4 @@") != null);
    try std.testing.expectEqual(@as(usize, 5), parseHunkHeader("@@ -5,3 +5,4 @@").?.old_start);
    try std.testing.expectEqual(@as(usize, 9), parseHunkHeader("@@ -1 +9,2 @@").?.new_start);
    try std.testing.expect(parseHunkHeader("@@ -5") == null); // 半截头：不识别，行号不重置
    try std.testing.expect(parseHunkHeader("context") == null);
}
