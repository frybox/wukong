//! wukong TUI 的纯渲染层：只接收 Scene 数据并画进 Grid，不碰终端与模型，
//! 因此宽窄布局、颜色主题和组件输出都能在单元测试里直接断言。
const std = @import("std");
const builtin = @import("builtin");
const width = @import("width.zig");
const grid = @import("grid.zig");

pub const Palette = struct {
    bg: grid.Color,
    panel: grid.Color,
    fg: grid.Color,
    mute: grid.Color,
    accent: grid.Color,
    cyan: grid.Color,
    warn: grid.Color,
    bad: grid.Color,
    sel: grid.Color,
    /// 悬停未选中按钮的底色：比 sel 略亮，深色主题下仍保持足够对比度。
    hover_bg: grid.Color,
    rule: grid.Color,
    violet: grid.Color,
    /// 代码块与行内代码的底色。
    code_bg: grid.Color,
};

/// 与 Strata 监控 TUI 相同的深色配色（#0e1113 / #161a1d / #34d399）。
pub const DARK = Palette{
    .bg = .{ .r = 0x0e, .g = 0x11, .b = 0x13 },
    .panel = .{ .r = 0x16, .g = 0x1a, .b = 0x1d },
    .fg = .{ .r = 0xee, .g = 0xf1, .b = 0xf3 },
    .mute = .{ .r = 0x8e, .g = 0x97, .b = 0x9f },
    .accent = .{ .r = 0x34, .g = 0xd3, .b = 0x99 },
    .cyan = .{ .r = 0x22, .g = 0xd3, .b = 0xee },
    .warn = .{ .r = 0xf5, .g = 0xc5, .b = 0x6b },
    .bad = .{ .r = 0xf2, .g = 0x8b, .b = 0x82 },
    .sel = .{ .r = 0x1f, .g = 0x2a, .b = 0x27 },
    .hover_bg = .{ .r = 0x2e, .g = 0x3d, .b = 0x39 },
    .rule = .{ .r = 0x3a, .g = 0x41, .b = 0x46 },
    .violet = .{ .r = 0xa7, .g = 0x8b, .b = 0xfa },
    .code_bg = .{ .r = 0x10, .g = 0x15, .b = 0x18 },
};

/// Strata 的浅色主题。
pub const LIGHT = Palette{
    .bg = .{ .r = 0xf9, .g = 0xfa, .b = 0xfb },
    .panel = .{ .r = 0xff, .g = 0xff, .b = 0xff },
    .fg = .{ .r = 0x22, .g = 0x1e, .b = 0x1f },
    .mute = .{ .r = 0x5b, .g = 0x5f, .b = 0x66 },
    .accent = .{ .r = 0x0a, .g = 0x6b, .b = 0x4a },
    .cyan = .{ .r = 0x08, .g = 0x7b, .b = 0x9a },
    .warn = .{ .r = 0x8a, .g = 0x5a, .b = 0x00 },
    .bad = .{ .r = 0xb0, .g = 0x1a, .b = 0x2e },
    .sel = .{ .r = 0xcf, .g = 0xea, .b = 0xdf },
    .hover_bg = .{ .r = 0xbd, .g = 0xe3, .b = 0xd2 },
    .rule = .{ .r = 0xc9, .g = 0xce, .b = 0xd3 },
    .violet = .{ .r = 0x78, .g = 0x42, .b = 0xaf },
    .code_bg = .{ .r = 0xf0, .g = 0xf3, .b = 0xf5 },
};

pub const Theme = enum { dark, light };

pub fn palette(t: Theme) *const Palette {
    return switch (t) {
        .dark => &DARK,
        .light => &LIGHT,
    };
}

pub const Glyphs = struct {
    unicode: bool = true,

    pub fn box(self: Glyphs) grid.BoxGlyphs {
        return if (self.unicode) grid.ROUNDED else grid.ASCII;
    }
    pub fn meterFull(self: Glyphs) []const u8 {
        return if (self.unicode) "█" else "#";
    }
    pub fn meterEmpty(self: Glyphs) []const u8 {
        return if (self.unicode) "░" else ".";
    }
    pub fn sparkRamp(self: Glyphs) []const u8 {
        return if (self.unicode) "▁▂▃▄▅▆▇█" else ".:-=+*#@";
    }
    pub fn spinner(self: Glyphs, tick: usize) []const u8 {
        if (self.unicode) {
            const frames = [_][]const u8{ "⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏" };
            return frames[tick % frames.len];
        }
        const frames = [_][]const u8{ "|", "/", "-", "\\" };
        return frames[tick % frames.len];
    }
    pub fn cursor(self: Glyphs) []const u8 {
        return if (self.unicode) "▌" else "#";
    }
    /// Windows 控制台在中文字体下会把部分“东亚宽度不确定”的符号渲染成两列，
    /// 导致整行右移、面板边框错位；这类符号在 Windows 上退回 ASCII。
    fn narrowAmbiguous(self: Glyphs) bool {
        return self.unicode and builtin.os.tag != .windows;
    }
    pub fn dot(self: Glyphs) []const u8 {
        return if (self.narrowAmbiguous()) "·" else "|";
    }
    pub fn ellipsis(self: Glyphs) []const u8 {
        return if (self.narrowAmbiguous()) "…" else "...";
    }
    pub fn arrow(self: Glyphs) []const u8 {
        return if (self.narrowAmbiguous()) "›" else ">";
    }
    pub fn bullet(self: Glyphs) []const u8 {
        return if (self.narrowAmbiguous()) "●" else "*";
    }
    pub fn updown(self: Glyphs) []const u8 {
        return if (self.narrowAmbiguous()) "↑↓" else "Up/Down";
    }
    pub fn triOpen(self: Glyphs) []const u8 {
        return if (self.narrowAmbiguous()) "▾" else "v";
    }
    pub fn triClosed(self: Glyphs) []const u8 {
        return if (self.narrowAmbiguous()) "▸" else ">";
    }
};

pub const Role = enum { user, assistant, system, err };

/// TUI 的两种主视图：默认是监控面板，切到 agent 才进入对话。
pub const View = enum { monitor, agent };

/// 界面语言：默认中文，可在右上角切换为英文。
pub const Lang = enum { zh, en };

pub fn tr(lang: Lang, zh: []const u8, en: []const u8) []const u8 {
    return if (lang == .zh) zh else en;
}

pub const HitAction = enum { tab_monitor, tab_agent, toggle_reasoning, toggle_tools, lang_zh, lang_en };

/// 鼠标悬停命中的可点击项（与 HitRegion 的 action+index 对应）。
pub const HoverTarget = struct { action: HitAction, index: usize };

/// 可点击区域（窗口坐标，0 起），由渲染层在绘制时写入，输入层点击时查表。
pub const HitRegion = struct {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    action: HitAction,
    index: usize = 0,
};

/// 流式输出中思考/工具折叠区域的点击索引（不指向 entries 里的条目）。
pub const live_hit_index = std.math.maxInt(usize);

pub const LogKind = enum { info, ok, warn, err };

pub const LogEntry = struct {
    text: []const u8,
    kind: LogKind = .info,
    at_s: f64 = 0,
    /// 本地时间 HH:MM:SS。
    stamp: [8]u8 = "00:00:00".*,
};

pub const Resources = struct {
    gpu_used_mb: ?u64 = null,
    gpu_total_mb: ?u64 = null,
    gpu_temp_c: ?u32 = null,
    gpu_power_w: ?f64 = null,
    gpu_power_limit_w: ?f64 = null,
    gpu_util_pct: ?f64 = null,
    ram_used_mb: ?u64 = null,
    ram_total_mb: ?u64 = null,
    cpu_pct: ?f64 = null,
};

pub const Entry = struct {
    role: Role,
    content: []const u8,
    reasoning: []const u8 = "",
    tool_lines: []const []const u8 = &.{},
    streaming: bool = false,
    meta: ?[]const u8 = null,
    notice: bool = false,
    /// 思考与工具默认折叠，点击标题或 Ctrl+O / Ctrl+R 展开。
    reasoning_open: bool = false,
    tools_open: bool = false,
};

pub const State = enum { loading, idle, prefilling, generating };

pub const Sampling = struct {
    temperature: f32 = 0,
    top_k: usize = 0,
    top_p: f32 = 0,
    seed: u64 = 12345,
};

pub const Stats = struct {
    prefill_tok_s: ?f64 = null,
    decode_tok_s: ?f64 = null,
    current_tok_s: ?f64 = null,
    last_prefill_ms: ?f64 = null,
    last_decode_ms: ?f64 = null,
    turn_tokens: usize = 0,
    total_prompt: usize = 0,
    total_generated: usize = 0,
    turns: usize = 0,
    context_used: usize = 0,
    context_max: usize = 0,
    spec_rounds: usize = 0,
    spec_proposed: usize = 0,
    spec_accepted: usize = 0,
    elapsed_s: f64 = 0,
    live_elapsed_s: f64 = 0,
    spark: []const ?f64 = &.{},
    max_tokens: usize = 0,
    total_generated_last: usize = 0,
};

/// 跨帧保留的对话滚动状态。渲染时若总行数因流式输出增长，
/// 已上滚的视口会自动补上增量，保持当前顶行不被新输出推走。
pub const ScrollState = struct {
    scroll: usize = 0,
    total: usize = 0,
};

pub const Scene = struct {
    model_name: []const u8 = "",
    model_path: []const u8 = "",
    arch: []const u8 = "",
    backend: []const u8 = "",
    device: []const u8 = "",
    layers: ?u64 = null,
    hidden: ?u64 = null,
    adapter: ?[]const u8 = null,
    state: State = .loading,
    status: ?[]const u8 = null,
    status_is_error: bool = false,
    sampling: Sampling = .{},
    stats: Stats = .{},
    entries: []const Entry = &.{},
    live_content: []const u8 = "",
    live_reasoning: []const u8 = "",
    live_tools: []const []const u8 = &.{},
    input: []const u8 = "",
    cursor: usize = 0,
    scroll: usize = 0,
    scroll_state: ?*ScrollState = null,
    show_help: bool = false,
    theme: Theme = .dark,
    glyphs: Glyphs = .{},
    color: bool = true,
    tick: usize = 0,
    view: View = .monitor,
    lang: Lang = .zh,
    hit_sink: ?*std.ArrayList(HitRegion) = null,
    hit_allocator: std.mem.Allocator = std.heap.page_allocator,
    /// 当前悬停命中的可点击项；对应区域以高亮样式绘制。
    hover: ?HoverTarget = null,
    live_reasoning_open: bool = false,
    live_tools_open: bool = false,
    last_prompt: ?[]const u8 = null,
    resources: Resources = .{},
    logs: []const LogEntry = &.{},
};

fn sBase(p: *const Palette) grid.Style {
    return .{ .fg = p.fg, .bg = p.panel };
}

fn sFg(p: *const Palette, c: grid.Color) grid.Style {
    return .{ .fg = c, .bg = p.panel };
}

fn sBold(p: *const Palette, c: grid.Color) grid.Style {
    return .{ .fg = c, .bg = p.panel, .bold = true };
}

fn putEllipsized(
    g: *grid.Grid,
    x: usize,
    y: usize,
    max_cols: usize,
    text: []const u8,
    style: grid.Style,
    ellipsis: []const u8,
) usize {
    if (width.utf8Width(text) <= max_cols) return g.putText(x, y, max_cols, text, style);
    if (max_cols == 0) return 0;
    const ew = width.utf8Width(ellipsis);
    if (max_cols <= ew) return g.putText(x, y, max_cols, ellipsis, style);
    const cut = width.truncateToWidth(g.allocator, text, max_cols - ew) catch return 0;
    defer g.allocator.free(cut);
    var cols = g.putText(x, y, max_cols, cut, style);
    cols += g.putText(x + cols, y, max_cols - cols, ellipsis, style);
    return cols;
}

fn putMiddleEllipsized(
    g: *grid.Grid,
    x: usize,
    y: usize,
    max_cols: usize,
    text: []const u8,
    style: grid.Style,
    ellipsis: []const u8,
) usize {
    const out = width.middleEllipsize(g.allocator, text, max_cols, ellipsis) catch return g.putText(x, y, max_cols, text, style);
    defer g.allocator.free(out);
    return g.putText(x, y, max_cols, out, style);
}

/// 按显示宽度折行：保留显式换行，尽量在 ASCII 空格处断行，中文按列宽断开。
pub fn wrapLines(allocator: std.mem.Allocator, text: []const u8, max_cols: usize) ![][]const u8 {
    var lines: std.ArrayList([]const u8) = .empty;
    errdefer {
        for (lines.items) |line| allocator.free(line);
        lines.deinit(allocator);
    }
    if (max_cols == 0) {
        try lines.append(allocator, try allocator.dupe(u8, ""));
        return lines.toOwnedSlice(allocator);
    }
    const clean = try std.mem.replaceOwned(u8, allocator, text, "\r\n", "\n");
    defer allocator.free(clean);
    const clean2 = try std.mem.replaceOwned(u8, allocator, clean, "\r", "");
    defer allocator.free(clean2);
    var it = std.mem.splitScalar(u8, clean2, '\n');
    while (it.next()) |para| {
        if (para.len == 0) {
            try lines.append(allocator, try allocator.dupe(u8, ""));
            continue;
        }
        var start: usize = 0;
        while (start < para.len) {
            var cols: usize = 0;
            var i = start;
            var last_space: ?usize = null;
            while (i < para.len) {
                const d = width.nextCluster(para, i);
                if (d.len == 0) break;
                if (cols + d.cols > max_cols) break;
                if (d.cp == ' ') last_space = i;
                cols += d.cols;
                i += d.len;
            }
            if (i >= para.len) {
                try lines.append(allocator, try allocator.dupe(u8, para[start..]));
                break;
            }
            var end = i;
            if (last_space) |sp| {
                if (sp > start) end = sp;
            }
            // 避免把宽字符的第二列切开；end 始终是码点边界。
            // 若单个字符宽度就超过 max_cols，也必须吃掉至少一个码点，否则死循环。
            if (end <= start) {
                const d = width.nextCluster(para, start);
                end = start + @max(d.len, 1);
            }
            try lines.append(allocator, try allocator.dupe(u8, para[start..end]));
            start = end;
            while (start < para.len and para[start] == ' ') start += 1;
        }
        if (para.len == 0) try lines.append(allocator, try allocator.dupe(u8, ""));
    }
    if (lines.items.len == 0) try lines.append(allocator, try allocator.dupe(u8, ""));
    return lines.toOwnedSlice(allocator);
}

fn codepointCount(s: []const u8) usize {
    var n: usize = 0;
    var i: usize = 0;
    while (i < s.len) {
        const d = width.decodeNext(s, i);
        if (d.len == 0) break;
        n += 1;
        i += d.len;
    }
    return n;
}

fn nthCodepoint(bytes: []const u8, n: usize) u21 {
    var i: usize = 0;
    var k: usize = 0;
    while (i < bytes.len) {
        const d = width.decodeNext(bytes, i);
        if (d.len == 0) break;
        if (k == n) return d.cp;
        k += 1;
        i += d.len;
    }
    return ' ';
}

pub fn sparkline(allocator: std.mem.Allocator, values: []const ?f64, max_cols: usize, glyphs: Glyphs) ![]u8 {
    var start: usize = 0;
    if (values.len > max_cols) start = values.len - max_cols;
    const slice = values[start..];
    var lo: f64 = std.math.inf(f64);
    var hi: f64 = -std.math.inf(f64);
    var valid: usize = 0;
    for (slice) |v| {
        if (v) |x| {
            if (!std.math.isFinite(x)) continue;
            lo = @min(lo, x);
            hi = @max(hi, x);
            valid += 1;
        }
    }
    if (valid == 0) return allocator.dupe(u8, "--");
    const ramp = glyphs.sparkRamp();
    const levels = codepointCount(ramp);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    for (slice) |v| {
        if (v) |x| {
            const idx: usize = if (hi <= lo)
                levels / 2
            else blk: {
                const f = (x - lo) / (hi - lo);
                const scaled = f * @as(f64, @floatFromInt(levels - 1));
                break :blk @min(levels - 1, @as(usize, @intFromFloat(@floor(scaled + 0.5))));
            };
            const cp = nthCodepoint(ramp, idx);
            var buf: [4]u8 = undefined;
            const n = std.unicode.utf8Encode(cp, &buf) catch 1;
            try out.appendSlice(allocator, buf[0..n]);
        } else {
            try out.append(allocator, ' ');
        }
    }
    return out.toOwnedSlice(allocator);
}

pub fn meter(allocator: std.mem.Allocator, value: f64, total: f64, max_cols: usize, glyphs: Glyphs) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    const frac: f64 = if (total <= 0) 0 else std.math.clamp(value / total, 0.0, 1.0);
    const full: usize = @intFromFloat(@floor(frac * @as(f64, @floatFromInt(max_cols)) + 0.5));
    var i: usize = 0;
    while (i < max_cols) : (i += 1) {
        try out.appendSlice(allocator, if (i < full) glyphs.meterFull() else glyphs.meterEmpty());
    }
    return out.toOwnedSlice(allocator);
}

fn fmtFloat(allocator: std.mem.Allocator, comptime fmt: []const u8, args: anytype) ![]u8 {
    return std.fmt.allocPrint(allocator, fmt, args);
}

fn fmtDuration(allocator: std.mem.Allocator, seconds: f64) ![]u8 {
    if (!std.math.isFinite(seconds) or seconds < 0) return allocator.dupe(u8, "--");
    if (seconds < 60) return fmtFloat(allocator, "{d:.1}s", .{seconds});
    return fmtFloat(allocator, "{d:.0}m{d:.0}s", .{ @floor(seconds / 60), @floor(@mod(seconds, 60)) });
}

fn fmtTokens(allocator: std.mem.Allocator, n: usize) ![]u8 {
    if (n < 1000) return fmtFloat(allocator, "{d}", .{n});
    if (n < 1_000_000) return fmtFloat(allocator, "{d:.1}K", .{@as(f64, @floatFromInt(n)) / 1000.0});
    return fmtFloat(allocator, "{d:.2}M", .{@as(f64, @floatFromInt(n)) / 1_000_000.0});
}

const Span = struct {
    start: usize,
    end: usize,
    style: grid.Style,
};

const VisualLine = struct {
    text: []const u8,
    style: grid.Style,
    spans: []Span = &.{},
    hit_action: ?HitAction = null,
    hit_index: usize = 0,
};

const CodeLang = enum { plain, generic, python, c, zig, js, rust, go, java, bash, sql, json, yaml };

const KW_PYTHON = [_][]const u8{
    "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class", "continue",
    "def", "del", "elif", "else", "except", "finally", "for", "from", "global", "if", "import", "in",
    "is", "lambda", "match", "case", "nonlocal", "not", "or", "pass", "raise", "return", "try",
    "while", "with", "yield", "self",
};
const KW_C = [_][]const u8{
    "auto", "bool", "break", "case", "char", "class", "const", "constexpr", "continue", "default",
    "delete", "do", "double", "else", "enum", "explicit", "extern", "false", "float", "for", "friend",
    "goto", "if", "inline", "int", "long", "namespace", "new", "noexcept", "nullptr", "NULL", "operator",
    "private", "protected", "public", "register", "restrict", "return", "short", "signed", "sizeof",
    "static", "struct", "switch", "template", "this", "throw", "true", "try", "typedef", "typename",
    "union", "unsigned", "using", "virtual", "void", "volatile", "while", "__global__", "__device__",
    "__shared__", "__host__", "__constant__", "__launch_bounds__", "uint", "uint8_t", "uint16_t",
    "uint32_t", "uint64_t", "int8_t", "int16_t", "int32_t", "int64_t", "size_t", "auto",
};
const KW_ZIG = [_][]const u8{
    "align", "allowzero", "and", "anyframe", "anytype", "asm", "async", "await", "break", "callconv",
    "catch", "comptime", "const", "continue", "defer", "else", "enum", "errdefer", "error", "export",
    "extern", "false", "fn", "for", "if", "inline", "noalias", "noinline", "null", "opaque", "or",
    "orelse", "packed", "pub", "return", "struct", "suspend", "switch", "test", "threadlocal", "true",
    "try", "undefined", "union", "unreachable", "var", "volatile", "while",
};
const KW_JS = [_][]const u8{
    "async", "await", "break", "case", "catch", "class", "const", "continue", "debugger", "default",
    "delete", "do", "else", "export", "extends", "false", "finally", "for", "from", "function", "if",
    "import", "in", "instanceof", "let", "new", "null", "of", "return", "static", "super", "switch",
    "this", "throw", "true", "try", "typeof", "undefined", "var", "void", "while", "with", "yield",
};
const KW_RUST = [_][]const u8{
    "Self", "as", "async", "await", "break", "const", "continue", "crate", "dyn", "else", "enum",
    "extern", "false", "fn", "for", "if", "impl", "in", "let", "loop", "match", "mod", "move", "mut",
    "pub", "ref", "return", "self", "static", "struct", "super", "trait", "true", "type", "unsafe",
    "use", "where", "while", "Some", "None", "Ok", "Err",
};
const KW_GO = [_][]const u8{
    "break", "case", "chan", "const", "continue", "default", "defer", "else", "fallthrough", "false",
    "for", "func", "go", "goto", "if", "import", "interface", "map", "nil", "package", "range",
    "return", "select", "struct", "switch", "true", "type", "var", "make", "new",
};
const KW_JAVA = [_][]const u8{
    "abstract", "assert", "boolean", "break", "byte", "case", "catch", "char", "class", "const",
    "continue", "default", "do", "double", "else", "enum", "extends", "false", "final", "finally",
    "float", "for", "if", "implements", "import", "instanceof", "int", "interface", "long", "native",
    "new", "null", "package", "private", "protected", "public", "return", "short", "static", "strictfp",
    "super", "switch", "synchronized", "this", "throw", "throws", "transient", "true", "try", "void",
    "volatile", "while",
};
const KW_BASH = [_][]const u8{
    "case", "declare", "do", "done", "elif", "else", "esac", "export", "fi", "for", "function", "if",
    "in", "local", "readonly", "return", "select", "then", "until", "while", "true", "false",
};
const KW_SQL = [_][]const u8{
    "all", "alter", "and", "as", "asc", "between", "by", "case", "create", "delete", "desc", "distinct",
    "drop", "else", "end", "from", "group", "having", "in", "index", "inner", "insert", "into", "is",
    "join", "left", "like", "limit", "not", "null", "offset", "on", "or", "order", "outer", "primary",
    "right", "select", "set", "table", "then", "union", "update", "values", "view", "when", "where",
};
const KW_COMMON = [_][]const u8{
    "break", "case", "catch", "class", "const", "continue", "def", "default", "else", "elif", "export",
    "false", "fn", "for", "from", "func", "function", "if", "import", "in", "let", "match", "new",
    "nil", "None", "null", "package", "pub", "return", "static", "struct", "switch", "then", "this",
    "true", "try", "type", "undefined", "var", "while",
};

fn wordIn(word: []const u8, list: []const []const u8) bool {
    for (list) |item| {
        if (std.mem.eql(u8, word, item)) return true;
    }
    return false;
}

fn parseCodeLang(info: []const u8) CodeLang {
    var end: usize = 0;
    while (end < info.len and info[end] != ' ' and info[end] != '\t' and info[end] != ',' and info[end] != '{') end += 1;
    const tok = info[0..end];
    if (tok.len == 0) return .generic;
    const pairs = [_]struct { name: []const u8, lang: CodeLang }{
        .{ .name = "python", .lang = .python }, .{ .name = "py", .lang = .python },
        .{ .name = "c", .lang = .c },          .{ .name = "h", .lang = .c },
        .{ .name = "cpp", .lang = .c },        .{ .name = "c++", .lang = .c },
        .{ .name = "cc", .lang = .c },         .{ .name = "cxx", .lang = .c },
        .{ .name = "cuda", .lang = .c },       .{ .name = "cu", .lang = .c },
        .{ .name = "zig", .lang = .zig },
        .{ .name = "js", .lang = .js },        .{ .name = "javascript", .lang = .js },
        .{ .name = "ts", .lang = .js },        .{ .name = "typescript", .lang = .js },
        .{ .name = "rust", .lang = .rust },    .{ .name = "rs", .lang = .rust },
        .{ .name = "go", .lang = .go },        .{ .name = "golang", .lang = .go },
        .{ .name = "java", .lang = .java },    .{ .name = "kotlin", .lang = .java },
        .{ .name = "bash", .lang = .bash },    .{ .name = "sh", .lang = .bash },
        .{ .name = "shell", .lang = .bash },   .{ .name = "zsh", .lang = .bash },
        .{ .name = "sql", .lang = .sql },
        .{ .name = "json", .lang = .json },
        .{ .name = "yaml", .lang = .yaml },    .{ .name = "yml", .lang = .yaml },
        .{ .name = "text", .lang = .plain },   .{ .name = "txt", .lang = .plain },
        .{ .name = "plain", .lang = .plain },  .{ .name = "markdown", .lang = .plain },
        .{ .name = "md", .lang = .plain },
    };
    for (pairs) |pair| {
        if (std.ascii.eqlIgnoreCase(tok, pair.name)) return pair.lang;
    }
    return .generic;
}

fn isCodeKeyword(lang: CodeLang, word: []const u8) bool {
    return switch (lang) {
        .python => wordIn(word, &KW_PYTHON),
        .c => wordIn(word, &KW_C),
        .zig => wordIn(word, &KW_ZIG),
        .js => wordIn(word, &KW_JS),
        .rust => wordIn(word, &KW_RUST),
        .go => wordIn(word, &KW_GO),
        .java => wordIn(word, &KW_JAVA),
        .bash => wordIn(word, &KW_BASH),
        .sql => wordIn(word, &KW_SQL),
        .json => wordIn(word, &.{ "true", "false", "null" }),
        .yaml => wordIn(word, &.{ "true", "false", "null", "yes", "no", "on", "off" }),
        .plain, .generic => wordIn(word, &KW_COMMON),
    };
}

fn addSpan(allocator: std.mem.Allocator, list: *std.ArrayList(Span), start: usize, end: usize, style: grid.Style) !void {
    if (end <= start) return;
    if (list.items.len > 0) {
        const last = &list.items[list.items.len - 1];
        if (last.end == start and last.style.eql(style)) {
            last.end = end;
            return;
        }
    }
    try list.append(allocator, .{ .start = start, .end = end, .style = style });
}

fn commentPrefix(line: []const u8, i: usize, lang: CodeLang) ?usize {
    const r = line[i..];
    if (r.len == 0) return null;
    switch (lang) {
        .python, .bash, .yaml => return if (r[0] == '#') 1 else null,
        .sql => {
            if (std.mem.startsWith(u8, r, "--")) return 2;
            return if (r[0] == '#') 1 else null;
        },
        .c, .zig, .js, .rust, .go, .java => return if (std.mem.startsWith(u8, r, "//")) 2 else null,
        .generic => {
            if (std.mem.startsWith(u8, r, "//")) return 2;
            return if (r[0] == '#') 1 else null;
        },
        else => return null,
    }
}

fn onlySpacePrefix(line: []const u8, end: usize) bool {
    for (line[0..end]) |c| {
        if (c != ' ' and c != '\t') return false;
    }
    return true;
}

fn isIdentStart(b: u8) bool {
    return (b >= 'a' and b <= 'z') or (b >= 'A' and b <= 'Z') or b == '_' or b == '$';
}
fn isIdentCont(b: u8) bool {
    return isIdentStart(b) or (b >= '0' and b <= '9');
}

fn highlightCodeLine(
    allocator: std.mem.Allocator,
    line: []const u8,
    lang: CodeLang,
    base: grid.Style,
    p: *const Palette,
) ![]Span {
    var spans: std.ArrayList(Span) = .empty;
    errdefer spans.deinit(allocator);
    if (line.len == 0 or lang == .plain) {
        spans.deinit(allocator);
        return &.{};
    }
    const kw_style = grid.Style{ .fg = p.violet, .bg = base.bg, .bold = true };
    const str_style = grid.Style{ .fg = p.accent, .bg = base.bg };
    const num_style = grid.Style{ .fg = p.warn, .bg = base.bg };
    const com_style = grid.Style{ .fg = p.mute, .bg = base.bg, .italic = true };
    const fn_style = grid.Style{ .fg = p.cyan, .bg = base.bg };
    const pre_style = grid.Style{ .fg = p.violet, .bg = base.bg };
    var i: usize = 0;
    while (i < line.len) {
        const b = line[i];
        if (lang == .c and b == '#' and onlySpacePrefix(line, i)) {
            try addSpan(allocator, &spans, i, line.len, pre_style);
            break;
        }
        if (commentPrefix(line, i, lang)) |clen| {
            try addSpan(allocator, &spans, i, line.len, com_style);
            _ = clen;
            break;
        }
        if (b == '"' or b == '\'' or (b == '`' and (lang == .js or lang == .go or lang == .bash))) {
            const triple = lang == .python and i + 3 <= line.len and line[i + 1] == b and line[i + 2] == b;
            var j: usize = if (triple) i + 3 else i + 1;
            if (triple) {
                var closed = false;
                while (j + 2 < line.len) : (j += 1) {
                    if (line[j] == b and line[j + 1] == b and line[j + 2] == b) {
                        j += 3;
                        closed = true;
                        break;
                    }
                }
                if (!closed) j = line.len;
            } else {
                while (j < line.len) {
                    if (line[j] == '\\' and j + 1 < line.len) {
                        j += 2;
                        continue;
                    }
                    if (line[j] == b) {
                        j += 1;
                        break;
                    }
                    j += 1;
                }
            }
            try addSpan(allocator, &spans, i, j, str_style);
            i = j;
            continue;
        }
        if (b >= '0' and b <= '9') {
            var j = i + 1;
            while (j < line.len and (isIdentCont(line[j]) or line[j] == '.')) j += 1;
            try addSpan(allocator, &spans, i, j, num_style);
            i = j;
            continue;
        }
        if (isIdentStart(b)) {
            var j = i + 1;
            while (j < line.len and isIdentCont(line[j])) j += 1;
            const word = line[i..j];
            var style = base;
            if (isCodeKeyword(lang, word)) {
                style = kw_style;
            } else {
                var k = j;
                while (k < line.len and (line[k] == ' ' or line[k] == '\t')) k += 1;
                if (k < line.len and line[k] == '(') style = fn_style;
            }
            try addSpan(allocator, &spans, i, j, style);
            i = j;
            continue;
        }
        // 非 ASCII 或其他符号按码点前进，保证 UTF-8 边界不被切开。
        const d = width.decodeNext(line, i);
        const n = if (d.len == 0) 1 else d.len;
        try addSpan(allocator, &spans, i, i + n, base);
        i += n;
    }
    return spans.toOwnedSlice(allocator);
}

fn inlineStyle(base: grid.Style, p: *const Palette, bold: bool, italic: bool, code: bool, strike: bool, link: bool) grid.Style {
    var s = base;
    if (bold) s.bold = true;
    if (italic) s.italic = true;
    if (strike) s.dim = true;
    if (code) {
        s.fg = p.cyan;
        s.bg = p.code_bg;
        s.bold = true;
        s.italic = false;
    } else if (link) {
        s.fg = p.cyan;
        s.underline = true;
    }
    return s;
}

const InlineText = struct {
    text: []u8,
    spans: []Span,
};

/// 解析行内 markdown：**粗体**、*斜体*、`代码`、~~删除线~~、[链接](url) 与反斜杠转义。
fn appendInlineMarkdown(
    allocator: std.mem.Allocator,
    text: []const u8,
    base: grid.Style,
    p: *const Palette,
) !InlineText {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var spans: std.ArrayList(Span) = .empty;
    errdefer spans.deinit(allocator);
    var bold = false;
    var italic = false;
    var strike = false;
    var i: usize = 0;
    while (i < text.len) {
        const b = text[i];
        if (b == '\\' and i + 1 < text.len and std.mem.indexOfScalar(u8, "\\`*_{}[]()#+-.!|>~", text[i + 1]) != null) {
            const start = out.items.len;
            try out.append(allocator, text[i + 1]);
            try addSpan(allocator, &spans, start, out.items.len, inlineStyle(base, p, bold, italic, false, strike, false));
            i += 2;
            continue;
        }
        if (b == '`') {
            var n: usize = 1;
            while (i + n < text.len and text[i + n] == '`') n += 1;
            const delim = text[i .. i + n];
            var close: ?usize = null;
            if (std.mem.indexOfPos(u8, text, i + n, delim)) |idx| close = idx;
            if (close) |cpos| {
                const inner = text[i + n .. cpos];
                const start = out.items.len;
                try out.appendSlice(allocator, inner);
                try addSpan(allocator, &spans, start, out.items.len, inlineStyle(base, p, bold, italic, true, strike, false));
                i = cpos + n;
                continue;
            }
        }
        if (b == '~' and i + 1 < text.len and text[i + 1] == '~') {
            if (strike or std.mem.indexOfPos(u8, text, i + 2, "~~") != null) {
                strike = !strike;
                i += 2;
                continue;
            }
        }
        if ((b == '*' or b == '_') and i + 1 < text.len and text[i + 1] == b) {
            const delim = text[i .. i + 2];
            if (bold or std.mem.indexOfPos(u8, text, i + 2, delim) != null) {
                bold = !bold;
                i += 2;
                continue;
            }
        }
        if (b == '*' or b == '_') {
            const prev_ident = i > 0 and (isIdentCont(text[i - 1]) or text[i - 1] >= 0x80);
            const next_space = i + 1 >= text.len or text[i + 1] == ' ' or text[i + 1] == '\t';
            const allow = if (italic) (!next_space or true) else (!next_space and !(b == '_' and prev_ident));
            if (allow and (italic or std.mem.indexOfPos(u8, text, i + 1, &[_]u8{b}) != null)) {
                italic = !italic;
                i += 1;
                continue;
            }
        }
        if (b == '[') {
            if (std.mem.indexOfPos(u8, text, i + 1, "](")) |mid| {
                if (std.mem.indexOfPos(u8, text, mid + 2, ")")) |close_p| {
                    const label = text[i + 1 .. mid];
                    const start = out.items.len;
                    try out.appendSlice(allocator, label);
                    try addSpan(allocator, &spans, start, out.items.len, inlineStyle(base, p, bold, italic, false, strike, true));
                    i = close_p + 1;
                    continue;
                }
            }
        }
        const d = width.decodeNext(text, i);
        const n = if (d.len == 0) 1 else d.len;
        const start = out.items.len;
        try out.appendSlice(allocator, text[i .. i + n]);
        try addSpan(allocator, &spans, start, out.items.len, inlineStyle(base, p, bold, italic, false, strike, false));
        i += n;
    }
    return .{ .text = try out.toOwnedSlice(allocator), .spans = try spans.toOwnedSlice(allocator) };
}

/// 按列宽折行带样式的文本，同时给每行加固定前缀（列表缩进、代码竖线、引用线）。
fn appendWrappedStyled(
    allocator: std.mem.Allocator,
    lines: *std.ArrayList(VisualLine),
    text: []const u8,
    spans: []const Span,
    base: grid.Style,
    first_prefix: []const u8,
    cont_prefix: []const u8,
    prefix_style: grid.Style,
    cols: usize,
    preserve_spaces: bool,
    hit_action: ?HitAction,
    hit_index: usize,
) !void {
    if (cols == 0) return;
    const first_pw = width.utf8Width(first_prefix);
    const cont_pw = width.utf8Width(cont_prefix);
    if (text.len == 0) {
        const out_spans: []Span = if (first_prefix.len > 0) blk: {
            const sp = try allocator.alloc(Span, 1);
            sp[0] = .{ .start = 0, .end = first_prefix.len, .style = prefix_style };
            break :blk sp;
        } else &.{};
        try lines.append(allocator, .{
            .text = try allocator.dupe(u8, first_prefix),
            .style = base,
            .spans = out_spans,
            .hit_action = hit_action,
            .hit_index = hit_index,
        });
        return;
    }
    var start: usize = 0;
    var first = true;
    while (start < text.len) {
        if (!preserve_spaces and !first) {
            while (start < text.len and text[start] == ' ') start += 1;
            if (start >= text.len) break;
        }
        const prefix = if (first) first_prefix else cont_prefix;
        const pw = if (first) first_pw else cont_pw;
        const avail = if (cols > pw) cols - pw else 1;
        var used: usize = 0;
        var i = start;
        var last_space: ?usize = null;
        while (i < text.len) {
            const d = width.nextCluster(text, i);
            if (d.len == 0) break;
            if (d.cp == '\n' or d.cp == '\r') break;
            if (used + d.cols > avail) break;
            if (d.cp == ' ') last_space = i;
            used += d.cols;
            i += d.len;
        }
        var end = i;
        if (i < text.len and !preserve_spaces) {
            if (last_space) |sp| {
                if (sp > start) end = sp;
            }
        }
        if (end <= start) {
            const d = width.nextCluster(text, start);
            end = start + @max(d.len, 1);
        }
        var trimmed_end = end;
        if (!preserve_spaces) {
            while (trimmed_end > start and text[trimmed_end - 1] == ' ') trimmed_end -= 1;
        }
        const chunk = text[start..trimmed_end];
        const line_text = try allocator.alloc(u8, prefix.len + chunk.len);
        @memcpy(line_text[0..prefix.len], prefix);
        @memcpy(line_text[prefix.len..], chunk);
        var count: usize = if (prefix.len > 0) 1 else 0;
        for (spans) |sp| {
            if (sp.end > start and sp.start < trimmed_end) count += 1;
        }
        var out_spans: []Span = &.{};
        if (count > 0) {
            out_spans = try allocator.alloc(Span, count);
            var k: usize = 0;
            if (prefix.len > 0) {
                out_spans[0] = .{ .start = 0, .end = prefix.len, .style = prefix_style };
                k = 1;
            }
            for (spans) |sp| {
                const a = @max(sp.start, start);
                const b = @min(sp.end, trimmed_end);
                if (a < b) {
                    out_spans[k] = .{ .start = prefix.len + (a - start), .end = prefix.len + (b - start), .style = sp.style };
                    k += 1;
                }
            }
        }
        try lines.append(allocator, .{
            .text = line_text,
            .style = base,
            .spans = out_spans,
            .hit_action = if (first) hit_action else null,
            .hit_index = hit_index,
        });
        start = end;
        first = false;
    }
}

fn appendPlainWrapped(
    allocator: std.mem.Allocator,
    lines: *std.ArrayList(VisualLine),
    text: []const u8,
    cols: usize,
    style: grid.Style,
) !void {
    const wrapped = try wrapLines(allocator, text, cols);
    defer allocator.free(wrapped);
    for (wrapped) |ln| try lines.append(allocator, .{ .text = ln, .style = style });
}

fn appendInlineLine(
    allocator: std.mem.Allocator,
    lines: *std.ArrayList(VisualLine),
    text: []const u8,
    base: grid.Style,
    p: *const Palette,
    first_prefix: []const u8,
    cont_prefix: []const u8,
    prefix_style: grid.Style,
    cols: usize,
    hit_action: ?HitAction,
    hit_index: usize,
) !void {
    const inl = try appendInlineMarkdown(allocator, text, base, p);
    defer {
        if (inl.text.len > 0) allocator.free(inl.text);
        if (inl.spans.len > 0) allocator.free(inl.spans);
    }
    try appendWrappedStyled(allocator, lines, inl.text, inl.spans, base, first_prefix, cont_prefix, prefix_style, cols, false, hit_action, hit_index);
}

const FenceInfo = struct { ch: u8, len: usize };

fn fenceInfo(trimmed: []const u8) ?FenceInfo {
    if (trimmed.len < 3) return null;
    const c = trimmed[0];
    if (c != '`' and c != '~') return null;
    var n: usize = 0;
    while (n < trimmed.len and trimmed[n] == c) n += 1;
    if (n < 3) return null;
    return .{ .ch = c, .len = n };
}

fn parseFenceLang(info: []const u8) CodeLang {
    var s = std.mem.trim(u8, info, " \t");
    if (s.len > 0 and s[0] == '{') {
        s = std.mem.trimStart(u8, s[1..], " .");
        var end: usize = 0;
        while (end < s.len and s[end] != '}' and s[end] != ' ' and s[end] != '\t' and s[end] != ',') end += 1;
        s = s[0..end];
    }
    return parseCodeLang(s);
}

fn langLabel(lang: CodeLang) []const u8 {
    return switch (lang) {
        .plain => "text",
        .generic => "code",
        .python => "python",
        .c => "c",
        .zig => "zig",
        .js => "javascript",
        .rust => "rust",
        .go => "go",
        .java => "java",
        .bash => "bash",
        .sql => "sql",
        .json => "json",
        .yaml => "yaml",
    };
}

fn headingLevel(trimmed: []const u8) ?usize {
    var n: usize = 0;
    while (n < trimmed.len and trimmed[n] == '#') n += 1;
    if (n == 0 or n > 6) return null;
    if (n < trimmed.len and trimmed[n] != ' ' and trimmed[n] != '\t') return null;
    return n;
}

fn isHorizontalRule(trimmed: []const u8) bool {
    if (trimmed.len == 0) return false;
    var marker: u8 = 0;
    var count: usize = 0;
    for (trimmed) |c| {
        if (c == ' ' or c == '\t') continue;
        if (c != '-' and c != '*' and c != '_') return false;
        if (marker == 0) marker = c;
        if (c != marker) return false;
        count += 1;
    }
    return count >= 3;
}

fn isTableSeparator(trimmed: []const u8) bool {
    if (trimmed.len == 0) return false;
    var has_dash = false;
    var has_pipe = false;
    for (trimmed) |c| {
        if (c == '-') {
            has_dash = true;
        } else if (c == '|') {
            has_pipe = true;
        } else if (c != ':' and c != ' ' and c != '\t' and c != '+') {
            return false;
        }
    }
    return has_dash and has_pipe;
}

fn tryAppendListLine(
    allocator: std.mem.Allocator,
    lines: *std.ArrayList(VisualLine),
    raw: []const u8,
    cols: usize,
    base: grid.Style,
    p: *const Palette,
) !bool {
    var sp: usize = 0;
    while (sp < raw.len and (raw[sp] == ' ' or raw[sp] == '\t')) sp += 1;
    if (sp >= raw.len) return false;
    const rest = raw[sp..];
    var prefix_buf: [96]u8 = undefined;
    var prefix_len: usize = 0;
    {
        var k: usize = 0;
        while (k < sp and prefix_len + 2 < prefix_buf.len) : (k += 1) {
            if (raw[k] == '\t') {
                prefix_buf[prefix_len] = ' ';
                prefix_buf[prefix_len + 1] = ' ';
                prefix_len += 2;
            } else {
                prefix_buf[prefix_len] = ' ';
                prefix_len += 1;
            }
        }
    }
    var text_start: usize = raw.len;

    var d: usize = 0;
    while (d < rest.len and rest[d] >= '0' and rest[d] <= '9') d += 1;
    if (d > 0 and d <= 4 and d < rest.len and (rest[d] == '.' or rest[d] == ')') and d + 1 < rest.len and (rest[d + 1] == ' ' or rest[d + 1] == '\t')) {
        if (prefix_len + d + 2 >= prefix_buf.len) return false;
        @memcpy(prefix_buf[prefix_len .. prefix_len + d + 1], rest[0 .. d + 1]);
        prefix_len += d + 1;
        prefix_buf[prefix_len] = ' ';
        prefix_len += 1;
        text_start = sp + d + 2;
    } else if (rest.len >= 2 and (rest[0] == '-' or rest[0] == '*' or rest[0] == '+') and (rest[1] == ' ' or rest[1] == '\t')) {
        var after = sp + 2;
        while (after < raw.len and (raw[after] == ' ' or raw[after] == '\t')) after += 1;
        // 任务列表：[ ] / [x]
        if (after + 4 <= raw.len and raw[after] == '[' and raw[after + 2] == ']' and (raw[after + 3] == ' ' or raw[after + 3] == '\t')) {
            const check = raw[after + 1] == 'x' or raw[after + 1] == 'X';
            if (prefix_len + 4 >= prefix_buf.len) return false;
            @memcpy(prefix_buf[prefix_len .. prefix_len + 4], if (check) "[x] " else "[ ] ");
            prefix_len += 4;
            text_start = after + 4;
        } else {
            if (prefix_len + 2 >= prefix_buf.len) return false;
            prefix_buf[prefix_len] = '-';
            prefix_buf[prefix_len + 1] = ' ';
            prefix_len += 2;
            text_start = sp + 2;
        }
    } else {
        return false;
    }
    while (text_start < raw.len and (raw[text_start] == ' ' or raw[text_start] == '\t')) text_start += 1;
    var cont_buf: [96]u8 = undefined;
    @memset(&cont_buf, ' ');
    // 用显示宽度生成等高缩进，保证折行后与首行正文对齐。
    const pwidth = @min(width.utf8Width(prefix_buf[0..prefix_len]), cont_buf.len);
    try appendInlineLine(
        allocator,
        lines,
        raw[text_start..],
        base,
        p,
        prefix_buf[0..prefix_len],
        cont_buf[0..pwidth],
        sBold(p, p.accent),
        cols,
        null,
        0,
    );
    return true;
}

fn splitTableCells(allocator: std.mem.Allocator, line: []const u8) ![][]const u8 {
    var cells: std.ArrayList([]const u8) = .empty;
    errdefer cells.deinit(allocator);
    var s = std.mem.trim(u8, line, " \t");
    if (s.len > 0 and s[0] == '|') s = s[1..];
    if (s.len > 0 and s[s.len - 1] == '|') s = s[0 .. s.len - 1];
    var it = std.mem.splitScalar(u8, s, '|');
    while (it.next()) |c| try cells.append(allocator, std.mem.trim(u8, c, " \t"));
    return cells.toOwnedSlice(allocator);
}

fn tableCellDisplayWidth(allocator: std.mem.Allocator, raw: []const u8, base: grid.Style, p: *const Palette) !usize {
    const inl = try appendInlineMarkdown(allocator, raw, base, p);
    defer {
        if (inl.text.len > 0) allocator.free(inl.text);
        if (inl.spans.len > 0) allocator.free(inl.spans);
    }
    return width.utf8Width(inl.text);
}

/// 解析单元格里的行内 markdown，按列宽截断并补齐空格；样式 span 随输出偏移平移。
fn appendTableCell(
    allocator: std.mem.Allocator,
    text: *std.ArrayList(u8),
    spans: *std.ArrayList(Span),
    raw: []const u8,
    cbase: grid.Style,
    limit: usize,
    p: *const Palette,
) !void {
    const inl = try appendInlineMarkdown(allocator, raw, cbase, p);
    defer {
        if (inl.text.len > 0) allocator.free(inl.text);
        if (inl.spans.len > 0) allocator.free(inl.spans);
    }
    var used: usize = 0;
    var bi: usize = 0;
    while (bi < inl.text.len) {
        const c = width.nextCluster(inl.text, bi);
        if (c.len == 0) break;
        if (used + c.cols > limit) break;
        const pos = text.items.len;
        try text.appendSlice(allocator, inl.text[bi .. bi + c.len]);
        for (inl.spans) |sp| {
            const a = @max(sp.start, bi);
            const b = @min(sp.end, bi + c.len);
            if (a < b) try addSpan(allocator, spans, pos + (a - bi), pos + (b - bi), sp.style);
        }
        used += c.cols;
        bi += c.len;
    }
    while (used < limit) : (used += 1) {
        const pos = text.items.len;
        try text.append(allocator, ' ');
        try addSpan(allocator, spans, pos, pos + 1, cbase);
    }
}

fn appendTable(
    allocator: std.mem.Allocator,
    lines: *std.ArrayList(VisualLine),
    raw_rows: []const []const u8,
    cols: usize,
    base: grid.Style,
    p: *const Palette,
) !void {
    var rows: std.ArrayList([][]const u8) = .empty;
    defer {
        for (rows.items) |cells| {
            for (cells) |c| {
                if (c.len > 0) allocator.free(c);
            }
            if (cells.len > 0) allocator.free(cells);
        }
        rows.deinit(allocator);
    }
    var max_cols: usize = 0;
    for (raw_rows) |rr| {
        var cells = try splitTableCells(allocator, rr);
        // splitTableCells 的切片指向行文本，转存为独立内存以便统一释放。
        for (cells, 0..) |c, ci| {
            if (c.len > 0) cells[ci] = try allocator.dupe(u8, c);
        }
        try rows.append(allocator, cells);
        max_cols = @max(max_cols, cells.len);
    }
    if (rows.items.len == 0 or max_cols == 0) return;
    var col_w: std.ArrayList(usize) = .empty;
    defer col_w.deinit(allocator);
    for (0..max_cols) |_| try col_w.append(allocator, 1);
    // 列宽按渲染后的显示宽度计算（去掉 markdown 标记，emoji 按终端列数）；分隔行不参与。
    for (rows.items, 0..) |cells, ri| {
        if (ri == 1) continue;
        for (cells, 0..) |c, ci| {
            const w = try tableCellDisplayWidth(allocator, c, base, p);
            col_w.items[ci] = @min(@max(col_w.items[ci], w), 28);
        }
    }
    // 总宽超出时优先压缩最宽列（含左右外框与单元格内边距）。
    const sep_w: usize = (if (max_cols > 1) (max_cols - 1) * 3 else 0) + 4;
    while (true) {
        var total: usize = sep_w;
        for (col_w.items) |w| total += w;
        if (total <= cols) break;
        var widest: usize = 0;
        for (col_w.items, 0..) |w, ci| {
            if (w > col_w.items[widest]) widest = ci;
        }
        if (col_w.items[widest] <= 3) break;
        col_w.items[widest] -= 1;
    }
    const border_style = sFg(p, p.rule);
    const appendBorder = struct {
        fn call(a: std.mem.Allocator, out: *std.ArrayList(u8), col_ws: []const usize, left: []const u8, mid: []const u8, right: []const u8) !void {
            try out.appendSlice(a, left);
            for (col_ws, 0..) |w, ci| {
                if (ci > 0) try out.appendSlice(a, mid);
                for (0..w + 2) |_| try out.appendSlice(a, "─");
            }
            try out.appendSlice(a, right);
        }
    }.call;
    if (rows.items.len > 0) {
        var top: std.ArrayList(u8) = .empty;
        defer top.deinit(allocator);
        try appendBorder(allocator, &top, col_w.items, "╭", "┬", "╮");
        try lines.append(allocator, .{ .text = try top.toOwnedSlice(allocator), .style = border_style });
    }
    for (rows.items, 0..) |cells, ri| {
        if (ri == 1) {
            var rule: std.ArrayList(u8) = .empty;
            defer rule.deinit(allocator);
            try appendBorder(allocator, &rule, col_w.items, "├", "┼", "┤");
            try lines.append(allocator, .{ .text = try rule.toOwnedSlice(allocator), .style = border_style });
            continue;
        }
        const is_header = ri == 0;
        var text: std.ArrayList(u8) = .empty;
        defer text.deinit(allocator);
        var spans: std.ArrayList(Span) = .empty;
        defer spans.deinit(allocator);
        {
            const start = text.items.len;
            try text.appendSlice(allocator, "│ ");
            try addSpan(allocator, &spans, start, text.items.len, border_style);
        }
        for (0..max_cols) |ci| {
            if (ci > 0) {
                const start = text.items.len;
                try text.appendSlice(allocator, " │ ");
                try addSpan(allocator, &spans, start, text.items.len, border_style);
            }
            const cell = if (ci < cells.len) cells[ci] else "";
            var cbase = base;
            if (is_header) {
                cbase.bold = true;
                cbase.fg = p.accent;
            }
            try appendTableCell(allocator, &text, &spans, cell, cbase, col_w.items[ci], p);
        }
        {
            const start = text.items.len;
            try text.appendSlice(allocator, " │");
            try addSpan(allocator, &spans, start, text.items.len, border_style);
        }
        const owned_text = try allocator.dupe(u8, text.items);
        const owned_spans: []Span = if (spans.items.len == 0) &.{} else try spans.toOwnedSlice(allocator);
        try lines.append(allocator, .{ .text = owned_text, .style = base, .spans = owned_spans });
    }
    if (rows.items.len > 0) {
        var bottom: std.ArrayList(u8) = .empty;
        defer bottom.deinit(allocator);
        try appendBorder(allocator, &bottom, col_w.items, "╰", "┴", "╯");
        try lines.append(allocator, .{ .text = try bottom.toOwnedSlice(allocator), .style = border_style });
    }
}

/// 按显式换行拆分并渲染 markdown：标题、列表、引用、表格、分割线、行内样式与围栏代码高亮。
fn appendContentLines(
    allocator: std.mem.Allocator,
    lines: *std.ArrayList(VisualLine),
    text: []const u8,
    cols: usize,
    base: grid.Style,
    p: *const Palette,
) !void {
    if (cols == 0) {
        try lines.append(allocator, .{ .text = try allocator.dupe(u8, ""), .style = base });
        return;
    }
    var raw_lines: std.ArrayList([]const u8) = .empty;
    defer raw_lines.deinit(allocator);
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |raw| try raw_lines.append(allocator, std.mem.trimEnd(u8, raw, "\r"));
    const all = raw_lines.items;

    var in_code = false;
    var code_lang: CodeLang = .generic;
    var fence_ch: u8 = '`';
    var fence_len: usize = 3;
    const code_base = grid.Style{ .fg = p.fg, .bg = p.code_bg };
    const gutter_style = grid.Style{ .fg = p.rule, .bg = p.code_bg };
    var i: usize = 0;
    while (i < all.len) : (i += 1) {
        const raw = all[i];
        const lt = std.mem.trimStart(u8, raw, " \t");
        if (in_code) {
            var close = false;
            if (lt.len >= fence_len and lt[0] == fence_ch) {
                var n: usize = 0;
                while (n < lt.len and lt[n] == fence_ch) n += 1;
                if (n >= fence_len and std.mem.trim(u8, lt[n..], " \t").len == 0) close = true;
            }
            if (close) {
                in_code = false;
                try appendWrappedStyled(allocator, lines, "", &.{}, gutter_style, "  ╰─", "  ╰─", gutter_style, cols, true, null, 0);
                continue;
            }
            const spans = try highlightCodeLine(allocator, raw, code_lang, code_base, p);
            defer if (spans.len > 0) allocator.free(spans);
            try appendWrappedStyled(allocator, lines, raw, spans, code_base, "  │ ", "  │ ", gutter_style, cols, true, null, 0);
            continue;
        }
        if (fenceInfo(lt)) |fi| {
            in_code = true;
            fence_ch = fi.ch;
            fence_len = fi.len;
            code_lang = parseFenceLang(std.mem.trim(u8, lt[fi.len..], " \t"));
            var header: std.ArrayList(u8) = .empty;
            defer header.deinit(allocator);
            try header.appendSlice(allocator, "  ╭─ ");
            try header.appendSlice(allocator, langLabel(code_lang));
            try header.append(allocator, ' ');
            var k = width.utf8Width(header.items);
            while (k + 1 < cols and k < 72) : (k += 1) try header.appendSlice(allocator, "─");
            try lines.append(allocator, .{ .text = try header.toOwnedSlice(allocator), .style = gutter_style });
            continue;
        }
        if (lt.len == 0) {
            if (i > 0 and all[i - 1].len == 0) continue;
            try lines.append(allocator, .{ .text = try allocator.dupe(u8, ""), .style = base });
            continue;
        }
        if (isHorizontalRule(lt)) {
            const n = @min(cols, 60);
            const rule = try allocator.alloc(u8, n * "─".len);
            var k: usize = 0;
            while (k < n) : (k += 1) @memcpy(rule[k * "─".len .. (k + 1) * "─".len], "─");
            try lines.append(allocator, .{ .text = rule, .style = sFg(p, p.rule) });
            continue;
        }
        if (headingLevel(lt)) |level| {
            const content = std.mem.trimStart(u8, lt[level..], " \t");
            var hbase = base;
            hbase.bold = true;
            hbase.fg = if (level == 1) p.accent else if (level == 2) p.cyan else p.fg;
            const prefix: []const u8 = if (level <= 2) "▌ " else "";
            try appendInlineLine(allocator, lines, content, hbase, p, prefix, "  ", sBold(p, p.accent), cols, null, 0);
            continue;
        }
        if (std.mem.indexOfScalar(u8, raw, '|') != null and i + 1 < all.len and isTableSeparator(std.mem.trim(u8, all[i + 1], " \t"))) {
            var end = i + 2;
            while (end < all.len and std.mem.indexOfScalar(u8, all[end], '|') != null) end += 1;
            try appendTable(allocator, lines, all[i..end], cols, base, p);
            i = end - 1;
            continue;
        }
        if (lt[0] == '>') {
            var prefix: std.ArrayList(u8) = .empty;
            defer prefix.deinit(allocator);
            var rest = lt;
            while (rest.len > 0 and rest[0] == '>') {
                try prefix.appendSlice(allocator, "│ ");
                rest = std.mem.trimStart(u8, rest[1..], " \t");
            }
            var cont: std.ArrayList(u8) = .empty;
            defer cont.deinit(allocator);
            const pw = width.utf8Width(prefix.items);
            for (0..pw) |_| try cont.append(allocator, ' ');
            var qbase = base;
            qbase.italic = true;
            qbase.fg = p.mute;
            try appendInlineLine(allocator, lines, rest, qbase, p, prefix.items, cont.items, sFg(p, p.rule), cols, null, 0);
            continue;
        }
        if (try tryAppendListLine(allocator, lines, raw, cols, base, p)) continue;
        try appendInlineLine(allocator, lines, lt, base, p, "", "", base, cols, null, 0);
    }
}

fn freeVisualLine(allocator: std.mem.Allocator, ln: VisualLine) void {
    allocator.free(ln.text);
    if (ln.spans.len > 0) allocator.free(ln.spans);
}

fn drawVisualLine(g: *grid.Grid, x: usize, y: usize, max_cols: usize, ln: VisualLine) usize {
    if (ln.spans.len == 0) return g.putText(x, y, max_cols, ln.text, ln.style);
    var cols: usize = 0;
    for (ln.spans) |sp| {
        if (cols >= max_cols) break;
        if (sp.start >= ln.text.len) break;
        const end = @min(sp.end, ln.text.len);
        if (end <= sp.start) continue;
        const used = g.putText(x + cols, y, max_cols - cols, ln.text[sp.start..end], sp.style);
        cols += used;
    }
    return cols;
}

const PanelLine = struct {
    a: []const u8,
    a_style: grid.Style,
    b: []const u8 = "",
    b_style: grid.Style = .{},
};

fn countTextLines(s: []const u8) usize {
    var n: usize = 1;
    for (s) |c| {
        if (c == '\n') n += 1;
    }
    return n;
}

fn appendCollapseHeader(
    allocator: std.mem.Allocator,
    lines: *std.ArrayList(VisualLine),
    cols: usize,
    text: []const u8,
    style: grid.Style,
    action: HitAction,
    index: usize,
    p: *const Palette,
    ell: []const u8,
    hover: ?HoverTarget,
) !void {
    // 悬停时加粗、下划线并把底色提亮到 hover_bg（仅略亮于 sel），
    // 提示该行可点击展开/收起。
    var s = style;
    if (hover != null and hover.?.action == action and hover.?.index == index) {
        s = .{ .fg = s.fg, .bg = p.hover_bg, .bold = true, .underline = true };
    }
    const fitted = try width.ellipsize(allocator, text, cols, ell);
    defer allocator.free(fitted);
    try lines.append(allocator, .{
        .text = try allocator.dupe(u8, fitted),
        .style = s,
        .hit_action = action,
        .hit_index = index,
    });
}

fn appendToolLines(
    allocator: std.mem.Allocator,
    lines: *std.ArrayList(VisualLine),
    tools: []const []const u8,
    cols: usize,
    p: *const Palette,
) !void {
    const content_cols = if (cols > 4) cols - 4 else cols;
    for (tools) |tool| {
        const wrapped = try wrapLines(allocator, tool, content_cols);
        defer freeLines(allocator, wrapped);
        for (wrapped, 0..) |ln, k| {
            const pref = try std.mem.concat(allocator, u8, &.{ if (k == 0) "  > " else "    ", ln });
            try lines.append(allocator, .{ .text = pref, .style = sFg(p, p.warn) });
        }
    }
}

fn buildTranscript(
    allocator: std.mem.Allocator,
    scene: Scene,
    cols: usize,
    p: *const Palette,
    g: Glyphs,
) !std.ArrayList(VisualLine) {
    var lines: std.ArrayList(VisualLine) = .empty;
    const base = sBase(p);
    const streaming = scene.state == .prefilling or scene.state == .generating;

    // 生成期间只展示当前轮：请求固定在上方，下方是实时输出；完成后回到完整历史。
    if (!streaming) {
    for (scene.entries, 0..) |entry, idx| {
        if (idx > 0) try lines.append(allocator, .{ .text = try allocator.dupe(u8, ""), .style = base });
        if (entry.notice) {
            const wrapped = try wrapLines(allocator, entry.content, cols);
            defer freeLines(allocator, wrapped);
            const style = if (entry.role == .err) sFg(p, p.bad) else sFg(p, p.mute);
            for (wrapped) |ln| try lines.append(allocator, .{ .text = try allocator.dupe(u8, ln), .style = style });
            continue;
        }
        const header_style = switch (entry.role) {
            .user => sBold(p, p.accent),
            .assistant => sBold(p, p.cyan),
            .system => sBold(p, p.warn),
            .err => sBold(p, p.bad),
        };
        const header_text: []const u8 = switch (entry.role) {
            .user => try fmtFloat(allocator, "{s} {s}", .{ g.arrow(), tr(scene.lang, "你", "YOU") }),
            .assistant => try fmtFloat(allocator, "{s} WUKONG", .{g.bullet()}),
            .system => try fmtFloat(allocator, "{s} {s}", .{ g.dot(), tr(scene.lang, "系统", "SYSTEM") }),
            .err => try allocator.dupe(u8, tr(scene.lang, "! 错误", "! ERROR")),
        };
        try lines.append(allocator, .{ .text = header_text, .style = header_style });
        if (entry.reasoning.len > 0) {
            const rlines = countTextLines(entry.reasoning);
            const mark = if (entry.reasoning_open) g.triOpen() else g.triClosed();
            const line_unit = tr(scene.lang, "行", if (rlines == 1) "line" else "lines");
            const head = try fmtFloat(allocator, "{s} {s}  {s}  {d} {s}", .{
                mark, tr(scene.lang, "思考", "Thinking"), g.dot(), rlines, line_unit,
            });
            const hstyle = if (entry.reasoning_open) sBold(p, p.mute) else sFg(p, p.mute);
            try appendCollapseHeader(allocator, &lines, cols, head, hstyle, .toggle_reasoning, idx, p, g.ellipsis(), scene.hover);
            if (entry.reasoning_open) {
                const rstyle = grid.Style{ .fg = p.mute, .bg = p.panel, .italic = true };
                try appendContentLines(allocator, &lines, entry.reasoning, cols, rstyle, p);
            }
        }
        if (entry.content.len > 0) {
            const style = if (entry.role == .err) sFg(p, p.bad) else base;
            if (entry.role == .err) {
                try appendPlainWrapped(allocator, &lines, entry.content, cols, style);
            } else {
                try appendContentLines(allocator, &lines, entry.content, cols, style, p);
            }
        }
        if (entry.tool_lines.len > 0) {
            const mark = if (entry.tools_open) g.triOpen() else g.triClosed();
            const call_unit = tr(scene.lang, "次调用", if (entry.tool_lines.len == 1) "call" else "calls");
            const head = try fmtFloat(allocator, "{s} {s}  {s}  {d} {s}", .{
                mark, tr(scene.lang, "工具", "Tools"), g.dot(), entry.tool_lines.len, call_unit,
            });
            const hstyle = if (entry.tools_open) sBold(p, p.warn) else sFg(p, p.warn);
            try appendCollapseHeader(allocator, &lines, cols, head, hstyle, .toggle_tools, idx, p, g.ellipsis(), scene.hover);
            if (entry.tools_open) try appendToolLines(allocator, &lines, entry.tool_lines, cols, p);
        }
        if (entry.meta) |m| {
            const wrapped = try wrapLines(allocator, m, cols);
            defer freeLines(allocator, wrapped);
            for (wrapped) |ln| try lines.append(allocator, .{ .text = try allocator.dupe(u8, ln), .style = sFg(p, p.mute) });
        }
    }
    }

    // 流式中的助手消息
    if (streaming) {
        const tick = scene.tick;
        const head = switch (scene.state) {
            .prefilling => try fmtFloat(allocator, "{s} {s} WUKONG  {s} {s}  {d:.1}s", .{ g.spinner(tick), g.bullet(), g.dot(), tr(scene.lang, "正在读取提示词", "reading prompt"), scene.stats.live_elapsed_s }),
            .generating => if (scene.stats.current_tok_s) |tps|
                try fmtFloat(allocator, "{s} {s} WUKONG  {s} {s}  {d:.1}s  {s} {d:.1} tok/s", .{ g.spinner(tick), g.bullet(), g.dot(), tr(scene.lang, "正在生成", "generating"), scene.stats.live_elapsed_s, g.dot(), tps })
            else
                try fmtFloat(allocator, "{s} {s} WUKONG  {s} {s}  {d:.1}s", .{ g.spinner(tick), g.bullet(), g.dot(), tr(scene.lang, "正在生成", "generating"), scene.stats.live_elapsed_s }),
            else => try allocator.dupe(u8, ""),
        };
        try lines.append(allocator, .{ .text = head, .style = sBold(p, p.cyan) });
        if (scene.live_reasoning.len > 0) {
            const rlines = countTextLines(scene.live_reasoning);
            const mark = if (scene.live_reasoning_open) g.triOpen() else g.triClosed();
            const line_unit = tr(scene.lang, "行", if (rlines == 1) "line" else "lines");
            const rhead = try fmtFloat(allocator, "{s} {s}  {s}  {s}  {d} {s}", .{
                mark, tr(scene.lang, "思考", "Thinking"), g.spinner(tick), g.dot(), rlines, line_unit,
            });
            const hstyle = if (scene.live_reasoning_open) sBold(p, p.mute) else sFg(p, p.mute);
            try appendCollapseHeader(allocator, &lines, cols, rhead, hstyle, .toggle_reasoning, live_hit_index, p, g.ellipsis(), scene.hover);
            if (scene.live_reasoning_open) {
                const rstyle = grid.Style{ .fg = p.mute, .bg = p.panel, .italic = true };
                try appendContentLines(allocator, &lines, scene.live_reasoning, cols, rstyle, p);
            }
        }
        if (scene.live_content.len > 0) {
            try appendContentLines(allocator, &lines, scene.live_content, cols, base, p);
        } else if (!scene.live_reasoning_open) {
            try lines.append(allocator, .{ .text = try allocator.dupe(u8, ""), .style = base });
        }
        if (scene.live_tools.len > 0) {
            const mark = if (scene.live_tools_open) g.triOpen() else g.triClosed();
            const call_unit = tr(scene.lang, "次调用", if (scene.live_tools.len == 1) "call" else "calls");
            const thead = try fmtFloat(allocator, "{s} {s}  {s}  {d} {s}", .{
                mark, tr(scene.lang, "工具", "Tools"), g.dot(), scene.live_tools.len, call_unit,
            });
            const thstyle = if (scene.live_tools_open) sBold(p, p.warn) else sFg(p, p.warn);
            try appendCollapseHeader(allocator, &lines, cols, thead, thstyle, .toggle_tools, live_hit_index, p, g.ellipsis(), scene.hover);
            if (scene.live_tools_open) try appendToolLines(allocator, &lines, scene.live_tools, cols, p);
        }
    }

    if (lines.items.len == 0 and scene.state == .idle) {
        // 所有 VisualLine.text 都由调用方 allocator 拥有并在清理时 free，
        // 因此这里也要复制，不能直接引用只读字符串字面量。
        try lines.append(allocator, .{ .text = try allocator.dupe(u8, tr(scene.lang, "开始对话", "Start a conversation")), .style = sBold(p, p.accent) });
        try lines.append(allocator, .{ .text = try allocator.dupe(u8, ""), .style = base });
        try lines.append(allocator, .{ .text = try allocator.dupe(u8, tr(scene.lang, "在下方输入消息并按 Enter 发送。", "Type a message below and press Enter.")), .style = sFg(p, p.mute) });
        try lines.append(allocator, .{ .text = try allocator.dupe(u8, tr(scene.lang, "/help 查看命令和快捷键。", "/help lists commands and keys.")), .style = sFg(p, p.mute) });
    }
    return lines;
}

fn freeLines(allocator: std.mem.Allocator, lines: [][]const u8) void {
    for (lines) |line| allocator.free(line);
    allocator.free(lines);
}

fn drawPanel(
    g: *grid.Grid,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    title: ?[]const u8,
    p: *const Palette,
    glyphs: Glyphs,
    border_color: grid.Color,
) void {
    if (w < 2 or h < 2) return;
    g.fillRect(x, y, w, h, sBase(p));
    g.drawBox(x, y, w, h, title, .{ .fg = border_color, .bg = p.panel }, sBold(p, p.accent), glyphs.box());
}

fn drawPanelLines(g: *grid.Grid, x: usize, y: usize, w: usize, h: usize, lines: []const PanelLine) void {
    if (w == 0 or h == 0) return;
    for (lines, 0..) |ln, i| {
        if (i >= h) break;
        var cols = g.putText(x, y + i, w, ln.a, ln.a_style);
        if (ln.b.len > 0 and cols < w) {
            cols += g.putText(x + cols, y + i, w - cols, ln.b, ln.b_style);
        }
    }
}

fn resolveChatScroll(scene: Scene, total: usize, visible: usize) usize {
    const max_scroll = if (total > visible) total - visible else 0;
    var scroll = if (scene.scroll_state) |st| st.scroll else scene.scroll;
    if (scene.scroll_state) |st| {
        if (st.total != 0 and total > st.total and scroll > 0) {
            scroll +|= total - st.total;
        }
        scroll = @min(scroll, max_scroll);
        st.total = total;
        st.scroll = scroll;
    } else {
        scroll = @min(scroll, max_scroll);
    }
    return scroll;
}

/// 生成期间固定在对话区顶部的最近一次用户输入：最多两行，超长时末尾省略。
fn buildPinnedPromptLines(
    allocator: std.mem.Allocator,
    prompt: []const u8,
    cols: usize,
    p: *const Palette,
    glyphs: Glyphs,
    lang: Lang,
) !std.ArrayList(VisualLine) {
    var lines: std.ArrayList(VisualLine) = .empty;
    const base = sBase(p);
    const prefix = try std.fmt.allocPrint(allocator, "{s}  ", .{tr(lang, "你", "YOU")});
    defer allocator.free(prefix);
    const pw = width.utf8Width(prefix);
    var cont_buf: [32]u8 = undefined;
    @memset(&cont_buf, ' ');
    const cont = cont_buf[0..@min(pw, cont_buf.len)];
    const content_cols = if (cols > pw) cols - pw else 1;
    const wrapped = try wrapLines(allocator, prompt, content_cols);
    defer freeLines(allocator, wrapped);
    const take = @min(wrapped.len, 2);
    for (0..take) |i| {
        var text_slice = wrapped[i];
        var ell_owned: ?[]u8 = null;
        defer if (ell_owned) |e| allocator.free(e);
        if (i + 1 == take and wrapped.len > take) {
            ell_owned = try width.ellipsize(allocator, text_slice, content_cols, glyphs.ellipsis());
            text_slice = ell_owned.?;
        }
        const pref = if (i == 0) prefix else cont;
        const line_text = try std.mem.concat(allocator, u8, &.{ pref, text_slice });
        const spans = try allocator.alloc(Span, 2);
        spans[0] = .{ .start = 0, .end = pref.len, .style = sBold(p, p.accent) };
        spans[1] = .{ .start = pref.len, .end = line_text.len, .style = base };
        try lines.append(allocator, .{ .text = line_text, .style = base, .spans = spans });
    }
    return lines;
}

fn drawChatPanel(
    allocator: std.mem.Allocator,
    g: *grid.Grid,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    scene: Scene,
    p: *const Palette,
    glyphs: Glyphs,
    compact_extra: ?[]const u8,
) !void {
    const chat_ix = x + 2;
    const chat_iy = y + 1;
    const chat_iw = if (w > 4) w - 4 else 0;
    const chat_ih = if (h > 2) h - 2 else 0;
    if (chat_iw == 0 or chat_ih == 0) {
        const title = if (compact_extra) |extra|
            try fmtFloat(allocator, "{s}{s}", .{ tr(scene.lang, "对话", "CHAT"), extra })
        else
            tr(scene.lang, "对话", "CHAT");
        drawPanel(g, x, y, w, h, title, p, glyphs, p.rule);
        return;
    }
    const busy = scene.state == .prefilling or scene.state == .generating;
    var pin_lines: ?std.ArrayList(VisualLine) = null;
    defer if (pin_lines) |*pl| {
        for (pl.items) |ln| freeVisualLine(allocator, ln);
        pl.deinit(allocator);
    };
    var pin_h: usize = 0;
    if (busy and scene.last_prompt != null and scene.last_prompt.?.len > 0 and chat_ih >= 4) {
        var pl = try buildPinnedPromptLines(allocator, scene.last_prompt.?, chat_iw, p, glyphs, scene.lang);
        const need = pl.items.len + 1;
        if (chat_ih > need + 1) {
            pin_lines = pl;
            pin_h = need;
        } else {
            for (pl.items) |ln| freeVisualLine(allocator, ln);
            pl.deinit(allocator);
        }
    }
    const body_y = chat_iy + pin_h;
    const body_h = if (chat_ih > pin_h) chat_ih - pin_h else 0;

    var lines = try buildTranscript(allocator, scene, chat_iw, p, glyphs);
    defer {
        for (lines.items) |ln| freeVisualLine(allocator, ln);
        lines.deinit(allocator);
    }
    const total = lines.items.len;
    const scroll = resolveChatScroll(scene, total, body_h);
    const suffix: []const u8 = if (scroll > 0)
        try fmtFloat(allocator, "  {s} {d}", .{ glyphs.updown(), scroll })
    else
        "";
    const title = if (compact_extra) |extra|
        try fmtFloat(allocator, "{s}{s}{s}", .{ tr(scene.lang, "对话", "CHAT"), extra, suffix })
    else
        try fmtFloat(allocator, "{s}{s}", .{ tr(scene.lang, "对话", "CHAT"), suffix });
    drawPanel(g, x, y, w, h, title, p, glyphs, p.rule);
    if (pin_lines) |pl| {
        for (pl.items, 0..) |ln, k| _ = drawVisualLine(g, chat_ix, chat_iy + k, chat_iw, ln);
        const rule_ch = if (glyphs.unicode) "─" else "-";
        const rule_n = chat_iw;
        if (rule_n > 0) {
            const rule = try allocator.alloc(u8, rule_n * rule_ch.len);
            defer allocator.free(rule);
            var rk: usize = 0;
            while (rk < rule_n) : (rk += 1) @memcpy(rule[rk * rule_ch.len .. (rk + 1) * rule_ch.len], rule_ch);
            _ = g.putText(chat_ix, chat_iy + pl.items.len, chat_iw, rule, sFg(p, p.rule));
        }
    }
    if (body_h == 0) return;
    const start = if (total > body_h) total - body_h - scroll else 0;
    const count = @min(body_h, total - @min(start, total));
    var row: usize = 0;
    while (row < count) : (row += 1) {
        const ln = lines.items[start + row];
        _ = drawVisualLine(g, chat_ix, body_y + row, chat_iw, ln);
        if (ln.hit_action) |act| {
            if (scene.hit_sink) |sink| {
                sink.append(scene.hit_allocator, .{
                    .x = chat_ix,
                    .y = body_y + row,
                    .w = chat_iw,
                    .h = 1,
                    .action = act,
                    .index = ln.hit_index,
                }) catch {};
            }
        }
    }
}

fn addHit(scene: Scene, x: usize, y: usize, w: usize, h: usize, action: HitAction, index: usize) void {
    if (scene.hit_sink) |sink| {
        sink.append(scene.hit_allocator, .{ .x = x, .y = y, .w = w, .h = h, .action = action, .index = index }) catch {};
    }
}

fn freePanelLines(allocator: std.mem.Allocator, lines: []PanelLine) void {
    for (lines) |ln| {
        allocator.free(ln.a);
        if (ln.b.len > 0) allocator.free(ln.b);
    }
    allocator.free(lines);
}

fn stateLabel(scene: Scene) []const u8 {
    return switch (scene.state) {
        .loading => tr(scene.lang, "加载中", "LOADING"),
        .idle => tr(scene.lang, "就绪", "READY"),
        .prefilling => tr(scene.lang, "读取中", "READING"),
        .generating => tr(scene.lang, "生成中", "GENERATING"),
    };
}

fn pushKV(
    allocator: std.mem.Allocator,
    lines: *std.ArrayList(PanelLine),
    label: []const u8,
    value: []const u8,
    label_w: usize,
    max_val: usize,
    l_style: grid.Style,
    v_style: grid.Style,
    ell: []const u8,
) !void {
    const clipped = try width.ellipsize(allocator, value, max_val, ell);
    try lines.append(allocator, .{
        .a = try labelAlloc(allocator, label, label_w),
        .a_style = l_style,
        .b = clipped,
        .b_style = v_style,
    });
}

fn buildMonitorEngineLines(
    allocator: std.mem.Allocator,
    scene: Scene,
    cols: usize,
    p: *const Palette,
    glyphs: Glyphs,
) ![]PanelLine {
    const lbl = sFg(p, p.mute);
    const val = sBase(p);
    const label_w: usize = 9;
    const max_val: usize = if (cols > label_w) cols - label_w else 0;
    const ell = glyphs.ellipsis();
    var lines: std.ArrayList(PanelLine) = .empty;
    const lang = scene.lang;
    try pushKV(allocator, &lines, tr(lang, "模型", "Model"), scene.model_name, label_w, max_val, lbl, val, ell);

    var arch_text: []const u8 = scene.arch;
    var arch_owned: ?[]u8 = null;
    if (scene.layers) |l| {
        if (scene.hidden) |h|
            arch_owned = if (lang == .zh)
                try std.fmt.allocPrint(allocator, "{s}  {d} 层  隐藏 {d}", .{ scene.arch, l, h })
            else
                try std.fmt.allocPrint(allocator, "{s}  {d}L  hidden {d}", .{ scene.arch, l, h })
        else
            arch_owned = if (lang == .zh)
                try std.fmt.allocPrint(allocator, "{s}  {d} 层", .{ scene.arch, l })
            else
                try std.fmt.allocPrint(allocator, "{s}  {d}L", .{ scene.arch, l });
        arch_text = arch_owned.?;
    }
    defer if (arch_owned) |o| allocator.free(o);
    try pushKV(allocator, &lines, tr(lang, "架构", "Arch"), arch_text, label_w, max_val, lbl, val, ell);

    const backend_text = if (scene.device.len > 0)
        try std.fmt.allocPrint(allocator, "{s}  {s}", .{ scene.backend, scene.device })
    else
        try allocator.dupe(u8, scene.backend);
    defer allocator.free(backend_text);
    try pushKV(allocator, &lines, tr(lang, "后端", "Backend"), backend_text, label_w, max_val, lbl, val, ell);

    const used = scene.stats.context_used;
    const maxc = scene.stats.context_max;
    const meter_w: usize = @min(@as(usize, 14), if (max_val > 26) max_val - 22 else 5);
    const m = try meter(allocator, @floatFromInt(used), @floatFromInt(maxc), meter_w, glyphs);
    defer allocator.free(m);
    const pct: f64 = if (maxc > 0) @as(f64, @floatFromInt(used)) * 100.0 / @as(f64, @floatFromInt(maxc)) else 0;
    const ctx_text = try std.fmt.allocPrint(allocator, "{s}  {d}/{d}  {d:.1}%", .{ m, used, maxc, pct });
    defer allocator.free(ctx_text);
    try pushKV(allocator, &lines, tr(lang, "上下文", "Context"), ctx_text, label_w, max_val, lbl, val, ell);

    const adapter_text = if (scene.adapter) |ad| ad else tr(lang, "无", "none");
    try pushKV(allocator, &lines, tr(lang, "适配器", "Adapter"), adapter_text, label_w, max_val, lbl, val, ell);

    if (max_val > 0) {
        const path_text = try width.middleEllipsize(allocator, scene.model_path, max_val, ell);
        try lines.append(allocator, .{
            .a = try labelAlloc(allocator, tr(lang, "路径", "Path"), label_w),
            .a_style = lbl,
            .b = path_text,
            .b_style = sFg(p, p.mute),
        });
    }
    return lines.toOwnedSlice(allocator);
}

fn buildMonitorPerfLines(
    allocator: std.mem.Allocator,
    scene: Scene,
    cols: usize,
    p: *const Palette,
    glyphs: Glyphs,
) ![]PanelLine {
    const lbl = sFg(p, p.mute);
    const val = sBase(p);
    const label_w: usize = 10;
    const max_val: usize = if (cols > label_w) cols - label_w else 0;
    const ell = glyphs.ellipsis();
    var lines: std.ArrayList(PanelLine) = .empty;

    const prefill_val = if (scene.stats.prefill_tok_s) |tps|
        try std.fmt.allocPrint(allocator, "{d:.1} tok/s  {s}  {d:.0} ms", .{ tps, glyphs.dot(), scene.stats.last_prefill_ms orelse 0.0 })
    else
        try allocator.dupe(u8, "--");
    defer allocator.free(prefill_val);
    try pushKV(allocator, &lines, tr(scene.lang, "预填充", "Prefill"), prefill_val, label_w, max_val, lbl, val, ell);

    const decode_val = if (scene.stats.decode_tok_s) |tps|
        try std.fmt.allocPrint(allocator, "{d:.1} tok/s  {s}  {d:.1} ms/tok", .{ tps, glyphs.dot(), scene.stats.last_decode_ms orelse 0.0 })
    else
        try allocator.dupe(u8, "--");
    defer allocator.free(decode_val);
    try pushKV(allocator, &lines, tr(scene.lang, "解码", "Decode"), decode_val, label_w, max_val, lbl, sBold(p, p.accent), ell);

    {
        const used = scene.stats.context_used;
        const maxc = scene.stats.context_max;
        const meter_w: usize = @min(@as(usize, 12), if (max_val > 24) max_val - 20 else 5);
        const m = try meter(allocator, @floatFromInt(used), @floatFromInt(maxc), meter_w, glyphs);
        defer allocator.free(m);
        const pct: f64 = if (maxc > 0) @as(f64, @floatFromInt(used)) * 100.0 / @as(f64, @floatFromInt(maxc)) else 0;
        const ctx_text = try std.fmt.allocPrint(allocator, "{s}  {d}/{d}  {d:.1}%", .{ m, used, maxc, pct });
        defer allocator.free(ctx_text);
        try pushKV(allocator, &lines, tr(scene.lang, "上下文", "Context"), ctx_text, label_w, max_val, lbl, val, ell);
    }

    const live_text = if (scene.state == .generating and scene.stats.current_tok_s != null)
        try std.fmt.allocPrint(allocator, "{d:.1} tok/s  {s}  {d:.1}s", .{ scene.stats.current_tok_s.?, glyphs.dot(), scene.stats.live_elapsed_s })
    else if (scene.state == .prefilling)
        try std.fmt.allocPrint(allocator, "{s}  {s}  {d:.1}s", .{ tr(scene.lang, "读取提示词", "reading prompt"), glyphs.dot(), scene.stats.live_elapsed_s })
    else
        try allocator.dupe(u8, "--");
    defer allocator.free(live_text);
    try pushKV(allocator, &lines, tr(scene.lang, "实时", "Live"), live_text, label_w, max_val, lbl, sFg(p, p.accent), ell);

    var spark_text: []const u8 = "--";
    var spark_owned: ?[]u8 = null;
    const spark_w: usize = @min(@as(usize, 16), if (max_val > 18) max_val - 16 else 0);
    if (spark_w >= 4) {
        const sp = try sparkline(allocator, scene.stats.spark, spark_w, glyphs);
        defer allocator.free(sp);
        var valid: usize = 0;
        var lo: f64 = std.math.inf(f64);
        var hi: f64 = -std.math.inf(f64);
        for (scene.stats.spark) |v| {
            if (v) |x| {
                if (!std.math.isFinite(x)) continue;
                valid += 1;
                lo = @min(lo, x);
                hi = @max(hi, x);
            }
        }
        if (valid >= 1) {
            const range = if (hi - lo < 0.05)
                try std.fmt.allocPrint(allocator, "{d:.1}", .{lo})
            else
                try std.fmt.allocPrint(allocator, "{d:.0}-{d:.0}", .{ lo, hi });
            defer allocator.free(range);
            spark_owned = try std.fmt.allocPrint(allocator, "{s}  {s} tok/s", .{ sp, range });
            spark_text = spark_owned.?;
        }
    }
    defer if (spark_owned) |o| allocator.free(o);
    try pushKV(allocator, &lines, tr(scene.lang, "趋势", "Trend"), spark_text, label_w, max_val, lbl, sFg(p, p.accent), ell);

    const turn_text = if (scene.state == .generating and scene.stats.current_tok_s != null)
        try std.fmt.allocPrint(allocator, "{d} tokens  {s}  {d:.1} tok/s", .{ scene.stats.turn_tokens, glyphs.dot(), scene.stats.current_tok_s.? })
    else
        try std.fmt.allocPrint(allocator, "{d} tokens", .{scene.stats.turn_tokens});
    defer allocator.free(turn_text);
    try pushKV(allocator, &lines, tr(scene.lang, "本轮", "Turn"), turn_text, label_w, max_val, lbl, val, ell);

    const spec_text = if (scene.stats.spec_rounds > 0)
        if (scene.lang == .zh)
            try std.fmt.allocPrint(allocator, "轮次 {d}  接受 {d}/{d}", .{ scene.stats.spec_rounds, scene.stats.spec_accepted, scene.stats.spec_proposed })
        else
            try std.fmt.allocPrint(allocator, "rounds {d}  accept {d}/{d}", .{ scene.stats.spec_rounds, scene.stats.spec_accepted, scene.stats.spec_proposed })
    else
        try allocator.dupe(u8, tr(scene.lang, "关闭", "off"));
    defer allocator.free(spec_text);
    try pushKV(allocator, &lines, tr(scene.lang, "投机", "Spec"), spec_text, label_w, max_val, lbl, sFg(p, p.mute), ell);
    return lines.toOwnedSlice(allocator);
}

fn buildMonitorSessionLines(
    allocator: std.mem.Allocator,
    scene: Scene,
    cols: usize,
    p: *const Palette,
    glyphs: Glyphs,
) ![]PanelLine {
    const lbl = sFg(p, p.mute);
    const val = sBase(p);
    const label_w: usize = 9;
    const max_val: usize = if (cols > label_w) cols - label_w else 0;
    const ell = glyphs.ellipsis();
    var lines: std.ArrayList(PanelLine) = .empty;
    const lang = scene.lang;

    const state_text = switch (scene.state) {
        .loading => try allocator.dupe(u8, tr(lang, "加载中", "loading")),
        .idle => try allocator.dupe(u8, tr(lang, "空闲", "idle")),
        .prefilling => try std.fmt.allocPrint(allocator, "{s}  {s}  {d:.1}s", .{ tr(lang, "预填充中", "prefilling"), glyphs.dot(), scene.stats.live_elapsed_s }),
        .generating => if (scene.stats.current_tok_s) |tps|
            try std.fmt.allocPrint(allocator, "{s}  {s}  {d:.1}s  {s}  {d:.1} tok/s", .{ tr(lang, "生成中", "generating"), glyphs.dot(), scene.stats.live_elapsed_s, glyphs.dot(), tps })
        else
            try std.fmt.allocPrint(allocator, "{s}  {s}  {d:.1}s", .{ tr(lang, "生成中", "generating"), glyphs.dot(), scene.stats.live_elapsed_s }),
    };
    defer allocator.free(state_text);
    try pushKV(allocator, &lines, tr(lang, "状态", "State"), state_text, label_w, max_val, lbl, sFg(p, p.accent), ell);

    const el = try fmtDuration(allocator, scene.stats.elapsed_s);
    defer allocator.free(el);
    const out_tok = try fmtTokens(allocator, scene.stats.total_generated);
    defer allocator.free(out_tok);
    const out_desc = if (lang == .zh)
        try std.fmt.allocPrint(allocator, "{s} 输出", .{out_tok})
    else
        try std.fmt.allocPrint(allocator, "{s} out", .{out_tok});
    defer allocator.free(out_desc);
    const sess_text = try std.fmt.allocPrint(allocator, "{d} {s}  {s}  {s}", .{
        scene.stats.turns,
        tr(lang, "轮", if (scene.stats.turns == 1) "turn" else "turns"),
        el,
        out_desc,
    });
    defer allocator.free(sess_text);
    try pushKV(allocator, &lines, tr(lang, "会话", "Session"), sess_text, label_w, max_val, lbl, val, ell);

    const in_tok = try fmtTokens(allocator, scene.stats.total_prompt);
    defer allocator.free(in_tok);
    const tok_text = if (lang == .zh)
        try std.fmt.allocPrint(allocator, "{s} 输入  {s} 输出", .{ in_tok, out_tok })
    else
        try std.fmt.allocPrint(allocator, "{s} in  {s} out", .{ in_tok, out_tok });
    defer allocator.free(tok_text);
    try pushKV(allocator, &lines, tr(lang, "令牌", "Tokens"), tok_text, label_w, max_val, lbl, val, ell);

    const topk_text = if (scene.sampling.top_k == 0)
        try allocator.dupe(u8, tr(lang, "关闭", "off"))
    else
        try std.fmt.allocPrint(allocator, "{d}", .{scene.sampling.top_k});
    defer allocator.free(topk_text);
    const topp_text = if (scene.sampling.top_p <= 0 or scene.sampling.top_p >= 1)
        try allocator.dupe(u8, tr(lang, "关闭", "off"))
    else
        try std.fmt.allocPrint(allocator, "{d:.2}", .{scene.sampling.top_p});
    defer allocator.free(topp_text);
    const samp_text = try std.fmt.allocPrint(allocator, "{s} {d:.2}  top-k {s}  top-p {s}", .{ tr(lang, "温度", "temp"), scene.sampling.temperature, topk_text, topp_text });
    defer allocator.free(samp_text);
    try pushKV(allocator, &lines, tr(lang, "采样", "Sampling"), samp_text, label_w, max_val, lbl, val, ell);

    const lim_text = if (scene.stats.max_tokens == 0)
        (if (lang == .zh)
            try std.fmt.allocPrint(allocator, "种子 {d}  最大 自动", .{scene.sampling.seed})
        else
            try std.fmt.allocPrint(allocator, "seed {d}  max auto", .{scene.sampling.seed}))
    else if (lang == .zh)
        try std.fmt.allocPrint(allocator, "种子 {d}  最大 {d}", .{ scene.sampling.seed, scene.stats.max_tokens })
    else
        try std.fmt.allocPrint(allocator, "seed {d}  max {d}", .{ scene.sampling.seed, scene.stats.max_tokens });
    defer allocator.free(lim_text);
    try pushKV(allocator, &lines, tr(lang, "限制", "Limits"), lim_text, label_w, max_val, lbl, val, ell);
    return lines.toOwnedSlice(allocator);
}

fn pushMeterKV(
    allocator: std.mem.Allocator,
    lines: *std.ArrayList(PanelLine),
    label: []const u8,
    used_mb: ?u64,
    total_mb: ?u64,
    cols: usize,
    p: *const Palette,
    glyphs: Glyphs,
) !void {
    const lbl = sFg(p, p.mute);
    const label_w: usize = 11;
    const max_val: usize = if (cols > label_w) cols - label_w else 0;
    const ell = glyphs.ellipsis();
    const total = total_mb orelse 0;
    if (total == 0 or used_mb == null) {
        try pushKV(allocator, lines, label, "--", label_w, max_val, lbl, lbl, ell);
        return;
    }
    const used_f = @as(f64, @floatFromInt(used_mb.?));
    const total_f = @as(f64, @floatFromInt(total));
    const meter_w: usize = @min(@as(usize, 10), if (max_val > 26) max_val - 20 else 5);
    const m = try meter(allocator, used_f, total_f, meter_w, glyphs);
    defer allocator.free(m);
    const pct = std.math.clamp(used_f * 100.0 / total_f, 0.0, 100.0);
    const text = try std.fmt.allocPrint(allocator, "{s}  {d:.1}/{d:.1} GB  {d:.0}%", .{ m, used_f / 1024.0, total_f / 1024.0, pct });
    defer allocator.free(text);
    const vstyle = if (pct >= 90.0) sFg(p, p.warn) else sBase(p);
    try pushKV(allocator, lines, label, text, label_w, max_val, lbl, vstyle, ell);
}

fn buildResourceLines(
    allocator: std.mem.Allocator,
    scene: Scene,
    cols: usize,
    p: *const Palette,
    glyphs: Glyphs,
) ![]PanelLine {
    const lbl = sFg(p, p.mute);
    const label_w: usize = 11;
    const max_val: usize = if (cols > label_w) cols - label_w else 0;
    const ell = glyphs.ellipsis();
    const lang = scene.lang;
    const base = sBase(p);
    var lines: std.ArrayList(PanelLine) = .empty;

    try pushMeterKV(allocator, &lines, tr(lang, "显存", "GPU VRAM"), scene.resources.gpu_used_mb, scene.resources.gpu_total_mb, cols, p, glyphs);

    if (scene.resources.gpu_temp_c) |t| {
        const text = try std.fmt.allocPrint(allocator, "{d} C", .{t});
        defer allocator.free(text);
        const vstyle = if (t >= 90) sFg(p, p.bad) else if (t >= 80) sFg(p, p.warn) else base;
        try pushKV(allocator, &lines, tr(lang, "GPU 温度", "GPU Temp"), text, label_w, max_val, lbl, vstyle, ell);
    } else {
        try pushKV(allocator, &lines, tr(lang, "GPU 温度", "GPU Temp"), "--", label_w, max_val, lbl, lbl, ell);
    }

    if (scene.resources.gpu_power_w) |pw| {
        const text = if (scene.resources.gpu_power_limit_w) |lim|
            if (lim > 0)
                try std.fmt.allocPrint(allocator, "{d:.1} / {d:.0} W", .{ pw, lim })
            else
                try std.fmt.allocPrint(allocator, "{d:.1} W", .{pw})
        else
            try std.fmt.allocPrint(allocator, "{d:.1} W", .{pw});
        defer allocator.free(text);
        const vstyle = if (scene.resources.gpu_power_limit_w) |lim|
            (if (lim > 0 and pw >= lim * 0.95) sFg(p, p.warn) else base)
        else
            base;
        try pushKV(allocator, &lines, tr(lang, "GPU 功耗", "GPU Power"), text, label_w, max_val, lbl, vstyle, ell);
    } else {
        try pushKV(allocator, &lines, tr(lang, "GPU 功耗", "GPU Power"), "--", label_w, max_val, lbl, lbl, ell);
    }

    if (scene.resources.gpu_util_pct) |raw| {
        const pct = std.math.clamp(raw, 0.0, 100.0);
        const meter_w: usize = @min(@as(usize, 10), if (max_val > 14) max_val - 8 else 5);
        const m = try meter(allocator, pct, 100.0, meter_w, glyphs);
        defer allocator.free(m);
        const text = try std.fmt.allocPrint(allocator, "{s}  {d:.0}%", .{ m, pct });
        defer allocator.free(text);
        try pushKV(allocator, &lines, tr(lang, "GPU 利用率", "GPU Util"), text, label_w, max_val, lbl, base, ell);
    } else {
        try pushKV(allocator, &lines, tr(lang, "GPU 利用率", "GPU Util"), "--", label_w, max_val, lbl, lbl, ell);
    }

    try pushMeterKV(allocator, &lines, tr(lang, "内存", "RAM"), scene.resources.ram_used_mb, scene.resources.ram_total_mb, cols, p, glyphs);
    if (scene.resources.cpu_pct) |raw| {
        const pct = std.math.clamp(raw, 0.0, 100.0);
        const meter_w: usize = @min(@as(usize, 10), if (max_val > 14) max_val - 8 else 5);
        const m = try meter(allocator, pct, 100.0, meter_w, glyphs);
        defer allocator.free(m);
        const text = try std.fmt.allocPrint(allocator, "{s}  {d:.0}%", .{ m, pct });
        defer allocator.free(text);
        const vstyle = if (pct >= 90.0) sFg(p, p.warn) else base;
        try pushKV(allocator, &lines, "CPU", text, label_w, max_val, lbl, vstyle, ell);
    } else {
        try pushKV(allocator, &lines, "CPU", "--", label_w, max_val, lbl, lbl, ell);
    }
    return lines.toOwnedSlice(allocator);
}

fn buildControlsLines(
    allocator: std.mem.Allocator,
    cols: usize,
    p: *const Palette,
    glyphs: Glyphs,
    lang: Lang,
) ![]PanelLine {
    const items = [_]struct { k: []const u8, zh: []const u8, en: []const u8 }{
        .{ .k = tr(lang, "F2 / 点击", "F2 / click"), .zh = "切换 监控 / 对话", .en = "switch MONITOR / AGENT" },
        .{ .k = "Ctrl+O", .zh = "折叠 / 展开思考", .en = "fold / expand thinking" },
        .{ .k = "Ctrl+R", .zh = "折叠 / 展开工具调用", .en = "fold / expand tool calls" },
        .{ .k = tr(lang, "F1 / Ctrl+T", "F1 / Ctrl+T"), .zh = "帮助 / 主题", .en = "help / theme" },
        .{ .k = "Ctrl+C", .zh = "停止 / 退出", .en = "stop / quit" },
    };
    const lbl = sBold(p, p.accent);
    const val = sFg(p, p.mute);
    const label_w: usize = if (lang == .zh) 12 else 12;
    const max_val: usize = if (cols > label_w) cols - label_w else 0;
    var lines: std.ArrayList(PanelLine) = .empty;
    for (items) |it| {
        try lines.append(allocator, .{
            .a = try labelAlloc(allocator, it.k, label_w),
            .b = try width.ellipsize(allocator, tr(lang, it.zh, it.en), max_val, glyphs.ellipsis()),
            .a_style = lbl,
            .b_style = val,
        });
    }
    return lines.toOwnedSlice(allocator);
}

fn buildMonitorOverviewLines(
    allocator: std.mem.Allocator,
    scene: Scene,
    cols: usize,
    p: *const Palette,
    glyphs: Glyphs,
) ![]PanelLine {
    const engine = try buildMonitorEngineLines(allocator, scene, cols, p, glyphs);
    defer allocator.free(engine);
    const perf = try buildMonitorPerfLines(allocator, scene, cols, p, glyphs);
    defer allocator.free(perf);
    const res = try buildResourceLines(allocator, scene, cols, p, glyphs);
    defer allocator.free(res);
    const sess = try buildMonitorSessionLines(allocator, scene, cols, p, glyphs);
    defer allocator.free(sess);
    var out: std.ArrayList(PanelLine) = .empty;
    if (sess.len > 0) try out.append(allocator, sess[0]);
    const eng_take = @min(engine.len, 4);
    for (engine[0..eng_take]) |ln| try out.append(allocator, ln);
    for (perf) |ln| try out.append(allocator, ln);
    for (res) |ln| try out.append(allocator, ln);
    if (sess.len > 1) {
        for (sess[1..]) |ln| try out.append(allocator, ln);
    }
    for (engine[eng_take..]) |ln| try out.append(allocator, ln);
    return out.toOwnedSlice(allocator);
}

fn buildActivityLines(
    allocator: std.mem.Allocator,
    scene: Scene,
    cols: usize,
    p: *const Palette,
) !std.ArrayList(VisualLine) {
    var lines: std.ArrayList(VisualLine) = .empty;
    const base = sBase(p);
    if (scene.logs.len == 0) {
        try lines.append(allocator, .{ .text = try allocator.dupe(u8, tr(scene.lang, "暂无事件。", "No events yet.")), .style = sFg(p, p.mute) });
        return lines;
    }
    const stamp_style = sFg(p, p.mute);
    for (scene.logs) |log| {
        const stamp = try std.fmt.allocPrint(allocator, "{s}  ", .{log.stamp[0..]});
        defer allocator.free(stamp);
        const full = try std.mem.concat(allocator, u8, &.{ stamp, log.text });
        defer allocator.free(full);
        const kind_style = switch (log.kind) {
            .info => base,
            .ok => sFg(p, p.accent),
            .warn => sFg(p, p.warn),
            .err => sFg(p, p.bad),
        };
        const spans = try allocator.alloc(Span, 2);
        defer allocator.free(spans);
        spans[0] = .{ .start = 0, .end = stamp.len, .style = stamp_style };
        spans[1] = .{ .start = stamp.len, .end = full.len, .style = kind_style };
        try appendWrappedStyled(allocator, &lines, full, spans, kind_style, "", "  ", stamp_style, cols, false, null, 0);
    }
    return lines;
}

fn drawActivityPanel(
    allocator: std.mem.Allocator,
    g: *grid.Grid,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    scene: Scene,
    p: *const Palette,
    glyphs: Glyphs,
) !void {
    drawPanel(g, x, y, w, h, tr(scene.lang, "活动", "ACTIVITY"), p, glyphs, p.rule);
    const iw = if (w > 4) w - 4 else 0;
    const ih = if (h > 2) h - 2 else 0;
    if (iw == 0 or ih == 0) return;
    var lines = try buildActivityLines(allocator, scene, iw, p);
    defer {
        for (lines.items) |ln| freeVisualLine(allocator, ln);
        lines.deinit(allocator);
    }
    const total = lines.items.len;
    const scroll = resolveChatScroll(scene, total, ih);
    const start = if (total > ih) total - ih - scroll else 0;
    const count = @min(ih, total - @min(start, total));
    for (0..count) |row| {
        _ = drawVisualLine(g, x + 2, y + 1 + row, iw, lines.items[start + row]);
    }
}

fn drawMonitor(
    allocator: std.mem.Allocator,
    g: *grid.Grid,
    scene: Scene,
    inner_x: usize,
    main_y: usize,
    inner_w: usize,
    main_h: usize,
    p: *const Palette,
    glyphs: Glyphs,
) !void {
    if (main_h == 0) return;
    const wide = inner_w >= 96 and main_h >= 14;
    if (wide) {
        const gap: usize = 1;
        const left_w = @min(@max(@as(usize, 44), (inner_w * 58) / 100), if (inner_w > gap + 36) inner_w - gap - 36 else inner_w);
        const right_w = if (inner_w > left_w + gap) inner_w - left_w - gap else 0;
        const right_x = inner_x + left_w + gap;

        const engine_lines = try buildMonitorEngineLines(allocator, scene, if (left_w > 4) left_w - 4 else 0, p, glyphs);
        defer freePanelLines(allocator, engine_lines);
        const engine_h: usize = if (main_h >= engine_lines.len + 2 + 4) engine_lines.len + 2 else 0;
        if (engine_h > 0) {
            drawPanel(g, inner_x, main_y, left_w, engine_h, tr(scene.lang, "引擎", "ENGINE"), p, glyphs, p.rule);
            if (left_w > 4) drawPanelLines(g, inner_x + 2, main_y + 1, left_w - 4, engine_h - 2, engine_lines);
        }
        const act_y = main_y + engine_h + (if (engine_h > 0) @as(usize, 1) else 0);
        const act_h = if (main_y + main_h > act_y) main_y + main_h - act_y else 0;
        if (act_h >= 3) try drawActivityPanel(allocator, g, inner_x, act_y, left_w, act_h, scene, p, glyphs);

        if (right_w >= 24) {
            const riw = right_w - 4;
            const perf_lines = try buildMonitorPerfLines(allocator, scene, riw, p, glyphs);
            defer freePanelLines(allocator, perf_lines);
            const res_lines = try buildResourceLines(allocator, scene, riw, p, glyphs);
            defer freePanelLines(allocator, res_lines);
            const sess_lines = try buildMonitorSessionLines(allocator, scene, riw, p, glyphs);
            defer freePanelLines(allocator, sess_lines);
            const controls_lines = try buildControlsLines(allocator, riw, p, glyphs, scene.lang);
            defer freePanelLines(allocator, controls_lines);
            const perf_box = if (perf_lines.len >= 1) perf_lines.len + 2 else 2;
            const res_h = res_lines.len + 2;
            const sess_h = sess_lines.len + 2;
            const ctl_h = controls_lines.len + 2;
            if (main_h < perf_box) return;
            var show_res = false;
            var show_sess = false;
            var show_ctl = false;
            var used = perf_box;
            if (main_h >= used + 1 + res_h) {
                show_res = true;
                used += 1 + res_h;
            }
            if (main_h >= used + 1 + sess_h) {
                show_sess = true;
                used += 1 + sess_h;
            }
            if (main_h >= used + 1 + ctl_h) {
                show_ctl = true;
                used += 1 + ctl_h;
            }
            const perf_h = main_h - (used - perf_box);
            var y = main_y;
            drawPanel(g, right_x, y, right_w, perf_h, tr(scene.lang, "性能", "PERFORMANCE"), p, glyphs, p.rule);
            if (riw > 0) drawPanelLines(g, right_x + 2, y + 1, riw, perf_h - 2, perf_lines);
            y += perf_h + 1;
            if (show_res and y + res_h <= main_y + main_h) {
                drawPanel(g, right_x, y, right_w, res_h, tr(scene.lang, "资源", "RESOURCES"), p, glyphs, p.rule);
                if (riw > 0) drawPanelLines(g, right_x + 2, y + 1, riw, res_h - 2, res_lines);
                y += res_h + 1;
            }
            if (show_sess and y + sess_h <= main_y + main_h) {
                drawPanel(g, right_x, y, right_w, sess_h, tr(scene.lang, "会话", "SESSION"), p, glyphs, p.rule);
                if (riw > 0) drawPanelLines(g, right_x + 2, y + 1, riw, sess_h - 2, sess_lines);
                y += sess_h + 1;
            }
            if (show_ctl and y + ctl_h <= main_y + main_h) {
                drawPanel(g, right_x, y, right_w, ctl_h, tr(scene.lang, "操作", "CONTROLS"), p, glyphs, p.rule);
                if (riw > 0) drawPanelLines(g, right_x + 2, y + 1, riw, ctl_h - 2, controls_lines);
            }
        }
        return;
    }
    // 窄屏单列：OVERVIEW + ACTIVITY
    const overview_lines = try buildMonitorOverviewLines(allocator, scene, if (inner_w > 4) inner_w - 4 else 0, p, glyphs);
    defer freePanelLines(allocator, overview_lines);
    var ov_h: usize = @min(overview_lines.len + 2, main_h);
    if (main_h >= 10 and ov_h > main_h - 5) ov_h = main_h - 5;
    if (ov_h >= 3) {
        drawPanel(g, inner_x, main_y, inner_w, ov_h, tr(scene.lang, "概览", "OVERVIEW"), p, glyphs, p.rule);
        if (inner_w > 4) drawPanelLines(g, inner_x + 2, main_y + 1, inner_w - 4, ov_h - 2, overview_lines);
    }
    const act_y = main_y + ov_h + (if (ov_h > 0) @as(usize, 1) else 0);
    const act_h = if (main_y + main_h > act_y) main_y + main_h - act_y else 0;
    if (act_h >= 3) try drawActivityPanel(allocator, g, inner_x, act_y, inner_w, act_h, scene, p, glyphs);
}

pub fn render(allocator: std.mem.Allocator, g: *grid.Grid, scene: Scene) !void {
    const p = palette(scene.theme);
    const glyphs = scene.glyphs;
    const bg_base = grid.Style{ .bg = p.bg };
    g.clear(bg_base);
    if (g.w < 20 or g.h < 8) {
        _ = g.putText(0, 0, g.w, "wukong TUI", sBase(p));
        return;
    }
    // 外壳：与 Strata 一样左右各留 1 列背景边距。
    const inner_x: usize = 1;
    const inner_w: usize = g.w - 2;
    g.fillRect(inner_x, 0, inner_w, g.h, sBase(p));

    const base = sBase(p);
    const ell = glyphs.ellipsis();

    // ---------------- 顶部标题栏
    const head_title: ?[]const u8 = null;
    g.drawBox(inner_x, 0, inner_w, 3, head_title, .{ .fg = p.accent, .bg = p.panel }, sBold(p, p.accent), glyphs.box());
    {
        const hx = inner_x + 2;
        const hy: usize = 1;
        const avail = inner_w - 4;
        var x = hx;
        x += g.putText(x, hy, avail, tr(scene.lang, "悟空", "WUKONG"), sBold(p, p.accent));
        // 可点击的视图标签：监控是默认面板，对话才进入 agent。
        // 悬停时前景提亮到 fg、加下划线；未选中项底色只比未悬停略亮
        // （hover_bg），不换强调色，与选中态区分。选中项悬停沿用强调色底色。
        const active_style = grid.Style{ .fg = p.bg, .bg = p.accent, .bold = true };
        const idle_style = grid.Style{ .fg = p.mute, .bg = p.sel, .bold = true };
        const mon_hover = scene.hover != null and scene.hover.?.action == .tab_monitor;
        const agent_hover = scene.hover != null and scene.hover.?.action == .tab_agent;
        const zh_hover = scene.hover != null and scene.hover.?.action == .lang_zh;
        const en_hover = scene.hover != null and scene.hover.?.action == .lang_en;
        const hover_unselected = grid.Style{ .fg = p.fg, .bg = p.hover_bg, .bold = true, .underline = true };
        const hover_selected = grid.Style{ .fg = p.bg, .bg = p.accent, .bold = true, .underline = true };
        const tab_monitor = tr(scene.lang, " 监控 ", " MONITOR ");
        const tab_agent = tr(scene.lang, " 对话 ", " AGENT ");
        const tab_mw = width.utf8Width(tab_monitor);
        const tab_aw = width.utf8Width(tab_agent);
        const brand_w = x - hx;
        if (avail >= brand_w + 2 + tab_mw + 1 + tab_aw + 6) {
            x += g.putText(x, hy, avail - (x - hx), "  ", base);
            const mx = x;
            _ = g.putText(mx, hy, avail - (mx - hx), tab_monitor, if (mon_hover) (if (scene.view == .monitor) hover_selected else hover_unselected) else if (scene.view == .monitor) active_style else idle_style);
            addHit(scene, mx, hy, tab_mw, 1, .tab_monitor, 0);
            const ax = mx + tab_mw + 1;
            _ = g.putText(ax, hy, avail - (ax - hx), tab_agent, if (agent_hover) (if (scene.view == .agent) hover_selected else hover_unselected) else if (scene.view == .agent) active_style else idle_style);
            addHit(scene, ax, hy, tab_aw, 1, .tab_agent, 0);
            x = ax + tab_aw;
            x += g.putText(x, hy, avail - (x - hx), "  ", base);
        } else {
            x += g.putText(x, hy, avail - (x - hx), "  ", base);
        }
        const state_text = stateLabel(scene);
        const state_color: grid.Color = switch (scene.state) {
            .loading, .prefilling => p.warn,
            .idle, .generating => p.accent,
        };
        x += g.putText(x, hy, avail - (x - hx), state_text, sBold(p, state_color));
        x += g.putText(x, hy, avail - (x - hx), "  ", base);

        // 右上角中英文切换。
        const area_right = inner_x + inner_w - 2;
        const lang_zh_text = " 中文 ";
        const lang_en_text = " EN ";
        const lzh_w = width.utf8Width(lang_zh_text);
        const len_w = width.utf8Width(lang_en_text);
        const lang_total = lzh_w + 1 + len_w;
        const show_lang = avail >= 46;
        var content_right = area_right;
        if (show_lang) {
            const lang_x = area_right - lang_total;
            _ = g.putText(lang_x, hy, lzh_w, lang_zh_text, if (zh_hover) (if (scene.lang == .zh) hover_selected else hover_unselected) else if (scene.lang == .zh) active_style else idle_style);
            addHit(scene, lang_x, hy, lzh_w, 1, .lang_zh, 0);
            _ = g.putText(lang_x + lzh_w, hy, 1, " ", base);
            const en_x = lang_x + lzh_w + 1;
            _ = g.putText(en_x, hy, len_w, lang_en_text, if (en_hover) (if (scene.lang == .en) hover_selected else hover_unselected) else if (scene.lang == .en) active_style else idle_style);
            addHit(scene, en_x, hy, len_w, 1, .lang_en, 0);
            content_right = if (lang_x > 2) lang_x - 2 else 0;
        }

        const right_text = if (scene.device.len > 0)
            try fmtFloat(allocator, "{s} {s} {s}", .{ scene.backend, glyphs.dot(), scene.device })
        else
            try fmtFloat(allocator, "{s}", .{scene.backend});
        const right_w = width.utf8Width(right_text);
        const start_x = x;
        const room_after_state = if (content_right > start_x) content_right - start_x else 0;
        const show_right = right_w + 4 <= room_after_state and room_after_state > right_w + 12;
        const rx = if (show_right) content_right - right_w else 0;
        const model_right = if (show_right) (if (rx > start_x + 2) rx - 2 else start_x) else content_right;
        const model_max = if (model_right > start_x) model_right - start_x else 0;
        _ = putEllipsized(g, start_x, hy, model_max, scene.model_name, base, ell);
        if (show_right) _ = g.putText(rx, hy, right_w, right_text, sFg(p, p.mute));
    }

    const main_y: usize = 3;
    const footer_y = if (g.h > 0) g.h - 1 else 0;
    const monitor_h = if (footer_y > main_y) footer_y - main_y else 0;
    const help_visible = scene.show_help;
    var input_y: usize = 0;
    var main_h = monitor_h;
    if (scene.view == .agent) {
        input_y = if (g.h >= 12) g.h - 4 else main_y;
        main_h = if (input_y > main_y) input_y - main_y else 0;
    }
    const wide = g.w >= 100 and g.h >= 26 and main_h >= 12;

    // ---------------- 主体
    if (monitor_h > 0) {
        if (scene.state == .loading) {
            drawLoading(allocator, g, scene, inner_x, main_y, inner_w, monitor_h, p, glyphs);
        } else if (scene.view == .monitor) {
            try drawMonitor(allocator, g, scene, inner_x, main_y, inner_w, monitor_h, p, glyphs);
        } else if (main_h > 0) {
            if (wide) {
                const gap: usize = 1;
                const left_w = @max(40, (inner_w * 58) / 100);
                const left_w_eff = @min(left_w, if (inner_w > gap + 20) inner_w - gap - 20 else inner_w);
                const right_w = if (inner_w > left_w_eff + gap) inner_w - left_w_eff - gap else 0;
                const right_x = inner_x + left_w_eff + gap;

                // 左侧对话
                try drawChatPanel(allocator, g, inner_x, main_y, left_w_eff, main_h, scene, p, glyphs, null);

                // 右侧信息面板
                if (right_w >= 24) {
                    var session_h: usize = if (main_h >= 24) 12 else 11;
                    if (main_h < 18) session_h = @max(6, main_h - 6);
                    if (session_h + 1 + 5 > main_h) session_h = if (main_h > 7) main_h - 6 else 5;
                    if (session_h > main_h) session_h = main_h;
                    const perf_h = if (main_h > session_h + 1) main_h - session_h - 1 else 0;
                    const riw = right_w - 4;
                    drawPanel(g, right_x, main_y, right_w, session_h, tr(scene.lang, "会话", "SESSION"), p, glyphs, p.rule);
                    const session_lines = try buildSessionLines(allocator, scene, riw, p, glyphs);
                    defer freePanelLines(allocator, session_lines);
                    if (riw > 0) drawPanelLines(g, right_x + 2, main_y + 1, riw, session_h - 2, session_lines);

                    if (perf_h >= 4) {
                        const perf_y = main_y + session_h + 1;
                        drawPanel(g, right_x, perf_y, right_w, perf_h, tr(scene.lang, "性能", "PERFORMANCE"), p, glyphs, p.rule);
                        const perf_lines = try buildPerfLines(allocator, scene, riw, p, glyphs);
                        defer freePanelLines(allocator, perf_lines);
                        if (riw > 0) drawPanelLines(g, right_x + 2, perf_y + 1, riw, perf_h - 2, perf_lines);
                    }
                }
            } else {
                // 紧凑布局：只保留 CHAT，状态/速率合进标题。
                const ctx_word = tr(scene.lang, "上下文", "ctx");
                const compact_extra: []const u8 = if (scene.state == .generating)
                    if (scene.stats.current_tok_s) |tps|
                        try fmtFloat(allocator, "  {s} {d:.1} tok/s  {s} {s} {d}/{d}", .{ glyphs.dot(), tps, glyphs.dot(), ctx_word, scene.stats.context_used, scene.stats.context_max })
                    else
                        try fmtFloat(allocator, "  {s} {s} {d}/{d}", .{ glyphs.dot(), ctx_word, scene.stats.context_used, scene.stats.context_max })
                else if (scene.stats.context_max > 0)
                    try fmtFloat(allocator, "  {s} {s}  {s} {s} {d}/{d}", .{ glyphs.dot(), scene.model_name, glyphs.dot(), ctx_word, scene.stats.context_used, scene.stats.context_max })
                else
                    try allocator.dupe(u8, "");
                try drawChatPanel(allocator, g, inner_x, main_y, inner_w, main_h, scene, p, glyphs, compact_extra);
            }
        }
    }

    // ---------------- 输入框（仅 AGENT 视图）
    if (scene.view == .agent and g.h >= 8 and input_y >= main_y and input_y + 3 <= g.h) {
        const border = if (scene.state == .loading) p.rule else p.accent;
        drawPanel(g, inner_x, input_y, inner_w, 3, tr(scene.lang, "输入", "MESSAGE"), p, glyphs, border);
        const iy = input_y + 1;
        const ix = inner_x + 2;
        const content_w = if (inner_w > 4) inner_w - 4 else 0;
        if (content_w > 0 and iy < g.h) {
            if (scene.state == .loading) {
                _ = g.putText(ix, iy, content_w, tr(scene.lang, "正在加载模型、分词器和对话模板...", "Loading model, tokenizer and template..."), sFg(p, p.mute));
            } else {
                var x = ix;
                x += g.putText(x, iy, content_w, glyphs.arrow(), sBold(p, p.accent));
                const used = x - ix;
                const rem = if (content_w > used) content_w - used else 0;
                if (rem > 0) {
                    x += g.putText(x, iy, rem, " ", base);
                    const used2 = x - ix;
                    const avail = if (content_w > used2) content_w - used2 else 0;
                    if (avail > 0) drawInput(g, x, iy, avail, scene, p, glyphs);
                }
            }
        }
    }

    // ---------------- 底部提示行
    {
        const hy = g.h - 1;
        const zh = scene.lang == .zh;
        const hints: []const u8 = if (help_visible)
            tr(scene.lang, "Esc 关闭", "Esc close")
        else if (scene.view == .monitor) switch (scene.state) {
            .loading => tr(scene.lang, "Ctrl+C 退出", "Ctrl+C quit"),
            .prefilling, .generating => if (zh)
                "F2 / 点击 对话   Ctrl+C 停止   PgUp/PgDn 滚动   F1 帮助"
            else
                "F2 / click AGENT   Ctrl+C stop   PgUp/PgDn scroll   F1 help",
            .idle => if (zh)
                "F2 / 点击 对话 开始聊天   PgUp/PgDn 滚动   F1 帮助   Ctrl+T 主题   Ctrl+C 退出"
            else
                "F2 / click AGENT to chat   PgUp/PgDn scroll   F1 help   Ctrl+T theme   Ctrl+C quit",
        } else switch (scene.state) {
            .loading => tr(scene.lang, "Ctrl+C 退出", "Ctrl+C quit"),
            .prefilling, .generating => if (zh)
                "Ctrl+C 停止   F2 监控   Ctrl+O 思考   Ctrl+R 工具   PgUp/PgDn 滚动"
            else
                "Ctrl+C stop   F2 monitor   Ctrl+O thinking   Ctrl+R tools   PgUp/PgDn scroll",
            .idle => if (zh)
                "Enter 发送   F2 监控   Ctrl+O/R 折叠   PgUp/PgDn 滚动   F1 帮助   Ctrl+T 主题"
            else
                "Enter send   F2 monitor   Ctrl+O/R fold   PgUp/PgDn scroll   F1 help   Ctrl+T theme",
        };
        var right_buf: []const u8 = "";
        var right_style = sFg(p, p.mute);
        if (scene.status) |st| {
            right_buf = st;
            right_style = if (scene.status_is_error) sFg(p, p.bad) else sFg(p, p.mute);
        } else {
            right_buf = switch (scene.state) {
                .loading => if (zh)
                    try fmtFloat(allocator, "加载中 {d:.1}s", .{scene.stats.live_elapsed_s})
                else
                    try fmtFloat(allocator, "loading {d:.1}s", .{scene.stats.live_elapsed_s}),
                .idle => if (zh)
                    try fmtFloat(allocator, "就绪", .{})
                else
                    try fmtFloat(allocator, "ready", .{}),
                .prefilling => if (zh)
                    try fmtFloat(allocator, "读取提示词 {d:.1}s", .{scene.stats.live_elapsed_s})
                else
                    try fmtFloat(allocator, "reading prompt {d:.1}s", .{scene.stats.live_elapsed_s}),
                .generating => if (scene.stats.current_tok_s) |tps|
                    if (zh)
                        try fmtFloat(allocator, "生成中 {d:.1}s {s} {d:.1} tok/s", .{ scene.stats.live_elapsed_s, glyphs.dot(), tps })
                    else
                        try fmtFloat(allocator, "generating {d:.1}s {s} {d:.1} tok/s", .{ scene.stats.live_elapsed_s, glyphs.dot(), tps })
                else if (zh)
                    try fmtFloat(allocator, "生成中 {d:.1}s", .{scene.stats.live_elapsed_s})
                else
                    try fmtFloat(allocator, "generating {d:.1}s", .{scene.stats.live_elapsed_s}),
            };
        }
        const rw = width.utf8Width(right_buf);
        const area_x = inner_x;
        const area_w = inner_w;
        if (rw + 2 < area_w) {
            _ = putEllipsized(g, area_x, hy, area_w - rw - 2, hints, sFg(p, p.mute), ell);
            _ = g.putText(area_x + area_w - rw, hy, rw, right_buf, right_style);
        } else {
            _ = putEllipsized(g, area_x, hy, area_w, hints, sFg(p, p.mute), ell);
        }
    }

    // ---------------- 帮助浮层
    if (help_visible) drawHelp(allocator, g, p, glyphs, scene.lang);
}

fn drawInput(
    g: *grid.Grid,
    x: usize,
    y: usize,
    avail: usize,
    scene: Scene,
    p: *const Palette,
    glyphs: Glyphs,
) void {
    if (avail == 0) return;
    if (scene.input.len == 0) {
        _ = g.putText(x, y, avail, glyphs.cursor(), sBold(p, p.accent));
        if (avail > 1) _ = putEllipsized(g, x + 1, y, avail - 1, tr(scene.lang, " 输入消息...", " Send a message..."), sFg(p, p.mute), glyphs.ellipsis());
        g.cursor_x = @min(x, g.w - 1);
        g.cursor_y = y;
        return;
    }
    const cur = @min(scene.cursor, scene.input.len);
    // 光标必须可见：必要时把显示窗口左移，整体思路与单行输入框一致。
    var before_cols = width.utf8Width(scene.input[0..cur]);
    var start: usize = 0;
    while (before_cols >= avail and start < cur) {
        const d = width.nextCluster(scene.input, start);
        if (d.len == 0) break;
        before_cols = if (before_cols > d.cols) before_cols - d.cols else 0;
        start += d.len;
    }
    const room = if (start > 0 and before_cols >= avail) 0 else avail;
    const cols = g.putText(x, y, room, scene.input[start..cur], sBase(p));
    const cx = x + cols;
    g.cursor_x = @min(cx, g.w - 1);
    g.cursor_y = y;
    if (cur < scene.input.len) {
        const d = width.nextCluster(scene.input, cur);
        if (d.len > 0 and d.cp != '\n' and d.cp != '\r' and d.cols > 0) {
            if (cx + d.cols <= x + room) {
                const used = g.putText(cx, y, x + room - cx, scene.input[cur .. cur + d.len], .{ .fg = p.panel, .bg = p.accent });
                const tail_x = cx + used;
                _ = g.putText(tail_x, y, if (x + room > tail_x) x + room - tail_x else 0, scene.input[cur + d.len ..], sBase(p));
            }
        }
    } else if (cx < x + room) {
        _ = g.putText(cx, y, x + room - cx, glyphs.cursor(), sBold(p, p.accent));
    }
}

fn drawLoading(
    allocator: std.mem.Allocator,
    g: *grid.Grid,
    scene: Scene,
    inner_x: usize,
    main_y: usize,
    inner_w: usize,
    main_h: usize,
    p: *const Palette,
    glyphs: Glyphs,
) void {
    const box_w = @min(@max(40, @min(66, inner_w - 4)), inner_w - 2);
    const box_h = @min(@as(usize, 9), main_h);
    if (box_w < 10 or box_h < 4) return;
    const bx = inner_x + (inner_w - box_w) / 2;
    const by = main_y + (main_h - box_h) / 2;
    drawPanel(g, bx, by, box_w, box_h, tr(scene.lang, "加载中", "LOADING"), p, glyphs, p.accent);
    const iw = box_w - 4;
    const ix = bx + 2;
    const iy = by + 1;
    if (iw == 0 or box_h < 3) return;
    const spin = glyphs.spinner(scene.tick);
    const line1 = if (scene.lang == .zh)
        fmtFloat(allocator, "{s}  正在加载模型", .{spin}) catch return
    else
        fmtFloat(allocator, "{s}  Loading model", .{spin}) catch return;
    _ = g.putText(ix, iy, iw, line1, sBold(p, p.accent));
    if (box_h > 3) {
        _ = putMiddleEllipsized(g, ix, iy + 1, iw, if (scene.model_name.len > 0) scene.model_name else "model", sBase(p), glyphs.ellipsis());
    }
    if (box_h > 4 and scene.model_path.len > 0) {
        _ = putMiddleEllipsized(g, ix, iy + 2, iw, scene.model_path, sFg(p, p.mute), glyphs.ellipsis());
    }
    if (box_h > 5) {
        _ = g.putText(ix, iy + 3, iw, tr(scene.lang, "正在读取权重、分词器与对话模板。", "Reading weights, tokenizer and chat template."), sFg(p, p.mute));
    }
    if (box_h > 6) {
        const elapsed = if (scene.lang == .zh)
            fmtFloat(allocator, "已用 {d:.1}s", .{scene.stats.live_elapsed_s}) catch return
        else
            fmtFloat(allocator, "elapsed {d:.1}s", .{scene.stats.live_elapsed_s}) catch return;
        _ = g.putText(ix, iy + 4, iw, elapsed, sFg(p, p.mute));
    }
}

fn labelAlloc(allocator: std.mem.Allocator, label: []const u8, width_cols: usize) ![]u8 {
    const spaces = "                    ";
    const label_w = width.utf8Width(label);
    const pad = if (width_cols > label_w) @min(spaces.len, width_cols - label_w) else 1;
    return std.fmt.allocPrint(allocator, "{s}{s}", .{ label, spaces[0..pad] });
}

fn buildSessionLines(
    allocator: std.mem.Allocator,
    scene: Scene,
    cols: usize,
    p: *const Palette,
    glyphs: Glyphs,
) ![]PanelLine {
    const lbl = sFg(p, p.mute);
    const val = sBase(p);
    var lines: std.ArrayList(PanelLine) = .empty;
    errdefer {
        for (lines.items) |ln| {
            allocator.free(ln.a);
            if (ln.b.len > 0) allocator.free(ln.b);
        }
        lines.deinit(allocator);
    }
    const max_val: usize = if (cols > 9) cols - 9 else 0;

    const add = struct {
        fn call(
            a: std.mem.Allocator,
            list: *std.ArrayList(PanelLine),
            label: []const u8,
            value_alloc: []const u8,
            l_style: grid.Style,
            v_style: grid.Style,
            budget: usize,
            ell: []const u8,
        ) !void {
            const value_text = width.ellipsize(a, value_alloc, budget, ell) catch try a.dupe(u8, "");
            try list.append(a, .{ .a = try labelAlloc(a, label, 9), .a_style = l_style, .b = value_text, .b_style = v_style });
        }
    }.call;

    const lang = scene.lang;
    const model_name = try allocator.dupe(u8, scene.model_name);
    try add(allocator, &lines, tr(lang, "模型", "Model"), model_name, lbl, val, max_val, glyphs.ellipsis());

    var arch_buf: []u8 = undefined;
    if (scene.layers != null or scene.hidden != null) {
        var extra: std.ArrayList(u8) = .empty;
        defer extra.deinit(allocator);
        if (scene.layers) |l| {
            const s = if (lang == .zh)
                try std.fmt.allocPrint(allocator, "{d} 层", .{l})
            else
                try std.fmt.allocPrint(allocator, "{d} layers", .{l});
            try extra.appendSlice(allocator, s);
        }
        if (scene.hidden) |h| {
            if (extra.items.len > 0) try extra.appendSlice(allocator, "  ");
            const s = if (lang == .zh)
                try std.fmt.allocPrint(allocator, "隐藏 {d}", .{h})
            else
                try std.fmt.allocPrint(allocator, "hidden {d}", .{h});
            try extra.appendSlice(allocator, s);
        }
        arch_buf = try std.fmt.allocPrint(allocator, "{s}  {s}", .{ scene.arch, extra.items });
    } else {
        arch_buf = try allocator.dupe(u8, scene.arch);
    }
    try add(allocator, &lines, tr(lang, "架构", "Arch"), arch_buf, lbl, val, max_val, glyphs.ellipsis());

    const backend_buf = if (scene.device.len > 0)
        try std.fmt.allocPrint(allocator, "{s}  {s}", .{ scene.backend, scene.device })
    else
        try allocator.dupe(u8, scene.backend);
    try add(allocator, &lines, tr(lang, "后端", "Backend"), backend_buf, lbl, val, max_val, glyphs.ellipsis());

    const meter_w: usize = @min(@as(usize, 10), if (max_val > 22) max_val - 20 else 4);
    const used = scene.stats.context_used;
    const maxc = scene.stats.context_max;
    const ctx_meter = try meter(allocator, @floatFromInt(used), @floatFromInt(maxc), meter_w, glyphs);
    const pct: f64 = if (maxc > 0)
        @as(f64, @floatFromInt(used)) * 100.0 / @as(f64, @floatFromInt(maxc))
    else
        0;
    const ctx_text = try std.fmt.allocPrint(allocator, "  {d}/{d}  {d:.1}%", .{ used, maxc, pct });
    try lines.append(allocator, .{
        .a = try labelAlloc(allocator, tr(lang, "上下文", "Context"), 9),
        .a_style = lbl,
        .b = try std.mem.concat(allocator, u8, &.{ ctx_meter, ctx_text }),
        .b_style = val,
    });

    const topk_text = if (scene.sampling.top_k == 0)
        try allocator.dupe(u8, tr(lang, "关闭", "off"))
    else
        try std.fmt.allocPrint(allocator, "{d}", .{scene.sampling.top_k});
    const topp_off = scene.sampling.top_p <= 0 or scene.sampling.top_p >= 1;
    const topp_text = if (topp_off)
        try allocator.dupe(u8, tr(lang, "关闭", "off"))
    else
        try std.fmt.allocPrint(allocator, "{d:.2}", .{scene.sampling.top_p});
    const samp = try std.fmt.allocPrint(allocator, "{s} {d:.2}  top-k {s}  top-p {s}", .{
        tr(lang, "温度", "temp"),
        scene.sampling.temperature,
        topk_text,
        topp_text,
    });
    try add(allocator, &lines, tr(lang, "采样", "Sampling"), samp, lbl, val, max_val, glyphs.ellipsis());

    const seed_buf = if (scene.stats.max_tokens == 0)
        (if (lang == .zh)
            try std.fmt.allocPrint(allocator, "种子 {d}  最大 自动", .{scene.sampling.seed})
        else
            try std.fmt.allocPrint(allocator, "seed {d}  max auto", .{scene.sampling.seed}))
    else if (lang == .zh)
        try std.fmt.allocPrint(allocator, "种子 {d}  最大 {d}", .{ scene.sampling.seed, scene.stats.max_tokens })
    else
        try std.fmt.allocPrint(allocator, "seed {d}  max {d}", .{ scene.sampling.seed, scene.stats.max_tokens });
    try add(allocator, &lines, tr(lang, "限制", "Limits"), seed_buf, lbl, val, max_val, glyphs.ellipsis());

    const adapter_buf = if (scene.adapter) |ad| try allocator.dupe(u8, ad) else try allocator.dupe(u8, tr(lang, "无", "none"));
    try add(allocator, &lines, tr(lang, "适配器", "Adapter"), adapter_buf, lbl, val, max_val, glyphs.ellipsis());

    const el = try fmtDuration(allocator, scene.stats.elapsed_s);
    const out_desc = if (lang == .zh)
        try std.fmt.allocPrint(allocator, "{s} 输出", .{try fmtTokens(allocator, scene.stats.total_generated)})
    else
        try std.fmt.allocPrint(allocator, "{s} out", .{try fmtTokens(allocator, scene.stats.total_generated)});
    const sess_buf = try std.fmt.allocPrint(allocator, "{d} {s}  {s}  {s}", .{
        scene.stats.turns,
        tr(lang, "轮", if (scene.stats.turns == 1) "turn" else "turns"),
        el,
        out_desc,
    });
    try add(allocator, &lines, tr(lang, "会话", "Session"), sess_buf, lbl, val, max_val, glyphs.ellipsis());

    const in_tok = try fmtTokens(allocator, scene.stats.total_prompt);
    const out_tok = try fmtTokens(allocator, scene.stats.total_generated);
    const tok_buf = if (lang == .zh)
        try std.fmt.allocPrint(allocator, "{s} 输入  {s} 输出", .{ in_tok, out_tok })
    else
        try std.fmt.allocPrint(allocator, "{s} in  {s} out", .{ in_tok, out_tok });
    try add(allocator, &lines, tr(lang, "令牌", "Tokens"), tok_buf, lbl, val, max_val, glyphs.ellipsis());

    return lines.toOwnedSlice(allocator);
}

fn buildPerfLines(
    allocator: std.mem.Allocator,
    scene: Scene,
    cols: usize,
    p: *const Palette,
    glyphs: Glyphs,
) ![]PanelLine {
    const lbl = sFg(p, p.mute);
    const val = sBase(p);
    var lines: std.ArrayList(PanelLine) = .empty;
    errdefer {
        for (lines.items) |ln| {
            allocator.free(ln.a);
            if (ln.b.len > 0) allocator.free(ln.b);
        }
        lines.deinit(allocator);
    }
    const lang = scene.lang;
    const max_val: usize = if (cols > 10) cols - 10 else 0;

    const prefill_val = if (scene.stats.prefill_tok_s) |tps|
        try std.fmt.allocPrint(allocator, "{d:.1} tok/s  {s}  {d:.0} ms", .{ tps, glyphs.dot(), scene.stats.last_prefill_ms orelse 0.0 })
    else
        try allocator.dupe(u8, "--");
    try lines.append(allocator, .{
        .a = try labelAlloc(allocator, tr(lang, "预填充", "Prefill"), 10),
        .a_style = lbl,
        .b = try width.ellipsize(allocator, prefill_val, max_val, glyphs.ellipsis()),
        .b_style = val,
    });

    const decode_val = if (scene.stats.decode_tok_s) |tps|
        try std.fmt.allocPrint(allocator, "{d:.1} tok/s  {s}  {d:.1} ms/tok", .{ tps, glyphs.dot(), scene.stats.last_decode_ms orelse 0.0 })
    else
        try allocator.dupe(u8, "--");
    try lines.append(allocator, .{
        .a = try labelAlloc(allocator, tr(lang, "解码", "Decode"), 10),
        .a_style = lbl,
        .b = try width.ellipsize(allocator, decode_val, max_val, glyphs.ellipsis()),
        .b_style = sFg(p, p.accent),
    });

    // 趋势：至少两个样本才画图，避免把缺失画成零。
    var spark_text: []const u8 = "--";
    var spark_style = lbl;
    const spark_w: usize = @min(@as(usize, 10), if (max_val > 14) max_val - 12 else 0);
    if (spark_w >= 4) {
        const sp = try sparkline(allocator, scene.stats.spark, spark_w, glyphs);
        var valid: usize = 0;
        var lo: f64 = std.math.inf(f64);
        var hi: f64 = -std.math.inf(f64);
        for (scene.stats.spark) |v| {
            if (v) |x| {
                if (!std.math.isFinite(x)) continue;
                valid += 1;
                lo = @min(lo, x);
                hi = @max(hi, x);
            }
        }
        if (valid >= 1) {
            const range = if (hi - lo < 0.05)
                try std.fmt.allocPrint(allocator, "{d:.1}", .{lo})
            else
                try std.fmt.allocPrint(allocator, "{d:.0}-{d:.0}", .{ lo, hi });
            spark_text = try std.fmt.allocPrint(allocator, "{s}  {s} tok/s", .{ sp, range });
            spark_style = sFg(p, p.accent);
        } else {
            spark_text = "--";
        }
    }
    try lines.append(allocator, .{
        .a = try labelAlloc(allocator, tr(lang, "趋势", "Trend"), 10),
        .a_style = lbl,
        .b = try width.ellipsize(allocator, spark_text, max_val, glyphs.ellipsis()),
        .b_style = spark_style,
    });

    const turn_val: []const u8 = if (scene.state == .generating)
        try std.fmt.allocPrint(allocator, "{d} tokens  {s}  {s}", .{
            scene.stats.turn_tokens,
            glyphs.dot(),
            if (scene.stats.current_tok_s) |tps| try std.fmt.allocPrint(allocator, "{d:.1} tok/s", .{tps}) else "--",
        })
    else
        try std.fmt.allocPrint(allocator, "{d} tokens", .{scene.stats.turn_tokens});
    try lines.append(allocator, .{
        .a = try labelAlloc(allocator, tr(lang, "本轮", "Turn"), 10),
        .a_style = lbl,
        .b = try width.ellipsize(allocator, turn_val, max_val, glyphs.ellipsis()),
        .b_style = val,
    });

    const spec_val: []const u8 = if (scene.stats.spec_rounds > 0)
        if (lang == .zh)
            try std.fmt.allocPrint(allocator, "轮次 {d}  接受 {d}/{d}", .{ scene.stats.spec_rounds, scene.stats.spec_accepted, scene.stats.spec_proposed })
        else
            try std.fmt.allocPrint(allocator, "rounds {d}  accept {d}/{d}", .{ scene.stats.spec_rounds, scene.stats.spec_accepted, scene.stats.spec_proposed })
    else
        try allocator.dupe(u8, tr(lang, "关闭", "off"));
    try lines.append(allocator, .{
        .a = try labelAlloc(allocator, tr(lang, "投机", "Spec"), 10),
        .a_style = lbl,
        .b = try width.ellipsize(allocator, spec_val, max_val, glyphs.ellipsis()),
        .b_style = sFg(p, p.mute),
    });

    return lines.toOwnedSlice(allocator);
}

fn drawHelp(
    allocator: std.mem.Allocator,
    g: *grid.Grid,
    p: *const Palette,
    glyphs: Glyphs,
    lang: Lang,
) void {
    const HelpEntry = struct { k: []const u8, zh: []const u8, en: []const u8 };
    const entries = [_]HelpEntry{
        .{ .k = tr(lang, "快捷键", "Keys"), .zh = "", .en = "" },
        .{ .k = tr(lang, "  F2 / 点击标签", "  F2 / click tab"), .zh = "切换 监控 / 对话 视图", .en = "Switch between MONITOR and AGENT" },
        .{ .k = tr(lang, "  右上角 中文/EN", "  Top-right 中文/EN"), .zh = "切换界面语言", .en = "Switch interface language" },
        .{ .k = "  Ctrl+O", .zh = "展开或折叠思考区", .en = "Expand or fold thinking sections" },
        .{ .k = "  Ctrl+R", .zh = "展开或折叠工具调用", .en = "Expand or fold tool calls" },
        .{ .k = tr(lang, "  Enter", "  Enter"), .zh = "发送消息（对话视图）", .en = "Send the message (AGENT view)" },
        .{ .k = "  Ctrl+C", .zh = "停止生成，空闲时退出", .en = "Stop generation, or quit when idle" },
        .{ .k = tr(lang, "  上 / 下", "  Up / Down"), .zh = "浏览已发送消息历史", .en = "Browse sent-message history" },
        .{ .k = "  PgUp / PgDn", .zh = "滚动对话或活动日志", .en = "Scroll the conversation or activity" },
        .{ .k = "  Ctrl+T", .zh = "切换深色 / 浅色主题", .en = "Toggle dark / light theme" },
        .{ .k = "  Ctrl+L", .zh = "清空对话与记录", .en = "Clear conversation and transcript" },
        .{ .k = "  F1", .zh = "显示或关闭帮助", .en = "Show or close this help" },
        .{ .k = tr(lang, "斜杠命令", "Commands"), .zh = "", .en = "" },
        .{ .k = "  /clear", .zh = "开始新对话", .en = "Start a new conversation" },
        .{ .k = "  /system TEXT", .zh = "设置系统消息", .en = "Set the system message" },
        .{ .k = "  /temp F", .zh = "采样温度（0 = 贪心）", .en = "Sampling temperature (0 = greedy)" },
        .{ .k = "  /topk N", .zh = "Top-k 截断（0 = 关闭）", .en = "Top-k cutoff (0 = off)" },
        .{ .k = "  /topp F", .zh = "Top-p 截断（0..1；区间外关闭）", .en = "Nucleus cutoff (0..1; off outside)" },
        .{ .k = "  /seed N", .zh = "随机种子", .en = "PRNG seed" },
        .{ .k = "  /n N", .zh = "每次回复最大 token 数（0 = 不限制）", .en = "Max new tokens per reply (0 = no cap)" },
        .{ .k = "  /help", .zh = "显示帮助", .en = "Show this help" },
        .{ .k = "  /quit", .zh = "退出 TUI", .en = "Leave the TUI" },
    };
    var box_w: usize = @min(@as(usize, 72), g.w - 4);
    if (box_w < 24) box_w = g.w - 2;
    var box_h: usize = @min(entries.len + 4, g.h - 2);
    if (box_h < 6) box_h = g.h - 1;
    const bx = if (g.w > box_w) (g.w - box_w) / 2 else 0;
    const by = if (g.h > box_h) (g.h - box_h) / 2 else 0;
    drawPanel(g, bx, by, box_w, box_h, tr(lang, "帮助", "HELP"), p, glyphs, p.accent);
    const iw = if (box_w > 4) box_w - 4 else 0;
    const ih = if (box_h > 2) box_h - 2 else 0;
    const label_style = sBold(p, p.accent);
    const text_style = sBase(p);
    var row: usize = 0;
    for (entries) |e| {
        if (row >= ih) break;
        const desc = tr(lang, e.zh, e.en);
        if (desc.len == 0) {
            _ = g.putText(bx + 2, by + 1 + row, iw, e.k, sBold(p, p.warn));
        } else {
            const label_w = @max(@as(usize, if (lang == .zh) 20 else 18), width.utf8Width(e.k) + 1);
            const cols = g.putText(bx + 2, by + 1 + row, iw, e.k, label_style);
            const pad = if (label_w > cols) label_w - cols else 1;
            const dx = bx + 2 + cols + pad;
            if (dx < bx + 2 + iw) _ = g.putText(dx, by + 1 + row, (bx + 2 + iw) - dx, desc, text_style);
        }
        row += 1;
    }
    const foot = if (lang == .zh)
        fmtFloat(allocator, "按任意键关闭  {s}  Esc / F1 关闭帮助", .{glyphs.dot()}) catch return
    else
        fmtFloat(allocator, "Any key closes  {s}  {s} closes help", .{ glyphs.dot(), "Esc / F1" }) catch return;
    if (row < ih) _ = g.putText(bx + 2, by + 1 + row, iw, foot, sFg(p, p.mute));
}

test "折行保留中文宽度并在空格处断开" {
    const a = std.testing.allocator;
    const lines = try wrapLines(a, "hello world 你好世界", 10);
    defer {
        for (lines) |l| a.free(l);
        a.free(lines);
    }
    try std.testing.expectEqualStrings("hello", lines[0]);
    try std.testing.expectEqualStrings("world", lines[1]);
    try std.testing.expectEqualStrings("你好世界", lines[2]);
}

test "单字比列宽更宽时折行仍前进" {
    const a = std.testing.allocator;
    const lines = try wrapLines(a, "你好", 1);
    defer {
        for (lines) |l| a.free(l);
        a.free(lines);
    }
    try std.testing.expectEqual(@as(usize, 2), lines.len);
    try std.testing.expectEqualStrings("你", lines[0]);
    try std.testing.expectEqualStrings("好", lines[1]);
}

test "sparkline 与 meter 的字形和边界" {
    const a = std.testing.allocator;
    const vals = [_]?f64{ 1, 2, 3, 4 };
    const sp = try sparkline(a, &vals, 4, .{ .unicode = true });
    defer a.free(sp);
    try std.testing.expectEqual(@as(usize, 4), width.utf8Width(sp));
    const m = try meter(a, 50, 100, 10, .{ .unicode = false });
    defer a.free(m);
    try std.testing.expectEqualStrings("#####.....", m);
}

test "宽屏场景渲染包含核心面板与状态" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    var g = try grid.Grid.init(a, 120, 34);
    defer g.deinit();
    const entries = [_]Entry{
        .{ .role = .user, .content = "天空为什么是蓝色的？" },
        .{ .role = .assistant, .content = "因为瑞利散射。", .meta = "42.0 tok/s · 12 tokens" },
    };
    const spark = [_]?f64{ 20, 35, 48, 42 };
    const scene = Scene{
        .model_name = "Qwen3.5-0.8B-Q8_0.gguf",
        .model_path = "/mnt/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q8_0.gguf",
        .arch = "Qwen3.5",
        .backend = "CUDA",
        .device = "RTX 4090 D",
        .layers = 24,
        .hidden = 1024,
        .view = .agent,
        .lang = .en,
        .state = .idle,
        .sampling = .{ .temperature = 0.7, .top_k = 40, .top_p = 0.9, .seed = 7 },
        .stats = .{
            .prefill_tok_s = 180.0,
            .decode_tok_s = 42.0,
            .last_prefill_ms = 12.0,
            .last_decode_ms = 28.5,
            .turn_tokens = 12,
            .total_prompt = 18,
            .total_generated = 12,
            .turns = 1,
            .context_used = 30,
            .context_max = 4096,
            .elapsed_s = 4.2,
            .spark = &spark,
            .max_tokens = 512,
        },
        .entries = &entries,
        .input = "next",
        .cursor = 4,
        .theme = .dark,
        .glyphs = .{ .unicode = true },
    };
    try render(aa, &g, scene);
    const plain = try g.plainAlloc(a);
    defer a.free(plain);
    try std.testing.expect(std.mem.indexOf(u8, plain, "WUKONG") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "CHAT") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "SESSION") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "PERFORMANCE") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "Qwen3.5-0.8B-Q8_0.gguf") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "RTX 4090 D") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "天空为什么是蓝色的？") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "因为瑞利散射。") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "█") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "▁") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "next") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "Enter send") != null);
}

test "窄屏场景折叠侧栏并保留输入与提示" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    var g = try grid.Grid.init(a, 70, 24);
    defer g.deinit();
    const entries = [_]Entry{.{ .role = .user, .content = "hi" }};
    const scene = Scene{
        .model_name = "m.gguf",
        .arch = "Qwen3.5",
        .backend = "CPU",
        .view = .agent,
        .lang = .en,
        .state = .idle,
        .stats = .{ .context_used = 3, .context_max = 4096 },
        .entries = &entries,
        .input = "abc",
        .cursor = 3,
        .theme = .light,
        .glyphs = .{ .unicode = false },
    };
    try render(aa, &g, scene);
    const plain = try g.plainAlloc(a);
    defer a.free(plain);
    try std.testing.expect(std.mem.indexOf(u8, plain, "SESSION") == null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "+- CHAT") != null or std.mem.indexOf(u8, plain, "+- CHAT") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "MESSAGE") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "abc") != null);
}

test "帮助浮层覆盖主界面并列出快捷键" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    var g = try grid.Grid.init(a, 100, 30);
    defer g.deinit();
    const scene = Scene{
        .model_name = "m.gguf",
        .lang = .en,
        .state = .idle,
        .show_help = true,
        .glyphs = .{ .unicode = true },
    };
    try render(aa, &g, scene);
    const plain = try g.plainAlloc(a);
    defer a.free(plain);
    try std.testing.expect(std.mem.indexOf(u8, plain, "HELP") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "/clear") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "Ctrl+T") != null);
}

test "连续渲染不会污染只读字符串字面量" {
    // 曾把空状态欢迎语直接指向字面量，渲染结束的 allocator.free 会按调试分配器
    // 语义把字面量填成 0xAA，导致下一帧整行变成 U+FFFD。此用例钉住该回归。
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    var g = try grid.Grid.init(a, 120, 34);
    defer g.deinit();
    const first = Scene{ .model_name = "m.gguf", .view = .agent, .lang = .en, .state = .idle, .show_help = false };
    try render(aa, &g, first);
    const second = Scene{ .model_name = "m.gguf", .view = .agent, .lang = .en, .state = .idle, .show_help = true };
    try render(aa, &g, second);
    const plain = try g.plainAlloc(a);
    defer a.free(plain);
    try std.testing.expect(std.mem.indexOf(u8, plain, "Start a conversation") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "ï¿½") == null);
}

test "加载画面显示旋转指示符和模型路径" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    var g = try grid.Grid.init(a, 100, 28);
    defer g.deinit();
    const scene = Scene{
        .model_name = "Qwen3.8-27B-UD-IQ3_XXS.gguf",
        .model_path = "/mnt/models/Qwen3.8-27B-UD-IQ3_XXS.gguf",
        .lang = .en,
        .state = .loading,
        .tick = 3,
        .stats = .{ .live_elapsed_s = 1.7 },
    };
    try render(aa, &g, scene);
    const plain = try g.plainAlloc(a);
    defer a.free(plain);
    try std.testing.expect(std.mem.indexOf(u8, plain, "LOADING") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "Loading model") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "Qwen3.8-27B-UD-IQ3_XXS.gguf") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "elapsed 1.7s") != null);
}

test "对话滚动在流式增长时保持顶行并夹紧边界" {
    var st = ScrollState{ .scroll = 10, .total = 50 };
    var scene = Scene{ .scroll = 10, .scroll_state = &st };
    try std.testing.expectEqual(@as(usize, 10), resolveChatScroll(scene, 50, 20));
    scene.scroll = st.scroll;
    // 总行数从 50 增到 55，顶部行号保持 50-20-10 == 20，需要把偏移同步加 5。
    try std.testing.expectEqual(@as(usize, 15), resolveChatScroll(scene, 55, 20));
    try std.testing.expectEqual(@as(usize, 55), st.total);
    // 超过最大偏移时夹到底部，回到 scroll==0 后跟随最新输出。
    st.scroll = 100;
    try std.testing.expectEqual(@as(usize, 35), resolveChatScroll(scene, 55, 20));
    st.scroll = 0;
    try std.testing.expectEqual(@as(usize, 0), resolveChatScroll(scene, 80, 20));
    try std.testing.expectEqual(@as(usize, 0), resolveChatScroll(scene, 5, 20));
}

test "代码围栏按语言着色并保持缩进" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const p = palette(.dark);
    const base = sBase(p);
    const spans = try highlightCodeLine(aa, "def calc(x):  # note\n", .python, base, p);
    defer aa.free(spans);
    try std.testing.expect(spans.len >= 4);
    var has_kw = false;
    var has_fn = false;
    var has_num = false;
    var has_com = false;
    for (spans) |sp| {
        if (sp.style.fg != null and sp.style.fg.?.r == p.violet.r and sp.style.fg.?.g == p.violet.g) has_kw = true;
        if (sp.style.fg != null and sp.style.fg.?.r == p.cyan.r and sp.style.fg.?.g == p.cyan.g) has_fn = true;
        if (sp.style.fg != null and sp.style.fg.?.r == p.warn.r and sp.style.fg.?.g == p.warn.g) has_num = true;
        if (sp.style.fg != null and sp.style.fg.?.r == p.mute.r and sp.style.fg.?.g == p.mute.g) has_com = true;
    }
    try std.testing.expect(has_kw and has_fn and has_com);
    // 数字检查另起一行，避免注释吞掉它。
    const spans2 = try highlightCodeLine(aa, "value = 12345", .python, base, p);
    for (spans2) |sp| {
        if (sp.style.fg != null and sp.style.fg.?.r == p.warn.r and sp.style.fg.?.g == p.warn.g) has_num = true;
    }
    try std.testing.expect(has_num);

    var lines: std.ArrayList(VisualLine) = .empty;
    defer {
        for (lines.items) |ln| freeVisualLine(aa, ln);
        lines.deinit(aa);
    }
    try appendContentLines(aa, &lines, "```python\ndef f():\n    return 1\n```", 20, base, p);
    var found_indent = false;
    var found_code_span = false;
    for (lines.items) |ln| {
        if (std.mem.indexOf(u8, ln.text, "    return") != null) found_indent = true;
        if (ln.spans.len > 0) found_code_span = true;
    }
    try std.testing.expect(found_indent and found_code_span);
}

test "上下文百分比显示一位小数且输入框设置硬件光标位置" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    var g = try grid.Grid.init(a, 120, 34);
    defer g.deinit();
    const scene = Scene{
        .model_name = "m.gguf",
        .view = .agent,
        .lang = .en,
        .state = .idle,
        .stats = .{ .context_used = 30, .context_max = 4096 },
        .input = "你好",
        .cursor = 6,
        .glyphs = .{ .unicode = true },
    };
    try render(aa, &g, scene);
    const plain = try g.plainAlloc(a);
    defer a.free(plain);
    try std.testing.expect(std.mem.indexOf(u8, plain, "0.7%") != null);
    // 输入框在底部第三行，光标跟在 "› 你好" 之后。
    try std.testing.expect(g.cursor_y != null);
    try std.testing.expect(g.cursor_x != null);
    try std.testing.expectEqual(@as(usize, 31), g.cursor_y.?);
    try std.testing.expectEqual(@as(usize, 9), g.cursor_x.?);
}

test "默认监控面板展示引擎、性能、资源与活动日志并暴露标签点击区" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    var g = try grid.Grid.init(a, 120, 34);
    defer g.deinit();
    var hits: std.ArrayList(HitRegion) = .empty;
    defer hits.deinit(a);
    const logs = [_]LogEntry{
        .{ .text = "model loaded: m.gguf", .kind = .ok, .at_s = 1.2, .stamp = "12:34:56".* },
        .{ .text = "turn 1: prompt 30 tokens", .kind = .info, .at_s = 2.0, .stamp = "12:35:02".* },
    };
    const spark = [_]?f64{ 20, 35, 48, 42 };
    const scene = Scene{
        .model_name = "m.gguf",
        .arch = "Qwen4exp",
        .backend = "CUDA",
        .device = "RTX 3060",
        .lang = .en,
        .state = .idle,
        .stats = .{ .prefill_tok_s = 450.0, .decode_tok_s = 36.0, .turn_tokens = 12, .context_used = 30, .context_max = 4096, .spark = &spark },
        .resources = .{ .gpu_used_mb = 5400, .gpu_total_mb = 6144, .gpu_temp_c = 65, .gpu_power_w = 83.4, .gpu_power_limit_w = 115.0, .gpu_util_pct = 72.0, .ram_used_mb = 18000, .ram_total_mb = 32768, .cpu_pct = 37.0 },
        .logs = &logs,
        .glyphs = .{ .unicode = true },
        .hit_sink = &hits,
        .hit_allocator = a,
    };
    try render(aa, &g, scene);
    const plain = try g.plainAlloc(a);
    defer a.free(plain);
    try std.testing.expect(std.mem.indexOf(u8, plain, "MONITOR") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "AGENT") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "ENGINE") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "PERFORMANCE") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "RESOURCES") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "ACTIVITY") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "MESSAGE") == null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "12:34:56") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "model loaded: m.gguf") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "GPU VRAM") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "GPU Temp") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "65 C") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "GPU Power") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "83.4 / 115 W") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "GPU Util") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "72%") != null);
    var saw_monitor = false;
    var saw_agent = false;
    for (hits.items) |h| {
        if (h.action == .tab_monitor and h.y == 1) saw_monitor = true;
        if (h.action == .tab_agent and h.y == 1) saw_agent = true;
    }
    try std.testing.expect(saw_monitor and saw_agent);
}

test "默认中文界面并在右上角提供中英文切换" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    var g = try grid.Grid.init(a, 120, 34);
    defer g.deinit();
    var hits: std.ArrayList(HitRegion) = .empty;
    defer hits.deinit(a);
    var scene = Scene{
        .model_name = "m.gguf",
        .arch = "Qwen4exp",
        .backend = "CUDA",
        .device = "RTX 3060",
        .state = .idle,
        .stats = .{ .context_used = 30, .context_max = 4096 },
        .resources = .{ .gpu_used_mb = 5400, .gpu_total_mb = 6144, .gpu_temp_c = 65, .gpu_power_w = 83.4, .gpu_power_limit_w = 115.0, .gpu_util_pct = 72.0, .ram_used_mb = 18000, .ram_total_mb = 32768, .cpu_pct = 37.0 },
        .glyphs = .{ .unicode = true },
        .hit_sink = &hits,
        .hit_allocator = a,
    };
    try render(aa, &g, scene);
    const zh_plain = try g.plainAlloc(a);
    defer a.free(zh_plain);
    try std.testing.expect(std.mem.indexOf(u8, zh_plain, "悟空") != null);
    try std.testing.expect(std.mem.indexOf(u8, zh_plain, "WUKONG") == null);
    try std.testing.expect(std.mem.indexOf(u8, zh_plain, "监控") != null);
    try std.testing.expect(std.mem.indexOf(u8, zh_plain, "对话") != null);
    try std.testing.expect(std.mem.indexOf(u8, zh_plain, "引擎") != null);
    try std.testing.expect(std.mem.indexOf(u8, zh_plain, "性能") != null);
    try std.testing.expect(std.mem.indexOf(u8, zh_plain, "资源") != null);
    try std.testing.expect(std.mem.indexOf(u8, zh_plain, "活动") != null);
    try std.testing.expect(std.mem.indexOf(u8, zh_plain, "显存") != null);
    try std.testing.expect(std.mem.indexOf(u8, zh_plain, "GPU 温度") != null);
    try std.testing.expect(std.mem.indexOf(u8, zh_plain, "GPU 功耗") != null);
    try std.testing.expect(std.mem.indexOf(u8, zh_plain, "GPU 利用率") != null);
    try std.testing.expect(std.mem.indexOf(u8, zh_plain, "MONITOR") == null);
    var saw_zh = false;
    var saw_en = false;
    for (hits.items) |h| {
        if (h.action == .lang_zh and h.y == 1) saw_zh = true;
        if (h.action == .lang_en and h.y == 1) saw_en = true;
    }
    try std.testing.expect(saw_zh and saw_en);

    scene.lang = .en;
    hits.clearRetainingCapacity();
    try render(aa, &g, scene);
    const en_plain = try g.plainAlloc(a);
    defer a.free(en_plain);
    try std.testing.expect(std.mem.indexOf(u8, en_plain, "MONITOR") != null);
    try std.testing.expect(std.mem.indexOf(u8, en_plain, "ENGINE") != null);
    try std.testing.expect(std.mem.indexOf(u8, en_plain, "RESOURCES") != null);
    try std.testing.expect(std.mem.indexOf(u8, en_plain, "GPU Temp") != null);
    try std.testing.expect(std.mem.indexOf(u8, en_plain, "监控") == null);
}

test "窄屏监控面板折叠为 OVERVIEW 与 ACTIVITY" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    var g = try grid.Grid.init(a, 70, 24);
    defer g.deinit();
    const scene = Scene{
        .model_name = "m.gguf",
        .arch = "Qwen4exp",
        .backend = "CPU",
        .lang = .en,
        .state = .idle,
        .stats = .{ .context_used = 3, .context_max = 4096 },
        .glyphs = .{ .unicode = false },
    };
    try render(aa, &g, scene);
    const plain = try g.plainAlloc(a);
    defer a.free(plain);
    try std.testing.expect(std.mem.indexOf(u8, plain, "OVERVIEW") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "ACTIVITY") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "MESSAGE") == null);
}

test "markdown 渲染标题/粗体/行内代码/列表/引用/代码围栏/表格" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const p = palette(.dark);
    const base = sBase(p);
    var lines: std.ArrayList(VisualLine) = .empty;
    defer {
        for (lines.items) |ln| freeVisualLine(aa, ln);
        lines.deinit(aa);
    }
    const md =
        "# 标题\n" ++
        "\n" ++
        "这是 **粗体** 与 `code()` 以及 ~~删除~~ 和 [链接](https://example.com)\n" ++
        "- 列表项\n" ++
        "1. 有序项\n" ++
        "> 引用内容\n" ++
        "---\n" ++
        "```python\n" ++
        "def f():\n" ++
        "    return 1\n" ++
        "```\n" ++
        "| 名称 | 值 |\n" ++
        "| --- | --- |\n" ++
        "| a | 1 |\n";
    try appendContentLines(aa, &lines, md, 60, base, p);
    var joined: std.ArrayList(u8) = .empty;
    defer joined.deinit(aa);
    var saw_bold = false;
    var saw_code_style = false;
    var saw_bullet = false;
    var saw_quote = false;
    var saw_ordered = false;
    var saw_fence = false;
    var saw_rule = false;
    var saw_table = false;
    for (lines.items) |ln| {
        try joined.appendSlice(aa, ln.text);
        try joined.append(aa, '\n');
        for (ln.spans) |sp| {
            if (sp.style.bold and sp.style.fg != null and sp.style.fg.?.r == p.fg.r and sp.style.fg.?.b == p.fg.b) saw_bold = true;
            if (sp.style.bg != null and sp.style.bg.?.r == p.code_bg.r and sp.style.bg.?.g == p.code_bg.g) saw_code_style = true;
        }
        if (std.mem.startsWith(u8, ln.text, "- 列表项")) saw_bullet = true;
        if (std.mem.startsWith(u8, ln.text, "1. 有序项")) saw_ordered = true;
        if (std.mem.startsWith(u8, ln.text, "│ 引用内容")) saw_quote = true;
        if (std.mem.indexOf(u8, ln.text, "╭─ python") != null) saw_fence = true;
        if (std.mem.startsWith(u8, ln.text, "───")) saw_rule = true;
        if (std.mem.indexOf(u8, ln.text, "名称") != null and std.mem.indexOf(u8, ln.text, "│") != null) saw_table = true;
    }
    const text = joined.items;
    try std.testing.expect(std.mem.indexOf(u8, text, "# 标题") == null);
    try std.testing.expect(std.mem.indexOf(u8, text, "▌ 标题") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "**") == null);
    try std.testing.expect(std.mem.indexOf(u8, text, "粗体") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "`") == null);
    try std.testing.expect(std.mem.indexOf(u8, text, "code()") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "~~") == null);
    try std.testing.expect(std.mem.indexOf(u8, text, "https://example.com") == null);
    try std.testing.expect(std.mem.indexOf(u8, text, "链接") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "def f():") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "```") == null);
    try std.testing.expect(saw_bold and saw_code_style and saw_bullet and saw_quote and saw_ordered and saw_fence and saw_rule and saw_table);
}

test "表格按 emoji 列宽对齐并渲染单元格内粗体" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const p = palette(.dark);
    const base = sBase(p);
    var lines: std.ArrayList(VisualLine) = .empty;
    defer {
        for (lines.items) |ln| freeVisualLine(aa, ln);
        lines.deinit(aa);
    }
    const md =
        "| 名称 | 状态 |\n" ++
        "| --- | --- |\n" ++
        "| **abc** | ✅ |\n" ++
        "| x | 😀 |\n" ++
        "| y | 👨‍👩‍👧 |\n";
    try appendContentLines(aa, &lines, md, 40, base, p);
    var row_width: ?usize = null;
    var saw_abc = false;
    var saw_bold_abc = false;
    var saw_emoji = false;
    for (lines.items) |ln| {
        if (std.mem.indexOf(u8, ln.text, "│") != null and std.mem.indexOf(u8, ln.text, "─") == null) {
            const w = width.utf8Width(ln.text);
            if (row_width) |rw| {
                try std.testing.expectEqual(rw, w);
            } else {
                row_width = w;
            }
        }
        if (std.mem.indexOf(u8, ln.text, "abc")) |abc_at| {
            saw_abc = true;
            try std.testing.expect(std.mem.indexOf(u8, ln.text, "**") == null);
            for (ln.spans) |sp| {
                if (sp.start <= abc_at and sp.end >= abc_at + 3 and sp.style.bold) saw_bold_abc = true;
            }
        }
        if (std.mem.indexOf(u8, ln.text, "✅") != null or std.mem.indexOf(u8, ln.text, "😀") != null or std.mem.indexOf(u8, ln.text, "👨‍👩‍👧") != null) {
            saw_emoji = true;
        }
    }
    try std.testing.expect(saw_abc and saw_bold_abc and saw_emoji);
    // 两列宽度分别由 “名称/abc” 与 “状态/emoji” 决定：4 + 3 + 4 + 外框 4 = 15 列。
    try std.testing.expectEqual(@as(usize, 15), row_width.?);
    var saw_top = false;
    var saw_bottom = false;
    for (lines.items) |ln| {
        if (std.mem.startsWith(u8, ln.text, "╭─") and std.mem.indexOf(u8, ln.text, "┬") != null) saw_top = true;
        if (std.mem.startsWith(u8, ln.text, "╰─") and std.mem.indexOf(u8, ln.text, "┴") != null) saw_bottom = true;
    }
    try std.testing.expect(saw_top and saw_bottom);
}

test "思考与工具默认折叠并可点击展开" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    var g = try grid.Grid.init(a, 120, 34);
    defer g.deinit();
    var hits: std.ArrayList(HitRegion) = .empty;
    defer hits.deinit(a);
    var entries = [_]Entry{
        .{ .role = .user, .content = "问题" },
        .{
            .role = .assistant,
            .content = "答案",
            .reasoning = "先分析隐藏推理",
            .tool_lines = &.{"search(\"abc\")"},
        },
    };
    const scene = Scene{
        .model_name = "m.gguf",
        .view = .agent,
        .lang = .en,
        .state = .idle,
        .entries = &entries,
        .glyphs = .{ .unicode = true },
        .hit_sink = &hits,
        .hit_allocator = a,
    };
    const test_glyphs = Glyphs{ .unicode = true };
    const closed_thinking = try std.fmt.allocPrint(aa, "{s} Thinking", .{test_glyphs.triClosed()});
    const open_thinking = try std.fmt.allocPrint(aa, "{s} Thinking", .{test_glyphs.triOpen()});
    const closed_tools = try std.fmt.allocPrint(aa, "{s} Tools", .{test_glyphs.triClosed()});
    const open_tools = try std.fmt.allocPrint(aa, "{s} Tools", .{test_glyphs.triOpen()});
    try render(aa, &g, scene);
    const folded = try g.plainAlloc(a);
    defer a.free(folded);
    try std.testing.expect(std.mem.indexOf(u8, folded, closed_thinking) != null);
    try std.testing.expect(std.mem.indexOf(u8, folded, closed_tools) != null);
    try std.testing.expect(std.mem.indexOf(u8, folded, "先分析隐藏推理") == null);
    try std.testing.expect(std.mem.indexOf(u8, folded, "search") == null);
    var r_hit: ?HitRegion = null;
    var t_hit: ?HitRegion = null;
    for (hits.items) |h| {
        if (h.action == .toggle_reasoning) r_hit = h;
        if (h.action == .toggle_tools) t_hit = h;
    }
    try std.testing.expect(r_hit != null and t_hit != null);
    try std.testing.expectEqual(@as(usize, 1), r_hit.?.index);
    try std.testing.expectEqual(@as(usize, 1), t_hit.?.index);

    entries[1].reasoning_open = true;
    entries[1].tools_open = true;
    hits.clearRetainingCapacity();
    try render(aa, &g, scene);
    const opened = try g.plainAlloc(a);
    defer a.free(opened);
    try std.testing.expect(std.mem.indexOf(u8, opened, open_thinking) != null);
    try std.testing.expect(std.mem.indexOf(u8, opened, open_tools) != null);
    try std.testing.expect(std.mem.indexOf(u8, opened, "先分析隐藏推理") != null);
    try std.testing.expect(std.mem.indexOf(u8, opened, "search") != null);
}

test "悬停未选中标签与折叠标题时高亮，离开后恢复" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    var g = try grid.Grid.init(a, 120, 34);
    defer g.deinit();
    var hits: std.ArrayList(HitRegion) = .empty;
    defer hits.deinit(a);

    // 头部：悬停未选中的语言切换时，单元格带下划线且底色与未悬停不同。
    var scene = Scene{
        .model_name = "m.gguf",
        .state = .idle,
        .stats = .{ .context_used = 30, .context_max = 4096 },
        .glyphs = .{ .unicode = true },
        .hit_sink = &hits,
        .hit_allocator = a,
    };
    try render(aa, &g, scene);
    var en_hit: ?HitRegion = null;
    for (hits.items) |h| {
        if (h.action == .lang_en) en_hit = h;
    }
    try std.testing.expect(en_hit != null);
    const idle_style = g.cells[en_hit.?.y * g.w + en_hit.?.x].style;
    try std.testing.expect(!idle_style.underline);
    scene.hover = .{ .action = .lang_en, .index = 0 };
    hits.clearRetainingCapacity();
    try render(aa, &g, scene);
    const hover_style = g.cells[en_hit.?.y * g.w + en_hit.?.x].style;
    try std.testing.expect(hover_style.underline);
    try std.testing.expect(hover_style.bold);
    try std.testing.expect(!std.meta.eql(idle_style.bg, hover_style.bg));
    // 未选中悬停：前景提亮到全亮，底色只用略亮的 hover_bg，不换强调色。
    try std.testing.expectEqual(DARK.fg, hover_style.fg.?);
    try std.testing.expectEqual(DARK.hover_bg, hover_style.bg.?);
    try std.testing.expect(!std.meta.eql(DARK.accent, hover_style.bg.?));

    // 折叠标题：悬停思考标题时带下划线并铺略亮的悬停底色。
    const entries = [_]Entry{
        .{ .role = .user, .content = "问题" },
        .{ .role = .assistant, .content = "答案", .reasoning = "隐藏推理" },
    };
    var agent_scene = Scene{
        .model_name = "m.gguf",
        .view = .agent,
        .lang = .en,
        .state = .idle,
        .entries = &entries,
        .glyphs = .{ .unicode = true },
        .hit_sink = &hits,
        .hit_allocator = a,
    };
    hits.clearRetainingCapacity();
    try render(aa, &g, agent_scene);
    var r_hit: ?HitRegion = null;
    for (hits.items) |h| {
        if (h.action == .toggle_reasoning) r_hit = h;
    }
    try std.testing.expect(r_hit != null);
    try std.testing.expect(!g.cells[r_hit.?.y * g.w + r_hit.?.x].style.underline);
    agent_scene.hover = .{ .action = .toggle_reasoning, .index = r_hit.?.index };
    hits.clearRetainingCapacity();
    try render(aa, &g, agent_scene);
    const head_style = g.cells[r_hit.?.y * g.w + r_hit.?.x].style;
    try std.testing.expect(head_style.underline);
    try std.testing.expect(head_style.bold);
    try std.testing.expectEqual(DARK.hover_bg, head_style.bg.?);
}

test "AGENT 生成期间最近用户输入固定在大模型输出上方" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    var g = try grid.Grid.init(a, 100, 30);
    defer g.deinit();
    const prompt = "请详细解释量子纠缠";
    const entries = [_]Entry{
        .{ .role = .user, .content = "上一轮问题" },
        .{ .role = .assistant, .content = "上一轮回答" },
    };
    const scene = Scene{
        .model_name = "m.gguf",
        .view = .agent,
        .lang = .en,
        .state = .generating,
        .last_prompt = prompt,
        .entries = &entries,
        .live_content = "正在生成的回答",
        .stats = .{ .live_elapsed_s = 1.3, .current_tok_s = 33.0 },
        .glyphs = .{ .unicode = true },
    };
    try render(aa, &g, scene);
    const plain = try g.plainAlloc(a);
    defer a.free(plain);
    // 不再使用输入框上方的独立 YOU 面板。
    try std.testing.expect(std.mem.indexOf(u8, plain, "╭─ YOU") == null);
    const prompt_at = std.mem.indexOf(u8, plain, prompt) orelse return error.TestUnexpectedResult;
    const reply_at = std.mem.indexOf(u8, plain, "正在生成的回答") orelse return error.TestUnexpectedResult;
    const tail = plain[prompt_at + prompt.len ..];
    const wukong_at = prompt_at + prompt.len + (std.mem.indexOf(u8, tail, "WUKONG") orelse return error.TestUnexpectedResult);
    const msg_at = std.mem.indexOf(u8, plain, "MESSAGE") orelse return error.TestUnexpectedResult;
    // 时间顺序：用户输入在 WUKONG 输出之前，WUKONG 在输入框之前；旧轮次在生成期间隐藏。
    try std.testing.expect(prompt_at < wukong_at);
    try std.testing.expect(wukong_at < reply_at);
    try std.testing.expect(reply_at < msg_at);
    try std.testing.expect(std.mem.indexOf(u8, plain, "上一轮问题") == null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "上一轮回答") == null);
    // 卡片标题仍是 CHAT，用户输入属于对话区而不是独立底栏。
    try std.testing.expect(std.mem.indexOf(u8, plain, "╭─ CHAT") != null);
}
