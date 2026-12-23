//! 终端显示宽度与 UTF-8 辅助：保证中文、组合字符、控制字节在网格里不串列。
const std = @import("std");

/// 返回码点占用的终端列数（0 表示组合符/零宽，2 表示 CJK、全角与 emoji）。
pub fn codepointWidth(cp: u21) u2 {
    if (cp == 0) return 0;
    if (cp < 0x20 or (cp >= 0x7f and cp < 0xa0)) return 0;
    if (isCombining(cp)) return 0;
    // 区域指示符成对组成国旗，单码点按 1 列，由 nextCluster 合并为 2 列。
    if (cp >= 0x1f1e6 and cp <= 0x1f1ff) return 1;
    if (isWide(cp)) return 2;
    if (isEmojiWide(cp)) return 2;
    return 1;
}

fn isCombining(cp: u21) bool {
    return (cp >= 0x0300 and cp <= 0x036f) or
        (cp >= 0x0483 and cp <= 0x0489) or
        (cp >= 0x0591 and cp <= 0x05bd) or
        (cp >= 0x0610 and cp <= 0x061a) or
        (cp >= 0x064b and cp <= 0x065f) or
        (cp >= 0x1ab0 and cp <= 0x1aff) or
        (cp >= 0x1dc0 and cp <= 0x1dff) or
        (cp >= 0x200b and cp <= 0x200f) or
        (cp >= 0x20d0 and cp <= 0x20ff) or
        (cp >= 0x1f3fb and cp <= 0x1f3ff) or
        (cp >= 0xfe00 and cp <= 0xfe0f) or
        (cp >= 0xfe20 and cp <= 0xfe2f) or
        (cp >= 0xe0020 and cp <= 0xe007f) or
        cp == 0xfeff;
}

fn isWide(cp: u21) bool {
    return (cp >= 0x1100 and cp <= 0x115f) or
        cp == 0x2329 or cp == 0x232a or
        (cp >= 0x2e80 and cp <= 0x303e) or
        (cp >= 0x3041 and cp <= 0x33ff) or
        (cp >= 0x3400 and cp <= 0x4dbf) or
        (cp >= 0x4e00 and cp <= 0x9fff) or
        (cp >= 0xa000 and cp <= 0xa4cf) or
        (cp >= 0xa960 and cp <= 0xa97f) or
        (cp >= 0xac00 and cp <= 0xd7a3) or
        (cp >= 0xf900 and cp <= 0xfaff) or
        (cp >= 0xfe10 and cp <= 0xfe19) or
        (cp >= 0xfe30 and cp <= 0xfe6f) or
        (cp >= 0xff00 and cp <= 0xff60) or
        (cp >= 0xffe0 and cp <= 0xffe6) or
        (cp >= 0x20000 and cp <= 0x3fffd);
}

/// 默认以 emoji 形式显示的码点（Unicode Emoji_Presentation 的常见区段）。
fn isEmojiWide(cp: u21) bool {
    return (cp >= 0x1f000 and cp <= 0x1faff) or
        (cp >= 0x231a and cp <= 0x231b) or
        (cp >= 0x23e9 and cp <= 0x23ec) or
        cp == 0x23f0 or cp == 0x23f3 or
        (cp >= 0x25fd and cp <= 0x25fe) or
        (cp >= 0x2614 and cp <= 0x2615) or
        (cp >= 0x2648 and cp <= 0x2653) or
        cp == 0x267f or cp == 0x2693 or cp == 0x26a1 or
        (cp >= 0x26aa and cp <= 0x26ab) or
        (cp >= 0x26bd and cp <= 0x26be) or
        (cp >= 0x26c4 and cp <= 0x26c5) or
        cp == 0x26ce or cp == 0x26d4 or cp == 0x26ea or
        (cp >= 0x26f2 and cp <= 0x26f3) or cp == 0x26f5 or cp == 0x26fa or cp == 0x26fd or
        cp == 0x2705 or (cp >= 0x270a and cp <= 0x270b) or cp == 0x2728 or
        cp == 0x274c or cp == 0x274e or (cp >= 0x2753 and cp <= 0x2755) or cp == 0x2757 or
        (cp >= 0x2795 and cp <= 0x2797) or cp == 0x27b0 or cp == 0x27bf or
        (cp >= 0x2b1b and cp <= 0x2b1c) or cp == 0x2b50 or cp == 0x2b55;
}

/// 可能带变体选择符 FE0F 切换为 emoji 呈现的符号。
fn isEmojiCapable(cp: u21) bool {
    return (cp >= 0x1f000 and cp <= 0x1faff) or
        (cp >= 0x2190 and cp <= 0x21ff) or
        (cp >= 0x2300 and cp <= 0x27bf) or
        (cp >= 0x2900 and cp <= 0x2bff) or
        cp == 0x3030 or cp == 0x303d or cp == 0x3297 or cp == 0x3299;
}

pub const Decoded = struct {
    cp: u21,
    len: usize,
};

/// 一个终端字形簇：基础码点加上组合符、变体选择符、肤色修饰和 ZWJ 连接部分。
pub const Cluster = struct {
    cp: u21,
    /// 整个簇占用的字节数。
    len: usize,
    /// 首个码点的字节数。
    first_len: usize,
    /// 整个簇占用的终端列数。
    cols: u2,
};

/// 从字节串解出一个码点；非法字节按 U+FFFD 单字节前进，避免渲染阶段死循环。
pub fn decodeNext(bytes: []const u8, i: usize) Decoded {
    if (i >= bytes.len) return .{ .cp = 0, .len = 0 };
    const b = bytes[i];
    if (b < 0x80) return .{ .cp = b, .len = 1 };
    const n = std.unicode.utf8ByteSequenceLength(b) catch return .{ .cp = 0xfffd, .len = 1 };
    if (i + n > bytes.len) return .{ .cp = 0xfffd, .len = 1 };
    const cp = std.unicode.utf8Decode(bytes[i .. i + n]) catch return .{ .cp = 0xfffd, .len = 1 };
    return .{ .cp = cp, .len = n };
}

/// 解析下一个字形簇并计算终端列数：组合符零宽、FE0F 触发 emoji 宽度 2、
/// ZWJ 连接多个码点仍按一个 2 列宽字形处理、成对区域指示符算国旗 2 列。
pub fn nextCluster(bytes: []const u8, i: usize) Cluster {
    const first = decodeNext(bytes, i);
    if (first.len == 0) return .{ .cp = 0, .len = 0, .first_len = 0, .cols = 0 };
    const cp = first.cp;
    var len = first.len;
    var cols = codepointWidth(cp);
    if (first.len == 1 and (cp < 0x20 or cp == 0x7f)) {
        return .{ .cp = cp, .len = len, .first_len = first.len, .cols = 0 };
    }
    // 成对区域指示符（国旗）。
    if (cp >= 0x1f1e6 and cp <= 0x1f1ff) {
        if (i + len < bytes.len) {
            const nxt = decodeNext(bytes, i + len);
            if (nxt.len > 0 and nxt.cp >= 0x1f1e6 and nxt.cp <= 0x1f1ff) {
                len += nxt.len;
                cols = 2;
            }
        }
        return .{ .cp = cp, .len = len, .first_len = first.len, .cols = cols };
    }
    if (cols == 0) return .{ .cp = cp, .len = len, .first_len = first.len, .cols = 0 };
    while (i + len < bytes.len) {
        const next = decodeNext(bytes, i + len);
        if (next.len == 0) break;
        const nc = next.cp;
        if (nc == 0x200d) {
            len += next.len;
            if (i + len < bytes.len) {
                const joined = decodeNext(bytes, i + len);
                if (joined.len > 0 and joined.cp != 0x200d) {
                    len += joined.len;
                }
            }
            if (cols < 2) cols = 2;
            continue;
        }
        if (nc == 0xfe0f) {
            len += next.len;
            if (cols < 2 and isEmojiCapable(cp)) cols = 2;
            continue;
        }
        if (isCombining(nc)) {
            len += next.len;
            continue;
        }
        break;
    }
    return .{ .cp = cp, .len = len, .first_len = first.len, .cols = cols };
}

/// 字节串在终端里占用的列数。
pub fn utf8Width(bytes: []const u8) usize {
    var w: usize = 0;
    var i: usize = 0;
    while (i < bytes.len) {
        const c = nextCluster(bytes, i);
        if (c.len == 0) break;
        w += c.cols;
        i += c.len;
    }
    return w;
}

/// 最大的一处 UTF-8 合法前缀长度；流式解码时常把多字节字符切开。
pub fn completeUtf8Len(bytes: []const u8) usize {
    if (std.unicode.utf8ValidateSlice(bytes)) return bytes.len;
    var i: usize = 0;
    while (i < bytes.len) {
        const b = bytes[i];
        if (b < 0x80) {
            i += 1;
            continue;
        }
        const n = std.unicode.utf8ByteSequenceLength(b) catch return i;
        if (i + n > bytes.len) return i;
        _ = std.unicode.utf8Decode(bytes[i .. i + n]) catch return i;
        i += n;
    }
    return i;
}

/// 按显示宽度截断，结果一定不超过 `max_cols` 列，且不会切断 UTF-8 或 emoji 字形簇。
pub fn truncateToWidth(allocator: std.mem.Allocator, bytes: []const u8, max_cols: usize) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var cols: usize = 0;
    var i: usize = 0;
    while (i < bytes.len) {
        const c = nextCluster(bytes, i);
        if (c.len == 0) break;
        if (c.cp == '\n' or c.cp == '\r') break;
        if (cols + c.cols > max_cols) break;
        try out.appendSlice(allocator, bytes[i .. i + c.len]);
        cols += c.cols;
        i += c.len;
    }
    return out.toOwnedSlice(allocator);
}

/// 带省略号的截断（用于标题/路径等单行元素）。
pub fn ellipsize(allocator: std.mem.Allocator, bytes: []const u8, max_cols: usize, ellipsis: []const u8) ![]u8 {
    if (utf8Width(bytes) <= max_cols) return allocator.dupe(u8, bytes);
    if (max_cols == 0) return allocator.dupe(u8, "");
    const ell_w = utf8Width(ellipsis);
    if (max_cols <= ell_w) return truncateToWidth(allocator, ellipsis, max_cols);
    const prefix = try truncateToWidth(allocator, bytes, max_cols - ell_w);
    const out = try std.mem.concat(allocator, u8, &.{ prefix, ellipsis });
    allocator.free(prefix);
    return out;
}

/// 中段省略：保留开头和结尾，适合文件路径与模型名。
pub fn middleEllipsize(allocator: std.mem.Allocator, bytes: []const u8, max_cols: usize, ellipsis: []const u8) ![]u8 {
    if (utf8Width(bytes) <= max_cols) return allocator.dupe(u8, bytes);
    const ell_w = utf8Width(ellipsis);
    if (max_cols <= ell_w + 2) return ellipsize(allocator, bytes, max_cols, ellipsis);
    const room = max_cols - ell_w;
    const head_budget = room * 2 / 5;
    const tail_budget = room - head_budget;
    // 先收集每个字形簇的字节区间与列宽，按列数取头尾。
    var starts: std.ArrayList(usize) = .empty;
    defer starts.deinit(allocator);
    var widths: std.ArrayList(u2) = .empty;
    defer widths.deinit(allocator);
    var i: usize = 0;
    while (i < bytes.len) {
        const c = nextCluster(bytes, i);
        if (c.len == 0) break;
        try starts.append(allocator, i);
        try widths.append(allocator, c.cols);
        i += c.len;
    }
    try starts.append(allocator, bytes.len);
    const n = widths.items.len;
    var head_cols: usize = 0;
    var head_n: usize = 0;
    while (head_n < n) : (head_n += 1) {
        const w = widths.items[head_n];
        if (head_cols + w > head_budget) break;
        head_cols += w;
    }
    var tail_cols: usize = 0;
    var tail_n: usize = 0;
    while (tail_n < n - head_n) : (tail_n += 1) {
        const idx = n - 1 - tail_n;
        const w = widths.items[idx];
        if (tail_cols + w > tail_budget) break;
        tail_cols += w;
    }
    const tail_start = n - tail_n;
    const out = try std.mem.concat(allocator, u8, &.{
        bytes[0..starts.items[head_n]],
        ellipsis,
        bytes[starts.items[tail_start]..],
    });
    return out;
}

test "emoji 与组合字形簇按终端列数计算宽度" {
    try std.testing.expectEqual(@as(u2, 2), codepointWidth(0x1f600));
    try std.testing.expectEqual(@as(u2, 2), codepointWidth(0x2705));
    try std.testing.expectEqual(@as(u2, 0), codepointWidth(0xfe0f));
    try std.testing.expectEqual(@as(usize, 2), utf8Width("😀"));
    try std.testing.expectEqual(@as(usize, 2), utf8Width("✅"));
    // 文本符号加 FE0F 切成 emoji 呈现，总宽仍为 2。
    try std.testing.expectEqual(@as(usize, 2), utf8Width("⚙️"));
    // ZWJ 家庭与国旗序列都按一个 2 列宽字形处理。
    try std.testing.expectEqual(@as(usize, 2), utf8Width("👨‍👩‍👧"));
    try std.testing.expectEqual(@as(usize, 2), utf8Width("🇨🇳"));
    try std.testing.expectEqual(@as(usize, 4), utf8Width("a😀b"));
    const cut = try truncateToWidth(std.testing.allocator, "a😀b", 3);
    defer std.testing.allocator.free(cut);
    try std.testing.expectEqualStrings("a😀", cut);
}
