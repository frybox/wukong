// wukong 本地脑模型表与分级配脑（FR-2.2）
//
// 纯数据 + 纯函数：模型目录（GGUF 名 / 家族 / 参数量 / 上下文 / 约略体积）
// 与硬件档位 → 模型/量化推荐。无 IO（除 detectHardware 读 /proc/meminfo）。
// 分级依据：系统内存（CPU 推理档）为主、显存（GPU 档）加分；M1 只做内存
// 档，显存检测留 GPU 检测落地后接入（现恒 0）。用户可显式覆盖由上层
// `wukong model serve --model` 类命令承担，本模块只给默认推荐。

const std = @import("std");
const builtin = @import("builtin");

/// 硬件档位（内存/显存 → 推理能力档）。
pub const Tier = enum {
    /// 内存 <8GB：只能跑轻量模型（0.6b/1.7b）。
    basic,
    /// 内存 8–16GB：标准档（4b）。
    std,
    /// 内存 16–32GB：增强档（8b/14b）。
    strong,
    /// 内存 >=32GB：旗舰档（14b/32b）。
    max,

    pub fn label(self: Tier) []const u8 {
        return switch (self) {
            .basic => "basic",
            .std => "std",
            .strong => "strong",
            .max => "max",
        };
    }

    pub fn display(self: Tier) []const u8 {
        return switch (self) {
            .basic => "入门",
            .std => "标准",
            .strong => "增强",
            .max => "旗舰",
        };
    }
};

/// 模型目录条目（GGUF 模型）。体积为 Q4_K_M 量化的约略值（M1 仅展示，
/// 真实下载/校验在 FR-2.1 落地后接入）。
pub const Model = struct {
    name: []const u8,
    family: []const u8,
    /// 参数量显示串（如 "0.6B"）。
    params: []const u8,
    /// 上下文长度（tokens）。
    context: u32,
    /// Q4_K_M 约略体积（MB）。
    size_mb: u32,
};

/// 内置模型目录（Qwen3 系列，大小升序；mock 默认模型 qwen3-4b-instruct 居 std 档）。
pub const catalog = [_]Model{
    .{ .name = "qwen3-0.6b-instruct", .family = "qwen3", .params = "0.6B", .context = 32768, .size_mb = 500 },
    .{ .name = "qwen3-1.7b-instruct", .family = "qwen3", .params = "1.7B", .context = 32768, .size_mb = 1200 },
    .{ .name = "qwen3-4b-instruct", .family = "qwen3", .params = "4B", .context = 32768, .size_mb = 2500 },
    .{ .name = "qwen3-8b-instruct", .family = "qwen3", .params = "8B", .context = 32768, .size_mb = 4900 },
    .{ .name = "qwen3-14b-instruct", .family = "qwen3", .params = "14B", .context = 32768, .size_mb = 9100 },
    .{ .name = "qwen3-32b-instruct", .family = "qwen3", .params = "32B", .context = 32768, .size_mb = 19500 },
};

/// 硬件探测结果（内存 MB / 显存 MB）。
pub const Hardware = struct {
    ram_mb: u64,
    vram_mb: u64,
};

/// 分级推荐结果（模型名 / 量化 / 约略体积 / 分级依据文案）。
pub const Recommendation = struct {
    tier: Tier,
    model: []const u8,
    quant: []const u8,
    size_mb: u32,
    reason: []const u8,
};

/// 内存档边界（MB）。基本按"模型体积 ≤ 内存 ~25–30%"留推理余量。
const ram_std_min: u64 = 8 * 1024;
const ram_strong_min: u64 = 16 * 1024;
const ram_max_min: u64 = 32 * 1024;
/// 显存加分阈值（MB）：>=8GB 显存 → 升一档（GPU 卸载推理）。
const vram_boost_min: u64 = 8 * 1024;

/// 硬件档位（纯函数）：内存定档，显存加分（封顶 max）。
pub fn tierFor(h: Hardware) Tier {
    var t: Tier = if (h.ram_mb < ram_std_min)
        .basic
    else if (h.ram_mb < ram_strong_min)
        .std
    else if (h.ram_mb < ram_max_min)
        .strong
    else
        .max;
    if (h.vram_mb >= vram_boost_min) {
        t = switch (t) {
            .basic => .std,
            .std => .strong,
            .strong => .max,
            .max => .max,
        };
    }
    return t;
}

/// 档位 → 推荐模型与量化（纯函数；reason 为中文分级依据）。
pub fn recommendFor(h: Hardware) Recommendation {
    const t = tierFor(h);
    return switch (t) {
        .basic => .{
            .tier = t,
            .model = "qwen3-0.6b-instruct",
            .quant = "Q4_K_M",
            .size_mb = 500,
            .reason = "内存不足 8GB（CPU 推理）：推荐轻量模型，Q4_K_M 约 0.5GB，留足运行余量",
        },
        .std => .{
            .tier = t,
            .model = "qwen3-4b-instruct",
            .quant = "Q4_K_M",
            .size_mb = 2500,
            .reason = "内存 8–16GB（CPU 推理）：标准档，Q4_K_M 约 2.5GB，兼顾质量与余量",
        },
        .strong => .{
            .tier = t,
            .model = "qwen3-8b-instruct",
            .quant = "Q4_K_M",
            .size_mb = 4900,
            .reason = "内存 16–32GB（CPU 推理）：增强档，Q4_K_M 约 4.9GB",
        },
        .max => .{
            .tier = t,
            .model = "qwen3-14b-instruct",
            .quant = "Q4_K_M",
            .size_mb = 9100,
            .reason = "内存 >=32GB（CPU 推理）：旗舰档，Q4_K_M 约 9.1GB，可再上 32b",
        },
    };
}

/// 探测硬件（Linux 读 /proc/meminfo MemTotal；M1 无 GPU 检测 → 显存 0）。
pub fn detectHardware(a: std.mem.Allocator) !Hardware {
    if (builtin.os.tag != .linux) return error.NotSupported;
    var ram_mb: u64 = 0;
    {
        const content = try readMeminfo(a);
        defer a.free(content);
        if (std.mem.indexOf(u8, content, "MemTotal:")) |idx| {
            const rest = content[idx + "MemTotal:".len ..];
            var it = std.mem.tokenizeAny(u8, rest, " \t\r\n");
            const num_str = it.next() orelse return error.MeminfoUnavailable;
            const kb = try std.fmt.parseInt(u64, num_str, 10);
            ram_mb = kb / 1024;
        } else return error.MeminfoUnavailable;
    }
    if (ram_mb == 0) return error.MeminfoUnavailable;
    return .{ .ram_mb = ram_mb, .vram_mb = 0 };
}

fn readMeminfo(a: std.mem.Allocator) ![]u8 {
    // Linux 读 /proc/meminfo（Zig 0.16 std.fs 已重构为 Io.Dir/Io.File；
    // 这里沿用 platform.zig 的原始 syscall 读法，避免依赖文件 IO 新 API）。
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    const s = "/proc/meminfo";
    @memcpy(pb[0..s.len], s);
    pb[s.len] = 0;
    const z = pb[0..s.len :0];
    const raw = std.os.linux.openat(std.os.linux.AT.FDCWD, z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    const fd: i32 = switch (std.os.linux.errno(raw)) {
        .SUCCESS => @intCast(raw),
        else => return error.MeminfoUnavailable,
    };
    defer _ = std.os.linux.close(fd);
    var buf: [8192]u8 = undefined;
    const n = std.os.linux.read(fd, &buf, buf.len);
    switch (std.os.linux.errno(n)) {
        .SUCCESS => {},
        else => return error.MeminfoUnavailable,
    }
    const content = try a.dupe(u8, buf[0..n]);
    return content;
}

// ============================================================
// 测试
// ============================================================

const testing = std.testing;

test "tierFor：内存档边界" {
    try testing.expectEqual(Tier.basic, tierFor(.{ .ram_mb = 1024, .vram_mb = 0 }));
    try testing.expectEqual(Tier.basic, tierFor(.{ .ram_mb = 8 * 1024 - 1, .vram_mb = 0 }));
    try testing.expectEqual(Tier.std, tierFor(.{ .ram_mb = 8 * 1024, .vram_mb = 0 }));
    try testing.expectEqual(Tier.std, tierFor(.{ .ram_mb = 16 * 1024 - 1, .vram_mb = 0 }));
    try testing.expectEqual(Tier.strong, tierFor(.{ .ram_mb = 16 * 1024, .vram_mb = 0 }));
    try testing.expectEqual(Tier.strong, tierFor(.{ .ram_mb = 32 * 1024 - 1, .vram_mb = 0 }));
    try testing.expectEqual(Tier.max, tierFor(.{ .ram_mb = 32 * 1024, .vram_mb = 0 }));
    try testing.expectEqual(Tier.max, tierFor(.{ .ram_mb = 128 * 1024, .vram_mb = 0 }));
}

test "tierFor：显存加分（升档、封顶 max）" {
    // 8GB 显存 + 4GB 内存 → 升到 std
    try testing.expectEqual(Tier.std, tierFor(.{ .ram_mb = 4 * 1024, .vram_mb = 8 * 1024 }));
    // 8GB 显存 + 12GB 内存（std 档）→ strong
    try testing.expectEqual(Tier.strong, tierFor(.{ .ram_mb = 12 * 1024, .vram_mb = 8 * 1024 }));
    // 8GB 显存 + 20GB 内存（strong 档）→ max
    try testing.expectEqual(Tier.max, tierFor(.{ .ram_mb = 20 * 1024, .vram_mb = 8 * 1024 }));
    // 8GB 显存 + 32GB 内存（max 档）→ 封顶 max
    try testing.expectEqual(Tier.max, tierFor(.{ .ram_mb = 32 * 1024, .vram_mb = 8 * 1024 }));
    // 显存不足阈值 → 不升档
    try testing.expectEqual(Tier.basic, tierFor(.{ .ram_mb = 4 * 1024, .vram_mb = 4 * 1024 }));
}

test "recommendFor：档位 → 模型/量化" {
    const r0 = recommendFor(.{ .ram_mb = 1024, .vram_mb = 0 });
    try testing.expectEqualStrings("basic", r0.tier.label());
    try testing.expectEqualStrings("qwen3-0.6b-instruct", r0.model);
    try testing.expectEqualStrings("Q4_K_M", r0.quant);

    const r1 = recommendFor(.{ .ram_mb = 12 * 1024, .vram_mb = 0 });
    try testing.expectEqualStrings("std", r1.tier.label());
    try testing.expectEqualStrings("qwen3-4b-instruct", r1.model); // mock 默认模型居 std 档

    const r2 = recommendFor(.{ .ram_mb = 24 * 1024, .vram_mb = 0 });
    try testing.expectEqualStrings("strong", r2.tier.label());
    try testing.expectEqualStrings("qwen3-8b-instruct", r2.model);

    const r3 = recommendFor(.{ .ram_mb = 64 * 1024, .vram_mb = 0 });
    try testing.expectEqualStrings("max", r3.tier.label());
    try testing.expectEqualStrings("qwen3-14b-instruct", r3.model);
}

test "catalog：模型目录升序且含 mock 默认模型" {
    var prev_size: u32 = 0;
    var found_default = false;
    for (&catalog) |m| {
        try testing.expect(m.size_mb > prev_size);
        prev_size = m.size_mb;
        try testing.expect(m.name.len > 0);
        try testing.expect(m.family.len > 0);
        if (std.mem.eql(u8, m.name, "qwen3-4b-instruct")) found_default = true;
    }
    try testing.expect(found_default);
}

test "detectHardware：Linux 下读到非零内存" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const h = try detectHardware(arena.allocator());
    try testing.expect(h.ram_mb > 0);
    try testing.expectEqual(@as(u64, 0), h.vram_mb); // M1 无 GPU 检测
}
