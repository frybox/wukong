// wukong houtou模型表与分级配脑（FR-2.2）+ 下载源加载（FR-2.1）
//
// 纯数据 + 纯函数：模型目录（GGUF 名 / 家族 / 参数量 / 上下文 / 约略体积）
// 与硬件档位 → 模型/量化推荐。detectHardware 读 /proc/meminfo。
// 分级依据：系统内存（CPU 推理档）为主、显存（GPU 档）加分；M1 只做内存
// 档，显存检测留 GPU 检测落地后接入（现恒 0）。用户可显式覆盖由上层
// `wukong model serve --model` 类命令承担，本模块只给默认推荐。
//
// FR-2.1（M3）：运行时真读 models.toml 的 [[models.sources]]（url + sha256
// + size，多源 fallback）→ DownloadCatalog，供 `model download` /
// `model serve --model <id>` 自动下载。解析用 toml.zig（TOML 子集）。

const std = @import("std");
const builtin = @import("builtin");
const platform = @import("platform.zig");
const download = @import("download.zig");
const toml = @import("toml.zig");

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
// FR-2.1 下载源加载（models.toml → DownloadCatalog）
// ============================================================

/// models.toml 中一个可下载模型的下载源（多源 fallback，顺序即优先级）。
pub const DownloadSource = struct {
    url: []const u8,
    /// 期望 sha256（64 位小写 hex）；null = 未登记（跳过校验，不推荐）。
    sha256: ?[]const u8 = null,
    /// 期望字节数；null = 未知。
    size: ?usize = null,
};

/// 一个可下载模型条目。
pub const DownloadEntry = struct {
    id: []const u8,
    /// 下载源（按序 fallback）。
    sources: []const DownloadSource,
};

/// 从 models.toml 提取出的可下载模型表（arena 持有字符串）。
pub const DownloadCatalog = struct {
    arena: *std.heap.ArenaAllocator,
    entries: []const DownloadEntry,

    /// 按 id 查（不存在 → null）。返回指向 entries 内部的指针（catalog 存活期间有效）。
    pub fn get(self: *const DownloadCatalog, id: []const u8) ?*const DownloadEntry {
        for (self.entries, 0..) |e, i| {
            if (std.mem.eql(u8, e.id, id)) return &self.entries[i];
        }
        return null;
    }
    pub fn deinit(self: *DownloadCatalog) void {
        const arena = self.arena;
        arena.deinit();
        std.heap.page_allocator.destroy(arena);
    }
};

/// 解析 models.toml 路径：env WUKONG_MODELS_TOML（非空，测试/开发覆盖）优先，
/// 否则 wukong 可执行同目录的兄弟 models.toml。
pub fn modelsTomlPath(a: std.mem.Allocator, models_toml_override: ?[]const u8) !?[]u8 {
    if (models_toml_override) |p| {
        if (p.len > 0) {
            const d = try a.dupe(u8, p);
            return d;
        }
    }
    const sib = try platform.siblingExePath(a, "models.toml");
    if (platform.fileExists(sib)) return sib;
    a.free(sib);
    return null;
}

/// 模型下载落盘目录（FR-2.1）：WUKONG_MODELS_DIR（全量覆盖）> $WUKONG_HOME/models
/// > ~/.wukong/models。调用方负责 ensureRuntimeDir 建目录。
pub fn modelsDir(a: std.mem.Allocator, env: *std.process.Environ.Map) ![]u8 {
    if (env.get("WUKONG_MODELS_DIR")) |d| {
        if (d.len > 0) return a.dupe(u8, d);
    }
    var base_parts: [2][]const u8 = .{"", ""};
    var n: usize = 0;
    if (env.get("WUKONG_HOME")) |h| {
        if (h.len > 0) {
            base_parts[0] = h;
            n = 1;
        }
    }
    if (n == 0) {
        const home = env.get("HOME") orelse return error.NoHome;
        if (home.len == 0) return error.NoHome;
        base_parts[0] = home;
        base_parts[1] = ".wukong";
        n = 2;
    }
    const parts = try a.alloc([]const u8, n + 1);
    @memcpy(parts[0..n], base_parts[0..n]);
    parts[n] = "models";
    const dir = try std.fs.path.join(a, parts);
    a.free(parts);
    return dir;
}

/// 读 models.toml 并解析（路径由调用方给，便于测试）。
pub fn loadDownloadCatalogFromPath(a: std.mem.Allocator, path: []const u8) !*DownloadCatalog {
    const text = try platform.readFileAlloc(a, path, 1 << 20); // 1MB 足够
    return parseDownloadCatalog(text);
}

/// 解析 models.toml 文本 → DownloadCatalog（arena 持有；纯函数可单测）。
/// 返回的 cat 自持有 arena（堆分配）；用完调 deinit 释放全部。
pub fn parseDownloadCatalog(text: []const u8) !*DownloadCatalog {
    var arena = try std.heap.page_allocator.create(std.heap.ArenaAllocator);
    arena.* = .init(std.heap.page_allocator);
    errdefer {
        arena.deinit();
        std.heap.page_allocator.destroy(arena);
    }
    const aa = arena.allocator();
    var doc = try toml.parse(aa, text);
    defer doc.deinit();

    // 注意：toml 的 Table/数组/doc 均随 doc 析构而失效，Value 里持有的是
    // doc 内部指针。因此这里只把标量字符串 dupe 进 catalog 自持的 arena，
    // 结构本身全部新建于 catalog arena（与 doc 无关），doc 析构后不悬垂。
    var out = std.ArrayList(DownloadEntry).empty;
    if (doc.get("models")) |models| {
        if (models.kind == .table_array) {
            const arr = models.table_arr.?;
            for (arr.items) |m| {
                const mt = m.table orelse continue;
                const id = mt.get("id") orelse continue;
                const id_s = id.asString() orelse continue;
                var srcs = std.ArrayList(DownloadSource).empty;
                if (mt.get("sources")) |sv| {
                    if (sv.kind == .table_array) {
                        const sarr = sv.table_arr.?;
                        for (sarr.items) |sv2| {
                            const st = sv2.table orelse continue;
                            const u = st.get("url") orelse continue;
                            const u_s = u.asString() orelse continue;
                            if (u_s.len == 0) continue; // 空 URL = 待补，跳过
                            var sha: ?[]const u8 = null;
                            if (st.get("sha256")) |shv| {
                                if (shv.asString()) |sh_s| sha = try aa.dupe(u8, sh_s);
                            }
                            var sz: ?usize = null;
                            if (st.get("size")) |szv| {
                                if (szv.asInt()) |iv| sz = @as(usize, @intCast(iv));
                            }
                            try srcs.append(aa, .{ .url = try aa.dupe(u8, u_s), .sha256 = sha, .size = sz });
                        }
                    }
                }
                if (srcs.items.len == 0) continue; // 无可用源 → 不可下载
                try out.append(aa, .{ .id = try aa.dupe(u8, id_s), .sources = try srcs.toOwnedSlice(aa) });
            }
        }
    }
    const cat = try aa.create(DownloadCatalog);
    cat.* = .{ .arena = arena, .entries = try out.toOwnedSlice(aa) };
    return cat;
}

/// 按 catalog 条目下载模型到 dest（多源 fallback + 断点续传 + sha256 校验），
/// 进度回调透传（节流由调用方在回调里做）。dest 所在目录须已存在。
pub fn runModelDownload(
    io: std.Io,
    a: std.mem.Allocator,
    entry: *const DownloadEntry,
    dest: []const u8,
    read_timeout: std.Io.Timeout,
    progress: download.Progress,
    interrupt: ?*const std.atomic.Value(bool),
) !void {
    var srcs = std.ArrayList(download.Source).empty;
    for (entry.sources) |ds| {
        try srcs.append(a, .{ .url = ds.url, .sha256 = ds.sha256, .size = ds.size });
    }
    const owned = try srcs.toOwnedSlice(a);
    defer a.free(owned);
    try download.download(io, a, owned, dest, read_timeout, progress, interrupt);
}

/// 解析并加载（路径解析 + 读取 + 解析一体；models.toml 缺失 → null，调用方走"不可下载"提示）。
pub fn loadDownloadCatalog(a: std.mem.Allocator, models_toml_override: ?[]const u8) !?*DownloadCatalog {
    const path = try modelsTomlPath(a, models_toml_override) orelse return null;
    return loadDownloadCatalogFromPath(a, path);
}

// ============================================================
// 测试
// ============================================================

const testing = std.testing;

test "parseDownloadCatalog：提取 sources（多源/空 URL 跳过/无源不列）" {
    const text =
        \\[[models]]
        \\id = "qwen3-4b"
        \\hf_id = "Qwen/Qwen3-4B-Instruct-2507"
        \\
        \\[[models.sources]]
        \\url = "http://127.0.0.1:18999/qwen3-4b.gguf"
        \\sha256 = "deadbeef"
        \\size = 2600000000
        \\
        \\[[models.sources]]
        \\url = "http://mirror.local/qwen3-4b.gguf"
        \\
        \\[[models]]
        \\id = "no-src"
        \\hf_id = "x/y"
        \\
        \\[[models]]
        \\id = "empty-url"
        \\
        \\[[models.sources]]
        \\url = ""
        \\
    ;
    const cat = try parseDownloadCatalog(text);
    defer cat.deinit();
    try testing.expectEqual(@as(usize, 1), cat.entries.len);
    const e = cat.entries[0];
    try testing.expectEqualStrings("qwen3-4b", e.id);
    try testing.expectEqual(@as(usize, 2), e.sources.len);
    try testing.expectEqualStrings("http://127.0.0.1:18999/qwen3-4b.gguf", e.sources[0].url);
    try testing.expectEqualStrings("deadbeef", e.sources[0].sha256.?);
    try testing.expectEqual(@as(usize, 2600000000), e.sources[0].size.?);
    try testing.expectEqualStrings("http://mirror.local/qwen3-4b.gguf", e.sources[1].url);
    try testing.expect(e.sources[1].sha256 == null);
    try testing.expect(cat.get("no-src") == null);
    try testing.expect(cat.get("qwen3-4b") != null);
}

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
