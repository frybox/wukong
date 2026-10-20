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

/// 分级推荐结果（档位键 / 中文档名 / 模型名 / 量化 / 约略体积 / 分级依据文案）。
///
/// tier_label 是**事件里的 tier 字段取值**（数据契约 §7：tier.name 即事件 tier 字段）。
/// 有 models.toml 时 tier_label = tier.name（如 "24g"）；无 models.toml 时回退内置
/// Tier.label()（"std" 等，向后兼容）。
pub const Recommendation = struct {
    tier_label: []const u8,
    tier_display: []const u8,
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

// ============================================================
// FR-2.2 档位口径统一（models.toml tiers → 事件 tier 字段）
// ============================================================

/// models.toml 的一个模型条目（v3 口径：模态 + 工件 + 体积 + 核实状态）。
pub const ModelSpec = struct {
    id: []const u8,
    /// 模态：llm / image / video / ocr / speech（只有 llm 可作思考脑）。
    modality: []const u8 = "llm",
    /// 落盘工件类型：gguf / safetensors / bin / onnx。
    artifact: []const u8 = "gguf",
    /// 约略体积（MB）；0 = 未登记。
    size_mb: u32 = 0,
    /// verified / candidate（candidate = 未联网核实，不得进入推荐链）。
    status: []const u8 = "verified",
};

/// models.toml 的一个硬件档位。`name` 即事件里的 tier 字段（契约 §7）。
pub const TierSpec = struct {
    name: []const u8,
    /// 档位门槛（GB）。统一内存机器上按"统一内存池容量"解释（架构设计.md §14.5.2 第 6 项）。
    min_vram_gb: u64,
    /// 默认思考脑槽位。
    recommended: []const u8,
    /// 该档位可用模型集合。
    models: []const []const u8 = &.{},
    /// 大脑常驻集合（全部分身共用）；空 = 只有 recommended 常驻（v2 行为）。
    resident: []const []const u8 = &.{},
};

/// models.toml 的档位表 + 模型目录（arena 自持；用完 deinit）。
pub const ModelCatalog = struct {
    arena: *std.heap.ArenaAllocator,
    /// 按 min_vram_gb 升序。
    tiers: []const TierSpec,
    specs: []const ModelSpec,

    /// 按 id 查约略体积（无条目 → 0）。
    pub fn sizeOf(self: *const ModelCatalog, id: []const u8) u32 {
        for (self.specs) |s| {
            if (std.mem.eql(u8, s.id, id)) return s.size_mb;
        }
        return 0;
    }
    pub fn deinit(self: *ModelCatalog) void {
        const arena = self.arena;
        arena.deinit();
        std.heap.page_allocator.destroy(arena);
    }
};

/// 常驻集合（空 → 回退 recommended，v2 行为）。
pub fn residentOf(t: *const TierSpec) []const []const u8 {
    if (t.resident.len > 0) return t.resident;
    return &[_][]const u8{ t.recommended };
}

/// 档位预算（GB）：内存为主；显存 ≥8GB（GPU 卸载推理）时取内存与显存的较大者。
/// 统一内存机器上内存即池容量，同一规则适用。
pub fn tierBudget(h: Hardware) u64 {
    const ram_gb = h.ram_mb / 1024;
    const vram_gb = h.vram_mb / 1024;
    return if (h.vram_mb >= vram_boost_min) @max(ram_gb, vram_gb) else ram_gb;
}

/// 取满足 min_vram_gb ≤ 预算的最高档位（tiers 需升序；全不满足 → null）。
pub fn tierSpecFor(tiers: []const TierSpec, budget_gb: u64) ?*const TierSpec {
    var best: ?*const TierSpec = null;
    for (tiers, 0..) |t, i| {
        if (t.min_vram_gb <= budget_gb) best = &tiers[i];
    }
    return best;
}

/// 档位中文显示名（tier.name 为 "16g"/"48g+" 等 → "16GB档"；结果由 a 持有）。
pub fn tierSpecDisplay(a: std.mem.Allocator, name: []const u8) []const u8 {
    var n: usize = 0;
    for (name) |ch| {
        if (ch == 'g' or ch == 'G' or ch == '+') break;
        n += 1;
    }
    if (n == 0) return "未知档";
    return std.fmt.allocPrint(a, "{s}GB档", .{name[0..n]}) catch "未知档";
}

/// 解析 models.toml 文本 → ModelCatalog（arena 自持；纯函数可单测）。
pub fn parseModelCatalog(text: []const u8) !*ModelCatalog {
    var arena = try std.heap.page_allocator.create(std.heap.ArenaAllocator);
    arena.* = .init(std.heap.page_allocator);
    errdefer {
        arena.deinit();
        std.heap.page_allocator.destroy(arena);
    }
    const aa = arena.allocator();
    var doc = try toml.parse(aa, text);
    defer doc.deinit();

    var tiers = std.ArrayList(TierSpec).empty;
    if (doc.get("tiers")) |tv| {
        if (tv.kind == .table_array) {
            for (tv.table_arr.?.items) |item| {
                const tt = item.table orelse continue;
                const name_v = tt.get("name") orelse continue;
                const name_s = name_v.asString() orelse continue;
                var min_gb: u64 = 0;
                if (tt.get("min_vram_gb")) |mv| {
                    if (mv.asInt()) |iv| min_gb = if (iv < 0) 0 else @as(usize, @intCast(iv));
                }
                const rec_s = if (tt.get("recommended")) |rv| (rv.asString() orelse "") else "";
                const models = strSlice(aa, tt.get("models"));
                const resident = strSlice(aa, tt.get("resident"));
                try tiers.append(aa, .{
                    .name = try aa.dupe(u8, name_s),
                    .min_vram_gb = min_gb,
                    .recommended = try aa.dupe(u8, rec_s),
                    .models = models,
                    .resident = resident,
                });
            }
        }
    }
    var specs = std.ArrayList(ModelSpec).empty;
    if (doc.get("models")) |mv| {
        if (mv.kind == .table_array) {
            for (mv.table_arr.?.items) |item| {
                const mt = item.table orelse continue;
                const id_s = if (mt.get("id")) |iv| (iv.asString() orelse continue) else continue;
                var sp: ModelSpec = .{ .id = try aa.dupe(u8, id_s) };
                if (mt.get("modality")) |v| {
                    if (v.asString()) |s| sp.modality = try aa.dupe(u8, s);
                }
                if (mt.get("artifact")) |v| {
                    if (v.asString()) |s| sp.artifact = try aa.dupe(u8, s);
                }
                if (mt.get("status")) |v| {
                    if (v.asString()) |s| sp.status = try aa.dupe(u8, s);
                }
                if (mt.get("size_mb")) |v| {
                    if (v.asInt()) |iv| sp.size_mb = if (iv < 0) 0 else @as(u32, @intCast(iv));
                }
                try specs.append(aa, sp);
            }
        }
    }
    const cat = try aa.create(ModelCatalog);
    cat.* = .{
        .arena = arena,
        .tiers = try tiers.toOwnedSlice(aa),
        .specs = try specs.toOwnedSlice(aa),
    };
    sortTiers(cat.tiers);
    return cat;
}

/// 按 min_vram_gb 升序（稳定，插入排序——档位数量小）。
fn sortTiers(tiers: []const TierSpec) void {
    const t = @constCast(tiers);
    var i: usize = 1;
    while (i < t.len) {
        var j = i;
        while (j > 0 and t[j - 1].min_vram_gb > t[j].min_vram_gb) {
            const tmp = t[j - 1];
            t[j - 1] = t[j];
            t[j] = tmp;
            j -= 1;
        }
        i += 1;
    }
}

/// 取字符串数组并 dupe 进 arena（缺失/非数组 → 空切片）。
fn strSlice(aa: std.mem.Allocator, v: ?*const toml.Value) []const []const u8 {
    const v0 = v orelse return &.{};
    if (v0.kind != .string_array) return &.{};
    const arr = v0.str_arr.?;
    const out = aa.alloc([]const u8, arr.len) catch return &.{};
    for (arr, 0..) |s, i| out[i] = aa.dupe(u8, s) catch "";
    return out;
}

/// 读 models.toml 并解析为档位表（缺失 → null）。
pub fn loadModelCatalog(a: std.mem.Allocator, models_toml_override: ?[]const u8) !?*ModelCatalog {
    const path = try modelsTomlPath(a, models_toml_override) orelse return null;
    const text = try platform.readFileAlloc(a, path, 1 << 20);
    return parseModelCatalog(text);
}

/// 档位 → 推荐模型（models.toml 口径优先）。
/// 规则：tier.name 作 tier_label；recommended 为 candidate 时回退 models 里首个
/// verified + llm 条目；目录不可用时回退内置 Tier 口径（向后兼容）。
pub fn recommendFromTier(cat: *const ModelCatalog, t: *const TierSpec, budget_gb: u64) Recommendation {
    const aa = cat.arena.allocator();
    var model = t.recommended;
    var ok = false;
    for (cat.specs) |s| {
        if (std.mem.eql(u8, s.id, model) and std.mem.eql(u8, s.status, "verified") and std.mem.eql(u8, s.modality, "llm")) {
            ok = true;
            break;
        }
    }
    if (!ok) {
        model = "";
        for (t.models) |mid| {
            for (cat.specs) |s| {
                if (std.mem.eql(u8, s.id, mid) and std.mem.eql(u8, s.status, "verified") and std.mem.eql(u8, s.modality, "llm")) {
                    model = mid;
                    ok = true;
                    break;
                }
            }
            if (ok) break;
        }
    }
    if (model.len == 0) model = "qwen3-4b-instruct";
    const resident = residentOf(t);
    const reason = std.fmt.allocPrint(aa, "预算 {d}GB（内存/显存取大）→ 档位 {s}（min_vram_gb={d}）；常驻 {d} 段（全部分身共用同一大脑）", .{ budget_gb, t.name, t.min_vram_gb, resident.len }) catch "分级依据";
    return .{
        .tier_label = t.name,
        .tier_display = tierSpecDisplay(aa, t.name),
        .model = model,
        .quant = "Q4_K_M",
        .size_mb = cat.sizeOf(model),
        .reason = reason,
    };
}

/// 档位 → 推荐模型与量化（纯函数；内置回退口径，reason 为中文分级依据）。
pub fn recommendFor(h: Hardware) Recommendation {
    const t = tierFor(h);
    const Inner = struct { model: []const u8, size_mb: u32, reason: []const u8 };
    const r: Inner = switch (t) {
        .basic => .{
            .model = "qwen3-0.6b-instruct",
            .size_mb = 500,
            .reason = "内存不足 8GB（CPU 推理）：推荐轻量模型，Q4_K_M 约 0.5GB，留足运行余量",
        },
        .std => .{
            .model = "qwen3-4b-instruct",
            .size_mb = 2500,
            .reason = "内存 8–16GB（CPU 推理）：标准档，Q4_K_M 约 2.5GB，兼顾质量与余量",
        },
        .strong => .{
            .model = "qwen3-8b-instruct",
            .size_mb = 4900,
            .reason = "内存 16–32GB（CPU 推理）：增强档，Q4_K_M 约 4.9GB",
        },
        .max => .{
            .model = "qwen3-14b-instruct",
            .size_mb = 9100,
            .reason = "内存 >=32GB（CPU 推理）：旗舰档，Q4_K_M 约 9.1GB，可再上 32b",
        },
    };
    return .{
        .tier_label = t.label(),
        .tier_display = t.display(),
        .model = r.model,
        .quant = "Q4_K_M",
        .size_mb = r.size_mb,
        .reason = r.reason,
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

test "recommendFor：档位 → 模型/量化（内置回退口径）" {
    const r0 = recommendFor(.{ .ram_mb = 1024, .vram_mb = 0 });
    try testing.expectEqualStrings("basic", r0.tier_label);
    try testing.expectEqualStrings("qwen3-0.6b-instruct", r0.model);
    try testing.expectEqualStrings("Q4_K_M", r0.quant);

    const r1 = recommendFor(.{ .ram_mb = 12 * 1024, .vram_mb = 0 });
    try testing.expectEqualStrings("std", r1.tier_label);
    try testing.expectEqualStrings("qwen3-4b-instruct", r1.model); // mock 默认模型居 std 档

    const r2 = recommendFor(.{ .ram_mb = 24 * 1024, .vram_mb = 0 });
    try testing.expectEqualStrings("strong", r2.tier_label);
    try testing.expectEqualStrings("qwen3-8b-instruct", r2.model);

    const r3 = recommendFor(.{ .ram_mb = 64 * 1024, .vram_mb = 0 });
    try testing.expectEqualStrings("max", r3.tier_label);
    try testing.expectEqualStrings("qwen3-14b-instruct", r3.model);
}

test "tierBudget：内存为主，显存 ≥8GB 取大" {
    try testing.expectEqual(@as(u64, 1), tierBudget(.{ .ram_mb = 1024, .vram_mb = 0 }));
    try testing.expectEqual(@as(u64, 12), tierBudget(.{ .ram_mb = 12 * 1024, .vram_mb = 0 }));
    // 显存不足阈值 → 不取大
    try testing.expectEqual(@as(u64, 4), tierBudget(.{ .ram_mb = 4 * 1024, .vram_mb = 4 * 1024 }));
    // 显存达标 → 取大（GPU 卸载 / 统一内存口径）
    try testing.expectEqual(@as(u64, 128), tierBudget(.{ .ram_mb = 32 * 1024, .vram_mb = 128 * 1024 }));
}

test "tierSpecFor：按 min_vram_gb 取最高满足档位" {
    const tiers = [_]TierSpec{
        .{ .name = "16g", .min_vram_gb = 12, .recommended = "qwen3-4b" },
        .{ .name = "24g", .min_vram_gb = 20, .recommended = "qwen35-4b" },
        .{ .name = "32g", .min_vram_gb = 28, .recommended = "qwen3-8b" },
        .{ .name = "48g+", .min_vram_gb = 40, .recommended = "qwen35-4b" },
    };
    try testing.expectEqualStrings("16g", tierSpecFor(&tiers, 12).?.name);
    try testing.expectEqualStrings("16g", tierSpecFor(&tiers, 19).?.name);
    try testing.expectEqualStrings("24g", tierSpecFor(&tiers, 20).?.name);
    try testing.expectEqualStrings("48g+", tierSpecFor(&tiers, 128).?.name);
    try testing.expect(tierSpecFor(&tiers, 11) == null); // 全不满足
}

test "residentOf：空常驻集合回退 recommended" {
    const t1 = TierSpec{ .name = "24g", .min_vram_gb = 20, .recommended = "qwen35-4b" };
    try testing.expectEqual(@as(usize, 1), residentOf(&t1).len);
    try testing.expectEqualStrings("qwen35-4b", residentOf(&t1)[0]);

    const t2 = TierSpec{
        .name = "32g",
        .min_vram_gb = 28,
        .recommended = "qwen3-8b",
        .resident = &.{ "qwen3-8b", "trocr-base-handwritten", "whisper-tiny" },
    };
    try testing.expectEqual(@as(usize, 3), residentOf(&t2).len);
    try testing.expectEqualStrings("whisper-tiny", residentOf(&t2)[2]);
}

test "parseModelCatalog：档位/模态/体积/常驻 + 乱序档位升序" {
    const text =
        \\[meta]
        \\version = 3
        \\[[tiers]]
        \\name = "32g"
        \\min_vram_gb = 28
        \\recommended = "qwen3-8b"
        \\models = ["qwen3-8b", "qwen35-4b"]
        \\resident = ["qwen3-8b", "whisper-tiny"]
        \\[[tiers]]
        \\name = "16g"
        \\min_vram_gb = 12
        \\recommended = "qwen3-4b"
        \\models = ["qwen3-4b"]
        \\[[models]]
        \\id = "qwen3-8b"
        \\modality = "llm"
        \\artifact = "gguf"
        \\size_mb = 4900
        \\status = "verified"
        \\[[models]]
        \\id = "whisper-tiny"
        \\modality = "speech"
        \\artifact = "gguf"
        \\size_mb = 150
        \\status = "candidate"
    ;
    const cat = try parseModelCatalog(text);
    defer cat.deinit();
    try testing.expectEqual(@as(usize, 2), cat.tiers.len);
    // 乱序输入 → 按 min_vram_gb 升序
    try testing.expectEqualStrings("16g", cat.tiers[0].name);
    try testing.expectEqualStrings("32g", cat.tiers[1].name);
    try testing.expectEqual(@as(u32, 4900), cat.sizeOf("qwen3-8b"));
    try testing.expectEqual(@as(u32, 0), cat.sizeOf("nope"));
    try testing.expectEqual(@as(usize, 2), residentOf(&cat.tiers[1]).len);

    // 32GB 预算 → 32g 档，tier_label = tier.name（事件 tier 字段口径）
    const rec = recommendFromTier(cat, tierSpecFor(cat.tiers, 32).?, 32);
    try testing.expectEqualStrings("32g", rec.tier_label);
    try testing.expectEqualStrings("32GB档", rec.tier_display);
    try testing.expectEqualStrings("qwen3-8b", rec.model);
    try testing.expectEqual(@as(u32, 4900), rec.size_mb);

    // 16GB 预算 → 16g 档（qwen3-4b 未登记 → 回退内置默认模型名）
    const r16 = recommendFromTier(cat, tierSpecFor(cat.tiers, 16).?, 16);
    try testing.expectEqualStrings("16g", r16.tier_label);
    try testing.expectEqualStrings("qwen3-4b-instruct", r16.model);
}

test "parseModelCatalog：candidate 的 recommended 回退到 verified llm" {
    const text =
        \\[[tiers]]
        \\name = "24g"
        \\min_vram_gb = 20
        \\recommended = "sd-turbo"
        \\models = ["sd-turbo", "qwen35-4b"]
        \\[[models]]
        \\id = "sd-turbo"
        \\modality = "image"
        \\status = "candidate"
        \\size_mb = 3400
        \\[[models]]
        \\id = "qwen35-4b"
        \\modality = "llm"
        \\status = "verified"
        \\size_mb = 2500
    ;
    const cat = try parseModelCatalog(text);
    defer cat.deinit();
    const rec = recommendFromTier(cat, &cat.tiers[0], 24);
    try testing.expectEqualStrings("24g", rec.tier_label);
    // 图像模型不可作思考脑 → 回退 models 里首个 verified llm
    try testing.expectEqualStrings("qwen35-4b", rec.model);
    try testing.expectEqual(@as(u32, 2500), rec.size_mb);
}

test "仓库 models.toml：档位口径与推荐链自洽" {
    const text = try platform.readFileAlloc(testing.allocator, "models.toml", 1 << 20);
    defer testing.allocator.free(text);
    const cat = try parseModelCatalog(text);
    defer cat.deinit();
    try testing.expectEqual(@as(usize, 4), cat.tiers.len);
    // 每档 recommended 必须是 verified + llm（不得推荐 candidate / 非 llm）
    for (cat.tiers) |t| {
        var found = false;
        for (cat.specs) |s| {
            if (std.mem.eql(u8, s.id, t.recommended) and std.mem.eql(u8, s.status, "verified") and std.mem.eql(u8, s.modality, "llm")) {
                found = true;
                break;
            }
        }
        try testing.expect(found);
    }
    // 统一内存档位：128GB 预算应落 48g+，常驻 4 段
    const rec = recommendFromTier(cat, tierSpecFor(cat.tiers, 128).?, 128);
    try testing.expectEqualStrings("48g+", rec.tier_label);
    try testing.expectEqual(@as(usize, 4), residentOf(tierSpecFor(cat.tiers, 128).?).len);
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
