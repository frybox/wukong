// 女娲目录解析：包含 houtou 构建清单、houtou 明确支持的模型清单以及三个下载站点的固定路径。
// 目录格式见 docs/hardware-selection.md，schema 版本固定为 1。
const std = @import("std");
const Allocator = std.mem.Allocator;
const Text = []const u8;
const Value = std.json.Value;
const ObjectMap = std.json.ObjectMap;

pub const Capabilities = struct {
    quant_types: []const Text = &.{},
    model_architectures: []const Text = &.{},
    max_context: u32 = 0,
    partial_offload: bool = false,
    tensor_split: bool = false,
    tool_calling: bool = true,
};

pub const EngineBuild = struct {
    id: Text,
    version: Text = "0.0.0",
    os: Text,
    arch: Text,
    backend: Text,
    gpu_vendors: []const Text = &.{},
    cpu_features: []const Text = &.{},
    min_os_version: Text = "",
    min_driver: Text = "",
    min_runtime: Text = "",
    min_compute_capability: Text = "",
    compute_capabilities: []const Text = &.{},
    gfx_arches: []const Text = &.{},
    capabilities: Capabilities = .{},
    size_bytes: u64 = 0,
    sha256: Text = "",
    url: Text = "",
    mirrors: []const Text = &.{},
    min_vram_bytes: u64 = 0,
};

pub const Quality = struct {
    agentic: f64 = 0,
    coding: f64 = 0,
    general: f64 = 0,

    pub fn average(self: Quality) f64 {
        var total: f64 = 0;
        var count: f64 = 0;
        if (self.agentic > 0) {
            total += self.agentic;
            count += 1;
        }
        if (self.coding > 0) {
            total += self.coding;
            count += 1;
        }
        if (self.general > 0) {
            total += self.general;
            count += 1;
        }
        return if (count == 0) 0 else total / count;
    }
};

pub const ModelPath = struct {
    site: Text,
    path: Text,
};

pub const ModelEntry = struct {
    id: Text,
    display_name: Text,
    file: Text,
    size_bytes: u64,
    sha256: Text = "",
    quant: Text,
    format: Text = "gguf",
    model_arch: Text,
    context_max: u32 = 0,
    kv_bytes_per_token: u64 = 0,
    tool_calling: bool = true,
    multimodal: bool = false,
    quality: Quality = .{},
    min_houtou_version: Text = "",
    paths: []const ModelPath = &.{},
    supported_backends: []const Text = &.{},
};

pub const Site = struct {
    id: Text,
    base_url: Text,
    probe_path: Text = "",
};

pub const Probe = struct {
    path: Text = "",
    range_bytes: u64 = 1 << 20,
};

pub const Catalog = struct {
    schema: u32 = 1,
    engine_version: Text = "",
    builds: []const EngineBuild = &.{},
    models: []const ModelEntry = &.{},
    sites: []const Site = &.{},
    probe: Probe = .{},
};

fn fail(a: Allocator, diag: *Text, comptime fmt: Text, args: anytype) error{InvalidCatalog} {
    diag.* = std.fmt.allocPrint(a, fmt, args) catch "invalid catalog";
    return error.InvalidCatalog;
}

fn asObject(a: Allocator, diag: *Text, value: Value, what: Text) !ObjectMap {
    return switch (value) {
        .object => |obj| obj,
        else => fail(a, diag, "{s} 必须是对象", .{what}),
    };
}

fn asArray(a: Allocator, diag: *Text, value: Value, what: Text) !std.json.Array {
    return switch (value) {
        .array => |arr| arr,
        else => fail(a, diag, "{s} 必须是数组", .{what}),
    };
}

fn stringValue(a: Allocator, diag: *Text, value: Value, what: Text) ![]const u8 {
    return switch (value) {
        .string => |s| try a.dupe(u8, s),
        else => fail(a, diag, "{s} 必须是字符串", .{what}),
    };
}

fn optString(a: Allocator, obj: ObjectMap, diag: *Text, key: Text, what: Text) !?[]const u8 {
    const value = obj.get(key) orelse return null;
    if (value == .null) return null;
    return try stringValue(a, diag, value, what);
}

fn reqString(a: Allocator, obj: ObjectMap, diag: *Text, key: Text, what: Text) ![]const u8 {
    return (try optString(a, obj, diag, key, what)) orelse fail(a, diag, "缺少字段 {s}", .{what});
}

fn optNumber(a: Allocator, obj: ObjectMap, diag: *Text, key: Text, what: Text) !?f64 {
    const value = obj.get(key) orelse return null;
    return switch (value) {
        .null => null,
        .integer => |n| @floatFromInt(n),
        .float => |n| n,
        .number_string => |s| std.fmt.parseFloat(f64, s) catch return fail(a, diag, "{s} 不是有效数字", .{what}),
        else => fail(a, diag, "{s} 必须是数字", .{what}),
    };
}

fn reqU64(a: Allocator, obj: ObjectMap, diag: *Text, key: Text, what: Text) !u64 {
    const value = obj.get(key) orelse return fail(a, diag, "缺少字段 {s}", .{what});
    const number: f64 = switch (value) {
        .integer => |n| if (n < 0) return fail(a, diag, "{s} 不能为负数", .{what}) else @floatFromInt(n),
        .float => |n| n,
        .number_string => |s| std.fmt.parseFloat(f64, s) catch return fail(a, diag, "{s} 不是有效数字", .{what}),
        else => return fail(a, diag, "{s} 必须是数字", .{what}),
    };
    if (number < 0 or !std.math.isFinite(number)) return fail(a, diag, "{s} 必须是非负有限数", .{what});
    return @intFromFloat(number);
}

fn optU64(a: Allocator, obj: ObjectMap, diag: *Text, key: Text, what: Text) !?u64 {
    if (!obj.contains(key)) return null;
    return try reqU64(a, obj, diag, key, what);
}

fn optU32(a: Allocator, obj: ObjectMap, diag: *Text, key: Text, what: Text) !?u32 {
    const n = try optU64(a, obj, diag, key, what) orelse return null;
    if (n > std.math.maxInt(u32)) return fail(a, diag, "{s} 超出 u32 范围", .{what});
    return @intCast(n);
}

fn optBool(a: Allocator, obj: ObjectMap, diag: *Text, key: Text, what: Text, default: bool) !bool {
    const value = obj.get(key) orelse return default;
    return switch (value) {
        .null => default,
        .bool => |b| b,
        else => fail(a, diag, "{s} 必须是布尔值", .{what}),
    };
}

fn stringArrayField(a: Allocator, obj: ObjectMap, diag: *Text, key: Text, what: Text) ![]const Text {
    const value = obj.get(key) orelse return &.{};
    if (value == .null) return &.{};
    const arr = try asArray(a, diag, value, what);
    var list: std.ArrayList(Text) = .empty;
    for (arr.items, 0..) |item, i| {
        const text = try stringValue(a, diag, item, try std.fmt.allocPrint(a, "{s}[{d}]", .{ what, i }));
        try list.append(a, text);
    }
    return list.items;
}

fn parseCapabilities(a: Allocator, diag: *Text, value: Value) !Capabilities {
    const obj = try asObject(a, diag, value, "capabilities");
    var caps = Capabilities{};
    caps.quant_types = try stringArrayField(a, obj, diag, "quant_types", "capabilities.quant_types");
    caps.model_architectures = try stringArrayField(a, obj, diag, "model_architectures", "capabilities.model_architectures");
    caps.max_context = (try optU32(a, obj, diag, "max_context", "capabilities.max_context")) orelse 0;
    caps.partial_offload = try optBool(a, obj, diag, "partial_offload", "capabilities.partial_offload", false);
    caps.tensor_split = try optBool(a, obj, diag, "tensor_split", "capabilities.tensor_split", false);
    caps.tool_calling = try optBool(a, obj, diag, "tool_calling", "capabilities.tool_calling", true);
    return caps;
}

fn parseBuild(a: Allocator, diag: *Text, value: Value, index: usize) !EngineBuild {
    const obj = try asObject(a, diag, value, try std.fmt.allocPrint(a, "engine.builds[{d}]", .{index}));
    const prefix = try std.fmt.allocPrint(a, "engine.builds[{d}]", .{index});
    var build = EngineBuild{
        .id = try reqString(a, obj, diag, "id", try std.fmt.allocPrint(a, "{s}.id", .{prefix})),
        .os = try reqString(a, obj, diag, "os", try std.fmt.allocPrint(a, "{s}.os", .{prefix})),
        .arch = try reqString(a, obj, diag, "arch", try std.fmt.allocPrint(a, "{s}.arch", .{prefix})),
        .backend = try reqString(a, obj, diag, "backend", try std.fmt.allocPrint(a, "{s}.backend", .{prefix})),
    };
    build.version = (try optString(a, obj, diag, "version", "version")) orelse "0.0.0";
    build.gpu_vendors = try stringArrayField(a, obj, diag, "gpu_vendors", "gpu_vendors");
    build.cpu_features = try stringArrayField(a, obj, diag, "cpu_features", "cpu_features");
    build.min_os_version = (try optString(a, obj, diag, "min_os_version", "min_os_version")) orelse "";
    build.min_driver = (try optString(a, obj, diag, "min_driver", "min_driver")) orelse "";
    build.min_runtime = (try optString(a, obj, diag, "min_runtime", "min_runtime")) orelse "";
    build.min_compute_capability = (try optString(a, obj, diag, "min_compute_capability", "min_compute_capability")) orelse "";
    build.compute_capabilities = try stringArrayField(a, obj, diag, "compute_capabilities", "compute_capabilities");
    build.gfx_arches = try stringArrayField(a, obj, diag, "gfx_arches", "gfx_arches");
    build.size_bytes = (try optU64(a, obj, diag, "size_bytes", "size_bytes")) orelse 0;
    build.sha256 = (try optString(a, obj, diag, "sha256", "sha256")) orelse "";
    build.url = (try optString(a, obj, diag, "url", "url")) orelse "";
    build.mirrors = try stringArrayField(a, obj, diag, "mirrors", "mirrors");
    build.min_vram_bytes = (try optU64(a, obj, diag, "min_vram_bytes", "min_vram_bytes")) orelse 0;
    if (obj.get("capabilities")) |caps_value| build.capabilities = try parseCapabilities(a, diag, caps_value);
    return build;
}

fn parseQuality(a: Allocator, diag: *Text, value: Value) !Quality {
    const obj = try asObject(a, diag, value, "quality");
    return .{
        .agentic = (try optNumber(a, obj, diag, "agentic", "quality.agentic")) orelse 0,
        .coding = (try optNumber(a, obj, diag, "coding", "quality.coding")) orelse 0,
        .general = (try optNumber(a, obj, diag, "general", "quality.general")) orelse 0,
    };
}

fn parsePaths(a: Allocator, diag: *Text, value: Value) ![]const ModelPath {
    const obj = try asObject(a, diag, value, "paths");
    var list: std.ArrayList(ModelPath) = .empty;
    var it = obj.iterator();
    while (it.next()) |entry| {
        const site = try a.dupe(u8, entry.key_ptr.*);
        const path = try stringValue(a, diag, entry.value_ptr.*, "paths 的值");
        try list.append(a, .{ .site = site, .path = path });
    }
    return list.items;
}

fn parseModel(a: Allocator, diag: *Text, value: Value, index: usize) !ModelEntry {
    const prefix = try std.fmt.allocPrint(a, "models[{d}]", .{index});
    const obj = try asObject(a, diag, value, prefix);
    var model = ModelEntry{
        .id = try reqString(a, obj, diag, "id", try std.fmt.allocPrint(a, "{s}.id", .{prefix})),
        .display_name = "",
        .file = try reqString(a, obj, diag, "file", try std.fmt.allocPrint(a, "{s}.file", .{prefix})),
        .size_bytes = try reqU64(a, obj, diag, "size_bytes", try std.fmt.allocPrint(a, "{s}.size_bytes", .{prefix})),
        .quant = try reqString(a, obj, diag, "quant", try std.fmt.allocPrint(a, "{s}.quant", .{prefix})),
        .model_arch = try reqString(a, obj, diag, "model_arch", try std.fmt.allocPrint(a, "{s}.model_arch", .{prefix})),
    };
    model.display_name = (try optString(a, obj, diag, "display_name", "display_name")) orelse model.id;
    model.sha256 = (try optString(a, obj, diag, "sha256", "sha256")) orelse "";
    model.format = (try optString(a, obj, diag, "format", "format")) orelse "gguf";
    model.context_max = (try optU32(a, obj, diag, "context_max", "context_max")) orelse 0;
    model.kv_bytes_per_token = (try optU64(a, obj, diag, "kv_bytes_per_token", "kv_bytes_per_token")) orelse 0;
    model.tool_calling = try optBool(a, obj, diag, "tool_calling", "tool_calling", true);
    model.multimodal = try optBool(a, obj, diag, "multimodal", "multimodal", false);
    model.min_houtou_version = (try optString(a, obj, diag, "min_houtou_version", "min_houtou_version")) orelse "";
    model.supported_backends = try stringArrayField(a, obj, diag, "supported_backends", "supported_backends");
    if (obj.get("quality")) |quality_value| model.quality = try parseQuality(a, diag, quality_value);
    if (obj.get("paths")) |paths_value| {
        model.paths = try parsePaths(a, diag, paths_value);
    } else return fail(a, diag, "缺少字段 {s}.paths", .{prefix});
    return model;
}

fn parseSite(a: Allocator, diag: *Text, value: Value, index: usize) !Site {
    const prefix = try std.fmt.allocPrint(a, "sites[{d}]", .{index});
    const obj = try asObject(a, diag, value, prefix);
    return .{
        .id = try reqString(a, obj, diag, "id", try std.fmt.allocPrint(a, "{s}.id", .{prefix})),
        .base_url = try reqString(a, obj, diag, "base_url", try std.fmt.allocPrint(a, "{s}.base_url", .{prefix})),
        .probe_path = (try optString(a, obj, diag, "probe_path", "probe_path")) orelse "",
    };
}

pub fn parse(a: Allocator, bytes: []const u8, diag: *Text) !Catalog {
    diag.* = "";
    const root_value = std.json.parseFromSliceLeaky(Value, a, bytes, .{
        .allocate = .alloc_always,
        .ignore_unknown_fields = true,
    }) catch |err| return fail(a, diag, "目录 JSON 解析失败：{s}", .{@errorName(err)});
    const root = try asObject(a, diag, root_value, "根对象");
    const schema = (try optU32(a, root, diag, "schema", "schema")) orelse 1;
    if (schema != 1) return fail(a, diag, "不支持的目录 schema 版本 {d}", .{schema});

    var catalog = Catalog{ .schema = schema };
    const engine_value = root.get("engine") orelse return fail(a, diag, "缺少字段 engine", .{});
    const engine = try asObject(a, diag, engine_value, "engine");
    catalog.engine_version = (try optString(a, engine, diag, "version", "engine.version")) orelse "";
    const builds_value = engine.get("builds") orelse return fail(a, diag, "缺少字段 engine.builds", .{});
    const builds_arr = try asArray(a, diag, builds_value, "engine.builds");
    var builds: std.ArrayList(EngineBuild) = .empty;
    for (builds_arr.items, 0..) |item, i| try builds.append(a, try parseBuild(a, diag, item, i));
    catalog.builds = builds.items;

    if (root.get("models")) |models_value| {
        const models_arr = try asArray(a, diag, models_value, "models");
        var models: std.ArrayList(ModelEntry) = .empty;
        for (models_arr.items, 0..) |item, i| try models.append(a, try parseModel(a, diag, item, i));
        catalog.models = models.items;
    }
    if (root.get("sites")) |sites_value| {
        const sites_arr = try asArray(a, diag, sites_value, "sites");
        var sites: std.ArrayList(Site) = .empty;
        for (sites_arr.items, 0..) |item, i| try sites.append(a, try parseSite(a, diag, item, i));
        catalog.sites = sites.items;
    }
    if (root.get("probe")) |probe_value| {
        const probe_obj = try asObject(a, diag, probe_value, "probe");
        catalog.probe.path = (try optString(a, probe_obj, diag, "path", "probe.path")) orelse "";
        catalog.probe.range_bytes = (try optU64(a, probe_obj, diag, "range_bytes", "probe.range_bytes")) orelse (1 << 20);
    }
    return catalog;
}

test "解析完整目录" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const input =
        \\{
        \\  "schema": 1,
        \\  "engine": {
        \\    "version": "0.1.0",
        \\    "builds": [{
        \\      "id": "houtou-0.1.0-linux-x86_64-cuda12.4",
        \\      "version": "0.1.0",
        \\      "os": "linux",
        \\      "arch": "x86_64",
        \\      "backend": "cuda",
        \\      "gpu_vendors": ["nvidia"],
        \\      "min_driver": "550.0",
        \\      "min_runtime": "12.4",
        \\      "cpu_features": [],
        \\      "capabilities": {
        \\        "quant_types": ["Q4_K_M"],
        \\        "model_architectures": ["qwen3"],
        \\        "max_context": 32768,
        \\        "partial_offload": true,
        \\        "tensor_split": false,
        \\        "tool_calling": true
        \\      },
        \\      "size_bytes": 1024,
        \\      "sha256": "abc",
        \\      "url": "https://nuwa.ruyiai.dev/builds/x"
        \\    }]
        \\  },
        \\  "models": [{
        \\    "id": "qwen3-8b-q4",
        \\    "file": "qwen3-8b-q4.gguf",
        \\    "size_bytes": 5500000000,
        \\    "quant": "Q4_K_M",
        \\    "model_arch": "qwen3",
        \\    "context_max": 32768,
        \\    "kv_bytes_per_token": 131072,
        \\    "tool_calling": true,
        \\    "quality": {"agentic": 70, "coding": 72},
        \\    "paths": {
        \\      "hf": "models/qwen3/qwen3-8b-q4.gguf",
        \\      "hf-mirror": "models/qwen3/qwen3-8b-q4.gguf",
        \\      "ms": "models/qwen3/qwen3-8b-q4.gguf"
        \\    }
        \\  }],
        \\  "sites": [
        \\    {"id": "hf", "base_url": "https://huggingface.co"},
        \\    {"id": "hf-mirror", "base_url": "https://hf-mirror.com"},
        \\    {"id": "ms", "base_url": "https://modelscope.cn"}
        \\  ],
        \\  "probe": {"path": "probe.bin", "range_bytes": 1048576}
        \\}
    ;
    var diag: Text = "";
    const catalog = try parse(a, input, &diag);
    try std.testing.expectEqual(@as(u32, 1), catalog.schema);
    try std.testing.expectEqual(@as(usize, 1), catalog.builds.len);
    try std.testing.expectEqualStrings("cuda", catalog.builds[0].backend);
    try std.testing.expect(catalog.builds[0].capabilities.partial_offload);
    try std.testing.expectEqual(@as(usize, 1), catalog.models.len);
    try std.testing.expectEqual(@as(usize, 3), catalog.models[0].paths.len);
    try std.testing.expectEqual(@as(f64, 70), catalog.models[0].quality.agentic);
    try std.testing.expectEqual(@as(usize, 3), catalog.sites.len);
    try std.testing.expectEqualStrings("probe.bin", catalog.probe.path);
}

test "拒绝缺少路径的模型与错误 schema" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var diag: Text = "";
    try std.testing.expectError(error.InvalidCatalog, parse(a,
        \\{"schema":2,"engine":{"builds":[]}}
    , &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag, "schema") != null);
    try std.testing.expectError(error.InvalidCatalog, parse(a,
        \\{"schema":1,"engine":{"builds":[]},"models":[{"id":"m","file":"m.gguf","size_bytes":1,"quant":"Q4","model_arch":"llama"}]}
    , &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag, "paths") != null);
}
