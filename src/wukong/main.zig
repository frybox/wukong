// 悟空命令行入口：本机硬件探测与 houtou/模型选型。
// 网络获取、站点测速和下载在后续阶段接入，这里先完成可离线验证的探测与规划流程。
const std = @import("std");
const hardware = @import("hardware.zig");
const catalog = @import("catalog.zig");
const selection = @import("selection.zig");
const Allocator = std.mem.Allocator;
const Text = []const u8;
const File = std.Io.File;
const Dir = std.Io.Dir;

const usage =
    \\wukong detect [--json]                         探测本机 CPU、内存、GPU、驱动和磁盘
    \\wukong plan --catalog FILE [OPTIONS]           根据本机配置选择 houtou 构建并推荐模型
    \\  --json                                       以 JSON 输出
    \\  --context N                                  推理上下文长度，默认 8192
    \\  --concurrency N                              并发数，默认 1
    \\  --profile agentic|coding|general             推荐质量权重，默认 agentic
    \\  --site ID                                    指定下载站点（hf、hf-mirror、ms）
    \\  --model ID|FILE                              只看指定模型
    \\  --local-model PATH                           指定本机已有模型文件或模型目录，可重复
    \\  --disk-free BYTES                            覆盖磁盘可用空间（字节）
    \\  --storage PATH                               检查磁盘空间的路径，默认当前目录
    \\  --no-tools                                   不要求模型支持工具调用
;

pub fn main(init: std.process.Init) void {
    const status = run(init) catch |err| {
        if (err != error.Reported) std.debug.print("wukong: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
    if (status != 0) std.process.exit(status);
}

fn run(init: std.process.Init) !u8 {
    const a = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(a);
    if (args.len == 2 and isHelp(args[1])) {
        try File.stdout().writeStreamingAll(io, usage ++ "\n");
        return 0;
    }
    if (args.len < 2) return badArgs();
    if (std.mem.eql(u8, args[1], "detect")) return runDetect(a, io, args);
    if (std.mem.eql(u8, args[1], "plan")) return runPlan(a, io, args);
    return badArgs();
}

fn isHelp(arg: Text) bool {
    return std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "help");
}

fn runDetect(a: Allocator, io: std.Io, args: []const []const u8) !u8 {
    var json = false;
    var i: usize = 2;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--json")) {
            json = true;
        } else return badArgs();
    }
    const fp = try hardware.detect(io, a);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    if (json) {
        try appendFingerprintJson(a, &out, &fp);
        try out.append(a, '\n');
    } else {
        try appendFingerprintHuman(a, &out, &fp);
    }
    try File.stdout().writeStreamingAll(io, out.items);
    return 0;
}

const PlanOptions = struct {
    catalog_path: ?Text = null,
    json: bool = false,
    context_tokens: u32 = 8192,
    concurrency: u32 = 1,
    profile: selection.Profile = .agentic,
    site_id: ?Text = null,
    model_filter: ?Text = null,
    disk_free: ?u64 = null,
    storage_path: Text = ".",
    require_tool_calling: bool = true,
};

fn runPlan(a: Allocator, io: std.Io, args: []const []const u8) !u8 {
    var opts = PlanOptions{};
    var local_paths: std.ArrayList(Text) = .empty;
    var diag: Text = "";
    var i: usize = 2;
    while (i < args.len) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--json")) {
            opts.json = true;
            i += 1;
        } else if (std.mem.eql(u8, arg, "--no-tools")) {
            opts.require_tool_calling = false;
            i += 1;
        } else if (optionValue(args, i)) |value| {
            if (std.mem.eql(u8, arg, "--catalog")) {
                opts.catalog_path = value;
            } else if (std.mem.eql(u8, arg, "--context")) {
                opts.context_tokens = parsePositiveU32(value) orelse return badArgs();
            } else if (std.mem.eql(u8, arg, "--concurrency")) {
                opts.concurrency = parsePositiveU32(value) orelse return badArgs();
            } else if (std.mem.eql(u8, arg, "--profile")) {
                opts.profile = selection.Profile.parse(value) orelse return badArgs();
            } else if (std.mem.eql(u8, arg, "--site")) {
                opts.site_id = value;
            } else if (std.mem.eql(u8, arg, "--model")) {
                opts.model_filter = value;
            } else if (std.mem.eql(u8, arg, "--disk-free")) {
                opts.disk_free = std.fmt.parseInt(u64, value, 10) catch return badArgs();
            } else if (std.mem.eql(u8, arg, "--storage")) {
                opts.storage_path = value;
            } else if (std.mem.eql(u8, arg, "--local-model")) {
                try local_paths.append(a, value);
            } else return badArgs();
            i += 2;
        } else return badArgs();
    }
    const catalog_path = opts.catalog_path orelse return badArgs();

    const catalog_bytes = Dir.cwd().readFileAlloc(io, catalog_path, a, .limited(64 << 20)) catch |err|
        return report(catalog_path, "", err);
    const cat = catalog.parse(a, catalog_bytes, &diag) catch |err| return report(catalog_path, diag, err);

    const fp = try hardware.detect(io, a);
    const choice = selection.selectBuild(cat, &fp, &diag) catch |err| return report("houtou 选型", diag, err);

    var disk_free = opts.disk_free;
    if (disk_free == null) {
        if (hardware.probeStorage(io, a, opts.storage_path)) |storage| disk_free = storage.free_bytes;
    }

    var local_models: std.ArrayList(selection.LocalModel) = .empty;
    for (local_paths.items) |path| {
        collectLocalModels(io, a, path, &local_models) catch |err| return report(path, "无法读取本机模型路径", err);
    }

    const candidates = selection.evaluateModels(a, cat, &fp, choice, .{
        .context_tokens = opts.context_tokens,
        .concurrency = opts.concurrency,
        .profile = opts.profile,
        .require_tool_calling = opts.require_tool_calling,
        .disk_free_bytes = disk_free,
        .local_models = local_models.items,
        .model_filter = opts.model_filter,
    }, &diag) catch |err| return report("模型筛选", diag, err);

    var site: ?catalog.Site = null;
    if (opts.site_id) |site_id| {
        site = selection.findSite(cat, site_id) orelse return report("站点", "目录中没有该站点", error.SiteNotFound);
    }

    var selected: ?selection.ModelCandidate = null;
    if (opts.model_filter != null) {
        // 显式指定的模型即使不推荐也保留为选中项，便于展示原因。
        if (candidates.len > 0) selected = candidates[0];
    } else {
        for (candidates) |candidate| {
            if (candidate.recommended) {
                selected = candidate;
                break;
            }
        }
    }

    const selected_url: ?Text = if (selected) |candidate| blk: {
        if (candidate.local_path != null or site == null) break :blk null;
        break :blk selection.resolveModelUrl(a, site.?, candidate.model, &diag) catch |err|
            return report(candidate.model.id, diag, err);
    } else null;

    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    if (opts.json) {
        try appendPlanJson(a, &out, &fp, choice, site, candidates, selected, selected_url, disk_free, opts.profile);
        try out.append(a, '\n');
    } else {
        try appendPlanHuman(a, &out, &fp, choice, site, candidates, selected, selected_url, disk_free);
    }
    try File.stdout().writeStreamingAll(io, out.items);
    return 0;
}

fn optionValue(args: []const []const u8, index: usize) ?Text {
    if (index + 1 >= args.len) return null;
    return args[index + 1];
}

fn parsePositiveU32(text: Text) ?u32 {
    const value = std.fmt.parseInt(u32, text, 10) catch return null;
    return if (value == 0) null else value;
}

fn collectLocalModels(io: std.Io, a: Allocator, path: Text, list: *std.ArrayList(selection.LocalModel)) !void {
    const st = try Dir.cwd().statFile(io, path, .{});
    if (st.kind == .directory) {
        var dir = try Dir.cwd().openDir(io, path, .{ .iterate = true });
        defer dir.close(io);
        var it = dir.iterate();
        while (try it.next(io)) |entry| {
            if (entry.kind == .directory) continue;
            if (!endsWithIgnoreCase(entry.name, ".gguf")) continue;
            const full = try std.fs.path.join(a, &.{ path, entry.name });
            try list.append(a, .{ .file_name = try a.dupe(u8, entry.name), .path = full });
        }
        return;
    }
    try list.append(a, .{ .file_name = std.fs.path.basename(path), .path = path });
}

fn endsWithIgnoreCase(text: Text, suffix: Text) bool {
    if (text.len < suffix.len) return false;
    return std.ascii.eqlIgnoreCase(text[text.len - suffix.len ..], suffix);
}

fn appendJsonString(a: Allocator, out: *std.ArrayList(u8), text: Text) !void {
    try out.append(a, '"');
    for (text) |ch| switch (ch) {
        '"' => try out.appendSlice(a, "\\\""),
        '\\' => try out.appendSlice(a, "\\\\"),
        '\n' => try out.appendSlice(a, "\\n"),
        '\r' => try out.appendSlice(a, "\\r"),
        '\t' => try out.appendSlice(a, "\\t"),
        0...8, 11...12, 14...0x1f => try out.print(a, "\\u{x:0>4}", .{ch}),
        else => try out.append(a, ch),
    };
    try out.append(a, '"');
}

fn appendOptString(a: Allocator, out: *std.ArrayList(u8), text: ?Text) !void {
    if (text) |value| {
        try appendJsonString(a, out, value);
    } else {
        try out.appendSlice(a, "null");
    }
}

fn appendJsonBool(a: Allocator, out: *std.ArrayList(u8), value: bool) !void {
    try out.appendSlice(a, if (value) "true" else "false");
}

fn appendStringArray(a: Allocator, out: *std.ArrayList(u8), items: []const Text) !void {
    try out.append(a, '[');
    for (items, 0..) |item, i| {
        if (i > 0) try out.append(a, ',');
        try appendJsonString(a, out, item);
    }
    try out.append(a, ']');
}

fn appendFingerprintJson(a: Allocator, out: *std.ArrayList(u8), fp: *const hardware.Fingerprint) !void {
    try out.appendSlice(a, "{\"os\":");
    try appendJsonString(a, out, fp.os.name());
    try out.appendSlice(a, ",\"os_version\":");
    try appendJsonString(a, out, fp.os_version);
    try out.appendSlice(a, ",\"arch\":");
    try appendJsonString(a, out, fp.arch.name());
    try out.appendSlice(a, ",\"cpu\":{\"arch\":");
    try appendJsonString(a, out, fp.cpu.arch.name());
    try out.appendSlice(a, ",\"vendor\":");
    try appendJsonString(a, out, fp.cpu.vendor);
    try out.appendSlice(a, ",\"model\":");
    try appendJsonString(a, out, fp.cpu.model);
    try out.print(a, ",\"physical_cores\":{d},\"logical_cores\":{d},\"features\":", .{ fp.cpu.physical_cores, fp.cpu.logical_cores });
    try appendStringArray(a, out, fp.cpu.features);
    try out.print(a, ",\"total_mem_bytes\":{d},\"available_mem_bytes\":{d}}}", .{ fp.cpu.total_mem_bytes, fp.cpu.available_mem_bytes });

    try out.appendSlice(a, ",\"gpus\":[");
    for (fp.gpus, 0..) |gpu, i| {
        if (i > 0) try out.append(a, ',');
        try out.appendSlice(a, "{\"vendor\":");
        try appendJsonString(a, out, gpu.vendor.name());
        try out.appendSlice(a, ",\"vendor_name\":");
        try appendJsonString(a, out, gpu.vendor_name);
        try out.appendSlice(a, ",\"model\":");
        try appendJsonString(a, out, gpu.model);
        if (gpu.pci_vendor_id) |id| try out.print(a, ",\"pci_vendor_id\":{d}", .{id}) else try out.appendSlice(a, ",\"pci_vendor_id\":null");
        if (gpu.pci_device_id) |id| try out.print(a, ",\"pci_device_id\":{d}", .{id}) else try out.appendSlice(a, ",\"pci_device_id\":null");
        try out.appendSlice(a, ",\"integrated\":");
        try appendJsonBool(a, out, gpu.integrated);
        try out.appendSlice(a, ",\"unified_memory\":");
        try appendJsonBool(a, out, gpu.unified_memory);
        try out.print(a, ",\"vram_total_bytes\":{d},\"vram_free_bytes\":{d},\"recommended_working_set_bytes\":{d},\"driver_version\":", .{ gpu.vram_total_bytes, gpu.vram_free_bytes, gpu.recommended_working_set_bytes });
        try appendJsonString(a, out, gpu.driver_version);
        try out.appendSlice(a, ",\"cuda_version\":");
        try appendJsonString(a, out, gpu.cuda_version);
        try out.appendSlice(a, ",\"rocm_version\":");
        try appendJsonString(a, out, gpu.rocm_version);
        try out.appendSlice(a, ",\"oneapi_version\":");
        try appendJsonString(a, out, gpu.oneapi_version);
        try out.appendSlice(a, ",\"runtime_version\":");
        try appendJsonString(a, out, gpu.runtime_version);
        try out.appendSlice(a, ",\"metal_family\":");
        try appendJsonString(a, out, gpu.metal_family);
        try out.appendSlice(a, ",\"compute_capability\":");
        try appendJsonString(a, out, gpu.compute_capability);
        try out.appendSlice(a, ",\"gfx_arch\":");
        try appendJsonString(a, out, gpu.gfx_arch);
        try out.appendSlice(a, ",\"supported_backends\":");
        try appendStringArray(a, out, gpu.supported_backends);
        try out.append(a, '}');
    }
    try out.appendSlice(a, "],\"storages\":[");
    for (fp.storages, 0..) |storage, i| {
        if (i > 0) try out.append(a, ',');
        try out.appendSlice(a, "{\"path\":");
        try appendJsonString(a, out, storage.path);
        try out.print(a, ",\"total_bytes\":{d},\"free_bytes\":{d}}}", .{ storage.total_bytes, storage.free_bytes });
    }
    try out.appendSlice(a, "]}");
}

fn sizeText(buf: []u8, bytes: u64) Text {
    const units = [_]Text{ "B", "KiB", "MiB", "GiB", "TiB" };
    if (bytes < 1024) return std.fmt.bufPrint(buf, "{d} B", .{bytes}) catch "?";
    var value: f64 = @floatFromInt(bytes);
    var index: usize = 0;
    while (value >= 1024 and index + 1 < units.len) : (index += 1) value /= 1024;
    return std.fmt.bufPrint(buf, "{d:.1} {s}", .{ value, units[index] }) catch "?";
}

fn appendFingerprintHuman(a: Allocator, out: *std.ArrayList(u8), fp: *const hardware.Fingerprint) !void {
    var buf1: [32]u8 = undefined;
    var buf2: [32]u8 = undefined;
    try out.print(a, "系统: {s} {s} ({s})\n", .{ fp.os.name(), fp.os_version, fp.arch.name() });
    try out.print(a, "CPU: {s} {s} ({d} 物理核 / {d} 逻辑核)\n", .{ fp.cpu.vendor, fp.cpu.model, fp.cpu.physical_cores, fp.cpu.logical_cores });
    try out.print(a, "指令集: ", .{});
    if (fp.cpu.features.len == 0) {
        try out.appendSlice(a, "未知");
    } else {
        for (fp.cpu.features, 0..) |feature, i| {
            if (i > 0) try out.append(a, ' ');
            try out.appendSlice(a, feature);
        }
    }
    try out.append(a, '\n');
    try out.print(a, "内存: 可用 {s} / 总计 {s}\n", .{ sizeText(&buf1, fp.cpu.available_mem_bytes), sizeText(&buf2, fp.cpu.total_mem_bytes) });
    if (fp.gpus.len == 0) {
        try out.appendSlice(a, "GPU: 未探测到\n");
    }
    for (fp.gpus, 0..) |gpu, i| {
        try out.print(a, "GPU[{d}]: {s} {s}", .{ i, gpu.vendor.name(), gpu.model });
        if (gpu.vram_total_bytes > 0) try out.print(a, " 显存 {s}", .{sizeText(&buf1, gpu.vram_total_bytes)});
        if (gpu.unified_memory) try out.appendSlice(a, " [统一内存]");
        if (gpu.driver_version.len > 0) try out.print(a, " 驱动 {s}", .{gpu.driver_version});
        if (gpu.compute_capability.len > 0) try out.print(a, " 计算能力 {s}", .{gpu.compute_capability});
        if (gpu.gfx_arch.len > 0) try out.print(a, " gfx {s}", .{gpu.gfx_arch});
        if (gpu.supported_backends.len > 0) {
            try out.appendSlice(a, " 后端 ");
            for (gpu.supported_backends, 0..) |backend, j| {
                if (j > 0) try out.append(a, ',');
                try out.appendSlice(a, backend);
            }
        }
        try out.append(a, '\n');
    }
    for (fp.storages) |storage| {
        try out.print(a, "磁盘 {s}: 可用 {s} / 总计 {s}\n", .{ storage.path, sizeText(&buf1, storage.free_bytes), sizeText(&buf2, storage.total_bytes) });
    }
}

fn appendEngineJson(a: Allocator, out: *std.ArrayList(u8), choice: selection.EngineChoice, fp: *const hardware.Fingerprint, disk_free: ?u64) !void {
    const build = choice.build;
    try out.appendSlice(a, "{\"build\":{\"id\":");
    try appendJsonString(a, out, build.id);
    try out.appendSlice(a, ",\"version\":");
    try appendJsonString(a, out, build.version);
    try out.appendSlice(a, ",\"os\":");
    try appendJsonString(a, out, build.os);
    try out.appendSlice(a, ",\"arch\":");
    try appendJsonString(a, out, build.arch);
    try out.appendSlice(a, ",\"backend\":");
    try appendJsonString(a, out, build.backend);
    try out.appendSlice(a, ",\"url\":");
    try appendJsonString(a, out, build.url);
    try out.print(a, ",\"size_bytes\":{d}}},\"gpu_index\":", .{build.size_bytes});
    if (choice.gpu_index) |index| try out.print(a, "{d}", .{index}) else try out.appendSlice(a, "null");
    try out.appendSlice(a, ",\"gpu_model\":");
    if (choice.gpu_index) |index| {
        if (index < fp.gpus.len) try appendJsonString(a, out, fp.gpus[index].model) else try out.appendSlice(a, "null");
    } else try out.appendSlice(a, "null");
    const budget = selection.computeBudget(fp, build, choice.gpu_index);
    try out.print(a, ",\"budget\":{{\"vram_bytes\":{d},\"ram_bytes\":{d},\"unified_memory\":", .{ budget.vram_bytes, budget.ram_bytes });
    try appendJsonBool(a, out, budget.unified_memory);
    try out.appendSlice(a, ",\"gpu_available\":");
    try appendJsonBool(a, out, budget.gpu_available);
    try out.appendSlice(a, "},\"capabilities\":{\"quant_types\":");
    try appendStringArray(a, out, build.capabilities.quant_types);
    try out.appendSlice(a, ",\"model_architectures\":");
    try appendStringArray(a, out, build.capabilities.model_architectures);
    try out.print(a, ",\"max_context\":{d},\"partial_offload\":", .{build.capabilities.max_context});
    try appendJsonBool(a, out, build.capabilities.partial_offload);
    try out.appendSlice(a, ",\"tensor_split\":");
    try appendJsonBool(a, out, build.capabilities.tensor_split);
    try out.appendSlice(a, ",\"tool_calling\":");
    try appendJsonBool(a, out, build.capabilities.tool_calling);
    try out.appendSlice(a, "},\"disk_free_bytes\":");
    if (disk_free) |free| try out.print(a, "{d}", .{free}) else try out.appendSlice(a, "null");
    try out.append(a, '}');
}

fn appendCandidateJson(a: Allocator, out: *std.ArrayList(u8), candidate: selection.ModelCandidate, site: ?catalog.Site) !void {
    const model = candidate.model;
    try out.appendSlice(a, "{\"id\":");
    try appendJsonString(a, out, model.id);
    try out.appendSlice(a, ",\"display_name\":");
    try appendJsonString(a, out, model.display_name);
    try out.appendSlice(a, ",\"file\":");
    try appendJsonString(a, out, model.file);
    try out.print(a, ",\"size_bytes\":{d},\"quant\":", .{model.size_bytes});
    try appendJsonString(a, out, model.quant);
    try out.appendSlice(a, ",\"format\":");
    try appendJsonString(a, out, model.format);
    try out.appendSlice(a, ",\"model_arch\":");
    try appendJsonString(a, out, model.model_arch);
    try out.appendSlice(a, ",\"fit\":");
    try appendJsonString(a, out, candidate.fit.name());
    try out.appendSlice(a, ",\"recommended\":");
    try appendJsonBool(a, out, candidate.recommended);
    try out.print(a, ",\"quality\":{d:.1}", .{candidate.quality});
    try out.appendSlice(a, ",\"disk_ok\":");
    try appendJsonBool(a, out, candidate.disk_ok);
    try out.appendSlice(a, ",\"local_path\":");
    try appendOptString(a, out, candidate.local_path);
    try out.appendSlice(a, ",\"memory\":{");
    try out.print(a, "\"context_tokens\":{d},\"weights_bytes\":{d},\"kv_cache_bytes\":{d},\"compute_bytes\":{d},\"fixed_bytes\":{d},\"total_bytes\":{d},\"required_disk_bytes\":{d}}}", .{
        candidate.memory.context_tokens,
        candidate.memory.weights_bytes,
        candidate.memory.kv_cache_bytes,
        candidate.memory.compute_bytes,
        candidate.memory.fixed_bytes,
        candidate.memory.total_bytes,
        candidate.memory.required_disk_bytes,
    });
    var url: ?Text = null;
    if (site) |selected_site| {
        if (candidate.local_path == null) {
            var ignored: Text = "";
            url = selection.resolveModelUrl(a, selected_site, model, &ignored) catch null;
        }
    }
    try out.appendSlice(a, ",\"download_url\":");
    try appendOptString(a, out, url);
    try out.append(a, '}');
}

fn appendPlanJson(
    a: Allocator,
    out: *std.ArrayList(u8),
    fp: *const hardware.Fingerprint,
    choice: selection.EngineChoice,
    site: ?catalog.Site,
    candidates: []selection.ModelCandidate,
    selected: ?selection.ModelCandidate,
    selected_url: ?Text,
    disk_free: ?u64,
    profile: selection.Profile,
) !void {
    try out.appendSlice(a, "{\"hardware\":");
    try appendFingerprintJson(a, out, fp);
    try out.appendSlice(a, ",\"engine\":");
    try appendEngineJson(a, out, choice, fp, disk_free);
    try out.appendSlice(a, ",\"profile\":");
    try appendJsonString(a, out, profile.name());
    try out.appendSlice(a, ",\"site\":");
    if (site) |selected_site| try appendJsonString(a, out, selected_site.id) else try out.appendSlice(a, "null");
    try out.appendSlice(a, ",\"models\":[");
    for (candidates, 0..) |candidate, i| {
        if (i > 0) try out.append(a, ',');
        try appendCandidateJson(a, out, candidate, site);
    }
    try out.appendSlice(a, "],\"selected_model\":");
    if (selected) |candidate| {
        try out.appendSlice(a, "{\"id\":");
        try appendJsonString(a, out, candidate.model.id);
        try out.appendSlice(a, ",\"file\":");
        try appendJsonString(a, out, candidate.model.file);
        try out.appendSlice(a, ",\"fit\":");
        try appendJsonString(a, out, candidate.fit.name());
        try out.appendSlice(a, ",\"local_path\":");
        try appendOptString(a, out, candidate.local_path);
        try out.appendSlice(a, ",\"download_url\":");
        try appendOptString(a, out, selected_url);
        try out.append(a, '}');
    } else {
        try out.appendSlice(a, "null");
    }
    try out.append(a, '}');
}

fn appendPlanHuman(
    a: Allocator,
    out: *std.ArrayList(u8),
    fp: *const hardware.Fingerprint,
    choice: selection.EngineChoice,
    site: ?catalog.Site,
    candidates: []selection.ModelCandidate,
    selected: ?selection.ModelCandidate,
    selected_url: ?Text,
    disk_free: ?u64,
) !void {
    var buf1: [32]u8 = undefined;
    var buf2: [32]u8 = undefined;
    try appendFingerprintHuman(a, out, fp);
    const build = choice.build;
    try out.print(a, "houtou 构建: {s} (版本 {s}，后端 {s}，{s}/{s}, {s})\n", .{
        build.id,
        build.version,
        build.backend,
        build.os,
        build.arch,
        sizeText(&buf1, build.size_bytes),
    });
    if (choice.gpu_index) |index| {
        if (index < fp.gpus.len) try out.print(a, "使用 GPU[{d}]: {s}\n", .{ index, fp.gpus[index].model });
    } else {
        try out.appendSlice(a, "使用 CPU 构建\n");
    }
    const budget = selection.computeBudget(fp, build, choice.gpu_index);
    if (budget.gpu_available) {
        if (budget.unified_memory) {
            try out.print(a, "预算: 统一内存 {s} / 内存 {s}\n", .{ sizeText(&buf1, budget.vram_bytes), sizeText(&buf2, budget.ram_bytes) });
        } else {
            try out.print(a, "预算: 显存 {s} / 内存 {s}\n", .{ sizeText(&buf1, budget.vram_bytes), sizeText(&buf2, budget.ram_bytes) });
        }
    } else {
        try out.print(a, "预算: 内存 {s}\n", .{sizeText(&buf1, budget.ram_bytes)});
    }
    if (disk_free) |free| {
        try out.print(a, "下载目标磁盘可用: {s}\n", .{sizeText(&buf1, free)});
    }
    if (site) |selected_site| {
        try out.print(a, "下载站点: {s} ({s})\n", .{ selected_site.id, selected_site.base_url });
    } else {
        try out.appendSlice(a, "下载站点: 未指定（使用 --site 选择后生成下载地址）\n");
    }
    try out.print(a, "模型候选 ({d}):\n", .{candidates.len});
    if (candidates.len == 0) try out.appendSlice(a, "  无可用模型\n");
    for (candidates) |candidate| {
        try out.appendSlice(a, "  ");
        if (candidate.recommended) try out.appendSlice(a, "[推荐] ");
        try out.print(a, "{s} ({s}) {s} {s} 质量 {d:.1} 估算 {s} 磁盘需 {s} 适配 {s}", .{
            candidate.model.id,
            candidate.model.display_name,
            candidate.model.quant,
            sizeText(&buf1, candidate.model.size_bytes),
            candidate.quality,
            sizeText(&buf2, candidate.memory.total_bytes),
            sizeText(&buf1, candidate.memory.required_disk_bytes),
            candidate.fit.name(),
        });
        if (!candidate.disk_ok) try out.appendSlice(a, " [磁盘不足]");
        if (candidate.local_path) |local| {
            try out.print(a, " 本地 {s}", .{local});
        } else if (site) |selected_site| {
            var diag: Text = "";
            if (selection.resolveModelUrl(a, selected_site, candidate.model, &diag)) |url| {
                try out.print(a, " 下载 {s}", .{url});
            } else |_| {
                try out.appendSlice(a, " [该站点无固定路径]");
            }
        }
        try out.append(a, '\n');
    }
    if (selected) |candidate| {
        try out.print(a, "选中模型: {s} ({s})\n", .{ candidate.model.id, candidate.model.file });
        if (candidate.local_path) |local| {
            try out.print(a, "本机路径: {s}\n", .{local});
        } else if (selected_url) |url| {
            try out.print(a, "下载地址: {s}\n", .{url});
        }
    } else {
        try out.appendSlice(a, "选中模型: 无满足显存/内存/磁盘条件的模型\n");
    }
}

fn badArgs() error{Reported} {
    std.debug.print("{s}\n", .{usage});
    return error.Reported;
}

fn report(path: Text, diag: Text, err: anyerror) error{Reported} {
    std.debug.print("wukong: {s}: {s}\n", .{ path, if (diag.len > 0) diag else @errorName(err) });
    return error.Reported;
}

test "大小格式化与路径后缀匹配" {
    var buf: [32]u8 = undefined;
    try std.testing.expectEqualStrings("512 B", sizeText(&buf, 512));
    try std.testing.expectEqualStrings("1.0 KiB", sizeText(&buf, 1024));
    try std.testing.expect(endsWithIgnoreCase("Model.GGUF", ".gguf"));
}
