// wukong 构建选择、模型资源估算与推荐、站点评分和固定路径解析。
// 本模块保持纯计算，不直接发起网络请求，便于在测试中覆盖各种硬件组合。
const std = @import("std");
const hardware = @import("../hardware.zig");
const catalog = @import("catalog.zig");
const Allocator = std.mem.Allocator;
const Text = []const u8;

const mib: u64 = 1024 * 1024;
const gib: u64 = 1024 * mib;

fn sameIgnoreCase(x: Text, y: Text) bool {
    return std.ascii.eqlIgnoreCase(x, y);
}

fn containsIgnoreCase(items: []const Text, needle: Text) bool {
    for (items) |item| if (sameIgnoreCase(item, needle)) return true;
    return false;
}

pub fn normalizeOs(text: Text) Text {
    if (sameIgnoreCase(text, "linux")) return "linux";
    if (sameIgnoreCase(text, "windows") or sameIgnoreCase(text, "win32")) return "windows";
    if (sameIgnoreCase(text, "macos") or sameIgnoreCase(text, "darwin") or sameIgnoreCase(text, "osx")) return "macos";
    return "unknown";
}

pub fn normalizeArch(text: Text) Text {
    if (sameIgnoreCase(text, "x86_64") or sameIgnoreCase(text, "amd64") or sameIgnoreCase(text, "x64")) return "x86_64";
    if (sameIgnoreCase(text, "arm64") or sameIgnoreCase(text, "aarch64")) return "arm64";
    if (sameIgnoreCase(text, "riscv64") or sameIgnoreCase(text, "riscv")) return "riscv64";
    return "unknown";
}

fn normalizeBackend(text: Text) Text {
    if (sameIgnoreCase(text, "cuda")) return "cuda";
    if (sameIgnoreCase(text, "rocm") or sameIgnoreCase(text, "hip")) return "rocm";
    if (sameIgnoreCase(text, "metal")) return "metal";
    if (sameIgnoreCase(text, "vulkan")) return "vulkan";
    if (sameIgnoreCase(text, "oneapi") or sameIgnoreCase(text, "sycl") or sameIgnoreCase(text, "level_zero") or sameIgnoreCase(text, "level-zero")) return "oneapi";
    if (sameIgnoreCase(text, "cpu")) return "cpu";
    return text;
}

fn parseLeadingNumber(text: Text) struct { value: u64, rest: Text } {
    var i: usize = 0;
    while (i < text.len and std.ascii.isDigit(text[i])) : (i += 1) {}
    if (i == 0) return .{ .value = 0, .rest = text };
    return .{ .value = std.fmt.parseInt(u64, text[0..i], 10) catch 0, .rest = text[i..] };
}

/// 比较点分版本号，支持 "550.54.15"、"8.6"、"6.8.0-generic" 等格式。
pub fn versionCompare(left: Text, right: Text) std.math.Order {
    const x = std.mem.trimStart(u8, left, "vV ");
    const y = std.mem.trimStart(u8, right, "vV ");
    if (x.len == 0 and y.len == 0) return .eq;
    if (x.len == 0) return .lt;
    if (y.len == 0) return .gt;
    var xi = std.mem.splitAny(u8, x, ".-+_");
    var yi = std.mem.splitAny(u8, y, ".-+_");
    while (true) {
        const xs = xi.next();
        const ys = yi.next();
        if (xs == null and ys == null) return .eq;
        const xp = parseLeadingNumber(xs orelse "0");
        const yp = parseLeadingNumber(ys orelse "0");
        if (xp.value < yp.value) return .lt;
        if (xp.value > yp.value) return .gt;
        if (xp.rest.len > 0 and yp.rest.len > 0) {
            const order = std.mem.order(u8, xp.rest, yp.rest);
            if (order != .eq) return order;
        }
    }
}

fn versionAtLeast(actual: Text, required: Text) bool {
    if (required.len == 0) return true;
    if (actual.len == 0) return false;
    return versionCompare(actual, required) != .lt;
}

fn normalizeComputeCapability(raw: Text) ?u32 {
    var text = std.mem.trim(u8, raw, " \t");
    if (std.mem.startsWith(u8, text, "sm_")) text = text[3..];
    if (text.len == 0) return null;
    if (std.mem.indexOfScalar(u8, text, '.')) |dot| {
        const major = std.fmt.parseInt(u32, text[0..dot], 10) catch return null;
        const minor = std.fmt.parseInt(u32, text[dot + 1 ..], 10) catch return null;
        return major * 10 + minor;
    }
    return std.fmt.parseInt(u32, text, 10) catch null;
}

fn cpuFeaturePresent(fp: *const hardware.Fingerprint, required: Text) bool {
    const alias = if (sameIgnoreCase(required, "avx512")) "avx512f" else if (sameIgnoreCase(required, "neon")) "asimd" else required;
    for (fp.cpu.features) |feature| {
        if (sameIgnoreCase(feature, required) or sameIgnoreCase(feature, alias)) return true;
    }
    return false;
}

fn cpuFeaturesMatch(build: catalog.EngineBuild, fp: *const hardware.Fingerprint) bool {
    for (build.cpu_features) |required| {
        if (!cpuFeaturePresent(fp, required)) return false;
    }
    return true;
}

fn vendorMatchesBuild(build: catalog.EngineBuild, gpu: hardware.Gpu) bool {
    if (build.gpu_vendors.len == 0) return true;
    for (build.gpu_vendors) |vendor| {
        if (sameIgnoreCase(vendor, gpu.vendor.name())) return true;
        if (sameIgnoreCase(vendor, gpu.vendor_name)) return true;
    }
    return false;
}

fn gpuRuntimeVersion(backend: Text, gpu: hardware.Gpu) Text {
    if (sameIgnoreCase(backend, "cuda")) return gpu.cuda_version;
    if (sameIgnoreCase(backend, "rocm")) return gpu.rocm_version;
    if (sameIgnoreCase(backend, "oneapi")) return gpu.oneapi_version;
    return gpu.runtime_version;
}

fn buildMatchesGpu(build: catalog.EngineBuild, fp: *const hardware.Fingerprint, gpu: hardware.Gpu) bool {
    const backend = normalizeBackend(build.backend);
    if (sameIgnoreCase(backend, "cpu")) return false;
    if (!vendorMatchesBuild(build, gpu)) return false;
    if (sameIgnoreCase(backend, "cuda") and gpu.vendor != .nvidia) return false;
    if (sameIgnoreCase(backend, "rocm") and gpu.vendor != .amd) return false;
    if (sameIgnoreCase(backend, "oneapi") and gpu.vendor != .intel) return false;
    if (sameIgnoreCase(backend, "metal") and fp.os != .macos) return false;
    if (!versionAtLeast(fp.os_version, build.min_os_version)) return false;
    if (!versionAtLeast(gpu.driver_version, build.min_driver)) return false;
    if (!versionAtLeast(gpuRuntimeVersion(backend, gpu), build.min_runtime)) return false;
    if (build.min_vram_bytes > 0 and gpu.vram_total_bytes < build.min_vram_bytes) return false;
    if (build.min_compute_capability.len > 0) {
        const required = normalizeComputeCapability(build.min_compute_capability) orelse return false;
        const actual = normalizeComputeCapability(gpu.compute_capability) orelse return false;
        if (actual < required) return false;
    }
    if (build.compute_capabilities.len > 0) {
        const actual_raw = normalizeComputeCapability(gpu.compute_capability) orelse return false;
        var matched = false;
        for (build.compute_capabilities) |item| {
            const cap = normalizeComputeCapability(item) orelse continue;
            if (cap == actual_raw) {
                matched = true;
                break;
            }
        }
        if (!matched) return false;
    }
    if (build.gfx_arches.len > 0) {
        if (gpu.gfx_arch.len == 0 or !containsIgnoreCase(build.gfx_arches, gpu.gfx_arch)) return false;
    }
    if (build.gpu_vendors.len == 0) {
        // 未知厂商后端依赖探测结果显式声明的 supported_backends。
        if (!sameIgnoreCase(backend, "vulkan") and !containsIgnoreCase(gpu.supported_backends, build.backend)) return false;
    }
    return true;
}

fn backendRank(gpu: hardware.Gpu, backend_raw: Text) u32 {
    const backend = normalizeBackend(backend_raw);
    if (sameIgnoreCase(backend, "cpu")) return 1;
    if (sameIgnoreCase(backend, "cuda")) return if (gpu.vendor == .nvidia) 100 else 10;
    if (sameIgnoreCase(backend, "rocm")) return if (gpu.vendor == .amd) 100 else 10;
    if (sameIgnoreCase(backend, "oneapi")) return if (gpu.vendor == .intel) 100 else 10;
    if (sameIgnoreCase(backend, "metal")) return if (gpu.vendor == .apple) 100 else if (gpu.vendor == .amd or gpu.vendor == .intel) 70 else 30;
    if (sameIgnoreCase(backend, "vulkan")) return 40;
    if (containsIgnoreCase(gpu.supported_backends, backend_raw)) return 100;
    return 20;
}

pub const EngineChoice = struct {
    build: catalog.EngineBuild,
    gpu_index: ?usize = null,
    rank: u32 = 0,
    gpu_preference: u64 = 0,
    reason: Text = "",
};

fn gpuPreference(gpu: hardware.Gpu) u64 {
    var score: u64 = if (gpu.integrated) 0 else 1000;
    score += gpu.vram_total_bytes / mib;
    return score;
}

pub fn selectBuild(cat: catalog.Catalog, fp: *const hardware.Fingerprint, diag: *Text) !EngineChoice {
    diag.* = "";
    const os_name = fp.os.name();
    const arch_name = fp.arch.name();
    var best: ?EngineChoice = null;
    for (cat.builds) |build| {
        if (!sameIgnoreCase(normalizeOs(build.os), os_name)) continue;
        if (!sameIgnoreCase(normalizeArch(build.arch), arch_name)) continue;
        if (!versionAtLeast(fp.os_version, build.min_os_version)) continue;
        if (!cpuFeaturesMatch(build, fp)) continue;
        if (sameIgnoreCase(normalizeBackend(build.backend), "cpu")) {
            const cpu_rank: u32 = 1 + @as(u32, @intCast(build.cpu_features.len)) * 10;
            const candidate = EngineChoice{ .build = build, .gpu_index = null, .rank = cpu_rank, .reason = "CPU 构建" };
            if (betterChoice(candidate, best)) best = candidate;
            continue;
        }
        for (fp.gpus, 0..) |gpu, index| {
            if (!buildMatchesGpu(build, fp, gpu)) continue;
            const rank = backendRank(gpu, build.backend);
            const candidate = EngineChoice{
                .build = build,
                .gpu_index = index,
                .rank = rank,
                .gpu_preference = gpuPreference(gpu),
                .reason = build.backend,
            };
            if (betterChoice(candidate, best)) best = candidate;
        }
    }
    return best orelse {
        diag.* = "没有匹配本机平台和驱动的 wukong 构建";
        return error.NoCompatibleBuild;
    };
}

fn betterChoice(candidate: EngineChoice, current: ?EngineChoice) bool {
    const existing = current orelse return true;
    if (candidate.rank != existing.rank) return candidate.rank > existing.rank;
    if (candidate.gpu_preference != existing.gpu_preference) return candidate.gpu_preference > existing.gpu_preference;
    const order = versionCompare(candidate.build.version, existing.build.version);
    if (order != .eq) return order == .gt;
    return std.mem.order(u8, candidate.build.id, existing.build.id) == .lt;
}

pub const Profile = enum {
    agentic,
    coding,
    general,

    pub fn parse(text: Text) ?Profile {
        if (sameIgnoreCase(text, "agentic")) return .agentic;
        if (sameIgnoreCase(text, "coding")) return .coding;
        if (sameIgnoreCase(text, "general")) return .general;
        return null;
    }

    pub fn name(self: Profile) Text {
        return switch (self) {
            .agentic => "agentic",
            .coding => "coding",
            .general => "general",
        };
    }
};

pub const Fit = enum {
    full_gpu,
    partial_gpu,
    cpu,
    unsupported,

    pub fn name(self: Fit) Text {
        return switch (self) {
            .full_gpu => "full_gpu",
            .partial_gpu => "partial_gpu",
            .cpu => "cpu",
            .unsupported => "unsupported",
        };
    }

    pub fn rank(self: Fit) u8 {
        return switch (self) {
            .full_gpu => 3,
            .partial_gpu => 2,
            .cpu => 1,
            .unsupported => 0,
        };
    }
};

pub const MemoryEstimate = struct {
    context_tokens: u32,
    weights_bytes: u64,
    kv_cache_bytes: u64,
    compute_bytes: u64,
    fixed_bytes: u64,
    total_bytes: u64,
    required_disk_bytes: u64,
};

pub const Budget = struct {
    vram_bytes: u64 = 0,
    ram_bytes: u64 = 0,
    unified_memory: bool = false,
    gpu_available: bool = false,
};

fn satAdd(x: u64, y: u64) u64 {
    return std.math.add(u64, x, y) catch std.math.maxInt(u64);
}

fn satMul(x: u64, y: u64) u64 {
    return std.math.mul(u64, x, y) catch std.math.maxInt(u64);
}

fn satSub(x: u64, y: u64) u64 {
    return if (x > y) x - y else 0;
}

pub fn computeBudget(fp: *const hardware.Fingerprint, build: catalog.EngineBuild, gpu_index: ?usize) Budget {
    const total = fp.cpu.total_mem_bytes;
    const available = if (fp.cpu.available_mem_bytes > 0) fp.cpu.available_mem_bytes else total;
    const base = @min(available, total);
    const os_reserve = @max(gib, total * 15 / 100);
    const ram = satSub(base, os_reserve);
    const is_cpu_build = sameIgnoreCase(normalizeBackend(build.backend), "cpu");
    const gpu_slice = if (gpu_index) |index| if (index < fp.gpus.len) fp.gpus[index] else null else null;
    if (is_cpu_build or gpu_slice == null) {
        return .{ .ram_bytes = ram, .gpu_available = false };
    }
    const gpu = gpu_slice.?;
    if (gpu.unified_memory) {
        var gpu_cap = ram;
        if (gpu.recommended_working_set_bytes > 0) gpu_cap = @min(gpu_cap, gpu.recommended_working_set_bytes);
        return .{ .vram_bytes = gpu_cap, .ram_bytes = ram, .unified_memory = true, .gpu_available = true };
    }
    const display_reserve = @max(512 * mib, gpu.vram_total_bytes * 8 / 100);
    return .{
        .vram_bytes = satSub(gpu.vram_total_bytes, display_reserve),
        .ram_bytes = ram,
        .unified_memory = false,
        .gpu_available = gpu.vram_total_bytes > 0,
    };
}

pub fn estimateMemory(model: catalog.ModelEntry, context_tokens: u32, concurrency: u32) MemoryEstimate {
    const weights = satAdd(model.size_bytes, (satMul(model.size_bytes, 3) + 99) / 100);
    const kv = satMul(satMul(model.kv_bytes_per_token, context_tokens), if (concurrency == 0) 1 else concurrency);
    const compute = @max(256 * mib, satMul(weights, 8) / 100);
    const fixed: u64 = 128 * mib;
    const total = satAdd(satAdd(satAdd(weights, kv), compute), fixed);
    const disk_extra = @max(512 * mib, satMul(model.size_bytes, 5) / 100);
    return .{
        .context_tokens = context_tokens,
        .weights_bytes = weights,
        .kv_cache_bytes = kv,
        .compute_bytes = compute,
        .fixed_bytes = fixed,
        .total_bytes = total,
        .required_disk_bytes = satAdd(model.size_bytes, disk_extra),
    };
}

fn classifyFit(budget: Budget, build: catalog.EngineBuild, estimate: MemoryEstimate) Fit {
    if (budget.gpu_available) {
        if (estimate.total_bytes <= budget.vram_bytes) return .full_gpu;
        if (budget.unified_memory) {
            if (estimate.total_bytes <= budget.ram_bytes) return .cpu;
            return .unsupported;
        }
        if (build.capabilities.partial_offload) {
            const min_gpu = satMul(estimate.weights_bytes, 25) / 100;
            if (budget.vram_bytes >= min_gpu and estimate.total_bytes <= satAdd(budget.vram_bytes, budget.ram_bytes)) {
                return .partial_gpu;
            }
        }
    }
    if (estimate.total_bytes <= budget.ram_bytes) return .cpu;
    return .unsupported;
}

pub const LocalModel = struct {
    file_name: Text,
    path: Text,
};

pub const Options = struct {
    context_tokens: u32 = 8192,
    concurrency: u32 = 1,
    profile: Profile = .agentic,
    require_tool_calling: bool = true,
    disk_free_bytes: ?u64 = null,
    local_models: []const LocalModel = &.{},
    model_filter: ?Text = null,
};

pub const ModelCandidate = struct {
    model: catalog.ModelEntry,
    fit: Fit,
    memory: MemoryEstimate,
    disk_ok: bool = true,
    local_path: ?Text = null,
    quality: f64 = 0,
    recommended: bool = false,
    url: ?Text = null,
};

fn modelSupportedByBuild(build: catalog.EngineBuild, model: catalog.ModelEntry) bool {
    if (!versionAtLeast(build.version, model.min_wukong_version)) return false;
    if (build.capabilities.quant_types.len > 0 and !containsIgnoreCase(build.capabilities.quant_types, model.quant)) return false;
    if (build.capabilities.model_architectures.len > 0 and !containsIgnoreCase(build.capabilities.model_architectures, model.model_arch)) return false;
    if (model.supported_backends.len > 0 and !containsIgnoreCase(model.supported_backends, build.backend) and !containsIgnoreCase(model.supported_backends, "all")) return false;
    return true;
}

fn qualityFor(model: catalog.ModelEntry, profile: Profile) f64 {
    const value = switch (profile) {
        .agentic => model.quality.agentic,
        .coding => model.quality.coding,
        .general => model.quality.general,
    };
    return if (value > 0) value else model.quality.average();
}

fn findLocalModel(local_models: []const LocalModel, model: catalog.ModelEntry) ?LocalModel {
    for (local_models) |local| {
        if (sameIgnoreCase(local.file_name, model.file) or sameIgnoreCase(local.file_name, model.id)) return local;
    }
    return null;
}

fn candidateLess(_: void, left: ModelCandidate, right: ModelCandidate) bool {
    if (left.fit.rank() != right.fit.rank()) return left.fit.rank() > right.fit.rank();
    if (left.disk_ok != right.disk_ok) return left.disk_ok;
    if (left.quality != right.quality) return left.quality > right.quality;
    if (left.memory.total_bytes != right.memory.total_bytes) return left.memory.total_bytes < right.memory.total_bytes;
    return std.mem.order(u8, left.model.id, right.model.id) == .lt;
}

pub fn evaluateModels(
    a: Allocator,
    cat: catalog.Catalog,
    fp: *const hardware.Fingerprint,
    choice: EngineChoice,
    options: Options,
    diag: *Text,
) ![]ModelCandidate {
    diag.* = "";
    var list: std.ArrayList(ModelCandidate) = .empty;
    const budget = computeBudget(fp, choice.build, choice.gpu_index);
    for (cat.models) |model| {
        if (!modelSupportedByBuild(choice.build, model)) continue;
        if (options.require_tool_calling and !model.tool_calling) continue;
        if (options.model_filter) |filter| {
            if (!sameIgnoreCase(model.id, filter) and !sameIgnoreCase(model.file, filter)) continue;
        }
        const requested_ctx = if (options.context_tokens == 0) 8192 else options.context_tokens;
        const context_tokens: u32 = if (model.context_max > 0) @min(model.context_max, requested_ctx) else requested_ctx;
        const memory = estimateMemory(model, context_tokens, options.concurrency);
        const fit = classifyFit(budget, choice.build, memory);
        const local = findLocalModel(options.local_models, model);
        const disk_ok = if (local != null) true else if (options.disk_free_bytes) |free| free >= memory.required_disk_bytes else true;
        try list.append(a, .{
            .model = model,
            .fit = fit,
            .memory = memory,
            .disk_ok = disk_ok,
            .local_path = if (local) |item| item.path else null,
            .quality = qualityFor(model, options.profile),
        });
    }
    if (options.model_filter != null and list.items.len == 0) {
        diag.* = "没有找到匹配的模型";
        return error.ModelNotFound;
    }
    std.mem.sort(ModelCandidate, list.items, {}, candidateLess);
    for (list.items) |*candidate| {
        if (candidate.fit != .unsupported and candidate.disk_ok) {
            candidate.recommended = true;
            break;
        }
    }
    return list.items;
}

pub const SiteProbeResult = struct {
    site_id: Text,
    ok: bool = false,
    ttfb_ms: u64 = 0,
    throughput_bytes_per_s: f64 = 0,
};

pub const SiteScores = struct {
    scores: []f64,
    best: ?usize,
};

/// 综合分 = 吞吐分 × 70% + 首字节延迟分 × 30%，各站点之间按相对值归一化。
pub fn scoreSites(a: Allocator, results: []const SiteProbeResult) !SiteScores {
    var scores = try a.alloc(f64, results.len);
    for (scores) |*score| score.* = 0;
    var max_throughput: f64 = 0;
    var min_ttfb: u64 = std.math.maxInt(u64);
    for (results) |result| {
        if (!result.ok) continue;
        if (result.throughput_bytes_per_s > max_throughput) max_throughput = result.throughput_bytes_per_s;
        if (result.ttfb_ms > 0 and result.ttfb_ms < min_ttfb) min_ttfb = result.ttfb_ms;
    }
    var best: ?usize = null;
    for (results, 0..) |result, i| {
        if (!result.ok or result.throughput_bytes_per_s <= 0 or max_throughput <= 0) continue;
        const throughput_norm = result.throughput_bytes_per_s / max_throughput;
        const latency_norm = if (result.ttfb_ms == 0 or min_ttfb == std.math.maxInt(u64)) 1.0 else @as(f64, @floatFromInt(min_ttfb)) / @as(f64, @floatFromInt(@max(result.ttfb_ms, 1)));
        scores[i] = throughput_norm * 0.7 + latency_norm * 0.3;
        if (best == null or scores[i] > scores[best.?]) best = i;
    }
    return .{ .scores = scores, .best = best };
}

pub fn chooseSite(a: Allocator, results: []const SiteProbeResult) !?usize {
    const scored = try scoreSites(a, results);
    return scored.best;
}

pub fn findSite(cat: catalog.Catalog, site_id: Text) ?catalog.Site {
    for (cat.sites) |site| if (sameIgnoreCase(site.id, site_id)) return site;
    return null;
}

fn modelPathForSite(model: catalog.ModelEntry, site_id: Text) ?Text {
    for (model.paths) |item| if (sameIgnoreCase(item.site, site_id)) return item.path;
    return null;
}

/// 按模型条目中该站点的固定路径拼接下载 URL；条目已给出完整 URL 时直接返回。
pub fn resolveModelUrl(a: Allocator, site: catalog.Site, model: catalog.ModelEntry, diag: *Text) !Text {
    const path = modelPathForSite(model, site.id) orelse {
        diag.* = std.fmt.allocPrint(a, "模型 {s} 没有站点 {s} 的固定路径", .{ model.id, site.id }) catch "模型缺少站点路径";
        return error.ModelNotAvailableOnSite;
    };
    if (std.mem.startsWith(u8, path, "http://") or std.mem.startsWith(u8, path, "https://")) return a.dupe(u8, path);
    const base = std.mem.trimEnd(u8, site.base_url, "/");
    const relative = std.mem.trimStart(u8, path, "/");
    return std.fmt.allocPrint(a, "{s}/{s}", .{ base, relative });
}

fn makeFingerprint(cpu_arch: hardware.Arch, cores: u32, total_mem: u64, gpus: []const hardware.Gpu) hardware.Fingerprint {
    return .{
        .os = .linux,
        .os_version = "6.8.0",
        .arch = cpu_arch,
        .cpu = .{
            .arch = cpu_arch,
            .model = "test cpu",
            .physical_cores = cores,
            .logical_cores = cores,
            .features = &.{ "avx2", "avx512f", "asimd", "neon" },
            .total_mem_bytes = total_mem,
            .available_mem_bytes = total_mem,
        },
        .gpus = gpus,
    };
}

fn parseTestCatalog(a: Allocator) !catalog.Catalog {
    const input =
        \\{
        \\  "schema": 1,
        \\  "engine": {
        \\    "version": "0.1.0",
        \\    "builds": [
        \\      {"id":"cpu-avx2","version":"0.1.0","os":"linux","arch":"x86_64","backend":"cpu","cpu_features":["avx2"],"size_bytes":10,"url":"https://nuwa/cpu"},
        \\      {"id":"cpu-base","version":"0.1.0","os":"linux","arch":"x86_64","backend":"cpu","size_bytes":10,"url":"https://nuwa/base"},
        \\      {"id":"cuda-12","version":"0.1.0","os":"linux","arch":"x86_64","backend":"cuda","gpu_vendors":["nvidia"],"min_driver":"550.0","min_runtime":"12.4","min_compute_capability":"8.0","capabilities":{"quant_types":["Q4_K_M","Q8_0"],"model_architectures":["qwen3"],"partial_offload":true,"tool_calling":true},"size_bytes":10,"url":"https://nuwa/cuda"},
        \\      {"id":"rocm-6","version":"0.1.0","os":"linux","arch":"x86_64","backend":"rocm","gpu_vendors":["amd"],"gfx_arches":["gfx1100"],"capabilities":{"quant_types":["Q4_K_M"],"model_architectures":["qwen3"],"partial_offload":true},"size_bytes":10,"url":"https://nuwa/rocm"},
        \\      {"id":"metal-arm","version":"0.1.0","os":"macos","arch":"arm64","backend":"metal","gpu_vendors":["apple"],"size_bytes":10,"url":"https://nuwa/metal"}
        \\    ]
        \\  },
        \\  "models": [
        \\    {"id":"qwen3-8b","display_name":"Qwen3 8B","file":"qwen3-8b.gguf","size_bytes":5000000000,"quant":"Q4_K_M","model_arch":"qwen3","context_max":32768,"kv_bytes_per_token":131072,"tool_calling":true,"quality":{"agentic":75,"coding":70,"general":70},"paths":{"hf":"models/qwen3-8b.gguf","hf-mirror":"models/qwen3-8b.gguf","ms":"https://ms.example/qwen3-8b.gguf"}},
        \\    {"id":"qwen3-32b","display_name":"Qwen3 32B","file":"qwen3-32b.gguf","size_bytes":18000000000,"quant":"Q4_K_M","model_arch":"qwen3","context_max":32768,"kv_bytes_per_token":262144,"tool_calling":true,"quality":{"agentic":85},"paths":{"hf":"models/qwen3-32b.gguf"}},
        \\    {"id":"qwen3-1b","display_name":"Qwen3 1B","file":"qwen3-1b.gguf","size_bytes":800000000,"quant":"Q8_0","model_arch":"qwen3","context_max":32768,"kv_bytes_per_token":32768,"tool_calling":true,"quality":{"agentic":50},"paths":{"hf":"models/qwen3-1b.gguf"}},
        \\    {"id":"bad-quant","display_name":"Bad","file":"bad.gguf","size_bytes":1000,"quant":"Q2_0","model_arch":"qwen3","paths":{"hf":"models/bad.gguf"}},
        \\    {"id":"no-tools","display_name":"No Tools","file":"notools.gguf","size_bytes":1000,"quant":"Q4_K_M","model_arch":"qwen3","tool_calling":false,"paths":{"hf":"models/notools.gguf"}}
        \\  ],
        \\  "sites": [
        \\    {"id":"hf","base_url":"https://huggingface.co"},
        \\    {"id":"hf-mirror","base_url":"https://hf-mirror.com/"},
        \\    {"id":"ms","base_url":"https://modelscope.cn"}
        \\  ],
        \\  "probe": {"path":"probe.bin"}
        \\}
    ;
    var diag: Text = "";
    return catalog.parse(a, input, &diag);
}

test "版本号比较与归一化" {
    try std.testing.expectEqual(std.math.Order.lt, versionCompare("12.3", "12.4"));
    try std.testing.expectEqual(std.math.Order.gt, versionCompare("550.54.15", "550.0"));
    try std.testing.expectEqual(std.math.Order.eq, versionCompare("8.6", "8.6"));
    try std.testing.expectEqualStrings("x86_64", normalizeArch("amd64"));
    try std.testing.expectEqualStrings("arm64", normalizeArch("aarch64"));
    try std.testing.expectEqualStrings("macos", normalizeOs("darwin"));
    try std.testing.expectEqual(@as(?u32, 86), normalizeComputeCapability("sm_86"));
    try std.testing.expectEqual(@as(?u32, 86), normalizeComputeCapability("8.6"));
}

test "NVIDIA 机器选择 CUDA 构建并回退 CPU" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cat = try parseTestCatalog(a);
    const gpu = hardware.Gpu{
        .vendor = .nvidia,
        .vendor_name = "nvidia",
        .vram_total_bytes = 12 * gib,
        .driver_version = "555.1",
        .cuda_version = "12.4",
        .compute_capability = "8.6",
        .supported_backends = &.{ "cuda", "vulkan" },
    };
    const fp = makeFingerprint(.x86_64, 8, 32 * gib, &.{gpu});
    var diag: Text = "";
    const choice = try selectBuild(cat, &fp, &diag);
    try std.testing.expectEqualStrings("cuda-12", choice.build.id);
    try std.testing.expectEqual(@as(?usize, 0), choice.gpu_index);

    var old = gpu;
    old.driver_version = "540.0";
    const fp_old = makeFingerprint(.x86_64, 8, 32 * gib, &.{old});
    const fallback = try selectBuild(cat, &fp_old, &diag);
    try std.testing.expectEqualStrings("cpu-avx2", fallback.build.id);
    try std.testing.expect(fallback.gpu_index == null);
}

test "AMD ROCm 按 gfx 架构匹配，不匹配时回退 CPU" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cat = try parseTestCatalog(a);
    var gpu = hardware.Gpu{
        .vendor = .amd,
        .vendor_name = "amd",
        .vram_total_bytes = 16 * gib,
        .gfx_arch = "gfx1100",
        .driver_version = "6.2",
        .supported_backends = &.{ "rocm", "vulkan" },
    };
    const fp = makeFingerprint(.x86_64, 8, 32 * gib, &.{gpu});
    var diag: Text = "";
    const choice = try selectBuild(cat, &fp, &diag);
    try std.testing.expectEqualStrings("rocm-6", choice.build.id);

    gpu.gfx_arch = "gfx900";
    const fp_unsupported = makeFingerprint(.x86_64, 8, 32 * gib, &.{gpu});
    const fallback = try selectBuild(cat, &fp_unsupported, &diag);
    try std.testing.expectEqualStrings("cpu-avx2", fallback.build.id);
}

test "Apple Silicon 选择 Metal 构建" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cat = try parseTestCatalog(a);
    const gpu = hardware.Gpu{
        .vendor = .apple,
        .vendor_name = "apple",
        .integrated = true,
        .unified_memory = true,
        .vram_total_bytes = 32 * gib,
        .supported_backends = &.{"metal"},
    };
    var fp = makeFingerprint(.arm64, 10, 32 * gib, &.{gpu});
    fp.os = .macos;
    fp.os_version = "14.5";
    fp.cpu.features = &.{ "neon", "asimd" };
    var diag: Text = "";
    const choice = try selectBuild(cat, &fp, &diag);
    try std.testing.expectEqualStrings("metal-arm", choice.build.id);
    const budget = computeBudget(&fp, choice.build, choice.gpu_index);
    try std.testing.expect(budget.unified_memory);
    try std.testing.expect(budget.vram_bytes > 0);
}

test "模型显存内存适配等级与推荐排序" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cat = try parseTestCatalog(a);
    const gpu = hardware.Gpu{
        .vendor = .nvidia,
        .vendor_name = "nvidia",
        .vram_total_bytes = 12 * gib,
        .driver_version = "555.1",
        .cuda_version = "12.4",
        .compute_capability = "8.6",
        .supported_backends = &.{ "cuda", "vulkan" },
    };
    const fp = makeFingerprint(.x86_64, 8, 8 * gib, &.{gpu});
    var diag: Text = "";
    const choice = try selectBuild(cat, &fp, &diag);
    const candidates = try evaluateModels(a, cat, &fp, choice, .{ .context_tokens = 8192 }, &diag);
    try std.testing.expect(candidates.len == 3);
    try std.testing.expectEqualStrings("qwen3-8b", candidates[0].model.id);
    try std.testing.expectEqual(Fit.full_gpu, candidates[0].fit);
    try std.testing.expect(candidates[0].recommended);
    // 32B 模型超出显存和 8 GiB 内存预算；1B 全 GPU 可用但质量较低。
    try std.testing.expectEqual(Fit.full_gpu, candidates[1].fit);
    try std.testing.expectEqualStrings("qwen3-1b", candidates[1].model.id);
    try std.testing.expectEqual(Fit.unsupported, candidates[2].fit);
    try std.testing.expectEqualStrings("qwen3-32b", candidates[2].model.id);

    // 12 GiB 显存 + 16 GiB 内存：32B 模型可以部分卸载到 GPU。
    const fp_partial = makeFingerprint(.x86_64, 8, 16 * gib, &.{gpu});
    const partial = try evaluateModels(a, cat, &fp_partial, choice, .{ .context_tokens = 8192 }, &diag);
    for (partial) |candidate| {
        if (std.mem.eql(u8, candidate.model.id, "qwen3-32b")) {
            try std.testing.expectEqual(Fit.partial_gpu, candidate.fit);
        }
    }
}

test "统一内存不重复累加显存与内存" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cat = try parseTestCatalog(a);
    const gpu = hardware.Gpu{
        .vendor = .nvidia,
        .vendor_name = "nvidia",
        .unified_memory = true,
        .integrated = true,
        .vram_total_bytes = 16 * gib,
        .driver_version = "555.1",
        .cuda_version = "12.4",
        .compute_capability = "8.6",
    };
    // 统一内存设备预算来自系统内存池，而不是把 vram 与 ram 相加。
    const fp = makeFingerprint(.x86_64, 8, 4 * gib, &.{gpu});
    var diag: Text = "";
    const choice = try selectBuild(cat, &fp, &diag);
    const budget = computeBudget(&fp, choice.build, choice.gpu_index);
    try std.testing.expect(budget.unified_memory);
    try std.testing.expect(budget.vram_bytes <= budget.ram_bytes);
    const model = cat.models[0];
    const est = estimateMemory(model, 8192, 1);
    const candidates = try evaluateModels(a, cat, &fp, choice, .{ .context_tokens = 8192, .disk_free_bytes = 100 * gib }, &diag);
    for (candidates) |candidate| {
        if (std.mem.eql(u8, candidate.model.id, model.id)) {
            // 4 GiB 内存池放不下 8B 模型，不会因为 vram 字段虚增而被误判。
            try std.testing.expectEqual(Fit.unsupported, candidate.fit);
        }
    }
    _ = est;
}

test "硬盘空间不足时模型不进入推荐" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cat = try parseTestCatalog(a);
    const gpu = hardware.Gpu{
        .vendor = .nvidia,
        .vendor_name = "nvidia",
        .vram_total_bytes = 12 * gib,
        .driver_version = "555.1",
        .cuda_version = "12.4",
        .compute_capability = "8.6",
    };
    const fp = makeFingerprint(.x86_64, 8, 32 * gib, &.{gpu});
    var diag: Text = "";
    const choice = try selectBuild(cat, &fp, &diag);
    const candidates = try evaluateModels(a, cat, &fp, choice, .{ .disk_free_bytes = 1024 }, &diag);
    for (candidates) |candidate| {
        try std.testing.expect(!candidate.recommended);
        if (candidate.fit != .unsupported) try std.testing.expect(!candidate.disk_ok);
    }
    // 本机已有模型时跳过下载空间检查。
    const local = try evaluateModels(a, cat, &fp, choice, .{
        .disk_free_bytes = 1024,
        .local_models = &.{.{ .file_name = "qwen3-8b.gguf", .path = "/tmp/qwen3-8b.gguf" }},
    }, &diag);
    try std.testing.expect(local[0].recommended);
    try std.testing.expect(local[0].disk_ok);
    try std.testing.expectEqualStrings("/tmp/qwen3-8b.gguf", local[0].local_path.?);
}

test "站点测速评分选择最高分站点" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const results = [_]SiteProbeResult{
        .{ .site_id = "hf", .ok = true, .ttfb_ms = 80, .throughput_bytes_per_s = 10_000_000 },
        .{ .site_id = "hf-mirror", .ok = true, .ttfb_ms = 20, .throughput_bytes_per_s = 50_000_000 },
        .{ .site_id = "ms", .ok = false, .ttfb_ms = 10, .throughput_bytes_per_s = 100_000_000 },
    };
    const best = (try chooseSite(a, &results)).?;
    try std.testing.expectEqual(@as(usize, 1), best);
}

test "固定路径解析生成各站点下载 URL" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cat = try parseTestCatalog(a);
    const model = cat.models[0];
    var diag: Text = "";
    const hf = findSite(cat, "hf").?;
    const mirror = findSite(cat, "hf-mirror").?;
    const ms = findSite(cat, "ms").?;
    try std.testing.expectEqualStrings("https://huggingface.co/models/qwen3-8b.gguf", try resolveModelUrl(a, hf, model, &diag));
    try std.testing.expectEqualStrings("https://hf-mirror.com/models/qwen3-8b.gguf", try resolveModelUrl(a, mirror, model, &diag));
    try std.testing.expectEqualStrings("https://ms.example/qwen3-8b.gguf", try resolveModelUrl(a, ms, model, &diag));
    try std.testing.expectError(error.ModelNotAvailableOnSite, resolveModelUrl(a, mirror, cat.models[1], &diag));
}

test "按文件过滤本机模型" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cat = try parseTestCatalog(a);
    const gpu = hardware.Gpu{
        .vendor = .nvidia,
        .vendor_name = "nvidia",
        .vram_total_bytes = 12 * gib,
        .driver_version = "555.1",
        .cuda_version = "12.4",
        .compute_capability = "8.6",
    };
    const fp = makeFingerprint(.x86_64, 8, 32 * gib, &.{gpu});
    var diag: Text = "";
    const choice = try selectBuild(cat, &fp, &diag);
    const candidates = try evaluateModels(a, cat, &fp, choice, .{ .model_filter = "qwen3-1b.gguf" }, &diag);
    try std.testing.expectEqual(@as(usize, 1), candidates.len);
    try std.testing.expectEqualStrings("qwen3-1b", candidates[0].model.id);
    try std.testing.expectError(error.ModelNotFound, evaluateModels(a, cat, &fp, choice, .{ .model_filter = "missing" }, &diag));
}

test "GPU 偏好与辅助函数" {
    const discrete = hardware.Gpu{ .vendor = .nvidia, .vram_total_bytes = 8 * gib };
    const integrated = hardware.Gpu{ .vendor = .intel, .integrated = true };
    try std.testing.expect(gpuPreference(discrete) > gpuPreference(integrated));
    try std.testing.expect(satAdd(std.math.maxInt(u64), 1) == std.math.maxInt(u64));
    try std.testing.expect(satSub(1, 2) == 0);
}
