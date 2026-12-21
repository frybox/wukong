// 本机软硬件探测。Linux 读取 /proc 与 /sys，macOS 通过 sysctl、vm_stat、
// system_profiler 和 df 获取信息，Windows 通过 Win32 API、注册表与 PowerShell 获取信息。
const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const Text = []const u8;

pub const Os = enum {
    linux,
    windows,
    macos,
    unknown,

    pub fn name(self: Os) Text {
        return switch (self) {
            .linux => "linux",
            .windows => "windows",
            .macos => "macos",
            .unknown => "unknown",
        };
    }
};

pub const Arch = enum {
    x86_64,
    arm64,
    riscv64,
    unknown,

    pub fn name(self: Arch) Text {
        return switch (self) {
            .x86_64 => "x86_64",
            .arm64 => "arm64",
            .riscv64 => "riscv64",
            .unknown => "unknown",
        };
    }
};

pub const GpuVendor = enum {
    nvidia,
    amd,
    intel,
    apple,
    other,
    unknown,

    pub fn name(self: GpuVendor) Text {
        return switch (self) {
            .nvidia => "nvidia",
            .amd => "amd",
            .intel => "intel",
            .apple => "apple",
            .other => "other",
            .unknown => "unknown",
        };
    }
};

pub const Gpu = struct {
    vendor: GpuVendor = .unknown,
    vendor_name: Text = "",
    model: Text = "",
    pci_vendor_id: ?u16 = null,
    pci_device_id: ?u16 = null,
    integrated: bool = false,
    unified_memory: bool = false,
    vram_total_bytes: u64 = 0,
    vram_free_bytes: u64 = 0,
    recommended_working_set_bytes: u64 = 0,
    driver_version: Text = "",
    cuda_version: Text = "",
    rocm_version: Text = "",
    oneapi_version: Text = "",
    runtime_version: Text = "",
    metal_family: Text = "",
    compute_capability: Text = "",
    gfx_arch: Text = "",
    supported_backends: []const Text = &.{},
};

pub const Cpu = struct {
    arch: Arch = .unknown,
    vendor: Text = "",
    model: Text = "",
    physical_cores: u32 = 0,
    logical_cores: u32 = 0,
    features: []const Text = &.{},
    total_mem_bytes: u64 = 0,
    available_mem_bytes: u64 = 0,
};

pub const Storage = struct {
    path: Text = "",
    total_bytes: u64 = 0,
    free_bytes: u64 = 0,
};

pub const Fingerprint = struct {
    os: Os = .unknown,
    os_version: Text = "",
    arch: Arch = .unknown,
    cpu: Cpu = .{},
    gpus: []const Gpu = &.{},
    storages: []const Storage = &.{},
};

pub fn archFromBuiltin() Arch {
    return switch (builtin.cpu.arch) {
        .x86_64 => .x86_64,
        .aarch64, .arm, .armeb, .thumb, .thumbeb => .arm64,
        .riscv64 => .riscv64,
        else => .unknown,
    };
}

pub fn osFromBuiltin() Os {
    return switch (builtin.os.tag) {
        .linux => .linux,
        .windows => .windows,
        .macos => .macos,
        else => .unknown,
    };
}

fn readSmallFile(io: Io, a: Allocator, path: Text, limit: usize) ?[]u8 {
    var file = std.Io.Dir.openFileAbsolute(io, path, .{}) catch return null;
    defer file.close(io);
    // /proc 与 /sys 的伪文件 stat 大小通常为 0，必须用流式读取而不是按文件长度的定位读取。
    var buffer: [4096]u8 = undefined;
    var reader = file.readerStreaming(io, &buffer);
    return reader.interface.allocRemaining(a, .limited(limit)) catch null;
}

fn trimLine(raw: []const u8) []const u8 {
    return std.mem.trim(u8, raw, " \t\r\n");
}

fn parseU64Trimmed(raw: []const u8) ?u64 {
    const text = trimLine(raw);
    if (text.len == 0) return null;
    return std.fmt.parseInt(u64, text, 10) catch null;
}

fn parseHexU16(raw: []const u8) ?u16 {
    var text = trimLine(raw);
    if (std.mem.startsWith(u8, text, "0x") or std.mem.startsWith(u8, text, "0X")) text = text[2..];
    if (text.len == 0) return null;
    return std.fmt.parseInt(u16, text, 16) catch null;
}

fn readLineValue(text: []const u8, key: Text) ?[]const u8 {
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0) continue;
        if (std.mem.startsWith(u8, line, key)) {
            const rest = line[key.len..];
            if (rest.len == 0 or (rest[0] != ':' and rest[0] != '=' and rest[0] != ' ' and rest[0] != '\t')) continue;
            const value = std.mem.trim(u8, rest[1..], " \t\r");
            if (value.len > 0) return value;
        }
    }
    return null;
}

fn addFeature(list: *std.ArrayList(Text), a: Allocator, raw: Text) !void {
    const token = try a.dupe(u8, trimLine(raw));
    if (token.len == 0) return;
    for (list.items) |item| if (std.mem.eql(u8, item, token)) return;
    try list.append(a, token);
}

fn addFeatureLower(list: *std.ArrayList(Text), a: Allocator, raw: Text) !void {
    const token = trimLine(raw);
    if (token.len == 0) return;
    const lower = try a.alloc(u8, token.len);
    for (token, 0..) |ch, index| lower[index] = std.ascii.toLower(ch);
    try addFeature(list, a, lower);
}

fn runCommand(io: Io, a: Allocator, argv: []const []const u8, timeout_ms: u64) ?[]u8 {
    const result = std.process.run(a, io, .{
        .exe = .search,
        .argv = argv,
        .stdout_limit = .limited(1 << 20),
        .stderr_limit = .limited(64 << 10),
        .timeout = .{ .duration = .{ .clock = .awake, .raw = .fromNanoseconds(timeout_ms * std.time.ns_per_ms) } },
    }) catch return null;
    defer a.free(result.stderr);
    switch (result.term) {
        .exited => |code| if (code != 0) {
            a.free(result.stdout);
            return null;
        },
        else => {
            a.free(result.stdout);
            return null;
        },
    }
    return result.stdout;
}

fn runCommandTrimmed(io: Io, a: Allocator, argv: []const []const u8, timeout_ms: u64) ?Text {
    const out = runCommand(io, a, argv, timeout_ms) orelse return null;
    const trimmed = trimLine(out);
    if (trimmed.len == 0) return null;
    return a.dupe(u8, trimmed) catch null;
}

fn sysctlValue(io: Io, a: Allocator, key: Text) ?Text {
    return runCommandTrimmed(io, a, &.{ "sysctl", "-n", key }, 2000);
}

fn containsIgnoreCase(haystack: Text, needle: Text) bool {
    if (needle.len == 0) return true;
    if (needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

fn countLeadingSpaces(line: []const u8) usize {
    var n: usize = 0;
    while (n < line.len and line[n] == ' ') : (n += 1) {}
    return n;
}

fn parseLeadingU64(raw: []const u8) ?u64 {
    const text = trimLine(raw);
    var i: usize = 0;
    while (i < text.len and std.ascii.isDigit(text[i])) : (i += 1) {}
    if (i == 0) return null;
    return std.fmt.parseInt(u64, text[0..i], 10) catch null;
}

fn parseU64Loose(raw: []const u8) ?u64 {
    const text = trimLine(raw);
    if (text.len == 0) return null;
    if (std.fmt.parseInt(u64, text, 10)) |value| return value else |_| {}
    const value = std.fmt.parseFloat(f64, text) catch return null;
    if (value < 0 or value >= 18446744073709551615.0) return null;
    return @intFromFloat(value);
}

fn parseSizeText(raw: []const u8) ?u64 {
    const text = trimLine(raw);
    if (text.len == 0) return null;
    // 优先使用括号里的精确字节数，例如 "8.00 GB (8589934592 bytes)"。
    if (std.mem.indexOf(u8, text, "bytes)")) |end| {
        if (std.mem.lastIndexOfScalar(u8, text[0..end], '(')) |start| {
            const inside = trimLine(text[start + 1 .. end]);
            if (std.fmt.parseInt(u64, inside, 10)) |value| return value else |_| {}
        }
    }
    var i: usize = 0;
    while (i < text.len and !(std.ascii.isDigit(text[i]) or text[i] == '.')) : (i += 1) {}
    const number_start = i;
    while (i < text.len and (std.ascii.isDigit(text[i]) or text[i] == '.')) : (i += 1) {}
    if (number_start == i) return null;
    const value = std.fmt.parseFloat(f64, text[number_start..i]) catch return null;
    if (value < 0) return null;
    const unit = std.mem.trimStart(u8, text[i..], " \t");
    var multiplier: f64 = 1;
    if (unit.len > 0) {
        multiplier = switch (std.ascii.toLower(unit[0])) {
            'k' => 1024,
            'm' => 1024 * 1024,
            'g' => 1024 * 1024 * 1024,
            't' => 1024 * 1024 * 1024 * 1024,
            else => 1,
        };
    }
    const bytes = value * multiplier;
    if (bytes < 0 or bytes >= 18446744073709551615.0) return null;
    return @intFromFloat(bytes);
}

fn parseFirstHex16(text: Text) ?u16 {
    var i: usize = 0;
    while (i + 2 <= text.len) : (i += 1) {
        if (text[i] != '0' or (text[i + 1] != 'x' and text[i + 1] != 'X')) continue;
        var j = i + 2;
        const max_end = @min(text.len, j + 4);
        while (j < max_end and std.ascii.isHex(text[j])) : (j += 1) {}
        if (j > i + 2) return std.fmt.parseInt(u16, text[i + 2 .. j], 16) catch null;
    }
    return null;
}

fn pciVendorIdFromText(text: Text) ?u16 {
    var i: usize = 0;
    while (i + 8 <= text.len) : (i += 1) {
        if (!std.ascii.eqlIgnoreCase(text[i .. i + 4], "VEN_")) continue;
        var j = i + 4;
        while (j < i + 8 and std.ascii.isHex(text[j])) : (j += 1) {}
        if (j == i + 8) return std.fmt.parseInt(u16, text[i + 4 .. j], 16) catch null;
    }
    return null;
}

fn vendorFromText(text: Text) GpuVendor {
    if (containsIgnoreCase(text, "nvidia") or containsIgnoreCase(text, "geforce") or
        containsIgnoreCase(text, "quadro") or containsIgnoreCase(text, "tesla") or
        containsIgnoreCase(text, "rtx") or containsIgnoreCase(text, "gtx")) return .nvidia;
    if (containsIgnoreCase(text, "amd") or containsIgnoreCase(text, "radeon") or
        containsIgnoreCase(text, "advanced micro devices")) return .amd;
    if (containsIgnoreCase(text, "intel") or containsIgnoreCase(text, "iris") or
        containsIgnoreCase(text, "uhd graphics") or containsIgnoreCase(text, "arc")) return .intel;
    if (containsIgnoreCase(text, "apple")) return .apple;
    return .unknown;
}

fn vendorFromPnpId(pnp: Text, name: Text) GpuVendor {
    if (pciVendorIdFromText(pnp)) |id| {
        const vendor = gpuVendorFromPci(id);
        if (vendor != .other) return vendor;
    }
    const from_name = vendorFromText(name);
    if (from_name != .unknown) return from_name;
    return vendorFromText(pnp);
}

fn defaultBackends(vendor: GpuVendor) []const Text {
    return switch (vendor) {
        .nvidia => &.{ "cuda", "vulkan" },
        .amd => &.{ "rocm", "vulkan" },
        .intel => &.{ "oneapi", "vulkan" },
        .apple => &.{"metal"},
        else => &.{},
    };
}

fn parseCpuInfo(a: Allocator, text: []const u8, cpu: *Cpu, isa_out: ?*std.ArrayList(Text)) !void {
    var processors: u32 = 0;
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0) continue;
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const key = std.mem.trim(u8, line[0..colon], " \t");
        const value = std.mem.trim(u8, line[colon + 1 ..], " \t");
        if (std.mem.eql(u8, key, "processor")) {
            processors += 1;
        } else if (std.mem.eql(u8, key, "model name") or std.mem.eql(u8, key, "Hardware") or std.mem.eql(u8, key, "uarch")) {
            if (cpu.model.len == 0) cpu.model = try a.dupe(u8, value);
        } else if (std.mem.eql(u8, key, "vendor_id") or std.mem.eql(u8, key, "CPU implementer")) {
            if (cpu.vendor.len == 0) cpu.vendor = try a.dupe(u8, value);
        } else if (std.mem.eql(u8, key, "flags") or std.mem.eql(u8, key, "Features")) {
            var tokens = std.mem.tokenizeAny(u8, value, " \t");
            while (tokens.next()) |token| {
                try addFeature(isa_out.?, a, token);
                if (std.ascii.eqlIgnoreCase(token, "asimd")) try addFeature(isa_out.?, a, "neon");
                if (std.ascii.eqlIgnoreCase(token, "sse2")) try addFeature(isa_out.?, a, "sse2");
            }
        } else if (std.mem.eql(u8, key, "isa")) {
            try addFeature(isa_out.?, a, value);
            if (std.mem.indexOfScalar(u8, value, 'v') != null) try addFeature(isa_out.?, a, "rvv");
        }
    }
    const cores: u32 = if (processors == 0) 1 else processors;
    cpu.logical_cores = cores;
    if (cpu.physical_cores == 0) cpu.physical_cores = cores;
}

fn parseMemInfo(text: []const u8, cpu: *Cpu) void {
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const key = line[0..colon];
        const value_text = std.mem.trim(u8, line[colon + 1 ..], " \t");
        const number_end = std.mem.indexOfAny(u8, value_text, " \t") orelse value_text.len;
        const value = std.fmt.parseInt(u64, value_text[0..number_end], 10) catch continue;
        if (std.mem.eql(u8, key, "MemTotal")) cpu.total_mem_bytes = value * 1024;
        if (std.mem.eql(u8, key, "MemAvailable")) cpu.available_mem_bytes = value * 1024;
    }
    if (cpu.available_mem_bytes == 0) cpu.available_mem_bytes = cpu.total_mem_bytes;
}

const Statfs = extern struct {
    f_type: i64,
    f_bsize: i64,
    f_blocks: u64,
    f_bfree: u64,
    f_bavail: u64,
    f_files: u64,
    f_ffree: u64,
    f_fsid: [2]i32,
    f_namelen: i64,
    f_frsize: i64,
    f_flags: i64,
    f_spare: [4]i64,
};

extern "c" fn statfs(path: [*:0]const u8, buf: *Statfs) c_int;

// Win32 结构体与函数声明；这些声明只在 Windows 目标的分析分支中被引用。
const WinBool = c_int;
const WinLpcwstr = [*:0]const u16;
const WinHkey = *opaque {};
const WIN_HKEY_LOCAL_MACHINE: WinHkey = @ptrFromInt(0x80000002);

const WinMemoryStatusEx = extern struct {
    dwLength: u32,
    dwMemoryLoad: u32,
    ullTotalPhys: u64,
    ullAvailPhys: u64,
    ullTotalPageFile: u64,
    ullAvailPageFile: u64,
    ullTotalVirtual: u64,
    ullAvailVirtual: u64,
    ullAvailExtendedVirtual: u64,
};

const WinSystemInfo = extern struct {
    wProcessorArchitecture: u16,
    wReserved: u16,
    dwPageSize: u32,
    lpMinimumApplicationAddress: ?*anyopaque,
    lpMaximumApplicationAddress: ?*anyopaque,
    dwActiveProcessorMask: usize,
    dwNumberOfProcessors: u32,
    dwProcessorType: u32,
    dwAllocationGranularity: u32,
    wProcessorLevel: u16,
    wProcessorRevision: u16,
};

const WinOsVersionInfoW = extern struct {
    dwOSVersionInfoSize: u32,
    dwMajorVersion: u32,
    dwMinorVersion: u32,
    dwBuildNumber: u32,
    dwPlatformId: u32,
    szCSDVersion: [128]u16,
};

extern "kernel32" fn GlobalMemoryStatusEx(lpBuffer: *WinMemoryStatusEx) callconv(.winapi) WinBool;
extern "kernel32" fn GetNativeSystemInfo(lpSystemInfo: *WinSystemInfo) callconv(.winapi) void;
extern "kernel32" fn GetLogicalProcessorInformationEx(
    relationship_type: u32,
    buffer: ?*anyopaque,
    returned_length: *u32,
) callconv(.winapi) WinBool;
extern "kernel32" fn GetDiskFreeSpaceExW(
    lpDirectoryName: WinLpcwstr,
    lpFreeBytesAvailableToCaller: *u64,
    lpTotalNumberOfBytes: *u64,
    lpTotalNumberOfFreeBytes: *u64,
) callconv(.winapi) WinBool;
extern "advapi32" fn RegGetValueW(
    hkey: WinHkey,
    lpSubKey: ?WinLpcwstr,
    lpValue: ?WinLpcwstr,
    dwFlags: u32,
    pdwType: ?*u32,
    pvData: ?*anyopaque,
    pcbData: ?*u32,
) callconv(.winapi) i32;
extern "ntdll" fn RtlGetVersion(lpVersionInformation: *WinOsVersionInfoW) callconv(.winapi) u32;

fn probeLinuxStorage(io: Io, a: Allocator, path: Text) ?Storage {
    _ = io;
    const z = std.fmt.allocPrintSentinel(a, "{s}", .{path}, 0) catch return null;
    var st: Statfs = undefined;
    if (statfs(z.ptr, &st) != 0) return null;
    const block_size: u64 = if (st.f_frsize > 0) @intCast(st.f_frsize) else if (st.f_bsize > 0) @intCast(st.f_bsize) else 4096;
    return .{
        .path = a.dupe(u8, path) catch "",
        .total_bytes = st.f_blocks *| block_size,
        .free_bytes = st.f_bavail *| block_size,
    };
}

fn parseDfPk(a: Allocator, path: Text, text: []const u8) ?Storage {
    var lines = std.mem.splitScalar(u8, text, '\n');
    var last: ?[]const u8 = null;
    while (lines.next()) |raw| {
        const line = trimLine(raw);
        if (line.len == 0) continue;
        if (std.mem.startsWith(u8, line, "Filesystem")) continue;
        last = line;
    }
    const line = last orelse return null;
    var tokens = std.mem.tokenizeAny(u8, line, " \t");
    _ = tokens.next() orelse return null;
    const total_blocks = parseU64Trimmed(tokens.next() orelse return null) orelse return null;
    _ = tokens.next() orelse return null;
    const avail_blocks = parseU64Trimmed(tokens.next() orelse return null) orelse return null;
    return .{
        .path = a.dupe(u8, path) catch "",
        .total_bytes = total_blocks *| 1024,
        .free_bytes = avail_blocks *| 1024,
    };
}

fn probeMacosStorage(io: Io, a: Allocator, path: Text) ?Storage {
    const out = runCommand(io, a, &.{ "df", "-Pk", path }, 3000) orelse return null;
    return parseDfPk(a, path, out);
}

fn probeWindowsStorage(io: Io, a: Allocator, path: Text) ?Storage {
    const resolved = std.Io.Dir.cwd().realPathFileAlloc(io, path, a) catch
        (a.dupeSentinel(u8, path, 0) catch return null);
    const wide = std.unicode.utf8ToUtf16LeAllocZ(a, resolved) catch return null;
    var free_to_caller: u64 = 0;
    var total: u64 = 0;
    var total_free: u64 = 0;
    if (GetDiskFreeSpaceExW(wide.ptr, &free_to_caller, &total, &total_free) == 0) return null;
    return .{
        .path = a.dupe(u8, path) catch "",
        .total_bytes = total,
        .free_bytes = free_to_caller,
    };
}

fn probeStorageRaw(io: Io, a: Allocator, path: Text) ?Storage {
    return switch (builtin.os.tag) {
        .linux => probeLinuxStorage(io, a, path),
        .macos => probeMacosStorage(io, a, path),
        .windows => probeWindowsStorage(io, a, path),
        else => null,
    };
}

pub fn probeStorage(io: Io, a: Allocator, path: Text) ?Storage {
    return probeStorageRaw(io, a, path);
}

fn linuxOsVersion(a: Allocator) Text {
    const uts = std.posix.uname();
    const release = std.mem.sliceTo(&uts.release, 0);
    return a.dupe(u8, release) catch "";
}

fn probeLinuxCpu(io: Io, a: Allocator, cpu: *Cpu) !void {
    var features: std.ArrayList(Text) = .empty;
    if (readSmallFile(io, a, "/proc/cpuinfo", 2 << 20)) |info| {
        try parseCpuInfo(a, info, cpu, &features);
    }
    if (readSmallFile(io, a, "/proc/meminfo", 1 << 20)) |mem| {
        parseMemInfo(mem, cpu);
    }
    cpu.features = features.items;
}

fn gpuVendorFromPci(pci_vendor: ?u16) GpuVendor {
    return switch (pci_vendor orelse 0) {
        0x10de => .nvidia,
        0x1002, 0x1022 => .amd,
        0x8086 => .intel,
        0x106b => .apple,
        else => .other,
    };
}

fn parseDriverVersion(io: Io, a: Allocator, driver: Text) Text {
    if (driver.len == 0) return "";
    const module_path = std.fmt.allocPrint(a, "/sys/module/{s}/version", .{driver}) catch return "";
    if (readSmallFile(io, a, module_path, 4096)) |raw| return a.dupe(u8, trimLine(raw)) catch "";
    if (std.mem.eql(u8, driver, "nvidia")) {
        if (readSmallFile(io, a, "/proc/driver/nvidia/version", 4096)) |raw| {
            var tokens = std.mem.tokenizeAny(u8, raw, " \t\r\n");
            while (tokens.next()) |token| {
                if (std.mem.indexOfScalar(u8, token, '.') != null and token[0] >= '0' and token[0] <= '9') {
                    return a.dupe(u8, token) catch "";
                }
            }
        }
    }
    return "";
}

fn isCardName(name: Text) bool {
    if (!std.mem.startsWith(u8, name, "card")) return false;
    if (name.len == 4) return false;
    for (name[4..]) |ch| if (!std.ascii.isDigit(ch)) return false;
    return true;
}

fn probeLinuxGpus(io: Io, a: Allocator, cpu: *Cpu) ![]const Gpu {
    var gpus: std.ArrayList(Gpu) = .empty;
    const drm = std.Io.Dir.openDirAbsolute(io, "/sys/class/drm", .{ .iterate = true }) catch return gpus.items;
    defer drm.close(io);
    var it = drm.iterate();
    while (it.next(io) catch null) |entry| {
        if (!isCardName(entry.name)) continue;
        const base = std.fmt.allocPrint(a, "/sys/class/drm/{s}/device", .{entry.name}) catch continue;
        const vendor_path = std.fmt.allocPrint(a, "{s}/vendor", .{base}) catch continue;
        const device_path = std.fmt.allocPrint(a, "{s}/device", .{base}) catch continue;
        const vendor_id = if (readSmallFile(io, a, vendor_path, 64)) |raw| parseHexU16(raw) else null;
        const device_id = if (readSmallFile(io, a, device_path, 64)) |raw| parseHexU16(raw) else null;
        const vendor = gpuVendorFromPci(vendor_id);
        var driver: Text = "";
        if (readSmallFile(io, a, std.fmt.allocPrint(a, "{s}/uevent", .{base}) catch "", 4096)) |uevent| {
            if (readLineValue(uevent, "DRIVER")) |value| driver = try a.dupe(u8, value);
        }
        var vram_total: u64 = 0;
        var vram_free: u64 = 0;
        if (readSmallFile(io, a, std.fmt.allocPrint(a, "{s}/mem_info_vram_total", .{base}) catch "", 64)) |raw| {
            vram_total = parseU64Trimmed(raw) orelse 0;
        }
        if (readSmallFile(io, a, std.fmt.allocPrint(a, "{s}/mem_info_vram_used", .{base}) catch "", 64)) |raw| {
            const used = parseU64Trimmed(raw) orelse 0;
            vram_free = if (vram_total > used) vram_total - used else 0;
        }
        const integrated = vendor == .intel and vram_total == 0;
        if (integrated) {
            vram_total = 0;
            vram_free = 0;
        }
        const model = switch (vendor) {
            .nvidia => if (device_id) |id| try std.fmt.allocPrint(a, "NVIDIA device 0x{x:0>4}", .{id}) else "NVIDIA GPU",
            .amd => if (device_id) |id| try std.fmt.allocPrint(a, "AMD device 0x{x:0>4}", .{id}) else "AMD GPU",
            .intel => if (device_id) |id| try std.fmt.allocPrint(a, "Intel device 0x{x:0>4}", .{id}) else "Intel GPU",
            else => if (device_id) |id| try std.fmt.allocPrint(a, "GPU device 0x{x:0>4}", .{id}) else "GPU",
        };
        const driver_version = parseDriverVersion(io, a, driver);
        var supported: std.ArrayList(Text) = .empty;
        switch (vendor) {
            .nvidia => {
                try supported.append(a, "cuda");
                try supported.append(a, "vulkan");
            },
            .amd => {
                try supported.append(a, "rocm");
                try supported.append(a, "vulkan");
            },
            .intel => {
                try supported.append(a, "oneapi");
                try supported.append(a, "vulkan");
            },
            .apple => try supported.append(a, "metal"),
            else => {},
        }
        try gpus.append(a, .{
            .vendor = vendor,
            .vendor_name = vendor.name(),
            .model = model,
            .pci_vendor_id = vendor_id,
            .pci_device_id = device_id,
            .integrated = integrated,
            .unified_memory = integrated,
            .vram_total_bytes = vram_total,
            .vram_free_bytes = vram_free,
            .driver_version = driver_version,
            .supported_backends = supported.items,
        });
    }
    _ = cpu;
    return gpus.items;
}

fn parseMibFloat(text: []const u8) ?u64 {
    const trimmed = trimLine(text);
    if (trimmed.len == 0) return null;
    const value = std.fmt.parseFloat(f64, trimmed) catch return null;
    if (value < 0) return null;
    return @intFromFloat(value * 1048576.0);
}

fn probeNvidiaSmi(io: Io, a: Allocator) []const Gpu {
    const result = std.process.run(a, io, .{
        .exe = .search,
        .argv = &.{
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free,driver_version,compute_cap",
            "--format=csv,noheader,nounits",
        },
        .stdout_limit = .limited(256 << 10),
        .timeout = .{ .duration = .{ .clock = .awake, .raw = .fromNanoseconds(2 * std.time.ns_per_s) } },
    }) catch return &.{};
    defer a.free(result.stderr);
    defer a.free(result.stdout);
    switch (result.term) {
        .exited => |code| if (code != 0) return &.{},
        else => return &.{},
    }
    var gpus: std.ArrayList(Gpu) = .empty;
    var lines = std.mem.splitScalar(u8, result.stdout, '\n');
    while (lines.next()) |raw| {
        const line = trimLine(raw);
        if (line.len == 0) continue;
        var fields = std.mem.splitScalar(u8, line, ',');
        const name = trimLine(fields.next() orelse continue);
        const total = parseMibFloat(fields.next() orelse "") orelse 0;
        const free = parseMibFloat(fields.next() orelse "") orelse 0;
        const driver = trimLine(fields.next() orelse "");
        const cc = trimLine(fields.next() orelse "");
        gpus.append(a, .{
            .vendor = .nvidia,
            .vendor_name = "nvidia",
            .model = a.dupe(u8, name) catch "NVIDIA GPU",
            .vram_total_bytes = total,
            .vram_free_bytes = free,
            .driver_version = a.dupe(u8, driver) catch "",
            .compute_capability = a.dupe(u8, cc) catch "",
            .supported_backends = &.{ "cuda", "vulkan" },
        }) catch continue;
    }
    return gpus.items;
}

fn parseVmStatAvailable(text: []const u8) ?u64 {
    var page_size: u64 = 4096;
    var pages: u64 = 0;
    var found = false;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw| {
        const line = trimLine(raw);
        if (line.len == 0) continue;
        if (std.mem.indexOf(u8, line, "page size of ")) |pos| {
            if (parseLeadingU64(line[pos + "page size of ".len ..])) |value| {
                if (value > 0) page_size = value;
            }
        }
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const key = trimLine(line[0..colon]);
        if (!std.mem.eql(u8, key, "Pages free") and
            !std.mem.eql(u8, key, "Pages inactive") and
            !std.mem.eql(u8, key, "Pages speculative")) continue;
        if (parseLeadingU64(line[colon + 1 ..])) |value| {
            pages +|= value;
            found = true;
        }
    }
    if (!found) return null;
    return pages *| page_size;
}

fn parseMetalFamily(a: Allocator, raw: []const u8) !Text {
    const text = trimLine(raw);
    if (text.len == 0) return "";
    var i: usize = 0;
    while (i < text.len and !std.ascii.isDigit(text[i])) : (i += 1) {}
    if (i == text.len) return "";
    const start = i;
    while (i < text.len and (std.ascii.isDigit(text[i]) or text[i] == '.')) : (i += 1) {}
    return a.dupe(u8, text[start..i]);
}

const MacGpuBlock = struct {
    name: Text = "",
    model: Text = "",
    vendor_text: Text = "",
    vram_text: Text = "",
    bus: Text = "",
    metal_text: Text = "",
    device_id: ?u16 = null,
};

fn appendMacosGpu(a: Allocator, list: *std.ArrayList(Gpu), block: *const MacGpuBlock, total_mem: u64, available_mem: u64) !void {
    const name = trimLine(block.name);
    const model_raw = if (block.model.len > 0) trimLine(block.model) else name;
    if (model_raw.len == 0 and block.vendor_text.len == 0 and block.vram_text.len == 0 and block.metal_text.len == 0) return;
    const model = if (model_raw.len > 0) try a.dupe(u8, model_raw) else "GPU";

    var vendor = vendorFromText(model);
    if (vendor == .unknown) vendor = vendorFromText(block.vendor_text);
    const pci_vendor_id = parseFirstHex16(block.vendor_text);
    if (vendor == .unknown) {
        if (pci_vendor_id) |id| vendor = gpuVendorFromPci(id);
    }
    if (vendor == .unknown) vendor = .other;

    const integrated = vendor == .apple or
        containsIgnoreCase(block.bus, "built-in") or
        containsIgnoreCase(model, "intel");
    const unified = integrated;

    var vram_total = parseSizeText(block.vram_text) orelse 0;
    var vram_free: u64 = 0;
    if (unified) {
        if (vendor == .apple or vram_total == 0) vram_total = total_mem;
        vram_free = available_mem;
    }

    const metal_family = try parseMetalFamily(a, block.metal_text);
    try list.append(a, .{
        .vendor = vendor,
        .vendor_name = vendor.name(),
        .model = model,
        .pci_vendor_id = pci_vendor_id,
        .pci_device_id = block.device_id,
        .integrated = integrated,
        .unified_memory = unified,
        .vram_total_bytes = vram_total,
        .vram_free_bytes = vram_free,
        .runtime_version = metal_family,
        .metal_family = metal_family,
        .supported_backends = defaultBackends(vendor),
    });
}

fn parseSystemProfilerGpus(a: Allocator, text: []const u8, total_mem: u64, available_mem: u64) ![]Gpu {
    var gpus: std.ArrayList(Gpu) = .empty;
    var block = MacGpuBlock{};
    var in_block = false;

    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trimEnd(u8, raw, "\r");
        if (trimLine(line).len == 0) continue;
        const indent = countLeadingSpaces(line);
        const trimmed = trimLine(line);
        if (indent == 4 and std.mem.endsWith(u8, trimmed, ":")) {
            if (in_block) try appendMacosGpu(a, &gpus, &block, total_mem, available_mem);
            block = .{ .name = trimmed[0 .. trimmed.len - 1] };
            in_block = true;
            continue;
        }
        if (!in_block or indent != 6) continue;
        const colon = std.mem.indexOfScalar(u8, trimmed, ':') orelse continue;
        const key = trimLine(trimmed[0..colon]);
        const value = trimLine(trimmed[colon + 1 ..]);
        if (std.mem.eql(u8, key, "Chipset Model")) {
            block.model = value;
        } else if (std.mem.eql(u8, key, "Vendor")) {
            block.vendor_text = value;
        } else if (std.mem.startsWith(u8, key, "VRAM")) {
            block.vram_text = value;
        } else if (std.mem.eql(u8, key, "Bus")) {
            block.bus = value;
        } else if (std.mem.eql(u8, key, "Metal Support")) {
            block.metal_text = value;
        } else if (std.mem.eql(u8, key, "Device ID")) {
            block.device_id = parseHexU16(value);
        }
    }
    if (in_block) try appendMacosGpu(a, &gpus, &block, total_mem, available_mem);
    return gpus.items;
}

fn macosOsVersion(io: Io, a: Allocator) Text {
    if (runCommandTrimmed(io, a, &.{ "sw_vers", "-productVersion" }, 3000)) |value| return value;
    if (sysctlValue(io, a, "kern.osproductversion")) |value| return value;
    const uts = std.posix.uname();
    const release = std.mem.sliceTo(&uts.release, 0);
    return a.dupe(u8, release) catch "";
}

fn probeMacosCpu(io: Io, a: Allocator, cpu: *Cpu) !void {
    cpu.model = sysctlValue(io, a, "machdep.cpu.brand_string") orelse
        sysctlValue(io, a, "hw.model") orelse "";
    cpu.vendor = sysctlValue(io, a, "machdep.cpu.vendor") orelse
        (if (cpu.arch == .arm64) "Apple" else "");
    if (sysctlValue(io, a, "hw.logicalcpu")) |value| {
        if (parseU64Loose(value)) |n| cpu.logical_cores = @intCast(@min(n, @as(u64, std.math.maxInt(u32))));
    }
    if (sysctlValue(io, a, "hw.physicalcpu")) |value| {
        if (parseU64Loose(value)) |n| cpu.physical_cores = @intCast(@min(n, @as(u64, std.math.maxInt(u32))));
    }
    if (cpu.logical_cores == 0) cpu.logical_cores = cpu.physical_cores;
    if (cpu.physical_cores == 0) cpu.physical_cores = cpu.logical_cores;
    if (sysctlValue(io, a, "hw.memsize")) |value| {
        cpu.total_mem_bytes = parseU64Loose(value) orelse 0;
    }
    if (runCommand(io, a, &.{"vm_stat"}, 3000)) |out| {
        if (parseVmStatAvailable(out)) |available| cpu.available_mem_bytes = available;
    }
    if (cpu.available_mem_bytes == 0) cpu.available_mem_bytes = cpu.total_mem_bytes;

    var features: std.ArrayList(Text) = .empty;
    if (cpu.arch == .arm64) {
        try addFeature(&features, a, "neon");
        try addFeature(&features, a, "asimd");
        const optional = [_]struct { key: Text, name: Text }{
            .{ .key = "hw.optional.arm.FEAT_DotProd", .name = "dotprod" },
            .{ .key = "hw.optional.arm.FEAT_I8MM", .name = "i8mm" },
        };
        for (optional) |item| {
            if (sysctlValue(io, a, item.key)) |value| {
                if (std.mem.eql(u8, trimLine(value), "1")) try addFeature(&features, a, item.name);
            }
        }
    } else if (cpu.arch == .x86_64) {
        for ([_]Text{ "machdep.cpu.features", "machdep.cpu.leaf7_features" }) |key| {
            if (sysctlValue(io, a, key)) |value| {
                var tokens = std.mem.tokenizeAny(u8, value, " \t");
                while (tokens.next()) |token| {
                    try addFeatureLower(&features, a, token);
                    if (std.ascii.eqlIgnoreCase(token, "avx512f")) try addFeature(&features, a, "avx512");
                }
            }
        }
    }
    cpu.features = features.items;
}

fn probeMacos(io: Io, a: Allocator, fp: *Fingerprint) !void {
    fp.os_version = macosOsVersion(io, a);
    fp.cpu.arch = fp.arch;
    try probeMacosCpu(io, a, &fp.cpu);

    var gpus: std.ArrayList(Gpu) = .empty;
    if (runCommand(io, a, &.{ "system_profiler", "SPDisplaysDataType" }, 10_000)) |out| {
        const parsed = try parseSystemProfilerGpus(a, out, fp.cpu.total_mem_bytes, fp.cpu.available_mem_bytes);
        try gpus.appendSlice(a, parsed);
    }
    if (gpus.items.len == 0 and fp.arch == .arm64) {
        try gpus.append(a, .{
            .vendor = .apple,
            .vendor_name = "apple",
            .model = "Apple GPU",
            .integrated = true,
            .unified_memory = true,
            .vram_total_bytes = fp.cpu.total_mem_bytes,
            .vram_free_bytes = fp.cpu.available_mem_bytes,
            .supported_backends = &.{"metal"},
        });
    }
    fp.gpus = gpus.items;

    var storages: std.ArrayList(Storage) = .empty;
    if (probeMacosStorage(io, a, ".")) |storage| try storages.append(a, storage);
    fp.storages = storages.items;
}

fn archFromWindowsProcessor(arch: u16) Arch {
    return switch (arch) {
        9 => .x86_64, // PROCESSOR_ARCHITECTURE_AMD64
        12 => .arm64, // PROCESSOR_ARCHITECTURE_ARM64
        else => .unknown,
    };
}

fn windowsPhysicalCores(a: Allocator) u32 {
    const buf = a.alloc(u8, 64 << 10) catch return 0;
    var length: u32 = @intCast(buf.len);
    if (GetLogicalProcessorInformationEx(0, @ptrCast(buf.ptr), &length) == 0) return 0;
    var offset: usize = 0;
    var cores: u32 = 0;
    const used: usize = @min(buf.len, @as(usize, length));
    while (offset + 8 <= used) {
        const relationship = std.mem.readInt(u32, buf[offset..][0..4], .little);
        const entry_size = std.mem.readInt(u32, buf[offset + 4 ..][0..4], .little);
        if (entry_size < 8) break;
        if (relationship == 0) cores += 1;
        offset += entry_size;
    }
    return cores;
}

fn readWindowsRegistryString(a: Allocator, comptime subkey_utf8: []const u8, comptime value_utf8: []const u8) Text {
    const subkey = std.unicode.utf8ToUtf16LeStringLiteral(subkey_utf8);
    const value = std.unicode.utf8ToUtf16LeStringLiteral(value_utf8);
    const rrf_rt_reg_sz: u32 = 0x00000002;
    var buf: [512]u16 = undefined;
    var size: u32 = @intCast(@sizeOf(@TypeOf(buf)));
    if (RegGetValueW(WIN_HKEY_LOCAL_MACHINE, subkey, value, rrf_rt_reg_sz, null, @ptrCast(&buf), &size) != 0) return "";
    const u16_len = @min(buf.len, @as(usize, size) / @sizeOf(u16));
    var slice = buf[0..u16_len];
    if (std.mem.indexOfScalar(u16, slice, 0)) |nul| slice = slice[0..nul];
    if (slice.len == 0) return "";
    return std.unicode.utf16LeToUtf8Alloc(a, slice) catch "";
}

fn windowsOsVersion(a: Allocator) Text {
    var info: WinOsVersionInfoW = std.mem.zeroes(WinOsVersionInfoW);
    info.dwOSVersionInfoSize = @sizeOf(WinOsVersionInfoW);
    if (RtlGetVersion(&info) != 0) return "";
    return std.fmt.allocPrint(a, "{d}.{d}.{d}", .{ info.dwMajorVersion, info.dwMinorVersion, info.dwBuildNumber }) catch "";
}

fn windowsProcessorFeatures(a: Allocator, arch: Arch) ![]const Text {
    var features: std.ArrayList(Text) = .empty;
    if (arch == .arm64) {
        if (std.os.windows.IsProcessorFeaturePresent(.ARM_NEON_INSTRUCTIONS_AVAILABLE)) {
            try addFeature(&features, a, "neon");
            try addFeature(&features, a, "asimd");
        }
        if (std.os.windows.IsProcessorFeaturePresent(.ARM_V8_INSTRUCTIONS_AVAILABLE)) try addFeature(&features, a, "armv8");
        if (std.os.windows.IsProcessorFeaturePresent(.ARM_V82_DP_INSTRUCTIONS_AVAILABLE)) try addFeature(&features, a, "dotprod");
        if (std.os.windows.IsProcessorFeaturePresent(.ARM_SVE_INSTRUCTIONS_AVAILABLE)) try addFeature(&features, a, "sve");
    } else {
        const checks = [_]struct { feature: std.os.windows.PF, name: Text }{
            .{ .feature = .MMX_INSTRUCTIONS_AVAILABLE, .name = "mmx" },
            .{ .feature = .XMMI_INSTRUCTIONS_AVAILABLE, .name = "sse" },
            .{ .feature = .XMMI64_INSTRUCTIONS_AVAILABLE, .name = "sse2" },
            .{ .feature = .SSE3_INSTRUCTIONS_AVAILABLE, .name = "sse3" },
            .{ .feature = .SSSE3_INSTRUCTIONS_AVAILABLE, .name = "ssse3" },
            .{ .feature = .SSE4_1_INSTRUCTIONS_AVAILABLE, .name = "sse4_1" },
            .{ .feature = .SSE4_2_INSTRUCTIONS_AVAILABLE, .name = "sse4_2" },
            .{ .feature = .AVX_INSTRUCTIONS_AVAILABLE, .name = "avx" },
            .{ .feature = .AVX2_INSTRUCTIONS_AVAILABLE, .name = "avx2" },
            .{ .feature = .AVX512F_INSTRUCTIONS_AVAILABLE, .name = "avx512f" },
            .{ .feature = .ERMS_AVAILABLE, .name = "erms" },
        };
        for (checks) |check| {
            if (std.os.windows.IsProcessorFeaturePresent(check.feature)) try addFeature(&features, a, check.name);
        }
        if (std.os.windows.IsProcessorFeaturePresent(.AVX512F_INSTRUCTIONS_AVAILABLE)) try addFeature(&features, a, "avx512");
    }
    return features.items;
}

fn probeWindowsCpu(a: Allocator, fp: *Fingerprint) !void {
    const cpu = &fp.cpu;
    cpu.model = readWindowsRegistryString(a, "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0", "ProcessorNameString");
    cpu.vendor = readWindowsRegistryString(a, "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0", "VendorIdentifier");

    var info: WinSystemInfo = undefined;
    GetNativeSystemInfo(&info);
    const detected_arch = archFromWindowsProcessor(info.wProcessorArchitecture);
    if (detected_arch != .unknown) {
        fp.arch = detected_arch;
        cpu.arch = detected_arch;
    } else {
        cpu.arch = fp.arch;
    }
    cpu.logical_cores = if (info.dwNumberOfProcessors > 0) info.dwNumberOfProcessors else 1;
    cpu.physical_cores = windowsPhysicalCores(a);
    if (cpu.physical_cores == 0 or cpu.physical_cores > cpu.logical_cores) cpu.physical_cores = cpu.logical_cores;

    var status: WinMemoryStatusEx = std.mem.zeroes(WinMemoryStatusEx);
    status.dwLength = @sizeOf(WinMemoryStatusEx);
    if (GlobalMemoryStatusEx(&status) != 0) {
        cpu.total_mem_bytes = status.ullTotalPhys;
        cpu.available_mem_bytes = status.ullAvailPhys;
    }
    if (cpu.available_mem_bytes == 0) cpu.available_mem_bytes = cpu.total_mem_bytes;
    if (cpu.vendor.len == 0 and cpu.arch == .arm64) cpu.vendor = "ARM";
    cpu.features = try windowsProcessorFeatures(a, cpu.arch);
}

const WindowsPowerShellInfo = struct {
    cpu_name: Text = "",
    physical_cores: u32 = 0,
    logical_cores: u32 = 0,
    gpus: []const Gpu = &.{},
};

fn looksIntegratedGpu(vendor: GpuVendor, model: Text, vram: u64) bool {
    if (vendor == .intel) return !containsIgnoreCase(model, "arc");
    if (vendor == .amd) {
        if (containsIgnoreCase(model, "radeon(tm) graphics") or containsIgnoreCase(model, "radeon graphics")) return true;
        if (containsIgnoreCase(model, "vega") and !containsIgnoreCase(model, "rx vega")) return true;
        if (containsIgnoreCase(model, "780m") or containsIgnoreCase(model, "760m") or
            containsIgnoreCase(model, "680m") or containsIgnoreCase(model, "660m")) return true;
        return vram == 0;
    }
    if (vendor == .apple) return true;
    return false;
}

fn parseWindowsPowerShell(a: Allocator, text: []const u8) !WindowsPowerShellInfo {
    var info = WindowsPowerShellInfo{};
    var gpus: std.ArrayList(Gpu) = .empty;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw| {
        const line = trimLine(raw);
        if (line.len == 0) continue;
        if (std.mem.startsWith(u8, line, "CPU|")) {
            var fields = std.mem.splitScalar(u8, line, '|');
            _ = fields.next();
            const name = trimLine(fields.next() orelse "");
            const cores_raw = fields.next() orelse "";
            const logical_raw = fields.next() orelse "";
            if (info.cpu_name.len == 0 and name.len > 0) info.cpu_name = try a.dupe(u8, name);
            if (parseU64Loose(cores_raw)) |n| info.physical_cores = @intCast(@min(n, @as(u64, std.math.maxInt(u32))));
            if (parseU64Loose(logical_raw)) |n| info.logical_cores = @intCast(@min(n, @as(u64, std.math.maxInt(u32))));
        } else if (std.mem.startsWith(u8, line, "GPU|")) {
            var fields = std.mem.splitScalar(u8, line, '|');
            _ = fields.next();
            const name = trimLine(fields.next() orelse "");
            const ram_text = trimLine(fields.next() orelse "");
            const driver = trimLine(fields.next() orelse "");
            const pnp = trimLine(fields.next() orelse "");
            _ = fields.next();
            if (name.len == 0) continue;
            if (containsIgnoreCase(name, "Microsoft Basic")) continue;
            const vendor = vendorFromPnpId(pnp, name);
            const vram = parseU64Loose(ram_text) orelse 0;
            const integrated = looksIntegratedGpu(vendor, name, vram);
            const model = try a.dupe(u8, name);
            try gpus.append(a, .{
                .vendor = vendor,
                .vendor_name = vendor.name(),
                .model = model,
                .integrated = integrated,
                .unified_memory = integrated,
                .vram_total_bytes = vram,
                .driver_version = if (driver.len > 0) try a.dupe(u8, driver) else "",
                .supported_backends = defaultBackends(vendor),
            });
        }
    }
    info.gpus = gpus.items;
    return info;
}

fn probeWindowsPowerShell(io: Io, a: Allocator) WindowsPowerShellInfo {
    const script =
        "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; " ++
        "$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1; " ++
        "if ($cpu) { Write-Output ('CPU|' + $cpu.Name + '|' + $cpu.NumberOfCores + '|' + $cpu.NumberOfLogicalProcessors) }; " ++
        "Get-CimInstance Win32_VideoController | ForEach-Object { Write-Output ('GPU|' + $_.Name + '|' + $_.AdapterRAM + '|' + $_.DriverVersion + '|' + $_.PNPDeviceID + '|' + $_.VideoProcessor) }";
    const out = runCommand(io, a, &.{ "powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script }, 10_000) orelse
        (runCommand(io, a, &.{ "pwsh.exe", "-NoProfile", "-NonInteractive", "-Command", script }, 10_000) orelse return .{});
    return parseWindowsPowerShell(a, out) catch .{};
}

fn probeWindows(io: Io, a: Allocator, fp: *Fingerprint) !void {
    fp.os_version = windowsOsVersion(a);
    try probeWindowsCpu(a, fp);
    const ps = probeWindowsPowerShell(io, a);
    if (fp.cpu.model.len == 0 and ps.cpu_name.len > 0) fp.cpu.model = ps.cpu_name;
    if (fp.cpu.physical_cores == 0 and ps.physical_cores > 0) fp.cpu.physical_cores = ps.physical_cores;
    if (fp.cpu.logical_cores == 0 and ps.logical_cores > 0) fp.cpu.logical_cores = ps.logical_cores;
    if (fp.cpu.logical_cores == 0) fp.cpu.logical_cores = 1;
    if (fp.cpu.physical_cores == 0) fp.cpu.physical_cores = fp.cpu.logical_cores;

    const nvidia = probeNvidiaSmi(io, a);
    var gpus: std.ArrayList(Gpu) = .empty;
    try gpus.appendSlice(a, nvidia);
    for (ps.gpus) |gpu| {
        // nvidia-smi 已返回完整的 NVIDIA 显卡信息，跳过后避免重复。
        if (nvidia.len > 0 and gpu.vendor == .nvidia) continue;
        try gpus.append(a, gpu);
    }
    fp.gpus = gpus.items;

    var storages: std.ArrayList(Storage) = .empty;
    if (probeStorageRaw(io, a, ".")) |storage| try storages.append(a, storage);
    fp.storages = storages.items;
}

fn probeLinux(io: Io, a: Allocator, fp: *Fingerprint) !void {
    fp.os_version = linuxOsVersion(a);
    try probeLinuxCpu(io, a, &fp.cpu);
    fp.cpu.arch = fp.arch;
    var gpus: std.ArrayList(Gpu) = .empty;
    // nvidia-smi 提供型号、显存和计算能力；sysfs 提供其余厂商与 PCI 信息。
    const nvidia = probeNvidiaSmi(io, a);
    if (nvidia.len > 0) {
        try gpus.appendSlice(a, nvidia);
    } else {
        try gpus.appendSlice(a, try probeLinuxGpus(io, a, &fp.cpu));
    }
    // 有 nvidia-smi 时仍补充 AMD/Intel 集显，便于混合显卡排序展示。
    if (nvidia.len > 0) {
        const other = try probeLinuxGpus(io, a, &fp.cpu);
        for (other) |gpu| if (gpu.vendor != .nvidia) try gpus.append(a, gpu);
    }
    fp.gpus = gpus.items;

    var storages: std.ArrayList(Storage) = .empty;
    if (probeStorageRaw(io, a, ".")) |storage| try storages.append(a, storage);
    fp.storages = storages.items;
}

pub fn detect(io: Io, a: Allocator) !Fingerprint {
    var fp = Fingerprint{
        .os = osFromBuiltin(),
        .arch = archFromBuiltin(),
        .cpu = .{ .arch = archFromBuiltin() },
    };
    switch (builtin.os.tag) {
        .linux => try probeLinux(io, a, &fp),
        .macos => try probeMacos(io, a, &fp),
        .windows => try probeWindows(io, a, &fp),
        else => {
            fp.os_version = "";
        },
    }
    // 探测不到独立显存时统一内存设备使用内存池作为上限。
    const gpus = try a.dupe(Gpu, fp.gpus);
    for (gpus) |*gpu| {
        if (gpu.unified_memory and gpu.vram_total_bytes == 0) {
            gpu.vram_total_bytes = fp.cpu.total_mem_bytes;
            gpu.vram_free_bytes = fp.cpu.available_mem_bytes;
        }
    }
    fp.gpus = gpus;
    return fp;
}

test "Linux 探测产出 CPU 内存与磁盘信息" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var io_impl = std.Io.Threaded.init(std.testing.allocator, .{ .argv0 = .empty });
    defer io_impl.deinit();
    const io = io_impl.io();

    const fp = try detect(io, a);
    try std.testing.expect(fp.os != .unknown);
    try std.testing.expect(fp.arch != .unknown);
    try std.testing.expect(fp.cpu.logical_cores > 0);
    try std.testing.expect(fp.cpu.total_mem_bytes > 0);
    try std.testing.expect(fp.cpu.available_mem_bytes > 0);
    if (builtin.os.tag == .linux) {
        try std.testing.expect(fp.storages.len > 0);
        try std.testing.expect(fp.storages[0].free_bytes > 0);
    }
}

test "PCI 厂商映射覆盖 NVIDIA AMD Intel Apple" {
    try std.testing.expectEqual(GpuVendor.nvidia, gpuVendorFromPci(0x10de));
    try std.testing.expectEqual(GpuVendor.amd, gpuVendorFromPci(0x1002));
    try std.testing.expectEqual(GpuVendor.intel, gpuVendorFromPci(0x8086));
    try std.testing.expectEqual(GpuVendor.apple, gpuVendorFromPci(0x106b));
    try std.testing.expectEqual(GpuVendor.other, gpuVendorFromPci(0x19e5));
}

test "vm_stat 解析可用内存" {
    const sample =
        \\Mach Virtual Memory Statistics: (page size of 16384 bytes)
        \\Pages free:                               1000.
        \\Pages active:                             5000.
        \\Pages inactive:                           200.
        \\Pages speculative:                         50.
        \\Pages wired down:                          300.
    ;
    try std.testing.expectEqual(@as(?u64, (1000 + 200 + 50) * 16384), parseVmStatAvailable(sample));
}

test "df -Pk 解析磁盘总量与可用空间" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const sample =
        \\Filesystem     1024-blocks      Used Available Capacity Mounted on
        \\/dev/disk3s5     482797652 320000000 100000000      77% /
    ;
    const storage = parseDfPk(a, ".", sample) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u64, 482797652 * 1024), storage.total_bytes);
    try std.testing.expectEqual(@as(u64, 100000000 * 1024), storage.free_bytes);
    try std.testing.expectEqualStrings(".", storage.path);
}

test "system_profiler 解析 Apple 与 AMD 显卡" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const sample =
        \\Graphics/Displays:
        \\
        \\    Apple M1 Pro:
        \\
        \\      Chipset Model: Apple M1 Pro
        \\      Type: GPU
        \\      Bus: Built-In
        \\      Total Number of Cores: 16
        \\      Vendor: Apple (0x106b)
        \\      Metal Support: Metal 3
        \\      Displays:
        \\        Built-in Retina Display:
        \\          Display Type: Built-In Retina Display
        \\
        \\    AMD Radeon Pro 5500M:
        \\
        \\      Chipset Model: AMD Radeon Pro 5500M
        \\      Type: GPU
        \\      Bus: PCIe
        \\      VRAM (Total): 4 GB
        \\      Vendor: AMD (0x1002)
        \\      Device ID: 0x7340
        \\      Metal Support: Metal 3
    ;
    const total = 32 * 1024 * 1024 * 1024;
    const avail = 16 * 1024 * 1024 * 1024;
    const gpus = try parseSystemProfilerGpus(a, sample, total, avail);
    try std.testing.expectEqual(@as(usize, 2), gpus.len);
    try std.testing.expectEqual(GpuVendor.apple, gpus[0].vendor);
    try std.testing.expect(gpus[0].integrated);
    try std.testing.expect(gpus[0].unified_memory);
    try std.testing.expectEqual(@as(u64, total), gpus[0].vram_total_bytes);
    try std.testing.expectEqual(@as(u64, avail), gpus[0].vram_free_bytes);
    try std.testing.expectEqualStrings("3", gpus[0].metal_family);
    try std.testing.expectEqualStrings("3", gpus[0].runtime_version);
    try std.testing.expectEqual(GpuVendor.amd, gpus[1].vendor);
    try std.testing.expect(!gpus[1].integrated);
    try std.testing.expectEqual(@as(?u16, 0x1002), gpus[1].pci_vendor_id);
    try std.testing.expectEqual(@as(?u16, 0x7340), gpus[1].pci_device_id);
    try std.testing.expectEqual(@as(u64, 4 * 1024 * 1024 * 1024), gpus[1].vram_total_bytes);
}

test "容量文本解析支持常见单位" {
    try std.testing.expectEqual(@as(?u64, 4 * 1024 * 1024 * 1024), parseSizeText("4 GB"));
    try std.testing.expectEqual(@as(?u64, 1536 * 1024 * 1024), parseSizeText("1536 MB"));
    try std.testing.expectEqual(@as(?u64, 8589934592), parseSizeText("8.00 GB (8589934592 bytes)"));
    try std.testing.expectEqual(@as(?u64, 1234), parseSizeText("1234 bytes"));
}

test "PowerShell 输出解析 CPU 与显卡" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const sample =
        "CPU|AMD Ryzen 9 7950X 16-Core Processor|16|32\r\n" ++
        "GPU|NVIDIA GeForce RTX 4090|25757220864|551.86|PCI\\VEN_10DE&DEV_2684&SUBSYS_00000000|NVIDIA GeForce RTX 4090\r\n" ++
        "GPU|Intel(R) UHD Graphics 770|1073741824|31.0.101.5333|PCI\\VEN_8086&DEV_4680|Intel(R) UHD Graphics 770\r\n" ++
        "GPU|Microsoft Basic Display Adapter|||PCI\\VEN_1234&DEV_5678|\r\n" ++
        "GPU|AMD Radeon(TM) Graphics|536870912|31.0.12027.9001|PCI\\VEN_1002&DEV_164E|AMD Radeon(TM) Graphics\r\n";
    const info = try parseWindowsPowerShell(a, sample);
    try std.testing.expectEqualStrings("AMD Ryzen 9 7950X 16-Core Processor", info.cpu_name);
    try std.testing.expectEqual(@as(u32, 16), info.physical_cores);
    try std.testing.expectEqual(@as(u32, 32), info.logical_cores);
    try std.testing.expectEqual(@as(usize, 3), info.gpus.len);
    try std.testing.expectEqual(GpuVendor.nvidia, info.gpus[0].vendor);
    try std.testing.expectEqual(@as(u64, 25757220864), info.gpus[0].vram_total_bytes);
    try std.testing.expectEqualStrings("551.86", info.gpus[0].driver_version);
    try std.testing.expect(!info.gpus[0].integrated);
    try std.testing.expectEqual(GpuVendor.intel, info.gpus[1].vendor);
    try std.testing.expect(info.gpus[1].integrated);
    try std.testing.expectEqual(GpuVendor.amd, info.gpus[2].vendor);
    try std.testing.expect(info.gpus[2].integrated);
}

test "PNP 硬件 ID 映射显卡厂商" {
    try std.testing.expectEqual(GpuVendor.nvidia, vendorFromPnpId("PCI\\VEN_10DE&DEV_2684", ""));
    try std.testing.expectEqual(GpuVendor.amd, vendorFromPnpId("PCI\\VEN_1002&DEV_164E", ""));
    try std.testing.expectEqual(GpuVendor.intel, vendorFromPnpId("PCI\\VEN_8086&DEV_4680", ""));
    try std.testing.expectEqual(GpuVendor.apple, vendorFromPnpId("", "Apple M2"));
    try std.testing.expectEqual(@as(?u16, 0x10de), pciVendorIdFromText("PCI\\VEN_10DE&DEV_2684"));
}
