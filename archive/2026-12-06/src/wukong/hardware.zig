// wukong 软硬件环境判断（架构设计 §14.5/§14.8）。
//
// 首次启动探测本机软硬件，产出 Environment 台账并写 ~/.wukong/env.toml，
// 据此选猴头变体（本轮 CPU 单变体）与猴脑档位。
//
// 本轮范围（架构设计 §14.5.1/§14.5.2）：
//   - 硬件：架构（builtin.cpu.arch）、CPU 核数/型号（/proc/cpuinfo）、内存
//     （sysinfo）、磁盘可用（statvfs "/"，best-effort）。
//   - OS：类型 + 版本（uname）。
//   - 驱动/GPU/NPU：本轮不做深度探测（GPU 仅"CPU 是否可用+架构判断"、NPU
//     仅"是否存在"占位），GPU 变体后续用 CUDA driver API（dlopen libcuda.so）。
//   - 决策：OS×架构 → 猴头变体（本轮固定 x86_64-linux-cpu）；资源 → 猴脑档位
//     （按内存粗判，真模型由 models.toml 决定）。
//
// 自包含零 .so（§6）：仅 std + std.os.linux 原始 syscall，不依赖外部库。
const std = @import("std");
const stdOs = @import("std").os.linux;

/// 探测结果台账。
pub const Environment = struct {
    arch: []const u8 = "",
    os: []const u8 = "",
    os_version: []const u8 = "",
    cpu_cores: u32 = 0,
    cpu_model: []const u8 = "",
    ram_total: u64 = 0,
    ram_free: u64 = 0,
    disk_free: u64 = 0,
    gpu_present: bool = false,
    npu_present: bool = false,
    gpu_backend: []const u8 = "cpu",

    /// 选猴头变体（架构设计 §14.3/§14.5.1）：OS×架构 → 变体名。
    /// 本轮唯一实现 x86_64-linux-cpu；不支持组合返回 "unsupported"（台账记录，
    /// 真实支持矩阵见架构设计 §14.3）。返回静态串，调用方无需释放。
    pub fn selectVariant(self: *const Environment) []const u8 {
        if (std.mem.eql(u8, self.os, "Linux") and std.mem.eql(u8, self.arch, "x86_64")) {
            return "x86_64-linux-cpu";
        }
        return "unsupported";
    }

    /// 选猴脑档位（架构设计 §14.5.2）：按内存粗判。
    /// ≥16GB → medium；≥4GB → small；否则 tiny（兜底）。返回静态串。
    pub fn selectModelTier(self: *const Environment) []const u8 {
        const gb = self.ram_total / (1024 * 1024 * 1024);
        if (gb >= 16) return "medium";
        if (gb >= 4) return "small";
        return "tiny";
    }

    /// 写 env.toml 文本（架构设计 §14.8：探测后稳定，不随模型更新）。
    /// 返回 gpa 分配串，调用方负责释放。
    pub fn toToml(self: *const Environment, a: std.mem.Allocator) ![]const u8 {
        const variant = self.selectVariant();
        const tier = self.selectModelTier();
        return std.fmt.allocPrint(a,
            \\# wukong 环境台账（架构设计 §14.8）
            \\# 探测后稳定；仅用户显式覆盖才改。monkey=推理引擎变体，hounao_tier=猴脑档位。
            \\[env]
            \\arch = "{s}"
            \\os = "{s}"
            \\os_version = "{s}"
            \\cpu_cores = {d}
            \\cpu_model = "{s}"
            \\ram_total_bytes = {d}
            \\ram_free_bytes = {d}
            \\disk_free_bytes = {d}
            \\gpu_present = {s}
            \\npu_present = {s}
            \\gpu_backend = "{s}"
            \\
            \\[monkey]
            \\variant = "{s}"
            \\
            \\[hounao]
            \\tier = "{s}"
        , .{
            self.arch, self.os, self.os_version, self.cpu_cores, self.cpu_model,
            self.ram_total, self.ram_free, self.disk_free,
            if (self.gpu_present) "true" else "false",
            if (self.npu_present) "true" else "false",
            self.gpu_backend,
            variant,
            tier,
        });
    }
};

/// CPU 架构 enum → 字符串（选猴头变体的架构维度）。
fn archName(arch: std.Target.Cpu.Arch) []const u8 {
    return switch (arch) {
        .x86_64 => "x86_64",
        .aarch64 => "aarch64",
        .arm => "arm",
        .riscv64 => "riscv64",
        .powerpc64le => "powerpc64le",
        else => "unknown",
    };
}

/// 探测本机软硬件。best-effort：单项失败 → 该字段 0/""，不整体失败。
pub fn probe(a: std.mem.Allocator) Environment {
    var env: Environment = .{};
    env.arch = archName(@import("builtin").cpu.arch);
    env.os = probeOs();
    env.os_version = probeOsVersion(a);
    env.cpu_cores = probeCpuCores(a);
    env.cpu_model = probeCpuModel(a);
    var si: stdOs.Sysinfo = undefined;
    if (stdOs.sysinfo(&si) >= 0) {
        env.ram_total = si.totalram;
        env.ram_free = si.freeram;
    }
    env.disk_free = probeDiskFreeBytes("/");
    env.gpu_present = false;
    env.npu_present = false;
    env.gpu_backend = "cpu";
    return env;
}

fn probeOs() []const u8 {
    if (@import("builtin").os.tag == .linux) return "Linux";
    if (@import("builtin").os.tag == .macos) return "Darwin";
    if (@import("builtin").os.tag == .windows) return "Windows";
    return "unknown";
}

fn probeOsVersion(a: std.mem.Allocator) []const u8 {
    if (@import("builtin").os.tag != .linux) return "";
    // 读 /proc/sys/kernel/osrelease（纯版本号）。
    // 不用 uname：本定制 Zig 的 uname 包装未填充 utsname（读未初始化内存）。
    const rel = readFile(a, "/proc/sys/kernel/osrelease") orelse return "";
    const trimmed = std.mem.trim(u8, rel, " \t\n");
    if (trimmed.len == 0) return "";
    return a.dupe(u8, trimmed) catch "";
}

fn probeCpuCores(a: std.mem.Allocator) u32 {
    const text = readFile(a, "/proc/cpuinfo") orelse return 0;
    var count: u32 = 0;
    var i: usize = 0;
    while (std.mem.findPos(u8, text, i, "processor")) |pos| : (i = pos + 1) {
        count += 1;
    }
    return if (count == 0) 1 else count;
}

fn probeCpuModel(a: std.mem.Allocator) []const u8 {
    const text = readFile(a, "/proc/cpuinfo") orelse return "";
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |line| {
        const l = std.mem.trim(u8, line, " \n");
        if (!std.mem.startsWith(u8, l, "model name")) continue;
        const colon = std.mem.findScalarPos(u8, l, 0, ':') orelse return "";
        const val = std.mem.trim(u8, l[colon + 1..], " \t\n");
        return a.dupe(u8, val) catch "";
    }
    return "";
}

/// 磁盘可用字节（架构设计 §14.5.2）。本定制 Zig 的 std.os.linux 未导出
/// 64 位 statfs/statvfs 包装（x86_64 仅有 32 位 statfs=137，raw 64 位
/// struct 经 syscall3 布局风险大），本轮诚实返回 0；GPU 变体落地时补
/// （届时可 dlopen 或引入带 statfs 包装的依赖）。
fn probeDiskFreeBytes(path: []const u8) u64 {
    _ = path;
    return 0;
}

/// 整读小文件（/proc/cpuinfo 上限 64KB）。失败 → null。
fn readFile(a: std.mem.Allocator, path: []const u8) ?[]const u8 {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const z = withZ(&buf, path) orelse return null;
    const raw = stdOs.openat(stdOs.AT.FDCWD, z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    const fd: i32 = switch (stdOs.errno(raw)) {
        .SUCCESS => @intCast(raw),
        else => return null,
    };
    const cap: usize = 64 * 1024;
    var out = a.alloc(u8, cap) catch {
        _ = stdOs.close(fd);
        return null;
    };
    var total: usize = 0;
    while (total < cap) {
        const rc = stdOs.read(fd, out[total..].ptr, cap - total);
        switch (stdOs.errno(rc)) {
            .SUCCESS => {
                if (rc == 0) break; // EOF
                total += rc;
            },
            .INTR => continue,
            else => break,
        }
    }
    _ = stdOs.close(fd);
    // 缩容到实际长度（失败则保留原缓冲，不丢数据）。
    const shrunk = a.realloc(out, total) catch return out;
    return shrunk;
}

/// 路径转 C 串（NUL 结尾），用于 raw syscall（openat/statvfs）。
fn withZ(buf: *[std.fs.max_path_bytes]u8, s: []const u8) ?[:0]u8 {
    if (s.len + 1 > buf.len) return null;
    @memcpy(buf[0..s.len], s);
    buf[s.len] = 0;
    return buf[0..s.len :0];
}

// ============ 测试 ============
const testing = std.testing;
test "probe 产出非空 arch/os 且选 CPU 变体" {
    const a = std.heap.page_allocator;
    const env = probe(a);
    try testing.expect(env.arch.len > 0);
    try testing.expect(env.os.len > 0);
    try testing.expectEqualStrings("x86_64-linux-cpu", env.selectVariant());
    try testing.expect(env.ram_total > 0);
}

test "selectModelTier 按内存档位" {
    var env: Environment = .{ .ram_total = 32 * 1024 * 1024 * 1024 };
    try testing.expectEqualStrings("medium", env.selectModelTier());
    env.ram_total = 8 * 1024 * 1024 * 1024;
    try testing.expectEqualStrings("small", env.selectModelTier());
    env.ram_total = 2 * 1024 * 1024 * 1024;
    try testing.expectEqualStrings("tiny", env.selectModelTier());
}

test "toToml 含 monkey/hounao 段" {
    const a = std.heap.page_allocator;
    const env = probe(a);
    const toml = env.toToml(a) catch return;
    defer a.free(toml);
    try testing.expect(std.mem.findPos(u8, toml, 0, "[monkey]") != null);
    try testing.expect(std.mem.findPos(u8, toml, 0, "variant") != null);
    try testing.expect(std.mem.findPos(u8, toml, 0, "[hounao]") != null);
}
