// wukong 任务沙箱——Linux seccomp BPF + rlimit 资源上限（FR-7，阶段 4）
//
// 三平台门控（与 platform.zig 同规约）：非 Linux 目标死 comptime 分支不做
// 语义分析，因此每函数以 `if (builtin.os.tag != .linux) return error.NotSupported;`
// 打桩，保证三平台可编译；seccomp 另需 x86_64（cBPF 指令布局与 syscall 号表
// 按架构）。不支持/失败 → 调用方显式降级（发 output 事件告知、继续非沙箱
// 执行）——满足工作计划 FR-7「Linux namespace / cgroup / seccomp 至少之一」。
//
// 沙箱形态（--sandbox=seccomp）：
//   1) namespace 加固（尽力而为）：unshare(CLONE_NEWNS) 挂载命名空间隔离。
//      仅特权环境成功（需 CAP_SYS_ADMIN；无特权时 EPERM），失败静默降级——
//      seccomp 为主机制，namespace 仅额外加固，不构成沙箱降级。
//   2) PR_SET_NO_NEW_PRIVS（防 setuid/新权限绕过过滤器）；
//   3) seccomp SECCOMP_SET_MODE_FILTER：默认 ALLOW，阻断危险 syscall 白名单
//      （mount/umount2/pivot_root/chroot/reboot/kexec/模块加载/swapon/swapoff/
//      acct/ptrace/bpf/perf_event_open/userfaultfd/key 系/setns/unshare/
//      sethostname/setdomainname/adjtimex/clock_adjtime）→ RET.KILL_PROCESS
//      （SIGSYS 终止进程，shell 折算退出码 159=128+31）。
// 资源上限（--mem-limit-mb / --cpu-limit-secs，与 seccomp 正交、可独立启用）：
//   RLIMIT_AS（地址空间 MB）/ RLIMIT_CPU（CPU 秒，超限 SIGXCPU 终止，退出码
//   152=128+24）。rlimit 在实例进程 set → fork/exec 后代继承 → 覆盖整棵
//   执行树（haomao→bash→命令）。RLIMIT_CPU 按进程独立计数（子进程自零起算），
//   超限信号发给超限进程自身。
//
// 单测边界：buildFilter/filterLen/supportedMode 为纯逻辑可单测；applySeccomp/
// setMemLimit/setCpuLimit 会改写测试进程自身（安装过滤器/改 rlimit），不可在
// 进程内单测，交由 e2e（tests/e2e/wukong_sandbox.sh）黑盒验证。

const std = @import("std");
const builtin = @import("builtin");

/// 沙箱配置（--sandbox/--mem-limit-mb/--cpu-limit-secs 透传，全部可选）。
pub const Options = struct {
    /// 沙箱模式：当前仅 "seccomp"；null → 不装过滤器。
    mode: ?[]const u8 = null,
    /// RLIMIT_AS（地址空间上限，MB）；null → 不设。
    mem_limit_mb: ?u64 = null,
    /// RLIMIT_CPU（CPU 上限，秒）；null → 不设。
    cpu_limit_secs: ?u64 = null,
};

/// 逐项应用结果：调用方据各项组合发成功/降级告知。
pub const Applied = struct {
    /// 请求了模式且成功安装过滤器（mode=null → false，不构成降级）。
    seccomp: bool = false,
    mem: bool = false,
    cpu: bool = false,
};

/// cBPF 指令（<linux/filter.h>；与 std 的 eBPF Insn 布局不同，须自建）。
pub const SockFilter = extern struct {
    code: u16,
    jt: u8,
    jf: u8,
    k: u32,
};

/// cBPF 程序头（seccomp(2) 的 args 指针）。
pub const SockFprog = extern struct {
    len: u16,
    filter: [*]const SockFilter,
};

// cBPF 指令编码（linux/bpf_common.h）
const BPF_LD: u16 = 0x00;
const BPF_W: u16 = 0x00;
const BPF_ABS: u16 = 0x20;
const BPF_JMP: u16 = 0x05;
const BPF_JEQ: u16 = 0x10;
const BPF_K: u16 = 0x00;
const BPF_RET: u16 = 0x06;

const SECCOMP_RET_KILL_PROCESS: u32 = 0x80000000;
const SECCOMP_RET_ALLOW: u32 = 0x7fff0000;
/// EM_X86_64 | __AUDIT_ARCH_64BIT | __AUDIT_ARCH_LE
const AUDIT_ARCH_X86_64: u32 = 0xC000003E;
const PR_SET_NO_NEW_PRIVS: i32 = 38;

/// 危险 syscall 白名单（阻断 → SIGSYS 终止）。取 SYS 枚举值（x86_64 号表，
/// 避免手写魔法数漂移）。Linux 分支专用：非 Linux/x86_64 编译期剔除。
fn dangerousSyscalls() []const u32 {
    if (builtin.os.tag != .linux or builtin.cpu.arch != .x86_64) return &.{};
    const list = comptime [_]u32{
        @intFromEnum(std.os.linux.SYS.mount),
        @intFromEnum(std.os.linux.SYS.umount2),
        @intFromEnum(std.os.linux.SYS.pivot_root),
        @intFromEnum(std.os.linux.SYS.chroot),
        @intFromEnum(std.os.linux.SYS.reboot),
        @intFromEnum(std.os.linux.SYS.kexec_load),
        @intFromEnum(std.os.linux.SYS.init_module),
        @intFromEnum(std.os.linux.SYS.delete_module),
        @intFromEnum(std.os.linux.SYS.finit_module),
        @intFromEnum(std.os.linux.SYS.swapon),
        @intFromEnum(std.os.linux.SYS.swapoff),
        @intFromEnum(std.os.linux.SYS.acct),
        @intFromEnum(std.os.linux.SYS.ptrace),
        @intFromEnum(std.os.linux.SYS.bpf),
        @intFromEnum(std.os.linux.SYS.perf_event_open),
        @intFromEnum(std.os.linux.SYS.userfaultfd),
        @intFromEnum(std.os.linux.SYS.add_key),
        @intFromEnum(std.os.linux.SYS.request_key),
        @intFromEnum(std.os.linux.SYS.keyctl),
        @intFromEnum(std.os.linux.SYS.setns),
        @intFromEnum(std.os.linux.SYS.unshare),
        @intFromEnum(std.os.linux.SYS.sethostname),
        @intFromEnum(std.os.linux.SYS.setdomainname),
        @intFromEnum(std.os.linux.SYS.adjtimex),
        @intFromEnum(std.os.linux.SYS.clock_adjtime),
    };
    return &list;
}

/// 过滤器程序所需指令数（架构守卫 3 + 读 nr 1 + 每 syscall 2 + 兜底 ALLOW 1）。
pub fn filterLen() usize {
    return 5 + 2 * dangerousSyscalls().len;
}

/// 构建 seccomp 过滤器（纯函数可单测）：默认 ALLOW，阻断危险 syscall。
/// 布局：LD arch → JEQ(x86_64) → RET KILL（架构不符杀）→ LD nr → 每 syscall
/// 一对 [JEQ nr, jt=0, jf=1 / RET KILL] → RET ALLOW。filter 缓冲区须 ≥ filterLen()。
pub fn buildFilter(filter: []SockFilter) usize {
    var n: usize = 0;
    filter[n] = .{ .code = BPF_LD | BPF_W | BPF_ABS, .jt = 0, .jf = 0, .k = 4 }; // data.arch
    n += 1;
    filter[n] = .{ .code = BPF_JMP | BPF_JEQ | BPF_K, .jt = 1, .jf = 0, .k = AUDIT_ARCH_X86_64 };
    n += 1;
    filter[n] = .{ .code = BPF_RET | BPF_K, .jt = 0, .jf = 0, .k = SECCOMP_RET_KILL_PROCESS };
    n += 1;
    filter[n] = .{ .code = BPF_LD | BPF_W | BPF_ABS, .jt = 0, .jf = 0, .k = 0 }; // data.nr
    n += 1;
    for (dangerousSyscalls()) |nr| {
        filter[n] = .{ .code = BPF_JMP | BPF_JEQ | BPF_K, .jt = 0, .jf = 1, .k = nr };
        n += 1;
        filter[n] = .{ .code = BPF_RET | BPF_K, .jt = 0, .jf = 0, .k = SECCOMP_RET_KILL_PROCESS };
        n += 1;
    }
    filter[n] = .{ .code = BPF_RET | BPF_K, .jt = 0, .jf = 0, .k = SECCOMP_RET_ALLOW };
    n += 1;
    return n;
}

/// 沙箱模式是否受支持（当前仅 "seccomp"）。纯函数可测。
pub fn supportedMode(mode: []const u8) bool {
    return std.mem.eql(u8, mode, "seccomp");
}

/// 一站式应用沙箱（instance 入口）：逐项尽力，任一项不支持/失败 → 该项
/// Applied=false（调用方据 Applied 逐项发成功/降级告知）。非 Linux →
/// error.NotSupported（整项不可用）；未知模式 → error.UnknownSandboxMode
/// （配置错误，调用方整项降级）。namespace 加固在 seccomp 模式内尽力而为。
pub fn apply(opts: Options) !Applied {
    if (builtin.os.tag != .linux) return error.NotSupported;
    if (opts.mode) |m| {
        if (!supportedMode(m)) return error.UnknownSandboxMode;
    }
    var out: Applied = .{};
    if (opts.mem_limit_mb) |mb| out.mem = setMemLimit(mb) catch false;
    if (opts.cpu_limit_secs) |cs| out.cpu = setCpuLimit(cs) catch false;
    if (opts.mode != null) {
        tryMountNamespace() catch {}; // 特权加固，失败静默
        out.seccomp = applySeccomp() catch false;
    }
    return out;
}

/// 尽力而为的挂载命名空间隔离：unshare(CLONE_NEWNS)。需特权；EPERM 等失败
/// 静默降级（seccomp 为主机制，namespace 仅额外加固，不构成沙箱降级）。
fn tryMountNamespace() !void {
    if (builtin.os.tag != .linux) return error.NotSupported;
    const rc = std.os.linux.unshare(std.os.linux.CLONE.NEWNS);
    switch (std.os.linux.errno(rc)) {
        .SUCCESS => {},
        else => return error.UnshareFailed,
    }
}

/// 安装 seccomp 过滤器（默认 ALLOW + 危险 syscall 白名单阻断）。非 Linux /
/// 非 x86_64 → NotSupported；PR_SET_NO_NEW_PRIVS 失败 → PrivsFailed；
/// SECCOMP_SET_MODE_FILTER 失败 → SeccompFailed。
pub fn applySeccomp() !bool {
    if (builtin.os.tag != .linux) return error.NotSupported;
    if (builtin.cpu.arch != .x86_64) return error.NotSupported;
    const rc = std.os.linux.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0);
    if (std.os.linux.errno(rc) != .SUCCESS) return error.PrivsFailed;
    var filter: [filterLen()]SockFilter = undefined;
    const len = buildFilter(&filter);
    const prog = SockFprog{ .len = @intCast(len), .filter = &filter };
    const rc2 = std.os.linux.seccomp(
        std.os.linux.SECCOMP.SET_MODE_FILTER,
        std.os.linux.SECCOMP.FILTER_FLAG.TSYNC,
        @ptrCast(&prog),
    );
    if (std.os.linux.errno(rc2) != .SUCCESS) return error.SeccompFailed;
    return true;
}

/// RLIMIT_AS（地址空间上限，MB）。
pub fn setMemLimit(mb: u64) !bool {
    if (builtin.os.tag != .linux) return error.NotSupported;
    const bytes = std.math.mul(u64, mb, 1024 * 1024) catch return error.InvalidArgument;
    const lim = std.os.linux.rlimit{ .cur = bytes, .max = bytes };
    const rc = std.os.linux.setrlimit(.AS, &lim);
    switch (std.os.linux.errno(rc)) {
        .SUCCESS => return true,
        else => return error.SetrlimitFailed,
    }
}

/// RLIMIT_CPU（CPU 上限，秒；超限 SIGXCPU → 152）。
pub fn setCpuLimit(secs: u64) !bool {
    if (builtin.os.tag != .linux) return error.NotSupported;
    const lim = std.os.linux.rlimit{ .cur = secs, .max = secs };
    const rc = std.os.linux.setrlimit(.CPU, &lim);
    switch (std.os.linux.errno(rc)) {
        .SUCCESS => return true,
        else => return error.SetrlimitFailed,
    }
}

// ============================================================
// 测试
// ============================================================

const testing = std.testing;

test "supportedMode：seccomp 支持、未知模式拒绝" {
    try testing.expect(supportedMode("seccomp"));
    try testing.expect(!supportedMode("namespace"));
    try testing.expect(!supportedMode("bogus"));
    try testing.expect(!supportedMode(""));
}

test "buildFilter：结构（架构守卫/逐 syscall 阻断/兜底 ALLOW）" {
    var f: [filterLen()]SockFilter = undefined;
    const len = buildFilter(&f);
    try testing.expectEqual(filterLen(), len);
    // 架构守卫：LD arch(4) → JEQ x86_64（true 前进 1 跳过 RET KILL）→ RET KILL
    try testing.expectEqual(BPF_LD | BPF_W | BPF_ABS, f[0].code);
    try testing.expectEqual(@as(u32, 4), f[0].k);
    try testing.expectEqual(BPF_JMP | BPF_JEQ | BPF_K, f[1].code);
    try testing.expectEqual(AUDIT_ARCH_X86_64, f[1].k);
    try testing.expectEqual(@as(u8, 1), f[1].jt);
    try testing.expectEqual(@as(u8, 0), f[1].jf);
    try testing.expectEqual(SECCOMP_RET_KILL_PROCESS, f[2].k);
    // 读 nr
    try testing.expectEqual(BPF_LD | BPF_W | BPF_ABS, f[3].code);
    try testing.expectEqual(@as(u32, 0), f[3].k);
    // 每危险 syscall 一对 [JEQ nr jt=0 jf=1 / RET KILL]：命中即落 RET KILL，
    // 未命中前进 1 跳过 RET KILL 到下一 JEQ。
    const syscalls = dangerousSyscalls();
    for (syscalls, 0..) |nr, i| {
        const base = 4 + 2 * i;
        try testing.expectEqual(BPF_JMP | BPF_JEQ | BPF_K, f[base].code);
        try testing.expectEqual(nr, f[base].k);
        try testing.expectEqual(@as(u8, 0), f[base].jt);
        try testing.expectEqual(@as(u8, 1), f[base].jf);
        try testing.expectEqual(BPF_RET | BPF_K, f[base + 1].code);
        try testing.expectEqual(SECCOMP_RET_KILL_PROCESS, f[base + 1].k);
    }
    // 兜底 ALLOW（末指令）
    const last = len - 1;
    try testing.expectEqual(BPF_RET | BPF_K, f[last].code);
    try testing.expectEqual(SECCOMP_RET_ALLOW, f[last].k);
}

test "buildFilter：危险 syscall 白名单非空且含 mount/unshare" {
    const syscalls = dangerousSyscalls();
    try testing.expect(syscalls.len > 0);
    var has_mount = false;
    var has_unshare = false;
    for (syscalls) |nr| {
        if (nr == @intFromEnum(std.os.linux.SYS.mount)) has_mount = true;
        if (nr == @intFromEnum(std.os.linux.SYS.unshare)) has_unshare = true;
    }
    try testing.expect(has_mount);
    try testing.expect(has_unshare);
}
