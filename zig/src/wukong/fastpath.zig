//! 高频小命令「直接 fork」快路径（M3 / 产品方向 6.8 裁定）。
//!
//! agent 实例执行 run_shell 步骤时按语义选路：单次 fork/exec 即完成、无子
//! 进程、pipe 输出的高频小命令走本模块（实例内直接 fork+exec `bash -lc
//! <cmd>`，省 ~12ms JSONL+进程托管税，B2a 实测 direct 1.9ms vs haomao JSONL
//! 27.5ms）；需 PTY / 沙箱 / 整树击杀 / 崩溃遏制的任务（TUI/REPL、`npm test`
//! 类派生子进程树、LLM 生成的不可信代码）继续走 haomao 托管。
//!
//! 选路判据（classify，纯函数）：默认 .haomao；仅当命令「看起来」是只读/短
//! 命令才 .fast——首个有效 token（忽略 `A=1` 型 env 赋值与 `-x` 选项）的
//! 基名属于白名单，且整条 cmd 不含 shell 元字符（| & > < ; ` $）。含元字符
//! （管道/重定向/子 shell/命令分隔）一律 .haomao（那些才需要整树击杀/进程组
//! 语义）。
//!
//! 边界（与 haomao 路径的差异，注释落档）：
//! - 快路径无沙箱（FR-7 不施加）、无整树击杀（无 pgid / kill -pgid，仅杀直接
//!   子进程）、无 pty（pipe 输出）。仅适用于"单次 fork/exec 即完成"的只读/短
//!   命令；会派生孙进程或需被整树击杀的命令走 .haomao。
//! - 直接子进程（bash）随实例死亡被 PDEATHSIG(SIGTERM) 带走（实例启动即设
//!   PR_SET_PDEATHSIG=SIGTERM，子进程继承）→ kill 实例后直接子进程无孤儿。
//!   孙进程（bash fork 出的）不在 PDEATHSIG 覆盖范围——已知限制，走 haomao
//!   才有整树击杀。

const std = @import("std");
const Io = std.Io;
const posix = std.posix;
const Child = std.process.Child;

pub const Path = enum { fast, haomao };

/// 快路径执行结果：与 haomao_driver.Result 同形（agent_loop.decide 不感知路径差异）。
pub const Result = struct {
    /// 合并的 stdout+stderr（a 分配；生命周期同调用方 allocator）。
    output: []const u8,
    /// 子进程退出码；被信号杀死 → 128+signo。
    code: u32,
    /// 执行期收到中断（已 TERM→KILL 击杀）。
    interrupted: bool = false,
};

pub const RunError = error{
    SpawnFailed,
    ReadFailed,
    OutOfMemory,
};

const MAX_OUT: usize = 1 << 20; // 1 MiB 上限：高频小命令输出有限，防内存膨胀
const POLL_TICK_MS: i32 = 50; // 排空轮询节拍（驱动超时/中断检查）
const KILL_GRACE_MS: u32 = 2000; // TERM→KILL 升级宽限（与 protocol.default_grace_ms 一致）

// 白名单：单次 fork/exec 即完成、无子进程、只读/短命令。
const WHITELIST = [_][]const u8{
    "ls", "cat", "head", "tail", "wc", "grep", "rg", "find", "file",
    "stat", "git", "echo", "printf", "test", "pwd", "which", "command",
};

/// 白名单成员判定（线性，白名单极短）。
fn isWhitelisted(base: []const u8) bool {
    for (WHITELIST) |w| {
        if (std.mem.eql(u8, base, w)) return true;
    }
    return false;
}

/// 取路径基名：`/usr/bin/ls` → `ls`；无 `/` 原样返回。
fn baseName(path: []const u8) []const u8 {
    var last_slash: ?usize = null;
    for (path, 0..) |c, i| {
        if (c == '/') last_slash = i;
    }
    if (last_slash) |l| {
        if (l + 1 < path.len) return path[l + 1 ..];
        return "";
    }
    return path;
}

/// 取 token 终点（不含 token 本身）：从 i 起的非空白连续段，返回结束下标。
fn tokenEnd(cmd: []const u8, start: usize) usize {
    var i = start;
    while (i < cmd.len and cmd[i] != ' ' and cmd[i] != '\t') i += 1;
    return i;
}

/// 是否 `A=1` 型 env 赋值 token：含 '='，且 '=' 之前无 '/'。
fn isEnvAssign(tok: []const u8) bool {
    for (tok, 0..) |c, i| {
        if (c == '=') {
            // '=' 之前不能出现 '/'（`x=/path` 不是赋值）。
            for (tok[0..i]) |p| {
                if (p == '/') return false;
            }
            return true;
        }
    }
    return false;
}

/// 选路判据：cmd 是否走快路径（纯函数，无副作用，可单测）。
/// 见模块头注释：默认 .haomao；首个有效 token 基名属白名单且无 shell 元字符 → .fast。
pub fn classify(cmd: []const u8) Path {
    // 含 shell 元字符 → 需要 haomao（整树击杀/进程组语义）。
    for (cmd) |c| {
        switch (c) {
            '|', '&', '>', '<', ';', '`', '$' => return .haomao,
            else => {},
        }
    }

    // 逐 token 扫描：跳过 `A=1` 型 env 赋值前缀，取首个命令 token（单词）。
    var i: usize = 0;
    while (i < cmd.len) {
        while (i < cmd.len and (cmd[i] == ' ' or cmd[i] == '\t')) i += 1;
        if (i >= cmd.len) return .haomao;
        const tok_end = tokenEnd(cmd, i);
        const tok = cmd[i..tok_end];
        i = tok_end;
        if (isEnvAssign(tok)) continue; // 跳过 env 赋值前缀
        // 首个命令 token（单词）：取基名比对白名单。
        return if (isWhitelisted(baseName(tok))) .fast else .haomao;
    }
    return .haomao;
}

/// 直接 fork+exec `bash -lc <cmd>` 执行（快路径）。
/// 合并 stdout+stderr、退出码（信号 → 128+signo）、中断标志——与
/// haomao_driver.runShell 同形（agent_loop.decide 不感知路径差异）。
///
/// 机制：poll 双 pipe（stdout/stderr）直到两者 EOF（bash 退出即关两端），
/// 期间按节拍检查超时/中断 → TERM→KILL 升级击杀（镜像 haomao driver 击杀逻辑）。
/// 直接子进程（bash）随实例死亡被 PDEATHSIG(SIGTERM) 带走（实例已设）→
/// kill 实例后无孤儿。
pub fn run(
    io: Io,
    a: std.mem.Allocator,
    cmd: []const u8,
    timeout_ms: u32,
    interrupt: ?*const std.atomic.Value(bool),
) RunError!Result {
    var child = std.process.spawn(io, .{
        .argv = &.{ "/bin/bash", "-lc", cmd },
        .stdin = .ignore,
        .stdout = .pipe,
        .stderr = .pipe,
    }) catch return error.SpawnFailed;

    var waited = false;
    // 收尸恰好一次：无论成败都 wait（防僵尸）。
    defer {
        if (!waited) _ = child.wait(io) catch {};
    }

    const out_file = child.stdout orelse return error.SpawnFailed;
    child.stdout = null;
    defer out_file.close(io);
    const err_file = child.stderr orelse return error.SpawnFailed;
    child.stderr = null;
    defer err_file.close(io);

    var out = std.ArrayList(u8).init(a);
    defer out.deinit();
    var buf: [4096]u8 = undefined;
    var eof = [_]bool{ false, false };
    var start = Io.Timestamp.now(io, .awake);
    var sig_term = false;
    var sig_kill = false;
    var term_at_ms: u32 = 0;

    while (true) {
        const elapsed_ms: u32 = @intCast(
            start.durationTo(Io.Timestamp.now(io, .awake)).toNanoseconds() / 1_000_000,
        );
        const trigger = (interrupt != null and interrupt.?.load(.seq_cst)) or (elapsed_ms >= timeout_ms);
        if (trigger) {
            if (!sig_term) {
                if (child.id) |pid| _ = posix.kill(pid, posix.SIG.TERM) catch {};
                sig_term = true;
                term_at_ms = elapsed_ms;
            }
            if (!sig_kill and elapsed_ms >= term_at_ms + KILL_GRACE_MS) {
                if (child.id) |pid| _ = posix.kill(pid, posix.SIG.KILL) catch {};
                sig_kill = true;
            }
        }

        var pfd = [2]posix.pollfd{
            .{ .fd = out_file.handle, .events = posix.POLL.IN, .revents = 0 },
            .{ .fd = err_file.handle, .events = posix.POLL.IN, .revents = 0 },
        };
        // poll 就地改写整个数组并返回就绪计数（就绪项不保证在前 n 个）：
        // 必须遍历全量 pfd 逐个检查 revents。
        _ = posix.poll(&pfd, POLL_TICK_MS) catch return error.ReadFailed;
        for (0..pfd.len) |i| {
            if (pfd[i].revents & (posix.POLL.IN | posix.POLL.HUP) == 0) continue;
            const file = if (i == 0) out_file else err_file;
            const got = file.readStreaming(io, &.{&buf}) catch break;
            if (got == 0) {
                eof[i] = true; // 该端 EOF（bash 退出/被击杀关端）
                continue;
            }
            if (out.items.len < MAX_OUT) {
                const take = @min(got, MAX_OUT - out.items.len);
                out.appendSlice(buf[0..take]) catch return error.OutOfMemory;
            }
        }
        if (eof[0] and eof[1]) break; // 两端 EOF → bash 已退出
    }

    const term = child.wait(io) catch .{ .unknown = 1 };
    waited = true;
    const code = switch (term) {
        .exited => |c| c,
        .signal => |s| 128 + @intFromEnum(s),
        .stopped => |s| 128 + @intFromEnum(s),
        .unknown => |u| u,
    };
    const owned = out.toOwnedSlice(a) catch return error.OutOfMemory;
    const interrupted = interrupt != null and interrupt.?.load(.seq_cst);
    return .{ .output = owned, .code = code, .interrupted = interrupted };
}

test "classify：只读命令 → fast" {
    try std.testing.expectEqual(Path.fast, classify("ls -la"));
    try std.testing.expectEqual(Path.fast, classify("cat /etc/hostname"));
    try std.testing.expectEqual(Path.fast, classify("echo hello"));
    try std.testing.expectEqual(Path.fast, classify("git status"));
    try std.testing.expectEqual(Path.fast, classify("git diff --stat"));
    try std.testing.expectEqual(Path.fast, classify("  pwd"));
}

test "classify：多词/路径/选项 → 基名判定" {
    try std.testing.expectEqual(Path.fast, classify("/usr/bin/ls"));
    try std.testing.expectEqual(Path.fast, classify("ls --help"));
    try std.testing.expectEqual(Path.fast, classify("F=1 ls")); // env 赋值前缀
    try std.testing.expectEqual(Path.fast, classify("A=1 B=2 grep foo bar"));
}

test "classify：shell 元字符 → haomao（需整树击杀/进程组）" {
    try std.testing.expectEqual(Path.haomao, classify("ls | wc -l"));
    try std.testing.expectEqual(Path.haomao, classify("echo hi > out.txt"));
    try std.testing.expectEqual(Path.haomao, classify("cat < in.txt"));
    try std.testing.expectEqual(Path.haomao, classify("ls && echo done"));
    try std.testing.expectEqual(Path.haomao, classify("ls; ls"));
    try std.testing.expectEqual(Path.haomao, classify("echo `date`"));
    try std.testing.expectEqual(Path.haomao, classify("echo $(date)"));
}

test "classify：未知/空/纯选项 → haomao（保守默认）" {
    try std.testing.expectEqual(Path.haomao, classify("npm test"));
    try std.testing.expectEqual(Path.haomao, classify("python3 -c 'print(1)'"));
    try std.testing.expectEqual(Path.haomao, classify(""));
    try std.testing.expectEqual(Path.haomao, classify("   "));
    try std.testing.expectEqual(Path.haomao, classify("-x"));
}
