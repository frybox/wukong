// haomao 终端语义（FR-5.2 / M2.5 PTY opt-in）：execute 帧的 pty 字段 → 建 pty，
// 子进程 stdio 接从设备（slave），master 由 haomao 持有——drain 读 master →
// output 帧、stdin 帧写 master、resize 帧 → TIOCSWINSZ。
//
// 约束（设计决策，见 docs/架构设计.md §13.4）：std.process.SpawnOptions 无
// ctty 概念，故不做会话首领/控制终端绑定——pty 仅作数据面（子进程 isatty
// 为真、TIOCGWINSZ 可读），SIGWINCH/前台进程组等完整终端语义不提供；击杀
// 仍走既有进程组树击杀（executor §8.3），不依赖关 master 触发 SIGHUP。

const std = @import("std");
const builtin = @import("builtin");
const posix = std.posix;
const linux = std.os.linux;

pub const default_cols: u16 = 80;
pub const default_rows: u16 = 24;

/// 终端窗口尺寸（协议 pty 对象：cols/rows，缺省 80×24）。
pub const Size = struct {
    cols: u16 = default_cols,
    rows: u16 = default_rows,
};

pub const Error = error{
    NotSupported,
    OpenFailed,
    IoctlFailed,
    PathTooLong,
} || posix.OpenError;

pub const Pty = struct {
    master: posix.fd_t,
    slave: posix.fd_t,

    pub fn close(p: *Pty) void {
        if (p.slave != -1) _ = linux.close(p.slave);
        if (p.master != -1) _ = linux.close(p.master);
        p.master = -1;
        p.slave = -1;
    }

    /// TIOCSWINSZ：resize 帧落 master；子进程侧 TIOCGWINSZ 随之可见。
    pub fn setSize(p: *Pty, size: Size) Error!void {
        if (builtin.os.tag != .linux) return error.NotSupported;
        var ws: posix.winsize = .{
            .row = size.rows,
            .col = size.cols,
            .xpixel = 0,
            .ypixel = 0,
        };
        const rc = linux.ioctl(p.master, linux.T.IOCSWINSZ, @intFromPtr(&ws));
        if (posix.errno(rc) != .SUCCESS) return error.IoctlFailed;
    }

    /// TIOCGWINSZ：取当前尺寸（e2e/单测校验用）。
    pub fn getSize(p: *Pty) Error!Size {
        if (builtin.os.tag != .linux) return error.NotSupported;
        var ws: posix.winsize = undefined;
        const rc = linux.ioctl(p.slave, linux.T.IOCGWINSZ, @intFromPtr(&ws));
        if (posix.errno(rc) != .SUCCESS) return error.IoctlFailed;
        return .{ .cols = ws.col, .rows = ws.row };
    }
};

/// 建 pty（Linux）：open /dev/ptmx → TIOCSPTLCK 解锁 → TIOCGPTN 取号 →
/// open /dev/pts/<n>（从设备）→ TIOCSWINSZ 初值。master/slave 均带 CLOEXEC：
/// slave 经 spawn 的 dup2 递给子进程（dup2 清目标 fd 的 CLOEXEC），master 不
/// 泄入子进程；父进程侧副本在 run() 内 spawn 后关闭。
pub fn open(size: Size) Error!Pty {
    if (builtin.os.tag != .linux) return error.NotSupported;
    const master = try posix.openat(
        posix.AT.FDCWD,
        "/dev/ptmx",
        .{ .ACCMODE = .RDWR, .NOCTTY = true, .CLOEXEC = true },
        0,
    );
    errdefer _ = linux.close(master);

    // unlockpt：TIOCSPTLCK arg = &0（关锁）。
    var unlock: c_int = 0;
    if (posix.errno(linux.ioctl(master, linux.T.IOCSPTLCK, @intFromPtr(&unlock))) != .SUCCESS)
        return error.IoctlFailed;

    // ptsname：TIOCGPTN 取 pty 号 → /dev/pts/<n>。
    var ptn: u32 = 0;
    if (posix.errno(linux.ioctl(master, linux.T.IOCGPTN, @intFromPtr(&ptn))) != .SUCCESS)
        return error.IoctlFailed;
    var pathbuf: [64]u8 = undefined;
    const path = std.fmt.bufPrint(&pathbuf, "/dev/pts/{d}", .{ptn}) catch return error.PathTooLong;
    const slave = try posix.openat(
        posix.AT.FDCWD,
        path,
        .{ .ACCMODE = .RDWR, .NOCTTY = true, .CLOEXEC = true },
        0,
    );
    errdefer _ = linux.close(slave);

    var p: Pty = .{ .master = master, .slave = slave };
    try p.setSize(size);
    return p;
}

// ============================================================
// 测试（Linux）：open→setSize→getSize 往返；CLOEXEC/从设备语义
// ============================================================

const testing = std.testing;

test "pty：open + setSize/getSize 往返" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    var p = try open(.{ .cols = 132, .rows = 43 });
    defer p.close();
    try testing.expectEqual(@as(u16, 132), (try p.getSize()).cols);
    try testing.expectEqual(@as(u16, 43), (try p.getSize()).rows);

    try p.setSize(.{ .cols = 200, .rows = 50 });
    const s = try p.getSize();
    try testing.expectEqual(@as(u16, 200), s.cols);
    try testing.expectEqual(@as(u16, 50), s.rows);
}

test "pty：master/slave 带 CLOEXEC（exec 不泄入子进程）" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    var p = try open(.{});
    defer p.close();
    const fl = linux.fcntl(p.slave, linux.F.GETFD, 0);
    try testing.expect(posix.errno(fl) == .SUCCESS);
    try testing.expect(fl & linux.FD_CLOEXEC != 0);
    const mfl = linux.fcntl(p.master, linux.F.GETFD, 0);
    try testing.expect(posix.errno(mfl) == .SUCCESS);
    try testing.expect(mfl & linux.FD_CLOEXEC != 0);
}
