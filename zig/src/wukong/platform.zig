// wukong 平台层——Linux 原始 syscall + 跨平台桩（架构设计 §13.2/13.3）
//
// Zig 0.16 的 std.posix 已剥离 socket/flock/setsid，改用 std.os.linux
// 原始 syscall（无条件可导入，跨编译目标下死 comptime 分支不做语义分析，
// 因此每函数以 `if (builtin.os.tag != .linux) return error.NotSupported;`
// 打桩，保证三平台可编译）。Linux 分支在非 Linux 目标上被编译期剔除。

const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const net = Io.net;

/// flock 操作码（std 未导出，取自 <asm-generic/fcntl.h>）
pub const LOCK_EX: i32 = 2;
pub const LOCK_NB: i32 = 4;
pub const LOCK_UN: i32 = 8;

/// PR_SET_PDEATHSIG（<linux/prctl.h>）：父进程死亡 → 内核向本进程发该信号。
pub const PR_SET_PDEATHSIG: i32 = 1;

/// struct ucred（getsockopt SO_PEERCRED 回填，12 字节）
pub const Ucred = extern struct {
    pid: i32,
    uid: u32,
    gid: u32,
};

/// 运行期路径三元组（§13.2：socket $XDG_RUNTIME_DIR/wukong.sock，
/// 回退 /tmp/wukong-<uid>/wukong.sock，目录 0700；锁文件挂同目录）。
pub const Paths = struct {
    dir: []u8,
    socket: []u8,
    lock: []u8,

    pub fn deinit(self: Paths, a: std.mem.Allocator) void {
        a.free(self.dir);
        a.free(self.socket);
        a.free(self.lock);
    }
};

/// 计算路径三元组。XDG_RUNTIME_DIR 缺失/为空 → /tmp/wukong-<euid>。
pub fn computePaths(a: std.mem.Allocator, env: *std.process.Environ.Map) !Paths {
    if (builtin.os.tag != .linux) return error.NotSupported;

    var dir: []u8 = undefined;
    var dir_owned = false;
    if (env.get("XDG_RUNTIME_DIR")) |xdg| {
        if (xdg.len > 0) {
            dir = try a.dupe(u8, xdg);
            dir_owned = true;
        }
    }
    if (!dir_owned) {
        dir = try std.fmt.allocPrint(a, "/tmp/wukong-{d}", .{std.os.linux.geteuid()});
    }
    errdefer a.free(dir);
    const socket = try std.fs.path.join(a, &.{ dir, "wukong.sock" });
    errdefer a.free(socket);
    const lock = try std.fs.path.join(a, &.{ dir, "wukong.sock.lock" });
    return .{ .dir = dir, .socket = socket, .lock = lock };
}

/// 确保运行目录存在（0700）。已存在（EXIST）视为成功。
pub fn ensureRuntimeDir(dir: []const u8) anyerror!void {
    if (builtin.os.tag != .linux) return error.NotSupported;
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const z = withZ(&buf, dir) orelse return error.NameTooLong;
    const rc = std.os.linux.mkdir(z, 0o700);
    switch (std.os.linux.errno(rc)) {
        .SUCCESS, .EXIST => {},
        else => |e| return errnoErr(e),
    }
}

/// 删除路径；不存在/失败静默（socket 清理属尽力而为）。
pub fn unlinkPath(path: []const u8) void {
    if (builtin.os.tag != .linux) return;
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const z = withZ(&buf, path) orelse return;
    _ = std.os.linux.unlink(z);
}

/// 本进程可执行文件绝对路径（/proc/self/exe）。
pub fn selfExePath(a: std.mem.Allocator) anyerror![]u8 {
    if (builtin.os.tag != .linux) return error.NotSupported;
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const rc = std.os.linux.readlinkat(
        std.os.linux.AT.FDCWD,
        "/proc/self/exe",
        &buf,
        buf.len,
    );
    switch (std.os.linux.errno(rc)) {
        .SUCCESS => {},
        else => |e| return errnoErr(e),
    }
    return a.dupe(u8, buf[0..rc]);
}

/// 定位同目录兄弟可执行文件（实例进程用它定位 haomao，M2.5 ③）。
/// 走 /proc/self/exe 真实路径而非 argv[0]：不依赖 PATH 与调用方 cwd。
/// 非 Linux 由 selfExePath 统一打桩返回 NotSupported。
pub fn siblingExePath(a: std.mem.Allocator, name: []const u8) anyerror![]u8 {
    const self = try selfExePath(a);
    defer a.free(self);
    const dir = std.fs.path.dirname(self) orelse return error.InvalidArgument;
    return std.fs.path.join(a, &.{ dir, name });
}

/// 新会话（setsid）：守护进程脱离控制终端与父进程进程组（§13.2 re-exec）。
pub fn detachSession() anyerror!void {
    if (builtin.os.tag != .linux) return error.NotSupported;
    const rc = std.os.linux.setsid();
    switch (std.os.linux.errno(rc)) {
        .SUCCESS => {},
        else => |e| return errnoErr(e),
    }
}

/// 排他非阻塞 flock（§13.2 单实例仲裁）。
pub fn flockExclusiveNb(fd: i32) anyerror!void {
    if (builtin.os.tag != .linux) return error.NotSupported;
    const rc = std.os.linux.flock(fd, LOCK_EX | LOCK_NB);
    switch (std.os.linux.errno(rc)) {
        .SUCCESS => {},
        else => |e| return errnoErr(e),
    }
}

/// 释放 flock。
pub fn flockRelease(fd: i32) void {
    if (builtin.os.tag != .linux) return;
    _ = std.os.linux.flock(fd, LOCK_UN);
}

/// 有效 uid（info_ok 与路径回退用）。
pub fn euid() u32 {
    if (builtin.os.tag != .linux) return 0;
    return std.os.linux.geteuid();
}

/// 本进程 pid。
pub fn pid() i64 {
    if (builtin.os.tag != .linux) return 0;
    return @intCast(std.os.linux.getpid());
}

/// 本进程的父进程 pid（§13.6：实例用它检测 PDEATHSIG 的 fork→prctl 竞态）。
pub fn ppid() i64 {
    if (builtin.os.tag != .linux) return 0;
    return @intCast(std.os.linux.getppid());
}

/// 设父进程死亡信号（Linux PDEATHSIG，§13.6）：父进程死亡（含 SIGKILL）时
/// 内核向本进程发 sig。实例启动时设 SIGTERM → daemon 死 → 实例走中断路径
/// 优雅收尾（加速兜底；写失败路径仍保底）。非 Linux 打桩 NotSupported。
pub fn setPdeathsig(sig: std.os.linux.SIG) anyerror!void {
    if (builtin.os.tag != .linux) return error.NotSupported;
    const rc = std.os.linux.prctl(PR_SET_PDEATHSIG, @intFromEnum(sig), 0, 0, 0);
    switch (std.os.linux.errno(rc)) {
        .SUCCESS => {},
        else => |e| return errnoErr(e),
    }
}

/// 对端（client）uid：SO_PEERCRED（§13.3 同 uid 鉴权）。
pub fn peerUid(fd: i32) anyerror!u32 {
    if (builtin.os.tag != .linux) return error.NotSupported;
    var cred: Ucred = undefined;
    var len: std.os.linux.socklen_t = @sizeOf(Ucred);
    const rc = std.os.linux.getsockopt(
        fd,
        std.os.linux.SOL.SOCKET,
        std.os.linux.SO.PEERCRED,
        @ptrCast(&cred),
        &len,
    );
    switch (std.os.linux.errno(rc)) {
        .SUCCESS => {},
        else => |e| return errnoErr(e),
    }
    return cred.uid;
}

/// 打开/创建追加写文件（O_APPEND|O_CLOEXEC 0600），返回 fd。日志用。
/// CLOEXEC：daemon 派生实例时不把日志 fd 泄入子进程（§13.4 fd 卫生）。
pub fn openAppend(path: []const u8) anyerror!i32 {
    if (builtin.os.tag != .linux) return error.NotSupported;
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const z = withZ(&buf, path) orelse return error.NameTooLong;
    const rc = std.os.linux.openat(
        std.os.linux.AT.FDCWD,
        z,
        .{ .ACCMODE = .WRONLY, .CREAT = true, .APPEND = true, .CLOEXEC = true },
        0o600,
    );
    switch (std.os.linux.errno(rc)) {
        .SUCCESS => return @intCast(rc),
        else => |e| return errnoErr(e),
    }
}

/// 打开/创建锁文件（O_CREAT|O_RDWR|O_CLOEXEC 0600），返回 fd。单实例仲裁用。
pub fn openLock(path: []const u8) anyerror!i32 {
    if (builtin.os.tag != .linux) return error.NotSupported;
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const z = withZ(&buf, path) orelse return error.NameTooLong;
    const rc = std.os.linux.openat(
        std.os.linux.AT.FDCWD,
        z,
        .{ .ACCMODE = .RDWR, .CREAT = true, .CLOEXEC = true },
        0o600,
    );
    switch (std.os.linux.errno(rc)) {
        .SUCCESS => return @intCast(rc),
        else => |e| return errnoErr(e),
    }
}

/// 关闭 fd（客户端收尾用）。
pub fn closeFd(fd: i32) void {
    if (builtin.os.tag != .linux) return;
    _ = std.os.linux.close(fd);
}

/// 创建 socketpair（SOCK.STREAM|SOCK.CLOEXEC，双端）。实例上行用：
/// 一端留 daemon（CLOEXEC 防泄漏给后续实例），另一端清 CLOEXEC 后随
/// fork+exec 继承给实例进程（§13.4）。
pub fn socketpair(fds: *[2]i32) anyerror!void {
    if (builtin.os.tag != .linux) return error.NotSupported;
    const rc = std.os.linux.socketpair(
        std.os.linux.AF.UNIX,
        std.os.linux.SOCK.STREAM | std.os.linux.SOCK.CLOEXEC,
        0,
        fds,
    );
    switch (std.os.linux.errno(rc)) {
        .SUCCESS => {},
        else => |e| return errnoErr(e),
    }
}

/// 清除 fd 的 CLOEXEC：该 fd 将随 exec 传给子进程（实例上行子端）。
pub fn clearCloexec(fd: i32) anyerror!void {
    if (builtin.os.tag != .linux) return error.NotSupported;
    const rc = std.os.linux.fcntl(fd, std.os.linux.F.SETFD, 0);
    switch (std.os.linux.errno(rc)) {
        .SUCCESS => {},
        else => |e| return errnoErr(e),
    }
}

/// 向进程发信号（task_kill 走 SIGTERM，避开跨线程关共享 fd 的竞态）。
pub fn killPid(target_pid: i64, sig: std.os.linux.SIG) anyerror!void {
    if (builtin.os.tag != .linux) return error.NotSupported;
    const rc = std.os.linux.kill(@intCast(target_pid), sig);
    switch (std.os.linux.errno(rc)) {
        .SUCCESS => {},
        else => |e| return errnoErr(e),
    }
}

/// 静默连接 Unix 域 socket：daemon 未就绪时 connect 得 ECONNREFUSED/ENOENT，
/// 而 std.Io 的 netConnectUnix 把这类 errno 当"意外"打栈回溯（客户端轮询时会
/// 刷屏，见 Io/Threaded.zig posixConnectUnix 的 else 分支）。这里用裸 syscall
/// 自己连：失败一律静默返回 null，成功把 fd 包装成 net.Stream 交给 io
/// Reader/Writer 使用（与 std.Io 连接产物同形态，netClose 只关 fd 无登记）。
pub fn connectUnix(io: Io, path: []const u8) ?net.Stream {
    if (builtin.os.tag != .linux) {
        // 非 Linux：退回 std.Io 连接（可能打印栈回溯，暂接受）
        const ua = net.UnixAddress.init(path) catch return null;
        return ua.connect(io) catch null;
    }
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    const z = withZ(&pb, path) orelse return null;
    const fd_raw = std.os.linux.socket(
        std.os.linux.AF.UNIX,
        std.os.linux.SOCK.STREAM | std.os.linux.SOCK.CLOEXEC,
        0,
    );
    const fd: i32 = switch (std.os.linux.errno(fd_raw)) {
        .SUCCESS => @intCast(fd_raw),
        else => return null,
    };
    errdefer closeFd(fd);
    var sa: std.os.linux.sockaddr.un = .{ .family = std.os.linux.AF.UNIX, .path = undefined };
    @memset(&sa.path, 0);
    @memcpy(sa.path[0..z.len], z);
    const addr_len: std.os.linux.socklen_t =
        @intCast(@offsetOf(std.os.linux.sockaddr.un, "path") + z.len + 1);
    const rc = std.os.linux.connect(fd, @ptrCast(&sa), addr_len);
    switch (std.os.linux.errno(rc)) {
        .SUCCESS => {},
        // 未就绪/权限/其他失败 → 静默"不可达"，由调用方重试或放弃
        else => return null,
    }
    return .{ .socket = .{ .handle = fd, .address = .{ .ip4 = .loopback(0) } } };
}

/// 原始写入（单次 write；fd 由调用方管理）。日志用，非 Linux 空操作。
pub fn writeAll(fd: i32, data: []const u8) void {
    if (builtin.os.tag != .linux) return;
    _ = std.os.linux.write(fd, data.ptr, data.len);
}

/// 原始 syscall 的错误码 → anyerror（Linux 分支专用；非 Linux 不被引用）。
fn errnoErr(e: std.os.linux.E) anyerror {
    return switch (e) {
        .PERM => error.PermissionDenied,
        .ACCES => error.AccessDenied,
        .NOENT => error.FileNotFound,
        .EXIST => error.PathAlreadyExists,
        .NOTDIR => error.NotDir,
        .INVAL => error.InvalidArgument,
        .NAMETOOLONG => error.NameTooLong,
        .NFILE => error.SystemFdQuotaExceeded,
        .MFILE => error.ProcessFdQuotaExceeded,
        .ADDRINUSE => error.AddressInUse,
        .CONNREFUSED => error.ConnectionRefused,
        .CONNRESET => error.ConnectionResetByPeer,
        .NOTCONN => error.SocketNotConnected,
        .TIMEDOUT => error.ConnectionTimedOut,
        .AGAIN => error.WouldBlock,
        .NOMEM => error.OutOfMemory,
        else => error.Unexpected,
    };
}

/// []u8 → 栈上 [:0]u8（原始 syscall 需要哨兵结尾）。缓冲区由调用方提供。
fn withZ(buf: *[std.fs.max_path_bytes]u8, s: []const u8) ?[:0]u8 {
    if (s.len + 1 > buf.len) return null;
    @memcpy(buf[0..s.len], s);
    buf[s.len] = 0;
    return buf[0..s.len :0];
}
