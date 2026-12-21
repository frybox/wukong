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

/// 运行期路径（§13.2：socket $XDG_RUNTIME_DIR/wukong.sock，回退
/// /tmp/wukong-<uid>/wukong.sock，目录 0700；锁文件挂同目录；houtou端口
/// 文件 <dir>/houtou.port 供动态端口学习（本 runtime 内部状态记录，非外部
/// 引擎发现机制），FR-2）。
pub const Paths = struct {
    dir: []u8,
    socket: []u8,
    lock: []u8,
    houtou_port: []u8,

    pub fn deinit(self: Paths, a: std.mem.Allocator) void {
        a.free(self.dir);
        a.free(self.socket);
        a.free(self.lock);
        a.free(self.houtou_port);
    }
};

/// 计算路径集合。XDG_RUNTIME_DIR 缺失/为空 → /tmp/wukong-<euid>。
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
    errdefer a.free(lock);
    const houtou_port = try std.fs.path.join(a, &.{ dir, "houtou.port" });
    return .{ .dir = dir, .socket = socket, .lock = lock, .houtou_port = houtou_port };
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

/// 整读文件（会话台账启动恢复用，M5）。上限 max 防御；不存在 → FileNotFound。
/// 原始 syscall 实现（与 openAppend/readPortFile 同风格，避开 std.Io 打点）。
pub fn readFileAlloc(a: std.mem.Allocator, path: []const u8, max: usize) ![]u8 {
    if (builtin.os.tag != .linux) return error.NotSupported;
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    const z = withZ(&pb, path) orelse return error.NameTooLong;
    const raw = std.os.linux.openat(
        std.os.linux.AT.FDCWD,
        z,
        .{ .ACCMODE = .RDONLY, .CLOEXEC = true },
        0,
    );
    const fd: i32 = switch (std.os.linux.errno(raw)) {
        .SUCCESS => @intCast(raw),
        else => |e| return errnoErr(e),
    };
    defer closeFd(fd);
    var out = try a.alloc(u8, @min(4096, max));
    var total: usize = 0;
    while (true) {
        if (total == out.len) {
            if (out.len == max) return error.StreamTooLong;
            out = try a.realloc(out, @min(out.len * 2, max));
        }
        const rc = std.os.linux.read(fd, out.ptr + total, out.len - total);
        switch (std.os.linux.errno(rc)) {
            .SUCCESS => {
                if (rc == 0) break; // EOF
                total += rc;
            },
            .INTR => continue,
            else => |e| return errnoErr(e),
        }
    }
    return a.realloc(out, total);
}

/// 文件是否存在（access F_OK）。houtou端口文件校验锁定用（FR-2）。
pub fn fileExists(path: []const u8) bool {
    if (builtin.os.tag != .linux) return false;
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const z = withZ(&buf, path) orelse return false;
    const rc = std.os.linux.access(z, 0);
    return std.os.linux.errno(rc) == .SUCCESS;
}

/// 读取端口文件 → 端口号（houtou动态端口学习（本 runtime 内部状态记录，非外部
/// 引擎发现机制）：<dir>/houtou.port，FR-2）。内容为十进制端口 + 可选空白；
/// 缺失/非法/0 → InvalidArgument。
pub fn readPortFile(path: []const u8) anyerror!u16 {
    if (builtin.os.tag != .linux) return error.NotSupported;
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    const z = withZ(&pb, path) orelse return error.NameTooLong;
    const raw = std.os.linux.openat(std.os.linux.AT.FDCWD, z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    const fd: i32 = switch (std.os.linux.errno(raw)) {
        .SUCCESS => @intCast(raw),
        else => |e| return errnoErr(e),
    };
    defer closeFd(fd);
    var buf: [32]u8 = undefined;
    const n = std.os.linux.read(fd, &buf, buf.len);
    switch (std.os.linux.errno(n)) {
        .SUCCESS => {},
        else => |e| return errnoErr(e),
    }
    const text = std.mem.trim(u8, buf[0..n], " \t\r\n");
    if (text.len == 0) return error.InvalidArgument;
    const port = std.fmt.parseInt(u16, text, 10) catch return error.InvalidArgument;
    if (port == 0) return error.InvalidArgument;
    return port;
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

/// 打开/创建截断写文件（O_TRUNC|O_CREAT|O_WRONLY|O_CLOEXEC 0600），返回 fd。
/// 环境台账 env.toml 首启写入用（探测后稳定，非追加）。
pub fn openTruncate(path: []const u8) anyerror!i32 {
    if (builtin.os.tag != .linux) return error.NotSupported;
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const z = withZ(&buf, path) orelse return error.NameTooLong;
    const rc = std.os.linux.openat(
        std.os.linux.AT.FDCWD,
        z,
        .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .CLOEXEC = true },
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

/// 重设 fd 的 CLOEXEC（M5 继承 fd 收敛）：实例拿到上行 fd 后立即重设，
/// 使该 fd 不再随 exec 泄漏给 haomao→bash→命令整棵树（守护 EOF 判定：
/// 实例死亡即上行 EOF，不依赖后代进程逐个退场）。
pub fn setCloexec(fd: i32) anyerror!void {
    if (builtin.os.tag != .linux) return error.NotSupported;
    const rc = std.os.linux.fcntl(fd, std.os.linux.F.SETFD, 1);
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

/// 监听 Unix 域 socket 并设为非阻塞，返回 listener fd（§13.5 单线程事件循环
/// 用：accept 在每轮 I/O 批次内以 O_NONBLOCK 轮询，无需 accept 线程）。
/// 返回的 fd 不做任何引擎登记，由 daemon 以 closeFd 直管（与 connectUnix
/// 同源：裸 syscall 产物与 std.Io 互不干扰）。
pub fn listenUnix(path: []const u8, backlog: u32) anyerror!i32 {
    if (builtin.os.tag != .linux) return error.NotSupported;
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    const z = withZ(&pb, path) orelse return error.NameTooLong;
    const raw = std.os.linux.socket(
        std.os.linux.AF.UNIX,
        std.os.linux.SOCK.STREAM | std.os.linux.SOCK.CLOEXEC,
        0,
    );
    const fd: i32 = switch (std.os.linux.errno(raw)) {
        .SUCCESS => @intCast(raw),
        else => |e| return errnoErr(e),
    };
    errdefer closeFd(fd);
    var sa: std.os.linux.sockaddr.un = .{ .family = std.os.linux.AF.UNIX, .path = undefined };
    @memset(&sa.path, 0);
    @memcpy(sa.path[0..z.len], z);
    const addr_len: std.os.linux.socklen_t =
        @intCast(@offsetOf(std.os.linux.sockaddr.un, "path") + z.len + 1);
    switch (std.os.linux.errno(std.os.linux.bind(fd, @ptrCast(&sa), addr_len))) {
        .SUCCESS => {},
        else => |e| return errnoErr(e),
    }
    switch (std.os.linux.errno(std.os.linux.listen(fd, backlog))) {
        .SUCCESS => {},
        else => |e| return errnoErr(e),
    }
    try setNonblock(fd);
    return fd;
}

/// 设置 fd 非阻塞（fcntl F_GETFL/F_SETFL）。
pub fn setNonblock(fd: i32) anyerror!void {
    if (builtin.os.tag != .linux) return error.NotSupported;
    const fl = std.os.linux.fcntl(fd, std.os.linux.F.GETFL, 0);
    switch (std.os.linux.errno(fl)) {
        .SUCCESS => {},
        else => |e| return errnoErr(e),
    }
    var o: std.os.linux.O = @bitCast(@as(u32, @intCast(fl)));
    o.NONBLOCK = true;
    const rc = std.os.linux.fcntl(fd, std.os.linux.F.SETFL, @intCast(@as(u32, @bitCast(o))));
    switch (std.os.linux.errno(rc)) {
        .SUCCESS => {},
        else => |e| return errnoErr(e),
    }
}

/// 非阻塞 accept4，成功返回 net.Stream（与 connectUnix 同形态）。无待接入
/// 连接/错误 → null（事件循环靠 EAGAIN 判断本轮 accept 完毕）。
/// 注意：accept4 的 flags 只接受 SOCK_CLOEXEC|SOCK_NONBLOCK（不含 SOCK_STREAM；
/// 类型在 socket() 时已定，带上 SOCK_STREAM 会被内核以 EINVAL 拒绝）。
pub fn acceptNb(fd: i32) ?net.Stream {
    if (builtin.os.tag != .linux) return null;
    const rc = std.os.linux.accept4(
        fd,
        null,
        null,
        @as(u32, std.os.linux.SOCK.CLOEXEC) |
            @as(u32, std.os.linux.SOCK.NONBLOCK),
    );
    switch (std.os.linux.errno(rc)) {
        .SUCCESS => {},
        else => return null,
    }
    return .{ .socket = .{ .handle = @intCast(rc), .address = .{ .ip4 = .loopback(0) } } };
}

/// 原始单次读取结果（事件循环逐连接消费，O_NONBLOCK）。
pub const ReadResult = union(enum) {
    data: usize,
    again,
    eof,
    err,
};

/// 非阻塞 read（单次）。EOF（rc==0）与 EAGAIN 显式区分；其余 errno → err。
pub fn readNb(fd: i32, buf: []u8) ReadResult {
    if (builtin.os.tag != .linux) return .err;
    const rc = std.os.linux.read(fd, buf.ptr, buf.len);
    switch (std.os.linux.errno(rc)) {
        .SUCCESS => {
            if (rc == 0) return .eof;
            return .{ .data = rc };
        },
        .AGAIN => return .again,
        else => return .err,
    }
}

/// 原始单次写入结果。
pub const WriteResult = union(enum) {
    written: usize,
    again,
    err,
};

/// 非阻塞 write（单次）。EAGAIN → again（事件循环把剩余数据留到下一轮，
/// 由 POLL.OUT 唤醒继续排空）；其余 errno → err。
pub fn writeNb(fd: i32, data: []const u8) WriteResult {
    if (builtin.os.tag != .linux) return .err;
    const rc = std.os.linux.write(fd, data.ptr, data.len);
    switch (std.os.linux.errno(rc)) {
        .SUCCESS => return .{ .written = rc },
        .AGAIN => return .again,
        else => return .err,
    }
}

/// 非阻塞收尸（waitpid W.NOHANG）：子进程未退出 → null；已退出 → 退出码
/// （signal 死亡折算 128+signo，与 shell 惯例一致）。ECHILD → null。
pub fn reapNb(target_pid: i64) ?u32 {
    if (builtin.os.tag != .linux) return null;
    var status: i32 = 0; // 0.17: waitpid/wait4 的 status 由 u32 改 i32
    const rc = std.os.linux.waitpid(@intCast(target_pid), &status, std.os.linux.W.NOHANG);
    switch (std.os.linux.errno(rc)) {
        .SUCCESS => {},
        // ECHILD（子进程已被 reap / 不存在）按未退出处理，避免死循环
        else => return null,
    }
    if (rc == 0) return null; // 仍存活
    const st: u32 = @bitCast(status); // W.* 宏入参仍为 u32
    if (std.os.linux.W.IFEXITED(st)) return std.os.linux.W.EXITSTATUS(st);
    if (std.os.linux.W.IFSIGNALED(st)) {
        return 128 + @as(u32, @intFromEnum(std.os.linux.W.TERMSIG(st)));
    }
    return null;
}

/// 资源记账收尸结果（阶段 4：wait4/rusage 采集 CPU/RSS/墙钟与退出码）。
pub const ReapResult = struct {
    /// 退出码：正常退出 → 退出码；signal 死亡 → 128+signo（与 shell 惯例一致）。
    code: u32,
    /// 累计 CPU 时间（用户+系统，毫秒）。
    cpu_ms: u64,
    /// 峰值常驻内存（KB，Linux maxrss 口径）。
    rss_kb: u64,
};

/// 带资源记账的非阻塞收尸（wait4 W.NOHANG + rusage）：语义同 reapNb，
/// 额外回填已回收进程的 CPU（utime+stime）/峰值 RSS（maxrss，KB）。非 Linux
/// → null。CPU 换算：timeval{sec,usec} → 微秒 → 毫秒。
pub fn reapNbRusage(target_pid: i64) ?ReapResult {
    if (builtin.os.tag != .linux) return null;
    var status: i32 = 0; // 0.17: wait4 的 status 由 u32 改 i32
    var usage: std.os.linux.rusage = undefined;
    const rc = std.os.linux.wait4(@intCast(target_pid), &status, std.os.linux.W.NOHANG, &usage);
    switch (std.os.linux.errno(rc)) {
        .SUCCESS => {},
        else => return null, // ECHILD（已 reap / 不存在）按未退出处理
    }
    if (rc == 0) return null; // 仍存活
    const st: u32 = @bitCast(status); // W.* 宏入参仍为 u32
    const code: u32 = if (std.os.linux.W.IFEXITED(st))
        std.os.linux.W.EXITSTATUS(st)
    else if (std.os.linux.W.IFSIGNALED(st))
        128 + @as(u32, @intFromEnum(std.os.linux.W.TERMSIG(st)))
    else
        return null;
    const utime_us = @as(i64, usage.utime.sec) * 1_000_000 + usage.utime.usec;
    const stime_us = @as(i64, usage.stime.sec) * 1_000_000 + usage.stime.usec;
    const cpu_ms = @as(u64, @intCast(@max(@as(i64, 0), @divTrunc(utime_us + stime_us, 1_000))));
    const rss_kb: u64 = if (usage.maxrss >= 0) @intCast(usage.maxrss) else 0;
    return .{ .code = code, .cpu_ms = cpu_ms, .rss_kb = rss_kb };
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
