const std = @import("std");
const builtin = @import("builtin");
const bc = @import("bytecode.zig");
const compiler = @import("compiler.zig");
const data_types = @import("data_types.zig");
const entrypoints = @import("entry.zig");
const Verify = @import("verify.zig").Verify;
const packages = @import("packages.zig");
const vm = @import("vm.zig");
const Dir = std.Io.Dir;
const File = std.Io.File;
const Allocator = std.mem.Allocator;
const Text = []const u8;

/// 宿主把标准输出、标准错误和环境变量暴露给 VM；VM 不直接接触文件描述符。
const max_write_bytes: usize = 1 << 20;
const max_total_write_bytes: usize = 16 << 20;
const max_env_name: usize = 4096;
const max_env_value: usize = 64 << 10;
const max_file_bytes: usize = 8 << 20;
const max_dir_entries: usize = 4096;
const max_proc_program: usize = 4096;
const max_proc_args: usize = 64;
const max_proc_arg_bytes: usize = 64 << 10;
const max_proc_input: usize = 1 << 20;
const max_proc_output: usize = 1 << 20;
const max_proc_env: usize = 64;
const max_proc_env_bytes: usize = 64 << 10;
const max_proc_handles: usize = 64;
/// 单次流式读取的最长等待。没有数据时返回空切片，而不是伪造 EOF。
const proc_read_window_ns: i96 = 100 * std.time.ns_per_ms;
const default_proc_timeout_ns: i96 = 30 * std.time.ns_per_s;
const max_proc_timeout_ns: i96 = 300 * std.time.ns_per_s;
const max_net_host: usize = 4096;
const max_net_io: usize = 1 << 20;
const max_net_total: usize = 64 << 20;
const max_net_handles: usize = 256;
const default_net_timeout_ns: i96 = 30 * std.time.ns_per_s;
const max_net_timeout_ns: i96 = 300 * std.time.ns_per_s;

/// openat2 的解析标志：禁止绝对路径、`..` 逃逸和 magic link。
const resolve_beneath: u64 = 0x08;
const resolve_no_magiclinks: u64 = 0x02;

const OpenHow = extern struct {
    flags: u64,
    mode: u64,
    resolve: u64,
};

/// 原始 syscall 返回的错误码不能交给 std.c.errno（它只识别 -1）。
fn linuxErrno(rc: usize) std.os.linux.E {
    const signed: isize = @bitCast(rc);
    return @fromBackingInt(@intCast(if (signed > -4096 and signed < 0) -signed else 0));
}

/// 在 root 目录下打开路径。Linux 使用 openat2(RESOLVE_BENEATH)，把路径解析
/// 交给内核，消除 realpath 与 open 之间的符号链接竞态。不支持的平台或内核
/// 返回 Unsupported，调用方按 Denied 处理，不回退到无隔离的路径检查。
fn openBeneath(dir: Dir, path: []const u8, flags: std.posix.O, mode: std.posix.mode_t) !File {
    if (builtin.os.tag != .linux) return error.Unsupported;
    var buffer: [std.posix.PATH_MAX]u8 = undefined;
    if (path.len >= buffer.len) return error.NameTooLong;
    @memcpy(buffer[0..path.len], path);
    buffer[path.len] = 0;
    const how = OpenHow{
        .flags = @as(u32, @bitCast(flags)),
        .mode = mode,
        .resolve = resolve_beneath | resolve_no_magiclinks,
    };
    const rc = std.os.linux.syscall4(
        .openat2,
        @as(usize, @as(u32, @bitCast(dir.handle))),
        @intFromPtr(&buffer),
        @intFromPtr(&how),
        @sizeOf(OpenHow),
    );
    return switch (linuxErrno(rc)) {
        .SUCCESS => .{ .handle = @intCast(rc), .flags = .{ .nonblocking = false } },
        .ACCES, .PERM, .XDEV, .LOOP, .DOTDOT => error.AccessDenied,
        .NOENT => error.FileNotFound,
        .NOTDIR => error.NotDir,
        .ISDIR => error.IsDir,
        .NAMETOOLONG => error.NameTooLong,
        .INVAL => error.InvalidPath,
        .NOSYS => error.Unsupported,
        .MFILE => error.ProcessFdQuotaExceeded,
        .NFILE => error.SystemFdQuotaExceeded,
        .NOMEM => error.SystemResources,
        else => error.Unexpected,
    };
}

const SplitPath = struct { parent: []const u8, base: []const u8 };

/// 删除和重命名需要父目录 fd：先把父目录安全打开，再对单个文件名调用 *at。
fn splitSandboxPath(path: []const u8) ?SplitPath {
    if (std.mem.eql(u8, path, ".")) return null;
    const parent = std.fs.path.dirname(path) orelse ".";
    const base = std.fs.path.basename(path);
    if (base.len == 0 or std.mem.eql(u8, base, ".") or std.mem.eql(u8, base, "..")) return null;
    return .{ .parent = parent, .base = base };
}

/// 标准输入作为读取能力接入 ReadGrant；EOF 映射为 EndOfInput。
const StdinReader = struct {
    io: std.Io,

    fn read(context: *anyopaque) vm.ReadResult {
        const self: *StdinReader = @ptrCast(@alignCast(context));
        var buffer: [1]u8 = undefined;
        const n = File.stdin().readStreaming(self.io, &.{&buffer}) catch |err| switch (err) {
            error.EndOfStream => return .{ .err = .EndOfInput },
            else => return .{ .err = .Io },
        };
        if (n == 0) return .{ .err = .EndOfInput };
        return .{ .ok = buffer[0] };
    }
};

/// 流式进程保留子进程和三条管道；term 缓存已经回收的退出状态。
const ProcStream = struct {
    child: std.process.Child,
    term: ?vm.ProcTerm = null,
};

/// 宿主把标准输出、标准错误和环境变量暴露给 VM；VM 不直接接触文件描述符。
const HostContext = struct {
    io: std.Io,
    env: *const std.process.Environ.Map,
    args: []const []const u8 = &.{},
    a: Allocator,
    root: Dir,
    root_abs: []const u8,
    audit: ?File = null,
    written: usize = 0,
    audit_failed: bool = false,
    proc_timeout_ns: i96 = default_proc_timeout_ns,
    net_timeout_ns: i96 = default_net_timeout_ns,
    conns: std.AutoHashMapUnmanaged(u32, std.Io.net.Stream) = .empty,
    listeners: std.AutoHashMapUnmanaged(u32, std.Io.net.Server) = .empty,
    procs: std.AutoHashMapUnmanaged(u32, ProcStream) = .empty,
    next_net_handle: u32 = 1,
    next_proc_handle: u32 = 1,
    net_read_bytes: usize = 0,
    net_written_bytes: usize = 0,
    /// 非空时只允许名单里的工具；空表示允许清单里声明的全部工具。
    allow_tools: []const []const u8 = &.{},
    /// 非空时只允许名单里的可执行文件（完整路径或 basename）。
    allow_programs: []const []const u8 = &.{},
    /// 非空时只允许名单里的网络主机（DNS 名或 IP 字面量）。
    allow_hosts: []const []const u8 = &.{},
    /// 非空时只允许读取名单里的环境变量。
    allow_env: []const []const u8 = &.{},
    /// 可选：子进程运行用户/组。仅在宿主有权限时生效。
    proc_uid: ?std.posix.uid_t = null,
    proc_gid: ?std.posix.gid_t = null,
    /// 猴头用来关联模型事件与如意审计事件的追踪号。
    trace_id: []const u8 = "",
    /// 审计事件序号，从 1 开始连续递增，replay 用它检查日志完整性。
    seq: u64 = 0,
    /// 非空时 random_u64 使用 SplitMix64 序列，便于回放。
    seed: ?u64 = null,
    rng_state: u64 = 0,
    /// 非空时两个时钟都返回该固定值，截止时间因此不推进。
    fixed_clock_ns: ?u64 = null,

    /// 只记录能力名、参数长度和哈希，不把参数原文写入日志。
    fn auditEvent(self: *HostContext, cap: []const u8, arg: []const u8, ok: bool, start: i96) void {
        const file = self.audit orelse return;
        const end = std.Io.Clock.awake.now(self.io).nanoseconds;
        const elapsed = std.math.cast(u64, end - start) orelse std.math.maxInt(u64);
        self.seq += 1;
        var buffer: [384]u8 = undefined;
        const line = if (self.trace_id.len > 0)
            std.fmt.bufPrint(&buffer, "{{\"trace\":\"{s}\",\"seq\":{d},\"cap\":\"{s}\",\"arg_bytes\":{d},\"arg_hash\":\"{x:0>16}\",\"ok\":{s},\"ns\":{d}}}\n", .{
                self.trace_id,
                self.seq,
                cap,
                arg.len,
                std.hash.Wyhash.hash(0, arg),
                if (ok) "true" else "false",
                elapsed,
            }) catch return
        else
            std.fmt.bufPrint(&buffer, "{{\"seq\":{d},\"cap\":\"{s}\",\"arg_bytes\":{d},\"arg_hash\":\"{x:0>16}\",\"ok\":{s},\"ns\":{d}}}\n", .{
                self.seq,
                cap,
                arg.len,
                std.hash.Wyhash.hash(0, arg),
                if (ok) "true" else "false",
                elapsed,
            }) catch return;
        file.writeStreamingAll(self.io, line) catch {
            self.audit_failed = true;
        };
    }

    fn toolAllowed(self: *HostContext, name: []const u8) bool {
        if (self.allow_tools.len == 0) return true;
        for (self.allow_tools) |allowed| if (std.mem.eql(u8, allowed, name)) return true;
        return false;
    }

    fn programAllowed(self: *HostContext, program: []const u8) bool {
        if (self.allow_programs.len == 0) return true;
        const base = std.fs.path.basename(program);
        for (self.allow_programs) |allowed| {
            if (std.mem.eql(u8, allowed, program) or std.mem.eql(u8, allowed, base)) return true;
        }
        return false;
    }

    fn hostAllowed(self: *HostContext, host: []const u8) bool {
        if (self.allow_hosts.len == 0) return true;
        for (self.allow_hosts) |allowed| if (std.ascii.eqlIgnoreCase(allowed, host)) return true;
        return false;
    }

    fn envAllowed(self: *HostContext, name: []const u8) bool {
        if (self.allow_env.len == 0) return true;
        for (self.allow_env) |allowed| if (std.mem.eql(u8, allowed, name)) return true;
        return false;
    }

    /// 工具授权与审计。begin 的返回值决定 VM 是否继续，end 只记录结果。
    fn toolEvent(context: *anyopaque, event: vm.ToolEvent) vm.ToolDecision {
        const self: *HostContext = @ptrCast(@alignCast(context));
        const start = std.Io.Clock.awake.now(self.io).nanoseconds;
        const allowed = self.toolAllowed(event.name);
        const ok = if (event.phase == .begin) allowed and event.ok else event.ok;
        if (self.audit) |file| {
            const elapsed = if (event.phase == .end)
                event.elapsed_ns
            else
                std.math.cast(u64, std.Io.Clock.awake.now(self.io).nanoseconds - start) orelse std.math.maxInt(u64);
            self.seq += 1;
            var buffer: [512]u8 = undefined;
            const line = if (self.trace_id.len > 0)
                std.fmt.bufPrint(&buffer, "{{\"trace\":\"{s}\",\"seq\":{d},\"cap\":\"tool.call\",\"tool\":\"{s}\",\"phase\":\"{s}\",\"arg_bytes\":{d},\"arg_hash\":\"{x:0>16}\",\"ok\":{s},\"ns\":{d}}}\n", .{
                    self.trace_id,
                    self.seq,
                    event.name,
                    if (event.phase == .begin) "begin" else "end",
                    event.args.len,
                    std.hash.Wyhash.hash(0, event.args),
                    if (ok) "true" else "false",
                    elapsed,
                }) catch return .deny
            else
                std.fmt.bufPrint(&buffer, "{{\"seq\":{d},\"cap\":\"tool.call\",\"tool\":\"{s}\",\"phase\":\"{s}\",\"arg_bytes\":{d},\"arg_hash\":\"{x:0>16}\",\"ok\":{s},\"ns\":{d}}}\n", .{
                    self.seq,
                    event.name,
                    if (event.phase == .begin) "begin" else "end",
                    event.args.len,
                    std.hash.Wyhash.hash(0, event.args),
                    if (ok) "true" else "false",
                    elapsed,
                }) catch return .deny;
            file.writeStreamingAll(self.io, line) catch {
                self.audit_failed = true;
            };
        }
        return if (event.phase == .begin and !allowed) .deny else .allow;
    }

    /// 截止时间检查用的单调时钟；不写审计事件。
    fn nowNs(context: *anyopaque) ?u64 {
        const self: *HostContext = @ptrCast(@alignCast(context));
        if (self.fixed_clock_ns) |value| return value;
        return std.math.cast(u64, std.Io.Clock.awake.now(self.io).nanoseconds);
    }

    fn writeOut(context: *anyopaque, bytes: []const u8) bool {
        const self: *HostContext = @ptrCast(@alignCast(context));
        const start = std.Io.Clock.awake.now(self.io).nanoseconds;
        const ok = bytes.len <= max_write_bytes and self.written <= max_total_write_bytes - bytes.len;
        if (ok) {
            File.stdout().writeStreamingAll(self.io, bytes) catch {
                self.auditEvent("io.write", bytes, false, start);
                return false;
            };
            self.written += bytes.len;
        }
        self.auditEvent("io.write", bytes, ok, start);
        return ok;
    }

    fn writeErr(context: *anyopaque, bytes: []const u8) bool {
        const self: *HostContext = @ptrCast(@alignCast(context));
        const start = std.Io.Clock.awake.now(self.io).nanoseconds;
        const ok = bytes.len <= max_write_bytes;
        if (ok) {
            File.stderr().writeStreamingAll(self.io, bytes) catch {
                self.auditEvent("io.eprint", bytes, false, start);
                return false;
            };
        }
        self.auditEvent("io.eprint", bytes, ok, start);
        return ok;
    }

    fn envGet(context: *anyopaque, name: []const u8) ?[]const u8 {
        const self: *HostContext = @ptrCast(@alignCast(context));
        const start = std.Io.Clock.awake.now(self.io).nanoseconds;
        if (name.len > max_env_name or !self.envAllowed(name)) {
            self.auditEvent("env.read", name, false, start);
            return null;
        }
        const value = self.env.get(name);
        const ok = if (value) |v| v.len <= max_env_value else false;
        self.auditEvent("env.read", name, ok, start);
        return if (ok) value else null;
    }

    fn argsGet(context: *anyopaque) []const []const u8 {
        const self: *HostContext = @ptrCast(@alignCast(context));
        self.auditEvent("env.args", "", true, std.Io.Clock.awake.now(self.io).nanoseconds);
        return self.args;
    }

    fn safePath(path: []const u8) bool {
        if (path.len == 0 or path.len > 4096 or path[0] == '/') return false;
        if (std.mem.eql(u8, path, ".")) return true;
        var parts = std.mem.splitScalar(u8, path, '/');
        while (parts.next()) |part| {
            if (part.len == 0 or std.mem.eql(u8, part, ".") or std.mem.eql(u8, part, "..")) return false;
            if (std.mem.indexOfScalar(u8, part, 0) != null) return false;
        }
        return true;
    }

    fn underRoot(self: *HostContext, abs: []const u8) bool {
        if (std.mem.eql(u8, abs, self.root_abs)) return true;
        if (self.root_abs.len == 1 and self.root_abs[0] == '/') return abs.len > 1 and abs[0] == '/';
        return abs.len > self.root_abs.len and std.mem.startsWith(u8, abs, self.root_abs) and abs[self.root_abs.len] == '/';
    }

    const Resolved = union(enum) { ok: []const u8, err: vm.ErrorCode };

    fn mapFsError(err: anyerror) vm.ErrorCode {
        return switch (err) {
            error.FileNotFound, error.NotDir => .NotFound,
            error.AccessDenied, error.PermissionDenied, error.Unsupported => .Denied,
            error.InvalidPath, error.NameTooLong, error.IsDir, error.StreamTooLong => .Invalid,
            else => .Io,
        };
    }

    /// 进程 cwd 仍需要绝对路径；文件操作已改用 openat2，不经过这里。
    fn resolveExisting(self: *HostContext, path: []const u8) Resolved {
        if (!safePath(path)) return .{ .err = .Denied };
        const abs = self.root.realPathFileAlloc(self.io, path, self.a) catch |err| return .{ .err = mapFsError(err) };
        if (!self.underRoot(abs)) return .{ .err = .Denied };
        return .{ .ok = abs };
    }

    fn readFile(self: *HostContext, path: []const u8, text: bool) vm.FsResult {
        if (!safePath(path)) return .{ .err = .Denied };
        var file = openBeneath(self.root, path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0) catch |err| return .{ .err = mapFsError(err) };
        defer file.close(self.io);
        var reader = file.reader(self.io, &.{});
        const bytes = reader.interface.allocRemaining(self.a, .limited(max_file_bytes)) catch |err| return .{ .err = mapFsError(err) };
        if (text and !std.unicode.utf8ValidateSlice(bytes)) return .{ .err = .Invalid };
        return .{ .bytes = bytes };
    }

    fn writeFile(self: *HostContext, path: []const u8, data: []const u8, append: bool) vm.FsResult {
        if (data.len > max_file_bytes) return .{ .err = .Invalid };
        if (!safePath(path)) return .{ .err = .Denied };
        var file = openBeneath(self.root, path, .{
            .ACCMODE = .WRONLY,
            .CREAT = true,
            .TRUNC = !append,
            .APPEND = append,
            .CLOEXEC = true,
        }, 0o666) catch |err| return .{ .err = mapFsError(err) };
        defer file.close(self.io);
        file.writeStreamingAll(self.io, data) catch |err| return .{ .err = mapFsError(err) };
        return .{ .unit = {} };
    }

    fn removeFile(self: *HostContext, path: []const u8) vm.FsResult {
        if (!safePath(path)) return .{ .err = .Denied };
        const parts = splitSandboxPath(path) orelse return .{ .err = .Invalid };
        var parent_file = openBeneath(self.root, parts.parent, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true }, 0) catch |err| return .{ .err = mapFsError(err) };
        defer parent_file.close(self.io);
        const parent = Dir{ .handle = parent_file.handle };
        parent.deleteFile(self.io, parts.base) catch |err| return .{ .err = mapFsError(err) };
        return .{ .unit = {} };
    }

    fn renameFile(self: *HostContext, from: []const u8, to: []const u8) vm.FsResult {
        if (!safePath(from) or !safePath(to)) return .{ .err = .Denied };
        const source = splitSandboxPath(from) orelse return .{ .err = .Invalid };
        const dest = splitSandboxPath(to) orelse return .{ .err = .Invalid };
        var source_file = openBeneath(self.root, source.parent, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true }, 0) catch |err| return .{ .err = mapFsError(err) };
        defer source_file.close(self.io);
        var dest_file = openBeneath(self.root, dest.parent, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true }, 0) catch |err| return .{ .err = mapFsError(err) };
        defer dest_file.close(self.io);
        Dir.rename(.{ .handle = source_file.handle }, source.base, .{ .handle = dest_file.handle }, dest.base, self.io) catch |err| return .{ .err = mapFsError(err) };
        return .{ .unit = {} };
    }

    fn listDir(self: *HostContext, path: []const u8) vm.FsResult {
        if (!safePath(path)) return .{ .err = .Denied };
        var file = openBeneath(self.root, path, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true }, 0) catch |err| return .{ .err = mapFsError(err) };
        defer file.close(self.io);
        var dir = Dir{ .handle = file.handle };
        var names: std.ArrayList([]const u8) = .empty;
        var iterator = dir.iterate();
        while (iterator.next(self.io) catch |err| return .{ .err = mapFsError(err) }) |entry| {
            if (names.items.len >= max_dir_entries) return .{ .err = .Invalid };
            const copy = self.a.dupe(u8, entry.name) catch return .{ .err = .Io };
            names.append(self.a, copy) catch return .{ .err = .Io };
        }
        std.mem.sort([]const u8, names.items, {}, struct {
            fn lessThan(_: void, x: []const u8, y: []const u8) bool {
                return std.mem.lessThan(u8, x, y);
            }
        }.lessThan);
        return .{ .list = names.items };
    }

    fn makeDir(self: *HostContext, path: []const u8) vm.FsResult {
        if (!safePath(path)) return .{ .err = .Denied };
        const parts = splitSandboxPath(path) orelse return .{ .err = .Invalid };
        var parent_file = openBeneath(self.root, parts.parent, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true }, 0) catch |err| return .{ .err = mapFsError(err) };
        defer parent_file.close(self.io);
        const parent = Dir{ .handle = parent_file.handle };
        parent.createDir(self.io, parts.base, .default_dir) catch |err| return .{ .err = mapFsError(err) };
        return .{ .unit = {} };
    }

    fn statFile(self: *HostContext, path: []const u8) vm.FsResult {
        if (!safePath(path)) return .{ .err = .Denied };
        var file = openBeneath(self.root, path, .{ .PATH = true, .CLOEXEC = true }, 0) catch |err| return .{ .err = mapFsError(err) };
        defer file.close(self.io);
        const info = file.stat(self.io) catch |err| return .{ .err = mapFsError(err) };
        const kind: vm.FileKind = switch (info.kind) {
            .file => .file,
            .directory => .directory,
            else => .other,
        };
        return .{ .stat = .{ .size = info.size, .kind = kind } };
    }

    fn fsCall(context: *anyopaque, op: vm.FsOp, first: []const u8, second: []const u8) vm.FsResult {
        const self: *HostContext = @ptrCast(@alignCast(context));
        const start = std.Io.Clock.awake.now(self.io).nanoseconds;
        const result: vm.FsResult = switch (op) {
            .read_text => self.readFile(first, true),
            .read_bytes => self.readFile(first, false),
            .write => self.writeFile(first, second, false),
            .append => self.writeFile(first, second, true),
            .remove => self.removeFile(first),
            .rename => self.renameFile(first, second),
            .list => self.listDir(first),
            .cwd => .{ .bytes = self.root_abs },
            .mkdir => self.makeDir(first),
            .stat => self.statFile(first),
            .exists => blk: {
                if (!safePath(first)) break :blk vm.FsResult{ .err = .Denied };
                var file = openBeneath(self.root, first, .{ .PATH = true, .CLOEXEC = true }, 0) catch |err| switch (err) {
                    error.FileNotFound, error.NotDir => break :blk vm.FsResult{ .boolean = false },
                    else => break :blk vm.FsResult{ .err = mapFsError(err) },
                };
                file.close(self.io);
                break :blk vm.FsResult{ .boolean = true };
            },
        };
        self.auditEvent(switch (op) {
            .read_text, .read_bytes => "fs.read",
            .write => "fs.write",
            .append => "fs.append",
            .remove => "fs.remove",
            .rename => "fs.rename",
            .list => "fs.list",
            .cwd => "fs.cwd",
            .exists => "fs.exists",
            .mkdir => "fs.mkdir",
            .stat => "fs.stat",
        }, first, result != .err, start);
        return result;
    }

    fn procCall(context: *anyopaque, request: vm.ProcRequest) vm.ProcResult {
        const self: *HostContext = @ptrCast(@alignCast(context));
        const start = std.Io.Clock.awake.now(self.io).nanoseconds;
        const result = self.runProcess(request);
        self.auditEvent("process.exec", request.program, result != .err, start);
        return result;
    }

    fn procStreamCall(context: *anyopaque, request: vm.ProcStreamRequest) vm.ProcStreamResult {
        const self: *HostContext = @ptrCast(@alignCast(context));
        const start = std.Io.Clock.awake.now(self.io).nanoseconds;
        const result = self.runProcStream(request);
        const ok = switch (result) {
            .err => false,
            else => true,
        };
        const cap: []const u8 = switch (request.op) {
            .spawn => "process.spawn",
            .read => "process.read",
            .write => "process.write",
            .wait => "process.wait",
            .kill => "process.kill",
            .close => "process.close",
        };
        const arg = switch (request.op) {
            .spawn => request.program,
            .write => request.data,
            else => "",
        };
        self.auditEvent(cap, arg, ok, start);
        return result;
    }

    fn allocProcHandle(self: *HostContext) ?u32 {
        if (self.procs.count() >= max_proc_handles) return null;
        var guard: usize = 0;
        while (guard < max_proc_handles * 2) : (guard += 1) {
            const id = self.next_proc_handle;
            self.next_proc_handle +%= 1;
            if (self.next_proc_handle == 0) self.next_proc_handle = 1;
            if (!self.procs.contains(id) and !self.conns.contains(id) and !self.listeners.contains(id)) return id;
        }
        return null;
    }

    fn closeProcPipes(self: *HostContext, stream: *ProcStream) void {
        if (stream.child.stdin) |file| file.close(self.io);
        stream.child.stdin = null;
        if (stream.child.stdout) |file| file.close(self.io);
        stream.child.stdout = null;
        if (stream.child.stderr) |file| file.close(self.io);
        stream.child.stderr = null;
    }

    fn finishProcStream(self: *HostContext, stream: *ProcStream) void {
        // 子进程已经退出，stdin 不再需要；stdout/stderr 保留到 close，
        // 这样调用方仍可在 wait 之后读取缓冲过的输出。
        if (stream.child.stdin) |file| file.close(self.io);
        stream.child.stdin = null;
        stream.child.id = null;
    }

    fn procTermFromStatus(status: u32) vm.ProcTerm {
        if (std.posix.W.IFEXITED(status)) return .{ .code = std.posix.W.EXITSTATUS(status), .signal = 0 };
        if (std.posix.W.IFSIGNALED(status)) return .{ .code = 0, .signal = @intCast(@backingInt(std.posix.W.TERMSIG(status))) };
        if (std.posix.W.IFSTOPPED(status)) return .{ .code = 0, .signal = @intCast(@backingInt(std.posix.W.STOPSIG(status))) };
        return .{ .code = -1, .signal = 0 };
    }

    fn runProcStream(self: *HostContext, request: vm.ProcStreamRequest) vm.ProcStreamResult {
        switch (request.op) {
            .spawn => {
                if (!self.programAllowed(request.program)) return .{ .err = .Denied };
                if (request.program.len == 0 or request.program.len > max_proc_program) return .{ .err = .Invalid };
                if (std.mem.indexOfScalar(u8, request.program, 0) != null) return .{ .err = .Invalid };
                if (request.args.len > max_proc_args) return .{ .err = .Invalid };
                var arg_bytes: usize = 0;
                for (request.args) |arg| {
                    if (arg.len > max_proc_arg_bytes or std.mem.indexOfScalar(u8, arg, 0) != null) return .{ .err = .Invalid };
                    arg_bytes += arg.len;
                    if (arg_bytes > max_proc_arg_bytes) return .{ .err = .Invalid };
                }

                var argv: std.ArrayList([]const u8) = .empty;
                defer argv.deinit(self.a);
                argv.append(self.a, request.program) catch return .{ .err = .Io };
                for (request.args) |arg| argv.append(self.a, arg) catch return .{ .err = .Io };

                var child_env: std.process.Environ.Map = .init(self.a);
                defer child_env.deinit();
                if (request.env) |entries| {
                    if (entries.len > max_proc_env) return .{ .err = .Invalid };
                    var env_bytes: usize = 0;
                    for (entries) |entry| {
                        if (entry.len > max_proc_env_bytes) return .{ .err = .Invalid };
                        env_bytes += entry.len;
                        if (env_bytes > max_proc_env_bytes) return .{ .err = .Invalid };
                        const split = std.mem.indexOfScalar(u8, entry, '=') orelse return .{ .err = .Invalid };
                        if (split == 0 or split + 1 == entry.len) return .{ .err = .Invalid };
                        const name = entry[0..split];
                        const value = entry[split + 1 ..];
                        if (!std.process.Environ.Map.validateKeyForPut(name)) return .{ .err = .Invalid };
                        if (std.mem.indexOfScalar(u8, value, 0) != null) return .{ .err = .Invalid };
                        child_env.put(name, value) catch return .{ .err = .Io };
                    }
                }

                const cwd: std.process.Child.Cwd = if (request.cwd) |path| blk: {
                    const target = switch (self.resolveExisting(path)) {
                        .ok => |abs| abs,
                        .err => |e| return .{ .err = e },
                    };
                    break :blk .{ .path = target };
                } else .inherit;

                var child = std.process.spawn(self.io, .{
                    .argv = argv.items,
                    .cwd = cwd,
                    .environ_map = if (request.env != null) &child_env else null,
                    .stdin = .pipe,
                    .stdout = .pipe,
                    .stderr = .pipe,
                    .uid = self.proc_uid,
                    .gid = self.proc_gid,
                }) catch |err| return .{ .err = mapProcError(err) };
                const id = self.allocProcHandle() orelse {
                    child.kill(self.io);
                    return .{ .err = .Denied };
                };
                self.procs.put(self.a, id, .{ .child = child }) catch {
                    child.kill(self.io);
                    return .{ .err = .Io };
                };
                return .{ .handle = id };
            },
            .read => {
                if (request.count == 0 or request.count > max_proc_output) return .{ .err = .Invalid };
                const stream = self.procs.getPtr(request.handle) orelse return .{ .err = .NotFound };
                const file = switch (request.channel) {
                    .stdout => stream.child.stdout orelse return .{ .err = .EndOfInput },
                    .stderr => stream.child.stderr orelse return .{ .err = .EndOfInput },
                    .stdin => return .{ .err = .Invalid },
                };
                const buffer = self.a.alloc(u8, request.count) catch return .{ .err = .Io };
                var iov = [_][]u8{buffer};
                const timeout: std.Io.Timeout = .{ .duration = .{ .clock = .awake, .raw = .{ .nanoseconds = proc_read_window_ns } } };
                const result = std.Io.operateTimeout(self.io, .{ .file_read_streaming = .{
                    .file = file,
                    .data = &iov,
                } }, timeout) catch |err| switch (err) {
                    error.Timeout => return .{ .bytes = &.{} },
                    else => return .{ .err = mapProcError(err) },
                };
                const n = result.file_read_streaming catch |err| switch (err) {
                    error.EndOfStream => return .{ .err = .EndOfInput },
                    error.WouldBlock => return .{ .bytes = &.{} },
                    else => return .{ .err = mapProcError(err) },
                };
                if (n == 0) return .{ .bytes = &.{} };
                return .{ .bytes = buffer[0..n] };
            },
            .write => {
                if (request.data.len == 0 or request.data.len > max_proc_input) return .{ .err = .Invalid };
                const stream = self.procs.getPtr(request.handle) orelse return .{ .err = .NotFound };
                const file = stream.child.stdin orelse return .{ .err = .Io };
                const timeout: std.Io.Timeout = .{ .duration = .{ .clock = .awake, .raw = .{ .nanoseconds = self.proc_timeout_ns } } };
                var sent: usize = 0;
                while (sent < request.data.len) {
                    const result = std.Io.operateTimeout(self.io, .{ .file_write_streaming = .{
                        .file = file,
                        .data = &.{request.data[sent..]},
                    } }, timeout) catch |err| return .{ .err = mapProcError(err) };
                    const n = result.file_write_streaming catch |err| return .{ .err = mapProcError(err) };
                    if (n == 0) return .{ .err = .Io };
                    sent += n;
                }
                return .{ .unit = {} };
            },
            .wait => {
                const stream = self.procs.getPtr(request.handle) orelse return .{ .err = .NotFound };
                if (stream.term) |term| return .{ .term = term };
                const pid = stream.child.id orelse return .{ .err = .NotFound };
                const deadline = std.Io.Clock.awake.now(self.io).nanoseconds + self.proc_timeout_ns;
                while (true) {
                    var status: i32 = 0;
                    const rc = std.os.linux.waitpid(pid, &status, std.posix.W.NOHANG);
                    switch (std.posix.errno(rc)) {
                        .SUCCESS => {
                            if (rc == 0) {
                                if (std.Io.Clock.awake.now(self.io).nanoseconds >= deadline) return .{ .err = .Io };
                                std.Io.sleep(self.io, std.Io.Duration.fromNanoseconds(std.time.ns_per_ms), .awake) catch {};
                                continue;
                            }
                            const term = procTermFromStatus(@bitCast(status));
                            self.finishProcStream(stream);
                            stream.term = term;
                            return .{ .term = term };
                        },
                        .INTR => continue,
                        .CHILD => return .{ .err = .NotFound },
                        else => return .{ .err = .Io },
                    }
                }
            },
            .kill => {
                const stream = self.procs.getPtr(request.handle) orelse return .{ .err = .NotFound };
                if (stream.term != null) return .{ .unit = {} };
                if (stream.child.id == null) return .{ .unit = {} };
                stream.child.kill(self.io);
                stream.term = .{ .code = 0, .signal = @intCast(@backingInt(std.posix.SIG.TERM)) };
                return .{ .unit = {} };
            },
            .close => {
                var stream = self.procs.fetchRemove(request.handle) orelse return .{ .err = .NotFound };
                if (stream.value.child.id != null) {
                    stream.value.child.kill(self.io);
                } else {
                    self.closeProcPipes(&stream.value);
                }
                return .{ .unit = {} };
            },
        }
    }

    fn runProcess(self: *HostContext, request: vm.ProcRequest) vm.ProcResult {
        if (!self.programAllowed(request.program)) return .{ .err = .Denied };
        if (request.program.len == 0 or request.program.len > max_proc_program) return .{ .err = .Invalid };
        if (std.mem.indexOfScalar(u8, request.program, 0) != null) return .{ .err = .Invalid };
        if (request.args.len > max_proc_args) return .{ .err = .Invalid };
        var arg_bytes: usize = 0;
        for (request.args) |arg| {
            if (arg.len > max_proc_arg_bytes or std.mem.indexOfScalar(u8, arg, 0) != null) return .{ .err = .Invalid };
            arg_bytes += arg.len;
            if (arg_bytes > max_proc_arg_bytes) return .{ .err = .Invalid };
        }
        if (request.stdin.len > max_proc_input) return .{ .err = .Invalid };

        var argv: std.ArrayList([]const u8) = .empty;
        defer argv.deinit(self.a);
        argv.append(self.a, request.program) catch return .{ .err = .Io };
        for (request.args) |arg| argv.append(self.a, arg) catch return .{ .err = .Io };

        var child_env: std.process.Environ.Map = .init(self.a);
        defer child_env.deinit();
        if (request.env) |entries| {
            if (entries.len > max_proc_env) return .{ .err = .Invalid };
            var env_bytes: usize = 0;
            for (entries) |entry| {
                if (entry.len > max_proc_env_bytes) return .{ .err = .Invalid };
                env_bytes += entry.len;
                if (env_bytes > max_proc_env_bytes) return .{ .err = .Invalid };
                const split = std.mem.indexOfScalar(u8, entry, '=') orelse return .{ .err = .Invalid };
                if (split == 0 or split + 1 == entry.len) return .{ .err = .Invalid };
                const name = entry[0..split];
                const value = entry[split + 1 ..];
                if (!std.process.Environ.Map.validateKeyForPut(name)) return .{ .err = .Invalid };
                if (std.mem.indexOfScalar(u8, value, 0) != null) return .{ .err = .Invalid };
                child_env.put(name, value) catch return .{ .err = .Io };
            }
        }

        const cwd: std.process.Child.Cwd = if (request.cwd) |path| blk: {
            const target = switch (self.resolveExisting(path)) {
                .ok => |abs| abs,
                .err => |e| return .{ .err = e },
            };
            break :blk .{ .path = target };
        } else .inherit;

        var stdin_file: ?File = null;
        var stdin_path: ?[]const u8 = null;
        defer if (stdin_file) |file| file.close(self.io);
        defer if (stdin_path) |path| Dir.deleteFileAbsolute(self.io, path) catch {};
        if (request.stdin.len > 0) {
            var nonce: [8]u8 = undefined;
            std.Io.randomSecure(self.io, &nonce) catch return .{ .err = .Io };
            const path = std.fmt.allocPrint(self.a, "/tmp/ruyi-stdin-{x}.tmp", .{std.mem.readInt(u64, &nonce, .little)}) catch return .{ .err = .Io };
            stdin_path = path;
            var writer = Dir.createFileAbsolute(self.io, path, .{ .exclusive = true }) catch |err| return .{ .err = mapProcError(err) };
            writer.writeStreamingAll(self.io, request.stdin) catch |err| {
                writer.close(self.io);
                return .{ .err = mapProcError(err) };
            };
            writer.close(self.io);
            stdin_file = Dir.openFileAbsolute(self.io, path, .{}) catch |err| return .{ .err = mapProcError(err) };
        }

        var child = std.process.spawn(self.io, .{
            .argv = argv.items,
            .cwd = cwd,
            .environ_map = if (request.env != null) &child_env else null,
            .stdin = if (stdin_file) |file| .{ .file = file } else .ignore,
            .stdout = .pipe,
            .stderr = .pipe,
            .uid = self.proc_uid,
            .gid = self.proc_gid,
        }) catch |err| return .{ .err = mapProcError(err) };
        defer child.kill(self.io);

        var multi_buffer: std.Io.File.MultiReader.Buffer(2) = undefined;
        var multi: std.Io.File.MultiReader = undefined;
        multi.init(self.a, self.io, multi_buffer.toStreams(), &.{ child.stdout.?, child.stderr.? });
        defer multi.deinit();
        const out_reader = multi.reader(0);
        const err_reader = multi.reader(1);
        const timeout: std.Io.Timeout = .{ .duration = .{ .clock = .awake, .raw = .{ .nanoseconds = self.proc_timeout_ns } } };
        while (multi.fill(64, timeout)) |_| {
            if (out_reader.buffered().len > max_proc_output or err_reader.buffered().len > max_proc_output) {
                return .{ .err = .Invalid };
            }
        } else |err| switch (err) {
            error.EndOfStream => {},
            else => |e| return .{ .err = mapProcError(e) },
        }
        multi.checkAnyError() catch |err| return .{ .err = mapProcError(err) };

        const term = child.wait(self.io) catch |err| return .{ .err = mapProcError(err) };
        const stdout = multi.toOwnedSlice(0) catch return .{ .err = .Io };
        const stderr = multi.toOwnedSlice(1) catch return .{ .err = .Io };
        const outcome = switch (term) {
            .exited => |code| vm.ProcCompleted{ .code = code, .signal = 0, .stdout = stdout, .stderr = stderr },
            .signal => |signal| vm.ProcCompleted{ .code = 0, .signal = @intCast(@backingInt(signal)), .stdout = stdout, .stderr = stderr },
            .stopped => |signal| vm.ProcCompleted{ .code = 0, .signal = @intCast(@backingInt(signal)), .stdout = stdout, .stderr = stderr },
            .unknown => vm.ProcCompleted{ .code = -1, .signal = 0, .stdout = stdout, .stderr = stderr },
        };
        return .{ .completed = outcome };
    }

    fn mapNetError(err: anyerror) vm.ErrorCode {
        return switch (err) {
            error.AccessDenied => .Denied,
            error.FileNotFound => .NotFound,
            error.InvalidHostName, error.NameTooLong, error.InvalidAddress, error.InvalidPort, error.InvalidCharacter, error.InvalidEnd, error.Incomplete, error.NonCanonical => .Invalid,
            error.AddressInUse, error.AddressUnavailable, error.ConnectionRefused, error.ConnectionResetByPeer, error.ConnectionAborted, error.HostUnreachable, error.NetworkUnreachable, error.NetworkDown, error.ProtocolFailure, error.BlockedByFirewall => .Io,
            error.Timeout, error.ConnectionTimedOut => .Io,
            else => .Io,
        };
    }

    fn netCall(context: *anyopaque, request: vm.NetRequest) vm.NetResult {
        const self: *HostContext = @ptrCast(@alignCast(context));
        const start = std.Io.Clock.awake.now(self.io).nanoseconds;
        const result = self.runNet(request);
        const ok = switch (result) {
            .err => false,
            else => true,
        };
        const cap: []const u8 = switch (request.op) {
            .connect => "net.connect",
            .dns => "net.dns",
            .read => "net.read",
            .write => "net.write",
            .close => "net.close",
            .listen => "net.listen",
            .accept => "net.accept",
        };
        const arg = if (request.op == .write) request.data else request.host;
        self.auditEvent(cap, arg, ok, start);
        return result;
    }

    fn allocNetHandle(self: *HostContext) ?u32 {
        if (self.conns.count() + self.listeners.count() >= max_net_handles) return null;
        var guard: usize = 0;
        while (guard < max_net_handles * 2) : (guard += 1) {
            const id = self.next_net_handle;
            self.next_net_handle +%= 1;
            if (self.next_net_handle == 0) self.next_net_handle = 1;
            if (!self.conns.contains(id) and !self.listeners.contains(id) and !self.procs.contains(id)) return id;
        }
        return null;
    }

    fn runNet(self: *HostContext, request: vm.NetRequest) vm.NetResult {
        if (request.host.len > max_net_host or std.mem.indexOfScalar(u8, request.host, 0) != null) return .{ .err = .Invalid };
        switch (request.op) {
            .connect, .listen, .dns => if (!self.hostAllowed(request.host)) return .{ .err = .Denied },
            else => {},
        }
        const timeout: std.Io.Timeout = .{ .duration = .{ .clock = .awake, .raw = .{ .nanoseconds = self.net_timeout_ns } } };
        switch (request.op) {
            .connect => {
                if (request.host.len == 0) return .{ .err = .Invalid };
                var address = std.Io.net.IpAddress.resolve(self.io, request.host, request.port) catch |err| return .{ .err = mapNetError(err) };
                var stream = address.connect(self.io, .{ .mode = .stream }) catch |err| return .{ .err = mapNetError(err) };
                const id = self.allocNetHandle() orelse {
                    stream.close(self.io);
                    return .{ .err = .Denied };
                };
                self.conns.put(self.a, id, stream) catch {
                    stream.close(self.io);
                    return .{ .err = .Io };
                };
                return .{ .handle = id };
            },
            .listen => {
                if (request.host.len == 0) return .{ .err = .Invalid };
                var address = std.Io.net.IpAddress.resolve(self.io, request.host, request.port) catch |err| return .{ .err = mapNetError(err) };
                const server = address.listen(self.io, .{ .reuse_address = true }) catch |err| return .{ .err = mapNetError(err) };
                const id = self.allocNetHandle() orelse {
                    var owned = server;
                    owned.deinit(self.io);
                    return .{ .err = .Denied };
                };
                self.listeners.put(self.a, id, server) catch {
                    var owned = server;
                    owned.deinit(self.io);
                    return .{ .err = .Io };
                };
                return .{ .handle = id };
            },
            .accept => {
                const server = self.listeners.getPtr(request.handle) orelse return .{ .err = .NotFound };
                var stream = server.accept(self.io) catch |err| return .{ .err = mapNetError(err) };
                const id = self.allocNetHandle() orelse {
                    stream.close(self.io);
                    return .{ .err = .Denied };
                };
                self.conns.put(self.a, id, stream) catch {
                    stream.close(self.io);
                    return .{ .err = .Io };
                };
                return .{ .handle = id };
            },
            .dns => {
                if (request.host.len == 0) return .{ .err = .Invalid };
                const address = std.Io.net.IpAddress.resolve(self.io, request.host, 0) catch |err| return .{ .err = mapNetError(err) };
                var buffer: [128]u8 = undefined;
                var writer = std.Io.Writer.fixed(&buffer);
                address.format(&writer) catch return .{ .err = .Invalid };
                const text = self.a.dupe(u8, buffer[0..writer.end]) catch return .{ .err = .Io };
                const list = self.a.alloc([]const u8, 1) catch return .{ .err = .Io };
                list[0] = text;
                return .{ .list = list };
            },
            .read => {
                if (request.count == 0 or request.count > max_net_io) return .{ .err = .Invalid };
                const stream = self.conns.get(request.handle) orelse return .{ .err = .NotFound };
                const buffer = self.a.alloc(u8, request.count) catch return .{ .err = .Io };
                var iov = [_][]u8{buffer};
                const result = std.Io.operateTimeout(self.io, .{ .net_read = .{
                    .socket_handle = stream.socket.handle,
                    .data = &iov,
                } }, timeout) catch |err| return .{ .err = mapNetError(err) };
                const done = result.net_read catch |err| return .{ .err = mapNetError(err) };
                if (done.data_len == 0) return .{ .err = .EndOfInput };
                if (done.data_len > max_net_total - self.net_read_bytes) return .{ .err = .Invalid };
                self.net_read_bytes += done.data_len;
                return .{ .bytes = buffer[0..done.data_len] };
            },
            .write => {
                if (request.data.len > max_net_io or request.data.len > max_net_total - self.net_written_bytes) return .{ .err = .Invalid };
                const stream = self.conns.get(request.handle) orelse return .{ .err = .NotFound };
                var sent: usize = 0;
                while (sent < request.data.len) {
                    const result = std.Io.operateTimeout(self.io, .{ .net_write = .{
                        .socket_handle = stream.socket.handle,
                        .data = &.{request.data[sent..]},
                    } }, timeout) catch |err| return .{ .err = mapNetError(err) };
                    const n = result.net_write catch |err| return .{ .err = mapNetError(err) };
                    if (n == 0) return .{ .err = .Io };
                    sent += n;
                }
                self.net_written_bytes += sent;
                return .{ .unit = {} };
            },
            .close => {
                if (self.conns.fetchRemove(request.handle)) |entry| {
                    var stream = entry.value;
                    stream.close(self.io);
                    return .{ .unit = {} };
                }
                if (self.listeners.fetchRemove(request.handle)) |entry| {
                    var server = entry.value;
                    server.deinit(self.io);
                    return .{ .unit = {} };
                }
                return .{ .err = .NotFound };
            },
        }
    }

    fn closeHost(self: *HostContext) void {
        var streams = self.conns.valueIterator();
        while (streams.next()) |stream| stream.close(self.io);
        var servers = self.listeners.valueIterator();
        while (servers.next()) |server| server.deinit(self.io);
        var procs = self.procs.valueIterator();
        while (procs.next()) |stream| {
            if (stream.child.id != null) {
                stream.child.kill(self.io);
            } else {
                self.closeProcPipes(stream);
            }
        }
        self.conns.deinit(self.a);
        self.listeners.deinit(self.a);
        self.procs.deinit(self.a);
    }

    fn mapProcError(err: anyerror) vm.ErrorCode {
        return switch (err) {
            error.FileNotFound => .NotFound,
            error.AccessDenied, error.PermissionDenied => .Denied,
            error.InvalidPath, error.NameTooLong, error.StreamTooLong, error.Overflow => .Invalid,
            else => .Io,
        };
    }

    fn clockMonoNs(context: *anyopaque) ?u64 {
        const self: *HostContext = @ptrCast(@alignCast(context));
        const start = std.Io.Clock.awake.now(self.io).nanoseconds;
        const value = self.fixed_clock_ns orelse std.math.cast(u64, start);
        self.auditEvent("clock.mono", "", value != null, start);
        return value;
    }

    fn clockWallNs(context: *anyopaque) ?u64 {
        const self: *HostContext = @ptrCast(@alignCast(context));
        const start = std.Io.Clock.awake.now(self.io).nanoseconds;
        const value = self.fixed_clock_ns orelse std.math.cast(u64, std.Io.Clock.real.now(self.io).nanoseconds);
        self.auditEvent("clock.wall", "", value != null, start);
        return value;
    }

    fn randomU64(context: *anyopaque) ?u64 {
        const self: *HostContext = @ptrCast(@alignCast(context));
        const start = std.Io.Clock.awake.now(self.io).nanoseconds;
        var value: u64 = undefined;
        const ok = blk: {
            if (self.seed != null) {
                // SplitMix64：同一种子产生同一序列，用于回放和测试。
                self.rng_state +%= 0x9E3779B97F4A7C15;
                var z = self.rng_state;
                z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
                z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
                value = z ^ (z >> 31);
                break :blk true;
            }
            std.Io.randomSecure(self.io, std.mem.asBytes(&value)) catch break :blk false;
            break :blk true;
        };
        self.auditEvent("random.u64", "", ok, start);
        return if (ok) value else null;
    }
};

const usage =
    \\ruyi verify [SOURCE|-]                  Check a module source or stream on stdin
    \\ruyi compile SOURCE [-o PROGRAM.rbc]    Compile a module or script to Ruyi VM bytecode
    \\ruyi tools SOURCE|PROGRAM.rbc           Print the tool manifest
    \\ruyi replay AUDIT_FILE                  Summarize audit events
    \\ruyi run SOURCE|PROGRAM.rbc [--entry FUNCTION] [--audit FILE] [--root DIR] [--steps N] [--tool-calls N] [--deadline-ms N] [--max-memory-mib N] [--allow-tool NAME]... [--allow-effect NAME]... [--allow-proc PATH]... [--allow-host HOST]... [--allow-env NAME]... [--proc-uid N] [--proc-gid N] [--trace-id ID] [--seed N] [--fixed-clock-ns N] [-- ARG*]    Run () -> i32
    \\ruyi run --expr EXPR [--effect NAME]... [--allow-effect NAME]... [--audit FILE] [--root DIR] [--max-memory-mib N] [--allow-proc PATH]... [--allow-host HOST]... [--allow-env NAME]... [--proc-uid N] [--proc-gid N] [--trace-id ID] [--seed N] [--fixed-clock-ns N] [-- ARG*]            Run an expression
;

pub fn main(init: std.process.Init) void {
    const status = run(init) catch |err| {
        if (err != error.Reported) std.debug.print("ruyi: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
    if (status != 0) std.process.exit(status);
}

fn run(init: std.process.Init) !u8 {
    const a = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(a);
    if (args.len == 2 and std.mem.eql(u8, args[1], "--help")) {
        try File.stdout().writeStreamingAll(io, usage ++ "\n");
        return 0;
    }
    if (args.len < 2) return badArgs();
    const command = std.meta.stringToEnum(enum { verify, compile, tools, replay, run }, args[1]) orelse return badArgs();
    var diag: Text = "";
    if (command == .verify) {
        if (args.len > 3) return badArgs();
        const path = if (args.len == 3) args[2] else "-";
        verifyStream(a, io, path, &diag) catch |err| return report(path, diag, err);
        return 0;
    }
    if (command == .compile) {
        if (args.len != 3 and args.len != 5) return badArgs();
        if (args.len == 5 and !std.mem.eql(u8, args[3], "-o")) return badArgs();
        const path = args[2];
        const input = try Dir.cwd().readFileAlloc(io, path, a, .unlimited);
        const prefix = path[0 .. path.len - std.fs.path.extension(path).len];
        const dest = if (args.len == 5) args[4] else try std.mem.concat(a, u8, &.{ prefix, ".rbc" });
        const program = entrypoints.programTree(a, path, input, &diag) catch |err| return report(path, diag, err);
        const resolved = packages.resolveParsed(a, path, program.tree, &diag, false) catch |err| return report(path, diag, err);
        const bytes = bc.compile(a, resolved, &diag) catch |err| return report(path, diag, err);
        try writeArtifact(a, io, path, dest, bytes);
        return 0;
    }
    if (command == .tools) {
        if (args.len != 3) return badArgs();
        const path = args[2];
        const input = try Dir.cwd().readFileAlloc(io, path, a, .unlimited);
        const program = if (std.mem.endsWith(u8, path, ".rbc") or std.mem.startsWith(u8, input, bc.magic))
            bc.load(a, input, &diag) catch |err| return report(path, diag, err)
        else program: {
            const parsed = entrypoints.programTree(a, path, input, &diag) catch |err| return report(path, diag, err);
            const resolved = packages.resolveParsed(a, path, parsed.tree, &diag, false) catch |err| return report(path, diag, err);
            const image = bc.compile(a, resolved, &diag) catch |err| return report(path, diag, err);
            break :program bc.load(a, image, &diag) catch |err| return report(path, diag, err);
        };
        const manifest_text = bc.manifest(program) orelse "{\"version\":1,\"types\":{},\"tools\":[]}";
        try File.stdout().writeStreamingAll(io, manifest_text);
        try File.stdout().writeStreamingAll(io, "\n");
        return 0;
    }
    if (command == .replay) {
        if (args.len != 3) return badArgs();
        replayAudit(a, io, args[2]) catch |err| return report(args[2], "invalid audit sequence", err);
        return 0;
    }
    // run：源文件或字节码之后可跟 --entry，`--` 之后的参数原样传给程序。
    var path: ?Text = null;
    var expression: ?Text = null;
    var effects: std.ArrayList(Text) = .empty;
    var entry_name: Text = "start";
    var audit_path: ?Text = null;
    var root_path: Text = ".";
    var steps: ?usize = null;
    var tool_calls: ?usize = null;
    var deadline_ms: ?u64 = null;
    var max_memory_mib: ?usize = null;
    var allow_tools: std.ArrayList(Text) = .empty;
    var allow_programs: std.ArrayList(Text) = .empty;
    var allow_hosts: std.ArrayList(Text) = .empty;
    var allow_env: std.ArrayList(Text) = .empty;
    var proc_uid: ?std.posix.uid_t = null;
    var proc_gid: ?std.posix.gid_t = null;
    var trace_id: Text = "";
    var seed: ?u64 = null;
    var fixed_clock_ns: ?u64 = null;
    var allowed_effects: u16 = data_types.Effects.known_mask;
    var allow_effects_seen = false;
    var extra: []const []const u8 = &.{};
    var i: usize = 2;
    while (i < args.len) {
        if (std.mem.eql(u8, args[i], "--entry")) {
            if (i + 1 == args.len) return badArgs();
            entry_name = args[i + 1];
            i += 2;
        } else if (std.mem.eql(u8, args[i], "--expr")) {
            if (i + 1 == args.len) return badArgs();
            expression = args[i + 1];
            i += 2;
        } else if (std.mem.eql(u8, args[i], "--effect")) {
            if (i + 1 == args.len) return badArgs();
            try effects.append(a, args[i + 1]);
            i += 2;
        } else if (std.mem.eql(u8, args[i], "--allow-effect")) {
            if (i + 1 == args.len) return badArgs();
            const one = data_types.Effects.fromName(args[i + 1]) orelse return badArgs();
            if (!allow_effects_seen) {
                allowed_effects = 0;
                allow_effects_seen = true;
            }
            allowed_effects |= one.mask();
            i += 2;
        } else if (std.mem.eql(u8, args[i], "--audit")) {
            if (i + 1 == args.len) return badArgs();
            audit_path = args[i + 1];
            i += 2;
        } else if (std.mem.eql(u8, args[i], "--root")) {
            if (i + 1 == args.len) return badArgs();
            root_path = args[i + 1];
            i += 2;
        } else if (std.mem.eql(u8, args[i], "--steps")) {
            if (i + 1 == args.len) return badArgs();
            steps = std.fmt.parseInt(usize, args[i + 1], 10) catch return badArgs();
            i += 2;
        } else if (std.mem.eql(u8, args[i], "--tool-calls")) {
            if (i + 1 == args.len) return badArgs();
            tool_calls = std.fmt.parseInt(usize, args[i + 1], 10) catch return badArgs();
            i += 2;
        } else if (std.mem.eql(u8, args[i], "--deadline-ms")) {
            if (i + 1 == args.len) return badArgs();
            deadline_ms = std.fmt.parseInt(u64, args[i + 1], 10) catch return badArgs();
            i += 2;
        } else if (std.mem.eql(u8, args[i], "--max-memory-mib")) {
            if (i + 1 == args.len) return badArgs();
            max_memory_mib = std.fmt.parseInt(usize, args[i + 1], 10) catch return badArgs();
            i += 2;
        } else if (std.mem.eql(u8, args[i], "--allow-tool")) {
            if (i + 1 == args.len) return badArgs();
            try allow_tools.append(a, args[i + 1]);
            i += 2;
        } else if (std.mem.eql(u8, args[i], "--allow-proc")) {
            if (i + 1 == args.len) return badArgs();
            try allow_programs.append(a, args[i + 1]);
            i += 2;
        } else if (std.mem.eql(u8, args[i], "--allow-host")) {
            if (i + 1 == args.len) return badArgs();
            try allow_hosts.append(a, args[i + 1]);
            i += 2;
        } else if (std.mem.eql(u8, args[i], "--allow-env")) {
            if (i + 1 == args.len) return badArgs();
            try allow_env.append(a, args[i + 1]);
            i += 2;
        } else if (std.mem.eql(u8, args[i], "--proc-uid")) {
            if (i + 1 == args.len) return badArgs();
            proc_uid = std.fmt.parseInt(std.posix.uid_t, args[i + 1], 10) catch return badArgs();
            i += 2;
        } else if (std.mem.eql(u8, args[i], "--proc-gid")) {
            if (i + 1 == args.len) return badArgs();
            proc_gid = std.fmt.parseInt(std.posix.gid_t, args[i + 1], 10) catch return badArgs();
            i += 2;
        } else if (std.mem.eql(u8, args[i], "--trace-id")) {
            if (i + 1 == args.len or args[i + 1].len > 128) return badArgs();
            trace_id = args[i + 1];
            i += 2;
        } else if (std.mem.eql(u8, args[i], "--seed")) {
            if (i + 1 == args.len) return badArgs();
            seed = std.fmt.parseInt(u64, args[i + 1], 10) catch return badArgs();
            i += 2;
        } else if (std.mem.eql(u8, args[i], "--fixed-clock-ns")) {
            if (i + 1 == args.len) return badArgs();
            fixed_clock_ns = std.fmt.parseInt(u64, args[i + 1], 10) catch return badArgs();
            i += 2;
        } else if (std.mem.eql(u8, args[i], "--")) {
            extra = args[i + 1 ..];
            break;
        } else if (path == null and expression == null) {
            path = args[i];
            i += 1;
        } else return badArgs();
    }
    if (expression != null and path != null) return badArgs();
    if (expression == null and effects.items.len > 0) return badArgs();
    const source = if (expression != null) "<expr>" else path orelse return badArgs();
    const input = if (path) |file| try Dir.cwd().readFileAlloc(io, file, a, .unlimited) else "";
    const program = if (expression == null and (std.mem.endsWith(u8, source, ".rbc") or std.mem.startsWith(u8, input, bc.magic)))
        bc.load(a, input, &diag) catch |err| return report(source, diag, err)
    else program: {
        const parsed = if (expression) |text|
            entrypoints.expressionTree(a, text, effects.items, &diag) catch |err| return report(source, diag, err)
        else
            entrypoints.programTree(a, source, input, &diag) catch |err| return report(source, diag, err);
        const resolved = packages.resolveParsed(a, source, parsed.tree, &diag, false) catch |err| return report(source, diag, err);
        const image = bc.compile(a, resolved, &diag) catch |err| return report(source, diag, err);
        break :program bc.load(a, image, &diag) catch |err| return report(source, diag, err);
    };
    // argv[0] 是脚本路径或表达式占位，随后是 `--` 之后的用户参数。
    const argv = try a.alloc([]const u8, extra.len + 1);
    argv[0] = source;
    @memcpy(argv[1..], extra);
    var audit: ?File = null;
    if (audit_path) |target| audit = Dir.cwd().createFile(io, target, .{}) catch |err| return report(target, "", err);
    defer if (audit) |file| file.close(io);
    const root_abs_full = Dir.cwd().realPathFileAlloc(io, root_path, a) catch |err| return report(root_path, "", err);
    const root_abs = if (root_abs_full.len > 1 and root_abs_full[root_abs_full.len - 1] == '/') root_abs_full[0 .. root_abs_full.len - 1] else root_abs_full;
    var root = Dir.cwd().openDir(io, root_path, .{}) catch |err| return report(root_path, "", err);
    defer root.close(io);
    var context = HostContext{
        .io = io,
        .env = init.environ_map,
        .args = argv,
        .a = a,
        .root = root,
        .root_abs = root_abs,
        .audit = audit,
        .allow_tools = allow_tools.items,
        .allow_programs = allow_programs.items,
        .allow_hosts = allow_hosts.items,
        .allow_env = allow_env.items,
        .proc_uid = proc_uid,
        .proc_gid = proc_gid,
        .trace_id = if (trace_id.len > 0) trace_id else blk: {
            const env_trace = init.environ_map.get("RUYI_TRACE_ID") orelse "";
            break :blk if (env_trace.len <= 128) env_trace else "";
        },
        .seed = seed,
        .rng_state = seed orelse 0,
        .fixed_clock_ns = fixed_clock_ns,
    };
    var options = vm.Options{};
    options.allowed_effects = allowed_effects;
    if (steps) |value| options.max_steps = value;
    if (tool_calls) |value| options.max_tool_calls = value;
    if (max_memory_mib) |value| {
        const bytes = std.math.mul(usize, value, 1024 * 1024) catch return badArgs();
        options.max_memory_bytes = bytes;
    }
    if (deadline_ms) |value| {
        const delta = std.math.mul(i96, @intCast(value), std.time.ns_per_ms) catch return badArgs();
        options.deadline_ns = std.Io.Clock.awake.now(io).nanoseconds + delta;
    }
    if (init.environ_map.get("RUYI_PROC_TIMEOUT_MS")) |raw| {
        const ms = std.fmt.parseInt(u64, raw, 10) catch 0;
        if (ms > 0 and ms <= @as(u64, @intCast(@divTrunc(max_proc_timeout_ns, std.time.ns_per_ms))))
            context.proc_timeout_ns = @intCast(ms * std.time.ns_per_ms);
    }
    if (init.environ_map.get("RUYI_NET_TIMEOUT_MS")) |raw| {
        const ms = std.fmt.parseInt(u64, raw, 10) catch 0;
        if (ms > 0 and ms <= @as(u64, @intCast(@divTrunc(max_net_timeout_ns, std.time.ns_per_ms))))
            context.net_timeout_ns = @intCast(ms * std.time.ns_per_ms);
    }
    defer context.closeHost();
    var stdin_reader = StdinReader{ .io = io };
    const host = vm.Host{
        .context = &context,
        .write_out = HostContext.writeOut,
        .write_err = HostContext.writeErr,
        .env_get = HostContext.envGet,
        .args = argv,
        .args_get = HostContext.argsGet,
        .read = .{ .context = &stdin_reader, .read = StdinReader.read },
        .clock_mono_ns = HostContext.clockMonoNs,
        .clock_wall_ns = HostContext.clockWallNs,
        .now_ns = HostContext.nowNs,
        .random_u64 = HostContext.randomU64,
        .fs = HostContext.fsCall,
        .proc = HostContext.procCall,
        .proc_stream = HostContext.procStreamCall,
        .net = HostContext.netCall,
        .tool = HostContext.toolEvent,
    };
    const heap = std.heap.smp_allocator;
    const result = vm.runWithOptions(heap, program, entry_name, &host, options, &diag) catch |err| {
        if (err == error.EffectDenied) {
            defer heap.free(diag);
            return report(source, "effect not allowed by host policy", err);
        }
        if (err == error.MemoryLimit) {
            defer heap.free(diag);
            return report(source, "memory limit exceeded", err);
        }
        defer heap.free(diag);
        return report(source, diag, err);
    };
    if (context.audit_failed) std.debug.print("ruyi: audit log write failed\n", .{});
    return @truncate(@as(u32, @bitCast(result)));
}

/// 脚本源整体可读时一次性校验；模块源返回 false，交给增量校验器。
const ReplayTool = struct { begin: usize = 0, end: usize = 0, denied: usize = 0, failed: usize = 0 };

/// 读取本程序写出的 JSONL 审计流，按能力名和工具名汇总。
fn replayAudit(a: Allocator, io: std.Io, path: Text) !void {
    const input = try Dir.cwd().readFileAlloc(io, path, a, .unlimited);
    var caps: std.StringHashMapUnmanaged(usize) = .empty;
    var cap_names: std.ArrayList(Text) = .empty;
    var tools: std.StringHashMapUnmanaged(ReplayTool) = .empty;
    var tool_names: std.ArrayList(Text) = .empty;
    var total: usize = 0;
    var expected_seq: u64 = 1;
    var lines = std.mem.splitScalar(u8, input, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0) continue;
        const seq = jsonU64Field(line, "\"seq\":") orelse return error.InvalidAudit;
        if (seq != expected_seq) return error.InvalidAudit;
        expected_seq += 1;
        const cap = jsonField(line, "\"cap\":\"") orelse continue;
        total += 1;
        const entry = try caps.getOrPut(a, cap);
        if (!entry.found_existing) {
            entry.value_ptr.* = 0;
            try cap_names.append(a, cap);
        }
        entry.value_ptr.* += 1;
        if (!std.mem.eql(u8, cap, "tool.call")) continue;
        const name = jsonField(line, "\"tool\":\"") orelse "";
        const phase = jsonField(line, "\"phase\":\"") orelse "";
        const ok = std.mem.indexOf(u8, line, "\"ok\":true") != null;
        const tool_entry = try tools.getOrPut(a, name);
        if (!tool_entry.found_existing) {
            tool_entry.value_ptr.* = .{};
            try tool_names.append(a, name);
        }
        if (std.mem.eql(u8, phase, "begin")) {
            tool_entry.value_ptr.begin += 1;
            if (!ok) tool_entry.value_ptr.denied += 1;
        } else {
            tool_entry.value_ptr.end += 1;
            if (!ok) tool_entry.value_ptr.failed += 1;
        }
    }
    std.mem.sort(Text, cap_names.items, {}, lessText);
    std.mem.sort(Text, tool_names.items, {}, lessText);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try out.appendSlice(a, try std.fmt.allocPrint(a, "events {d}\n", .{total}));
    for (cap_names.items) |name| {
        try out.appendSlice(a, try std.fmt.allocPrint(a, "cap {s} {d}\n", .{ name, caps.get(name).? }));
    }
    for (tool_names.items) |name| {
        const count = tools.get(name).?;
        try out.appendSlice(a, try std.fmt.allocPrint(a, "tool {s} begin {d} end {d} denied {d} failed {d}\n", .{ name, count.begin, count.end, count.denied, count.failed }));
    }
    try File.stdout().writeStreamingAll(io, out.items);
}

fn jsonField(line: Text, key: Text) ?Text {
    const at = std.mem.indexOf(u8, line, key) orelse return null;
    const start = at + key.len;
    const end = std.mem.indexOfScalarPos(u8, line, start, '"') orelse return null;
    return line[start..end];
}

fn jsonU64Field(line: Text, key: Text) ?u64 {
    const at = std.mem.indexOf(u8, line, key) orelse return null;
    const start = at + key.len;
    var end = start;
    while (end < line.len and std.ascii.isDigit(line[end])) end += 1;
    if (end == start) return null;
    return std.fmt.parseInt(u64, line[start..end], 10) catch null;
}

fn lessText(_: void, x: Text, y: Text) bool {
    return std.mem.lessThan(u8, x, y);
}

/// 脚本源整体可读时一次性校验；模块源返回 false，交给增量校验器。
fn verifyScript(a: std.mem.Allocator, path: Text, input: Text, diag: *Text) !bool {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    var detail: Text = "";
    const program = entrypoints.programTree(aa, path, input, &detail) catch |err| {
        // 模块源的语法错误由增量校验器报告，位置更准。
        const text = std.mem.trimStart(u8, input, " \t\r\n");
        if (std.mem.startsWith(u8, text, "(module")) return false;
        diag.* = try a.dupe(u8, detail);
        return err;
    };
    if (program.source == .module) return false;
    const resolved = packages.resolveParsed(aa, path, program.tree, &detail, false) catch |err| {
        diag.* = try a.dupe(u8, detail);
        return err;
    };
    compiler.validatePrefix(aa, resolved, &detail, null) catch |err| {
        diag.* = try a.dupe(u8, detail);
        return err;
    };
    return true;
}

fn verifyStream(a: std.mem.Allocator, io: std.Io, path: Text, diag: *Text) !void {
    const stdin = std.mem.eql(u8, path, "-");
    if (!stdin) {
        // 整个文件可读时先判断入口类型：脚本源走合成模块的一次性校验。
        const input = try Dir.cwd().readFileAlloc(io, path, a, .unlimited);
        if (try verifyScript(a, path, input, diag)) return;
    }
    const file = if (stdin) File.stdin() else try Dir.cwd().openFile(io, path, .{});
    defer if (!stdin) file.close(io);
    var verifier = Verify.init(std.heap.smp_allocator, if (stdin) "stdin.ruyi" else path);
    defer verifier.deinit();
    var detail: Text = "";
    errdefer diag.* = a.dupe(u8, detail) catch "verification failed";
    var buffer: [8192]u8 = undefined;
    var offset: usize = 0;
    while (true) {
        const n = file.readStreaming(io, &.{&buffer}) catch |err| switch (err) {
            error.EndOfStream => break,
            else => return err,
        };
        if (n == 0) continue;
        try verifier.feed(buffer[0..n], &detail);
        offset += n;
        if (stdin) try writePrefix(a, io, &verifier, offset);
    }
    try verifier.finish(&detail);
    if (stdin) try File.stdout().writeStreamingAll(io, "{\"status\":\"complete\"}\n");
}

fn appendJsonString(a: std.mem.Allocator, out: *std.ArrayList(u8), text: Text) !void {
    try out.append(a, '"');
    for (text) |ch| switch (ch) {
        '"' => try out.appendSlice(a, "\\\""),
        '\\' => try out.appendSlice(a, "\\\\"),
        '\n' => try out.appendSlice(a, "\\n"),
        '\r' => try out.appendSlice(a, "\\r"),
        '\t' => try out.appendSlice(a, "\\t"),
        0...8, 11...12, 14...0x1f => {
            var escaped: [6]u8 = undefined;
            try out.appendSlice(a, try std.fmt.bufPrint(&escaped, "\\u{x:0>4}", .{ch}));
        },
        else => try out.append(a, ch),
    };
    try out.append(a, '"');
}

fn appendJsonBool(a: std.mem.Allocator, out: *std.ArrayList(u8), value: bool) !void {
    try out.appendSlice(a, if (value) "true" else "false");
}

fn appendNumber(a: std.mem.Allocator, out: *std.ArrayList(u8), value: usize) !void {
    var buffer: [32]u8 = undefined;
    try out.appendSlice(a, try std.fmt.bufPrint(&buffer, "{d}", .{value}));
}

/// 输出一行流式校验结果，包含光标处的期望类型和下一步补全候选。
fn writePrefix(a: std.mem.Allocator, io: std.Io, verifier: *Verify, offset: usize) !void {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    var completions = try verifier.completions(a);
    defer completions.deinit(a);
    const feedback = verifier.feedback();
    try out.appendSlice(a, "{\"status\":\"prefix\",\"bytes\":");
    try appendNumber(a, &out, offset);
    try out.appendSlice(a, ",\"checked_bytes\":");
    try appendNumber(a, &out, feedback.checked_bytes);
    try out.appendSlice(a, ",\"deferred_import\":");
    try appendJsonBool(a, &out, feedback.deferred_import);
    try out.appendSlice(a, ",\"focus_kind\":");
    try appendJsonString(a, &out, feedback.focus_kind);
    try out.appendSlice(a, ",\"expected\":");
    try appendJsonString(a, &out, feedback.expected);
    try out.appendSlice(a, ",\"expected_error\":");
    try appendJsonString(a, &out, feedback.expected_error);
    try out.appendSlice(a, ",\"required_suffix\":");
    try appendJsonString(a, &out, feedback.required_suffix);
    try out.appendSlice(a, ",\"unresolved\":");
    try appendJsonBool(a, &out, feedback.unresolved);
    try out.appendSlice(a, ",\"snapshot_ready\":");
    try appendJsonBool(a, &out, feedback.snapshot_ready);
    try out.appendSlice(a, ",\"completions\":[");
    for (completions.items, 0..) |item, i| {
        if (i > 0) try out.append(a, ',');
        try out.appendSlice(a, "{\"text\":");
        try appendJsonString(a, &out, item.text);
        try out.appendSlice(a, ",\"kind\":");
        try appendJsonString(a, &out, @tagName(item.kind));
        try out.appendSlice(a, ",\"detail\":");
        try appendJsonString(a, &out, item.detail);
        try out.append(a, '}');
    }
    try out.appendSlice(a, "]}\n");
    try File.stdout().writeStreamingAll(io, out.items);
}

fn writeArtifact(a: std.mem.Allocator, io: std.Io, source: Text, dest: Text, bytes: Text) !void {
    const cwd = Dir.cwd();
    const existing = cwd.realPathFileAlloc(io, dest, a) catch |err| switch (err) {
        error.FileNotFound => null,
        else => return err,
    };
    if (existing) |target| {
        if (std.mem.eql(u8, target, try cwd.realPathFileAlloc(io, source, a))) return error.OutputIsSource;
    }
    var file = try cwd.createFileAtomic(io, dest, .{ .replace = true });
    defer file.deinit(io);
    try file.file.writeStreamingAll(io, bytes);
    try file.replace(io);
}

fn badArgs() error{Reported} {
    std.debug.print("{s}\n", .{usage});
    return error.Reported;
}

fn report(path: Text, diag: Text, err: anyerror) error{Reported} {
    std.debug.print("ruyi: {s}: {s}\n", .{ path, if (diag.len > 0) diag else @errorName(err) });
    return error.Reported;
}
