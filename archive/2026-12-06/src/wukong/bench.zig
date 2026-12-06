// wukong bench（M2.5 ⑨，NFR-1）——实例级往返延迟：直接 fork vs haomao JSONL
// 托管。仅经 `zig build bench` 构建/运行（tests/bench/wukong_bench.sh 驱动），
// wukong 本体不 import 本文件，不进发布门槛。
//
// 量测对象（对应 6.4「直接 fork 快路径（可选，bench 门控）」与需求 NFR-1）：
//   direct(exec)   —— 直接 fork+exec+wait /bin/true（快路径下限：无 shell、
//                      无管道、无 JSONL）
//   direct+bash(no-profile) —— fork+exec+wait `bash --noprofile -lc true`
//                      登录 shell 同形态、跳过全部 profile（--noprofile 不进
//                      /etc/profile* 与 ~/.profile）；wukong 自有的 shell 成本
//   direct+bash(profile) —— fork+exec+wait `bash -lc true`（真实环境，含用户
//                      .bashrc/.profile 初始化；haomao 内部同款命令，box 特定）
//   direct+pipe(exec) —— fork+exec /bin/true + 读 stdout 至 EOF + wait
//                      （快路径若要拿输出：有管道开销、无 shell/JSONL）
//   haomao JSONL    —— 实例现行默认路径：haomao_driver.runShell 驱动兄弟二进制
//                      haomao 跑 "true"（spawn → JSONL hello/execute/exited/
//                      shutdown → wait；bash -lc 包装与真实实例一致）
// 分解用法：haomao − direct+bash(profile) ≈ JSONL+进程托管开销（wukong 自有）；
//          direct+bash(profile) − no-profile ≈ 用户 profile 初始化税（box 特定，
//          本机 ~13-24ms；快路径若仍走登录 shell 同样要付，勿计入 wukong 增益）。
// ratio = haomao/直接 fork 各路，即「高频小命令是否需要直接 fork 快路径」的数据依据。
//
// 用法: wukong-bench [--iters=N]（缺省 500；首次运行含 5 次预热）

const std = @import("std");
const Io = std.Io;
const platform = @import("platform.zig");
const haomao_driver = @import("haomao_driver.zig");

const default_iters: usize = 500;
const warmup_iters: usize = 5;

pub fn main(init: std.process.Init) !void {
    const code = run(&init);
    std.process.exit(code);
}

const Stats = struct {
    median_us: f64,
    mean_us: f64,
    p90_us: f64,
};

pub fn run(root: *const std.process.Init) u8 {
    const io = root.io;
    const gpa = root.gpa;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    const iters = parseIters(root.minimal.args) orelse default_iters;

    // haomao 角色宿主 = 同目录 wukong（bench 本体是 wukong-bench，self-exe 不成立）；
    // 2026-09-09 起 haomao 并入单一 wukong 可执行（产品方向 6.8 修订），
    // 驱动经 `--internal-haomao` 分派（haomao_driver.runShell）。
    const haomao_exe = platform.siblingExePath(a, "wukong") catch {
        std.debug.print("bench: 无法定位 wukong（请经 zig build bench 在 zig-out/bin 下运行）\n", .{});
        return 3;
    };
    defer a.free(haomao_exe);

    // 预热（页缓存 / COW 页 / 首次映射 / 登录 shell 稳态），不计入样本
    warmupDirect(io, warmup_iters);
    warmupBashNoProfile(io, warmup_iters);
    warmupBashProfile(io, warmup_iters);
    warmupDirectPipe(io, gpa, warmup_iters);
    warmupHaomao(io, gpa, a, haomao_exe, warmup_iters);

    const exec_ns = benchDirect(io, a, iters) catch return 3;
    const bn_ns = benchBashNoProfile(io, a, iters) catch return 3;
    const bp_ns = benchBashProfile(io, a, iters) catch return 3;
    const pipe_ns = benchDirectPipe(io, gpa, a, iters) catch return 3;
    const haomao_ns = benchHaomao(io, gpa, a, haomao_exe, iters) catch return 3;

    const ex = summarize(a, exec_ns) catch return 3;
    const bn = summarize(a, bn_ns) catch return 3;
    const bp = summarize(a, bp_ns) catch return 3;
    const pp = summarize(a, pipe_ns) catch return 3;
    const hm = summarize(a, haomao_ns) catch return 3;

    std.debug.print("iters={d}\n", .{iters});
    std.debug.print("direct(exec)          : median={d:.2}us mean={d:.2}us p90={d:.2}us\n", .{ ex.median_us, ex.mean_us, ex.p90_us });
    std.debug.print("direct+bash(no-profile): median={d:.2}us mean={d:.2}us p90={d:.2}us\n", .{ bn.median_us, bn.mean_us, bn.p90_us });
    std.debug.print("direct+bash(profile)  : median={d:.2}us mean={d:.2}us p90={d:.2}us\n", .{ bp.median_us, bp.mean_us, bp.p90_us });
    std.debug.print("direct+pipe(exec)     : median={d:.2}us mean={d:.2}us p90={d:.2}us\n", .{ pp.median_us, pp.mean_us, pp.p90_us });
    std.debug.print("haomao JSONL          : median={d:.2}us mean={d:.2}us p90={d:.2}us\n", .{ hm.median_us, hm.mean_us, hm.p90_us });
    std.debug.print("ratio haomao/direct(exec)         : median={d:.2}x mean={d:.2}x\n", .{ hm.median_us / ex.median_us, hm.mean_us / ex.mean_us });
    std.debug.print("ratio haomao/direct+bash(no-profi) : median={d:.2}x mean={d:.2}x\n", .{ hm.median_us / bn.median_us, hm.mean_us / bn.mean_us });
    std.debug.print("ratio haomao/direct+pipe(exec)     : median={d:.2}x mean={d:.2}x\n", .{ hm.median_us / pp.median_us, hm.mean_us / pp.mean_us });
    std.debug.print("分解: JSONL+托管 ≈ haomao − profile = {d:.2}us;  profile 税 ≈ profile − no-profile = {d:.2}us\n", .{ hm.median_us - bp.median_us, bp.median_us - bn.median_us });
    return 0;
}

fn nowNs(io: Io) i96 {
    return Io.Timestamp.now(io, .awake).nanoseconds;
}

/// 直接 fork 快路径下限：spawn+exec+wait /bin/true，无 shell 无管道无输出捕获。
fn benchDirect(io: Io, a: std.mem.Allocator, iters: usize) ![]i96 {
    const out = try a.alloc(i96, iters);
    for (out) |*v| {
        const t0 = nowNs(io);
        var child = std.process.spawn(io, .{
            .argv = &.{"/bin/true"},
            .stdin = .ignore,
            .stdout = .ignore,
            .stderr = .ignore,
        }) catch {
            v.* = 0;
            continue;
        };
        _ = child.wait(io) catch {
            v.* = 0;
            continue;
        };
        v.* = nowNs(io) - t0;
    }
    return out;
}

/// 登录 shell 同形态、跳过全部 profile（--noprofile）：wukong 自有的 shell 成本，
/// 与用户 .bashrc/.profile 解耦，可复现。
fn benchBashNoProfile(io: Io, a: std.mem.Allocator, iters: usize) ![]i96 {
    const out = try a.alloc(i96, iters);
    for (out) |*v| {
        const t0 = nowNs(io);
        var child = std.process.spawn(io, .{
            .argv = &.{"/bin/bash", "--noprofile", "-lc", "true"},
            .stdin = .ignore,
            .stdout = .ignore,
            .stderr = .ignore,
        }) catch {
            v.* = 0;
            continue;
        };
        _ = child.wait(io) catch {
            v.* = 0;
            continue;
        };
        v.* = nowNs(io) - t0;
    }
    return out;
}

/// 真实环境登录 shell（bash -lc，haomao 内部同款命令）：含用户 profile 初始化。
/// box/用户特定、且随连续调用累积变慢，仅作 profile 税量测，非 wukong 自有成本。
fn benchBashProfile(io: Io, a: std.mem.Allocator, iters: usize) ![]i96 {
    const out = try a.alloc(i96, iters);
    for (out) |*v| {
        const t0 = nowNs(io);
        var child = std.process.spawn(io, .{
            .argv = &.{"/bin/bash", "-lc", "true"},
            .stdin = .ignore,
            .stdout = .ignore,
            .stderr = .ignore,
        }) catch {
            v.* = 0;
            continue;
        };
        _ = child.wait(io) catch {
            v.* = 0;
            continue;
        };
        v.* = nowNs(io) - t0;
    }
    return out;
}

/// 直接 fork + 管道捕获：spawn+exec → 读 stdout 至 EOF → wait。快路径若要
/// 拿命令输出，这是同等工作量的下限（有管道开销，无 shell/JSONL 进程）。
fn benchDirectPipe(io: Io, gpa: std.mem.Allocator, a: std.mem.Allocator, iters: usize) ![]i96 {
    const out = try a.alloc(i96, iters);
    const rbuf = try gpa.alloc(u8, 4096);
    defer gpa.free(rbuf);
    for (out) |*v| {
        const t0 = nowNs(io);
        var child = std.process.spawn(io, .{
            .argv = &.{"/bin/true"},
            .stdin = .ignore,
            .stdout = .pipe,
            .stderr = .ignore,
        }) catch {
            v.* = 0;
            continue;
        };
        const out_file = child.stdout orelse {
            _ = child.wait(io) catch {};
            v.* = 0;
            continue;
        };
        child.stdout = null; // 取走：wait 收尾不再重复 close
        var fr: Io.File.Reader = .init(out_file, io, rbuf);
        fr.interface.readSliceAll(rbuf) catch {};
        out_file.close(io);
        _ = child.wait(io) catch {};
        v.* = nowNs(io) - t0;
    }
    return out;
}

/// haomao JSONL 托管：实例现行默认（spawn haomao → 握手 → execute → 收尾）。
fn benchHaomao(io: Io, gpa: std.mem.Allocator, a: std.mem.Allocator, haomao_exe: []const u8, iters: usize) ![]i96 {
    const out = try a.alloc(i96, iters);
    for (out) |*v| {
        var server_err: ?haomao_driver.ServerError = null;
        const t0 = nowNs(io);
        const res = haomao_driver.runShell(io, gpa, a, haomao_exe, "true", haomao_driver.default_timeout_ms, &server_err, .{}) catch {
            v.* = 0;
            continue;
        };
        _ = res;
        v.* = nowNs(io) - t0;
    }
    return out;
}

fn warmupDirect(io: Io, n: usize) void {
    var i: usize = 0;
    while (i < n) : (i += 1) {
        var child = std.process.spawn(io, .{
            .argv = &.{"/bin/true"},
            .stdin = .ignore,
            .stdout = .ignore,
            .stderr = .ignore,
        }) catch continue;
        _ = child.wait(io) catch {};
    }
}

fn warmupBashNoProfile(io: Io, n: usize) void {
    var i: usize = 0;
    while (i < n) : (i += 1) {
        var child = std.process.spawn(io, .{
            .argv = &.{"/bin/bash", "--noprofile", "-lc", "true"},
            .stdin = .ignore,
            .stdout = .ignore,
            .stderr = .ignore,
        }) catch continue;
        _ = child.wait(io) catch {};
    }
}

fn warmupBashProfile(io: Io, n: usize) void {
    var i: usize = 0;
    while (i < n) : (i += 1) {
        var child = std.process.spawn(io, .{
            .argv = &.{"/bin/bash", "-lc", "true"},
            .stdin = .ignore,
            .stdout = .ignore,
            .stderr = .ignore,
        }) catch continue;
        _ = child.wait(io) catch {};
    }
}

fn warmupDirectPipe(io: Io, gpa: std.mem.Allocator, n: usize) void {
    const rbuf = gpa.alloc(u8, 4096) catch return;
    defer gpa.free(rbuf);
    var i: usize = 0;
    while (i < n) : (i += 1) {
        var child = std.process.spawn(io, .{
            .argv = &.{"/bin/true"},
            .stdin = .ignore,
            .stdout = .pipe,
            .stderr = .ignore,
        }) catch continue;
        const out_file = child.stdout orelse {
            _ = child.wait(io) catch {};
            continue;
        };
        child.stdout = null;
        var fr: Io.File.Reader = .init(out_file, io, rbuf);
        fr.interface.readSliceAll(rbuf) catch {};
        out_file.close(io);
        _ = child.wait(io) catch {};
    }
}

fn warmupHaomao(io: Io, gpa: std.mem.Allocator, a: std.mem.Allocator, exe: []const u8, n: usize) void {
    var i: usize = 0;
    while (i < n) : (i += 1) {
        var server_err: ?haomao_driver.ServerError = null;
        _ = haomao_driver.runShell(io, gpa, a, exe, "true", haomao_driver.default_timeout_ms, &server_err, .{}) catch {};
    }
}

/// 纳秒样本 → 摘要统计（µs）。median/p90 基于排序副本，不动原样本。
fn summarize(a: std.mem.Allocator, ns: []i96) !Stats {
    if (ns.len == 0) return error.InvalidArgument;
    const sorted = try a.alloc(i96, ns.len);
    @memcpy(sorted, ns);
    std.mem.sort(i96, sorted, {}, std.sort.asc(i96));
    var sum: i96 = 0;
    for (ns) |v| sum += v;
    const n: f64 = @floatFromInt(ns.len);
    const median_v = sorted[ns.len / 2];
    const p90_v = sorted[@min((ns.len * 9) / 10, ns.len - 1)];
    return .{
        .median_us = @as(f64, @floatFromInt(median_v)) / 1000.0,
        .mean_us = @as(f64, @floatFromInt(sum)) / 1000.0 / n,
        .p90_us = @as(f64, @floatFromInt(p90_v)) / 1000.0,
    };
}

fn parseIters(args: std.process.Args) ?usize {
    var it = args.iterate();
    _ = it.next(); // argv[0]
    while (it.next()) |arg| {
        const prefix = "--iters=";
        if (std.mem.startsWith(u8, arg, prefix)) {
            return std.fmt.parseInt(usize, arg[prefix.len..], 10) catch null;
        }
    }
    return null;
}
