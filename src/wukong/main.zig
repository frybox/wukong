// wukong（悟空）——tmux 式 client-server agent 外壳（架构设计 §13）
//
// 入口分派：`wukong --internal-daemon` → 守护进程（由 client-first 拉起）；
// `wukong --internal-instance` → agent 实例进程（由 daemon 拉起）；
// `wukong info|kill-server|task <sub>` → 客户端；裸 `wukong` 等价 `wukong info`。
// M2.5 ② 落地任务对象与 agent 实例骨架；M2.5 ⑥ 落地 session 模型 +
// attach/detach（session list/create、attach 事件流、嵌套识别）。

/// `wukong model download <id>`：按 models.toml 源把 <id>.gguf 下载到
/// ~/.wukong/models/（WUKONG_MODELS_DIR 可覆盖）。退出码：0 成功 / 3 失败。
fn modelDownload(root: *const std.process.Init, id: []const u8) u8 {
    const gpa = root.gpa;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    // SIGINT → 优雅中断（Ctrl-C 期间 .part 保留，下次 resume 续传）
    g_download_interrupt.store(false, .seq_cst);
    _ = std.posix.sigaction(std.posix.SIG.INT, &.{ .handler = .{ .handler = onDownloadInterrupt }, .mask = std.posix.sigemptyset(), .flags = 0 }, null);

    // 1. 运行时真读 models.toml
    const toml_path = root.environ_map.get("WUKONG_MODELS_TOML");
    const catalog = model.loadDownloadCatalog(a, toml_path) catch |e| {
        std.debug.print("错误：解析 models.toml 失败（{s}）\n", .{@errorName(e)});
        return 3;
    } orelse {
        std.debug.print("错误：未找到 models.toml（env WUKONG_MODELS_TOML 或 wukong 同目录）\n", .{});
        return 3;
    };
    defer catalog.deinit();
    const entry = catalog.get(id) orelse {
        std.debug.print("错误：模型 {s} 在 models.toml 中不可下载（无可用源）\n", .{id});
        return 3;
    };

    // 2. 落盘目录 ~/.wukong/models/（<id>.gguf）
    const dir = model.modelsDir(a, root.environ_map) catch |e| {
        std.debug.print("错误：解析模型目录失败（{s}）\n", .{@errorName(e)});
        return 3;
    };
    defer a.free(dir);
    platform.ensureRuntimeDir(dir) catch |e| {
        std.debug.print("错误：创建模型目录 {s} 失败（{s}）\n", .{ dir, @errorName(e) });
        return 3;
    };
    const gguf = std.fs.path.join(a, &.{ dir, id }) catch return 3;
    defer a.free(gguf);
    const final = std.fmt.allocPrint(a, "{s}.gguf", .{gguf}) catch return 3;
    defer a.free(final);

    // 3. 已就绪 → 直接报告（按 catalog sha256 校验，损坏则删掉重下）
    if (ensureModelReady(entry, final)) {
        std.debug.print("已就绪：{s}\n", .{final});
        return 0;
    }

    // 4. 下载（多源 fallback + Range 断点续传 + 流式 sha256；stderr 节流进度）
    modelDownloadInner(root, a, entry, final) catch |e| {
        std.debug.print("错误：下载 {s} 失败（{s}）\n", .{ id, @errorName(e) });
        return 3;
    };
    std.debug.print("下载完成：{s}\n", .{final});
    return 0;
}

/// modelDownload / serveResolveModel 共用的下载主体（落盘目录已建好）。
fn modelDownloadInner(root: *const std.process.Init, a: std.mem.Allocator, entry: *const model.DownloadEntry, dest: []const u8) !void {
    const io = root.io;
    const timeout = downloadTimeout();
    try model.runModelDownload(io, a, entry, dest, timeout, .{ .cb = &onDownloadProgress }, &g_download_interrupt);
}

/// 已落盘文件是否可用（存在且 sha256 通过）：可用 → true；损坏 → 删掉返回 false；
/// catalog 无 sha → 存在即 true。
fn ensureModelReady(entry: *const model.DownloadEntry, final: []const u8) bool {
    var want_sha: ?[]const u8 = null;
    for (entry.sources) |s| {
        if (s.sha256 != null) {
            want_sha = s.sha256;
            break;
        }
    }
    if (!platform.fileExists(final)) return false;
    if (want_sha) |want| {
        const got = download.sha256File(final);
        if (got) |g| {
            if (download.sha256Matches(&g, want)) return true;
        }
        std.debug.print("警告：{s} 校验不匹配，重新下载\n", .{final});
        platform.unlinkPath(final);
        return false;
    }
    return true;
}

/// 下载读超时：10s（局域网/本机 mock 足够；真实大带宽下每块读远小于 10s）。
fn downloadTimeout() std.Io.Timeout {
    return .{ .duration = .{ .raw = std.Io.Duration.fromMilliseconds(10_000), .clock = .awake } };
}

/// SIGINT 中断标志 + handler（信号安全：仅原子置位）。
var g_download_interrupt = std.atomic.Value(bool).init(false);

fn onDownloadInterrupt(sig: std.posix.SIG) callconv(.c) void {
    _ = sig;
    g_download_interrupt.store(true, .seq_cst);
}

/// 进度回调状态（client 单线程下载，全局即可；\r 覆盖行）。
/// 节流不依赖时钟（回调拿不到 io）：有 total 按整百分比（≥1%/次），无 total 按 ≥1MiB/次。
const DownloadProgressState = struct {
    last_pct: u8 = 0,
    last_done: usize = 0,
};
var download_prog_state = DownloadProgressState{};

/// 进度回调（stderr，\r 覆盖行；整百分比 / 1MiB 增量节流）。
fn onDownloadProgress(_: ?*anyopaque, done: usize, total: ?usize) void {
    if (total) |t| {
        if (t == 0) return;
        const pct: u8 = @intCast(@min(100, (done * 100) / t));
        if (pct < download_prog_state.last_pct) return;
        download_prog_state.last_pct = pct;
        std.debug.print("\r下载中 {d}%（{d}/{d} 字节）", .{ pct, done, t });
    } else {
        if (done < download_prog_state.last_done or done - download_prog_state.last_done < 1_048_576) return;
        download_prog_state.last_done = done;
        std.debug.print("\r下载中 {d} 字节", .{done});
    }
}

/// `model serve --model <名>` 的解析结果。owned=true → path 为 gpa 分配，调用方
/// 须在 client.run 之后 root.gpa.free(path)；owned=false → path 指向 argv（免释放）。
const ResolvedModel = struct {
    path: []const u8,
    owned: bool,
};

/// `model serve --model <名>`：若 <名> 非绝对路径且是 models.toml 里的可下载 id，
/// 自动先下载到 <models_dir>/<id>.gguf 并返回该路径（owned=true，gpa 分配）；
/// 已是路径/不在 catalog → 原样返回（owned=false，argv 切片）。
/// 返回 null = 下载失败（已打印原因）。
fn serveResolveModel(root: *const std.process.Init, name: []const u8) ?ResolvedModel {
    if (std.mem.startsWith(u8, name, "/")) return .{ .path = name, .owned = false }; // 已是路径
    const gpa = root.gpa;
    const toml_path = root.environ_map.get("WUKONG_MODELS_TOML");
    var arena: std.heap.ArenaAllocator = .init(gpa);
    const a = arena.allocator();
    const catalog = (model.loadDownloadCatalog(a, toml_path) catch null) orelse {
        arena.deinit();
        return .{ .path = name, .owned = false }; // 读不到 → 当路径
    };
    defer {
        catalog.deinit();
        arena.deinit();
    }
    const entry = catalog.get(name) orelse return .{ .path = name, .owned = false }; // 无此 id → 当路径
    const dir = model.modelsDir(a, root.environ_map) catch return null;
    defer a.free(dir);
    platform.ensureRuntimeDir(dir) catch |e| {
        std.debug.print("错误：创建模型目录 {s} 失败（{s}）\n", .{ dir, @errorName(e) });
        return null;
    };
    const gguf = std.fs.path.join(a, &.{ dir, name }) catch return null;
    defer a.free(gguf);
    const final = std.fmt.allocPrint(a, "{s}.gguf", .{gguf}) catch return null;
    defer a.free(final);
    if (!ensureModelReady(entry, final)) {
        modelDownloadInner(root, a, entry, final) catch |e| {
            std.debug.print("错误：下载 {s} 失败（{s}）\n", .{ entry.id, @errorName(e) });
            return null;
        };
        std.debug.print("下载完成：{s}\n", .{final});
    }
    const owned = gpa.dupe(u8, final) catch return null;
    return .{ .path = owned, .owned = true };
}


const std = @import("std");
const daemon = @import("daemon.zig");
const instance = @import("instance.zig");
const client = @import("client.zig");
const i18n = @import("i18n.zig");
const sandbox = @import("sandbox.zig");
const model = @import("model.zig");
const platform = @import("platform.zig");
const download = @import("download.zig");
// haomao 角色入口（2026-09-09 起并入单一 wukong 可执行，产品方向 6.8 修订）：
// 本模块即 haomao 二进制原入口（src/main.zig），经 `--internal-haomao` 分派。
// 独立 haomao 产物（zig build haomao）仅供测试/体积量测，不随安装分发。
const haomao = @import("haomao_entry");

pub fn main(init: std.process.Init) !void {
    const code = dispatch(&init);
    std.process.exit(code);
}

/// 入口分派（FR-2.5 多语言）：`--lang <zh|en>` 全局旗标置于命令词之前
/// （如 `wukong --lang en info`）；缺省取环境变量 `WUKONG_LANG`，再缺省 zh。
fn dispatch(root: *const std.process.Init) u8 {
    var it = root.minimal.args.iterate();
    _ = it.next(); // argv[0]
    var lang = i18n.resolveLang(root.environ_map.get("WUKONG_LANG"));

    // 消费命令词前的 --lang 旗标；首个非旗标 token 即命令词（或 null → info）。
    var arg: ?[]const u8 = it.next();
    while (arg) |a| {
        if (std.mem.eql(u8, a, "--lang")) {
            const v = it.next() orelse {
                usage(lang);
                return 2;
            };
            lang = i18n.resolveLang(v);
            arg = it.next();
            continue;
        }
        if (std.mem.startsWith(u8, a, "--lang=")) {
            lang = i18n.resolveLang(a["--lang=".len..]);
            arg = it.next();
            continue;
        }
        break;
    }

    const a = arg orelse return client.run(root, .info, lang); // 裸 wukong → info
    if (std.mem.eql(u8, a, "--internal-daemon")) return daemon.run(root);
    if (std.mem.eql(u8, a, "--internal-instance")) return instance.run(root);
    // haomao 角色（2026-09-09 起并入单一 wukong 可执行，产品方向 6.8）：
    // JSONL 执行单元，stdin/stdout 协议，无 TUI/ACP/LLM。独立二进制已废止，
    // 仅保留 `zig build haomao` 产物供黑盒/体积量测。
    if (std.mem.eql(u8, a, "--internal-haomao")) return haomao.run(root.*);
    if (std.mem.eql(u8, a, "info")) return client.run(root, .info, lang);
    if (std.mem.eql(u8, a, "kill-server")) return client.run(root, .kill_server, lang);
    if (std.mem.eql(u8, a, "task")) return taskCommand(root, lang);
    if (std.mem.eql(u8, a, "session")) return sessionCommand(root, lang);
    if (std.mem.eql(u8, a, "model")) return modelCommand(root, lang);
    if (std.mem.eql(u8, a, "attach")) return attachCommand(root, false, lang);
    if (std.mem.eql(u8, a, "tui")) return attachCommand(root, true, lang);

    usage(lang);
    return 2;
}

/// 子命令解析器共同的前缀：跳过 argv[0] 与命令词前的全局 --lang 旗标
/// （`wukong --lang en task ...`），停在命令词之后（命令词已被消费）。
/// --lang 若出现在命令词之后（如 `task --lang en spawn`）不会被跳过——
/// 由各解析器按未知 token 报 usage。
fn advanceToSub(it: *std.process.Args.Iterator) void {
    _ = it.next(); // argv[0]
    while (true) {
        const a = it.next() orelse return;
        if (std.mem.eql(u8, a, "--lang")) {
            _ = it.next() orelse return;
        } else if (std.mem.startsWith(u8, a, "--lang=")) {
            continue;
        } else {
            return; // 已消费命令词
        }
    }
}

/// `wukong session list|create <name>`。
fn sessionCommand(root: *const std.process.Init, lang: i18n.Lang) u8 {
    var it = root.minimal.args.iterate();
    advanceToSub(&it);
    const sub = it.next() orelse {
        usage(lang);
        return 2;
    };

    if (std.mem.eql(u8, sub, "list")) return client.run(root, .session_list, lang);
    if (std.mem.eql(u8, sub, "create")) {
        const name = it.next() orelse {
            usage(lang);
            return 2;
        };
        if (it.next() != null) {
            usage(lang);
            return 2;
        }
        return client.run(root, .{ .session_create = name }, lang);
    }
    usage(lang);
    return 2;
}

/// `wukong attach|tui [会话] [--since N]`：进入会话事件流（回放 + 实时）。
/// attach = 纯文本流（stdin q/d/detach/exit 或 EOF 分离）；tui = vaxis 全屏
/// markdown/高亮渲染（q 分离）。会话参数可省略 → 嵌套会话或默认会话。
fn attachCommand(root: *const std.process.Init, tui_mode: bool, lang: i18n.Lang) u8 {
    var it = root.minimal.args.iterate();
    advanceToSub(&it);
    const session_ref = it.next(); // 可省略
    var since: u64 = 0;
    if (it.next()) |flag| {
        if (std.mem.eql(u8, flag, "--since")) {
            const n_str = it.next() orelse {
                usage(lang);
                return 2;
            };
            since = std.fmt.parseInt(u64, n_str, 10) catch {
                usage(lang);
                return 2;
            };
        } else {
            usage(lang);
            return 2;
        }
    }
    if (it.next() != null) {
        usage(lang);
        return 2;
    }
    if (tui_mode) {
        return client.run(root, .{ .tui = .{ .session = session_ref, .since = since } }, lang);
    }
    return client.run(root, .{ .attach = .{ .session = session_ref, .since = since } }, lang);
}

/// `wukong task <sub>`：spawn <name> / list / tree / events <id> [--since N] / kill <id>。
fn taskCommand(root: *const std.process.Init, lang: i18n.Lang) u8 {
    var it = root.minimal.args.iterate();
    advanceToSub(&it);
    const sub = it.next() orelse {
        usage(lang);
        return 2;
    };

    if (std.mem.eql(u8, sub, "spawn")) {
        // 语法：spawn <name...> [--session <id-or-name>] [--cmd <命令...> | --goal <目标...>]
        // [--mcp-server <spec>] [--houtou <url>] [--houtou-model <名>] [--sandbox <seccomp>]
        // [--mem-limit-mb <MB>] [--cpu-limit-secs <秒>]。name 取到首个
        // --session/--cmd/--goal/--mcp-server/--houtou/--sandbox/--mem-limit-mb/--cpu-limit-secs
        // 为止；--cmd/--goal 之后的剩余参数以
        // 空格拼接（--goal 为换行分隔步骤列表，多步经引号包裹的单个参数传入）。--cmd 与
        // --goal 互斥：--cmd 单步快捷、--goal 多步 plan（M2.5 ⑩）。--mcp-server 指定 MCP
        // server（FR-4.3，bash -lc 执行）。--houtou 指定脑端点 base_url（FR-2：缺省 →
        // 参考决策；置值 → LLM 决策经真实 HTTP+SSE，支持本地或远程主机），--houtou-model
        // 指定模型名（缺省 → 实例默认模型，mock 回显证明透传）。--sandbox 指定沙箱模式
        // （FR-7：当前仅 seccomp，实例启动即应用），--mem-limit-mb/--cpu-limit-secs
        // 指定资源上限。
        var name_parts: std.ArrayList([]const u8) = .empty;
        defer name_parts.deinit(root.gpa);
        var cmd_parts: std.ArrayList([]const u8) = .empty;
        defer cmd_parts.deinit(root.gpa);
        var goal_parts: std.ArrayList([]const u8) = .empty;
        defer goal_parts.deinit(root.gpa);
        var session_ref: ?[]const u8 = null;
        var mcp_ref: ?[]const u8 = null;
        var houtou_ref: ?[]const u8 = null;
        var houtou_model_ref: ?[]const u8 = null;
        var sandbox_ref: ?[]const u8 = null;
        var mem_limit_mb: ?u64 = null;
        var cpu_limit_secs: ?u64 = null;
        var in_cmd = false;
        var in_goal = false;
        while (it.next()) |p| {
            if (in_cmd and std.mem.eql(u8, p, "--goal")) {
                usage(lang); // --cmd 与 --goal 互斥
                return 2;
            }
            if (in_goal and std.mem.eql(u8, p, "--cmd")) {
                usage(lang); // --cmd 与 --goal 互斥
                return 2;
            }
            if (!in_cmd and !in_goal and std.mem.eql(u8, p, "--cmd")) {
                in_cmd = true;
                continue;
            }
            if (!in_cmd and !in_goal and std.mem.eql(u8, p, "--goal")) {
                in_goal = true;
                continue;
            }
            if (!in_cmd and !in_goal and std.mem.eql(u8, p, "--session")) {
                session_ref = it.next() orelse {
                    usage(lang);
                    return 2;
                };
                continue;
            }
            if (!in_cmd and !in_goal and std.mem.eql(u8, p, "--mcp-server")) {
                mcp_ref = it.next() orelse {
                    usage(lang);
                    return 2;
                };
                continue;
            }
            if (!in_cmd and !in_goal and std.mem.startsWith(u8, p, "--mcp-server=")) {
                mcp_ref = p["--mcp-server=".len..];
                if (mcp_ref.?.len == 0) {
                    usage(lang);
                    return 2;
                }
                continue;
            }
            // --houtou-model 需在 --houtou 之前判定（前者是后者前缀）
            if (!in_cmd and !in_goal and std.mem.eql(u8, p, "--houtou-model")) {
                houtou_model_ref = it.next() orelse {
                    usage(lang);
                    return 2;
                };
                continue;
            }
            if (!in_cmd and !in_goal and std.mem.startsWith(u8, p, "--houtou-model=")) {
                houtou_model_ref = p["--houtou-model=".len..];
                if (houtou_model_ref.?.len == 0) {
                    usage(lang);
                    return 2;
                }
                continue;
            }
            if (!in_cmd and !in_goal and std.mem.eql(u8, p, "--houtou")) {
                houtou_ref = it.next() orelse {
                    usage(lang);
                    return 2;
                };
                continue;
            }
            if (!in_cmd and !in_goal and std.mem.startsWith(u8, p, "--houtou=")) {
                houtou_ref = p["--houtou=".len..];
                if (houtou_ref.?.len == 0) {
                    usage(lang);
                    return 2;
                }
                continue;
            }
            // --sandbox <模式>（FR-7 沙箱）：模式经 supportedMode 校验（显式降级错误）
            if (!in_cmd and !in_goal and std.mem.eql(u8, p, "--sandbox")) {
                sandbox_ref = it.next() orelse {
                    usage(lang);
                    return 2;
                };
                continue;
            }
            if (!in_cmd and !in_goal and std.mem.startsWith(u8, p, "--sandbox=")) {
                sandbox_ref = p["--sandbox=".len..];
                if (sandbox_ref.?.len == 0) {
                    usage(lang);
                    return 2;
                }
                continue;
            }
            // --mem-limit-mb <MB>（RLIMIT_AS）：非负整数，非法 → usage
            if (!in_cmd and !in_goal and std.mem.eql(u8, p, "--mem-limit-mb")) {
                const v = it.next() orelse {
                    usage(lang);
                    return 2;
                };
                mem_limit_mb = std.fmt.parseUnsigned(u64, v, 10) catch {
                    usage(lang);
                    return 2;
                };
                continue;
            }
            if (!in_cmd and !in_goal and std.mem.startsWith(u8, p, "--mem-limit-mb=")) {
                mem_limit_mb = std.fmt.parseUnsigned(u64, p["--mem-limit-mb=".len..], 10) catch {
                    usage(lang);
                    return 2;
                };
                continue;
            }
            // --cpu-limit-secs <秒>（RLIMIT_CPU）：语义同 --mem-limit-mb
            if (!in_cmd and !in_goal and std.mem.eql(u8, p, "--cpu-limit-secs")) {
                const v = it.next() orelse {
                    usage(lang);
                    return 2;
                };
                cpu_limit_secs = std.fmt.parseUnsigned(u64, v, 10) catch {
                    usage(lang);
                    return 2;
                };
                continue;
            }
            if (!in_cmd and !in_goal and std.mem.startsWith(u8, p, "--cpu-limit-secs=")) {
                cpu_limit_secs = std.fmt.parseUnsigned(u64, p["--cpu-limit-secs=".len..], 10) catch {
                    usage(lang);
                    return 2;
                };
                continue;
            }
            if (in_cmd) {
                cmd_parts.append(root.gpa, p) catch return 3;
            } else if (in_goal) {
                goal_parts.append(root.gpa, p) catch return 3;
            } else {
                name_parts.append(root.gpa, p) catch return 3;
            }
        }
        if (name_parts.items.len == 0) {
            usage(lang);
            return 2;
        }
        if (in_cmd and cmd_parts.items.len == 0) {
            usage(lang); // --cmd 后必须跟命令串
            return 2;
        }
        if (in_goal and goal_parts.items.len == 0) {
            usage(lang); // --goal 后必须跟目标文本
            return 2;
        }
        if (in_cmd and in_goal) {
            usage(lang); // --cmd 与 --goal 互斥
            return 2;
        }
        const name = std.mem.join(root.gpa, " ", name_parts.items) catch return 3;
        defer root.gpa.free(name);
        const cmd: ?[]const u8 = if (cmd_parts.items.len == 0)
            null
        else blk: {
            const c = std.mem.join(root.gpa, " ", cmd_parts.items) catch return 3;
            break :blk c;
        };
        defer if (cmd) |c| root.gpa.free(c);
        const goal: ?[]const u8 = if (goal_parts.items.len == 0)
            null
        else blk: {
            const g = std.mem.join(root.gpa, " ", goal_parts.items) catch return 3;
            break :blk g;
        };
        defer if (goal) |g| root.gpa.free(g);
        // 沙箱模式校验（FR-7）：未知模式 → 显式降级错误（exit 2），不静默放行。
        if (sandbox_ref) |sbm| {
            if (!sandbox.supportedMode(sbm)) {
                printErr(lang, "err.unknown_sandbox_mode", .{sbm});
                return 2;
            }
        }
        return client.run(root, .{ .task_spawn = .{ .name = name, .cmd = cmd, .goal = goal, .session = session_ref, .mcp = mcp_ref, .houtou = houtou_ref, .houtou_model = houtou_model_ref, .sandbox = sandbox_ref, .mem_limit_mb = mem_limit_mb, .cpu_limit_secs = cpu_limit_secs } }, lang);
    }
    if (std.mem.eql(u8, sub, "list")) {
        return client.run(root, .task_list, lang);
    }
    if (std.mem.eql(u8, sub, "tree")) {
        return client.run(root, .task_tree, lang);
    }
    if (std.mem.eql(u8, sub, "events")) {
        const id_str = it.next() orelse {
            usage(lang);
            return 2;
        };
        const task_id = std.fmt.parseInt(u64, id_str, 10) catch {
            usage(lang);
            return 2;
        };
        var since: u64 = 0;
        if (it.next()) |flag| {
            if (std.mem.eql(u8, flag, "--since")) {
                const n_str = it.next() orelse {
                    usage(lang);
                    return 2;
                };
                since = std.fmt.parseInt(u64, n_str, 10) catch {
                    usage(lang);
                    return 2;
                };
            } else {
                usage(lang);
                return 2;
            }
        }
        return client.run(root, .{ .task_events = .{ .task_id = task_id, .since = since } }, lang);
    }
    if (std.mem.eql(u8, sub, "kill")) {
        const id_str = it.next() orelse {
            usage(lang);
            return 2;
        };
        const task_id = std.fmt.parseInt(u64, id_str, 10) catch {
            usage(lang);
            return 2;
        };
        return client.run(root, .{ .task_kill = task_id }, lang);
    }

    usage(lang);
    return 2;
}

/// `wukong model serve|status`：houtou托管（FR-2，M1c）。
/// serve [--bin <可执行>] [--port <端口>] [--crash-after <N>]：拉起并托管本地
/// 脑（缺省 bin → daemon 同目录 wukong-mock-houtou；缺省 port → 脑自选临时
/// 端口并经 --port-file 回写，daemon 动态学习）。status：查询托管状态。
fn modelCommand(root: *const std.process.Init, lang: i18n.Lang) u8 {
    var it = root.minimal.args.iterate();
    advanceToSub(&it);
    const sub = it.next() orelse {
        usage(lang);
        return 2;
    };

    if (std.mem.eql(u8, sub, "status")) {
        if (it.next() != null) {
            usage(lang);
            return 2;
        }
        return client.run(root, .model_status, lang);
    }
    if (std.mem.eql(u8, sub, "list")) {
        if (it.next() != null) {
            usage(lang);
            return 2;
        }
        return client.run(root, .model_list, lang);
    }
    if (std.mem.eql(u8, sub, "recommend")) {
        if (it.next() != null) {
            usage(lang);
            return 2;
        }
        return client.run(root, .model_recommend, lang);
    }
    if (std.mem.eql(u8, sub, "download")) {
        const id = it.next() orelse {
            usage(lang);
            return 2;
        };
        if (it.next() != null) {
            usage(lang);
            return 2;
        }
        return modelDownload(root, id);
    }
    if (std.mem.eql(u8, sub, "serve")) {
        var bin: ?[]const u8 = null;
        var port: ?u16 = null;
        var crash_after: ?u64 = null;
        var model_arg: ?[]const u8 = null;
        var n_ctx: u64 = 0;
        while (it.next()) |p| {
            if (std.mem.eql(u8, p, "--bin")) {
                bin = it.next() orelse {
                    usage(lang);
                    return 2;
                };
            } else if (std.mem.eql(u8, p, "--bin=")) {
                bin = p["--bin=".len..];
                if (bin.?.len == 0) {
                    usage(lang);
                    return 2;
                }
            } else if (std.mem.eql(u8, p, "--port")) {
                const n = it.next() orelse {
                    usage(lang);
                    return 2;
                };
                port = std.fmt.parseInt(u16, n, 10) catch {
                    usage(lang);
                    return 2;
                };
            } else if (std.mem.startsWith(u8, p, "--port=")) {
                port = std.fmt.parseInt(u16, p["--port=".len..], 10) catch {
                    usage(lang);
                    return 2;
                };
            } else if (std.mem.eql(u8, p, "--crash-after")) {
                const n = it.next() orelse {
                    usage(lang);
                    return 2;
                };
                crash_after = std.fmt.parseInt(u64, n, 10) catch {
                    usage(lang);
                    return 2;
                };
            } else if (std.mem.startsWith(u8, p, "--crash-after=")) {
                crash_after = std.fmt.parseInt(u64, p["--crash-after=".len..], 10) catch {
                    usage(lang);
                    return 2;
                };
            } else if (std.mem.eql(u8, p, "--model")) {
                model_arg = it.next() orelse {
                    usage(lang);
                    return 2;
                };
            } else if (std.mem.startsWith(u8, p, "--model=")) {
                model_arg = p["--model=".len..];
                if (model_arg.?.len == 0) {
                    usage(lang);
                    return 2;
                }
            } else if (std.mem.eql(u8, p, "--n-ctx")) {
                const n = it.next() orelse {
                    usage(lang);
                    return 2;
                };
                n_ctx = std.fmt.parseInt(u64, n, 10) catch {
                    usage(lang);
                    return 2;
                };
            } else if (std.mem.startsWith(u8, p, "--n-ctx=")) {
                n_ctx = std.fmt.parseInt(u64, p["--n-ctx=".len..], 10) catch {
                    usage(lang);
                    return 2;
                };
            } else {
                usage(lang);
                return 2;
            }
        }
        // 真实 llama-server 后端（model_arg 非空即真实）：须显式固定端口（llama-server
        // 无 --port-file，daemon 按固定端口健康探测）；llama-server 为随包可执行
        // （daemon 自 wukong 同目录解析，不接受 --bin）；crash_after 为 mock 专属
        // 崩溃注入，真实后端不接受。mock 模式不接受 --model 之外的真实参数。
        if (model_arg != null) {
            if (bin != null or port == null or crash_after != null) {
                usage(lang);
                return 2;
            }
        } else if (n_ctx != 0) {
            usage(lang);
            return 2;
        }
        // FR-2.1：--model 若为 models.toml 里的可下载 id（非路径）→ 自动先下载，
        // 解析成 ~/.wukong/models/<id>.gguf 路径再走真实后端；路径/未知 id 原样透传。
        const resolved = if (model_arg) |m| serveResolveModel(root, m) else null;
        if (model_arg != null and resolved == null) {
            std.debug.print("错误：模型 {s} 下载失败，无法启动真实后端\n", .{model_arg.?});
            return 3;
        }
        const rc = client.run(root, .{ .model_serve = .{ .bin = bin, .port = port, .crash_after = crash_after, .model = if (resolved) |r| r.path else null, .n_ctx = n_ctx } }, lang);
        // 仅当 serveResolveModel 返回 gpa 副本（owned=true）时释放
        if (resolved) |r| {
            if (r.owned) root.gpa.free(r.path);
        }
        return rc;
    }

    usage(lang);
    return 2;
}

/// 按语言逐行打印 usage（FR-2.5：文案经 i18n 目录，机器可读行不受影响）。
fn usage(lang: i18n.Lang) void {
    usageLine(lang, "usage.title");
    usageLine(lang, "usage.heading");
    usageLine(lang, "usage.bare");
    usageLine(lang, "usage.info");
    usageLine(lang, "usage.kill_server");
    usageLine(lang, "usage.task_spawn");
    usageLine(lang, "usage.task_list");
    usageLine(lang, "usage.task_tree");
    usageLine(lang, "usage.task_events");
    usageLine(lang, "usage.task_kill");
    usageLine(lang, "usage.session_list");
    usageLine(lang, "usage.session_create");
    usageLine(lang, "usage.model_serve");
    usageLine(lang, "usage.model_download");
    usageLine(lang, "usage.model_status");
    usageLine(lang, "usage.model_list");
    usageLine(lang, "usage.model_recommend");
    usageLine(lang, "usage.attach");
    usageLine(lang, "usage.tui");
    usageLine(lang, "usage.lang");
}

/// 打印单条 usage 文案（std.debug.print 需 comptime fmt → 按语言分支）。
fn usageLine(lang: i18n.Lang, comptime key: []const u8) void {
    switch (lang) {
        .zh => std.debug.print(i18n.zh(key), .{}),
        .en => std.debug.print(i18n.en(key), .{}),
    }
}

/// 打印带占位符的错误文案（同 usageLine 的语言分支，args 为打印参数）。
fn printErr(lang: i18n.Lang, comptime key: []const u8, args: anytype) void {
    switch (lang) {
        .zh => std.debug.print(i18n.zh(key), args),
        .en => std.debug.print(i18n.en(key), args),
    }
}

test {
    _ = @import("ipc.zig");
    _ = @import("instance_proto.zig");
    _ = @import("agent_loop.zig");
    // 工具/MCP 模块仅被 instance 惰性引用：测试构建须显式 import 才会分析其测试
    _ = @import("tools.zig");
    _ = @import("jsonrpc.zig");
    _ = @import("mcp.zig");
    // houtou.zig 测试（含真 HTTP+SSE 往返）须显式接入，否则 `zig build test`
    // 惰性分析不覆盖，解析类回归会漏网（实测：\r 未剥导致 health 解析失败）。
    _ = @import("houtou.zig");
    // instance.zig 的 decideStep 测试（LLM 决策全链路 / 脑不可达兜底 / SIGTERM 直退）
    // 同样依赖惰性分析显式接入——顶层 import 在 test 构建中不会强制分析其测试块。
    _ = @import("instance.zig");
    // model.zig 分级配脑纯函数测试（daemon 顶层引用，显式接入双保险）。
    _ = @import("model.zig");
    // tui.zig 事件→缓冲单测 + 其引用的 markdown.zig/highlight.zig 测试
    // （惰性分析须显式 import 才会执行子模块测试块）。
    _ = @import("tui.zig");
    // i18n.zig 多语言文案基座测试（纯逻辑目录/查找，显式接入）。
    _ = @import("i18n.zig");
    // sandbox.zig 任务沙箱测试（seccomp BPF 构建/模式校验，显式接入）。
    _ = @import("sandbox.zig");
}
