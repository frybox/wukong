// wukong 多语言文案基座（FR-2.5）——中英双语文案目录 + 查找（纯逻辑，无 IO）
//
// 设计约束：
//   - 目录为 comptime 常量表，`lookup(key)` 在编译期解析——key 拼错 → 编译错误。
//   - 文案可含 `{s}`/`{d}` 等格式占位符，中英文占位符结构须一致（调用方按
//     同一组实参打印）。
//   - 语言解析：`WUKONG_LANG` 环境变量或 `--lang <zh|en>` 旗标，缺省 zh；
//     未知值回落 zh。
//   - 只覆盖用户可见散文（usage / 错误 / TUI 界面文案）。机器可读输出行
//     （pid= / socket= / task_spawned id= / 表格 / `#seq` 事件行 / detached
//     session= 等）属协议表面，不进目录，保持跨语言稳定。

const std = @import("std");

pub const Lang = enum { zh, en };

pub const Entry = struct {
    key: []const u8,
    zh: []const u8,
    en: []const u8,
};

/// 语言选择：显式值（`--lang <v>` 或 `WUKONG_LANG=<v>`）仅 `en` 命中英文，
/// 其余（含缺省/未知值）一律 zh。
pub fn resolveLang(value: ?[]const u8) Lang {
    const v = value orelse return .zh;
    if (std.ascii.eqlIgnoreCase(v, "en")) return .en;
    return .zh;
}

const catalog = [_]Entry{
    // ---- 客户端错误文案（client.zig）----
    .{ .key = "err.compute_paths", .zh = "wukong：无法计算运行时路径\n", .en = "wukong: cannot compute runtime paths\n" },
    .{ .key = "err.daemon_unreachable", .zh = "wukong：无法连接守护进程 {s}\n", .en = "wukong: cannot reach daemon at {s}\n" },
    .{ .key = "err.protocol_mismatch", .zh = "wukong：协议版本不匹配（服务端 {d}，客户端 {d}）\n", .en = "wukong: protocol version mismatch (server={d}, client={d})\n" },
    .{ .key = "err.handshake_rejected", .zh = "wukong：握手被拒绝：{s}: {s}\n", .en = "wukong: handshake rejected: {s}: {s}\n" },
    .{ .key = "err.session_not_found", .zh = "wukong：会话不存在\n", .en = "wukong: session not found\n" },
    .{ .key = "err.unknown_sandbox_mode", .zh = "wukong：未知沙箱模式 {s}（支持：seccomp）\n", .en = "wukong: unknown sandbox mode {s} (supported: seccomp)\n" },
    .{ .key = "err.server_error", .zh = "wukong：服务端错误：{s}: {s}\n", .en = "wukong: server error: {s}: {s}\n" },
    .{ .key = "err.unexpected_response", .zh = "wukong：意外响应\n", .en = "wukong: unexpected response\n" },
    .{ .key = "err.daemon_closed_replay", .zh = "wukong：回放期间守护进程已关闭\n", .en = "wukong: daemon closed during replay\n" },
    .{ .key = "err.unexpected_during_replay", .zh = "wukong：回放期间出现意外响应\n", .en = "wukong: unexpected response during replay\n" },
    .{ .key = "err.poll_failed", .zh = "wukong：attach 轮询失败\n", .en = "wukong: attach poll failed\n" },
    .{ .key = "err.daemon_closed_attached", .zh = "wukong：attach 期间守护进程已关闭\n", .en = "wukong: daemon closed while attached\n" },
    .{ .key = "err.unexpected_attached", .zh = "wukong：attach 期间出现意外响应\n", .en = "wukong: unexpected response while attached\n" },
    .{ .key = "err.daemon_closed_detach", .zh = "wukong：detach 确认前守护进程已关闭\n", .en = "wukong: daemon closed before detach_ok\n" },
    .{ .key = "err.unexpected_detach", .zh = "wukong：detach 时出现意外响应\n", .en = "wukong: unexpected response on detach\n" },

    // ---- TUI 错误文案（tui.zig）----
    .{ .key = "err.tui_no_tty", .zh = "wukong tui：需要控制终端\n", .en = "wukong tui: requires a controlling terminal\n" },
    .{ .key = "err.tui_vaxis_init", .zh = "wukong tui：vaxis 初始化失败\n", .en = "wukong tui: vaxis init failed\n" },
    .{ .key = "err.tui_reader_spawn", .zh = "wukong tui：无法创建 reader 线程\n", .en = "wukong tui: cannot spawn reader\n" },
    .{ .key = "err.tui_loop_start", .zh = "wukong tui：无法启动终端主循环\n", .en = "wukong tui: cannot start terminal loop\n" },
    .{ .key = "err.tui_server_error", .zh = "wukong tui：服务端错误：{s}\n", .en = "wukong tui: server error: {s}\n" },
    .{ .key = "err.tui_daemon_closed", .zh = "wukong tui：attach 期间守护进程已关闭\n", .en = "wukong tui: daemon closed while attached\n" },

    // ---- TUI 界面文案（tui.zig 渲染）----
    .{ .key = "tui.title", .zh = " wukong TUI · session={d} · attach 事件流 ", .en = " wukong TUI · session={d} · attach event stream " },
    .{ .key = "tui.help", .zh = " q 退出 · space 暂停 · j/k ↑/↓ 滚动 · G 跟随 · g 顶部 ", .en = " q quit · space pause · j/k ↑/↓ scroll · G follow · g top " },
    .{ .key = "tui.follow", .zh = "跟随", .en = "follow" },
    .{ .key = "tui.scroll", .zh = "滚动", .en = "scroll" },

    // ---- usage（main.zig）----
    .{ .key = "usage.title", .zh = "wukong — 悟空 agent 外壳\n", .en = "wukong — Wukong agent shell\n" },
    .{ .key = "usage.heading", .zh = "用法：\n", .en = "Usage:\n" },
    .{ .key = "usage.lang", .zh = "  wukong --lang <zh|en> ...  选择输出语言（默认 zh，也可设环境变量 WUKONG_LANG）\n", .en = "  wukong --lang <zh|en> ...  choose output language (default zh; or set WUKONG_LANG)\n" },
    .{ .key = "usage.bare", .zh = "  wukong              查看守护进程信息（等价 wukong info）\n", .en = "  wukong              show daemon info (same as wukong info)\n" },
    .{ .key = "usage.info", .zh = "  wukong info         守护进程 pid / socket / 版本\n", .en = "  wukong info         daemon pid / socket / version\n" },
    .{ .key = "usage.kill_server", .zh = "  wukong kill-server  停止守护进程\n", .en = "  wukong kill-server  stop the daemon\n" },
    .{ .key = "usage.task_spawn", .zh = "  wukong task spawn <name> [--session <会话>] [--cmd <命令> | --goal <目标>] [--mcp-server <spec>] [--houtou <url>] [--houtou-model <名>] [--sandbox <seccomp>] [--mem-limit-mb <MB>] [--cpu-limit-secs <秒>]  派生任务到会话（--cmd 单步 / --goal 换行分隔多步 / --mcp-server 接入 MCP 工具 / --houtou houtou LLM 决策 / --sandbox 沙箱模式 / --mem-limit-mb|--cpu-limit-secs 资源上限）\n", .en = "  wukong task spawn <name> [--session <session>] [--cmd <command> | --goal <goal>] [--mcp-server <spec>] [--houtou <url>] [--houtou-model <name>] [--sandbox <seccomp>] [--mem-limit-mb <MB>] [--cpu-limit-secs <secs>]  spawn a task into a session (--cmd single step / --goal newline-separated steps / --mcp-server MCP tools / --houtou local-houtou LLM decisions / --sandbox sandbox mode / --mem-limit-mb|--cpu-limit-secs resource limits)\n" },
    .{ .key = "usage.task_list", .zh = "  wukong task list           列出任务（id/名称/状态/会话/事件数）\n", .en = "  wukong task list           list tasks (id/name/state/session/events)\n" },
    .{ .key = "usage.task_tree", .zh = "  wukong task tree           按嵌套父链树形列出任务（含子树记账）\n", .en = "  wukong task tree           list tasks as a nested tree (with subtree accounting)\n" },
    .{ .key = "usage.task_events", .zh = "  wukong task events <id> [--since N]  回放任务事件\n", .en = "  wukong task events <id> [--since N]  replay task events\n" },
    .{ .key = "usage.task_kill", .zh = "  wukong task kill <id>      终止任务（SIGTERM）\n", .en = "  wukong task kill <id>      kill a task (SIGTERM)\n" },
    .{ .key = "usage.session_list", .zh = "  wukong session list        列出会话（id/名称/任务数/事件数）\n", .en = "  wukong session list        list sessions (id/name/tasks/events)\n" },
    .{ .key = "usage.session_create", .zh = "  wukong session create <name>  新建会话\n", .en = "  wukong session create <name>  create a session\n" },
    .{ .key = "usage.model_serve", .zh = "  wukong model serve [--bin <可执行>] [--port <端口>] [--crash-after <N>]  拉起并托管houtou（LLM 决策后端；mock 缺省）\n  wukong model serve --model <GGUF|id> --port <端口> [--n-ctx <N>]  真实自研猴头推理后端（houtou 取 ~/.wukong/bin/houtou 或 wukong 同目录，固定端口；<id> 为 models.toml 里的模型 id 时自动下载）\n", .en = "  wukong model serve [--bin <executable>] [--port <port>] [--crash-after <N>]  spawn and host the local houtou (LLM decision backend; mock by default)\n  wukong model serve --model <GGUF|id> --port <port> [--n-ctx <N>]  real self-built houtou inference backend (houtou from ~/.wukong/bin/houtou or the wukong directory, fixed port; if <id> is a models.toml id it is downloaded first)\n" },
    .{ .key = "usage.model_download", .zh = "  wukong model download <id>   按 models.toml 源下载模型到 ~/.wukong/models/<id>.gguf（断点续传 + sha256 校验 + 多源回退）\n", .en = "  wukong model download <id>   download model from models.toml sources to ~/.wukong/models/<id>.gguf (resume + sha256 check + multi-source fallback)\n" },
    .{ .key = "usage.model_status", .zh = "  wukong model status        查询houtou 托管状态（运行/健康/重启次数）\n", .en = "  wukong model status        query local-houtou hosting state (running/healthy/restarts)\n" },
    .{ .key = "usage.model_list", .zh = "  wukong model list          列出内置模型目录（名称/家族/参数量/上下文/约略体积）\n", .en = "  wukong model list          list built-in model catalog (name/family/params/context/size)\n" },
    .{ .key = "usage.model_recommend", .zh = "  wukong model recommend     分级配脑：按本机内存/显存档位推荐模型与量化\n", .en = "  wukong model recommend     tier-based: recommend model & quant by local RAM/VRAM\n" },
    .{ .key = "usage.attach", .zh = "  wukong attach [会话] [--since N]  进入会话事件流（q/d/detach/exit 或 EOF 分离）\n", .en = "  wukong attach [session] [--since N]  enter the session event stream (q/d/detach/exit or EOF to detach)\n" },
    .{ .key = "usage.tui", .zh = "  wukong tui [会话] [--since N]  进入会话事件流（vaxis 全屏 markdown/高亮渲染；q 分离）\n", .en = "  wukong tui [session] [--since N]  enter the session event stream (vaxis full-screen markdown/highlight; q to detach)\n" },
};

/// 编译期按 key 取目录项；未知 key → 编译错误（防拼错/漏配）。
pub fn lookup(comptime key: []const u8) Entry {
    inline for (catalog) |e| {
        if (comptime std.mem.eql(u8, e.key, key)) return e;
    }
    @compileError("unknown i18n key: " ++ key);
}

/// 中文文案（comptime 可求值，供需要 comptime fmt 的 print/allocPrint 用）。
pub fn zh(comptime key: []const u8) []const u8 {
    return comptime lookup(key).zh;
}

/// 英文文案（comptime 可求值，供需要 comptime fmt 的 print/allocPrint 用）。
pub fn en(comptime key: []const u8) []const u8 {
    return comptime lookup(key).en;
}

/// 按语言取文案（运行期字符串，用于拼接等非格式场景）。
pub fn t(lang: Lang, comptime key: []const u8) []const u8 {
    return switch (lang) {
        .zh => zh(key),
        .en => en(key),
    };
}

const testing = std.testing;

test "resolveLang：缺省/未知回落 zh，仅 en 命中英文（大小写不敏感）" {
    try testing.expectEqual(Lang.zh, resolveLang(null));
    try testing.expectEqual(Lang.zh, resolveLang(""));
    try testing.expectEqual(Lang.zh, resolveLang("fr"));
    try testing.expectEqual(Lang.zh, resolveLang("zh"));
    try testing.expectEqual(Lang.en, resolveLang("en"));
    try testing.expectEqual(Lang.en, resolveLang("EN"));
    try testing.expectEqual(Lang.en, resolveLang("En"));
}

test "t：中英文文案按语言返回" {
    try testing.expectEqualStrings("wukong：会话不存在\n", t(.zh, "err.session_not_found"));
    try testing.expectEqualStrings("wukong: session not found\n", t(.en, "err.session_not_found"));
    try testing.expectEqualStrings("wukong — 悟空 agent 外壳\n", t(.zh, "usage.title"));
    try testing.expectEqualStrings("wukong — Wukong agent shell\n", t(.en, "usage.title"));
}

test "zh/en：comptime 单语言取值与 t 一致" {
    try testing.expectEqualStrings("跟随", zh("tui.follow"));
    try testing.expectEqualStrings("scroll", en("tui.scroll"));
    try testing.expectEqualStrings(zh("err.server_error"), t(.zh, "err.server_error"));
    try testing.expectEqualStrings(en("err.server_error"), t(.en, "err.server_error"));
}

test "格式占位符：中英文同一 key 占位符结构一致（{s}/{d} 数量相同）" {
    inline for (catalog) |e| {
        const zh_n = countPlaceholders(e.zh);
        const en_n = countPlaceholders(e.en);
        try testing.expectEqual(zh_n, en_n);
    }
}

/// 数 `{s}`/`{d}` 等单字母占位符个数（不含 `{{`/`}}` 转义）。
fn countPlaceholders(s: []const u8) usize {
    var n: usize = 0;
    var i: usize = 0;
    while (i + 1 < s.len) : (i += 1) {
        if (s[i] == '{' and s[i + 1] != '{') n += 1;
    }
    return n;
}
