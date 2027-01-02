//! `wukong tui <file.gguf>`：仿 Strata 监控界面的交互式对话终端。
//!
//! 结构分三层：
//!   * 终端层（raw mode、备选屏幕、尺寸探测、非阻塞按键轮询）；
//!   * 状态层（对话历史、流式输出共享缓冲、会话与性能统计、斜杠命令）；
//!   * 渲染层（`src/tui/render.zig`，纯函数，不依赖终端）。
//!
//! 模型加载与每轮生成都放在工作线程里执行：主线程负责每秒重绘旋转指示符、
//! 响应窗口缩放和 Ctrl+C 取消，避免预填充期间界面冻住。

const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const wk = @import("engine");
const inference = @import("inference.zig");
const tui = wk.tui;
const render = tui.render;
const grid_mod = tui.grid;
const input = tui.input;
const gpu_info = tui.gpu_info;
const width = tui.width;
const http = @import("../server/http.zig");
const vision = @import("../server/vision.zig");

fn nowNs(io: Io) i96 {
    return Io.Clock.Timestamp.now(io, .awake).raw.nanoseconds;
}

// ==== 终端层 ====

// Windows 控制台：输出开启 VT 序列处理，输入用 ReadConsoleInputW 读取按键记录
// （不依赖 POSIX termios/poll；ANSI 渲染与按键解析逻辑与 POSIX 共享）。
const win_std_input_handle: u32 = 0xFFFF_FFF6; // STD_INPUT_HANDLE (-10)
const win_std_output_handle: u32 = 0xFFFF_FFF5; // STD_OUTPUT_HANDLE (-11)
const win_enable_processed_input: u32 = 0x0001;
const win_enable_line_input: u32 = 0x0002;
const win_enable_echo_input: u32 = 0x0004;
const win_enable_window_input: u32 = 0x0008;
const win_enable_mouse_input: u32 = 0x0010;
const win_enable_quick_edit: u32 = 0x0040;
const win_enable_extended_flags: u32 = 0x0080;
const win_enable_processed_output: u32 = 0x0001;
const win_enable_wrap_eol: u32 = 0x0002;
const win_enable_vt_processing: u32 = 0x0004;
const win_disable_newline_auto_return: u32 = 0x0008;
const win_key_event: u16 = 1;
const win_mouse_event: u16 = 2;
const win_window_buffer_size_event: u16 = 4;
const win_mouse_wheeled: u32 = 0x0004;
const win_left_ctrl: u32 = 0x0008;
const win_right_ctrl: u32 = 0x0004;
const win_left_alt: u32 = 0x0002;
const win_right_alt: u32 = 0x0001;
const win_shift: u32 = 0x0010;
const win_vk_back: u16 = 0x08;
const win_vk_tab: u16 = 0x09;
const win_vk_return: u16 = 0x0D;
const win_vk_escape: u16 = 0x1B;
const win_vk_prior: u16 = 0x21;
const win_vk_next: u16 = 0x22;
const win_vk_end: u16 = 0x23;
const win_vk_home: u16 = 0x24;
const win_vk_left: u16 = 0x25;
const win_vk_up: u16 = 0x26;
const win_vk_right: u16 = 0x27;
const win_vk_down: u16 = 0x28;
const win_vk_delete: u16 = 0x2E;
const win_vk_f1: u16 = 0x70;
const win_vk_f2: u16 = 0x71;
const win_mouse_left_button: u32 = 0x0001;

const WinCoord = extern struct { x: i16, y: i16 };
const WinSmallRect = extern struct { left: i16, top: i16, right: i16, bottom: i16 };
const WinConsoleScreenBufferInfo = extern struct {
    size: WinCoord,
    cursor_position: WinCoord,
    attributes: u16,
    window: WinSmallRect,
    max_window_size: WinCoord,
};
const WinKeyEventRecord = extern struct {
    key_down: c_int,
    repeat_count: u16,
    virtual_key_code: u16,
    virtual_scan_code: u16,
    unicode_char: u16,
    control_key_state: u32,
};
const WinMouseEventRecord = extern struct {
    mouse_position: WinCoord,
    button_state: u32,
    control_key_state: u32,
    event_flags: u32,
};
const WinWindowBufferSizeRecord = extern struct { size: WinCoord };
const WinInputEvent = extern union {
    key: WinKeyEventRecord,
    mouse: WinMouseEventRecord,
    window_size: WinWindowBufferSizeRecord,
    raw: [16]u8,
};
const WinInputRecord = extern struct {
    event_type: u16,
    padding: u16,
    event: WinInputEvent,
};

extern "kernel32" fn GetStdHandle(nStdHandle: u32) callconv(.winapi) ?*anyopaque;
extern "kernel32" fn GetConsoleMode(hConsoleHandle: *anyopaque, lpMode: *u32) callconv(.winapi) c_int;
extern "kernel32" fn SetConsoleMode(hConsoleHandle: *anyopaque, dwMode: u32) callconv(.winapi) c_int;
extern "kernel32" fn GetConsoleScreenBufferInfo(hConsoleOutput: *anyopaque, lpConsoleScreenBufferInfo: *WinConsoleScreenBufferInfo) callconv(.winapi) c_int;
extern "kernel32" fn GetNumberOfConsoleInputEvents(hConsoleInput: *anyopaque, lpcNumberOfEvents: *u32) callconv(.winapi) c_int;
extern "kernel32" fn ReadConsoleInputW(hConsoleInput: *anyopaque, lpBuffer: [*]WinInputRecord, nLength: u32, lpNumberOfEventsRead: *u32) callconv(.winapi) c_int;
extern "kernel32" fn GetConsoleOutputCP() callconv(.winapi) u32;
extern "kernel32" fn SetConsoleOutputCP(wCodePageID: u32) callconv(.winapi) c_int;
extern "kernel32" fn Sleep(dwMilliseconds: u32) callconv(.winapi) void;

const WinMemoryStatusEx = extern struct {
    length: u32,
    memory_load: u32,
    total_phys: u64,
    avail_phys: u64,
    total_page_file: u64,
    avail_page_file: u64,
    total_virtual: u64,
    avail_virtual: u64,
    avail_extended_virtual: u64,
};
const WinFileTime = extern struct { low: u32, high: u32 };
const WinSystemTime = extern struct {
    year: u16,
    month: u16,
    day_of_week: u16,
    day: u16,
    hour: u16,
    minute: u16,
    second: u16,
    milliseconds: u16,
};
extern "kernel32" fn GlobalMemoryStatusEx(lpBuffer: *WinMemoryStatusEx) callconv(.winapi) c_int;
extern "kernel32" fn GetSystemTimes(lpIdleTime: ?*WinFileTime, lpKernelTime: ?*WinFileTime, lpUserTime: ?*WinFileTime) callconv(.winapi) c_int;
extern "kernel32" fn GetLocalTime(lpSystemTime: *WinSystemTime) callconv(.winapi) void;

/// glibc / Darwin 的 `struct tm` 还带 `tm_gmtoff` 和 `tm_zone` 两个字段；
/// 只声明到 `tm_isdst` 会让 localtime_r 越界写栈，把活动日志文本写坏。
const CTm = extern struct {
    sec: c_int,
    min: c_int,
    hour: c_int,
    mday: c_int,
    mon: c_int,
    year: c_int,
    wday: c_int,
    yday: c_int,
    isdst: c_int,
    gmtoff: c_long,
    zone: ?[*:0]const u8,
};
extern "c" fn localtime_r(timep: *const c_long, result: *CTm) ?*CTm;
comptime {
    // glibc/Darwin 的 struct tm 至少 56 字节；结构体缩水会让 localtime_r 再次写坏栈上日志。
    // Windows 使用 GetLocalTime，不走 localtime_r，LLP64 下结构体更小是正常的。
    if (builtin.os.tag != .windows and @sizeOf(CTm) < 56) @compileError("CTm too small for glibc/Darwin struct tm");
}

comptime {
    if (@sizeOf(WinInputEvent) != 16 or @sizeOf(WinInputRecord) != 20)
        @compileError("Windows INPUT_RECORD layout mismatch");
}

const Terminal = struct {
    saved: if (builtin.os.tag == .windows) u8 else std.posix.termios = undefined,
    win_in: ?*anyopaque = null,
    win_out: ?*anyopaque = null,
    win_saved_in_mode: u32 = 0,
    win_saved_out_mode: u32 = 0,
    win_saved_cp: u32 = 0,
    win_cp_changed: bool = false,
    entered: bool = false,

    fn enter(io: Io) !Terminal {
        if (comptime builtin.os.tag == .windows) {
            const hin = GetStdHandle(win_std_input_handle) orelse return error.NotATerminal;
            const hout = GetStdHandle(win_std_output_handle) orelse return error.NotATerminal;
            var in_mode: u32 = 0;
            var out_mode: u32 = 0;
            if (GetConsoleMode(hin, &in_mode) == 0) return error.NotATerminal;
            if (GetConsoleMode(hout, &out_mode) == 0) return error.NotATerminal;
            var term = Terminal{ .win_in = hin, .win_out = hout, .win_saved_in_mode = in_mode, .win_saved_out_mode = out_mode };
            const new_in = (in_mode & ~(win_enable_line_input | win_enable_echo_input | win_enable_processed_input | win_enable_quick_edit)) |
                win_enable_window_input | win_enable_extended_flags | win_enable_mouse_input;
            if (SetConsoleMode(hin, new_in) == 0) return error.NotATerminal;
            var vt_mode = (out_mode & ~win_enable_wrap_eol) | win_enable_processed_output | win_enable_vt_processing | win_disable_newline_auto_return;
            if (SetConsoleMode(hout, vt_mode) == 0) {
                vt_mode = (out_mode & ~win_enable_wrap_eol) | win_enable_processed_output | win_enable_vt_processing;
                if (SetConsoleMode(hout, vt_mode) == 0) {
                    _ = SetConsoleMode(hin, in_mode);
                    return error.UnsupportedPlatform;
                }
            }
            const cp = GetConsoleOutputCP();
            if (cp != 0 and cp != 65001) {
                if (SetConsoleOutputCP(65001) != 0) {
                    term.win_saved_cp = cp;
                    term.win_cp_changed = true;
                }
            }
            term.entered = true;
            // 备选屏幕、隐藏光标、关闭自动换行（宽字符贴边不会把画面顶上去）、开启括号粘贴与滚轮上报。
            try writeOut(io, "\x1b[?1049h\x1b[?25l\x1b[?7l\x1b[?2004h\x1b[?1000h\x1b[?1003h\x1b[?1006h\x1b[2J\x1b[H");
            return term;
        }
        const saved = std.posix.tcgetattr(0) catch return error.NotATerminal;
        _ = std.posix.tcgetattr(1) catch return error.NotATerminal;
        var raw = saved;
        raw.lflag.ICANON = false;
        raw.lflag.ECHO = false;
        raw.lflag.ISIG = false;
        raw.lflag.IEXTEN = false;
        raw.iflag.IXON = false;
        raw.iflag.ICRNL = false;
        raw.iflag.BRKINT = false;
        raw.iflag.INPCK = false;
        raw.iflag.ISTRIP = false;
        raw.oflag.OPOST = false;
        raw.cc[@intFromEnum(std.posix.V.MIN)] = 1;
        raw.cc[@intFromEnum(std.posix.V.TIME)] = 0;
        try std.posix.tcsetattr(0, .FLUSH, raw);
        // 备选屏幕、隐藏光标、关闭自动换行（宽字符贴边不会把画面顶上去）、开启括号粘贴与滚轮上报。
        try writeOut(io, "\x1b[?1049h\x1b[?25l\x1b[?7l\x1b[?2004h\x1b[?1000h\x1b[?1003h\x1b[?1006h\x1b[2J\x1b[H");
        return .{ .saved = saved, .entered = true };
    }

    fn leave(self: *Terminal, io: Io) void {
        if (!self.entered) return;
        self.entered = false;
        if (comptime builtin.os.tag == .windows) {
            writeOut(io, "\x1b[?1006l\x1b[?1003l\x1b[?1000l\x1b[?2004l\x1b[?7h\x1b[?25h\x1b[0m\x1b[?1049l") catch {};
            if (self.win_cp_changed) {
                _ = SetConsoleOutputCP(self.win_saved_cp);
                self.win_cp_changed = false;
            }
            if (self.win_out) |h| _ = SetConsoleMode(h, self.win_saved_out_mode);
            if (self.win_in) |h| _ = SetConsoleMode(h, self.win_saved_in_mode);
            return;
        }
        writeOut(io, "\x1b[?1006l\x1b[?1003l\x1b[?1000l\x1b[?2004l\x1b[?7h\x1b[?25h\x1b[0m\x1b[?1049l") catch {};
        std.posix.tcsetattr(0, .FLUSH, self.saved) catch {};
    }
};

fn writeOut(io: Io, bytes: []const u8) !void {
    try std.Io.File.stdout().writeStreamingAll(io, bytes);
}

const Size = struct { w: usize, h: usize };

fn terminalSize() Size {
    if (comptime builtin.os.tag == .windows) {
        if (GetStdHandle(win_std_output_handle)) |hout| {
            var info: WinConsoleScreenBufferInfo = undefined;
            if (GetConsoleScreenBufferInfo(hout, &info) != 0) {
                const cw = @as(i32, info.window.right) - info.window.left + 1;
                const ch = @as(i32, info.window.bottom) - info.window.top + 1;
                if (cw > 0 and ch > 0) {
                    return .{
                        .w = @max(@as(usize, 20), @as(usize, @intCast(cw))),
                        .h = @max(@as(usize, 8), @as(usize, @intCast(ch))),
                    };
                }
            }
        }
    }
    if (comptime builtin.os.tag == .linux) {
        var ws: std.posix.winsize = undefined;
        const rc = std.posix.system.ioctl(0, std.posix.T.IOCGWINSZ, @intFromPtr(&ws));
        if (rc == 0 and ws.col > 0 and ws.row > 0) {
            return .{ .w = @max(@as(usize, 20), @as(usize, ws.col)), .h = @max(@as(usize, 8), @as(usize, ws.row)) };
        }
    }
    var w: usize = 100;
    var h: usize = 30;
    if (wk.process_env.get("COLUMNS")) |s| {
        if (std.fmt.parseInt(usize, std.mem.trim(u8, s, " \t"), 10)) |v| {
            if (v >= 20) w = v;
        } else |_| {}
    }
    if (wk.process_env.get("LINES")) |s| {
        if (std.fmt.parseInt(usize, std.mem.trim(u8, s, " \t"), 10)) |v| {
            if (v >= 8) h = v;
        } else |_| {}
    }
    return .{ .w = w, .h = h };
}

fn detectGlyphs() render.Glyphs {
    if (wk.process_env.get("WUKONG_TUI_ASCII") != null) return .{ .unicode = false };
    if (comptime builtin.os.tag != .windows) {
        if (wk.process_env.get("TERM")) |t| {
            if (std.mem.eql(u8, t, "dumb")) return .{ .unicode = false };
        }
        const keys = [_][]const u8{ "LC_ALL", "LC_CTYPE", "LANG" };
        for (keys) |k| {
            if (wk.process_env.get(k)) |loc| {
                var lower_buf: [128]u8 = undefined;
                const n = @min(loc.len, lower_buf.len);
                for (0..n) |i| lower_buf[i] = std.ascii.toLower(loc[i]);
                const lower = lower_buf[0..n];
                if (std.mem.indexOf(u8, lower, "utf-8") != null or std.mem.indexOf(u8, lower, "utf8") != null or std.mem.indexOf(u8, lower, "utf") != null) {
                    return .{ .unicode = true };
                }
                return .{ .unicode = false };
            }
        }
    }
    return .{ .unicode = true };
}

fn colorEnabled() bool {
    if (wk.process_env.get("NO_COLOR") != null) return false;
    if (comptime builtin.os.tag != .windows) {
        if (wk.process_env.get("TERM")) |t| {
            if (std.mem.eql(u8, t, "dumb")) return false;
        }
    }
    return true;
}

// ==== 共享进度与工作线程 ====

const Shared = struct {
    mutex: Io.Mutex = .init,
    io: Io = undefined,
    loading_done: bool = false,
    load_error: ?anyerror = null,

    phase: enum { idle, prefill, generating } = .idle,
    content: std.ArrayList(u8) = .empty,
    reasoning: std.ArrayList(u8) = .empty,
    generated: usize = 0,
    start_ns: i96 = 0,
    first_token_ns: ?i96 = null,
    last_token_ns: ?i96 = null,
    tok_s: ?f64 = null,
    done: bool = false,
    halt: wk.engines.common.Cancel = .{},

    fn lock(self: *Shared) void {
        self.mutex.lockUncancelable(self.io);
    }

    fn unlock(self: *Shared) void {
        self.mutex.unlock(self.io);
    }

    fn deinit(self: *Shared) void {
        self.content.deinit(std.heap.page_allocator);
        self.reasoning.deinit(std.heap.page_allocator);
    }
};

const Msg = struct {
    role: []const u8,
    content: []const u8,
};

const LoadJob = struct {
    app: *App,
    io: Io,
    opts: *const inference.Options,
    arch: wk.engine.Architecture,
    allocator: std.mem.Allocator,
};

const TurnRun = struct {
    job: *TurnJob,
    parser: wk.chat_output.Parser,
    parser_ok: bool = true,
    parser_error: ?anyerror = null,
    sent_content: usize = 0,
    sent_reasoning: usize = 0,
    win: [16]i96 = undefined,
    win_len: usize = 0,
    win_pos: usize = 0,
};

const TurnJob = struct {
    app: *App,
    io: Io,
    arena: std.heap.ArenaAllocator,
    prompt: []const u32,
    n_predict: usize,
    family: wk.chat_output.Family,
    thinking_open: bool,
    shared: *Shared,

    result: ?wk.engines.common.GenResult = null,
    gen_error: ?anyerror = null,
    parser_error: ?anyerror = null,
    finish_content: []const u8 = "",
    finish_reasoning: []const u8 = "",
    finish_tools: []const []const u8 = &.{},
    cancelled: bool = false,
    deinit_engine_after: bool = false,
};

fn validExtentFrom(bytes: []const u8, start: usize) usize {
    var i = @min(start, bytes.len);
    while (i < bytes.len) {
        const b = bytes[i];
        if (b < 0x80) {
            i += 1;
            continue;
        }
        const n = std.unicode.utf8ByteSequenceLength(b) catch return i;
        if (i + n > bytes.len) return i;
        _ = std.unicode.utf8Decode(bytes[i .. i + n]) catch return i;
        i += n;
    }
    return i;
}

fn onTokenCb(ctx: ?*anyopaque, token: u32) void {
    const tr: *TurnRun = @ptrCast(@alignCast(ctx orelse return));
    const job = tr.job;
    const now = nowNs(job.io);
    if (tr.parser_ok) {
        tr.parser.feedToken(job.app.tok_ptr, token) catch |e| {
            tr.parser_ok = false;
            tr.parser_error = e;
        };
    }

    var new_content: []const u8 = "";
    var new_reasoning: []const u8 = "";
    if (tr.parser_ok) {
        const extent = validExtentFrom(tr.parser.content.items, tr.sent_content);
        if (extent > tr.sent_content) {
            new_content = tr.parser.content.items[tr.sent_content..extent];
            tr.sent_content = extent;
        }
        const rextent = validExtentFrom(tr.parser.reasoning.items, tr.sent_reasoning);
        if (rextent > tr.sent_reasoning) {
            new_reasoning = tr.parser.reasoning.items[tr.sent_reasoning..rextent];
            tr.sent_reasoning = rextent;
        }
    } else if (job.app.tok_ptr.decode(job.arena.allocator(), &.{token})) |bytes| {
        // 解析器出错时退回原始 token 字节流，至少保证用户能看到输出。
        new_content = bytes;
    } else |_| {}

    const pa = std.heap.page_allocator;
    job.shared.lock();
    if (new_content.len > 0) job.shared.content.appendSlice(pa, new_content) catch {};
    if (new_reasoning.len > 0) job.shared.reasoning.appendSlice(pa, new_reasoning) catch {};
    job.shared.generated += 1;
    job.shared.phase = .generating;
    if (job.shared.first_token_ns == null) job.shared.first_token_ns = now;
    job.shared.last_token_ns = now;
    tr.win[tr.win_pos] = now;
    tr.win_pos = (tr.win_pos + 1) % tr.win.len;
    if (tr.win_len < tr.win.len) tr.win_len += 1;
    if (tr.win_len >= 2) {
        const oldest = if (tr.win_len < tr.win.len) tr.win[0] else tr.win[tr.win_pos];
        const dt = @as(f64, @floatFromInt(now - oldest)) / 1e9;
        if (dt > 0) job.shared.tok_s = @as(f64, @floatFromInt(tr.win_len - 1)) / dt;
    }
    job.shared.unlock();
}

fn turnThread(job: *TurnJob) void {
    const a = job.arena.allocator();
    const app = job.app;
    var tr = TurnRun{
        .job = job,
        .parser = wk.chat_output.Parser.init(a, job.family, .null, "call_tui", job.thinking_open),
    };
    {
        job.shared.lock();
        job.shared.phase = .prefill;
        job.shared.unlock();
    }
    const n_predict = if (job.n_predict == 0) app.engine_ptr.maxContext() else job.n_predict;
    const trace_id = if (app.events) |*ev| ev.nextTraceId(a) else "";
    if (app.events) |*ev| ev.logRequest(a, trace_id, job.prompt);
    const gen_t0 = nowNs(job.io);
    const res_opt = app.engine_ptr.generateWithHalt(a, job.prompt, n_predict, onTokenCb, &tr, &job.shared.halt);
    const gen_ms: f64 = @as(f64, @floatFromInt(nowNs(job.io) - gen_t0)) / 1e6;
    if (res_opt) |res| {
        job.result = res;
    } else |err| {
        job.gen_error = err;
    }
    if (app.events) |*ev| {
        if (job.result) |res| {
            const reason: []const u8 = if (job.cancelled) "stop" else if (!res.hit_eos) "length" else "stop";
            ev.logResponse(a, trace_id, job.prompt, res.tokens, .{ .duration_ms = gen_ms, .prefill_ms = res.prefill_ms, .decode_ms = res.decode_ms, .stop_reason = reason });
        } else if (job.gen_error) |err| {
            ev.logResponse(a, trace_id, job.prompt, &[_]u32{}, .{ .duration_ms = gen_ms, .stop_reason = "error", .error_kind = @errorName(err) });
        }
    }
    const hit_eos = if (job.result) |res| res.hit_eos else false;

    if (tr.parser_ok) {
        if (tr.parser.finish(!hit_eos)) |msg| {
            job.finish_content = a.dupe(u8, msg.content) catch "";
            job.finish_reasoning = a.dupe(u8, msg.reasoning_content) catch "";
            if (msg.tool_calls.len > 0) {
                var tools: std.ArrayList([]const u8) = .empty;
                for (msg.tool_calls) |call| {
                    const args = std.json.Stringify.valueAlloc(a, call.function.arguments, .{}) catch continue;
                    const line = std.fmt.allocPrint(a, "{s}({s})", .{ call.function.name, args }) catch continue;
                    tools.append(a, line) catch continue;
                }
                job.finish_tools = tools.toOwnedSlice(a) catch &.{};
            }
        } else |err| {
            tr.parser_error = err;
            tr.parser_ok = false;
        }
    }
    if (!tr.parser_ok) {
        job.parser_error = tr.parser_error;
        job.shared.lock();
        const n = width.completeUtf8Len(job.shared.content.items);
        const content_copy = a.dupe(u8, job.shared.content.items[0..n]) catch "";
        const rn = width.completeUtf8Len(job.shared.reasoning.items);
        const reasoning_copy = a.dupe(u8, job.shared.reasoning.items[0..rn]) catch "";
        job.shared.unlock();
        job.finish_content = content_copy;
        job.finish_reasoning = reasoning_copy;
    }
    job.cancelled = job.shared.halt.isRequested();
    job.shared.lock();
    job.shared.done = true;
    job.shared.phase = .idle;
    job.shared.unlock();
}

fn gpuLabel(allocator: std.mem.Allocator, io: Io, threads: usize) []const u8 {
    _ = io;
    if (comptime wk.backend.cuda_built) {
        const S = struct {
            extern fn wk_gpu_name() [*:0]const u8;
            extern fn wk_gpu_cc() c_int;
        };
        const full = std.mem.span(S.wk_gpu_name());
        // 去掉厂商前缀，40 列的会话面板才能同时放下卡名与计算能力。
        var name = full;
        if (std.mem.startsWith(u8, name, "NVIDIA ")) name = name["NVIDIA ".len..];
        if (std.mem.startsWith(u8, name, "GeForce ")) name = name["GeForce ".len..];
        const cc = S.wk_gpu_cc();
        if (cc > 0) {
            return std.fmt.allocPrint(allocator, "{s} (sm_{d}{d})", .{ name, @divTrunc(cc, 100), @mod(cc, 100) }) catch "CUDA";
        }
        return allocator.dupe(u8, name) catch "CUDA";
    } else {
        _ = threads;
        return allocator.dupe(u8, "local") catch "local";
    }
}

fn loadThread(job: *LoadJob) void {
    const app = job.app;
    var err: ?anyerror = null;
    loadModel(job) catch |e| {
        err = e;
    };
    app.shared.lock();
    app.shared.loading_done = true;
    app.shared.load_error = err;
    app.shared.unlock();
}

fn engineStatsLayers(e: *wk.engine.Engine, arch_name: []const u8) ?u64 {
    _ = arch_name;
    return switch (e.*) {
        .qwen35 => |*x| x.cfg.n_layers,
        .qwen3 => |*x| x.cfg.n_layers,
        .qwen4exp => |*x| @intCast(x.layers.len),
        .inkling2_loop => |*x| @intCast(x.layers.len),
        .deepseek41 => |*x| @intCast(x.cfg.n_layers),
        .muse_glimmer => |*x| @intCast(x.cfg.n_layers),
    };
}
fn engineStatsHidden(e: *wk.engine.Engine, arch_name: []const u8) ?u64 {
    _ = arch_name;
    return switch (e.*) {
        .qwen35 => |*x| x.cfg.hidden,
        .qwen3 => |*x| x.cfg.hidden,
        .qwen4exp => |*x| @intCast(x.d),
        .inkling2_loop => |*x| @intCast(x.d),
        .deepseek41 => |*x| @intCast(x.cfg.dim),
        .muse_glimmer => |*x| @intCast(x.cfg.hidden),
    };
}

fn loadModel(job: *LoadJob) !void {
    const app = job.app;
    const opts = job.opts;
    const a = job.allocator;
    const io = job.io;
    const arch = job.arch;

    var load = opts.load;
    inference.applySlotBudget(&load);
    load.mtp = (arch == .qwen35 or arch == .qwen4exp) and opts.speculate and !std.mem.eql(u8, wk.process_env.get("WUKONG_SPEC_MTP") orelse "1", "0");
    if (arch == .inkling2_loop) {
        if (opts.speculate and load.draft_path == null) {
            load.draft_path = try std.fs.path.join(a, &.{ std.fs.path.dirname(opts.path) orelse ".", "dspark-Inkling-2-Mini-Q8_0.gguf" });
            std.Io.Dir.cwd().access(io, load.draft_path.?, .{}) catch |e| return e;
        }
    }
    if (arch == .muse_glimmer) {
        if (opts.speculate and load.draft_path == null) {
            const companions = inference.discoverCompanions(a, io, opts.path) catch inference.Companions{};
            if (companions.draft) |draft| load.draft_path = draft;
        }
        if (load.draft_path) |draft| load.vram_reserve = inference.draftVramReserve(io, draft);
    }
    if (opts.projector != null and opts.load.backend_kind == .cuda) {
        load.vram_reserve += inference.projectorVramReserve(io, opts.projector.?);
    }
    if (!opts.speculate and (load.draft_path != null or load.draft_max != null)) return error.UnsupportedOption;

    app.engine_storage = undefined;
    try app.engine_ptr.load(arch, a, io, opts.path, load);
    app.engine_valid = true;

    app.tok = if (app.engine_ptr.loadedSource()) |src| try wk.tokenizer.Tokenizer.initFromSource(a, io, src) else try wk.tokenizer.Tokenizer.initFromGguf(a, app.engine_ptr.metadata() orelse return error.MissingTokenizerData);
    app.tok_valid = true;

    app.model_path = opts.path;
    app.model_name = std.fs.path.basename(opts.path);
    if (app.engine_ptr.modelName().len > 0) app.model_name = app.engine_ptr.modelName();
    const arch_name = app.engine_ptr.archName();
    app.arch_label = switch (arch) {
        .qwen35 => if (std.mem.eql(u8, arch_name, "qwen35")) "Qwen3.5" else arch_name,
        .qwen3 => "Qwen3",
        .qwen4exp => "Qwen4exp",
        .inkling2_loop => "Inkling 2 Mini",
        .deepseek41 => "DeepSeek V4.1",
        .muse_glimmer => "Muse-Glimmer 1.5",
    };
    app.backend_label = if (opts.load.backend_kind == .cuda) "CUDA" else "CPU";
    if (opts.load.backend_kind == .cuda) {
        app.device_label = gpuLabel(a, io, opts.load.threads);
    } else {
        const threads = if (opts.load.threads == 0) 8 else opts.load.threads;
        app.device_label = try std.fmt.allocPrint(a, "{d} threads", .{threads});
    }
    app.layers = engineStatsLayers(app.engine_ptr, arch_name);
    app.hidden = engineStatsHidden(app.engine_ptr, arch_name);
    if (arch != .qwen3 and arch != .deepseek41 and arch != .muse_glimmer) {
        const source = app.engine_ptr.chatTemplate() orelse return error.MissingChatTemplate;
        var diag: wk.chat_template.Diagnostic = .{};
        app.template = wk.chat_template.Template.compile(a, source, &diag) catch |e| return e;
    }
    app.max_context = app.engine_ptr.maxContext();
    app.stats.context_max = app.max_context;
    app.loaded = true;
}

// ==== 内嵌 HTTP 服务 ====
// 模型加载完成后，TUI 在后台线程里启动与 `wukong serve` 相同的 HTTP 服务，
// 共用同一引擎；生成通过 `wk.engine.generation_gate` 与界面对话串行。
// 服务日志经日志器 sink 回流到监控面板的活动日志。

const EmbeddedServeJob = struct {
    io: Io,
    app: *App,
    stop_requested: std.atomic.Value(bool) = .init(false),
    started: std.atomic.Value(bool) = .init(false),
    done: std.atomic.Value(bool) = .init(false),
};

fn loggerSink(ctx: ?*anyopaque, level: wk.logger.Level, message: []const u8) void {
    const app: *App = @ptrCast(@alignCast(ctx orelse return));
    const kind: render.LogKind = switch (level) {
        .info => .info,
        .warn => .warn,
        .err => .err,
    };
    // 活动日志里只展示 id 的后 4 位；日志文件仍记录完整 id。
    const shortened = wk.logger.shortenIds(app.allocator, message, 4) catch message;
    app.pushLog(kind, shortened);
    if (shortened.ptr != message.ptr) app.allocator.free(shortened);
}

fn EmbeddedServeThread(comptime E: type) type {
    return struct {
        fn main(job: *EmbeddedServeJob, e: *E, tok: *wk.tokenizer.Tokenizer, model: []const u8, host: []const u8, port: u16, projector: ?[]const u8, threads: usize, cuda: bool) void {
            defer job.done.store(true, .release);
            var projector_path = projector;
            if (projector_path == null and E == wk.engines.muse_glimmer.Engine and job.app.model_path.len > 0) {
                const companions = inference.discoverCompanions(job.app.allocator, job.io, job.app.model_path) catch inference.Companions{};
                projector_path = companions.projector;
            }
            var encoder: ?*vision.Encoder = null;
            if (projector_path != null and (E == wk.engines.muse_glimmer.Engine or E == wk.engines.qwen35.Engine)) {
                // 视觉编码器打开失败（如显存不足）时仍启动文本 HTTP 服务，
                // 只影响携带图片的请求。
                if (vision.Encoder.open(job.app.allocator, job.io, projector_path.?, threads, e.cfg.hidden, cuda)) |v| {
                    encoder = v;
                } else |err| {
                    wk.logger.warn("[TUI 内嵌服务] 视觉编码器打开失败，文本服务仍启动 error: {s}", .{@errorName(err)});
                }
                defer if (encoder) |v| v.close();
            }
            if (job.stop_requested.load(.acquire)) return;
            var server = http.Server(E).init(job.io, job.app.allocator, e, tok, model, host, port, encoder, job.app.opts.path, job.app.opts.load.adapter_path) catch |err| {
                wk.logger.errLog("[TUI 内嵌服务启动失败] error: {s}", .{@errorName(err)});
                return;
            };
            defer server.deinit();
            server.start() catch |err| {
                wk.logger.errLog("[TUI 内嵌服务启动失败] error: {s}", .{@errorName(err)});
                return;
            };
            job.app.http_server = @ptrCast(&server);
            job.started.store(true, .release);
            if (job.stop_requested.load(.acquire)) server.stop();
            server.run();
        }
    };
}

fn spawnEmbeddedServe(comptime E: type, app: *App, job: *EmbeddedServeJob, e: *E) bool {
    app.http_thread = std.Thread.spawn(.{}, EmbeddedServeThread(E).main, .{
        job,
        e,
        app.tok_ptr,
        app.model_name,
        app.opts.host,
        app.opts.port,
        app.opts.projector,
        app.opts.load.threads,
        app.opts.load.backend_kind == .cuda,
    }) catch return false;
    return true;
}

fn startEmbeddedServe(app: *App) void {
    if (app.arch == .qwen3) {
        app.pushLog(.warn, "qwen3 不提供内嵌 HTTP 服务");
        return;
    }
    const job = std.heap.page_allocator.create(EmbeddedServeJob) catch return;
    job.* = .{ .io = app.io, .app = app };
    // 按联合体标签分派具体引擎类型；`engine_storage` 的标签与 `arch` 一致。
    const ok = switch (app.engine_storage) {
        .qwen35 => |*e| spawnEmbeddedServe(wk.engines.qwen35.Engine, app, job, e),
        .qwen4exp => |*e| spawnEmbeddedServe(wk.engines.qwen4exp.Engine, app, job, e),
        .inkling2_loop => |*e| spawnEmbeddedServe(wk.engines.inkling2_loop.Engine, app, job, e),
        .deepseek41 => |*e| spawnEmbeddedServe(wk.engines.deepseek41.Engine, app, job, e),
        .muse_glimmer => |*e| spawnEmbeddedServe(wk.engines.muse_glimmer.Engine, app, job, e),
        .qwen3 => unreachable,
    };
    if (!ok) {
        std.heap.page_allocator.destroy(job);
        app.pushLog(.err, "内嵌 HTTP 服务线程启动失败");
        return;
    }
    app.http_job = job;
    app.pushLog(.info, "HTTP 服务启动中…");
}

fn stopEmbeddedServe(app: *App) void {
    const job = app.http_job orelse return;
    job.stop_requested.store(true, .release);
    // 等线程进入 run() 或已结束，再关监听，避免与线程初始化竞态。
    var waited_ms: usize = 0;
    while (!job.started.load(.acquire) and !job.done.load(.acquire) and waited_ms < 5000) {
        std.Thread.yield() catch {};
        waited_ms += 1;
    }
    if (app.http_server) |server_ptr| {
        switch (app.arch) {
            .qwen35 => @as(*http.Server(wk.engines.qwen35.Engine), @ptrCast(@alignCast(server_ptr))).stop(),
            .qwen4exp => @as(*http.Server(wk.engines.qwen4exp.Engine), @ptrCast(@alignCast(server_ptr))).stop(),
            .inkling2_loop => @as(*http.Server(wk.engines.inkling2_loop.Engine), @ptrCast(@alignCast(server_ptr))).stop(),
            .deepseek41 => @as(*http.Server(wk.engines.deepseek41.Engine), @ptrCast(@alignCast(server_ptr))).stop(),
            .muse_glimmer => @as(*http.Server(wk.engines.muse_glimmer.Engine), @ptrCast(@alignCast(server_ptr))).stop(),
            .qwen3 => {},
        }
    }
    if (app.http_thread) |t| {
        t.join();
        app.http_thread = null;
    }
    app.http_server = null;
    app.http_job = null;
    std.heap.page_allocator.destroy(job);
}

// ==== 应用状态 ====

const App = struct {
    allocator: std.mem.Allocator,
    io: Io,
    opts: inference.Options,
    arch: wk.engine.Architecture,

    engine_storage: wk.engine.Engine = undefined,
    engine_ptr: *wk.engine.Engine = undefined,
    engine_valid: bool = false,
    tok: wk.tokenizer.Tokenizer = undefined,
    tok_ptr: *wk.tokenizer.Tokenizer = undefined,
    tok_valid: bool = false,
    template: ?wk.chat_template.Template = null,
    loaded: bool = false,

    model_name: []const u8 = "",
    model_path: []const u8 = "",
    arch_label: []const u8 = "",
    backend_label: []const u8 = "",
    device_label: []const u8 = "",
    layers: ?u64 = null,
    hidden: ?u64 = null,
    max_context: usize = 4096,
    /// 0 表示不设生成上限，直到上下文写满或模型停止。
    max_new_tokens: usize = 0,

    messages: std.ArrayList(Msg) = .empty,
    entries: std.ArrayList(render.Entry) = .empty,
    system_prompt: ?[]const u8 = null,

    editor: input.LineEditor,
    key_parser: input.KeyParser,
    win_high_surrogate: u16 = 0,
    scroll_state: render.ScrollState = .{},
    show_help: bool = false,
    theme: render.Theme = .dark,
    glyphs: render.Glyphs = .{},
    color: bool = true,
    tick: usize = 0,

    view: render.View = .monitor,
    lang: render.Lang = .zh,
    hits: std.ArrayList(render.HitRegion) = .empty,
    hover: ?render.HoverTarget = null,
    last_prompt: ?[]const u8 = null,
    live_reasoning_open: bool = false,
    live_tools_open: bool = false,
    win_mouse_prev: u32 = 0,

    logs: std.ArrayList(render.LogEntry) = .empty,
    /// 保护 `logs`：HTTP worker 线程经日志 sink 写入时与主线程绘制并发。
    logs_mu: Io.Mutex = .init,
    /// 被淘汰日志的文本暂存，退出时统一释放，避免绘制快照仍引用时提前free。
    freed_texts: std.ArrayList([]const u8) = .empty,
    /// 内嵌 HTTP 服务的后台线程与服务实例（`http.Server(E)`，由 arch 决定具体类型）。
    http_thread: ?std.Thread = null,
    http_job: ?*EmbeddedServeJob = null,
    http_server: ?*anyopaque = null,
    session_origin_ns: i96 = 0,
    resources: render.Resources = .{},
    nvml: ?gpu_info.Nvml = null,
    nvml_tried: bool = false,
    next_sample_ns: i96 = 0,
    cpu_prev_valid: bool = false,
    cpu_prev_idle: u64 = 0,
    cpu_prev_kernel: u64 = 0,
    cpu_prev_user: u64 = 0,
    cpu_prev_total: u64 = 0,

    state: render.State = .loading,
    quit: bool = false,
    dirty: bool = true,
    status_buf: [240]u8 = undefined,
    status_len: usize = 0,
    status_error: bool = false,

    sampling: render.Sampling = .{},
    stats: render.Stats = .{},
    spark: [32]?f64 = @splat(null),
    spark_len: usize = 0,
    session_start_ns: i96 = 0,
    turn_start_ns: i96 = 0,
    turn_prompt_len: usize = 0,
    last_spark_ns: i96 = 0,

    shared: Shared = .{},
    events: ?wk.tune_events.Recorder = null,
    turn_job: ?*TurnJob = null,
    turn_thread: ?std.Thread = null,

    last_w: usize = 0,
    last_h: usize = 0,
    frame_arena: std.heap.ArenaAllocator = std.heap.ArenaAllocator.init(std.heap.page_allocator),

    fn init(allocator: std.mem.Allocator, io: Io, opts: inference.Options, arch: wk.engine.Architecture) !App {
        var app = App{
            .allocator = allocator,
            .io = io,
            .opts = opts,
            .arch = arch,
            .editor = input.LineEditor.init(std.heap.page_allocator),
            .key_parser = input.KeyParser.init(std.heap.page_allocator),
            .glyphs = detectGlyphs(),
            .color = colorEnabled(),
        };
        app.shared.io = io;
        app.session_origin_ns = nowNs(io);
        if (opts.path.len > 0) {
            app.events = wk.tune_events.Recorder.init(allocator, io, opts.model, opts.path, opts.load.adapter_path) catch null;
        }
        app.sampling = .{
            .temperature = opts.load.sampling.temperature,
            .top_k = opts.load.sampling.top_k,
            .top_p = opts.load.sampling.top_p,
            .seed = opts.load.sampling.seed,
        };
        app.stats.max_tokens = opts.n_predict;
        app.max_new_tokens = opts.n_predict;
        return app;
    }

    fn deinit(self: *App) void {
        if (self.turn_thread) |t| {
            // 先请求停止再等待，避免留下孤儿线程。
            self.shared.halt.request();
            t.join();
            self.turn_thread = null;
        }
        if (self.turn_job) |job| {
            if (job.result) |res| {
                // tokens 属于 job.arena，随 arena 一起释放。
                _ = res;
            }
            job.arena.deinit();
            std.heap.page_allocator.destroy(job);
            self.turn_job = null;
        }
        if (self.engine_valid) {
            self.engine_ptr.deinit();
            self.engine_valid = false;
        }
        self.tok_valid = false;
        for (self.logs.items) |entry| {
            if (entry.text.len > 0) std.heap.page_allocator.free(entry.text);
        }
        for (self.freed_texts.items) |text| std.heap.page_allocator.free(text);
        self.logs.deinit(self.allocator);
        self.freed_texts.deinit(self.allocator);
        if (self.nvml) |*n| n.deinit();
        self.hits.deinit(self.allocator);
        if (self.last_prompt) |lp| self.allocator.free(lp);
        self.frame_arena.deinit();
        self.editor.deinit();
        self.key_parser.deinit();
        self.shared.deinit();
    }

    fn tr(self: *const App, zh: []const u8, en: []const u8) []const u8 {
        return render.tr(self.lang, zh, en);
    }

    fn writeClock(buf: *[8]u8, hour: u32, minute: u32, second: u32) void {
        const vals = [_]u32{ hour, minute, second };
        var p: usize = 0;
        for (vals, 0..) |v, i| {
            buf[p] = '0' + @as(u8, @intCast((v / 10) % 10));
            buf[p + 1] = '0' + @as(u8, @intCast(v % 10));
            p += 2;
            if (i < 2) {
                buf[p] = ':';
                p += 1;
            }
        }
    }

    fn localClock(self: *App) [8]u8 {
        var stamp: [8]u8 = "00:00:00".*;
        if (comptime builtin.os.tag == .windows) {
            var st: WinSystemTime = undefined;
            GetLocalTime(&st);
            writeClock(&stamp, st.hour, st.minute, st.second);
        } else if (comptime builtin.os.tag == .linux or builtin.os.tag == .macos) {
            const secs: c_long = @intCast(@divTrunc(nowNs(self.io), std.time.ns_per_s));
            var tm: CTm = undefined;
            if (localtime_r(&secs, &tm) != null) {
                writeClock(&stamp, @intCast(@max(tm.hour, 0)), @intCast(@max(tm.min, 0)), @intCast(@max(tm.sec, 0)));
            }
        }
        return stamp;
    }

    fn pushLog(self: *App, kind: render.LogKind, text: []const u8) void {
        self.logs_mu.lockUncancelable(self.io);
        defer self.logs_mu.unlock(self.io);
        const now = nowNs(self.io);
        const at_raw = @as(f64, @floatFromInt(now - self.session_origin_ns)) / 1e9;
        const copy = std.heap.page_allocator.dupe(u8, text) catch return;
        if (self.logs.items.len >= 80) {
            const old = self.logs.orderedRemove(0);
            if (old.text.len > 0) self.freed_texts.append(self.allocator, old.text) catch {};
        }
        self.logs.append(self.allocator, .{
            .text = copy,
            .kind = kind,
            .at_s = if (at_raw > 0) at_raw else 0,
            .stamp = self.localClock(),
        }) catch {
            std.heap.page_allocator.free(copy);
            return;
        };
        self.dirty = true;
    }

    fn logFmt(self: *App, kind: render.LogKind, comptime fmt: []const u8, args: anytype) void {
        var buf: [200]u8 = undefined;
        const s = std.fmt.bufPrint(&buf, fmt, args) catch return;
        self.pushLog(kind, s);
    }

    fn logBi(self: *App, kind: render.LogKind, comptime zh_fmt: []const u8, comptime en_fmt: []const u8, args: anytype) void {
        if (self.lang == .zh) self.logFmt(kind, zh_fmt, args) else self.logFmt(kind, en_fmt, args);
    }

    fn statusBi(self: *App, is_error: bool, comptime zh_fmt: []const u8, comptime en_fmt: []const u8, args: anytype) void {
        if (self.lang == .zh) {
            self.setStatusFmt(is_error, zh_fmt, args);
        } else {
            self.setStatusFmt(is_error, en_fmt, args);
        }
    }

    fn setStatus(self: *App, is_error: bool, text: []const u8) void {
        const n = @min(text.len, self.status_buf.len);
        @memcpy(self.status_buf[0..n], text[0..n]);
        self.status_len = n;
        self.status_error = is_error;
        self.dirty = true;
    }

    fn clearStatus(self: *App) void {
        self.status_len = 0;
        self.status_error = false;
    }

    fn setStatusFmt(self: *App, is_error: bool, comptime fmt: []const u8, args: anytype) void {
        var buf: [240]u8 = undefined;
        const s = std.fmt.bufPrint(&buf, fmt, args) catch return;
        self.setStatus(is_error, s);
    }

    fn statusSlice(self: *const App) ?[]const u8 {
        if (self.status_len == 0) return null;
        return self.status_buf[0..self.status_len];
    }

    fn pushSpark(self: *App, value: ?f64) void {
        const v = value orelse return;
        if (!std.math.isFinite(v) or v <= 0) return;
        if (self.spark_len < self.spark.len) {
            self.spark[self.spark_len] = v;
            self.spark_len += 1;
        } else {
            std.mem.copyForwards(?f64, self.spark[0 .. self.spark.len - 1], self.spark[1..]);
            self.spark[self.spark.len - 1] = v;
        }
    }

    fn sparkSlice(self: *const App) []const ?f64 {
        return self.spark[0..self.spark_len];
    }

    fn applySampling(self: *App) void {
        self.engine_ptr.setSampling(.{
            .temperature = self.sampling.temperature,
            .top_k = self.sampling.top_k,
            .top_p = self.sampling.top_p,
            .seed = self.sampling.seed,
        });
    }

    fn clearConversation(self: *App) void {
        self.messages.clearRetainingCapacity();
        self.entries.clearRetainingCapacity();
        self.stats.turns = 0;
        self.stats.total_prompt = 0;
        self.stats.total_generated = 0;
        self.stats.context_used = 0;
        self.stats.turn_tokens = 0;
        self.scroll_state = .{};
        self.dirty = true;
        self.pushLog(.info, self.tr("对话已清空", "conversation cleared"));
    }

    fn addEntry(self: *App, entry: render.Entry) !void {
        try self.entries.append(self.allocator, entry);
        self.dirty = true;
    }

    fn addUserEntry(self: *App, text: []const u8) !void {
        try self.addEntry(.{ .role = .user, .content = text });
    }

    fn addNotice(self: *App, role: render.Role, text: []const u8) !void {
        try self.addEntry(.{ .role = role, .content = text, .notice = true });
    }

    fn requestHalt(self: *App) void {
        if (self.state != .prefilling and self.state != .generating) return;
        self.shared.lock();
        self.shared.halt.request();
        self.shared.unlock();
        self.setStatus(false, self.tr("正在停止…", "stopping..."));
    }

    fn refreshStateFromShared(self: *App) void {
        if (self.state != .prefilling and self.state != .generating) return;
        self.shared.lock();
        const phase = self.shared.phase;
        self.shared.unlock();
        if (phase == .generating and self.state == .prefilling) {
            self.state = .generating;
            self.logBi(.ok, "预填充完成：{d} tokens，开始解码", "prefill done: {d} tokens, decoding", .{self.turn_prompt_len});
        }
    }

    fn pollTurn(self: *App) !void {
        const busy = self.state == .prefilling or self.state == .generating;
        if (!busy or self.turn_job == null) return;
        var done = false;
        {
            self.shared.lock();
            done = self.shared.done;
            self.shared.unlock();
        }
        if (!done) {
            // 生成期间按时间节流地向趋势图追加实时 tok/s。
            const now = nowNs(self.io);
            if (now - self.last_spark_ns > 120_000_000) {
                self.shared.lock();
                const tps = self.shared.tok_s;
                const phase = self.shared.phase;
                self.shared.unlock();
                if (phase == .generating) {
                    self.pushSpark(tps);
                    self.last_spark_ns = now;
                }
            }
            return;
        }
        if (self.turn_thread) |t| {
            t.join();
            self.turn_thread = null;
        }
        const job = self.turn_job.?;
        try self.finalizeTurn(job);
        job.arena.deinit();
        std.heap.page_allocator.destroy(job);
        self.turn_job = null;
        self.state = .idle;
        self.dirty = true;
    }

    fn finalizeTurn(self: *App, job: *TurnJob) !void {
        const a = self.allocator;
        var content = job.finish_content;
        const reasoning = job.finish_reasoning;
        if (content.len == 0 and job.gen_error != null) {
            self.shared.lock();
            const n = width.completeUtf8Len(self.shared.content.items);
            content = a.dupe(u8, self.shared.content.items[0..n]) catch "";
            self.shared.unlock();
        }
        const content_owned = try a.dupe(u8, content);
        const reasoning_owned = try a.dupe(u8, reasoning);
        var tool_lines: std.ArrayList([]const u8) = .empty;
        for (job.finish_tools) |line| try tool_lines.append(a, try a.dupe(u8, line));

        const now = nowNs(self.io);
        self.stats.elapsed_s = @as(f64, @floatFromInt(now - self.session_start_ns)) / 1e9;
        const generated = if (job.result) |res| res.tokens.len else self.shared.generated;
        const prompt_len = job.prompt.len;

        if (job.gen_error) |err| {
            const msg = if (self.lang == .zh)
                try std.fmt.allocPrint(a, "生成失败：{s}", .{@errorName(err)})
            else
                try std.fmt.allocPrint(a, "Generation failed: {s}", .{@errorName(err)});
            try self.addNotice(.err, msg);
            wk.logger.info("[TUI 错误] turn: {d}, error: {s}", .{ self.stats.turns + 1, @errorName(err) });
        }
        if (job.parser_error) |err| {
            const msg = if (self.lang == .zh)
                try std.fmt.allocPrint(a, "输出解析错误：{s}", .{@errorName(err)})
            else
                try std.fmt.allocPrint(a, "Output parser: {s}", .{@errorName(err)});
            try self.addNotice(.err, msg);
        }

        var meta_buf: []const u8 = "";
        if (job.result) |res| {
            const dec_ms = res.decode_ms;
            const pre_ms = res.prefill_ms;
            const dec_tps: f64 = if (dec_ms > 0) @as(f64, @floatFromInt(generated)) * 1000.0 / dec_ms else 0;
            const pre_tps: f64 = if (pre_ms > 0) @as(f64, @floatFromInt(prompt_len)) * 1000.0 / pre_ms else 0;
            self.stats.prefill_tok_s = if (pre_ms > 0) pre_tps else null;
            self.stats.decode_tok_s = if (dec_ms > 0) dec_tps else null;
            self.stats.last_prefill_ms = if (pre_ms > 0) pre_ms else null;
            self.stats.last_decode_ms = if (dec_ms > 0 and generated > 0) dec_ms / @as(f64, @floatFromInt(generated)) else null;
            self.stats.current_tok_s = null;
            self.stats.turn_tokens = generated;
            self.stats.context_used = prompt_len + generated;
            self.stats.total_prompt += prompt_len;
            self.stats.total_generated += generated;
            if (res.spec_rounds > 0) {
                self.stats.spec_rounds = res.spec_rounds;
                self.stats.spec_proposed = res.spec_proposed;
                self.stats.spec_accepted = res.spec_accepted;
            }
            self.pushSpark(if (dec_tps > 0) dec_tps else null);
            // 结构化回合摘要：只记计数、耗时与速率，不写消息正文。字段与 serve 保持一致。
            const hit_pct: f64 = if (prompt_len > 0) @as(f64, @floatFromInt(res.prefix_hit)) * 100.0 / @as(f64, @floatFromInt(prompt_len)) else 0;
            wk.logger.info("[TUI 回答] turn: {d}, gen: {d}, prompt: {d}, cache: {d}, hit: {d:.1}%, time: {d:.1}s, gen speed: {d:.1} tok/s, prefill speed: {d:.1} tok/s, hit_eos: {}, hit_context_limit: {}, spec_rounds: {d}, spec_accepted: {d}/{d}", .{
                self.stats.turns + 1, generated, prompt_len, res.prefix_hit, hit_pct, res.decode_ms / 1000.0, dec_tps, pre_tps, res.hit_eos, res.hit_context_limit, res.spec_rounds, res.spec_accepted, res.spec_proposed,
            });

            var meta_alloc: std.Io.Writer.Allocating = .init(a);
            defer meta_alloc.deinit();
            const mw = &meta_alloc.writer;
            if (self.lang == .zh) {
                try mw.print("{d} tokens  {s}  {d:.1} tok/s  {s}  预填充 {d:.1} tok/s  {s}  上下文 {d}", .{
                    generated,
                    self.glyphs.dot(),
                    dec_tps,
                    self.glyphs.dot(),
                    pre_tps,
                    self.glyphs.dot(),
                    prompt_len + generated,
                });
                if (res.spec_rounds > 0) try mw.print("  {s}  MTP {d}/{d}", .{ self.glyphs.dot(), res.spec_accepted, res.spec_proposed });
                if (job.cancelled) try mw.print("  {s}  已停止", .{self.glyphs.dot()});
                if (res.hit_context_limit) try mw.print("  {s}  上下文上限", .{self.glyphs.dot()});
            } else {
                try mw.print("{d} tokens  {s}  {d:.1} tok/s  {s}  prefill {d:.1} tok/s  {s}  {d} ctx", .{
                    generated,
                    self.glyphs.dot(),
                    dec_tps,
                    self.glyphs.dot(),
                    pre_tps,
                    self.glyphs.dot(),
                    prompt_len + generated,
                });
                if (res.spec_rounds > 0) try mw.print("  {s}  MTP {d}/{d}", .{ self.glyphs.dot(), res.spec_accepted, res.spec_proposed });
                if (job.cancelled) try mw.print("  {s}  stopped", .{self.glyphs.dot()});
                if (res.hit_context_limit) try mw.print("  {s}  context limit", .{self.glyphs.dot()});
            }
            meta_buf = try a.dupe(u8, meta_alloc.written());
        } else {
            self.stats.current_tok_s = null;
            self.stats.turn_tokens = generated;
            if (generated > 0) {
                self.stats.total_generated += generated;
                self.stats.context_used = prompt_len + generated;
            }
            if (job.cancelled) meta_buf = try a.dupe(u8, self.tr("已停止", "stopped"));
        }
        self.stats.turns += 1;
        self.stats.max_tokens = self.max_new_tokens;
        if (job.gen_error) |err| self.logBi(.err, "生成失败：{s}", "generation failed: {s}", .{@errorName(err)});
        if (job.parser_error) |err| self.logBi(.warn, "输出解析错误：{s}", "output parser: {s}", .{@errorName(err)});
        self.live_reasoning_open = false;
        self.live_tools_open = false;

        if (content_owned.len > 0 or reasoning_owned.len > 0 or tool_lines.items.len > 0) {
            try self.addEntry(.{
                .role = .assistant,
                .content = content_owned,
                .reasoning = reasoning_owned,
                .tool_lines = try tool_lines.toOwnedSlice(a),
                .meta = if (meta_buf.len > 0) meta_buf else null,
            });
        }
        if (content_owned.len > 0) {
            try self.messages.append(a, .{ .role = "assistant", .content = content_owned });
        } else if (self.messages.items.len > 0 and std.mem.eql(u8, self.messages.items[self.messages.items.len - 1].role, "user")) {
            // 取消/失败且没有产出：撤回本轮用户消息，下一轮不会出现连续 user 消息。
            _ = self.messages.pop();
        }
        {
            const turn_s = @as(f64, @floatFromInt(now - self.turn_start_ns)) / 1e9;
            if (job.result) |res| {
                if (job.cancelled) {
                    self.logBi(.warn, "第 {d} 轮已停止：{d} tokens，{d:.1}s", "turn {d} stopped: {d} tokens, {d:.1}s", .{ self.stats.turns, generated, turn_s });
                } else if (res.hit_context_limit) {
                    self.logBi(.warn, "第 {d} 轮：达到上下文上限（{d} tokens），{d:.1}s", "turn {d}: context limit at {d} tokens, {d:.1}s", .{ self.stats.turns, generated, turn_s });
                } else if (!res.hit_eos) {
                    self.logBi(.warn, "第 {d} 轮：达到最大 token 数（{d}），{d:.1}s", "turn {d}: max tokens ({d}) reached, {d:.1}s", .{ self.stats.turns, generated, turn_s });
                } else {
                    self.logBi(.ok, "第 {d} 轮：{d} tokens，{d:.1} tok/s，预填充 {d:.1} tok/s，{d:.1}s", "turn {d}: {d} tokens, {d:.1} tok/s, prefill {d:.1} tok/s, {d:.1}s", .{
                        self.stats.turns,
                        generated,
                        self.stats.decode_tok_s orelse 0,
                        self.stats.prefill_tok_s orelse 0,
                        turn_s,
                    });
                }
                if (res.spec_rounds > 0) {
                    self.logBi(.info, "MTP：{d} 轮次，接受 {d}/{d}", "MTP: {d} rounds, accepted {d}/{d}", .{ res.spec_rounds, res.spec_accepted, res.spec_proposed });
                }
            } else {
                self.logBi(.warn, "第 {d} 轮无结果：{d} tokens，{d:.1}s", "turn {d} ended without result: {d} tokens, {d:.1}s", .{ self.stats.turns, generated, turn_s });
            }
        }
        if (job.gen_error == null) {
            if (job.cancelled) {
                self.setStatus(false, self.tr("已停止", "stopped"));
            } else if (job.result) |res| {
                if (res.hit_context_limit) {
                    self.setStatus(false, self.tr("达到上下文上限", "reached context limit"));
                } else if (!res.hit_eos) {
                    self.setStatus(false, self.tr("达到最大 token 数", "max tokens reached"));
                } else {
                    self.clearStatus();
                }
            }
        } else {
            self.setStatus(true, self.tr("生成失败", "generation failed"));
        }
    }

    const PromptResult = struct {
        ids: []const u32,
        thinking_open: bool,
    };

    fn buildPrompt(self: *App, arena: std.mem.Allocator) !PromptResult {
        if (self.template) |tpl| {
            var array = std.json.Array.init(arena);
            if (self.system_prompt) |sys| {
                var m: std.json.Value = .{ .object = .empty };
                try m.object.put(arena, "role", .{ .string = "system" });
                try m.object.put(arena, "content", .{ .string = sys });
                try array.append(m);
            }
            for (self.messages.items) |msg| {
                var m: std.json.Value = .{ .object = .empty };
                try m.object.put(arena, "role", .{ .string = msg.role });
                try m.object.put(arena, "content", .{ .string = msg.content });
                try array.append(m);
            }
            var root: std.json.Value = .{ .object = .empty };
            try root.object.put(arena, "messages", .{ .array = array });
            try root.object.put(arena, "add_generation_prompt", .{ .bool = true });
            if (self.arch == .qwen35 or self.arch == .deepseek41) try root.object.put(arena, "enable_thinking", .{ .bool = false });
            var diag: wk.chat_template.Diagnostic = .{};
            const parts = try tpl.render(arena, root, &diag);
            const ids = try self.tok_ptr.encodeParts(arena, parts);
            return .{ .ids = ids, .thinking_open = self.arch == .qwen4exp and self.tok_ptr.endsInThinking(ids) };
        }
        if (self.arch == .deepseek41) {
            var array = std.json.Array.init(arena);
            if (self.system_prompt) |sys| {
                var m: std.json.Value = .{ .object = .empty };
                try m.object.put(arena, "role", .{ .string = "system" });
                try m.object.put(arena, "content", .{ .string = sys });
                try array.append(m);
            }
            for (self.messages.items) |msg| {
                var m: std.json.Value = .{ .object = .empty };
                try m.object.put(arena, "role", .{ .string = msg.role });
                try m.object.put(arena, "content", .{ .string = msg.content });
                try array.append(m);
            }
            var root: std.json.Value = .{ .object = .empty };
            try root.object.put(arena, "messages", .{ .array = array });
            try root.object.put(arena, "add_generation_prompt", .{ .bool = true });
            try root.object.put(arena, "enable_thinking", .{ .bool = false });
            const parts = try wk.chat_template.renderDeepseek41(arena, root);
            const ids = try self.tok_ptr.encodeParts(arena, parts);
            return .{ .ids = ids, .thinking_open = false };
        }
        if (self.arch == .muse_glimmer) {
            var array = std.json.Array.init(arena);
            if (self.system_prompt) |sys| {
                var m: std.json.Value = .{ .object = .empty };
                try m.object.put(arena, "role", .{ .string = "system" });
                try m.object.put(arena, "content", .{ .string = sys });
                try array.append(m);
            }
            for (self.messages.items) |msg| {
                var m: std.json.Value = .{ .object = .empty };
                try m.object.put(arena, "role", .{ .string = msg.role });
                try m.object.put(arena, "content", .{ .string = msg.content });
                try array.append(m);
            }
            var root: std.json.Value = .{ .object = .empty };
            try root.object.put(arena, "messages", .{ .array = array });
            try root.object.put(arena, "add_generation_prompt", .{ .bool = true });
            const bos: []const u8 = if (self.engine_ptr.loadedSource()) |src| (src.tokenizer_bos_token orelse "") else "";
            const parts = try wk.chat_template.renderMuse(arena, root, bos);
            const ids = try self.tok_ptr.encodeParts(arena, parts);
            return .{ .ids = ids, .thinking_open = false };
        }
        // qwen3 没有 GGUF 模板：与 `Tokenizer.renderChatTurn` 一致的 Qwen 通用格式。
        var text: std.ArrayList(u8) = .empty;
        if (self.system_prompt) |sys| {
            try text.appendSlice(arena, "<|im_start|>system\n");
            try text.appendSlice(arena, sys);
            try text.appendSlice(arena, "<|im_end|>\n");
        }
        for (self.messages.items) |msg| {
            try text.appendSlice(arena, "<|im_start|>");
            try text.appendSlice(arena, msg.role);
            try text.appendSlice(arena, "\n");
            try text.appendSlice(arena, msg.content);
            try text.appendSlice(arena, "<|im_end|>\n");
        }
        try text.appendSlice(arena, "<|im_start|>assistant\n<think>\n\n</think>\n\n");
        const ids = try self.tok_ptr.encode(arena, text.items);
        return .{ .ids = ids, .thinking_open = false };
    }

    fn removeOldestTurn(self: *App) bool {
        if (self.messages.items.len <= 1) return false;
        _ = self.messages.orderedRemove(0);
        if (self.messages.items.len > 1 and std.mem.eql(u8, self.messages.items[0].role, "assistant")) {
            _ = self.messages.orderedRemove(0);
        }
        return true;
    }

    fn handleSlash(self: *App, line: []const u8) !bool {
        const trimmed = std.mem.trim(u8, line, " \t");
        var it = std.mem.tokenizeAny(u8, trimmed, " \t");
        const cmd = it.next() orelse return true;
        const rest = std.mem.trim(u8, it.rest(), " \t");
        if (std.mem.eql(u8, cmd, "/quit") or std.mem.eql(u8, cmd, "/exit")) {
            self.quit = true;
            return true;
        }
        if (std.mem.eql(u8, cmd, "/help")) {
            self.show_help = true;
            return true;
        }
        if (std.mem.eql(u8, cmd, "/clear")) {
            self.clearConversation();
            self.setStatus(false, self.tr("新对话", "new conversation"));
            return true;
        }
        if (std.mem.eql(u8, cmd, "/system")) {
            if (rest.len == 0) {
                self.system_prompt = null;
                self.setStatus(false, self.tr("已清除系统提示词", "system prompt cleared"));
            } else {
                self.system_prompt = try self.allocator.dupe(u8, rest);
                self.setStatus(false, self.tr("已更新系统提示词", "system prompt updated"));
            }
            return true;
        }
        if (std.mem.eql(u8, cmd, "/temp")) {
            const v = std.fmt.parseFloat(f32, rest) catch {
                self.setStatus(true, self.tr("用法：/temp F（0 表示贪心）", "usage: /temp F  (0 = greedy)"));
                return true;
            };
            if (!std.math.isFinite(v) or v < 0) {
                self.setStatus(true, self.tr("温度必须 >= 0", "temperature must be >= 0"));
                return true;
            }
            self.sampling.temperature = v;
            self.applySampling();
            self.statusBi(false, "温度 = {d:.2}", "temperature = {d:.2}", .{v});
            self.logBi(.info, "温度 = {d:.2}", "temperature = {d:.2}", .{v});
            return true;
        }
        if (std.mem.eql(u8, cmd, "/topk")) {
            const v = std.fmt.parseInt(usize, rest, 10) catch {
                self.setStatus(true, self.tr("用法：/topk N（0 表示关闭）", "usage: /topk N  (0 = off)"));
                return true;
            };
            self.sampling.top_k = v;
            self.applySampling();
            self.statusBi(false, "top-k = {d}", "top-k = {d}", .{v});
            self.logBi(.info, "top-k = {d}", "top-k = {d}", .{v});
            return true;
        }
        if (std.mem.eql(u8, cmd, "/topp")) {
            const v = std.fmt.parseFloat(f32, rest) catch {
                self.setStatus(true, self.tr("用法：/topp F（0..1）", "usage: /topp F  (0..1)"));
                return true;
            };
            if (!std.math.isFinite(v)) {
                self.setStatus(true, self.tr("top-p 必须是有限数字", "top-p must be a finite number"));
                return true;
            }
            self.sampling.top_p = v;
            self.applySampling();
            self.statusBi(false, "top-p = {d:.2}", "top-p = {d:.2}", .{v});
            self.logBi(.info, "top-p = {d:.2}", "top-p = {d:.2}", .{v});
            return true;
        }
        if (std.mem.eql(u8, cmd, "/seed")) {
            const v = std.fmt.parseInt(u64, rest, 10) catch {
                self.setStatus(true, self.tr("用法：/seed N", "usage: /seed N"));
                return true;
            };
            self.sampling.seed = v;
            self.applySampling();
            self.statusBi(false, "种子 = {d}", "seed = {d}", .{v});
            self.logBi(.info, "种子 = {d}", "seed = {d}", .{v});
            return true;
        }
        if (std.mem.eql(u8, cmd, "/n")) {
            const v = std.fmt.parseInt(usize, rest, 10) catch {
                self.setStatus(true, self.tr("用法：/n N（0 表示不限制）", "usage: /n N (0 = no cap)"));
                return true;
            };
            self.max_new_tokens = v;
            self.stats.max_tokens = v;
            if (v == 0) {
                self.statusBi(false, "最大新 token 数 = 自动", "max new tokens = auto", .{});
                self.logBi(.info, "最大新 token 数 = 自动", "max new tokens = auto", .{});
            } else {
                self.statusBi(false, "最大新 token 数 = {d}", "max new tokens = {d}", .{v});
                self.logBi(.info, "最大新 token 数 = {d}", "max new tokens = {d}", .{v});
            }
            return true;
        }
        if (std.mem.eql(u8, cmd, "/stats")) {
            var buf: [240]u8 = undefined;
            const txt = if (self.lang == .zh)
                std.fmt.bufPrint(&buf, "{d} 轮，生成 {d} tokens，上下文 {d}/{d}", .{
                    self.stats.turns,
                    self.stats.total_generated,
                    self.stats.context_used,
                    self.stats.context_max,
                }) catch ""
            else
                std.fmt.bufPrint(&buf, "{d} {s}, {d} generated, ctx {d}/{d}", .{
                    self.stats.turns,
                    if (self.stats.turns == 1) "turn" else "turns",
                    self.stats.total_generated,
                    self.stats.context_used,
                    self.stats.context_max,
                }) catch "";
            self.setStatus(false, txt);
            return true;
        }
        self.statusBi(true, "未知命令 {s}（输入 /help 查看）", "unknown command {s} (try /help)", .{cmd});
        return true;
    }

    fn submit(self: *App) !void {
        if (self.state != .idle) return;
        const taken = try self.editor.takeAndRemember();
        defer std.heap.page_allocator.free(taken);
        const text = std.mem.trim(u8, taken, " \t\r\n");
        if (text.len == 0) return;
        if (text[0] == '/') {
            _ = try self.handleSlash(text);
            return;
        }
        const user_text = try self.allocator.dupe(u8, text);

        const job = try std.heap.page_allocator.create(TurnJob);
        job.* = .{
            .app = self,
            .io = self.io,
            .arena = std.heap.ArenaAllocator.init(std.heap.page_allocator),
            .prompt = &.{},
            .n_predict = self.max_new_tokens,
            .family = if (self.arch == .inkling2_loop) .inkling else if (self.arch == .muse_glimmer) .muse else if (self.arch == .deepseek41) .deepseek else .qwen35,
            .thinking_open = false,
            .shared = &self.shared,
        };
        errdefer {
            job.arena.deinit();
            std.heap.page_allocator.destroy(job);
        }
        const job_arena = job.arena.allocator();

        // 先把本轮用户消息放进对话，再按上下文上限必要时裁剪最早轮次。
        try self.messages.append(self.allocator, .{ .role = "user", .content = user_text });
        wk.logger.info("[TUI 请求] turn: {d}, chars: {d}", .{ self.stats.turns + 1, user_text.len });
        var prompt: PromptResult = undefined;
        var trimmed_any = false;
        while (true) {
            prompt = self.buildPrompt(job_arena) catch |err| {
                _ = self.messages.pop();
                const msg = if (self.lang == .zh)
                    try std.fmt.allocPrint(self.allocator, "提示词模板失败：{s}", .{@errorName(err)})
                else
                    try std.fmt.allocPrint(self.allocator, "Prompt template failed: {s}", .{@errorName(err)});
                try self.addNotice(.err, msg);
                self.setStatus(true, self.tr("提示词构造失败", "prompt construction failed"));
                job.arena.deinit();
                std.heap.page_allocator.destroy(job);
                return;
            };
            if (prompt.ids.len > 0 and prompt.ids.len < self.max_context) break;
            if (self.messages.items.len > 1 and self.removeOldestTurn()) {
                trimmed_any = true;
                continue;
            }
            _ = self.messages.pop();
            const msg = if (self.lang == .zh)
                try std.fmt.allocPrint(self.allocator, "提示词为 {d} tokens，上下文只能容纳 {d}", .{ prompt.ids.len, self.max_context })
            else
                try std.fmt.allocPrint(self.allocator, "Prompt is {d} tokens, context holds {d}", .{ prompt.ids.len, self.max_context });
            try self.addNotice(.err, msg);
            self.setStatus(true, self.tr("提示词超过模型上下文", "prompt exceeds model context"));
            job.arena.deinit();
            std.heap.page_allocator.destroy(job);
            return;
        }
        if (trimmed_any) {
            const msg = if (self.lang == .zh)
                try std.fmt.allocPrint(self.allocator, "已裁剪较早轮次以适配 {d} tokens。", .{self.max_context})
            else
                try std.fmt.allocPrint(self.allocator, "Trimmed earlier turns to fit {d} tokens.", .{self.max_context});
            try self.addNotice(.system, msg);
        }
        try self.addUserEntry(user_text);
        if (self.last_prompt) |lp| self.allocator.free(lp);
        self.last_prompt = try self.allocator.dupe(u8, user_text);
        self.clearStatus();
        self.scroll_state = .{};
        self.show_help = false;
        self.live_reasoning_open = false;
        self.live_tools_open = false;
        if (self.max_new_tokens == 0) {
            self.logBi(.info, "第 {d} 轮：提示词 {d} tokens，最大 自动", "turn {d}: prompt {d} tokens, max auto", .{ self.stats.turns + 1, prompt.ids.len });
        } else {
            self.logBi(.info, "第 {d} 轮：提示词 {d} tokens，最大 {d}", "turn {d}: prompt {d} tokens, max {d}", .{ self.stats.turns + 1, prompt.ids.len, self.max_new_tokens });
        }

        job.prompt = prompt.ids;
        job.thinking_open = prompt.thinking_open;
        self.turn_prompt_len = prompt.ids.len;

        {
            self.shared.lock();
            self.shared.content.clearRetainingCapacity();
            self.shared.reasoning.clearRetainingCapacity();
            self.shared.phase = .prefill;
            self.shared.generated = 0;
            self.shared.first_token_ns = null;
            self.shared.last_token_ns = null;
            self.shared.tok_s = null;
            self.shared.done = false;
            self.shared.halt.clear();
            self.turn_start_ns = nowNs(self.io);
            self.shared.start_ns = self.turn_start_ns;
            self.shared.unlock();
        }
        self.stats.turn_tokens = 0;
        self.stats.current_tok_s = null;
        self.state = .prefilling;
        self.last_spark_ns = self.turn_start_ns;
        self.dirty = true;

        self.turn_job = job;
        self.turn_thread = try std.Thread.spawn(.{}, turnThread, .{job});
    }

    fn setView(self: *App, v: render.View) void {
        if (self.view == v) return;
        self.view = v;
        self.scroll_state = .{};
        self.dirty = true;
    }

    fn setLang(self: *App, lang: render.Lang) void {
        if (self.lang == lang) return;
        self.lang = lang;
        self.dirty = true;
    }

    fn handleClick(self: *App, x: usize, y: usize) void {
        if (self.show_help) {
            self.show_help = false;
            return;
        }
        var i = self.hits.items.len;
        while (i > 0) {
            i -= 1;
            const h = self.hits.items[i];
            if (x >= h.x and x < h.x + h.w and y >= h.y and y < h.y + h.h) {
                switch (h.action) {
                    .tab_monitor => self.setView(.monitor),
                    .tab_agent => self.setView(.agent),
                    .toggle_reasoning => self.toggleReasoning(h.index),
                    .toggle_tools => self.toggleTools(h.index),
                    .lang_zh => self.setLang(.zh),
                    .lang_en => self.setLang(.en),
                }
                return;
            }
        }
    }

    fn toggleReasoning(self: *App, index: usize) void {
        if (index == render.live_hit_index) {
            self.live_reasoning_open = !self.live_reasoning_open;
        } else if (index < self.entries.items.len) {
            self.entries.items[index].reasoning_open = !self.entries.items[index].reasoning_open;
        }
        self.dirty = true;
    }

    fn toggleTools(self: *App, index: usize) void {
        if (index == render.live_hit_index) {
            self.live_tools_open = !self.live_tools_open;
        } else if (index < self.entries.items.len) {
            self.entries.items[index].tools_open = !self.entries.items[index].tools_open;
        }
        self.dirty = true;
    }

    fn toggleAllReasoning(self: *App) void {
        var any_open = self.live_reasoning_open;
        for (self.entries.items) |e| {
            if (e.reasoning_open) {
                any_open = true;
                break;
            }
        }
        const open = !any_open;
        self.live_reasoning_open = open;
        for (self.entries.items) |*e| e.reasoning_open = open;
        self.dirty = true;
    }

    fn toggleAllTools(self: *App) void {
        var any_open = self.live_tools_open;
        for (self.entries.items) |e| {
            if (e.tools_open) {
                any_open = true;
                break;
            }
        }
        const open = !any_open;
        self.live_tools_open = open;
        for (self.entries.items) |*e| e.tools_open = open;
        self.dirty = true;
    }

    /// 悬停时按命中表反查当前可点击项；只有悬停目标变化时才标脏重绘，
    /// 避免移动事件洪流导致整帧反复刷新。
    fn handleHover(self: *App, x: usize, y: usize) void {
        var found: ?render.HoverTarget = null;
        var i = self.hits.items.len;
        while (i > 0) {
            i -= 1;
            const h = self.hits.items[i];
            if (x >= h.x and x < h.x + h.w and y >= h.y and y < h.y + h.h) {
                found = .{ .action = h.action, .index = h.index };
                break;
            }
        }
        if (!std.meta.eql(found, self.hover)) {
            self.hover = found;
            self.dirty = true;
        }
    }

    fn handleKey(self: *App, key: input.Key) !void {
        switch (key) {
            .hover => |c| {
                self.handleHover(c.x, c.y);
                return;
            },
            else => {},
        }
        self.dirty = true;
        if (self.show_help) {
            // 任意键关闭帮助浮层；F1 与 Esc 行为一致。
            self.show_help = false;
            return;
        }
        const busy = self.state == .prefilling or self.state == .generating;
        switch (key) {
            .click => |c| {
                self.handleClick(c.x, c.y);
                return;
            },
            .f2 => {
                self.setView(if (self.view == .monitor) .agent else .monitor);
                return;
            },
            .f1 => {
                self.show_help = true;
                return;
            },
            .ctrl_t => {
                self.theme = if (self.theme == .dark) .light else .dark;
                return;
            },
            .ctrl_o => {
                self.toggleAllReasoning();
                return;
            },
            .ctrl_r => {
                self.toggleAllTools();
                return;
            },
            else => {},
        }
        if (self.view == .monitor) {
            // 监控视图里不接收文本输入；只保留滚动、停止与退出。
            switch (key) {
                .page_up => self.scroll_state.scroll +|= scrollPageStep(),
                .page_down => self.scroll_state.scroll -|= scrollPageStep(),
                .scroll_up => self.scroll_state.scroll +|= 3,
                .scroll_down => self.scroll_state.scroll -|= 3,
                .escape => if (busy) self.requestHalt(),
                .ctrl_c => {
                    if (busy) {
                        self.requestHalt();
                    } else {
                        self.quit = true;
                    }
                },
                .ctrl_d => {
                    if (!busy) self.quit = true;
                },
                else => {},
            }
            return;
        }
        switch (key) {
            .char => |cp| try self.editor.insertCodepoint(cp),
            .enter => try self.submit(),
            .backspace => self.editor.backspace(),
            .delete => self.editor.delete(),
            .left => self.editor.left(),
            .right => self.editor.right(),
            .home, .ctrl_a => self.editor.home(),
            .end, .ctrl_e => self.editor.moveEnd(),
            .ctrl_u => self.editor.killBefore(),
            .ctrl_w => self.editor.killWordBefore(),
            .up => if (!busy) try self.editor.historyUp(),
            .down => if (!busy) try self.editor.historyDown(),
            .page_up => self.scroll_state.scroll +|= scrollPageStep(),
            .page_down => self.scroll_state.scroll -|= scrollPageStep(),
            .scroll_up => self.scroll_state.scroll +|= 3,
            .scroll_down => self.scroll_state.scroll -|= 3,
            .ctrl_l => {
                if (!busy) {
                    self.clearConversation();
                    self.setStatus(false, self.tr("新对话", "new conversation"));
                }
            },
            .escape => {
                if (busy) self.requestHalt() else self.editor.clear();
            },
            .ctrl_c => {
                if (busy) {
                    self.requestHalt();
                } else if (self.state == .idle) {
                    if (self.editor.value().len > 0) {
                        self.editor.clear();
                    } else {
                        self.quit = true;
                    }
                } else {
                    self.quit = true;
                }
            },
            .ctrl_d => {
                if (self.state == .idle and self.editor.value().len == 0) {
                    self.quit = true;
                } else {
                    self.editor.delete();
                }
            },
            .tab => try self.editor.insertCodepoint(' '),
            .paste_begin, .paste_end => {},
            else => {},
        }
    }

    fn buildScene(self: *App, frame: std.mem.Allocator) !render.Scene {
        self.refreshStateFromShared();
        const busy = self.state == .prefilling or self.state == .generating;
        const now = nowNs(self.io);
        var live_content: []const u8 = "";
        var live_reasoning: []const u8 = "";
        var current_tps: ?f64 = null;
        var generated: usize = 0;
        if (busy) {
            self.shared.lock();
            const cn = width.completeUtf8Len(self.shared.content.items);
            live_content = try frame.dupe(u8, self.shared.content.items[0..cn]);
            const rn = width.completeUtf8Len(self.shared.reasoning.items);
            live_reasoning = try frame.dupe(u8, self.shared.reasoning.items[0..rn]);
            current_tps = self.shared.tok_s;
            generated = self.shared.generated;
            self.shared.unlock();
        }
        var stats = self.stats;
        stats.spark = self.sparkSlice();
        stats.live_elapsed_s = if (busy or self.state == .loading) @as(f64, @floatFromInt(now - self.turn_start_ns)) / 1e9 else 0;
        stats.current_tok_s = current_tps;
        if (self.state == .generating or self.state == .prefilling) {
            stats.turn_tokens = generated;
            stats.context_used = self.turn_prompt_len + generated;
        }
        stats.elapsed_s = @as(f64, @floatFromInt(now - self.session_start_ns)) / 1e9;
        return .{
            .model_name = self.model_name,
            .model_path = self.model_path,
            .arch = self.arch_label,
            .backend = self.backend_label,
            .device = self.device_label,
            .layers = self.layers,
            .hidden = self.hidden,
            .adapter = if (self.opts.load.adapter_path) |p| std.fs.path.basename(p) else null,
            .state = self.state,
            .status = self.statusSlice(),
            .status_is_error = self.status_error,
            .sampling = self.sampling,
            .stats = stats,
            .entries = self.entries.items,
            .live_content = live_content,
            .live_reasoning = live_reasoning,
            .input = self.editor.value(),
            .cursor = self.editor.cursor,
            .scroll = self.scroll_state.scroll,
            .scroll_state = &self.scroll_state,
            .show_help = self.show_help,
            .theme = self.theme,
            .glyphs = self.glyphs,
            .color = self.color,
            .tick = self.tick,
            .view = self.view,
            .lang = self.lang,
            .hit_sink = &self.hits,
            .hit_allocator = self.allocator,
            .hover = self.hover,
            .live_reasoning_open = self.live_reasoning_open,
            .live_tools_open = self.live_tools_open,
            .last_prompt = self.last_prompt,
            .resources = self.resources,
            // 快照一份：HTTP 线程可能在绘制期间追加日志，避免读到被重分配的数组。
            .logs = self.snapshotLogs(frame),
        };
    }

    fn snapshotLogs(self: *App, frame: std.mem.Allocator) []const render.LogEntry {
        self.logs_mu.lockUncancelable(self.io);
        defer self.logs_mu.unlock(self.io);
        const copy = frame.alloc(render.LogEntry, self.logs.items.len) catch return &.{};
        @memcpy(copy, self.logs.items);
        return copy;
    }
};

// ==== 渲染循环 ====

fn scrollPageStep() usize {
    const h = terminalSize().h;
    return if (h > 12) h - 10 else 5;
}

fn drawFrame(app: *App) !void {
    _ = app.frame_arena.reset(.retain_capacity);
    const fa = app.frame_arena.allocator();
    const sz = terminalSize();
    var g = try grid_mod.Grid.init(fa, sz.w, sz.h);
    defer g.deinit();
    app.hits.clearRetainingCapacity();
    const scene = try app.buildScene(fa);
    try render.render(fa, &g, scene);
    const ansi = try g.ansiAlloc(fa, app.color);
    // 整帧重绘前先隐藏光标，避免写入过程中终端把可见光标扫过屏幕造成乱跳。
    if (app.last_w != sz.w or app.last_h != sz.h) {
        try writeOut(app.io, "\x1b[?25l\x1b[2J");
        app.last_w = sz.w;
        app.last_h = sz.h;
    }
    try writeOut(app.io, "\x1b[?25l");
    try writeOut(app.io, ansi);
    // 把终端硬件光标移到输入框插入点并显示：输入法（IME）会把候选栏/预编辑
    // 放在硬件光标附近；纯 loading 画面没有输入位置时隐藏光标。
    var cursor_buf: [64]u8 = undefined;
    const cursor_seq = if (g.cursor_x != null and g.cursor_y != null)
        std.fmt.bufPrint(&cursor_buf, "\x1b[{d};{d}H\x1b[?25h", .{ g.cursor_y.? + 1, g.cursor_x.? + 1 }) catch "\x1b[?25l"
    else
        "\x1b[?25l";
    try writeOut(app.io, cursor_seq);
}

fn parseFirstU64(text: []const u8) ?u64 {
    var it = std.mem.tokenizeAny(u8, text, " \t\r\n");
    const tok = it.next() orelse return null;
    return std.fmt.parseInt(u64, tok, 10) catch null;
}

fn fileTimeU64(ft: WinFileTime) u64 {
    return (@as(u64, ft.high) << 32) | @as(u64, ft.low);
}

fn sampleResources(app: *App) void {
    const old = app.resources;
    var res: render.Resources = .{};
    if (comptime builtin.os.tag == .windows) {
        var ms: WinMemoryStatusEx = undefined;
        ms.length = @sizeOf(WinMemoryStatusEx);
        if (GlobalMemoryStatusEx(&ms) != 0 and ms.total_phys > 0) {
            res.ram_total_mb = ms.total_phys >> 20;
            res.ram_used_mb = (ms.total_phys - @min(ms.avail_phys, ms.total_phys)) >> 20;
        }
        var idle_t: WinFileTime = undefined;
        var kernel_t: WinFileTime = undefined;
        var user_t: WinFileTime = undefined;
        if (GetSystemTimes(&idle_t, &kernel_t, &user_t) != 0) {
            const idle = fileTimeU64(idle_t);
            const kern = fileTimeU64(kernel_t);
            const user = fileTimeU64(user_t);
            const total = kern + user;
            if (app.cpu_prev_valid and total > app.cpu_prev_kernel + app.cpu_prev_user and idle >= app.cpu_prev_idle) {
                const dt = total - (app.cpu_prev_kernel + app.cpu_prev_user);
                const di = idle - app.cpu_prev_idle;
                if (dt > 0) {
                    const busy: f64 = if (di < dt) @as(f64, @floatFromInt(dt - di)) / @as(f64, @floatFromInt(dt)) else 0;
                    res.cpu_pct = std.math.clamp(busy * 100.0, 0.0, 100.0);
                }
            }
            app.cpu_prev_idle = idle;
            app.cpu_prev_kernel = kern;
            app.cpu_prev_user = user;
            app.cpu_prev_valid = true;
        }
    } else if (comptime builtin.os.tag == .linux) {
        const pa = std.heap.page_allocator;
        if (std.Io.Dir.cwd().readFileAlloc(app.io, "/proc/meminfo", pa, .limited(64 * 1024))) |data| {
            defer pa.free(data);
            var total_kb: ?u64 = null;
            var avail_kb: ?u64 = null;
            var it = std.mem.splitScalar(u8, data, '\n');
            while (it.next()) |line| {
                if (std.mem.startsWith(u8, line, "MemTotal:")) total_kb = parseFirstU64(line["MemTotal:".len..]);
                if (std.mem.startsWith(u8, line, "MemAvailable:")) avail_kb = parseFirstU64(line["MemAvailable:".len..]);
            }
            if (total_kb) |total| {
                res.ram_total_mb = total / 1024;
                if (avail_kb) |avail| res.ram_used_mb = if (total > avail) (total - avail) / 1024 else 0;
            }
        } else |_| {}
        if (std.Io.Dir.cwd().readFileAlloc(app.io, "/proc/stat", pa, .limited(64 * 1024))) |data| {
            defer pa.free(data);
            if (std.mem.indexOfScalar(u8, data, '\n')) |nl| {
                const line = data[0..nl];
                if (std.mem.startsWith(u8, line, "cpu ")) {
                    var nums: [8]u64 = undefined;
                    @memset(&nums, 0);
                    var count: usize = 0;
                    var it = std.mem.tokenizeAny(u8, line[4..], " \t");
                    while (it.next()) |tok| {
                        if (count >= nums.len) break;
                        nums[count] = std.fmt.parseInt(u64, tok, 10) catch 0;
                        count += 1;
                    }
                    if (count >= 4) {
                        var total: u64 = 0;
                        for (nums[0..count]) |v| total += v;
                        const idle_all = nums[3] + (if (count > 4) nums[4] else 0);
                        if (app.cpu_prev_valid and total > app.cpu_prev_total and idle_all >= app.cpu_prev_idle) {
                            const dt = total - app.cpu_prev_total;
                            const di = idle_all - app.cpu_prev_idle;
                            if (dt > 0) {
                                const busy: f64 = if (di < dt) @as(f64, @floatFromInt(dt - di)) / @as(f64, @floatFromInt(dt)) else 0;
                                res.cpu_pct = std.math.clamp(busy * 100.0, 0.0, 100.0);
                            }
                        }
                        app.cpu_prev_total = total;
                        app.cpu_prev_idle = idle_all;
                        app.cpu_prev_valid = true;
                    }
                }
            }
        } else |_| {}
    }
    if (comptime wk.backend.cuda_built) {
        const S = struct {
            extern fn cudaMemGetInfo(free: *usize, total: *usize) c_int;
        };
        var free_mem: usize = 0;
        var total_mem: usize = 0;
        if (S.cudaMemGetInfo(&free_mem, &total_mem) == 0 and total_mem > 0 and free_mem <= total_mem) {
            res.gpu_total_mb = total_mem >> 20;
            res.gpu_used_mb = (total_mem - free_mem) >> 20;
        }
    }
    if (!app.nvml_tried) {
        app.nvml_tried = true;
        app.nvml = gpu_info.Nvml.init() catch null;
    }
    if (app.nvml) |*n| {
        const rd = n.read();
        if (rd.temp_c) |t| res.gpu_temp_c = t;
        if (rd.power_w) |w| res.gpu_power_w = w;
        if (rd.power_limit_w) |w| res.gpu_power_limit_w = w;
        if (rd.util_pct) |u| res.gpu_util_pct = u;
        if (rd.mem_total_mb) |total| {
            res.gpu_total_mb = total;
            if (rd.mem_used_mb) |used| res.gpu_used_mb = used;
        }
    }
    app.resources = res;
    if (!std.meta.eql(old, res)) app.dirty = true;
}

fn windowsReadRecords(buf: []WinInputRecord, timeout_ms: i32) usize {
    if (buf.len == 0) return 0;
    const hin = GetStdHandle(win_std_input_handle) orelse return 0;
    var waited: u32 = 0;
    const total: u32 = if (timeout_ms > 0) @intCast(timeout_ms) else 0;
    while (true) {
        var count: u32 = 0;
        if (GetNumberOfConsoleInputEvents(hin, &count) == 0) return 0;
        if (count != 0) break;
        if (waited >= total) return 0;
        const step = @min(@as(u32, 5), total - waited);
        Sleep(step);
        waited += step;
    }
    var nread: u32 = 0;
    if (ReadConsoleInputW(hin, buf.ptr, @intCast(buf.len), &nread) == 0) return 0;
    return @intCast(nread);
}

fn windowsHandleMouse(app: *App, rec: *const WinMouseEventRecord) !void {
    if (rec.event_flags == win_mouse_wheeled) {
        const delta: i16 = @bitCast(@as(u16, @truncate(rec.button_state >> 16)));
        if (delta == 0) return;
        const mag: u32 = @intCast(if (delta < 0) -@as(i32, delta) else @as(i32, delta));
        const steps: usize = @min(@as(usize, 10), @max(@as(usize, 1), (mag + 119) / 120));
        const key: input.Key = if (delta > 0) .scroll_up else .scroll_down;
        for (0..steps) |_| try app.handleKey(key);
        return;
    }
    if (rec.event_flags != 0) return;
    // 只在左键按下沿触发点击；鼠标坐标是屏幕缓冲区坐标，需减去窗口原点。
    const left_down = (rec.button_state & win_mouse_left_button) != 0;
    const prev_down = (app.win_mouse_prev & win_mouse_left_button) != 0;
    app.win_mouse_prev = rec.button_state;
    if (!left_down or prev_down) return;
    const hout = GetStdHandle(win_std_output_handle) orelse return;
    var info: WinConsoleScreenBufferInfo = undefined;
    if (GetConsoleScreenBufferInfo(hout, &info) == 0) return;
    const px = @as(i32, rec.mouse_position.x) - @as(i32, info.window.left);
    const py = @as(i32, rec.mouse_position.y) - @as(i32, info.window.top);
    if (px < 0 or py < 0) return;
    try app.handleKey(.{ .click = .{ .x = @intCast(px), .y = @intCast(py) } });
}

fn windowsHandleKey(app: *App, rec: *const WinKeyEventRecord) !void {
    if (rec.key_down == 0) return;
    const vk = rec.virtual_key_code;
    const mods = rec.control_key_state;
    const ctrl = (mods & (win_left_ctrl | win_right_ctrl)) != 0;
    const alt = (mods & (win_left_alt | win_right_alt)) != 0;
    const shift = (mods & win_shift) != 0;
    var repeat: usize = @max(@as(usize, 1), rec.repeat_count);
    if (repeat > 64) repeat = 64;

    if (ctrl and !alt and vk >= 'A' and vk <= 'Z') {
        const key: input.Key = switch (vk) {
            'A' => .ctrl_a,
            'C' => .ctrl_c,
            'D' => .ctrl_d,
            'E' => .ctrl_e,
            'L' => .ctrl_l,
            'O' => .ctrl_o,
            'R' => .ctrl_r,
            'T' => .ctrl_t,
            'U' => .ctrl_u,
            'W' => .ctrl_w,
            else => return,
        };
        try app.handleKey(key);
        return;
    }
    switch (vk) {
        win_vk_return => {
            for (0..repeat) |_| try app.handleKey(.enter);
            return;
        },
        win_vk_back => {
            for (0..repeat) |_| try app.handleKey(.backspace);
            return;
        },
        win_vk_tab => {
            for (0..repeat) |_| try app.handleKey(.tab);
            return;
        },
        win_vk_escape => {
            try app.handleKey(.escape);
            return;
        },
        win_vk_left => {
            for (0..repeat) |_| try app.handleKey(.left);
            return;
        },
        win_vk_right => {
            for (0..repeat) |_| try app.handleKey(.right);
            return;
        },
        win_vk_up => {
            const key: input.Key = if (shift) .scroll_up else .up;
            for (0..repeat) |_| try app.handleKey(key);
            return;
        },
        win_vk_down => {
            const key: input.Key = if (shift) .scroll_down else .down;
            for (0..repeat) |_| try app.handleKey(key);
            return;
        },
        win_vk_home => {
            for (0..repeat) |_| try app.handleKey(.home);
            return;
        },
        win_vk_end => {
            for (0..repeat) |_| try app.handleKey(.end);
            return;
        },
        win_vk_prior => {
            for (0..repeat) |_| try app.handleKey(.page_up);
            return;
        },
        win_vk_next => {
            for (0..repeat) |_| try app.handleKey(.page_down);
            return;
        },
        win_vk_delete => {
            for (0..repeat) |_| try app.handleKey(.delete);
            return;
        },
        win_vk_f1 => {
            try app.handleKey(.f1);
            return;
        },
        win_vk_f2 => {
            try app.handleKey(.f2);
            return;
        },
        else => {},
    }

    const ch = rec.unicode_char;
    if (ch == 0) return;
    if (ch < 0x20 or ch == 0x7F) {
        const key: ?input.Key = switch (ch) {
            0x03 => .ctrl_c,
            0x04 => .ctrl_d,
            0x08 => .backspace,
            0x09 => .tab,
            0x0A, 0x0D => .enter,
            0x0C => .ctrl_l,
            0x0F => .ctrl_o,
            0x12 => .ctrl_r,
            0x14 => .ctrl_t,
            0x15 => .ctrl_u,
            0x17 => .ctrl_w,
            0x01 => .ctrl_a,
            0x05 => .ctrl_e,
            0x1B => .escape,
            else => null,
        };
        if (key) |k| try app.handleKey(k);
        return;
    }
    var cp: u21 = undefined;
    if (ch >= 0xD800 and ch <= 0xDBFF) {
        app.win_high_surrogate = ch;
        return;
    }
    if (ch >= 0xDC00 and ch <= 0xDFFF) {
        if (app.win_high_surrogate == 0) return;
        const high: u32 = app.win_high_surrogate;
        app.win_high_surrogate = 0;
        cp = @intCast(0x10000 + ((high - 0xD800) << 10) + (@as(u32, ch) - 0xDC00));
    } else {
        app.win_high_surrogate = 0;
        cp = @intCast(ch);
    }
    for (0..repeat) |_| try app.handleKey(.{ .char = cp });
}

fn readKeysWindows(app: *App, timeout_ms: i32) !void {
    var recs: [128]WinInputRecord = undefined;
    var total: usize = 0;
    while (total < recs.len) {
        const n = windowsReadRecords(recs[total..], if (total == 0) timeout_ms else 0);
        if (n == 0) break;
        total += n;
    }
    if (total == 0) return;
    for (recs[0..total]) |*rec| {
        switch (rec.event_type) {
            win_key_event => try windowsHandleKey(app, &rec.event.key),
            win_mouse_event => try windowsHandleMouse(app, &rec.event.mouse),
            win_window_buffer_size_event => app.dirty = true,
            else => {},
        }
        if (app.quit) return;
    }
}

fn readKeys(app: *App, timeout_ms: i32) !void {
    if (comptime builtin.os.tag == .windows) {
        try readKeysWindows(app, timeout_ms);
        return;
    }
    var pfd = [_]std.posix.pollfd{.{ .fd = 0, .events = std.posix.POLL.IN, .revents = 0 }};
    const ready = std.posix.poll(&pfd, timeout_ms) catch 0;
    if (ready > 0 and (pfd[0].revents & std.posix.POLL.IN) != 0) {
        var buf: [512]u8 = undefined;
        const n = std.posix.read(0, &buf) catch 0;
        if (n == 0) {
            app.quit = true;
            return;
        }
        try app.key_parser.push(buf[0..n]);
        while (app.key_parser.next()) |key| {
            try app.handleKey(key);
            if (app.quit) return;
        }
    } else if (ready == 0) {
        if (app.key_parser.flushTimeout()) |key| {
            try app.handleKey(key);
        }
    }
}

fn printTerminalError(err_out: *Io.Writer) !void {
    try err_out.writeAll("error: `wukong tui` needs an interactive terminal on stdin and stdout\n");
    try err_out.flush();
}

pub fn run(arena: std.mem.Allocator, io: Io, opts: inference.Options, out: *Io.Writer, err_out: *Io.Writer) !void {
    try runInner(arena, io, opts, out, err_out);
    // 正常退出时直接结束进程：界面与引擎已在 `runInner` 的清理里释放。
    // 用 `_exit` 而非 `libc exit`，跳过 atexit 处理器（运行时 arena
    // 释放等收尾）在部分环境下长时间停留的问题。
    if (comptime builtin.os.tag == .linux) {
        std.c._exit(0);
    } else {
        std.process.exit(0);
    }
}

fn runInner(arena: std.mem.Allocator, io: Io, opts: inference.Options, out: *Io.Writer, err_out: *Io.Writer) !void {
    _ = out;
    const arch = switch (wk.engine.probeArch(arena, io, opts.path) catch |err| {
        try err_out.print("error: failed to probe '{s}': {s}\n", .{ opts.path, @errorName(err) });
        try err_out.flush();
        return err;
    }) {
        .known => |a| a,
        .unknown => |name| {
            try err_out.print("error: '{s}' declares unsupported general.architecture = \"{s}\"\n", .{ opts.path, name });
            try err_out.flush();
            return error.UnsupportedArchitecture;
        },
    };
    if (arch == .qwen4exp and opts.projector != null) return error.UnsupportedImageInput;
    if (opts.load.max_vram != null and (arch != .qwen4exp or opts.load.backend_kind != .cuda or !wk.backend.cuda_built)) {
        try err_out.writeAll("error: --max-vram requires Qwen4exp with the CUDA backend\n");
        try err_out.flush();
        return error.UnsupportedVramLimit;
    }

    var app = App.init(arena, io, opts, arch) catch |err| {
        try err_out.print("error: failed to initialise TUI: {s}\n", .{@errorName(err)});
        try err_out.flush();
        return err;
    };
    app.engine_ptr = &app.engine_storage;
    app.tok_ptr = &app.tok;
    defer app.deinit();

    var term = Terminal.enter(io) catch |err| {
        if (err == error.NotATerminal) {
            try printTerminalError(err_out);
            return err;
        }
        if (err == error.UnsupportedPlatform) {
            try err_out.writeAll("error: `wukong tui` requires a Windows console with VT sequence support (Windows Terminal / Windows 10+)\n");
            try err_out.flush();
            return err;
        }
        return err;
    };
    defer term.leave(io);
    // 全屏 TUI 运行时只写日志文件，避免控制台回显打断界面。
    wk.logger.console_echo = false;
    // 日志回流到监控面板的活动日志（包括内嵌 HTTP 服务的请求日志）。
    if (wk.logger.g_logger) |logger| {
        logger.sink = loggerSink;
        logger.sink_ctx = @ptrCast(&app);
    }
    // 清理 defer 写在函数作用域：写在 `if` 块内会随块结束立即执行，
    // 把刚设置的 sink 清掉。defer 顺序保证它先于 `defer app.deinit()` 执行。
    defer if (wk.logger.g_logger) |logger| {
        logger.sink = null;
        logger.sink_ctx = null;
    };

    // 加载阶段：工作线程读模型，主线程画旋转指示符并响应退出。
    app.model_path = opts.path;
    app.model_name = std.fs.path.basename(opts.path);
    app.turn_start_ns = nowNs(io);
    app.state = .loading;
    var load_job = LoadJob{ .app = &app, .io = io, .opts = &opts, .arch = arch, .allocator = arena };
    const load_thread = std.Thread.spawn(.{}, loadThread, .{&load_job}) catch |err| {
        try err_out.print("error: failed to start loader: {s}\n", .{@errorName(err)});
        try err_out.flush();
        return err;
    };
    while (true) {
        var done = false;
        var load_err: ?anyerror = null;
        {
            app.shared.lock();
            done = app.shared.loading_done;
            load_err = app.shared.load_error;
            app.shared.unlock();
        }
        app.tick += 1;
        try drawFrame(&app);
        if (done) {
            load_thread.join();
            if (load_err) |e| {
                term.leave(io);
                try err_out.print("error: failed to load '{s}': {s}\n", .{ opts.path, @errorName(e) });
                try err_out.flush();
                return e;
            }
            break;
        }
        if (app.state == .loading) {
            if (comptime builtin.os.tag == .windows) {
                var recs: [64]WinInputRecord = undefined;
                const n = windowsReadRecords(recs[0..], 60);
                for (recs[0..n]) |*rec| {
                    if (rec.event_type != win_key_event or rec.event.key.key_down == 0) continue;
                    const mods = rec.event.key.control_key_state;
                    const ctrl = (mods & (win_left_ctrl | win_right_ctrl)) != 0;
                    if (ctrl and (rec.event.key.virtual_key_code == 'C' or rec.event.key.virtual_key_code == 'D')) {
                        // 加载线程无法安全中断；恢复终端后直接退出进程，跳过可能竞争中的资源释放。
                        term.leave(io);
                        std.process.exit(130);
                    }
                }
            } else {
                // 轮询按键，但加载阶段只接受退出。
                var pfd = [_]std.posix.pollfd{.{ .fd = 0, .events = std.posix.POLL.IN, .revents = 0 }};
                const ready = std.posix.poll(&pfd, 60) catch 0;
                if (ready > 0 and (pfd[0].revents & std.posix.POLL.IN) != 0) {
                    var buf: [64]u8 = undefined;
                    const n = std.posix.read(0, &buf) catch 0;
                    if (n > 0) {
                        try app.key_parser.push(buf[0..n]);
                        while (app.key_parser.next()) |key| {
                            if (key == .ctrl_c or key == .ctrl_d) {
                                // 加载线程无法安全中断；恢复终端后直接退出进程，跳过可能竞争中的资源释放。
                                term.leave(io);
                                std.process.exit(130);
                            }
                        }
                    }
                }
            }
        }
    }
    app.state = .idle;
    app.session_start_ns = nowNs(io);
    app.turn_start_ns = app.session_start_ns;
    app.stats.context_max = app.max_context;
    app.stats.max_tokens = app.max_new_tokens;
    app.dirty = true;
    app.logBi(.ok, "模型已加载：{s}（{s}，{s}，上下文 {d}）", "model loaded: {s} ({s}, {s}, ctx {d})", .{ app.model_name, app.arch_label, app.backend_label, app.max_context });
    app.pushLog(.info, app.tr("监控面板就绪；按 F2 或点击「对话」开始聊天", "monitor ready; press F2 or click AGENT to chat"));
    // 模型就绪后后台启动内嵌 HTTP 服务，与 `wukong serve` 共享同一引擎。
    startEmbeddedServe(&app);
    sampleResources(&app);
    app.next_sample_ns = nowNs(io) + 500_000_000;

    // 主事件循环。
    while (!app.quit) {
        const busy = app.state == .prefilling or app.state == .generating;
        const timeout_ms: i32 = if (busy) 33 else 180;
        try readKeys(&app, timeout_ms);
        if (app.quit) break;
        if (busy) {
            try app.pollTurn();
        }
        const now_loop = nowNs(io);
        if (now_loop >= app.next_sample_ns) {
            sampleResources(&app);
            app.next_sample_ns = now_loop + 500_000_000;
        }
        if (app.state == .loading) {
            app.tick += 1;
        }
        const sz_now = terminalSize();
        const resized = sz_now.w != app.last_w or sz_now.h != app.last_h;
        if (busy or app.dirty or resized) {
            if (busy or app.state == .generating or app.state == .prefilling) app.tick += 1;
            try drawFrame(&app);
            app.dirty = false;
        }
    }
    // 退出前等待正在进行的生成线程，避免 engine 在工作线程仍被使用时释放。
    if (app.turn_thread) |t| {
        app.shared.lock();
        app.shared.halt.request();
        app.shared.unlock();
        t.join();
        app.turn_thread = null;
    }
    if (app.turn_job) |job| {
        job.arena.deinit();
        std.heap.page_allocator.destroy(job);
        app.turn_job = null;
    }
    // 停止内嵌 HTTP 服务并等待其线程退出，再释放引擎。
    stopEmbeddedServe(&app);
}
