# Zig 全栈 spike 结论（语言决策门 · 2026-08-22）

对应决策门：`docs/产品方向.md` §6.7、`docs/工作计划.md` 阶段 0.5。
判定规则：两个 spike 均过 → 主线翻转为 **Zig 全栈**；任一不过 → 应用层维持 Rust。

- **判定：两个 spike 均过门（附保留条件）→ 主线翻转为 Zig 全栈。**
- **追加判定（2026-08-22 深夜）：TUI markdown spike-lite 过门（§TUI markdown）→
  Zig TUI 应用层维持主线；Plan B（产品方向 6.4）不触发，保留为保险。**
- 保留条件：Windows / macOS 的**运行时**验证在本 Linux host 上只能做到"构建 + 启动"
  （细节见下文"验证矩阵"与"发现 4"），真机运行验证列为 M0.5 收尾遗留项（真机或 CI），
  不阻塞主线翻转——构建与启动证据 + wine 下 JSON 路径全通过已足够支撑翻转，
  真机若证伪再回滚（spike 代码在 spikes/，回滚成本≈0）。

## 环境

- host：Linux x86_64（Ubuntu 24.04）
- Zig：0.16.0（`~/software/zig-x86_64-linux-0.16.0/zig`，版本锁定对冲 std 漂移）
- TUI 依赖：libvaxis 0.6.0（`build.zig.zon` 锁定 commit `c060d31`）；md4c
  （vendor 于 `tui/c-src/md4c/`，MIT，2 个 C 文件零第三方依赖）
- houtou 依赖：零第三方（`std.http.Client` + `std.json`）

## TUI spike（`tui/`）

全屏 TUI：标题栏 + 带边框流式回复区（中英混排、按显示宽度换行、滚动到最新行、
闪烁光标）+ 状态栏（token/按键/渲染计数、STREAMING/PAUSED、终端尺寸、最后按键）+
快捷键提示栏。模拟 token 流每 30–50ms 一个到达，差分渲染。

按键：`q` 退出 · `space` 暂停/恢复 · `c` 清空重流 · `r` 重绘 · resize 自适应。

## TUI markdown spike-lite（`tui/` + `tui/c-src/md4c/`）

决策门补测（产品方向 6.7「最大未实测依赖」项）：流式 markdown 渲染 + 代码高亮。
**判定：可接受 → Zig TUI 应用层继续。**

实现（`src/markdown.zig` + `src/highlight.zig`，**18/18 单测**）：

- **解析**：vendor md4c（CommonMark SAX 解析器，Qt 同款，2 个 C 文件零依赖），
  `md_parse` SAX 事件桥接为 Block 模型（文本块 / 代码块 / hr；标题层级、
  有序/无序列表嵌套与悬挂缩进、引用块、行内 bold/italic/code/link）。
  未用 vaxis `TextView`——print + 自组 Segment 更直接，`TextView` 留给正式版评估。
- **高亮**：自写词法级 highlighter（zig/c/cpp/python/js/ts/json/bash/rust/go），
  单遍扫描出 关键字/类型/字符串/注释/数字/预处理 span。**未用 tree-sitter**：
  词法级已满足 agent 输出观测（代码块是"看"不是"改"），省掉每语言 100–400KB
  语法与 build 期装配复杂度；正式版若需语法级再升级，接口按 span 留了缝。
- **流式**：每 token 到达全量 re-parse + re-layout（实测 220 token 全文档
  100–714µs，含 CJK wrap 与高亮；30fps 余量两个数量级），逐帧 arena 释放。
- **半成品容错**（agent 流式的本命难点，单测 + tmux 实测）：未闭合 fence
  md4c 照常给出代码块（源码尾部自动补 `\n`，渲染跳过末空行即可）；未闭合
  `**` 强调按字面渲染；token 从任意字节边界断开不崩、不丢字、不泄漏 `**`/```。

demo：md 模式流式渲染 1.8KB 演示文档（标题/列表/引用/hr/行内样式/
zig+python+bash+json 四种代码块/长英文+CJK 混排 wrap），`tab` 切换 md/plain
对照，`k`/`j`/`g`/`G` 滚动，状态栏实时显示 `lines=N parse+layout=Nµs`。

实测过程中发现并修复一个真 bug：**跨线程事件队列的模式切换竞态**——tab
清空缓冲时，事件队列里滞留的旧模式 token 随后被消费，混进新缓冲头部
（症状：H1 前凭空多出 plain 模式的「只」字）。修复：token 事件携带代际号
（gen），模式切换/清空即换代，主循环丢弃旧代 token，流线程见换代自行从零
重流（`main.zig` `TokenEvent`）。六种时序窗口回归验证通过。这个坑对 wukong
Runtime 的事件模型是直接教训：**队列异步化的代价就是消费端必须带代际/序号
校验，"发出去的事件"和"此刻的状态"之间永远隔着一个队列。**

| 验证项 | Linux x86_64 | Windows x64 | macOS arm64 | macOS x64 |
|---|---|---|---|---|
| 构建（`--release=small`） | ✅ | ✅ | ✅ | ✅ |
| 流式/半成品/按键/resize 实测 | ✅ tmux 全项 | — | — | — |
| wine 冒烟 | — | ◐ 启动不挂死（无显示驱动，环境性） | — | — |

## TUI agent 输出补测（diff / 代码行号 / 流式思考，`tui/`）

用户点名的 agent TUI 三类关键输出（2026-08-23）：diff 渲染、代码行号、
流式思考通道。**判定：通过 → agent TUI 输出形态问题基本清零。**
单测 **24/24**（md4c 桥 + 高亮 + diff/gutter/note）。

实现（`highlight.zig` + `markdown.zig` + `main.zig`）：

- **diff 高亮**：按整行分类（meta / hunk / +/- / context 五类，
  `diffLineKind`），语言标 `diff`/`patch`/`udiff` 走独立通道。不用
  tree-sitter：diff 语法是行级的，分类即全部。
- **diff 双列行号**：从 `@@ -old[,n] +new[,m] @@` 头解析两列起点
  （`parseHunkHeader`），context 行两列都进，`+` 只进 new、`-` 只进
  old，meta/hunk 行空槽位；**半截 hunk 头解析不出起点时保持上一计数，
  行号不跳变**（单测锁死）。硬折行续行 gutter 置空白——行号永不重复。
- **普通代码行号**：单列右对齐递增，槽宽按最大行号；窗口过窄
  （`width < gutter+8`）自动去 gutter 保内容。
- **流式思考通道**：独立 `think_buf`（对应 reasoning_content/thinking
  块），TokenKind 区分 think/answer。思考期展开渲染 dim italic
  （`layoutNote`，不走 markdown 语义），头部 `▚ thinking… Ns` 实时计时；
  **回答首 token 到达自动折叠**为一行摘要（`▚ thought 3.1s · 10 行`），
  `t` 键随时展开回看。状态栏 THINKING→STREAMING→DONE 三态。

实测（tmux，全部通过）：思考展开帧（`┆` 行 + THINKING + 计时）→
自动折叠帧（一行摘要 + STREAMING + think 计时定格）→ `t` 展开回看 →
diff 颜色（meta=209 粗体、hunk=81 粗体、del=217/52、add=114/22、
gutter=240 dim，`capture-pane -e` 逐行核对 SGR）→ 双列行号
（` 120 120│` / ` 122    │` / `     122│`）→ 流式半截帧（未闭合
fence 内 gutter 持续推进）→ 按键回归（space/c/tab/t/k/j/g/G/q、
换代竞态复查）→ resize（120x34 / 80x24 / 24x12 极窄）→ 全长度
22s 播放无崩溃、终态 DONE。

过程中发现并修复两个真 bug：

1. **vaxis 帧内存生命周期 UAF（最重要）**：`Window.print` 不拷贝文本，
   cell 里存的是段文本**切片引用**，要到 `vx.render()` 做帧间 diff 时才读。
   markdown spike-lite 起 `renderMarkdown` 内部 arena 在函数返回时 deinit——
   一直悬空，只是此前 render 前后没有其它分配去复用那块内存而侥幸不炸。
   本次在状态栏新加 `allocPrint` 恰好把刚释放的 arena 页改写成状态栏文本，
   症状是屏幕上凭空出现一段状态栏残影（`ender4411 THINKING size=…`）、
   页被归还时直接 SIGSEGV（EXIT=139，debug 构建拿到完整栈回溯定位）。
   修复：帧 arena 上移到 `render()` 顶层，活到 `vx.render()` 之后
   （顺带消掉状态栏每帧 allocPrint 的泄漏）。教训：**第三方库接口拿到
   切片/指针时，第一件事是确认所有权和生命周期，"能跑"≠"没悬空"。**
2. **思考/回答边界跨界 token**：流式按字节切段，跨界 token（含思考
   尾部 + 回答头部字节）按起点归类会把回答字节并进思考缓冲（症状：
   思考块末尾多出 `┆ #`——回答 H1 的第一个字符）。修复：Streamer 在
   think_source 边界处截断 take。

复现环境备注：tmux 服务器若有 attached 客户端，`window-size=latest`
（默认）会把新建 detached 会话（`-x/-y`）的窗口改成客户端尺寸
（本机曾 100x30→179x45），复现时留意这层"计划外 resize"。

## houtou spike（`houtou/`）

零第三方依赖，三模式：

- `selftest`：进程内 mock OpenAI 兼容 SSE 服务端（llama-server 真实形态：
  chunked transfer encoding + 分帧 pacing）→ `std.http.Client` POST
  `/v1/chat/completions` `stream=true` → `takeDelimiter('\n')` 逐行增量消费，
  28 个 token 逐个打印。
- `acp-server`：stdin/stdout JSONL 的 ACP server（initialize / session/new /
  session/prompt → 28 帧 `session/update` 流式 chunk + `stopReason: end_turn`）。
- `mcp-demo`：MCP client（initialize / tools/list 经 HTTP，与 mock MCP server
  通信，id 配对校验）。

`jsonrpc.zig`：最小 JSON-RPC 2.0 核心（Id/Message 解析、请求/通知/响应编码、
Pending id 配对、标准错误码），ACP server 侧与 MCP client 侧共用同一核心，
**9/9 单测通过，零内存泄漏**（std.testing.check_leaks）。

## 验证矩阵

| 验证项 | Linux x86_64 | Windows x64 | macOS arm64 | macOS x64 |
|---|---|---|---|---|
| 构建（`--release=small`） | ✅ | ✅ | ✅ | ✅ |
| 交互/功能实测 | ✅ TUI 全项；houtou 三模式 | ◐ exe 启动不崩；acp-server 全通（wine） | — 无真机 | — 无真机 |
| 网络 IO 实测 | ✅ | ◐ wine 无法验（见发现 4） | — | — |

交叉编译全部从本 Linux host 单点产出（`zig build --release=small -Dtarget=...`）。

## 二进制体积（ReleaseSmall，未二次 strip；Linux 产物自身已 stripped 静态链接）

| 产物 | x86_64-linux | x86_64-windows | aarch64-macos | x86_64-macos |
|---|---|---|---|---|
| tui-spike（含完整 libvaxis） | 478,312 B | 724,480 B | 435,256 B | 395,207 B |
| tui-spike + markdown（md4c+高亮） | 508,032 B | 867,840 B | 523,608 B | 476,818 B |
| tui-spike + diff/行号/思考 | 522,000 B | 882,688 B | 540,920 B | 489,275 B |
| houtou-spike（HTTP+JSON+JSON-RPC） | 600,520 B | 884,736 B | 563,624 B | 554,977 B |

diff/行号/思考增量（vs markdown 版）：Linux +14.0KB · Windows +14.8KB ·
macOS arm64 +17.3KB · macOS x64 +12.5KB——四平台 0.48–0.88MB，NFR-1 方向
继续成立。测量口径备注：Linux 基线与增量均为**native 构建**；显式
`-Dtarget=x86_64-linux`（baseline CPU）同源码产出 576,216 B，与 native 差
54KB——同一二元组下显式三元组 ≠ native 检测，体积对比必须同口径。

对照：grok-build strip 后 150MB+、codex 270MB、bash 1.3MB。两个 spike 全功能
（TUI / 回环 HTTP / SSE 流式 / JSON-RPC 双角色）落在 **0.4–0.9MB**，满足 NFR-1
方向（haomao ≤1MB 硬门槛有充足余量）。

## 关键发现（工程教训，全部实测复现过）

1. **`Reader.takeDelimiterExclusive(d)` 不消费分隔符**——0.16 std 自带测试明确
   断言"连续调用返回空行"。SSE 逐行循环用它 = 无 syscall 的纯用户态自旋
   （100% CPU、gdb 可见 `toss(0)` 循环）。行循环用 `takeDelimiter(d)`（消费
   分隔符，EOF 视作分隔符返回 null）。这是本次 spike 最大的暗坑，排查走过了
   "孤儿进程偷端口 → SO_REUSEPORT 双绑 → 最终定位到 std API 语义"的完整弯路。
2. **`reuse_address: true` 同时设置 SO_REUSEADDR 与 SO_REUSEPORT**——固定端口
   下，残留孤儿进程可与新进程**双绑同一端口**并偷走连接，症状是随机的挂死。
   本地 mock 一律 `port=0`（内核分配）+ `server.socket.address.getPort()` 取回。
3. **`close()` 不保证唤醒并发阻塞在 `accept` 的线程**——Linux 上 close 与阻塞
   accept 是竞态：Debug 构建偶然能退出，ReleaseSmall 必现挂死（进程杀不掉级别
   的"功能全对但不退出"）。正解是 `shutdown(listen_fd, both)`：std 的
   AcceptError 文档点名它是 accept 的并发取消机制；listen socket 未连接会返回
   ENOTCONN → `error.SocketUnconnected`，忽略即可。对 wukong Runtime 的进程/
   socket 生命周期管理是直接教训。
4. **Zig 0.16 的 Windows 网络 IO 走原始 AFD 驱动**（`\Device\Afd\Endpoint` +
   `IOCTL_AFD_START_LISTEN`，libuv/Node.js 同款架构）。wine 没有实现 AFD
   （server 日志铁证：`open_file_object(... L"\Device\Afd\Endpoint")` 失败），
   因此 **wine 无法验证 Zig 0.16 网络程序的 Windows 运行时**——exe 启动正常、
   JSON/stdin/stdout 路径全通过，唯独 socket 一步 `error.Unexpected`。这是
   wine 的模拟缺口而非 Windows 缺陷（AFD 是 libuv 验证过十年的路径），但结论是：
   **Windows 真机验证只能靠真机或 Windows CI runner，wine 顶不了。**
5. 0.16 碎片记录：`exe.linkLibC()` 已移除 → `exe.root_module.link_libc = true`；
   build.zig 设了 `preferred_optimize_mode` 后 `-Doptimize` 不复存在 → 用
   `--release=small`；vaxis 0.6.0 `window.print` 返回 `PrintResult` 结构体而非
   error union（不能 `catch`，须 `_ =` 丢弃）；`Reader.take(n)` 要求**恰好** n
   字节（body 短于 n 且连接不关 → 永久阻塞，mock 读 body 必须按 Content-Length）。
6. **md4c 的半成品容错是免费的，但有两个细节要自己兜**：未闭合 fence 照常
   产出代码块事件，但源码尾部会**自动补一个 `\n`**（渲染端跳过末空行即可，
   单测锁死该行为）；文本事件不带字符串结尾（`MD_ATTRIBUTE{text,size}`），
   切片必须按 size，不能找 `\0`。SAX 回调返回非零即中止解析——OOM 时用它
   做提前退出，比让分配器 panic 干净。
7. **跨线程事件队列的消费端要带代际校验**（详见上文 spike-lite 节）：异步
   post 出去的事件被消费时，世界可能已经换了（模式切换/重置）。token 带
   gen、消费端丢弃旧代、生产端见换代自复位，三件套缺一不可。
8. 0.16 碎片追加（markdown spike）：`std.time.Timer` 与 `std.posix` 的
   `clock_gettime` 包装均已不在——单调时钟自写（Windows 用 kernel32
   `QueryPerformanceCounter` extern，其余链 libc `clock_gettime`）；
   `@memset(buf, '─')` 编不过（U+2500 是 3 字节 UTF-8，u8 装不下），
   水平线按字节模式填充。
9. **vaxis cell 保存切片引用，帧内存必须活过 `vx.render()`**（详见上文
   补测节）：`Window.print` 不拷贝 grapheme，renderMarkdown 内部 arena
   提前 deinit = UAF，平时"能跑"，分配器复用/归还该页时花屏或段错误。
   定位手段留档：stderr 重定向 + `echo EXIT=$?`（139=SIGSEGV），debug
   构建自带符号栈回溯一击命中。

## 复现

```bash
# TUI（Linux 实测）
cd tui && zig build && ./zig-out/bin/tui-spike
zig build test                              # 24/24（md4c 桥 + 高亮 + diff/gutter/note）
# 三平台交叉
for t in x86_64-windows aarch64-macos x86_64-macos; do zig build --release=small -Dtarget=$t; done

# houtou（三模式）
cd houtou && zig build test                 # jsonrpc 9/9
./zig-out/bin/houtou-spike selftest         # SSE 流式 28 token
./zig-out/bin/houtou-spike acp-server       # stdin/stdout JSONL（ACP）
./zig-out/bin/houtou-spike mcp-demo         # MCP client initialize/tools/list
```

诊断工具留档：`houtou/src/sockdiag.zig`（纯 std.Io.net 的 Windows/wine AFD
探针）、`houtou/src/minrepro.zig`、`houtou/src/findscalar_repro.zig`（排查 SSE
挂死时的逐层排除证据），均不进 build graph。

## 后续

原立案的 TUI markdown / 代码高亮 spike-lite **已完成并过门**（2026-08-22 深夜，
见上文「TUI markdown spike-lite」节）：md4c + 自写词法高亮路线成立，
四平台体积增量 30–143KB，流式半成品容错实测通过。随后 agent 输出三类关键
形态（diff / 代码行号 / 流式思考）补测**通过**（2026-08-23，见上文
「TUI agent 输出补测」节），顺带修掉 vaxis 帧内存 UAF 与思考/回答边界
跨界两个真 bug。Plan B（Rust TUI 门面 + Zig 内核 `dasheng` 经 ACP）不触发，
仅作保险存档。剩余遗留与主 spike 相同：Windows / macOS 真机运行时验证
（CI 矩阵列案）。
