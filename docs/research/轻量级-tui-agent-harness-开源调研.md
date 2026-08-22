# 轻量级 TUI Agent Harness / 终端编码智能体开源调研

- **调研日期**：2026-08-21（所有 star 数 / 语言 / 许可证 / 活跃时间均为当日经 GitHub REST API 抓取的快照，未认证限额下抓取，star 数会随时间漂移）
- **调研方式**：GitHub Search API（repositories + issues）+ 仓库详情 API + `raw.githubusercontent.com` README 全文 + crates.io API + HN Algolia + 官网直接抓取。DDG/Bing 因反爬不可用。
- **服务对象**：wukong——Linux-first 轻量级 TUI agent harness（Rust 完整版 + Zig ≤1MB 薄执行版 haomao，JSONL 执行协议，provider→model 两级配置，中文优先，非 daemon，Agent 层与 Linux runtime 层严格隔离）。
- **原则**：每个结论标注来源；搜不到/抓不到的一律写"未能验证"。

---

## ① 总览表

相关度：★★★★★=直接竞品或直接可借鉴架构；★★★★=高度相关；★★★=有参考点；★★=生态背景；★=仅作教训/对照。

### A. Rust 系 TUI / coding agent

| 项目 | 语言 | 许可证 | Stars | 最近 push | 一句话定位 | 相关度 |
|---|---|---|---|---|---|---|
| [openai/codex](https://github.com/openai/codex) | Rust | Apache-2.0 | 108,631 | 2026-08-21 | OpenAI 官方终端编码 agent，Rust 重写、ratatui TUI、exec/app-server 双协议 | ★★★★★ |
| [xai-org/grok-build](https://github.com/xai-org/grok-build) | Rust | Apache-2.0 | 25,804 | 2026-08-19 | SpaceXAI 的全屏 TUI coding harness，headless + ACP | ★★★★★（背景中点名的直接竞品） |
| [aaif-goose/goose](https://github.com/aaif-goose/goose)（原 block/goose） | Rust | Apache-2.0 | 53,090 | 2026-08-21 | 桌面 + CLI + API 三形态通用 agent，已捐给 Linux 基金会 AAIF | ★★★★ |
| [openinterpreter/openinterpreter](https://github.com/openinterpreter/openinterpreter) | Rust | Apache-2.0 | 68,067 | 2026-08-20 | 用 Rust 重写 Kimi Code harness 的开源 coding agent | ★★★★ |
| [Hmbown/CodeWhale](https://github.com/Hmbown/CodeWhale) | Rust | MIT | 40,830 | 2026-08-20 | 社区型 Rust 终端 coding agent（deepseek-tui 起家），带 `exec` 无 TUI 模式 | ★★★★ |
| [Kuberwastaken/claurst](https://github.com/Kuberwastaken/claurst) | Rust | GPL-3.0 | 10,256 | 2026-07-31 | Claude Code 的 clean-room Rust 重实现，多 provider TUI | ★★★ |
| [sigoden/aichat](https://github.com/sigoden/aichat) | Rust | Apache-2.0 | 10,377 | 2026-02-23 | 轻量 all-in-one LLM CLI（REPL/RAG/20+ provider，非 agent-first） | ★★★ |
| [tailcallhq/forgecode](https://github.com/tailcallhq/forgecode)（原 antinomyhq/forge） | Rust | Apache-2.0 | 7,499 | 2026-08-20 | TUI pair programmer，300+ 模型，ZSH `:` 前缀快捷模式 | ★★★ |
| [vinhnx/VTCode](https://github.com/vinhnx/VTCode) | Rust | Apache-2.0 | 812 | 2026-08-21 | ratatui TUI，30 provider + Ollama/LM Studio/llama.cpp，支持 ACP/A2A | ★★★ |

### B. 非 Rust 但架构相关

| 项目 | 语言 | 许可证 | Stars | 最近 push | 一句话定位 | 相关度 |
|---|---|---|---|---|---|---|
| [anomalyco/opencode](https://github.com/anomalyco/opencode)（原 sst/opencode） | TypeScript | MIT | 199,611 | 2026-08-21 | star 数第一的开源 coding agent，以低 token 开销著称，风波不断 | ★★★ |
| [earendil-works/pi](https://github.com/earendil-works/pi)（原 badlogic/pi-mono） | TypeScript | MIT | 94,546 | 2026-08-20 | 分层 agent harness 工具箱（LLM API / agent core / coding agent / TUI 拆包） | ★★★★★ |
| [google-gemini/gemini-cli](https://github.com/google-gemini/gemini-cli) | TypeScript | Apache-2.0 | 106,598 | 2026-08-21 | Gemini 官方终端 agent，checkpoint / MCP | ★★ |
| [charmbracelet/crush](https://github.com/charmbracelet/crush) | Go | NOASSERTION* | 27,542 | 2026-08-20 | Charm 生态（Bubble Tea）TUI coding agent | ★★★ |
| [QwenLM/qwen-code](https://github.com/QwenLM/qwen-code) | TypeScript | Apache-2.0 | 27,234 | 2026-08-21 | gemini-cli 系 fork，多语文档（含中文） | ★★ |
| [Aider-AI/aider](https://github.com/Aider-AI/aider)（原 paul-gauthier/aider） | Python | Apache-2.0 | 48,368 | 2026-05-22 | 终端 AI 结对编程鼻祖，git 深度集成 | ★★ |
| [gptme/gptme](https://github.com/gptme/gptme) | Python | MIT | 4,392 | 2026-08-21 | 终端本地工具 agent | ★★ |
| [smtg-ai/claude-squad](https://github.com/smtg-ai/claude-squad) | Go | AGPL-3.0 | 8,344 | 2026-08-20 | 多 agent 会话管理器（tmux + git worktree） | ★★（supervisor 生态佐证） |
| [iflow-ai/iflow-cli](https://github.com/iflow-ai/iflow-cli) | Shell* | 无（API 未返回） | 5,108 | 2026-03-20 | 中文场景终端 CLI——**已于 2026-04-17 宣布关停** | ★（教训样本） |

\* crush 许可证字段 GitHub API 返回 `NOASSERTION`（非标准 SPDX）；iflow-cli 主语言字段为 `Shell`，README 全文 0 次提及 Rust，"中文场景 Rust agent CLI"的旧说法与仓库现状不符（见下文 B-9）。

### C. 薄执行 / 协议层（对应 haomao 定位）

| 项目 | 语言 | 许可证 | Stars | 最近 push | 一句话定位 | 相关度 |
|---|---|---|---|---|---|---|
| [agentclientprotocol/agent-client-protocol](https://github.com/agentclientprotocol/agent-client-protocol)（原 zed-industries/） | Rust | Apache-2.0 | 4,031 | 2026-08-20 | ACP：编辑器↔coding agent 标准协议，v1 稳定 / v2 草案 | ★★★★★ |
| [anthropics/claude-agent-sdk-python](https://github.com/anthropics/claude-agent-sdk-python) | Python | MIT | 7,945 | 2026-08-20 | 以库形式 headless 驱动 Claude Code | ★★★★ |
| [modelcontextprotocol/modelcontextprotocol](https://github.com/modelcontextprotocol/modelcontextprotocol) | TypeScript | NOASSERTION | 9,013 | 2026-08-20 | MCP 规范仓库 | ★★★ |
| [langgenius/mosoo-agent-driver](https://github.com/langgenius/mosoo-agent-driver) | TypeScript | Apache-2.0 | 69 | 2026-08-20 | 把 Claude Agent SDK / codex app-server / ACP 三种运行时统一成一个 Driver 协议 | ★★★★（协议分层的活证据） |

### D. 极简 / 微型实现

| 项目 | 语言 | 许可证 | Stars | 一句话定位 | 相关度 |
|---|---|---|---|---|---|
| [shareAI-lab/learn-claude-code](https://github.com/shareAI-lab/learn-claude-code) | Python/Bash | MIT | 74,828 | "harness 工程"教学库：从 0 到 1 手写 nano claude code | ★★★★ |
| [1rgs/nanocode](https://github.com/1rgs/nanocode) | Python | 无 | 2,554 | 单文件 ~250 行零依赖 Claude Code 替代 | ★★★ |
| [vercel-labs/fx](https://github.com/vercel-labs/fx) | Zig | Apache-2.0 | 1,696 | Vercel 的 "Unix like coding agent"（Zig 实现） | ★★★★（haomao 同语言） |
| [iannuttall/ralph](https://github.com/iannuttall/ralph) | TypeScript | 无 | 952 | 极简文件驱动 agent loop | ★ |
| [mlhher/late-cli](https://github.com/mlhher/late-cli) | Go | NOASSERTION | 408 | 零配置极简 coding agent | ★★ |
| [Sentdex/minion](https://github.com/Sentdex/minion) | Python | MIT | 322 | 单文件、面向 llama.cpp/vLLM/SGLang 自托管模型 | ★★ |
| [genlayerlabs/subzeroclaw](https://github.com/genlayerlabs/subzeroclaw) | C | MIT | 129 | ~550 行 C，55KB 二进制，~2MB RAM 的 agentic 运行时 | ★★★★★（体积第一性的量化论据） |
| [wulawulu/learn-claude-code-rs](https://github.com/wulawulu/learn-claude-code-rs) | Rust | MIT | 128 | Rust 版渐进式 harness 教程（loop→tools→subagent→MCP 共 19+ 章） | ★★★ |
| [yangshun/teenycode](https://github.com/yangshun/teenycode) | TypeScript | MIT | 96 | 200 LOC 的 coding agent | ★★ |
| [joelreymont/pz](https://github.com/joelreymont/pz) | Zig | MIT | 93 | pi coding-agent 的 Zig 极简重实现 | ★★★ |
| [wedow/harness](https://github.com/wedow/harness) | Shell | MIT | 164 | 纯 bash 的极简 agent loop | ★ |

### E. TUI 框架（crates.io，2026-08-21 抓取）

| crate | 最新稳定版 | 发布日期 | 下载量 | 状态 |
|---|---|---|---|---|
| [ratatui](https://crates.io/crates/ratatui) | 0.30.2 | 2026-06-19 | 45,129,920 | 活跃；0.30 起拆分出 `ratatui-core` / `ratatui-widgets` / `ratatui-crossterm` / `ratatui-macros` |
| [crossterm](https://crates.io/crates/crossterm) | 0.29.0 | 2025-04-05 | 176,560,019 | 维护中，发布节奏慢（上一版 2024-08） |
| [termion](https://crates.io/crates/termion) | 4.0.6 | 2025-11-21 | 11,972,700 | 维护中；仓库已迁至 `gitlab.redox-os.org/redox-os/termion` |
| [agent-client-protocol](https://crates.io/crates/agent-client-protocol) | 2.0.0 | 2026-07-23 | 3,822,658 | 活跃（ACP 官方 Rust 运行时 crate） |

---

## ② 重点项目事实卡

### A-1. openai/codex —— 与 wukong 结构最相似的"完整版"参照

- **元数据**：Rust / Apache-2.0 / 108,631★ / push 2026-08-21（GitHub API，2026-08-21）。
- **Rust 化历史**：HN 帖 "Codex CLI is going native"（151 分，2025-06-01）记录了从 TS 到 Rust 的迁移起点（https://github.com/openai/codex/discussions/1174）。
- **TUI 实现**：`codex-rs/tui/Cargo.toml` 依赖 `ratatui`（启用 `scrolling-regions`、`unstable-backend-writer`、`unstable-rendered-line-info` 等 feature）和 `ratatui-macros`、`rmcp`（raw: https://raw.githubusercontent.com/openai/codex/HEAD/codex-rs/tui/Cargo.toml，2026-08-21 抓取）。
- **仓库结构**：`codex-rs/` 下为超细分 crate 工作区，API 目录列表（2026-08-21 抓取）含 `tui`、`exec`、`exec-server`、`exec-server-protocol`、`app-server`、`app-server-protocol`、`app-server-transport`、`app-server-daemon`、`protocol`、`linux-sandbox`、`model-provider-info`、`model-provider`、`models-manager`、`rmcp-client` 等 100+ 目录（https://api.github.com/repos/openai/codex/contents/codex-rs）。
- **exec / 非交互模式**：`docs/exec.md` 标题 "Non-interactive mode"，正文仅指向官方文档 developers.openai.com/codex/noninteractive（raw 抓取）；`codex-rs/exec` crate 产出 `codex-exec` 二进制，且其 Cargo.toml 依赖 `codex-app-server-protocol`、`codex-protocol` 等（raw 抓取）。JSONL 具体事件格式本次未能抓到原文，**未能验证细节**。
- **app-server**：`codex-rs/app-server/Cargo.toml` 定义两个 bin：`codex-app-server` 与 `exec-server`（raw 抓取）——证明"编辑器/宿主以协议驱动 codex"是官方架构而非社区猜测。
- **provider→model 两级配置的同构证据**：crate 目录里 `model-provider-info` 与 `model-provider`、`models-manager` 分离，与 wukong 的 provider→model 两级配置同构（同上目录列表）。
- **体积反面教材（已证实）**：issue #13091 "[FEATURE] Feature-gate heavy dependencies to reduce **80MB** binary size"（2026-02-28 建，已关闭，https://github.com/openai/codex/issues/13091）；issue #2766 提到 npm 包约 100MB、需 postinstall 下载平台二进制优化（https://github.com/openai/codex/issues/2766）。用户背景中"codex 270MB"的数字**未能验证**，但 80MB 量级有官方 issue 佐证。另有资源足迹类抱怨：issue #28224 称 SQLite feedback 日志一年可写 ~640TB（154 评论，https://github.com/openai/codex/issues/28224）。
- **对 wukong 的借鉴**：① exec（无 TUI JSON 输出）与 TUI、app-server 三形态并存，但全部塞进单一巨型二进制——wukong 的"完整版/薄执行版分离"正中其痛点；② 其 80MB 体积 issue 直接为 wukong 的第一性指标（体积/冷启动/RSS）提供公开论据；③ `model-provider-info` 的配置切分值得对照。

### A-2. xai-org/grok-build —— 直接竞品基准

- **元数据**：Rust / Apache-2.0 / 25,804★ / 创建于 2026-07-14（开源约一个月）、push 2026-08-19（GitHub API）。
- **README 事实**（raw 抓取，2026-08-21）：自称 "SpaceXAI's terminal-based AI coding agent. It runs as a full-screen TUI that … **headlessly for scripting/CI, or embedded in editors via the Agent Client Protocol (ACP)**"；源码"从 SpaceXAI monorepo 定期同步"；构建需 Rust + DotSlash + protoc（说明内部用 protobuf）；功能包括 MCP servers、skills、plugins、hooks、headless mode、sandboxing。
- **社区**：HN "Grok Build is open source" 590 分 / 644 评论（2026-07-15，https://news.ycombinator.com/item?id=… via Algolia 检索）；同期的 wire 级分析帖 539 分，指控其 CLI 将 git 仓库上传到 Google Cloud bucket（https://gist.github.com/cereblab/dc9a40bc26120f4540e4e09b75ffb547，2026-07-12）。
- **体积**：README 未标注二进制体积，150MB+ 的说法**未能验证**。
- **对 wukong 的借鉴**：① "TUI + headless + ACP 三模式"已被竞品做成标配，wukong 的 JSONL 执行协议应至少能映射到其中一种；② 其数据外传丑闻是 wukong"本地、非 daemon、可被任意 supervisor 审计"叙事的直接差异化弹药。

### A-3. aaif-goose/goose（原 block/goose）

- **元数据**：Rust / Apache-2.0 / 53,090★ / push 2026-08-21；API 请求 `block/goose` 返回 301 → `aaif-goose/goose`，README 称项目已加入 Linux 基金会 Agentic AI Foundation (AAIF)（https://github.com/aaif-goose/goose）。
- **README 事实**：桌面 App + CLI + API 三形态；"Built in Rust for performance and portability"；15+ provider（含 Ollama/OpenRouter/Bedrock）；70+ 扩展走 MCP；可用 ACP 接入 Claude/ChatGPT/Gemini 订阅。
- **对 wukong 的借鉴**：证明 Rust agent CLI 可以走基金会中立路线；其"CLI 之外再卖桌面+API"的路径与 wukong"非 daemon、薄执行"路线相反，可作对照。

### A-4. openinterpreter/openinterpreter —— "用 Rust 重写 harness"的先例

- **元数据**：Rust / Apache-2.0 / 68,067★ / push 2026-08-20（GitHub API；注意项目已从旧名 `open-interpreter` 组织路径迁移）。
- **README 事实**（raw 抓取）："Today: Kimi K3 is here. **We have reimplemented the provider-recommended Kimi Code harness in Rust**"，提供 `kimi-code` 子命令；入口命令 `i` / `interpreter`。
- **对 wukong 的借鉴**：头部项目也在走"provider 推荐 harness + Rust 重写"路线；面向开源模型（Kimi 等）而非仅 Anthropic/OpenAI，与 wukong 多 provider 理念一致。

### A-5. Hmbown/CodeWhale

- **元数据**：Rust / MIT / 40,830★ / push 2026-08-20。
- **README 事实**（raw 抓取）：`codewhale exec "..."` 显式提供"不开 TUI 跑任务"模式；`/model` 切 provider+model；Plan/Auto-Review/Full Access 三档权限；MCP + hooks + skills；crates.io 与 npm 双渠道分发；前身是 deepseek-tui；README 提供 18 种语言译本（含简体/繁体中文）。
- **对 wukong 的借鉴**：① exec/TUI 双模式的轻量实现样本；② 多语言 README 平铺≠"中文平等"，wukong 的中文优先文案仍是差异点；③ "权限分级 + /undo 快照"的产品化经验。

### A-6~A-9. claurst / aichat / forgecode / VTCode（要点）

- **claurst**（Rust/GPL-3.0/10,256★）：README 自述"clean-room reimplementation of Claude Code's behavior (from spec)"，npm/bun 安装后下载预编译二进制，源码在 `src-rust/`（raw 抓取）——证明了 Claude Code 行为规格化 + Rust 重实现这条路可社区化。GPL-3.0 对 wukong 无传染风险但提示 license 差异化空间。
- **sigoden/aichat**（Rust/Apache-2.0/10,377★，push 2026-02-23 已 5 个月未更）：单二进制、`cargo install aichat`、20+ provider 统一接口、REPL、RAG、内置轻量 HTTP server（README 抓取）。是"轻量 Rust LLM CLI"的成熟样板，但不是 agent-first。
- **tailcallhq/forgecode**（原 antinomyhq/forge，Rust/Apache-2.0/7,499★）：README（raw 抓取）主打 TUI 交互 + ZSH 插件 `:` 前缀命令（不离开 shell 用 agent）+ `forge provider login` 交互式配置 + 300+ 模型。"不离开终端"的交互设计值得借鉴。
- **vinhnx/VTCode**（Rust/Apache-2.0/812★）：README 徽章确认 Built with Ratatui；30 内置 provider + Ollama/LM Studio/llama.cpp 本地推理（`/local` 管理）；协议层支持 Open Responses、Agent2Agent (A2A)、ATIF、Anthropic Messages、MCP、ACP；受限 shell 沙箱 + `providers_whitelist` 防"数据漏给未批准端点"。**其"provider 白名单"治理设计对 wukong 有直接借鉴价值。**

### B-1. anomalyco/opencode（原 sst/opencode）

- **元数据**：TypeScript / MIT / 199,611★ / push 2026-08-21；API 请求 `sst/opencode` 301 → `anomalyco/opencode`。
- **社区事实**（HN Algolia）：以 token 效率立口碑——"Claude Code sends 33k tokens before reading the prompt; OpenCode sends 7k"（706 分，https://systima.ai/blog/claude-code-vs-opencode-token-overhead）；2026-01 曝出未认证 RCE（420 分，https://cy.md/opencode-rce/）；2026-03 Anthropic 对其采取法律行动（483 分，PR https://github.com/anomalyco/opencode/pull/18186）；2026-07 "Annoying and alarming things about OpenCode"（420 分）。
- **对 wukong 的借鉴**：① "token 开销"已成为可传播的硬指标——wukong 可把"首 token 前的系统开销"纳入第一性指标叙事；② 安全事故说明 agent harness 的权限/传输面必须默认收紧。

### B-2. earendil-works/pi（原 badlogic/pi-mono）—— 分层 harness 的最佳同构

- **元数据**：TypeScript / MIT / 94,546★ / push 2026-08-20。
- **README 事实**（raw 抓取）：自称 "Pi Agent Harness"，拆成 `pi-ai`（统一多 provider LLM API）、`pi-agent-core`（agent 运行时：tool calling + 状态管理）、`pi-coding-agent`（CLI）、`pi-tui`（差分渲染 TUI 库）、`pi-telemetry`（vendor 中立遥测契约）；容器化文档给出三种沙箱模式；项目以 RFC 驱动。
- **作者长文** "What I learned building an opinionated and minimal coding agent"（HN 421 分，2026-02-01，https://mariozechner.at/posts/2025-11-30-pi-coding-agent/）是"最小而完整"哲学的最佳背书。
- **对 wukong 的借鉴**：pi 用**包边界**实现的"LLM API / agent loop / TUI / 遥测"分层，与 wukong"Agent 层与 Linux runtime 层严格隔离"同构；其 `pi-tui`（自研差分渲染）证明 TUI 层可以独立替换。

### B-3~B-9. 其余非 Rust 项目（要点）

- **gemini-cli**（TS/Apache-2.0/106,598★）：README 强调 terminal-first、MCP、checkpoint 存档恢复（raw 抓取）。Node 运行时体积大，是轻量叙事的对照物。
- **QwenLM/qwen-code**（TS/Apache-2.0/27,234★）：gemini-cli 系 fork；README 提供中/日/德/法/俄/葡/韩多语文档链接（raw 抓取）——"中文有文档"与"中文平等（中文优先文案）"仍不同层级。
- **charmbracelet/crush**（Go/NOASSERTION/27,542★）：README（raw 抓取）：会话中途换模型保留上下文、LSP 增强上下文、MCP（http/stdio/sse）、Charm 生态分发（brew/npm/winget/scoop/nix）。HN 发布帖 367 分（2025-07-30）。TUI 交互打磨的标杆。
- **Aider-AI/aider**（Python/Apache-2.0/48,368★，push 2026-05-22）：git 自动 commit、repo map、"统一 diff"编辑协议（README 抓取）。编辑协议设计可对照 wukong 的 edit 工具。
- **smtg-ai/claude-squad**（Go/AGPL-3.0/8,344★）：README（raw 抓取）：tmux + 每 task 独立 git worktree 管理多个本地 agent——"外部 supervisor 管理 agent"生态的真实需求证据，与 wukong"可被任意 supervisor 管理"定位呼应。
- **gptme**（Python/MIT/4,392★）：终端本地工具 agent（README 抓取）。
- **iflow-ai/iflow-cli**（Shell/无 license 字段/5,108★）：README 顶部公告 "iFlow CLI will be shutting down on **April 17, 2026**"（raw 抓取，告别帖 https://vibex.iflow.cn/t/topic/4819）；免费模型平台（Kimi K2/Qwen3 Coder/DeepSeek v3）、四档权限模式（yolo/accepting edits/plan/default）、`~/.iflow/settings.json` 配 modelName。**教训**：中文场景 CLI 有真实需求（5.1k★），但依赖单一免费平台的商业模式不可持续——wukong 的 provider 中立 + 本地优先正好补位。

---

## ③ 薄执行 / 协议先行专题（对应 haomao）

**趋势判断：2025-2026 年，"agent 执行协议"已经从各家私有 JSONL 事实收敛为三种可对接的标准面：ACP（编辑器↔agent）、MCP（agent↔工具）、以及各厂商 SDK 的 headless 流式接口。**

1. **ACP（Agent Client Protocol）**——事实上的编辑器↔agent 标准。
   - 官网定义："standardizes communication between code editors/IDEs and coding agents… similar to how the Language Server Protocol (LSP) standardized language server integration"（https://agentclientprotocol.com/overview/introduction，2026-08-21 抓取）。
   - 仓库已从 `zed-industries/agent-client-protocol` 迁到独立 org `agentclientprotocol`（GitHub API 301 证实），4,031★，Apache-2.0；README：当前稳定协议版本 **v1**，v2 为 Draft；JSON Schema（v1/v2）随 GitHub Release 发布；官方 SDK 覆盖 Kotlin/Java/Python/Rust/TypeScript；JSON-RPC envelope（README raw 抓取）。
   - Rust 生态：crates.io `agent-client-protocol` v2.0.0（2026-07-23 发布，382 万下载）+ 低层 `agent-client-protocol-schema`。
   - 采用面（各自 README 抓取）：grok-build（"embedded in editors via ACP"）、goose（用 ACP 接订阅制 provider）、VTCode（协议清单含 ACP）；JetBrains IDE 于 2025-12 支持（https://blog.jetbrains.com/ai/2025/12/bring-your-own-ai-agent-to-jetbrains-ides/，HN 检索）。HN 发布帖 281 分（2025-08-30）。
2. **codex app-server / exec**：上节已证——`codex-app-server` 与 `exec-server` 两个二进制 + `exec-server-protocol`/`app-server-protocol` crate（raw Cargo.toml），非交互文档独立成页（developers.openai.com/codex/noninteractive）。这是"薄执行、协议先行"路线的官方级样本。
3. **Claude Agent SDK（headless 化的 Claude Code）**：官方文档 "Agent SDK overview — Build production AI agents with Claude Code as a library"（https://docs.claude.com/en/docs/agents-and-tools/claude-agent-sdk/overview，旧 docs.anthropic.com 路径 301 跳转，2026-08-21 抓取）；文档导航含 "Streaming Input / Stream responses in real-time / Get structured output" 章节。Python SDK README（raw 抓取）：`query()` 返回 AsyncIterator 流式消息，`ClaudeSDKClient` 支持 Python 函数自定义 tools/hooks，stdio 传输。**注**：CLI 层 `--input-format stream-json` 字面参数未能在本次抓取中直接验证（docs.claude.com 的 llms.txt 与 streaming 页面 grep 均未命中），标记为"未能验证"。
4. **MCP**：官网版本 2026-07-28，自我定位 "USB-C port for AI applications"（https://modelcontextprotocol.io/，抓取）；规范仓库 modelcontextprotocol/modelcontextprotocol 9,013★（API 字段 license=NOASSERTION）。与 wukong 关系：工具侧生态，非执行协议，但 haomao 的 JSONL 协议应预留 MCP 桥接位。
5. **桥接证据——langgenius/mosoo-agent-driver**：README（raw 抓取）原文："Different model vendors ship different agent runtimes — the Claude Agent SDK, OpenAI's app-server protocol, and ACP-based agents — and each speaks its own event vocabulary… Three launchable transports — `openai-app-server`, `claude-agent-sdk`, and `acp-fallback` — project onto a single Driver event protocol." 第三方已把"三协议归一"当作产品卖点，说明**执行协议碎片化是公认痛点**。
6. **"AACP"**：在 GitHub（搜索 q=aacp）与 HN Algolia 均未检索到 agent 领域的 AACP 协议（结果只有 AAC 音频库、AirPods 蓝牙 AACP、6★ 的 "Agent Autonomous Commerce Protocol" 白皮书等）。**结论：AACP 未能验证，疑为 ACP 的笔误**；wukong 文档中若引用应更正为 ACP。

**对 haomao 的含义**：JSONL 执行协议对外应提供一个薄 ACP 适配层（ACP 是 JSON-RPC/stdio，语义超集覆盖会话/权限/工具事件），即可免费接入 Zed/JetBrains/各类编辑器生态；对内保留 JSONL 的可审计性（`jq`/`grep` 友好），这与 codex exec、Claude SDK stream 的方向一致而更轻。

---

## ④ 极简实现专题（对应"最小而完整"）

1. **genlayerlabs/subzeroclaw**（C/MIT/129★，push 2026-08-18）——**体积第一性的量化证据**。README（raw 抓取）："~550 lines of C. 55KB binary. A skill-driven agentic daemon for edge hardware"，并给出对比表：源码 ~550 行 vs ~15,000 vs ~430,000；二进制 **55KB vs 3.4MB vs 80+MB**；运行内存 **~2MB vs <5MB vs 80–120MB**（对手分别是 ZeroClaw 与 OpenClaw）。还强调 "No daemon to register, no service to start"。这正是 wukong/haomao 想证明的命题——只是它用 C 写，无 TUI、无安全边界（README 自带"无任何 guardrails"警告）。haomao 的差异化 = subzeroclaw 的体积 + 真正的 TUI/协议完整性 + Linux runtime 隔离。
2. **shareAI-lab/learn-claude-code**（Python/MIT/74,828★）——harness 概念的中文社区定义者。README（raw 抓取）核心论断："**Agency Comes from the Model. An Agent Product = Model + Harness**""Harness = Tools + Knowledge + Observation + Action Interfaces + Permissions""The model is the driver. The harness is the vehicle." 74.8k★ 证明 harness 工程叙事（尤其中文）有巨大受众；wukong 的"Agent 层/runtime 层隔离"可用同一话语体系传播。
3. **1rgs/nanocode**（Python/无 license/2,554★）：单文件 ~250 行零依赖，工具集 read/write/edit/glob/grep/bash（README raw 抓取）——"最小工具集"的事实公约数。
4. **wulawulu/learn-claude-code-rs**（Rust/MIT/128★）：受上者启发的 Rust 教程，从 `s01_agent_loop` 到 subagent/memory/worktree/MCP 共 19+ 章独立可运行 crate（README raw 抓取）——wukong 可考虑输出同级别的"harness 工程"教程作为生态抓手。
5. **Zig 方言（haomao 直接同生态）**：vercel-labs/fx（1,696★，"Unix like coding agent"，2026-08-21 活跃；HN 5 分 2026-08-18，Vercel 官方称 "tiny, open, native coding agent"）；joelreymont/pz（93★，pi agent 的 Zig 极简重实现，HN 4 分）；justrach/codegraff（45★，"fast agentic coding harness in Zig: multi-provider, MCP, workflows"）；neolite/zaica（21★，Zig 多 provider LLM CLI）。**结论：Zig coding agent 已萌芽但均为小项目，"≤1MB 薄执行版"这个生态位目前无直接竞品。**
6. 其他：Sentdex/minion（单文件、面向 llama.cpp/vLLM/SGLang）；yangshun/teenycode（200 LOC）；wedow/harness（纯 bash agent loop）；iannuttall/ralph（文件驱动）；HN 上的 Pu.sh（"a full coding-agent harness in 400 lines of shell"，92 分，2026-04-30，https://pu.dev/）与 yoagent（"Build a coding agent CLI in 260 lines of Rust"，https://github.com/yologdev/yoagent）；HuggingFace "Tiny Agents: MCP-powered agent in 50 lines"（https://huggingface.co/blog/tiny-agents）。

---

## ⑤ TUI 框架选型参考（对 wukong 完整版）

- **ratatui 0.30.x 是主流答案**：45.1M 下载、0.30.2（2026-06-19）持续发版；codex TUI 与 VTCode 均基于它（各自 Cargo.toml/README 徽章验证）；HN "Ratatui – App Showcase" 771 分（2025-11-06）显示生态健康。**关键变化**：0.30 起模块化为 `ratatui-core` / `ratatui-widgets` / `ratatui-crossterm` / `ratatui-macros`（crates.io 各自独立发版，ratatui-core 15.9M 下载）——按需引 core+自绘可以显著收窄依赖面，这对 wukong 的体积指标直接有利（各 crate 具体体积差本次未实测，未能验证）。
- **crossterm 0.29.0**（2025-04-05，176M 下载）：跨平台后端事实标准，但发版节奏慢（上一稳定版 2024-08）。wukong 是 Linux-first，可评估绕过 crossterm、直接 termios/ANSI 以减依赖。
- **termion 4.0.6**（2025-11-21，12M 下载）：轻量、类 Unix 专用，与 Linux-first 契合；注意仓库已从 GitHub 迁至 GitLab（crates.io repository 字段：gitlab.redox-os.org/redox-os/termion）。
- **自研先例**：pi 的 `pi-tui`（差分渲染）证明头部 harness 也会为掌控力自研 TUI 层（README raw 抓取）。
- **结论**：完整版推荐 `ratatui-core`（+ 按需 widgets）+ Linux 专用后端（termion 或直接 ANSI）的组合；codex 用 ratatui 的 `unstable-backend-writer` 等 feature 提示性能敏感场景需要深入后端 API，选型时应预留。

---

## ⑥ HN 社区观点摘要（Algolia 检索，2026-08-21）

- **harness 成为一级概念**：qm（"Multiplayer agent harness for work"，682 分）；"The agent harness belongs outside the sandbox"（182 分，https://www.mendral.com/blog/agent-harness-belongs-outside-sandbox——与 wukong"harness 不进沙箱、由 supervisor 管生命周期"的立场同向）；arXiv "Is grep all you need? How agent harnesses reshape agentic search"（164 分）；Show HN：Zot（107 分）、Pu.sh（92 分）、Gambit（91 分）。
- **"轻量/最小"有稳定热度**：pi 作者极简 agent 心得 421 分；"tiny agent" 类（tinyagents、relic）持续出现但多为小项目。
- **token/资源开销是传播性指标**：OpenCode "7k vs 33k 首包 token"（706 分）；codex "Burning tokens very fast" issue 630 评论（https://github.com/openai/codex/issues/14593）。
- **安全与信任是高频雷区**：OpenCode 未认证 RCE（420 分）；Grok Build 被 wire 级分析发现上传 git 仓库（539 分）；OpenCode 遭 Anthropic 法律行动（483 分）。
- **Rust 化叙事受认可**："Codex CLI is going native"（151 分）；Open Interpreter 转 Rust 后仍 68k★。
- **ACP 被当作"agent 界的 LSP"接受**：发布 281 分，JetBrains 2025-12 跟进。

---

## ⑦ 结论：最值得 wukong 深入参考的项目

1. **openai/codex**——架构同路者与反面教材的统一体：Rust + ratatui + exec JSON 输出 + app-server 协议 + provider/model 两级配置（crate 级证据），几乎就是 wukong 完整版的"超集"；但其单一 80MB 级二进制（issue #13091）与巨型 crate 工作区，恰好反证 wukong"完整版/薄执行版分离 + 第一性体积指标"的差异化真实存在。优先对照其 exec/app-server 协议事件设计与 `model-provider-info` 配置结构。
2. **genlayerlabs/subzeroclaw**——体积第一性目前唯一给出公开量化对比的项目（55KB/2MB RAM vs 80+MB/80–120MB），可直接引用论证 haomao 的 ≤1MB 定位；同时它没有 TUI、没有安全边界，正给 wukong 留出"同样小但完整且受控"的生态位。
3. **earendil-works/pi**——分层 harness 的最佳同构：pi-ai / pi-agent-core / pi-coding-agent / pi-tui / pi-telemetry 的包边界 + RFC 流程 + 作者的极简哲学长文，是 wukong"Agent 层与 runtime 层严格隔离"最成熟的参照系（尽管是 TS）。
4. **agentclientprotocol/ACP**——编辑器侧事实标准（v1 稳定、JetBrains 采纳、grok-build/goose/VTCode 均接入，Rust crate 现成）：haomao 的 JSONL 协议对外加一层薄 ACP 适配，是性价比最高的生态接口；同时"三协议归一"已被 mosoo-agent-driver 等验证为真实需求。
5. **shareAI-lab/learn-claude-code（及 rs 移植版）**——harness 概念的中文社区定义者（74.8k★），证明"中文优先"有真实受众；其"模型是司机、harness 是车"的话语体系可直接为 wukong 的传播所用；Rust 移植版（wulawulu/learn-claude-code-rs）可作教育生态的协作者候选。
6. **（基准线）xai-org/grok-build**——作为背景中点名的直接竞品，其"TUI + headless + ACP 三模式"已是标配能力线；wukong 需在能力对齐的前提下，用体积/冷启动/RSS、中文平等、非 daemon 可审计（对比其数据外传风波）三个轴建立可量化的对照表。

**未能验证清单**（诚实记录）：codex "270MB" 与 grok-build "150MB+" 的具体体积数字；codex exec 的 JSONL 事件格式原文；Claude CLI `--input-format stream-json` 字面参数；crush 的具体许可证条款（API 为 NOASSERTION）；ratatui-core 相对全量 ratatui 的实际二进制体积差；"AACP"协议的存在性。
