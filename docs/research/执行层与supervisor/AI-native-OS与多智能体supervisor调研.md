# 调研报告：AI 原生 OS / 智能体操作系统 / 多智能体 supervisor（截至 2026 年 8 月）

**方法说明：** 验证主要基于直接抓取 GitHub 页面（star 数、commit 数、"最近更新"日期）以及 GitHub 仓库搜索结果。**无法**验证的项目均显式标注 **【未验证】**。

---

## (1) 自称 "Agent OS" / "AI OS" / 内核集成智能体的项目

| 项目 | GitHub | Stars | 2026 年维护状态 | 核心理念（一句话） | 与"智能体即进程"的关系 |
|---|---|---|---|---|---|
| **AIOS**（Rutgers/AGI Research） | github.com/agiresearch/AIOS | 6.3k | 尚可（v0.2.2，COLM'25 于 2025-07 接收；859 个 commit；README 新闻停在 2025 年中——视为"放缓但存活"） | 把 LLM 嵌入操作系统，像 OS 管理进程一样管理智能体——调度、上下文切换、内存、存储、工具与 SDK 管理——通过 "AIOS Kernel" + "AIOS SDK"（Cerebrum）实现，并有实验性的 Rust 重写版（`aios-rs`）。 | **学术界与"智能体即进程"最接近的匹配。** 论文直接表述为 "LLM as OS, Agents as Apps"；有系统调用式的模块分发、调度器、类进程的智能体生命周期，以及 computer-use 沙箱虚拟机（LiteCUA）。 |
| **Agentlas OS / Hephaestus** | github.com/agentlas-ai/Agentlas-OS | 1.1k | **活跃（"昨天"更新，582 个 commit，Apache-2.0）** | 本地优先的 "Agent OS"：把专职智能体放在一个 hub 中，每个任务临时拉起一个编排者；智能体是可移植的"资产"，带有路由/交接/审查边界。 | 强：子系统命名与 OS 原语完全一致——*Meta-Agent Factory（进程创建）*、*Network 2.0（调度器）*、*Stormbreaker（执行门控）*、*Ontology Runtime（知识文件系统）*、*A2A Boundary（智能体间隔离）*；分层团队（PM Orchestrator、Memory Curator、Policy Gate、QA）；可恢复的运行日志。 |
| **buildermethods/agent-os** | github.com/buildermethods/agent-os | 5.3k | 活跃（2026 年 5 月更新；130 个 commit；MIT） | 这里的 "Agent OS" 其实是面向 Claude Code/Cursor/Antigravity 的规范/标准注入系统（发现/部署标准、塑形规范）——只是品牌叫法。 | 弱/无——没有进程模型；它是 skill/CLAUDE.md 方法论。 |
| **OpenDAN Personal AI OS** | github.com/fiatrete/OpenDAN-Personal-AI-OS | 2.1k | 半活跃（2026 年 3 月更新；433 个 commit；MIT→SourceDAO） | 开源"个人 AI OS"，整合 AI 模块（智能体 Jarvis/Mia/Tracy、智能体组 "workflows"、AIOS shell、Docker 部署、知识库）供个人使用。 | 中：目标是真正的内核（规划中的用户态/内核态分离、内核服务、权限隔离），"AIOS Shell" 类似 bash，智能体像已安装的"应用"。 |
| **AG2（原 AutoGen）** | github.com/ag2ai/ag2 | 4.9k | **活跃（5,413 个 commit；v1.0 协议重写）** | 多智能体框架，自我定位为 "The Open-Source AgentOS"——智能体通过 Hub + 类型化 channel（Network）通信，并配有智能体 harness（知识、压缩）。 | 中：Hub = 注册表 + 写前日志 + 审计追踪（消息传递式 IPC）；智能体是 channel 上的长期参与者。 |
| **PhyAgentOS** | github.com/PhyAgentOS/PhyAgentOS-core | 1.8k | 活跃（"14 小时前"更新） | 基于 agentic workflow 构建的自进化具身智能"操作系统"。 | 中（自称 OS；具身智能体）。 |
| **hollow-agentOS** | github.com/ninjahawk/hollow-agentOS | 295 | 活跃（约 29 天前更新） | 面向消费级硬件的开源自修改 agentic 系统。 | 中（消费级硬件上的自修改智能体运行时）。 |
| **SapienXai/AgentOS** | github.com/SapienXai/AgentOS | 90 | 活跃（8 天前更新） | "OpenClaw 的原生控制平面"——管理智能体、任务、模型、上下文、审批、运行时。 | 就愿景而言强（OpenClaw 智能体之上的控制平面/supervisor）。 |
| **smartcomputer-ai/agent-os** | github.com/smartcomputer-ai/agent-os | 203 | 尚可（2026 年 6 月更新；Rust） | "构建自主 AI 智能体"（Rust 智能体框架）。 | 中。 |
| **nateherkai/AIS-OS** | github.com/nateherkai/AIS-OS | 1.1k | 活跃（2026 年 5 月更新） | Claude Code skill 套件（"/onboard /audit /level-up"），贴着 AI-OS 的牌子。 | 无（只是 skills）。 |
| **modimihir07/agentic-os** | github.com/modimihir07/agentic-os | 149 | 活跃（10 天前） | 面向 opencode/Hermes/Gemini CLI 的多智能体编排平台，带调度器 + 内存。 | 中（调度器、内存）。 |
| **KbWen/agentic-os** | github.com/KbWen/agentic-os | 137 | 活跃（4 天前） | 治理框架，让编码智能体经过 plan→build→review→test→ship 门禁。 | 中（门禁/supervisor，非 OS 进程）。 |
| **Nirvana-OS Engine** | github.com/gutomec/nirvana-os-engine | 64 | 活跃（"19 分钟前"更新） | 源码可得的"agentic work 引擎（squads、businesses、mind-clones）"。 | 中。 |
| **craft-agents-oss** | github.com/craft-ai-agents/craft-agents-oss | 7.1k | 活跃（4 天前） | 打着 agent-OS 牌子的 TypeScript 工具集（因 "agents-oss" 匹配到）。 | 低（细节未验证）。 |

**值得关注的厂商"内核集成智能体"【未验证 / 闭源，无 GitHub 仓库】：** Windows **Copilot Runtime**（Windows 11 中的系统级智能体/AI API）、**Apple Intelligence**（iOS/macOS 系统级 LLM）、**Android AI Core**。这些是 2025–2026 年真实的 OS 级 AI 集成，但都是闭源产品公告；我无法通过 GitHub 验证。

---

## (2) 管理多个 AI 编码智能体的终端 supervisor 工具

| 项目 | GitHub | Stars | 2026 年维护状态 | 核心理念 | 与"智能体即进程"的关系 |
|---|---|---|---|---|---|
| **Claude Squad** | github.com/smtg-ai/claude-squad | 8.3k | **活跃（"昨天"更新，222 个 commit，Go，AGPL-3.0）** | 终端 TUI，管理多个 Claude Code/Codex/Gemini/Aider 会话，每个会话有独立的 tmux session + git worktree，支持 diff 审查、checkout/push、自动接受（"yolo"）模式。 | 与愿景非常契合：每个智能体 = 一个被隔离的"进程"（tmux session + worktree），由一个 supervisor UI 统一管理；有 kill/resume/attach/detach 生命周期。 |
| **CCPM** | github.com/automazeio/ccpm | 8.3k | 活跃（2026 年 3 月更新） | 项目管理 skill 系统，用 GitHub Issues + git worktree 做并行智能体执行。 | 强（worktree 上并行执行智能体，issues 作为任务队列）。 |
| **Ruflo（原 Claude-Flow）** | github.com/ruvnet/ruflo | 68.7k | **非常活跃（7,387 个 commit；2026-05 审计文档）** | 面向 Claude Code/Codex 的"智能体元 harness"——100+ 专职智能体、群体协作、自学习记忆、联邦、**daemon**、后台 worker、hooks。 | 非常强：智能体以 swarm 形式在 queen/层级结构下协作；后台 worker 像被监管的守护进程一样运行；每智能体 WASM 沙箱（rvagent）+ Claude Managed Agents。 |
| **Superpowers** | github.com/obra/superpowers | 275.7k | **非常活跃（681 个 commit；官方 Claude 插件）** | Agentic skills + SDLC 方法论：头脑风暴 → 计划 → **subagent-driven-development**（每任务一个子智能体、git worktree、TDD、审查）。 | 强："dispatching-parallel-agents" 和每任务一个子智能体 = 智能体像子进程一样由规划型 supervisor 派生。 |
| **Claude Code subagents**（内置） | Anthropic（无仓库；`claude` CLI 的一部分） | — | 活跃（一等公民特性） | Claude Code 原生支持从父会话派生带有专属 system prompt/工具的子智能体。 | 会话树内直接的"智能体即子进程"。 |
| **berstein** | github.com/sipyourdrink-ltd/bernstein | 948 | 活跃（"4 小时前"更新） | 面向 40+ CLI 编码智能体（Claude Code、Codex、Gemini CLI）的确定性编排器，**协调环中不含模型**；支持并行 + 审计/溯源。 | 强：确定性 supervisor；并行调用智能体、溯源/审计日志。 |
| **AWS CLI Agent Orchestrator** | github.com/awslabs/cli-agent-orchestrator | 1.1k | **活跃（"3 小时前"更新）** | 在隔离的 tmux session 中多智能体编排 Claude Code/Kiro/Codex。 | 强（每智能体一个 tmux session）。 |
| **multi-agent-shogun** | github.com/yohey-w/multi-agent-shogun | 1.4k | 活跃（15 天前） | 武士主题的层级结构（shogun → karo → ashigaru），通过 tmux 编排并行的 Claude Code 任务。 | 强（明确的层级/supervisor）。 |
| **claude_code_agent_farm** | github.com/Dicklesworthstone/claude_code_agent_farm | 912 | 活跃（2026 年 4 月更新） | 并行运行 20+ 个 Claude Code 智能体做自动修 bug/扫描，用锁做协调。 | 强（并行智能体农场 + 协调）。 |
| **pro-workflow** | github.com/rohitg00/pro-workflow | 2.8k | 活跃（4 天前） | 自纠错记忆 + 并行 worktree，支持 Claude Code 50+ 会话。 | 中强（并行 worktree）。 |
| **overstory** | github.com/jayminwest/overstory | 1.3k | **已归档**（公开归档，2026 年 5 月更新） | 多智能体编排，带可插拔的运行时适配器（Claude Code、Pi）。 | 强（基于适配器的智能体编排），但已归档。 |
| **ai-maestro** | github.com/23blocks-OS/ai-maestro | 754 | 活跃（"昨天"） | 智能体编排器，带 skills 系统、记忆搜索、智能体间消息、tmux 管理。 | 强（智能体间消息、编排）。 |
| **AgentHub** | github.com/jamesrochabrun/AgentHub | 482 | 活跃（2 天前） | Swift/macOS hub，管理 Claude Code/Codex 会话、创建 worktree、并行运行终端、预览编辑。 | 强（每 worktree 一个会话）。 |
| **genie** | github.com/automagik-dev/genie | 330 | 活跃（4 天前） | CLI 智能体：先访谈你、再规划、在隔离 worktree 中派发并行智能体、最后审查。 | 强（规划 → 派发 → 审查的 supervisor）。 |
| **codex-orchestrator** | github.com/kingbootoshi/codex-orchestrator | 348 | 活跃（2026 年 5 月） | 通过 tmux session 把任务委托给 Codex 智能体，为 Claude Code 编排而设计。 | 强。 |
| **diri** | github.com/cristicretu/diri | 269 | 活跃（5 天前） | 原生 macOS 编排器，在多个 git worktree 上并行运行 Claude Code/Codex/Cursor/Gemini。 | 强。 |
| **vibe-tree** | github.com/sahithvibudhi/vibe-tree | 266 | 活跃（27 天前） | 并行运行 AI 编码智能体，每个一个 git worktree（桌面/Web/CLI）。 | 强。 |
| **dev-3.0** | github.com/h0x91b/dev-3.0 | 246 | 活跃（"9 小时前"） | 面向并行编码智能体车队的 Kanban + git-worktree"任务控制台"。 | 强。 |
| **claude-swarm** | github.com/cj-vana/claude-swarm | 111 | 活跃（2026 年 2 月） | MCP 服务器，编排带治理 + 持久状态的并行 Claude Code worker swarm。 | 强。 |
| **maniple** | github.com/Martian-Engineering/maniple | 49 | 活跃（2026 年 6 月） | MCP 服务器，通过 iTerm2 或 tmux 编排 Claude Code/Codex。 | 强。 |
| **zcf** | github.com/UfoMiao/zcf | 6.1k | 活跃（2 天前） | 面向 Claude Code 与 Codex 的零配置代码流。 | 中。 |

**来自你需求清单中无法验证的条目：**
- **hamstar** — 【未验证】GitHub 仓库搜索中未找到匹配的智能体/worktree 工具（只有一个 Terraria mod 和无关仓库）。
- **látogató** — 【未验证】GitHub 搜索 "latogato" 只返回无关的匈牙利语仓库（访客签到等）。未找到智能体 worktree 管理器。
- **par-mcp** — 【未验证】未找到匹配项目；"par-mcp" 的搜索结果都是无关的 MCP 服务器（paraview_mcp、parliament-mcp、parseltongue_mcp、playwright-parallel-mcp）。
- **impose** — 【未验证】未找到匹配 "impose agent worktree" 的仓库。
- **wtwt**（git-worktree 工具）— 【未验证】抓取时仓库搜索中未找到（2025 年早期的项目看起来已改名/消失）。
- **claude-flow (risczero)** — 404（仓库已消失）；其血统延续为 **Ruflo**（ruvnet）及 **gemini-flow** 等 fork。

---

## (3) 本地多智能体编排框架——是否轻量到可以单机运行？

| 框架 | GitHub | Stars | 2026 年维护状态 | 核心理念 | 本地单机友好度 |
|---|---|---|---|---|---|
| **LangGraph** | github.com/langchain-ai/langgraph | 40.2k | **非常活跃（7,045 个 commit；MIT）** | 面向长时运行、有状态智能体的底层图编排（持久执行、HITL、记忆）；"Deep Agents" 层增加子智能体。 | 本地可以跑，但带来沉重的 LangChain/LangSmith 生态；依赖比其他几家重。 |
| **CrewAI** | github.com/crewAIInc/crewAI | 57.4k | **非常活跃（2,773 个 commit；MIT）** | 角色制的智能体 "Crews"（自主性）+ 事件驱动的 "Flows"（控制）；分层流程会自动加一个 manager 智能体。 | 轻量 Python 核心，自称 "lean/fast"；可本地运行，支持 Ollama/LM Studio。合适。 |
| **AG2（AutoGen）** | github.com/ag2ai/ag2 | 4.9k | **非常活跃（5,413 个 commit；v1.0）** | 基于 Hub/channel Network 的协议驱动多智能体框架；智能体 harness 负责知识与压缩。*（经典 AutoGen 仍在 `microsoft/autogen`，约 40k+ stars，以及 `ag2ai/ag2-classic`。）* | 异步优先、默认依赖极少；五者中**最轻量**、最适合本地使用。 |
| **OpenAI Agents SDK** | github.com/openai/openai-agents-python | 28.8k | **非常活跃（2,159 个 commit；MIT）** | 轻量多智能体框架：智能体、handoff、guardrail、session、tracing；另有 **SandboxAgent**（本地 `UnixLocalSandboxClient` / Docker）。 | 轻量且依赖极少；明确提供本地沙箱客户端。本地适配强。 |
| **Google ADK** | github.com/google/adk-python | 21.2k | **非常活跃（3,875 个 commit；双周发版；ADK 2.0）** | 代码优先的 Python 工具集：图式 Workflow 运行时、用于智能体间委托的 Task API、多智能体层级、CLI + Web 开发 UI。 | 中等重量；可通过 `adk run`/`adk web` 本地运行；对 Gemini 优化但模型无关。 |

**结论（本地轻量）：** AG2 和 OpenAI Agents SDK 最精简；CrewAI 是轻量 Python；ADK 中等但可本地运行；LangGraph 最重（生态层面）。五者都能在单机上运行。

---

## (4) AI 集成的 shell 与终端

| 项目 | GitHub | Stars | 2026 年维护状态 | 核心理念 | 与"智能体即进程"的关系 |
|---|---|---|---|---|---|
| **Warp（AI 终端）** | warp.dev（闭源） | n/a | 闭源；曾是开源的 `warpdotdev/Warp`（现已关闭）【stars 未验证】 | GPU 渲染的终端，内置 "Warp AI"（自然语言命令、agent 模式）。 | 低/中——AI 在终端 UX 层，不是进程 supervisor。 |
| **shell-gpt (sgpt)** | github.com/TheR1D/shell_gpt | 12.3k | 活跃（130 个 commit；2026 年配置默认模型 `gpt-5.4-mini`） | 生成/执行 shell 命令、代码、文档的 CLI；chat/REPL、角色、function calling、shell 集成热键。 | 低（单发命令生成；function 让 LLM 调用本地工具）。 |
| **aichat** | github.com/sigoden/aichat | 10.4k | 活跃（989 个 commit；Rust） | 一体化 LLM CLI：Shell Assistant、Chat-REPL、RAG、AI Tools 与 MCP、"AI Agents"（OpenAI GPTs 的 CLI 类似物）、本地 HTTP 服务器/LLM 代理。 | 中（智能体 = 指令+工具+文档；本地服务器）。 |
| **Codex CLI** | github.com/openai/codex | 111.4k | **非常活跃（9,684 个 commit；Rust；Apache-2.0）** | 轻量终端编码智能体（TUI）；另有桌面应用、IDE、SDK；是 codex 风格智能体 TUI 的事实参考。 | 中——单智能体运行时（一个"进程"），但 SDK 支持多智能体执行；被用作 Open Interpreter 和许多 supervisor 的基础。 |
| **Open Interpreter** | github.com/OpenInterpreter/openinterpreter | 68.1k | **非常活跃（9,641 个 commit；现为 Codex 的 Rust fork）** | 面向低成本模型的编码智能体，带 harness 仿真（claude-code、kimi、qwen…）、原生沙箱、兼容 ACP/Codex 协议。 | 中强（原生沙箱，"Runs commands inside native sandboxing"）。 |
| **Pi** | github.com/earendil-works/pi | 95.1k | **非常活跃（5,763 个 commit；MIT）** | 智能体工具集：统一 LLM API（`pi-ai`）、智能体运行时（`pi-agent-core`）、编码智能体 CLI + TUI（`pi-tui`）。 | 中强：一个智能体*运行时*（循环 + 工具调用 + 状态）；沙箱通过 Gondolin micro-VM / Docker / OpenShell。 |

---

## (5) 把智能体当作带沙箱的 OS 进程对待的智能体运行时

| 项目 | GitHub | Stars | 2026 年维护状态 | 核心理念 | 与"智能体即进程"的关系 |
|---|---|---|---|---|---|
| **E2B** | github.com/e2b-dev/E2B | 13.5k | **非常活跃（5,073 个 commit；Apache-2.0）** | 云端/可自托管的沙箱，在安全隔离环境中运行 AI 生成的代码（JS/Python SDK、代码解释器）。 | 强：每个智能体/执行有自己的沙箱"进程环境"；基础设施可自托管。 |
| **Modal** | github.com/modal-labs/modal-client | 507（仅 SDK） | 活跃（8,986 个 commit；Apache-2.0） | Modal 无服务器云的 SDK 库（Modal Sandboxes、Functions）。 | 概念上强（沙箱化的函数/智能体即隔离运行），但**云端为主、非轻量本地**；平台本身闭源。 |
| **Firecracker** | github.com/firecracker-microvm/firecracker | 36.2k | **非常活跃（8,288 个 commit；Apache-2.0）** | AWS 基于 KVM 的 microVM monitor，用于安全、快速、多租户的沙箱（支撑 Lambda/Fargate；seccomp + jailer）。 | **"智能体即 microVM 进程"的底座**——开销最小的隔离执行单元；通过 Kata Containers、Flintlock 集成。 |
| **相关（未抓取，广为人知）** | — | — | — | Pi 的 **Gondolin** 扩展（宿主侧认证 + 工具运行在本地 Linux micro-VM 中）、OpenAI Agents SDK 的 **SandboxAgent**、OpenHands 的 **Docker 沙箱**、**trycua**（本地 CUA）。 | 这些是具体的"每智能体一沙箱"模式。 |

---

## (6) "个人智能体"/常驻本地助手 OS 项目

| 项目 | GitHub | Stars | 2026 年维护状态 | 核心理念 | 与"智能体即进程"的关系 |
|---|---|---|---|---|---|
| **OpenClaw（原 Moltbot）** | github.com/openclaw/openclaw（由 moltbot/moltbot 重定向） | 387.1k | **非常活跃（81k+ commit；MIT；OpenClaw 基金会）** | 运行在你自己设备上、在你的聊天工具里与你相见的个人 AI 助手；本地 **Gateway** 是会话/工具/事件/channel 的控制平面，配有 TUI/CLI/Control UI 与配套应用。 | 强：Gateway = 本地 supervisor/控制平面，把助手会话当作长时运行的进程管理；沙箱可选；由 OpenClaw 基金会托管。 |
| **OpenHands（Agent Canvas）** | github.com/OpenHands/OpenHands（从 All-Hands-AI 迁移） | 84.7k | **非常活跃（8,072 个 commit；MIT）** | 自托管的"开发者控制中心"，跨本地/Docker/VM/云后端运行 OpenHands/Claude Code/Codex/Gemini（ACP），并有用于定时智能体的自动化服务器。 | 强：Agent Server = REST API，把**多智能体跑在一台机器上**作为受管理的常驻进程；Automation Server 增加事件/调度驱动的智能体。 |
| **Open Interpreter** | github.com/OpenInterpreter/openinterpreter | 68.1k | 非常活跃（9,641 个 commit；基于 Rust/Codex） | 面向开源模型的编码智能体，原生沙箱、兼容 ACP/Codex。 | 中（单智能体；有沙箱）。 |
| **goose** | github.com/aaif-goose/goose（从 block/goose 迁移；现属 Linux 基金会 AAIF） | 53.2k | **非常活跃（5,473 个 commit；Apache-2.0）** | 通用本地 AI 智能体——桌面应用、CLI、API——15+ 提供商、70+ MCP 扩展、ACP。 | 中（可嵌入的单本地智能体运行时）。 |
| **Khoj** | github.com/khoj-ai/khoj | 36.6k | **非常活跃（5,180 个 commit；AGPL-3.0）** | 可自托管的"AI 第二大脑"——自定义智能体、定时自动化、深度研究、对你文档做 RAG；配套 "Pipali" AI 同事。 | 中（自定义智能体 + 定时自动化 = 常驻任务）。 |
| **Pi** | github.com/earendil-works/pi | 95.1k | 非常活跃（5,763 个 commit；MIT） | 智能体工具集/运行时（也可用作个人助手 harness）；可沙箱化。 | 中。 |
| **OpenDAN Personal AI OS** | github.com/fiatrete/OpenDAN-Personal-AI-OS | 2.1k | 半活跃（2026 年 3 月更新） | 内置智能体（Jarvis、Mia）、智能体组 workflows、AIOS shell 的个人 AI OS。 | 中（有内核野心，每智能体一应用）。 |
| **sui-ni2/personal-ai-os** | github.com/sui-ni2/personal-ai-os | 59 | 活跃（3 天前） | 隐私优先、提供商中立的个人 AI 工作台，带聊天、记忆、可审计工具、MCP、隔离的项目插件。 | 中。 |

---

## 对"OS + 智能体 + LLM"愿景的关键结论

1. **学术旗舰是 AIOS**（agiresearch）——它是"智能体即 OS 进程"最字面化的实现（内核调度器、上下文切换、内存/存储管理器、系统调用式分发）。论文标题说明了一切：*"LLM as OS, Agents as Apps."*
2. **2025–2026 的实践者浪潮是真实的**：Agentlas-OS、OpenClaw（Moltbot）、Agent Canvas（OpenHands）、OpenDAN、Ruflo（原 Claude-Flow）、claude-squad、AG2 都采用了 OS/supervisor 的话语和每智能体隔离（worktree、tmux session、沙箱、microVM）。
3. **当下最具体的"受监管进程"实现**是终端 supervisor（claude-squad、ccpm、awslabs orchestrator、shogun、agent-farm）和智能体服务器（OpenHands Agent Server）——它们给每个智能体一个带生命周期控制的隔离工作区/会话，比大多数打着 "AgentOS" 牌子的营销更接近愿景。
4. 真正 OS 进程式隔离所需的**沙箱底座**已经存在：Firecracker microVM、E2B 沙箱、Pi 的 Gondolin micro-VM、OpenAI SandboxAgent、OpenHands Docker。
5. **轻量本地编排**：AG2 和 OpenAI Agents SDK 最精简；CrewAI 轻量；ADK 中等；LangGraph 最重。

---

## 来源
- https://github.com/agiresearch/AIOS
- https://github.com/agentlas-ai/Agentlas-OS
- https://github.com/buildermethods/agent-os
- https://github.com/fiatrete/OpenDAN-Personal-AI-OS
- https://github.com/ag2ai/ag2
- https://github.com/smtg-ai/claude-squad
- https://github.com/ruvnet/ruflo
- https://github.com/obra/superpowers
- https://github.com/openclaw/openclaw
- https://github.com/OpenHands/OpenHands
- https://github.com/OpenInterpreter/openinterpreter
- https://github.com/aaif-goose/goose
- https://github.com/khoj-ai/khoj
- https://github.com/earendil-works/pi
- https://github.com/langchain-ai/langgraph
- https://github.com/crewAIInc/crewAI
- https://github.com/openai/openai-agents-python
- https://github.com/google/adk-python
- https://github.com/TheR1D/shell_gpt
- https://github.com/sigoden/aichat
- https://github.com/openai/codex
- https://github.com/e2b-dev/E2B
- https://github.com/modal-labs/modal-client
- https://github.com/firecracker-microvm/firecracker
- GitHub 搜索（仓库结果）关键词：`claude-squad`、`hamstar`、`latogato`、`"par-mcp"`、`impose agent worktree`、`claude-flow`、`worktree parallel agent claude`、`tmux orchestrator claude`、`wtwt`、`"AI OS" in:name`、`"agent OS" in:name`

**无法验证/被标记的条目（无确证来源）：** `tcarambat/AI-OS`（404）、`hamstar`、`látogató`、`par-mcp`、`impose`、`wtwt`（作为智能体工具——未找到匹配仓库）、Warp star 数（闭源），以及所有厂商 OS 级 AI（Copilot Runtime / Apple Intelligence / Android AI Core，无 GitHub 仓库可验证）。
