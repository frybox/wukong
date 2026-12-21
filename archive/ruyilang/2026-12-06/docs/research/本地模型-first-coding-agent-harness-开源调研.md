# 以本地模型为设计中心的 coding agent harness 开源调研

- **调研日期**：2026-08-22（所有 star 数 / 语言 / 许可证 / 活跃时间均为当日经 GitHub REST API 或已保存抓取结果的快照，未认证限额下抓取，star 数会随时间漂移）
- **调研方式**：GitHub Search API + 仓库详情 API + README 全文（`Accept: application/vnd.github.raw+json`）+ HN Algolia + 官网/文档直接抓取（aider.chat、docs.continue.dev、docs.antigma.ai、neuralnoise.com、lucumr.pocoo.org）+ 本地 `~/research/harness/` 源码 grep（codex / grok-build / crush / zeroclaw / zerostack / deepseek-harness / fx / opencode / pi / pz / subzeroclaw / openinterpreter）。DDG/Bing 因反爬不可用。
- **服务对象**：wukong——轻量级 TUI agent harness（Rust 完整版 + Zig ≤1MB 薄执行版 haomao，JSONL 执行协议）。

> **口径修订（2026-08-22）**：调研完成于本方向修订之前；wukong 现为**三平台一等公民（Linux/Windows/macOS）、本地脑自带（不接云 provider）、多语言（中英双语优先）**。文中涉及"Linux-first / 中文优先"的交叉空位分析按修订前口径阅读——空位判断本身不受影响（三平台 + 双语 + 本地-only 的交叉位同样无人占据）。
- **原则**：每个结论标注来源；搜不到/抓不到的一律写"未能验证"。
- **与既有调研的关系**：本文不重复《轻量级-tui-agent-harness-开源调研.md》（通用/多 provider 竞争格局）与《harness与训练推理框架对照分析.md》（推理框架选型 + 11 个 harness 源码分析）的内容；本文只从"本地模型优先"角度补充。既有结论"完整 TUI agent 已是红海、体积卖点被 fx 等消解"在本文结论部分被引用与再检验。

---

## ⓪ 执行摘要

委托人判断："基于大模型 API 服务的 harness 已经太多，基于本地模型的还很少；本地模型（Qwen 27B 级）能力已足够强，wukong 应考虑只做本地模型。"本文结论（证据见后文）：

1. **"本地优先的 harness 很少"只对了一半**。严格的"终端 + 编码 + 本地优先"项目确实少（A 类内嵌推理的活跃项目只有 **Ante** 和 **Osaurus** 两个，且都是 2025-12 之后才出现的新项目）；但"本地为一等公民"的 B 类项目有十几个，其中 aider / Continue / pi / gptme / codex(`--oss`) 都是 3.5 万★以上的头部项目，本地支持是他们代码库里的真实设计而非配置顺带。**"没人做本地"是错觉，"没人在 Linux 终端把本地做成唯一卖点"才是事实。**
2. **死活参半，但有明确失败案例**：Refact（local-first IDE agent，3,540★）已归档、Refact Cloud 关停；llama-cpp-agent（657★）宣布停维护；hf-agents 停更 5 个月。同时 Ante（创建 2025-12-23，8 个月 1,828★）、Osaurus（7,673★）、nanocoder、atomic-agent、zero 均活跃。
3. **云巨头正在吃本地市场**：OpenAI codex 有 `--oss` 模式（默认自动拉取 `gpt-oss:20b`），HuggingFace 官方出品 hf-agents / pi-llama 工具链，模型厂商（Qwen）把"兼容主流 harness"写进 README 卖点。
4. **"本地模型能力已够"有硬证据**：harness-bench（2026-04-28）17 个模型量化 × 5 个 harness 的 1360 次运行中，**唯一满分组合是 Qwen3.6-27B（UD-Q4_K_XL 量化）+ pi = 16/16**；模型榜 Qwen3.6-27B 以 82.5% 居首。委托人提到的"qwen3.8-27B"**真实存在**（2026-08-14 发布，README 明示面向 long-horizon agentic tasks）。
5. **对 wukong 最重要的一句话**：本地路线的胜负手在 **harness 工程质量**而非模型——同一个 Qwen3.6-27B，配 pi 是 16/16 满分，配 Aider 进不了 15/16 梯队（Aider 在 8 个 15/16+ 组合中出现 0 次）。"只做本地模型"不能自动摆脱红海，但"harness 为本地模型做专门工程"是一个被验证有效的差异变量，且 Linux-first × 中文优先 × 本地-only 的交叉位目前无人占据。

---

## ① 分类框架

- **A 类：内嵌/捆绑本地推理**——进程内跑 GGUF 或自带托管 runtime（自动安装/启动/监管 llama.cpp、MLX 等），本地不是"支持"而是产品形态本身。
- **B 类：本地推理一等公民**——对 ollama / llama-server / GGUF 有专门设计（特殊 tool-call 文本回退、num_ctx 管理、上下文探测与自动压缩、模型内存预估、硬件适配推荐等），本地是明确的 README 卖点或专门的文档/模块。
- **C 类：仅"能连 OpenAI 兼容端点"**——本地只是顺带，源码级证据是 provider 配置里可以填 `http://localhost:11434/v1`，运行时无任何本地特化。

相关度：★★★★★=直接竞品或直接可借鉴；★★★★=高度相关；★★★=有参考点；★★=生态背景；★=仅作教训/对照。

## ② 总览表

### A 类：内嵌/捆绑本地推理

| 项目 | 语言 | 许可证 | Stars | 最近 push | 一句话定位 | 相关度 |
|---|---|---|---|---|---|---|
| [AntigmaLabs/ante](https://github.com/AntigmaLabs/ante) | Rust | Apache-2.0 | 1,828 | 2026-08-21 | 单 Rust 二进制（~15MB、零运行时依赖）终端 coding agent，**内嵌托管 llama.cpp，`--offline-model` 指向 GGUF 即完全离线**，另有 nanochat-rs（candle 纯 Rust 推理核） | ★★★★★（wukong"本地-only + Rust 单二进制"方向的最直接先例兼威胁） |
| [osaurus-ai/osaurus](https://github.com/osaurus-ai/osaurus) | Swift | MIT | 7,673 | 2026-08-22（当日） | "Own your AI"，**macOS-only 的 fully offline AI harness**：内嵌 MLX + 自有 HF 量化模型库、Apple Foundation Models 一等 provider、单驻留 handoff、隐私过滤 | ★★★★（设计思想直接可借鉴，但平台不重叠） |
| [Maximilian-Winter/llama-cpp-agent](https://github.com/Maximilian-Winter/llama-cpp-agent) | Python | 自定义 | 657 | 2026-03-09 | 围绕 llama.cpp 的 Python agent 框架（结构化输出/函数调用/agent chain），**README 首行宣告 "Not Longer Maintained"** | ★（教训样本：纯本地 agent 框架的弃坑案例） |
| [TabbyML/tabby](https://github.com/TabbyML/tabby) | Rust | 自定义（Apache-2.0 系） | 33,832 | 2026-06-30 | 自托管 AI coding assistant（开源 Copilot 替代），**本体是补全/代码理解服务器而非 agent harness**；agent 产品线为 [pochi](https://github.com/TabbyML/pochi)（VS Code 扩展，BYOK + 自托管模型支持） | ★★（自托管生态背景 + A/B 边界样本） |

### B 类：本地推理一等公民（专门设计）

| 项目 | 语言 | 许可证 | Stars | 最近 push | 一句话定位 | 相关度 |
|---|---|---|---|---|---|---|
| [Sentdex/minion](https://github.com/Sentdex/minion) | Python | MIT | 323 | 2026-07-25 | **单文件（~4600 行）"no-nonsense"本地 coding agent**：为本地模型把系统 prompt 压到 625 token，tool-call 文本回退 + 上下文探测 + 85% 自动压缩 | ★★★★★（"为本地模型做减法"的最完整教科书） |
| [earendil-works/pi](https://github.com/earendil-works/pi)（原 badlogic/pi-mono） | TypeScript | MIT | 95,099 | 活跃（前次调研 2026-08-20 快照 94,546） | 分层 agent harness 工具箱；`/llama` 内置模型管理器 + `pi-llama` 扩展 + HF 官方 hf-agents 工具链都以它为本地 agent 前端 | ★★★★★（harness-bench 唯一满分组合的 harness 侧） |
| [huggingface/pi-llama](https://github.com/huggingface/pi-llama) | TypeScript | 未标注 | 93 | 2026-07-06 | HF 官方 pi 扩展：自动发现运行中 llama.cpp server 的模型 | ★★★★（HF 官方入场的证据之一） |
| [huggingface/hf-agents](https://github.com/huggingface/hf-agents) | Shell | Apache-2.0 | 431 | 2026-03-25（停滞约 5 个月） | HF CLI 扩展：llmfit 硬件检测 → 推荐可跑的模型/量化 → 拉起 llama-server → 启动 pi，"从'我的机器能跑什么'到'本地 agent 在跑'一条命令" | ★★★★ |
| [Aider-AI/aider](https://github.com/Aider-AI/aider) | Python | Apache-2.0 | 48,395 | 2026-05-22（约 3 个月未 push） | 终端结对编程鼻祖；**为弱模型做的工程最深**：3128 行 model-settings.yml 按模型映射 edit_format/weak_model/use_repo_map/reasoning_tag，Ollama num_ctx 自动扩容 | ★★★★（借鉴价值高，但 bench 成绩与工程投入不成正比） |
| [gptme/gptme](https://github.com/gptme/gptme) | Python | MIT | 4,392 | 2026-08-22（当日） | 终端 agent，README 头图即 "or fully local via llama.cpp — your data, your models, your terminal"，FAQ 专门讲 llama.cpp 本地启动步骤 | ★★★★ |
| [continuedev/continue](https://github.com/continuedev/continue) | TypeScript | Apache-2.0 | 35,579（快照） | 活跃 | 本地优先起家的开源 IDE 助手；有专门的 Ollama 开发者指南（AUTODETECT 扫描本地模型、contextLength 调优排障） | ★★★ |
| [openai/codex](https://github.com/openai/codex)（`--oss` 模式） | Rust | Apache-2.0 | 108,631（2026-08-21 前次调研快照） | 活跃 | `codex --oss`：指定 lmstudio/ollama 本地 provider，默认自动 pull `gpt-oss:20b`，校验 Ollama ≥0.13.4（Responses API） | ★★★★（云巨头吃本地市场的直接证据） |
| [Fosowl/agenticSeek](https://github.com/Fosowl/agenticSeek) | Python | GPL-3.0 | 26,950 | 2026-08-11 | "**100% local alternative to Manus AI**"：通用本地 agent（浏览/编码/规划），本地模型 star 最高的项目，但非编码专用 | ★★★ |
| [Nano-Collective/nanocoder](https://github.com/Nano-Collective/nanocoder) | TypeScript | 社区自定义 | 2,370 | 2026-08-22（当日） | 社区集体（非营利）的 "local-first" coding agent：Ollama 或任意 OpenAI 兼容端点，无付费墙 | ★★★ |
| [AtomicBot-ai/atomic-agent](https://github.com/AtomicBot-ai/atomic-agent) | TypeScript | MIT | 2,460 | 2026-08-21 | "local-first AI agent"：桌面 agent（浏览/文件/命令），自带 TurboQuant llama.cpp（宣称 +30-50% 吞吐），GAIA L1 69.8% 徽章（对照组 Hermes 58.5%，同模型同预算） | ★★★（"同一模型只换 agent loop 拉开 11 分"的又一份对照实验） |
| [Gitlawb/zero](https://github.com/Gitlawb/zero) | Go | MIT | 1,611 | 2026-08-21 | 本地终端 AI coding agent，25+ provider 含 Ollama/LM Studio，会话落盘可搜索可恢复，`zero exec --output-format stream-json` 无 TUI 模式 | ★★★ |
| [olimorris/codecompanion.nvim](https://github.com/olimorris/codecompanion.nvim) | Lua | Apache-2.0 | 6,817 | 2026-08-21 | Neovim coding agent，Ollama 为文档化的一等 provider | ★★ |
| [devoxx/DevoxxGenieIDEAPlugin](https://github.com/devoxx/DevoxxGenieIDEAPlugin) | Java | MIT | 676 | 2026-08-20 | IntelliJ 插件，主打本地（Ollama/LM Studio/Llama CPP）免费无 key 使用 | ★★ |
| zeroclaw（本地源码 `~/research/harness/zeroclaw`，前次对照分析已覆盖其架构） | Rust | — | — | — | 源码级证据：`/api/chat` 请求级 `num_ctx` 覆盖 + 框架常量 `OLLAMA_DEFAULT_NUM_CTX` + 温度强制，是针对 Ollama API 细节的真设计（端到端行为未验证） | ★★★（B-/C+ 边界） |

### C 类：仅"能连 OpenAI 兼容端点"（本地只是顺带）

| 项目 | 语言 | Stars（快照） | 证据 | 相关度 |
|---|---|---|---|---|
| [QwenLM/qwen-code](https://github.com/QwenLM/qwen-code) | TypeScript | 27,234（2026-08-21 前次快照） | README："Supports OpenAI, Anthropic, Gemini, and Qwen APIs. Any third-party provider or local model (Ollama / vLLM). Switch at runtime."——本地是运行时开关，非设计中心；其 docs 里的 Ollama 专页本轮 404 | ★★ |
| [charmbracelet/crush](https://github.com/charmbracelet/crush) | Go | 27,542（前次快照） | 本地源码 `internal/discover/ollama.go`：ollamaEnricher 调 `/api/show` 拉取模型元数据做 provider 发现增强（发现层有设计，运行时无本地特化），全仓 ollama 提及 50 处 | ★★（C+） |
| [xai-org/grok-build](https://github.com/xai-org/grok-build) | Rust | 25,804（前次快照） | 本地源码 ollama 提及 19 处，均为 provider 配置级 | ★★ |
| [anomalyco/opencode](https://github.com/anomalyco/opencode) | TypeScript | 199,611（前次快照） | 本地源码 ollama 提及 10 处（provider 配置级） | ★ |
| fx（本地源码） | — | — | ollama 提及 1 处 | ★ |
| pz / subzeroclaw / deepseek-harness（本地源码） | — | — | ollama 提及 0 处（deepseek-harness 明确绑定 DeepSeek API） | ★ |
| [openinterpreter/openinterpreter](https://github.com/openinterpreter/openinterpreter) | Rust | 68,067（前次快照） | **2026 年已转型**："a coding agent optimized for low-cost models"，Rust 重写 Kimi Code harness、`/harness` 切换模拟 claude-code/qwen-code/kimi-code 等——现 README 全文无 ollama/local 专节（历史 `--local` 路径未验证） | ★★（"本地起家→转向低成本云"的路线样本） |

> 说明：A/B/C 是光谱不是硬边界。zeroclaw、crush 属 C+ ~ B-（发现层/请求参数有真设计）；Open Interpreter 是从"本地人人可跑"叙事转向"低成本模型 + harness 仿真"的特殊样本。

---

## ③ 重点项目事实卡

### A-1. Ante（AntigmaLabs/ante）——wukong 方向的最直接先例

- Rust / Apache-2.0 / 1,828★（2026-08-22 快照）/ 创建 2025-12-23 / push 2026-08-21 / HN 发布帖 2026-08-10（169 分 93 评，HN Algolia 快照 2026-08-22）。
- README（抓取 2026-08-22）：
  > "Ante is a self-contained coding agent that lives in your terminal and self-organizes. One ~15MB compressed download … that expands to a single Rust executable with **zero runtime dependencies**."
  >
  > "Ante's inference engine is a **pinned, managed version of llama.cpp**. Point it at a GGUF file and the whole loop runs on your machine: **no API key, no account, no internet**."
  >
  > "…local inference is handled by a managed llama.cpp. Across the same 20 parallel tasks in Docker, Ante uses **~7× less peak memory, ~9× less average CPU, and ~5× less disk I/O** than Claude Code."（自述数字，未独立复核）
  >
  > "…the only terminal agent with **native local inference built in**."
- 官方文档 offline 页（https://docs.antigma.ai/local/offline，抓取 2026-08-22）：llama.cpp 由 Ante "natively managed"——检查并安装/升级 **pinned、checksum 校验的官方构建**（Apple silicon 用 Metal；Linux 用 CUDA/Vulkan/CPU），安装到 `~/.ante/llama.cpp`；**启动并监管（boots and supervises）推理服务器**；"Estimates memory requirements from model size and context window"（按模型大小与上下文窗口估算内存）。模型三种来源：Verified Models、本地 GGUF 自动发现、attach 到已在跑的 llama server。用法：`ante --offline-model ~/.ante/models/Qwen3.5-9B-Q4_K_M.gguf`——**离线示例模型就是 Qwen 系列**。
- 另有实验项目 [nanochat-rs](https://github.com/AntigmaLabs/nanochat-rs)（candle 纯 Rust 推理核）与 "agent-native-inference" 路线图。
- 对 wukong 的含义：**"Rust 单二进制 + 托管 llama.cpp + GGUF 离线 + JSONL serve"这个生态位已被占**（README 提及 `ante serve` JSONL 协议，前次调研已记录）。但它是 beta 期新项目（8 个月）、由商业公司（Antigma Labs）驱动、Linux 沙箱细节未见文档化。

### A-2. Osaurus（osaurus-ai/osaurus）——本地优先设计的富矿，但 macOS-only

- Swift / MIT / 7,673★（2026-08-22 快照）/ push 2026-08-22（当日仍活跃）。
- 纠错：委托人记忆的"Rust + ~7MB 内嵌推理 runtime"不准确。Osaurus 是 **Swift、macOS-only**；2025-10 的首发仓库 dinoki-ai/osaurus 是 ~7MB 本地推理 runtime 形态，后演化为 osaurus-ai/osaurus 完整 harness（本轮经 README 验证；dinoki 旧仓库细节未能再验证）。HN 首发帖热度仅 6 分（HN Algolia），未找到更大的热帖。
- README（抓取 2026-08-22）：
  > "**Own your AI.** Agents, memory, tools, and identity that live on your Mac. Built purely in Swift. **Fully offline.** Open source."
  >
  > "Works fully offline with local models. Connect to any cloud provider when you want more power. Nothing leaves your Mac unless you choose."
  >
  > 本地推理：内嵌 **MLX**，"Osaurus maintains its own optimized model library on Hugging Face with curated quantizations for the best quality-to-size ratio on Apple Silicon"；Apple Foundation Models 为一等 provider。
- 为本地资源约束做的两个独特设计（README 原文）：
  > **Single-residency handoff**："When the subagent runs on a local model, Osaurus does a **single-residency handoff**: it unloads your chat model, runs the job, then reloads and continues, so two large models never fight for memory."
  >
  > **Privacy Filter**（混合本地+云时）：用 on-device 分类器 `openai/privacy-filter`（1.5B/50M 稀疏 MoE，MLX 转换 ~2.8GB）+ 确定性正则检测敏感实体，发送云端前替换为 `[PERSON_1]`/`[EMAIL_2]` 占位符，流式回复再反向还原；**fail-closed**：扫描到泄漏即阻断发送。

### B-1. Sentdex/minion——"为本地模型做减法"的最完整实现

- Python / MIT / 323★ / push 2026-07-25 / 创建 2026-06-13。单文件 coding agent（~4600 行）。
- README（抓取 2026-08-22）关键原文：
  > "A no-nonsense coding agent that doesn't use 50K tokens of context to say 'hello.'"
  >
  > "This presents real challenges to running coding agents on local models, where you're often hosting the best AI you can, and you don't have much room for context."
  >
  > "**On a bare `hey`, the entire prompt minion sends is about 625 tokens**"（system ~98 + tools ~475）。
- 专门设计清单（README + 前次源码级调研印证）：
  - **按模型家族切换 tool prompt 格式**："the tool section differently (Qwen/Hermes add per-tool tags, llama.cpp …)"；
  - **tool-call 文本回退**：模型不支持原生 function calling 时，解析 `[minion_tool_call]...[/minion_tool_call]` 文本块并转义后注入下一轮上下文；
  - **reasoning 流式渲染**："If the server streams a separate `reasoning_content`"，单独渲染思考过程；
  - **上下文窗口探测**：本地服务器经 `/v1/models`→`/props` 亚毫秒级探测真实 ctx；远程用过量 max_tokens 试探；
  - **token footer + 自动压缩**：`ctx 12K/150K` 实时显示；对话占满 `MINION_AUTOCOMPRESS_PERCENT`（默认 85%）即自动压缩，保留末尾约 ⅓ 原文；
  - **运行时换模型保上下文**：`/source [name]` 切换后端且保留会话。

### B-2. pi + pi-llama + hf-agents——HuggingFace 官方入场

- pi（earendil-works/pi，原 badlogic/pi-mono）：95,099★（2026-08-22 快照）。本地 checkout 源码中 ollama 提及 87 处；`packages/coding-agent/docs/llama-cpp.md`（本地源码，2026-08-22 查）记载了深度集成：`/llama` 命令加载/卸载模型、HF 搜索 + 量化选择 + 自动下载、**不静默卸载已加载模型**、`/login llama.cpp`、`LLAMA_BASE_URL` 环境变量。
- pi-llama（huggingface/pi-llama，93★，push 2026-07-06）：HF 官方维护的 pi 扩展——"Auto-discovers models from a running llama.cpp server"（README，抓取 2026-08-22）。
- hf-agents（huggingface/hf-agents，431★，push 2026-03-25）：HF CLI 扩展，README 首行：
  > "detect the best model/quant for a user's hardware and then spins up a local coding agent … uses [llmfit] to detect the user's hardware and recommend models they can actually run, then spins up a local llama.cpp server with the most suited model and launches a coding agent with [Pi]. **Go from 'what can my machine run?' to 'running a local coding agent' in one command.**"
  - 含 `hf agents fit recommend --use-case coding --min-fit good` 等硬件适配子命令。**但已 5 个月未 push（停滞）**。
- 意义：HuggingFace 用"硬件检测→模型推荐→拉起服务→启动 agent"的官方工具链表态了本地 agent 市场，但落地工具本身尚不稳固。

### B-3. Aider——为弱模型做的工程最深，但 bench 成绩最差

- Python / Apache-2.0 / 48,395★ / **push 2026-05-22（约 3 个月未 push，活跃度下降）**。
- 本地模型角度的资产：
  - `aider/model-settings.yml`（仓库文件，3128 行，2026-08-22 查）：按模型映射 `edit_format`（whole/diff/udiff/diff-fenced 等分级——**弱模型用 whole 或简化 diff 格式**）、`weak_model`（用便宜/小模型做 commit 消息与总结）、`use_repo_map`（关掉昂贵检索）、`reasoning_tag`（`<think>`/`/no_think` 等）。
  - Ollama 指南（https://aider.chat/docs/llms/ollama.html，抓取 2026-08-22）原文：
    > "Ollama uses a **2k context window by default**, which is very small for working with aider. **It also silently discards context that exceeds the window.** … By default, aider sets Ollama's context window to be large enough for each request you send **plus 8k tokens** for the reply. This ensures data isn't silently discarded by Ollama."
    >
    > 推荐启动方式：`OLLAMA_CONTEXT_LENGTH=8192 ollama serve`；`aider --model ollama_chat/<model>`。
- 对照教训：harness-bench（见专题）中 Aider 是 5 个参测 harness 里唯一没有 15/16+ 组合的一个——**工程最重 ≠ 本地效果最好**，面向 API 大模型的架构惯性可能拖累本地表现。

### B-4. gptme——本地路径写进产品叙事

- Python / MIT / 4,392★ / push 2026-08-22。
- README（抓取 2026-08-22）：
  > "…or **fully local via llama.cpp** — your data, your models, your terminal."
  >
  > "Local models via **llama.cpp need no key** — see providers docs."
  >
  > FAQ "How do I use local models?"：1. 启动 llama.cpp server；… `export OPENAI_BASE_URL=http://localhost:8080/v1`。
- 定位：本地是 README 头部卖点与专门 FAQ，但接入方式仍是 OpenAI 兼容端点 + 环境变量，属于"叙事一等公民、实现兼容层"。

### B-5. Continue——本地优先起家的 IDE 助手现状

- TypeScript / Apache-2.0 / 35,579★（2026-08-22 快照）。当前 README 主标语已是 "Pioneering open-source coding agent"，不再突出本地（README grep 无 local/ollama 命中）；但文档站保留专门的 Ollama 开发者指南（https://docs.continue.dev/guides/ollama-guide，抓取 2026-08-22）：
  > "Complete guide to setting up Ollama with Continue for local AI development."
  >
  > `provider: ollama / model: AUTODETECT / roles: [chat, edit, apply, rerank, autocomplete]`——**自动扫描本地 Ollama 模型并可同时承担五个角色**。
  >
  > 排障段："**Continue may use a higher default context length than other tools.** Reduce contextLength in your config (e.g., to 2048)"——针对本地内存约束的专门调优建议。
- 轨迹样本：本地优先 → 转向通用 coding agent 平台，本地退居专门指南。与 Refact 相比是"活着但重心迁移"，与 Open Interpreter 相比是"叙事降级但能力保留"。

### B-6. codex `--oss`——云巨头吃本地市场

- 本地 checkout `~/research/harness/codex`（2026-08-22 grep，ollama 提及 153 处）：
  - `codex-rs/ollama/src/lib.rs`：`pub const DEFAULT_OSS_MODEL: &str = "gpt-oss:20b"`；`ensure_oss_ready` 自动 pull 模型；`ensure_responses_supported` 校验 **Ollama ≥ 0.13.4**（需要其 Responses API 支持）。
  - `codex-rs/utils/cli/src/shared_options.rs:29`：`--oss` = "Specify which local provider to use (lmstudio or ollama)"。
- 意义：OpenAI 把"gpt-oss + Ollama/LM Studio 一条命令本地跑"做进官方 CLI。这是"本地市场没人要"论断的直接反证，也是独立本地-only harness 最大的中期威胁（官方渠道 + 默认模型开箱即用）。

### B-7. 其他 B 类速记

- **agenticSeek**（26,950★，GPL-3.0，push 2026-08-11）：README："A **100% local alternative to Manus AI** … runs entirely on your hardware, ensuring complete privacy and zero cloud dependency."。通用 agent（含编码），HN 帖 122 分。GPL-3.0 传染性对借鉴代码有约束。
- **nanocoder**（2,370★，push 当日）：README："Nanocoder runs agentic coding on the model of your choice: **local models via Ollama**, or any OpenAI-compatible API … No closed-source features and no paid tiers gating the useful parts: **privacy-respecting, local-first, and open for all**."（社区集体非营利）。
- **atomic-agent**（2,460★，MIT，push 2026-08-21）：README："A **local-first AI agent** that runs the control loop and all state on your machine … **llama.cpp first, so small quantized models stay useful for long, multi-step work on consumer hardware**. Embeds TurboQuant llama.cpp for +30-50% throughput on small local models."。对照实验原文："On the public **GAIA validation Level 1** split (53 tasks), Atomic Agent and Hermes drove the **same** local `qwen-3.6-35b-a3b` (`llama-server`, UD-Q4_K_XL), with the same step budget and timeout. **The only variable is the agent loop.**"结果 69.8% vs 58.5%——**同一本地模型、同一预算，只换 agent loop 拉开 11.3 分**。
- **zero**（1,611★，Go，MIT，push 2026-08-21）：README："Zero is an AI coding agent for your local terminal … **Keeps context local.** Sessions are stored on disk, searchable, resumable"；25+ provider 含 Ollama/LM Studio；`zero exec --output-format stream-json`。
- **codecompanion.nvim**（6,817★）/ **DevoxxGenie**（676★）：编辑器插件侧的本地一等公民代表（Ollama/LM Studio/Llama CPP 文档化支持），非终端 harness。
- **zeroclaw**（本地源码）：`crates/zeroclaw-api/src/model_provider.rs` 提供 `num_ctx: Option<u32>`——"Override the Ollama `num_ctx` … sent on every `/api/chat` request. Defaults to the framework constant (`OLLAMA_DEFAULT_NUM_CTX`)"，并有温度强制参数——**请求级上下文窗口管理是针对 Ollama 默认 2k ctx 陷阱的真设计**。

### C 类速记（源码 grep 证据，~/research/harness，2026-08-22）

- qwen-code：README 把 local model 列为运行时可切换项（见总览表引文）；其 docs 中 Ollama 专页路径 404（未能验证）。
- crush：`internal/discover/ollama.go` 的 ollamaEnricher 经 `/api/show` 读取模型元数据（上下文长度/能力）用于 provider 发现——C+。
- grok-build（19 处）/ opencode（10 处）/ fx（1 处）：provider 配置级。
- pz / subzeroclaw / deepseek-harness：0 处（deepseek-harness 绑定 DeepSeek API）。
- **openinterpreter**：2026 年转型为 "a coding agent **optimized for low-cost models**"、Rust fork of Codex、`/harness` 模拟 claude-code/qwen-code/kimi-code/swe-agent 等十种 harness——现 README 全文无 ollama/本地专节（历史 `--local` Ollama 路径未验证）。本地源码 checkout 中的 207 处 ollama 提及来自其 codex 骨架，非独立本地设计。
- Refact（smallcloudai/refact，3,540★，**已归档**）：README 仍自述 "Open-source, **local-first** AI coding assistant for IDE chat, autonomous agent workflows"，但顶部 IMPORTANT："This repository is kept as the **legacy archive** … and is no longer the active development home."。开发转移至社区 fork JegernOUTT/refact（68★）；Refact Cloud 已关停（前次会话抓取其公告，快照 2026-08-22）。**这是"本地-first 商业化失败"的标杆案例**：local-first 定位 + 商业云托管 → 云关停、主仓归档。

---

## ④ 专题：为本地/弱模型做的设计（wukong 借鉴清单）

以下按"harness 设计动作"归纳，均注明出处；这是本次调研对 wukong 最有价值的部分。

1. **Token 地板（prompt 极简）**：minion 把"裸 `hey`"的全量 prompt 压到 ~625 token（system ~98 + tools ~475），并公开反例数据："Many agent frameworks use 20K-50K+ tokens when you've just said 'hey.'"。理由三条原文：最快上下文、注意力最好的上下文、长期成本。**对 wukong：haomao 薄执行层的 prompt 预算应作为发布指标（如"≤1k token 地板"）公开并回归测试。**
2. **Tool-call 文本回退与转义**：minion 在模型无原生 function calling 时解析 `[minion_tool_call]…[/minion_tool_call]` 文本块，转义后注入后续上下文；aider 为弱模型准备 whole/udiff/diff-fenced 等多种 edit-format 并按模型映射。**本地模型的 tool-call 可靠性不能假设——harness 必须有文本协议兜底。**
3. **上下文窗口的真实值探测与管理**：aider "请求 + 8k"自动扩 num_ctx（针对 Ollama "2k 默认 + 静默丢弃"陷阱，文档原文见 B-3）；minion 用 `/v1/models`→`/props` 亚毫秒探测本地 ctx、过量 max_tokens 试探远程；zeroclaw 提供请求级 `num_ctx` 覆盖；Continue 文档专门提示"Continue may use a higher default context length than other tools. Reduce contextLength (e.g., to 2048)"。**对 wukong：连本地服务时第一步应探测并显示真实 ctx（token footer），绝不静默截断。**
4. **自动压缩与末尾保留**：minion 85% 阈值触发 autocompress、保留末 ~⅓ 原文；aider 用 weak_model 做总结类杂务。**小 ctx 模型的会话续命是本地 harness 的核心功能而非附加功能。**
5. **资源约束下的并发/驻留设计**：Osaurus **single-residency handoff**——本地 subagent 启动前卸载主模型、跑完再重载，"so two large models never fight for memory"；Ante 资源对比自述（7×内存/9×CPU/5×IO 优于 Claude Code）把"本地资源效率"当卖点；Continue 提示降低 contextLength 省内存。**对 wukong：单驻留/模型切换时的上下文保留（minion `/source`）+ 内存预估（Ante）应进设计。**
6. **模型获取与量化选择的封装**：Ante 托管安装 pinned + checksum 校验的 llama.cpp（`~/.ante/llama.cpp`）、boot + supervise llama-server、按模型与 ctx 估算内存、GGUF 自动发现/attach 运行中 server；Osaurus 维护自有 HF 量化模型库（质量/体积比策展）；hf-agents 用 llmfit 做硬件检测→推荐模型/量化。**"用户不该手动选量化格式"是 A 类项目的共识。**
7. **混合本地/云时的隐私设计**：Osaurus privacy-filter（on-device 1.5B 分类器 + 正则 + fail-closed + 占位符还原 + 字节级审计面板）。对"local-only"路线这是反例提醒：**纯本地不需要，但一旦留云后门就要补这一层**。
8. **推理格式适配**：pi/`pi-llama` 深度管理 llama-server（加载/卸载/HF 搜索下载/不静默卸载）；codex `--oss` 校验推理后端能力版本（Ollama ≥0.13.4 Responses API）再放行；minion 按 Qwen/Hermes 家族切换 tool prompt 形态。**harness 应把"后端能力探测"（tool-call 格式、Responses API、ctx）做成启动时协商。**
9. **评测门槛**：atomic-agent 公开 GAIA L1 同模型对照（69.8% vs Hermes 58.5%，唯一变量是 agent loop）；harness-bench 提供 17 量化 × 5 harness 矩阵。**本地 agent 的可信度来自"同模型只换 harness"的对照数据——wukong 应尽早接入或复刻这类评测。**
10. **"能跑 ≠ 好用"（Runnable Is Not Finished）**：Armin Ronacher（lucumr.pocoo.org/2026/5/8/local-models/，抓取 2026-08-22）：
    > "I really, really want local models to work … Putting an API key into Pi and using a hosted model is a very boring operation. Doing the same thing locally … engine, model, quantization, template, context size, JSON configs … **Runnable Is Not Finished**."
    本地路线的真实工程量在模型/量化/模板/ctx 配置的封装与流式细节（如 tool 参数流式缺失），这解释了为什么 A 类项目都在做"托管 runtime"。

---

## ⑤ 模型侧事实（简短）

- **"qwen3.8-27B"查证为真**：QwenLM/Qwen3.8（3,909★，push 2026-08-17，快照 2026-08-22）README 发布日志："2026-08-14: **Qwen3.8-27B** is now available on Hugging Face Hub and ModelScope"；更大者 Qwen3.8-2.4T-A95B 于 2026-08-12 发布。同系列本地可跑尺寸：Qwen3.6-27B（2026-04-22）、**Qwen3.6-35B-A3B**（MoE 小激活，2026-04-16）、Qwen3.5-122B-A10B / 35B-A3B / 27B（2026-02-24）。
- **"本地模型做 agent"已被模型厂商写成卖点**。Qwen3.8 README（抓取 2026-08-22）原文：
  > "For the first time, Qwen3.8 brings a **Qwen-Max-class model to open release** … substantial gains across coding, professional work, research, and **long-horizon agentic tasks**."
  >
  > "**Agentic Coding:** The model now handles front-end workflows and repository-level reasoning with greater fluency and precision."
  >
  > "**Downstream Compatibility: Broader support for popular harnesses and development tools**, making it easier to integrate into your existing stack."
  服务示例直接给出 `sglang serve … --tool-call-parser qwen3_coder`（tool-call 解析器成为一等参数）。QwenLM/Qwen3-Coder（16,808★）为编码专用开源线。
- **gpt-oss**（openai/gpt-oss，20,329★，快照）：120b/20b MXF4 量化为本地/消费级硬件设计，且被 codex `--oss` 设为默认本地模型。**DeepSeek / GLM** 亦有开源 agentic 模型线（DeepSeek-V3.x 系、GLM-4.x 系），本文不展开。
- 本地 agentic 能力的第三方定量证据：harness-bench 模型榜 Qwen3.6-27B（UD-Q4_K_XL）82.5% 居首、gpt-oss-120b 77.5%（67s/任务最快）——**结论：27B 级本地模型的 agentic 编码能力"够用"这个判断成立**（详见下节）。

---

## ⑥ 检验委托人的判断

### 关键第三方证据：harness-bench（Neural Noise，2026-04-28）

来源：https://www.neuralnoise.com/2026/harness-bench-wip/（抓取 2026-08-22；作者 Pasquale Minervini）：

> "…pairs **local LLMs (served via llama.cpp's llama-server)** with agent harnesses (**Aider, Claude Code, OpenCode, Pi, Qwen CLI**) on 16 software-engineering tasks across Python, PyTorch, JAX, C, C++, Rust, and SQL … The current sweep is **17 model-quants × 5 harnesses × 16 tasks = 1360 runs** on a single M3 Max / 128 GB laptop."
>
> "**The single perfect cell on the matrix is Qwen3.6-27B (UD-Q4_K_XL) + pi – 16/16** at ~207 s/task. It is the **only combination across all 85 tested cells** … that clears the full benchmark."
>
> 模型榜：Qwen3.6-27B 66/80 = **82.5%**（474s），gemma-4-31b-it 81.2%，Qwen3.6-35B-A3B 80.0%（215s），gpt-oss-120b 77.5%（67s）。

8 个 15/16+ 组合中：**pi 出现 3 次**（含 gpt-oss-120b+pi 15/16@34s）、qwen 与 opencode 各 2 次、claude code 1 次、**Aider 0 次**。两个推论：① 本地 27B 级（4-bit 量化）模型做 agentic 编码已到"可交付"水位；② **同一模型在不同 harness 上成绩差异巨大——本地路线的胜负手是 harness 工程，不是模型**。

### 逐条检验

1. **"基于 API 的 harness 太多"** —— 成立（前次调研：opencode 199k★、codex 108k★、pi 95k★、gemini-cli 106k★ 等，不再重复）。
2. **"基于本地模型的还很少"** —— **部分成立，需要限定**：
   - 成立的部分：终端 + 编码 + **本地为唯一/核心卖点**的 A 类项目只有 2 个活跃（Ante、Osaurus），且都是 2025-12 之后的新面孔；Linux 桌面 + 中文优先 + 本地-only 的组合为 0。
   - 不成立的部分：B 类有十几个，含 aider/Continue/codex/gptme 等 3.5 万★+ 头部项目；通用本地 agent（agenticSeek 26,950★）star 很高；HF 与 OpenAI 已官方入场。"很少"若指"没有强者在做"则是错的——**强者在做，只是没把它当唯一卖点**。
3. **"本地模型能力已足够强"** —— 成立且有定量证据（harness-bench 82.5%/唯一满分 16/16；atomic-agent 同模型对照；Qwen3.8 README 明示 agentic/harness 兼容卖点）。
4. **"已有的那些活得怎么样"** —— 死活参半：死/衰——Refact 归档（local-first 商业化失败标杆）、llama-cpp-agent 停维护、hf-agents 停 5 个月、nyx-local-ai 类小项目停滞、aider 3 个月未 push；活——Ante（8 个月 1,828★，HN 169 分）、Osaurus（7,673★，当日仍 push）、nanocoder/atomic-agent/zero（当日/次日 push）。**本地-only/优先不是安全赛道，弃坑率显著高于云 harness。**
5. **"云 harness 巨头有没有同时在吃本地市场"** —— 有，两条线：codex `--oss`（默认拉 gpt-oss:20b，OpenAI 自家模型 + 官方 CLI）；HuggingFace 官方工具链（hf-agents + pi-llama，以 pi 为前端）。另有 Tabby→pochi（自托管起家做 BYOK agent 扩展）、Open Interpreter 反向转型（本地叙事 → 低成本云 + harness 仿真）。**"只做本地"无法把巨头挡在门外。**

### 对 wukong 的含义

**机会**：
- 交叉空位真实存在：**Linux-first × 终端 × 本地-only × 中文优先**无人占据（A 类双雄一个 macOS-only、一个 beta 期且 Linux 细节未文档化）；haomao ≤1MB 薄执行层 + JSONL 协议在"本地资源效率"叙事下有天然说服力（Ante 用 7×内存/9×CPU 自述证明该叙事有市场）。
- 模型侧红利真实：Qwen 27B 级（Qwen3.6-27B/Qwen3.8-27B）+ 4-bit 量化已被第三方 bench 验证"够用"，且 Qwen 官方把 harness 兼容当卖点——中文模型 × 中文 harness 的协同定位顺理成章。
- 借鉴面成熟：minion 的 token 地板/文本 tool-call/ctx 探测、aider 的 edit-format 分级、Osaurus 的单驻留 handoff、Ante 的托管 runtime——四家合起来几乎是一份"wukong 本地化设计清单"（见专题 ④）。

**风险**：
- **红海不因"本地-only"自动消失**：前次调研结论"'完整 TUI agent'已是红海、体积卖点被 fx 等消解"在本轮依然成立，且需加强——Ante 已把"Rust 单二进制 + 托管 llama.cpp + GGUF 离线 + JSONL serve"做成产品，wukong 若走同路线则是晚 8 个月的追赶者，必须靠 Linux-first/中文/资源效率的交叉差异而非"我也本地"。
- **弃坑率与运维复杂度**：Refact/llama-cpp-agent 的死因都指向同一件事——本地路线的工程重心在"runtime 封装"（安装/量化/模板/ctx/流式细节），即 Armin 所说 "Runnable Is Not Finished"。wukong 若只把本地当 provider 配置项，会落入 C 类（无差异）；若做托管 runtime，工程量接近再造一个 Ollama 发行版。
- **巨头挤压**：codex `--oss` 一条命令 + 默认模型，HF 官方工具链，Qwen 官方也在做 harness 兼容矩阵——独立本地-only harness 的护城河只能来自体验（TUI 质量、中文、资源效率、Linux 桌面集成），不能来自"支持本地"本身。
- **评测门槛**：pi 与 Aider 的 bench 差距证明本地效果高度依赖 harness 实现；wukong 若无自己的"同模型只换 harness"对照数据，"本地优先"只是口号。

**结论**：委托人判断的修正版——"本地优先的 harness 不是少，而是**没有一个在 Linux 终端把本地做成唯一且打磨完的卖点**；本地模型能力已够（硬证据）；wukong 可以只做本地模型，但赢面不在'支持本地'，而在把专题 ④ 的十项工程做穿并拿出对照评测"。若执行不了托管 runtime 与 token 地板这类脏活，"只做本地"会比"多 provider"更早死——Refact 是前车之鉴。

---

## ⑦ 未能验证清单

1. **qwen-code 的 Ollama 专项文档**：仓库 docs 中的预期路径与 qwen.ai 文档站均 404（2026-08-22），只能确认 README 一句"local model (Ollama / vLLM)"。
2. **Open Interpreter 的历史本地路径**（2023-24 年 `--local`/Ollama 模式）：本轮只验证了 2026 年转型后的 README（无本地专节）；历史文档未能抓取。
3. **Osaurus 的演化细节**：2025-10 首发仓库（dinoki-ai/osaurus，~7MB runtime 形态）本轮未能再抓取验证；HN 大热帖未找到（首发帖仅 6 分，HN Algolia 快照）。
4. **Ante 的资源对比数字**（7×内存/9×CPU/5×IO）：其 README 自述，未见第三方复核；Linux 上 CUDA/Vulkan 构建的实测表现未验证。
5. **smolagents 的"小模型"卖点**：现 README（28,923★，快照）主打 CodeAgent + 模型无关，grep 未见"small model 也能跑"的显著文案；其历史定位本轮未深挖。
6. **gptme/pi/codex 等的本地路径端到端体验**：本文证据为 README/文档/源码 grep 级，未逐个实测跑通。
7. **zeroclaw/zerostack 等本地源码项目的 GitHub 元数据**：本轮未单独抓取其仓库 API（限额原因），以本地源码为证据源。
8. **minion 的 ~4600 行"单文件"精确行数**：前次会话统计，本轮未复核（README 已验证其单文件定位与全部设计点）。
9. **Refact Cloud 关停公告原文**：前次会话抓取后未留存 URL，本轮仅验证主仓归档与 README legacy 声明。
