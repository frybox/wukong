# 调研文档索引

本目录汇集 wukong 项目的产品与技术调研。网络数据均于各报告标注日期抓取自一手来源（GitHub / HuggingFace API、仓库原始文件、官方文档），报告内附原始链接；无法核实的条目在各报告的"未能验证"清单中列明。

## 总结论

- **[自进化智能体与项目方向结论.md](自进化智能体与项目方向结论.md)** —— 全部调研汇总后的项目方向推荐：单机、中文优先、数据不出域的自进化编码智能体。含证据全景、三层分工（haomao 执行层 / wukong harness 层 / 模型层）、技术选型定案、分阶段路线图与风险对策。

- **[Antigma公司调研.md](Antigma公司调研.md)** —— ante 背后公司的方向与商业模式：开源 agent 端 + Antix 云网关变现（流量转售、团队治理 SaaS、企业控制面），"流量永不用于训练"的书面承诺及其对 wukong 数据飞轮定位的印证。

## harness 与架构（顶层）

- **[harness与训练推理框架对照分析.md](harness与训练推理框架对照分析.md)** —— 11 个 harness 与 5 个训练推理框架的本地源码对照；"完整 TUI agent 是红海、独立执行层是空白"的原始结论。
- **[轻量级-tui-agent-harness-开源调研.md](轻量级-tui-agent-harness-开源调研.md)** —— 轻量级 TUI agent harness 竞品全景、体积与许可证数据。
- **[本地模型-first-coding-agent-harness-开源调研.md](本地模型-first-coding-agent-harness-开源调研.md)** —— 本地模型优先的编码 agent harness 分级评估（A/B/C 光谱）。
- **[智能体三模块架构-社区现状分析.md](智能体三模块架构-社区现状分析.md)** —— 思考/执行/感知三分法与社区收敛方向（MCP/ACP/A2A）。
- **[三模块原始调研/](三模块原始调研/)** —— 思考/感知/执行模块与架构先例的原始调研笔记。

## 执行层与supervisor/

- **[执行层生态位复核调研.md](执行层与supervisor/执行层生态位复核调研.md)** —— 执行层独立产品化的竞品复核：fx 移除沙箱、新入口清单（OpenShell / agentsh / gob / pilotty 等）、"无同形竞品、窗口收窄"结论、OpenClaw Gateway 架构要点。
- **[AI-native-OS与多智能体supervisor调研.md](执行层与supervisor/AI-native-OS与多智能体supervisor调研.md)** —— 六类生态盘点：自称 Agent OS 的项目、终端 supervisor、单机多智能体编排、AI shell/终端、进程化+沙箱 runtime、个人常驻助手 OS。
- **[codex-app-server进程架构调研.md](执行层与supervisor/codex-app-server进程架构调研.md)** —— codex app-server 四 crate 源码深挖：短命 spawner + 常驻 app-server 拓扑、单进程内 agent loop、双写状态与 resume 二分法、token 预算与 compaction 窗口链、持久化白名单；对照 wukong 的可复用点与需警惕点。

## 模型与训练/

- **[中文开源小模型调研.md](模型与训练/中文开源小模型调研.md)** —— Qwen / GLM / Kimi / DeepSeek / MiniCPM4 / Yi-1.5 对比与中文优先本地 agent 的选型建议。
- **[本地LLM微调框架调研.md](模型与训练/本地LLM微调框架调研.md)** —— Python/PyTorch 框架、LoRA/DoRA/QLoRA 工具、Rust 框架（burn）、llama.cpp 自身训练能力、单机全本地微调+服务方案。
- **[RL训练框架调研.md](模型与训练/RL训练框架调研.md)** —— verl / slime / AReaL / SkyRL / agent-lightning / OpenRLHF / TRL / ROLL 等 10 个 RL 框架现状。
- **[LoRA适配器服务与热交换调研.md](模型与训练/LoRA适配器服务与热交换调研.md)** —— llama.cpp / vLLM / LoRAX / Predibase / Ollama / mlx-lm 的多 LoRA 服务能力、切换延迟与显存开销。
- **[模型侧关键事实验证.md](模型与训练/模型侧关键事实验证.md)** —— Qwen3.5 系列真实性、burn LoRA 原语、llama.cpp LoRA 运行时状态、unsloth GGUF 导出链路的一手验证。
- **[数据飞轮与观测微调闭环调研.md](模型与训练/数据飞轮与观测微调闭环调研.md)** —— TensorZero 架构、OTel GenAI 标准、观测平台格局，"轨迹→训练数据"空白结论与飞轮最小闭环设计。

## 自进化与持续学习/

- **[自进化智能体项目调研.md](自进化与持续学习/自进化智能体项目调研.md)** —— Darwin Gödel Machine / ADAS / GEPA / DSPy / TextGrad / Voyager / Reflexion 等：改 prompt 与改权重两条路线的分界。
- **[智能体记忆系统与持续学习调研.md](自进化与持续学习/智能体记忆系统与持续学习调研.md)** —— MemOS / MemU / Letta / LangMem 等记忆系统，及"轨迹→微调数据集"管道现状。
- **[智能体训练环境与评测harness调研.md](自进化与持续学习/智能体训练环境与评测harness调研.md)** —— Terminal-Bench / SWE-bench 系 / RL gym / "环境即产品"生态，与自托管生成训练数据的结论。
