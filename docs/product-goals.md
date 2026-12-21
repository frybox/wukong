# 悟空产品目标

悟空（`wukong`）是运行在用户本机的**调推一体引擎**：用单个 `wukong` 可执行文件完成本地大模型的推理与 LoRA 微调。它借鉴 Strata 一类本地推理引擎的产品形态，定位为通用引擎，供智能体、IDE、应用等上层工具调用，不实现智能体 harness，也不绑定某一种编程语言。如意语言与 `ruyi` 工具链已独立为 `ruyilang` 项目，作为可选的外部验证器使用。

> 2026-12-21 调整：原悟空项目的如意语言部分迁出至 `ruyilang`；原 houtou 推理引擎合入本仓库，统一为单一 `wukong` 可执行文件。

## 产品定位

- **调推一体**：推理（`run`/`chat`/`serve`/`tui`）与 LoRA 微调（`tune`/`eval`/`caps`/`adapter`）共用同一套 GGUF 基座、模型加载、量化内核与显存管理。基座只读，微调产物是独立的 adapter（FP16/BF16），不合并回低比特量化权重。全量训练与预训练不在范围内。
- **通用接口**：对外提供通用的 OpenAI Chat Completions、OpenAI Responses、Anthropic Messages HTTP 接口，以及命令行推理和终端对话界面；客户端可自由传入 `trace_id` 等业务标识，引擎不做限制。
- **单一可执行文件**：`wukong` 既是推理引擎、又是微调引擎，同时负责硬件探测、女娲目录选型与下载。按硬件从女娲（`nuwa.ruyiai.dev`）目录选择匹配的构建变体，不匹配时自动下载更合适的版本，形成自举的引擎分发方式。
- **单模式串行**：推理与训练不并行，`tune`/`eval` 作为前台命令独占显存，不做常驻推理子进程或子进程托管；进入训练前释放推理占用的 KV 与临时显存。
- **不做智能体 harness**：会话管理、工具编排、面向用户的应用由上层负责；引擎聚焦推理、微调、反馈数据闭环与版本管理。

## 命令契约

| 命令 | 行为 | 状态 |
| --- | --- | --- |
| `wukong <file.gguf> [--full\|--chat-template\|--render-chat FILE\|--chat-ids FILE]` | 查看 GGUF 头、元数据与张量信息，导出或渲染对话模板（也支持 safetensors/Mistral 目录）。 | 已实现 |
| `wukong run <file.gguf> <prompt> [选项]` | 单次文本/多模态生成；支持 `-n`、`-t`、`-k`、`-p`、`-s`、`--backend cpu\|cuda`、`--ctx-size`、`--adapter FILE\|active`、`--tuning-root` 等。 | 已实现 |
| `wukong chat <file.gguf> <request.json> [选项]` | 按对话模板生成一轮结构化消息（`content`/`reasoning_content`/`tool_calls`），输出 JSON。 | 已实现 |
| `wukong serve <file.gguf> [--model NAME] [--port N] [选项]` | 启动 HTTP 服务，提供 `/v1/chat/completions`、`/v1/responses`、`/v1/messages`，支持流式 SSE、工具调用与 Qwen3.5 图文输入。 | 已实现 |
| `wukong tui <file.gguf> [选项]` | 交互式终端对话界面（流式输出、主题切换、会话与性能面板、代码高亮）。 | 已实现 |
| `wukong caps [--json]` | 输出本构建的能力声明（版本、架构、量化、后端、调推能力），供女娲目录与选型核对。 | 已实现（调推能力字段待补全） |
| `wukong adapter list\|promote\|rollback\|active [--root DIR]` | 管理 adapter 版本目录与活动指针 `active.json`。 | 已实现 |
| `wukong detect [--json]` | 探测本机硬件指纹（系统、CPU、GPU、内存、磁盘）。 | 已实现（Linux 完整，macOS/Windows 待实机验证） |
| `wukong plan --catalog FILE [选项]` | 解析女娲目录，选择匹配构建，估算模型占用并推荐模型；支持 `--site`、`--model`、`--local-model`、`--disk-free`、`--profile`。 | 已实现（调推选型字段 `--tuning` 待实现） |
| `wukong tune <file.gguf> [选项]` | 读取事件/数据集，训练 LoRA adapter，输出候选 adapter 与训练清单。 | 未实现（计划见 `docs/tuning-plan.md`） |
| `wukong eval <file.gguf> [选项]` | 在调用方提供的 Golden Set 上评测候选与活动 adapter，输出 JSON 指标供门禁判定。 | 未实现（计划见 `docs/tuning-plan.md`） |

模型架构支持见 `docs/` 下的模型规范文档；对话接口细节见[对话 API](docs/chat-api.md)；硬件探测与选型见[硬件探测与选型](docs/hardware-selection.md)；调推一体的需求、设计与计划见 `docs/requirements.md`、`docs/tuning-design.md`、`docs/tuning-plan.md`。

## 本地引擎与模型获取

`wukong` 需要检测本机软硬件配置（系统、架构、算力卡与驱动、内存、显存、磁盘空间等），据此从女娲（`nuwa.ruyiai.dev`）下载最适合本机的 `wukong` 构建变体，并从 Hugging Face 及镜像站（`hf`、`hf-mirror`、`ms`）下载最适合的模型。

女娲目录中的构建与模型条目声明支持的架构、量化、后端、部分卸载和调推能力（LoRA、adapter 格式、显存需求等）；`wukong` 按硬件指纹选择匹配的调推一体版本。硬件或显存不足以训练时，仍可选择纯推理路径，或选择更小的模型/受限目标层，并向用户说明能力边界。

调推一体的产品约定：基座 GGUF 只读，微调产物是独立的 adapter（FP16/BF16），不把 LoRA 合并回低比特量化权重；数据来自真实任务执行与外部验证器（例如 ruyi 的 `verify`/`compile`/`run`）与测试结果，未验证的模型自产输出不进入训练；训练在空闲窗口独立进行，经固定评测集门禁后原子切换活动 adapter，失败保留旧版本并可回滚。引擎负责硬件探测、女娲目录选择与下载、调度策略、共享事件/数据集/adapter 清单、门禁与活动 adapter 的原子切换，以及推理、adapter 运行时、LoRA 训练、数据清理与评测执行。

调推策略采用两阶段后训练路线：先做基于验证通过样本与修复轨迹的 LoRA SFT，再以验证通过/失败对照对做 DPO（DPO 作为独立阶段在 SFT 闭环之后实现）。对稀疏 MoE 模型参考 SelfForge-35B 的 Targeted MoE LoRA 做法，冻结全部路由专家（及 Router、PLE 表等），只训练注意力、GatedDeltaNet、残差混合、共享专家等共享主干模块；通用能力回归和 Golden Set 门禁决定是否升级版本。共享状态目录默认使用 `$WUKONG_HOME/tuning/`，具体布局、默认保留期限与隐私策略见 `docs/tuning-design.md` §2.3。

模型体积通常较大且下载耗时较长，用户也可能已经下载过模型。下载前先检测上述三个模型站点的速度，选择最合适的站点；然后在该站点上列出 `wukong` 在本机支持的模型，默认推荐最适合本机配置的模型。用户已手动下载某个模型时，支持用户直接选择本机模型。

## 与如意语言的关系

如意语言（`ruyi`）面向本地大模型生成，由大模型编写、验证和执行，已独立为 `ruyilang` 项目。`wukong` 只以通用方式消费外部验证器给出的结果（事件合同中的 `verifier` 字段），不解析任何项目语言，也不包含特定语言的语法规则或编译器。

## 长期方向

第一期之后，`wukong` 计划像 llm.asm 一样直接运行在配备算力卡的本地硬件上：Ring 0 内核管理算力卡、内存、进程、IPC、TCP/IP 栈和资源隔离；Ring 3 的调推一体服务（推理与 LoRA 微调）对外提供通用 API。算力卡适配、算子优化、硬件编译打包以及构建与模型目录发布由女娲承担，`wukong` 不进入这一层。
