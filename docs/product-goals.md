# 悟空（wukong）产品目标与方向

> 状态：2026-12-21 更新。原 `product-direction.md` 已并入本文；原悟空项目的如意语言迁出至 `ruyilang`，原 houtou 推理引擎合入本仓库，统一为单一 `wukong` 可执行文件。
>
> 关联文档：[需求](requirements.md)、[调推一体设计](tuning-design.md)、[调推一体工作计划](tuning-plan.md)、[硬件探测与选型](hardware-selection.md)、[对话 API](chat-api.md)。

## 一句话定位

**wukong（悟空）是本地调推一体引擎：在消费级算力卡上完成 GGUF 模型的推理与 LoRA 微调（调推一体），以单一可执行文件交付，根据本机硬件从女娲选择并拉取匹配版本，向上层智能体、IDE 和工具提供通用推理 API 与持续改进模型的反馈闭环。**

“调推一体”指**推理与 LoRA/小参数微调共用同一套 GGUF 基座、同一套模型加载与量化内核、同一套显存与版本管理**。全量训练和大规模预训练不属于产品范围；基座权重只读、不修改，微调产物是独立的适配器（adapter）。

- **通用引擎接口**：对外提供通用的 OpenAI Chat Completions、OpenAI Responses、Anthropic Messages HTTP 接口，以及命令行推理（`run`/`chat`/`tui`）和 `serve` 服务；客户端可自由传入 `trace_id` 等业务标识，引擎不做限制。
- **单一可执行文件**：`wukong` 同时是推理引擎、微调引擎、硬件探测与女娲目录选型下载器；按硬件从女娲目录选择匹配的构建变体，不匹配时自动下载更合适的版本，形成自举的引擎分发方式。
- **单模式串行**：推理与训练不并行，`tune`/`eval` 作为前台命令独占显存，不做常驻推理子进程或子进程托管；进入训练前释放推理占用的 KV 与临时显存。
- **不做智能体 harness**：会话管理、工具编排、面向用户的应用由上层负责；引擎聚焦推理、微调、反馈数据闭环与版本管理。

## 在系统中的位置

```
女娲（nuwa.ruyiai.dev）
  发布 wukong 构建目录（按 OS / 架构 / 后端 / 能力分变体）
  发布模型条目（GGUF 路径、量化、显存估算、调推能力）
        │
        ▼
wukong（悟空，单一可执行文件）
  探测本机硬件（CPU / GPU / 驱动 / 显存 / 内存 / 磁盘）
  从女娲目录选择并拉取最适合本机的构建与模型
  编排推理、反馈采集和空闲时段的 LoRA 微调任务（单模式串行）
        │
        ├── 推理：run / chat / serve / tui（CPU、CUDA）
        ├── adapter：加载、旁路计算、热切换、版本校验
        ├── 微调：读取冻结的量化 GGUF 基座，训练 LoRA adapter
        ├── 评测：固定 Golden Set、候选对比、门禁与回滚
        └── 反馈数据：结构化事件日志、过滤、去重、数据集清单

上层调用方 / 外部验证器（如 ruyi）
  通过通用 API 调用 wukong，记录带 trace_id 的交互，并写入验证结果
```

边界约定：

- **wukong** 负责硬件探测、女娲目录选择与下载、推理与调推的调度与版本切换，以及推理、adapter 运行时、LoRA 训练内核、评测执行、数据筛选和本地版本清单；不嵌入任何项目语言的语法规则，只消费调用方或外部验证器给出的结果。
- **女娲** 负责构建与发布面向具体硬件的 wukong 变体、模型条目和调推能力声明。
- **调用方 / 外部验证器**（可选，例如 ruyi）负责业务应用与验证，把验证通过/失败结果按事件合同写入共享目录，是微调数据质量的主要客观信号来源。如意语言（`ruyi`）面向本地大模型生成，由大模型编写、验证和执行，已独立为 `ruyilang` 项目；`wukong` 只以通用方式消费外部验证器给出的结果（事件合同中的 `verifier` 字段），不解析任何项目语言，也不包含特定语言的语法规则或编译器。

## 核心产品原则

1. **基座只读，adapter 独立。** 训练与推理都直接使用 GGUF 量化基座（例如 `UD-IQ3_XXS`），不要求 BF16 基座，不把 LoRA 合并回低比特量化权重。adapter 以 FP16/BF16 独立保存，可审计、可比较、可回滚、可热切换。
2. **量化基座前向，冻结权重反向。** 微调只更新低秩矩阵，基座权重 `W_q` 保持只读；反向传播只需要穿过冻结基座的激活梯度 `dX = dY·W_q^T`，不需要计算基座权重的梯度。
3. **验证驱动，不靠模型自评。** 训练数据来自真实任务、编译器、测试与工具执行结果；未验证的模型自产输出不进入训练。评测使用调用方提供的固定 Golden Set 与隐藏测试，训练集和评测集严格隔离。
4. **全自动闭环。** 推理日志、验证结果、数据梳理、空闲触发、LoRA 训练、候选评测、门禁放行或回滚全部自动运行，不需要人工逐条标注或手动切换权重。
5. **无 Python 依赖。** 调度、数据梳理、adapter 读写、训练编排用 Zig；数值内核用 C/CUDA，放进现有后端内核体系；不引入 PyTorch、Python 运行时或重型训练框架。
6. **硬件自适应。** 按硬件指纹从女娲选择匹配的 wukong 版本；wukong 通过 `caps` 声明自身能力（支持的架构、量化、后端、部分卸载、调推能力），并在显存不足时按预算卸载或拒绝任务，不静默 OOM。
7. **分层纪律。** 后端不包含模型信息；模型结构与训练流程归 `engines` 或调推层；所有新内核同时提供标量参照对拍测试。

## 命令契约

| 命令 | 行为 | 状态 |
| --- | --- | --- |
| `wukong <file.gguf> [--full\|--chat-template\|--render-chat FILE\|--chat-ids FILE]` | 查看 GGUF 头、元数据与张量信息，导出或渲染对话模板（也支持 safetensors/Mistral 目录）。 | 已实现 |
| `wukong run <file.gguf> <prompt> [选项]` | 单次文本/多模态生成；支持 `-n`、`-t`、`-k`、`-p`、`-s`、`--backend cpu\|cuda`、`--ctx-size`、`--adapter FILE\|active`、`--tuning-root` 等。 | 已实现 |
| `wukong chat <file.gguf> <request.json> [选项]` | 按对话模板生成一轮结构化消息（`content`/`reasoning_content`/`tool_calls`），输出 JSON。 | 已实现 |
| `wukong serve <file.gguf> [--model NAME] [--port N] [选项]` | 启动 HTTP 服务，提供 `/v1/chat/completions`、`/v1/responses`、`/v1/messages`，支持流式 SSE、工具调用与 Qwen3.5 图文输入。 | 已实现 |
| `wukong tui <file.gguf> [选项]` | 默认显示监控面板（引擎、性能、资源与活动日志；资源含显存、GPU 温度/功耗/利用率、内存与 CPU），按 F2 或点击标签进入对话；默认中文，右上角可切换 EN；支持流式输出、Markdown 渲染、代码高亮、思考/工具折叠与固定显示最近一次用户输入。 | 已实现 |
| `wukong caps [--json]` | 输出本构建的能力声明（版本、架构、量化、后端、调推能力），供女娲目录与选型核对。 | 已实现（调推能力字段待补全） |
| `wukong adapter list\|promote\|rollback\|active [--root DIR]` | 管理 adapter 版本目录与活动指针 `active.json`。 | 已实现 |
| `wukong detect [--json]` | 探测本机硬件指纹（系统、CPU、GPU、内存、磁盘）。 | 已实现（Linux 完整，macOS/Windows 待实机验证） |
| `wukong plan --catalog FILE [选项]` | 解析女娲目录，选择匹配构建，估算模型占用并推荐模型；支持 `--site`、`--model`、`--local-model`、`--disk-free`、`--profile`。 | 已实现（调推选型字段 `--tuning` 待实现） |
| `wukong tune <file.gguf> [选项]` | 读取事件/数据集，训练 LoRA adapter，输出候选 adapter 与训练清单。 | 未实现（计划见 `docs/tuning-plan.md`） |
| `wukong eval <file.gguf> [选项]` | 在调用方提供的 Golden Set 上评测候选与活动 adapter，输出 JSON 指标供门禁判定。 | 未实现（计划见 `docs/tuning-plan.md`） |

命令细节见对应文档：对话接口见[对话 API](chat-api.md)，硬件探测与目录格式见[硬件探测与选型](hardware-selection.md)；调推一体的需求、设计与计划见[需求](requirements.md)、[调推一体设计](tuning-design.md)、[调推一体工作计划](tuning-plan.md)。

## 本地引擎与模型获取

`wukong` 需要检测本机软硬件配置（系统、架构、算力卡与驱动、内存、显存、磁盘空间等），据此从女娲（`nuwa.ruyiai.dev`）下载最适合本机的 `wukong` 构建变体，并从 Hugging Face 及镜像站（`hf`、`hf-mirror`、`ms`）下载最适合的模型。

女娲目录中的构建与模型条目声明支持的架构、量化、后端、部分卸载和调推能力（LoRA、adapter 格式、显存需求等）；`wukong` 按硬件指纹选择匹配的调推一体版本。硬件或显存不足以训练时，仍可选择纯推理路径，或选择更小的模型/受限目标层，并向用户说明能力边界。

模型体积通常较大且下载耗时较长，用户也可能已经下载过模型。下载前先检测上述三个模型站点的速度，选择最合适的站点；然后在该站点上列出 `wukong` 在本机支持的模型，默认推荐最适合本机配置的模型。用户已手动下载某个模型时，支持用户直接选择本机模型。

## 调推一体约定

调推一体的产品约定：基座 GGUF 只读，微调产物是独立的 adapter（FP16/BF16），不把 LoRA 合并回低比特量化权重；数据来自真实任务执行与外部验证器（例如 ruyi 的 `verify`/`compile`/`run`）与测试结果，未验证的模型自产输出不进入训练；训练在空闲窗口独立进行，经固定评测集门禁后原子切换活动 adapter，失败保留旧版本并可回滚。引擎负责硬件探测、女娲目录选择与下载、调度策略、共享事件/数据集/adapter 清单、门禁与活动 adapter 的原子切换，以及推理、adapter 运行时、LoRA 训练、数据清理与评测执行。

调推策略采用两阶段后训练路线：先做基于验证通过样本与修复轨迹的 LoRA SFT，再以验证通过/失败对照对做 DPO（DPO 作为独立阶段在 SFT 闭环之后实现）。对稀疏 MoE 模型参考 SelfForge-35B 的 Targeted MoE LoRA 做法，冻结全部路由专家（及 Router、PLE 表等），只训练注意力、GatedDeltaNet、残差混合、共享专家等共享主干模块；通用能力回归和 Golden Set 门禁决定是否升级版本。共享状态目录默认使用 `$WUKONG_HOME/tuning/`（默认 Linux `$XDG_STATE_HOME/wukong` 或 `~/.local/state/wukong`），默认只对验证通过的轨迹保留完整训练文本、未验证交互只留哈希/元数据，默认保留 30 天或 2 GiB 事件上限，具体布局、默认保留期限与隐私策略见[调推一体设计 §2.3](tuning-design.md)。

### 已确认的产品决策（2026-12-16）

1. **首期目标模型**：以 Qwen3.5-0.8B 作反向对拍参照，Qwen3.8-27B `UD-IQ3_XXS`（10.9 GB）作为 24 GB 消费卡的首个正式调推目标；Qwen3.8-Flash-Next 作为架构适配与受限验证目标，不在 24 GB 上承诺常规全层训练。
2. **LoRA 目标策略**：
   - `qwen35`（Qwen3.8-27B 等）：默认 rank 8、alpha 16，目标为全注意力层的 Q/K/V/O 投影和 MLP 的 gate/up/down；GDN 投影通过配置开启。
   - `qwen4exp`（Qwen4-35B-A3B、Qwen3.8-Flash-Next）：参考 SelfForge-35B 的 Targeted MoE LoRA 做法，冻结全部路由专家（以及 Router、PLE 表、norm、embedding、lm_head 等），默认 rank 64、alpha 128、dropout 0.05，LoRA 只挂在共享主干模块上：注意力 Q/K/V/O，GDN 投影（in_proj_qkv、in_proj_z、in_proj_a、in_proj_b、out_proj、index_qk_proj、key_proj、value_proj），残差混合与块注入（input_mix_weight_up、input_mix_weight_down、block_inject_weight），以及共享专家 MLP（gate_proj、up_proj、down_proj、shared_expert_gate）。实现按 wukong GGUF 逻辑/物理张量映射表执行，见[调推一体设计 §4.5](tuning-design.md)。
   - 参考但不盲从：SelfForge-35B 公布的实验为冻结 256 路由专家、rank-64 LoRA、2 阶段 SFT+DPO，在 2×L40S 上以约 2 小时 24 分钟将 240 题 held-out CUDA kernel parity 从 174 提到 189；该结果是其作者基准，本项目的效果以调用方提供的 Golden Set 实测为准。
3. **两阶段后训练**：以参考 SelfForge 的做法为目标，支持 SFT 之后接 DPO（偏好对来自验证通过/失败对照）；DPO 作为独立阶段排在 SFT 闭环之后，不阻塞首期 LoRA SFT。
4. **调度与版本切换**：由 wukong 的调度逻辑主导触发、调度、门禁判定与活动 adapter 切换，`tune`/`eval` 与推理单模式串行；开发/CI 可直接调用 `wukong tune/eval/caps/adapter` 子命令。
5. **Adapter 格式**：采用 GGUF adapter 约定（与 llama.cpp 的 `general.type=adapter`、`adapter.type=lora`、`adapter.lora.alpha`、`<tensor>.lora_a/.lora_b` 约定对齐，wukong 增加基座哈希/架构/目标层等元数据），由 Zig/C 直接读写。
6. **Golden Set**：由调用方提供与维护；wukong `eval` 通过路径/外部接口消费，不在 wukong 内定义特定语言专用评测基准；本仓库仅保留通用内核/数值测试和最小冒烟回归。

## 能力范围

### 本期包含

| 能力 | 说明 |
| --- | --- |
| 推理 | 保持现有 GGUF 推理能力：Qwen3、Qwen3.5、Qwen4exp、Inkling 2 Mini 等；CPU 与 CUDA |
| Adapter 运行时 | 读取独立 GGUF adapter；在选定线性层执行基座旁路 `y = W_q x + scale·(x A)B`；无 adapter 或零 adapter 时与基座一致 |
| LoRA 微调 | 冻结量化基座，训练注意力、MLP、GDN 投影、共享专家等选定模块；AdamW（FP32 主权重/动量）、梯度检查点、分块融合交叉熵、梯度累积 |
| 反馈数据 | 追加型事件日志、验证结果关联、去重与质量过滤、成功样本、失败→修复轨迹、通过/失败对照对、锚点混入 |
| 评测与门禁 | 固定 Golden Set、候选与当前版本对比、格式/重复/回归检查、原子切换、回滚 |
| 自动化调度 | 空闲/样本量/时间触发；训练前释放或隔离推理显存；失败保留旧版本 |
| 女娲集成 | 机器可读能力声明（`wukong caps`）；构建/模型目录扩展；按硬件选择调推一体构建；adapter 清单与审计 |

### 明确不做 / 暂缓

- 不做全量参数微调、预训练或大模型从零训练；不引入辅助 BF16/FP16 基座副本作为默认路径。
- 不在推理请求中实时更新权重；版本升级是离线训练、离线评测后的受控切换。
- 不把 LoRA 合并回 `IQ3_XXS` 等低比特码本权重；如将来需要合并，必须显式走独立的高精度路径并在文档中单列。
- 不嵌入特定语言规则或编译器；需要验证时通过外部验证命令接口或调用方提供的结果数据。
- 不依赖 Python、PyTorch、SQLite 或外部训练框架；不要求云端训练服务。
- 不做无人审计的隐式数据收集；默认采集模式为 `verified`（仅验证通过的轨迹保留完整训练文本，未验证交互只保留哈希/元数据），数据留在本机并支持字段级脱敏、长度上限与保留策略配置。
- 不在消费级卡上承诺所有模型的全层微调；大模型（如 Qwen3.8-Flash-Next）在 24 GB 卡上需要主机卸载路径，训练成本单独评估。

## 目标模型与硬件档位

> 体积来自本机模型文件实测；训练显存目标在开发阶段通过基准测量校准。

| 模型 | GGUF 架构 | 量化与体积 | 定位 |
| --- | --- | --- | --- |
| Qwen3.5-0.8B | `qwen35` | Q8_0/IQ3_XXS，< 1 GB | 反向算子数值对拍、过拟合冒烟测试、CI 闭环 |
| Qwen3.8-27B | `qwen35` | `UD-IQ3_XXS` 10.9 GB | 24 GB 消费卡（如 RTX 4090D）首个正式调推目标；65 层中 16 层全注意力、49 层 GDN |
| Qwen4-35B-A3B | `qwen4exp` | `UD-IQ3_XXS` 28.7 GB（核心 17.2 GB + PLE 表 11.5 GB，PLE 在主机侧） | MoE 调推第一目标；24 GB 上需主机专家卸载/热专家缓存，空间紧 |
| Qwen3.8-Flash-Next | `qwen4exp` | `UD-IQ3_XXS` 83.6 GB（稀疏专家约 51 GB、PLE 表约 28.8 GB、稠密约 3.8 GB） | 架构上可支持 LoRA 微调；24 GB 上全层训练受主机卸载和 PCIe 带宽限制，建议大显存/多卡，或在 24 GB 上只做尾部层/非专家模块的小规模验证 |

Qwen3.8-Flash-Next 的结论：**可以做 LoRA 微调，但不是 24 GB 卡上的首期常规训练目标**。它的前向推理已经依赖主机专家缓存和 PLE 主机 mmap；训练需要额外的前向重算与反向专家读取，在 24 GB 上会非常慢且容易受 PCIe 限制。详细分析见[调推一体设计 § 模型支持与显存预算](tuning-design.md)。

Qwen4-35B-A3B 的 Targeted MoE LoRA 参考配置（SelfForge-35B 模式）：冻结全部 256 个路由专家、Router、PLE 表、norm 与输出头，仅训练 19 类共享主干模块的 rank-64 LoRA（alpha=128、dropout=0.05）；目标模块与 GGUF 张量名映射见[调推一体设计 §4.5](tuning-design.md)。这避免了小数据集下路由专家剧烈偏移导致通用能力退化，同时把 adapter 控制在可热切换的大小。

## 成功判据

1. wukong 能根据本机硬件从女娲目录选出并拉取带调推能力的 wukong 版本；`caps` 能力声明与实际二进制一致。
2. 在 RTX 4090D 24 GB 上，至少一个主力模型（首选 Qwen3.8-27B `UD-IQ3_XXS`）完成 LoRA 训练、候选评测与 adapter 切换，基座 GGUF 不被修改。
3. 自动闭环中，候选 adapter 只有在 Golden Set 提升且通用能力回归不退化时才被提升；失败自动丢弃并保留旧版本。
4. 训练/推理切换不破坏现有推理路径；无 adapter 时输出与当前版本一致，适配器切换失败可回滚。
5. 所有新增反向算子通过标量参照/有限差分对拍；量化基座与 adapter 的推理结果与训练定义一致。
6. 反馈数据可追溯：每条样本能关联到模型版本、adapter 版本、任务/请求和验证结果；无验证信号的数据不进入训练。

## 长期方向

- **长期演进（不阻塞首期）**：在 SFT + LoRA 闭环之后加入偏好优化（DPO，参考 SelfForge 的两阶段后训练）与可验证奖励优化（RLVR），仍以外部验证器和隐藏测试为客观信号；多 adapter 组合或按任务路由（例如语法/修复/性能 adapter）由调用方按任务选择；跨设备共享训练经验时由女娲或本地汇总脱敏后的验证数据，原始用户数据默认不出本机；将调推任务与推理请求统一到同一套审计与回放链路中。
- **运行形态**：第一期之后，`wukong` 计划像 llm.asm 一样直接运行在配备算力卡的本地硬件上：Ring 0 内核管理算力卡、内存、进程、IPC、TCP/IP 栈和资源隔离；Ring 3 的调推一体服务（推理与 LoRA 微调）对外提供通用 API。算力卡适配、算子优化、硬件编译打包以及构建与模型目录发布由女娲承担，`wukong` 不进入这一层。
