# 面向 LLM 与智能体的 RL 训练框架——现状（截至 2026 年 8 月 22 日）

## 1. verl（volcengine/verl → **verl-project/verl**）
- **状态：** ★ 23.1k · 4.4k fork · 90 watch · Apache-2.0 · **非常活跃**（2,914 个 commit）。2026 年 1 月从 `volcengine` 迁移到 `verl-project` 组织。由字节跳动 Seed 团队发起，社区维护。
- **2026 年动态：** verl-vla（2026-08）、VeRL-Tinker（2026-08）、VeRL-Omni v0.2（2026-08）、RL-Insight（2026-07）、uni-agent（2026-05）、GTC26 演讲（2026-03）、v0.6+ 引擎发布。
- **带环境/工具 rollout 的多轮智能体 RL：** ✅ 支持——*"Multi-turn with tool calling"*（agent_loop_get_started）、Multi-Turn Rollout Support、Search Tool Integration，以及 **Sandbox Fusion**（代码沙箱）集成。`uni-agent` 是基于 verl 构建的统一智能体框架；`verl-recipe` 包含 ReTool（代码沙箱数学）。通过 `fully_async_policy` / `transfer_queue` 实验性模块支持异步。
- **GPU 要求：** 快速上手明确要求**"至少 24 GB HBM 的 GPU"**，并在**单节点**上运行 `Qwen2.5-0.5B` PPO（`trainer.n_gpus_per_node=1`）；文档给出了 HBM < 32GB 的省显存技巧。LoRA RL + FSDP2 CPU-offload 可进一步降低显存 → **单张 24GB GPU 上跑 1.5B–8B 有文档支持/可行**。
- 后端：FSDP/FSDP2/Megatron（训练）· vLLM/SGLang/HF（rollout）。

## 2. slime（THUDM/slime）
- **状态：** ★ 8.2k · 1.2k fork · Apache-2.0 · **2026 年活跃**（1,608 个 commit）。GLM-4.5/4.6/4.7/5/5.1/5.2 背后的 RL 框架；支持 Qwen3.x、DeepSeek V3/R1、Llama 3。基于 **Megatron + SGLang**。
- **Agentic RL / 真实环境：** ✅ 支持——多智能体示例、search-R1、**全异步 rollout**，以及端到端**带沙箱工具使用 + 基于测试奖励的编码智能体 RL**。支持外部 rollout 引擎、面向多轮/agentic 负载的 PD 分离、会话亲和路由、增量权重同步。衍生出生态（Dressage、Miles、vime、Relax、qqr、ART 等）。
- **GPU：** 为大规模 Megatron 训练（多 GPU）设计；**没有单张 24GB 的支持文档**——不适合单张消费级 GPU。

## 3. AReaL（inclusionAI/AReaL → **areal-project/AReaL**）
- **状态：** ★ 5.7k · 580 fork · Apache-2.0 · **2026 年非常活跃**（1,031 个 commit；AReaL **2.0 微服务架构** 2026-07，每周小版本发布）。最初来自清华 IIIS + 蚂蚁集团。
- **异步 / agentic RL：** ✅ 支持——基于**完全异步**范式构建；通过换 `base_url` 实现黑盒智能体 RL（OpenClaw、Hermes 在线 RL 循环、端到端 SWE、搜索智能体、工具集成推理、OpenAI Agents 与 CAMEL-AI 集成、NVIDIA Scaffoldings）。
- **小模型 / 单 GPU：** ✅ 支持——v0.1 复现了 **1.5B 和 7B** LRM；快速上手在单节点跑 Qwen2-1.5B；支持 LoRA；有用于原型验证的 "AReaL-lite"。

## 4. SkyRL（novasky-ai/skyrl → **NovaSky-AI/SkyRL**）
- **状态：** ★ 2.2k · 406 fork · Apache-2.0 · **2026 年活跃**（v0.3.0 2026-07、Harbor 终端智能体集成 2026-02、Tinker-API 后端 2026-02、SF 线下聚会 2026-08）。伯克利 Sky Computing Lab + Anyscale。
- **异步 / 真实环境 rollout：** ✅ 支持——多轮工具使用与长程真实环境任务（SWE-Bench）、通过 Harbor 接入终端智能体、**飞行中更新权重的全异步 RL**（文档）。组件：`skyrl-train`、`skyrl-tx`（Tinker 后端）、`skyrl-agent`、`skyrl-gym`。
- **小模型：** SkyRL-SQL-**7B**、Sky-T1-7B（SkyThought）、vLLM 原生 RL API；虽为 GPU 集群设计，但对小模型实用。

## 5. agent-lightning（microsoft/agent-lightning）
- **状态：** ★ 17.6k · 1.6k fork · MIT · **2026 年非常活跃**——**v1.0 重构（2026-08）**：约 3,500 行的 harnessed-agentic-RL 框架（Trainer = verl+vLLM、API Gateway、Rollout Controller；原生 Kubernetes；异步训练）。技术报告 arXiv:2608.17528。
- **异步 / 真实环境：** ✅ 支持——智能体带着**真实 harness 零代码改动**运行，可以是本地进程或 K8s Job；工具/上下文/环境保持在环内。
- **小模型 / 单 GPU：** ✅ 支持——Calc-X 示例*"只需一块 GPU"*；端到端 **Qwen3.5-9B** 编码智能体 RL（SWE-bench 41.8%→56.4%，6K 样本）。对小模型继承 verl 的 24GB 单 GPU 底线。

## 6. OpenRLHF（OpenRLHF/OpenRLHF）
- **状态：** ★ 9.9k · 1k fork · Apache-2.0 · **2026 年活跃**（v0.10 2026-04：VLM RLHF + **Multi-Turn VLM RL**；ProRL V2 1.5B，2026-02）。Ray + vLLM + DeepSpeed；首个开源的基于智能体范式的 RLHF 框架。
- **多轮智能体 / 异步：** ✅ 支持——统一 SingleTurn/MultiTurn 执行器、通过 OpenAI Agent Server 接外部环境、**异步智能体 RLHF**（`--train.async_enable` + `--train.agent_func_path`）。
- **小模型 / 有限硬件：** ✅ 支持——在小模型上复现 DeepSeek-R1、1.5B（ProRL V2）、7B 示例、LoRA/QLoRA、Hybrid-Engine 混部（"在有限硬件上做完整 RLHF"）。

## 7. HuggingFace TRL — GRPOTrainer
- **状态：** ★ 约 10k+（规模大、使用广）· Apache-2.0 · **2026 年活跃**（DistillationTrainer 已稳定；新的异步 agentic 特性）。基于 Accelerate，单 GPU → 多节点（DDP/DeepSpeed/FSDP）、PEFT LoRA/QLoRA、Unsloth、vLLM 后端。
- **多轮 agentic RL：** ✅ **支持。** `GRPOTrainer` 支持多轮训练（工具调用解析、保留前缀的聊天模板、环境重置接口）。较新：**`AsyncGRPOTrainer`**（`trl.experimental.async_grpo`），通过异步 rollout worker 用**真实 harness（opencode）**与**沙箱（HF Sandbox、Docker、本地子进程）**做 agentic RL——即真正的真实环境异步 rollout。
- **小模型 / 单张 24GB：** ✅ 支持——0.5B 快速上手示例；这里是消费级 GPU 最友好的选项。

## 8. ROLL（inclusionAI/roll → 实为 **alibaba/ROLL**）
- **状态：** `inclusionAI/roll` **404（已不存在）**。真实仓库是 **`alibaba/ROLL`**（阿里淘宝天猫 + 阿里 AI Engine 团队），Apache-2.0。star 数无法获取（抓取超时），但 **2026 年非常活跃**（RollArt **OSDI'26** 论文 2026-06、Qwen3.5 dense/MoE 支持 2026-06、FSDP2 + Megatron-LoRA + Qwen3-Omni 2026-02、ROME agentic 模型 2026-01）。
- **异步 / agentic / 真实环境：** ✅ 支持——多轮工具使用 agentic RL、环境级**异步并行 rollout**、异步训练、线程化环境扩展、TrajectoryWise（StarPO）与 StepWise（GiGPO）范式。
- **GPU：** 多角色 Ray + Megatron-Core/SGLang/vLLM；有 0.5B agentic 示例和 LoRA，但本质是**大规模**扩展库（80GB Qwen3.5 配置）——不是以单张 24GB 为主要目标的工具。

## 9. rllm（Agentica/rllm → **rllm-org/rllm**）
- **状态：** `agentica-project/rllm` 已**归档**（★ 410 · 34 fork · 1,203 个 commit），迁移到 **`rllm-org/rllm`**——**2026 年活跃**：全异步 RL 配方（2026-02）、FinQA-4B（2026-02）、on-policy 蒸馏 + 实时 rLLM UI（2026-03）、SDK（2025-12）。
- **异步 / 真实环境：** ✅ 支持——*"Agentic RL on any harness, with any backend, on any benchmark"*：10+ CLI harness（Claude Code、Codex、opencode…）、任意沙箱（Docker、Daytona、Modal、本地）带 warm-pool/快照、60+ 基准、GRPO/REINFORCE/RLOO/SFT/OPD。
- **小模型 / 单机：** ✅ 支持——经过实战检验的 DeepScaleR-1.5B、DeepCoder-14B、FinQA-4B；三种训练后端，包括**`tinker`（单机）**与 `verl`（多 GPU）——一个参数切换。

## 10. RAGEN（ZihanWang314/ragen → **mll-lab-nu/RAGEN**）
- **状态：** ★ 2.8k · 227 fork · MIT · **2026 年活跃**——**RAGEN-2（2026 年 3 月 12 日）**：推理坍塌诊断 + SNR 自适应过滤；v2 论文 arXiv:2604.06268。基于 verl 子模块构建。
- **多轮智能体 RL / 环境：** ✅ 支持——**StarPO**（State-Thinking-Action-Reward Policy Optimization）、轨迹级 + 按轮级、**10 个内置交互环境**（Sokoban、FrozenLake、WebShop、DeepCoder、SearchQA、Lean、Bandit、Countdown、MetaMathQA、Sudoku）、Gym 兼容的自定义环境。
- **异步说明：** **异步 rollout 引擎在规划中**（截至 2026-03）——当前环境交互每轮是同步的。
- **GPU：** 小模型（1.5B 级）可通过 verl 技术栈运行。

---

## 关键横切答案

**哪些支持在单张 24GB GPU 上训练 1.5B–8B？**
- **有文档/支持：** verl（快速上手明确 24GB HBM 底线）、**AReaL**（1.5B/7B + lite）、**agent-lightning**（Calc-X = 1 块 GPU）、**OpenRLHF**（1.5B + LoRA）、**TRL GRPOTrainer**（0.5B + LoRA/QLoRA/Unsloth）、**rllm**（通过单机 `tinker` 后端跑 1.5B/4B）、**RAGEN**（通过 verl 跑 1.5B）、**SkyRL**（7B 模型，实用）。
- **可行但非目标场景：** ROLL（有 0.5B 示例/LoRA，但为大集群而生）、slime（仅 Megatron，面向多 GPU）。

**哪些支持训练期间的异步 / 真实环境（沙箱/终端）rollout？**
- ✅ **除 RAGEN 外全部**有一流的异步或真实环境 rollout 支持：**verl**（sandbox fusion、uni-agent）、**slime**（全异步 + 沙箱 SWE）、**AReaL**（设计即全异步、黑盒智能体）、**SkyRL**（终端/Harbor + 飞行中权重更新）、**agent-lightning**（真实 harness + K8s）、**OpenRLHF**（异步智能体 RLHF + 外部环境）、**TRL**（AsyncGRPOTrainer 带 opencode/HF 沙箱）、**ROLL**（异步 rollout/训练 + 工具使用）、**rllm**（任意 harness/沙箱、异步）。**RAGEN** 规划了异步，但当前版本每轮是同步的。

**哪些 2026 年仍在积极开发？**
- **全部 10 个**——但高速的尤是：verl、slime、AReaL（2.0）、SkyRL（v0.3）、agent-lightning（v1.0）、OpenRLHF（v0.10）、TRL、ROLL、rllm（新组织）。RAGEN 活跃但节奏较慢（2026 年一次大版本）。

**发现的组织/URL 更正：** verl → `verl-project/verl`；AReaL → `areal-project/AReaL`；SkyRL → `NovaSky-AI/SkyRL`；ROLL → `alibaba/ROLL`（inclusionAI/roll 已死）；rllm → `rllm-org/rllm`（agentica-project 已归档）；RAGEN → `mll-lab-nu/RAGEN`。

## 来源
- https://github.com/verl-project/verl
- https://verl.readthedocs.io/en/latest/start/quickstart.html
- https://verl.readthedocs.io/en/latest/start/install.html
- https://github.com/THUDM/slime
- https://github.com/areal-project/AReaL
- https://github.com/NovaSky-AI/SkyRL
- https://github.com/microsoft/agent-lightning
- https://github.com/OpenRLHF/OpenRLHF
- https://github.com/huggingface/trl
- https://raw.githubusercontent.com/huggingface/trl/main/README.md
- https://github.com/alibaba/ROLL（原始 README：https://raw.githubusercontent.com/alibaba/ROLL/main/README.md）
- https://github.com/agentica-project/rllm（已归档）/ https://raw.githubusercontent.com/rllm-org/rllm/main/README.md（新组织）
- https://github.com/mll-lab-nu/RAGEN
- 对 huggingface/trl 的 Sourcegraph 代码搜索（GRPOTrainer + trl.experimental.async_grpo）
