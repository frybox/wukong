# 智能体训练环境与评测 harness——2025–2026 全景

**调研方法说明：** 所有内容均通过 GitHub API（仓库 + 搜索）、`raw.githubusercontent.com`、HuggingFace 和 Sourcegraph 直接验证。下列每个条目都对照了实时 GitHub API 记录（许可证、描述、stars、时间戳），除非显式标注"未验证"。除特别说明外，全部开源且可自托管（基于 Docker/VM）。

---

## 1. Terminal-Bench 生态（现属 `harbor-framework` 组织；站点：tbench.ai）

Terminal-Bench——终端/CLI 智能体基准——已重组到 **Harbor** 之下（同一团队，现已将 harness 商业化）。这是 2025–2026 年"终端智能体评测 + RL"最活跃的领域。

| 项目 | GitHub | 提供什么 | 许可证 | 可自托管做训练数据？ |
|---|---|---|---|---|
| **Terminal-Bench 1**（原版） | github.com/harbor-framework/terminal-bench-1 | LLM 在复杂终端任务上的基准；约 250+ 个基于 Docker 的任务，带评分检查 | Apache-2.0 | ✅ 可以——Docker，完全本地 |
| **Terminal-Bench 2 / 2.1** | github.com/harbor-framework/terminal-bench-2 · …/terminal-bench-2-1 | 更难的长程终端任务（TB2、TB2.1，2025–2026） | Apache-2.0 | ✅ 可以 |
| **Terminal-Bench-Science** | github.com/harbor-framework/terminal-bench-science | 终端中的科研工作流任务 | Apache-2.0 | ✅ 可以 |
| **Harbor**（harness / "terminal-bench harness"） | github.com/harbor-framework/harbor | 评测**并改进**智能体的框架；运行 TB，支持 RL rollout（话题：`evals`、`rl-environments`、`terminal-bench`）；还托管数据集 hub（hub.harborframework.com） | Apache-2.0 | ✅ 可以——这就是你要自托管来运行智能体并收集轨迹的框架 |
| **Meta-Harness** | github.com/stanford-iris-lab/meta-harness-tbench2-artifact | 通过改进 harness 在 TB 2.0 上拿到 76.4%（斯坦福 IRIS） | 未列出 | ✅ 可以 |
| **terminal-bench-rl** | github.com/Danau5tin/terminal-bench-rl | 面向终端/编码智能体的 GRPO RL 训练（可扩展到 32×H100）；TB 榜单上最强的开源 Qwen3 智能体 | 未列出 | ✅ 可以（训练代码） |
| **Agentic Harness Engineering (AHE)** | github.com/china-qijizhifeng/agentic-harness-engineering | 可观测性驱动的自动 harness 进化；TB2 上 84.7%；可迁移到 SWE-bench-Verified | MIT | ✅ 可以 |

Harbor 实质上是 2026 年代的终端智能体"**环境即产品**"——harness + RL 环境 + 托管数据集 hub，以 Apache-2.0 开源。

---

## 2. SWE-bench 家族（SWE-bench 组织）

| 项目 | GitHub | 提供什么 | 许可证 | 可自托管？ |
|---|---|---|---|---|
| **SWE-bench（+ Verified）** | github.com/SWE-bench/SWE-bench | 权威的真实 GitHub issue SWE 评测；含 **SWE-bench Verified** 子集（500 个人工验证任务）；harness + 评分脚本；数据集在 HuggingFace | MIT | ✅ 可以——Docker；Verified 集是 RL 奖励的标准 |
| **SWE-bench Multimodal (SWE-bench-M)** | github.com/SWE-bench/swe-bench-multimodal-tasks（任务仓库，2026）；数据集在 HF | SWE-bench 的多模态扩展（GUI/截图 bug） | 仓库无许可证（数据集在 HF） | ✅ 可以 |
| **SWE-smith** | github.com/SWE-bench/SWE-smith | [NeurIPS'25] **合成数据生成器**，把任意仓库大规模转成 SWE 任务（为 SWE 智能体扩展训练数据） | MIT | ✅ 可以——直接用于本地生成训练数据 |

---

## 3. RL 训练环境 / "gym"

| 项目 | GitHub | 提供什么 | 许可证 | 可自托管？ |
|---|---|---|---|---|
| **SWE-Gym** | github.com/SWE-Gym/SWE-Gym | [ICML'25] 用 RL 训练 SWE 智能体**和验证器**；环境 + 验证器奖励建立在 SWE-bench 式任务上 | Apache-2.0 | ✅ 可以 |
| **R2E-Gym** | github.com/R2E-Gym/R2E-Gym | [COLM'25] 面向开源权重 SWE 智能体扩展的**程序化环境生成 + 混合验证器**（基于 R2E 构建的 RL 环境） | Apache-2.0 | ✅ 可以——核心目的就是本地生成训练环境/数据 |
| **R2E**（基座） | github.com/r2e-project/r2e | [ICML'24] 把**任意 GitHub 仓库**变成带等价性测试的编程智能体环境；基于 Docker | MIT | ✅ 可以——专为本地"仓库→环境"生成设计 |
| **AgentGym** | github.com/WooooDyy/AgentGym | [ACL'25] 多环境智能体训练/评测框架 + AgentEvol 算法 | MIT | ✅ 可以 |
| **AgentGym-RL** | github.com/WooooDyy/AgentGym-RL | 面向长程决策的多轮 RL | MIT | ✅ 可以 |
| **SWE-RL**（Meta FAIR） | github.com/facebookresearch/swe-rl | [NeurIPS'25] 在开源软件演化上做 RL；GRPO + SWE 式测试奖励（开源权重训练） | Other（Meta 社区许可证） | ✅ 可以（代码已发布） |

---

## 4. 更广的智能体基准（Web / OS / 企业）

| 项目 | GitHub | 提供什么 | 许可证 | 可自托管？ |
|---|---|---|---|---|
| **TheAgentCompany** | github.com/TheAgentCompany/TheAgentCompany | 在**模拟软件公司**内做任务的基准（多步企业工作） | MIT | ✅ 可以 |
| **GAIA** | 数据集：huggingface.co/datasets/gaia-benchmark/GAIA；论文 arXiv:2311.12983（也在 microsoft/autogen agbench 中实现） | 通用 AI 助手基准（466 道多步推理 + 工具使用题） | 数据集 CC-BY-4.0 | ✅ 可以（有评分代码；需 HF 认证） |
| **OSWorld** | github.com/xlang-ai/OSWorld | [NeurIPS'24] 真实 OS/计算机任务上的多模态智能体 | Apache-2.0 | ✅ 可以（基于 VM） |
| **WebArena** | github.com/web-arena-x/webarena | 面向自主智能体的现实自托管 Web 环境 | Apache-2.0 | ✅ 可以（Docker 应用） |

**Devin 式评测：** Cognition 不公开 Devin 的内部评测 harness。公开替代品有：SWE-bench/Verified（见上）、**DevBench**（github.com/SALT-NLP/DevBench，全栈开发任务）、**SWE-Lancer**（OpenAI，自由职业 SWE 任务，数据在 HF）和 TheAgentCompany。需要说明：DevBench/SWE-Lancer 未重新对照 GitHub API 验证。

---

## 5. 面向本地模型 agentic 任务的评测 harness

| 项目 | GitHub | 提供什么 | 许可证 | 可自托管？ |
|---|---|---|---|---|
| **lm-evaluation-harness** | github.com/EleutherAI/lm-evaluation-harness | 事实标准的静态 LLM 评测 harness（13.7k★）。**原生不支持 agentic**——它是 few-shot/静态框架；agentic 任务通常靠外部代码接入 | MIT | ✅ 可以 |
| **HELM** | github.com/stanford-crfm/helm | 斯坦福 CRFM 的整体性、可复现评测框架（LLM + 多模态） | Apache-2.0 | ✅ 可以 |
| **lighteval** | github.com/huggingface/lighteval | HF 的"一体化"评测工具集（1000+ 任务）；支持 **inspect-ai 作为后端**（由此获得 agentic/工具使用评测能力） | MIT | ✅ 可以 |
| **inspect_ai**（英国 AISI） | github.com/UKGovernmentBEIS/inspect_ai | 为工具使用/agentic 基准设计的 agentic 评测框架——想对本地模型做原生智能体循环评测就选它 | Apache-2.0 | ✅ 可以 |
| **OpenHands** | github.com/All-Hands-AI/OpenHands | 开源编码智能体平台，自带评测 harness（SWE-bench 等） | MIT | ✅ 可以 |
| **evaluation-guidebook** | github.com/huggingface/evaluation-guidebook | HF 评测团队的 LLM 评测实践指南（含 agentic） | Other | ✅ 可以（文档） |

---

## 6. 2026 年代的"环境即产品"（专为智能体训练 / RL rollout 而建的沙箱）

| 项目 | GitHub / 站点 | 提供什么 | 许可证 | 可自托管？ |
|---|---|---|---|---|
| **E2B** | github.com/e2b-dev · e2b.dev | 面向智能体、代码解释器、computer-use 的云**AI 沙箱**（Firecracker microVM），以及**数万个并发沙箱用于 RL rollout/奖励评估**；被 HF（Open R1）、Manus、Perplexity 使用；2100 万美元 A 轮 | SDK Apache-2.0；云为商业服务（有 BYOC/本地部署） | ✅ 部分——开源 SDK，有自托管/BYOC 选项 |
| **Arc Intelligence — ATLAS** | github.com/Arc-Computer/ATLAS（docs.arc.computer） | **Atlas SDK**（包装智能体系统，采集"学生→教师→结果"遥测）+ **Atlas Core**（用 GKD/GRPO 从真实智能体工作流离线训练）——产品化的"从你自己的智能体运行中学习"闭环；HF 上有 ATLAS-8B 模型；arXiv 2511.01093 | Apache-2.0 | ✅ 可以 |
| **Harbor**（见 §1） | harborframework.com · github.com/harbor-framework/harbor | 终端智能体评测 + RL 环境 + 数据集 hub | Apache-2.0 | ✅ 可以 |
| **OpenAI Codex sandbox** | （云 API；codex 沙箱） | 面向编码智能体的商业云沙箱/执行环境 | 闭源 API | ❌ 不行（云） |

**Internal.io / Atlas——无法验证。** `internal.io`、`internal.com` 和 `internal.ai` 从本环境不可达（TLS/证书错误），`getinternal.com` 是待售的停放域名。如果"Internal"是一家拿了融资的"智能体操作系统/工作区"创业公司，其站点无法访问以确认。**这个领域中与 "atlas" 最接近的已验证匹配是 Arc Intelligence 的 ATLAS**（见上）。我建议把"Internal"当作未验证而非已确认。

---

## 7. 针对本场景的结论（自托管生成训练数据）

- **从你自己的环境生成终端/CLI 训练数据的最佳选择：** Harbor（harbor-framework/harbor）+ Terminal-Bench 2/2.1，加上 RL/训练侧的 terminal-bench-rl / AHE。全部 Apache-2.0，完全本地。
- **大规模"代码仓库→任务合成"的最佳选择：** R2E（任意 GitHub 仓库→环境）、SWE-smith（SWE 任务）、R2E-Gym（程序化环境 + 混合验证器）、SWE-Gym（环境 + 验证器训练）。
- **本地模型最佳 agentic 评测 harness：** inspect_ai（原生智能体循环）或 lighteval（带 inspect 后端）；lm-eval-harness 和 HELM 以静态为主。
- **"环境即产品"观察名单：** E2B（基础设施/rollout）、Arc ATLAS（从你自己的智能体工作流中学习）、Harbor（终端）。

上面所有宽松许可证（MIT/Apache-2.0）的代码库都可以克隆到本地运行，让**你自己的智能体**执行任务并导出轨迹用于 RL/SFT——这正是 SWE-Gym、R2E-Gym 和 ATLAS 的设计目的。

## 来源
- https://api.github.com/repos/SWE-bench/SWE-bench（MIT、Verified/描述）
- https://api.github.com/search/repositories?q=terminal-bench（harbor-framework 生态、许可证、stars）
- https://api.github.com/repos/SWE-Gym/SWE-Gym（Apache-2.0、ICML'25）
- https://api.github.com/repos/SWE-bench/SWE-smith（MIT、NeurIPS'25）
- https://api.github.com/repos/TheAgentCompany/TheAgentCompany（MIT）
- https://api.github.com/search/repositories?q=r2e-gym（R2E-Gym/R2E-Gym、Apache-2.0、COLM'25）
- https://raw.githubusercontent.com/r2e-project/r2e/main/README.md（R2E、MIT、ICML'24）
- https://api.github.com/repos/WooooDyy/AgentGym（MIT、ACL'25）
- https://api.github.com/search/repositories?q=AgentGym+agent+training（AgentGym-RL、MIT）
- https://api.github.com/search/repositories?q=swe-rl+reinforcement+learning（facebookresearch/swe-rl、NeurIPS'25）
- https://api.github.com/repos/xlang-ai/OSWorld（Apache-2.0）
- https://api.github.com/repos/web-arena-x/webarena（Apache-2.0）
- https://api.github.com/repos/EleutherAI/lm-evaluation-harness（MIT）
- https://api.github.com/repos/stanford-crfm/helm（Apache-2.0）
- https://api.github.com/search/repositories?q=lighteval+org:huggingface（lighteval、MIT）+ https://raw.githubusercontent.com/huggingface/lighteval/main/README.md
- https://sourcegraph.com（确认 inspect_ai 仓库：github.com/UKGovernmentBEIS/inspect_ai）
- https://api.github.com/repos/SWE-bench/swe-bench-multimodal-tasks（SWE-bench Multimodal 任务仓库）
- https://e2b.dev（E2B 沙箱/RL 产品信息、2100 万美元 A 轮）
- https://sourcegraph.com（Arc-Computer/ATLAS README + Apache-2.0 LICENSE）
- https://sourcegraph.com（通过 microsoft/autogen agbench 确认 GAIA 基准；arXiv 2311.12983）
- https://api.github.com/search/repositories?q=OpenHands+agent+platform（OpenHands 组织/agent-canvas）
- https://api.github.com/search/repositories?q=user:All-Hands-AI（OpenHands 组织仓库）
- https://getinternal.com（已停放——internal.io/internal.com 不可达：TLS 错误）
