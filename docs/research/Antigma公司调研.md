# Antigma 公司调研（ante 背后的公司）

- 调研日期：2026-08-22。数据来源：antigma.ai 官网、ante.run 文档站全量页面、GitHub API（org/repos）、HuggingFace API、HN Algolia。未能核实项见文末清单。

---

## ① 公司基本面

| 项 | 值 |
|---|---|
| 公司 | Antigma Labs, Inc.（美国，官网 antigma.ai） |
| GitHub org | AntigmaLabs（创建 2024-06-22），自述使命 "building substrate for self-organizing intelligence" |
| 公开仓库 | 6 个：ante（1,831★）、nanochat-rs（86★）、mcp-sdk（68★）、ante-obsidian（7★）、tensorzero fork（5★）、ante-sdk（0★） |
| 团队规模 | 未知（公开信息中仅见单一作者署名风格，但为注册公司行为） |
| 迭代节奏 | ante 从 2025-12 创建到 2026-08-20 已发 v0.preview.86，几乎逐日发版 |

**公司轨迹**（博客 + 仓库考古）：2024 年发加密货币与"主权计算"主题文章（"The Crypto Way"、"Sovereign Compute and Network State Second Amendment of the AI Era"）→ 2025 年中做神经细胞自动机（NCA）研究 demo → 2025-11 建 nanochat-rs（纯 Rust 从零训练小 GPT"认知核"，HF 上有 Antigma/nanochat-d32）→ 2025-12 建 ante 仓库 → 2026-03-31 选在 Anthropic 开源 Claude Code 同日发布 ante → 2026-08-10 HN Show HN（169 分）。即：**一家从加密/主权计算意识形态起家、经小模型研究转向 coding agent 的公司**，ante 是其第一个有用户的产品。

## ② 方向：开源 agent 端 + 商业云控制面

**产品叙事**（官网原文）："Self-contained agents that self-organize"、"AI-native, cloud-native, local-first agent runtime"、"cellular-native agents: lightweight enough to run by the thousands"。营销三板斧：资源效率（自称 7× 内存 / 9× CPU / 5× IO 优于 Claude Code）、公开可复现评测（antigma.ai/eval，Terminal-Bench 2.1 榜单 82.7%）、研究型博客（harness-matters、短 prompt 对小模型无影响的 A/B）。

两个产品分工明确：

| 产品 | 性质 | 定位 |
|---|---|---|
| **ante** | 开源免费（Apache-2.0，Rust 单二进制 ~15MB） | 终端 coding agent 端：本地模型（托管 llama.cpp）/ BYOK / 第三方 coding 订阅（阿里云、z.ai、MiniMax、Kimi 等）全支持，"no accounts, no internet" |
| **Antix** | 商业产品（portal.antigma.ai + antix.antigma.ai） | "LLM Proxy, Identity Provider, and Organization Manager"——团队协作后端/控制面 |

## ③ 商业模式与盈利点

Antix 是变现核心，三个盈利点：

1. **LLM 网关流量**：Antix 同时说 OpenAI Chat Completions / OpenAI Responses / Anthropic Messages / Gemini 原生四种协议，任何 SDK 一行配置接入；发 `sk-antix-` 虚拟密钥（硬预算、原子预扣费、402 拒绝超支）。BYOK 模式文档明确写 "routes and meters **without re-billing**"——反向说明**非 BYOK 流量由 Antix 供给并计费**，即转售模型访问收取差价/加价。
2. **团队治理 SaaS**：组织 / RBAC（admin/member）/ 预算密钥 / 花费归因与分析面板；portal 有订阅登录体系（文档含 Subscription Login 页，价格表未公开）。
3. **企业对本地 agent 的控制面**：`ante` 端 `/connect` 即把本地 agent 注册进 Antix（PKCE 认证、逐 prompt 归因、可撤销）——把员工机器上跑的开源 ante 收编进企业治理。

**数据政策**（与 wukong 直接相关的对照）：Antix **持久化每一次代理调用的请求与响应体**（用于成本归因与管理分析，明确说"这是部署决定而非可选开关"，无一键脱敏）；同时明确承诺 "**No model training. Traffic through Antix is never used to train Antigma models**"。

**模式总结**：典型"开源楔子 + 云控制面变现"。与 Refact（本地起家、押云订阅而死）的对照很有信息量：Antigma 把开源端的"本地优先/无账号"与商业端的"流量过我的云"拆成两个产品，端侧口碑与云侧收入互不侵蚀——但两者主张存在张力（ante 卖"数据不出设备"，Antix 却要求企业流量全量过云并落盘）。

## ④ 与 wukong 的对比（关键结论）

1. **数据飞轮：结构性空位，且对方已书面放弃**。ante 端无轨迹→微调闭环（HF org 0 数据集、0 自有微调模型，19 个模型全是别人权重的 GGUF 策展）；Antix 云端有全量轨迹（连请求响应体都存）但**书面承诺永不用于训练**——它转售别人的模型，没有自有模型可训，用流量训练反而破坏其"诚实网关"卖点。wukong 的"使用数据回流用户本地模型"与它的"数据向上集中到控制面、永不训练"是**镜像相反的数据流向**。
2. **长线意图值得警惕但不构成闭环**：nanochat-rs（自研认知核）+ fork TensorZero（2026-01，仅 fork 无公开集成）说明其在关注推理网关与优化闭环方向，若哪天把 Antix 存量轨迹接进自研模型训练，就是走了 wukong 的路——目前没有。
3. **可借鉴**：公开可复现评测作为营销（ante-harbor 评测管道 + 逐版本 CHANGELOG 记录改进）；逐日发版的节奏；"开源端 + 变现端拆分"避免 Refact 式主张背离。
4. **对 wukong 定位的印证**：Antigma 的存在证明"Rust 单二进制 + 托管 llama.cpp + 本地优先"生态位有市场（HN 169 分、8 个月 1.8k★），也证明该生态位的公司化玩家把变现放在云网关——**"数据不出域 + 数据回流自有模型"这条路留给了 wukong**。

## 未能验证清单

1. 融资信息（需登录的商业数据库，未查）；团队规模。
2. Antix 具体定价（pricing 页 404，文档无价格表；Subscription Login 页正文抓取为空）。
3. Antix 非 BYOK 流量的实际加价率（文档只写 BYOK 不重新计费，正向计费规则未公开）。
4. "7×内存/9×CPU/5×IO"为官方自述 Docker 对比，未见第三方复核。
