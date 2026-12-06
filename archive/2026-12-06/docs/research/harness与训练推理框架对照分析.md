# harness 与训练推理框架对照分析（产品方向与技术选型复盘）

- **调研日期**：2026-08-21
- **调研对象**：`~/research/harness/`（codex / grok-build / crush / zeroclaw / zerostack / deepseek-harness / fx / opencode / pi / pz / subzeroclaw，共 11 个本地仓库）+ `~/research/trainfer/`（burn / llama.cpp / llamafile / llm.c / llm.zig，共 5 个），全部基于本地源码实读，非 README 转述。
- **回答两个问题**：①结合竞品实况，wukong 更好的产品方向是什么；②技术选型应如何修订。
- **配套文档**：`产品方向.md`、`架构设计.md`、`需求.md`、`轻量级-tui-agent-harness-开源调研.md`（后文简称"网络调研"）。

---

## 一、harness 侧事实（本地源码实读）

### 梯队 1：大厂全功能 agent

| 项目 | 语言 | 规模证据 | bash/执行层做法 | 沙箱 | 嵌入面 |
|---|---|---|---|---|---|
| codex | Rust | ~95 crates；**直接依赖 v8 crate + deno_core_icudata**（单体数百 MB 的直接元凶）；rustls+native-tls 双栈 | `core/src/shell.rs` 拼装 `bash/zsh -lc`；`shell_snapshot.rs` 私有会话状态；`unified_exec` 本地/远程进程同构抽象 + head-tail 截断 | bwrap + landlock(legacy) + seccomp 网络代理 + Seatbelt + Windows 沙箱，三平台矩阵最全 | app-server（JSON-RPC，VSCode 用）/ exec（JSONL）/ exec-server（ws+Noise），多套私有协议并存 |
| grok-build | Rust | ~92 crates；resvg/pdf/pptx/音视频渲染全家桶 + jemalloc + OTLP | `shell_state.rs` 捕获回放模拟 cwd/env；pre_exec 装子进程断网 seccomp；`xai_tty_utils::ProcessGroup` 整组超时击杀；PipeReader 排干 + UTF-8 边界截断 | nono（Landlock/Seatbelt）+ per-subprocess seccomp 断网；沙箱生效时 bash 自动放行 | ACP 一等公民 + MCP；**全部 path 依赖，不可作库嵌入**；monorepo 同步快照式开源 |
| crush | Go | ~75 direct deps；纯 Go 无 cgo | **无 bash 包装**：内嵌 mvdan.cc/sh 解释器 + 内建 coreutils/jq | **基本没有 OS 级沙箱**，靠 permission 白名单 | `crush server` 自研 TCP/unix 协议；Go `internal/` 限制不可复用为库 |

**共同结构性弱点**（= 产品机会来源）：
1. 体积/依赖爆炸（codex 嵌 V8；grok 嵌渲染全家桶；均无意做小）。
2. **bash 包装层全部私有且不透明**：codex `shell_snapshot` / grok `shell_state` / crush 内嵌解释器——各造一套、与真实 shell 有偏差、不可互换复用、都不外供。
3. 不可嵌入（私有大 surface 协议 / path 依赖巨 workspace / Go internal 限制）。
4. 治理封闭 + 遥测内建（mixpanel/OTel/Sentry 默认开）。

### 梯队 2：轻量独立派（对 wukong 差异化位置的直接冲击与验证）

| 项目 | 语言/体积 | 证明了什么 | 缺口（= wukong 机会） |
|---|---|---|---|
| **fx**（Vercel Labs） | Zig 0.16，**7.8 MiB，`build.zig.zon` 依赖表为空（零第三方依赖）** | Zig stdlib（std.http.Client + std.crypto.tls）足以撑起完整 LLM 客户端 + ACP + MCP + 三嵌入面（wasm/NAPI，host 注入传输/存储/权限）；PGSO 体积导向 PGO + 每 PR 字节级 CI 预算 + 2ms 启动预算入 CI；FX_RECORD tape 录制 + `fx replay` 确定性回归 | **Linux 无 OS 沙箱**（sandbox 仅 macOS Seatbelt，Linux 退 none）；绑定 Zig 0.16 激流版本；实验状态 |
| zerostack | Rust，26MB 二进制 / 16MB RAM（README 实测，对比 opencode 300MB） | Rust 侧 opt-level=z + thin LTO + mimalloc + 单线程 tokio + 自研 TUI（不用 ratatui）可压到 JS 方案 1/20 内存；`ARCHITECTURE.md`-for-agents 范式 | reqwest/rig TLS 仍拖大体积；单人项目；GPL-3.0 |
| **pz** | Zig，**1.7MB / 3ms 启动 / ~29k 行**，零运行时依赖 | **安全内建不牺牲体积**：Seatbelt profile 生成、fd-pinned 防 TOCTOU、Ed25519 签名策略、HMAC 审计链；进程组 TERM→宽限→KILL 升级（terminateAndReap）、非阻塞排干；子代理 JSONL RPC（hello/run/cancel/out/done/err + 版本协商，失配 exit 78）；TLA+/Lean 形式化证明 | bash 沙箱 **macOS-only**（非 macOS compileError）；无 MCP/ACP；Linux 安全面缩水 |
| subzeroclaw | C，55KB / ~2MB RAM / ~550 行 | 体积第一性的公开量化对比表（55KB vs 3.4MB vs 80+MB；2MB vs 5MB vs 80–120MB RAM）；NUL 分帧 stdin 可被 swarm 编排驱动 | 无沙箱（README 自带警告）、无流式、无并发、shell 注入面全开 |
| pi | TS，11 个单职责小包 | provider→model 两级配置（`models.json` 按 provider 聚合 baseUrl + models 列表，热重载）；库化分层（pi-ai / pi-agent-core / pi-coding-agent / pi-tui）；rpc 模式 + unix socket CBOR 帧，可被 supervisor 驱动 | 无沙箱（外包容器化）；Node footprint |
| opencode | TS，~37 packages | schema 化协议 + 生成 SDK + `createEmbeddedRoutes` 可嵌入 server；provider 抽象带能力/cost 元数据 | Effect 4 beta 耦合需 patch 14 个依赖（反面教材）；体量巨大；无 OS 沙箱 |
| zeroclaw | Rust，28 crates | 通道广度（40+：telegram/whatsapp/discord/…）、真实硬件栈（esp32/pico 固件）、WIT 插件 ABI | **范围爆炸反例**：个人助理方向 + 硬件 + SOP 使 footprint 主张失效——轻量路线的边界在**范围收敛**，不在语言 |
| deepseek-harness | TS ~50 包 + 原生件 | **landlock-run 教科书**：~300 行 C11 + musl 静态链接的 self-restrict-then-exec launcher（ruleset 经 execve 继承、宿主不受限、fail-closed、full/partial/unusable 分级探测），npm 按平台分发预编译产物；沙箱选择链 Linux bwrap→landlock / macOS Seatbelt 真跑探测 / Windows ACL restricted-token；**golden-replay 全 agent 回归**（input.json + session.jsonl + stdout.expected.jsonl 逐回合回放） | Cordis DI + 元工程税；developer preview |

### harness 侧交叉结论

1. **"完整 TUI agent"已是红海**：网络调研列出直接竞品 10+（codex 108k★、opencode 199k★、openinterpreter 68k★、goose 53k★……），且"轻量"生态位已被 fx 占住（7.8MiB、同为 Zig、Apache-2.0、ACP+MCP+三嵌入面、Vercel 背书、字节级 CI）。**wukong 原差异化四条（体积/中文/两级配置/治理）中，"体积"已被 fx / zerostack / pz 部分消解——体积是门槛，不再是充分卖点。**
2. **全行业空白：独立的"智能体执行层"产品不存在。** 所有 harness 的 bash 包装/进程治理层都是私有的、都不外供；pz 的子代理 JSONL RPC 最接近，但只是完整 agent 的内部协议。haomao 的定位（"bash 是人类的 shell 语言；haomao 是智能体的执行协议"）**在全部本地样本 + 网络调研样本中无直接竞品**。执行协议碎片化已被第三方（mosoo-agent-driver 将 app-server / claude-sdk / ACP 三协议归一作为产品卖点）验证为公认痛点。
3. **第二空白：Linux 轻量沙箱。** pz macOS-only、fx Linux 退 none、crush 无、pi/opencode 外包容器。最佳实现参照 = deepseek landlock-run（约 300 行、静态链接、self-restrict-then-exec）+ grok 的 per-subprocess seccomp 断网。
4. **第三空白：单机百千 agent 并发密度作为第一性指标。** subzeroclaw 的 ~2MB RAM 是最近数据点，但无并发、无流式、无治理；无人把"×实例数"当预算工程（fx 有字节预算但是单实例视角）。

---

## 二、trainfer 侧事实

| 框架 | 覆盖 | 形态 | 对"自进化私有模型"适配度 |
|---|---|---|---|
| **llama.cpp** | 推理成熟；训练 finetune 自述 WIP、FP32-only；后端 20+（CUDA/Metal/Vulkan/CPU…）；GGUF 全生态 + IQ 极限量化 | 库（C API）+ `llama-server`（**OpenAI 兼容 API + 内置 MCP server** + Web UI） | 推理侧 5/5：本地部署事实标准，Agent 层只需做客户端 |
| **burn** | 训练+推理一体（burn-train：DDP、checkpoint、RL learner）；后端 CUDA/Metal/Vulkan/CPU/wasm/no_std；safetensors/PyTorch 权重直导 | 纯 Rust 库（Backend trait 泛型） | 4/5：唯一可用同一份 Rust 代码做"训练→部署→on-device 个性化"的候选；缺成熟 LLM 模型 zoo、API 未稳定 |
| llamafile | 仅推理（llama.cpp + whisper + sd 的 cosmopolitan 单文件打包壳）；GPU 后端运行时动态加载 | 单可执行文件（自解压 zip + ape loader），六 OS 零安装，内置 OpenAI 兼容 server + 浏览器 UI | 4/5：**产品形态启示**（发一个文件 = 发一个本地模型产品）；Windows 4GB 上限、跟随上游滞后 |
| llm.c | 仅训练 GPT-2（CUDA 主线 + CPU 参照）；与 PyTorch 逐位对齐测试方法论 | 教学单文件 | 2/5：生产不可用，但是"训练内核如何手写"最佳教材 |
| llm.zig | llm.c 的单人 Zig 移植，CPU-only（`@Vector(8,f32)` SIMD，M2 调优） | 教学单文件 | 2/5：Zig 写张量内核的活教材；绑 Zig 0.12 旧版 |

**组合结论**：推理用 llama.cpp（不自己写内核）；持续学习/微调落点是 burn（训推同栈、safetensors 导入、输出头/适配器/小 LoRA 自研，大模型 full finetune 不现实）；llamafile 提供"模型+运行时打包成单文件"的远期分发形态；llm.c / llm.zig 当教材。**自己只写 Agent/OS 编排与数据回流这一层**（使用轨迹 → finetune 数据 → 微调 → GGUF 导出 → 热更新模型）。

---

## 三、对 wukong 现有假设的验证与冲击

| 现有假设（产品方向.md） | 实况检验 | 结论 |
|---|---|---|
| 差异化 = 体积 + 中文 + 两级配置 + 治理（8.2 节） | fx 7.8MiB / zerostack 26MB / pz 1.7MB 已把"小"做到可感知 | **部分失效**：体积是门槛不是卖点；无人占据的组合是"执行协议独立产品化 + Linux 轻量沙箱 + 并发密度" |
| 6.3 节：Zig 做不了"脑"（TLS/HTTP 生态最弱） | fx 用 std.crypto.tls + std.http.Client 零依赖实现 HTTPS/OAuth/SSE | **技术论据被证伪，结论仍成立**：haomao 无脑的理由应改为"范围收敛 + 变更频率经济学 + 1MB 算术"；fx 的代价（绑 Zig 0.16 激流、Linux 无沙箱）反证收敛的价值 |
| 双实现 = Runtime 层同层竞争，M3 决主从（6.6 节） | 若完整版只是"又一个 TUI agent"，对照价值弱；若完整版是 haomao 协议的第一个客户，两版天然分层（客户/服务），对照变成协议一致性验证 | **结构更顺**：主从问题降级，协议一致性升级为双实现的首要目的 |
| 竞品重点 = grok-build / codex（第 7 节） | 对差异化位置威胁最大的是 **fx / pz / subzeroclaw / zerostack**（轻量生态位直接重叠者） | 竞品表需重排：fx 列为头号对照对象 |
| ACP 为主要对外协议（FR-4.1），自研 JSONL 阶段三才做（FR-4.2） | 执行协议碎片化是公认痛点（mosoo 归一产品）；pz/subzeroclaw 的私有 JSONL RPC 是最简可行样式 | **优先级应反转**：JSONL 执行协议是 haomao 的产品本体，提前到 M1；ACP 降为 Rust 完整版上的薄适配层 |

---

## 四、更好的产品方向（建议）

**一句话：把 haomao 从"双实现实验之一"提升为产品本体——做智能体时代的执行层标准（协议 + 进程治理 + 轻量沙箱 + 并发密度）；Rust 完整版 wukong 降位为该协议的第一个旗舰客户与展示窗口，而非主战场。**

### 三层产品栈

```
L3 本地模型层（远期，对齐"自进化"愿景）
   llama.cpp server（OpenAI 兼容推理）+ burn（微调）+ 数据回流管线
   —— 只做编排与回流，不写推理/训练内核
        │ OpenAI 兼容客户端（wukong 是 client，模型栈是可替换件）
L2 wukong（Rust 完整版）＝ 协议的第一个深度客户
   TUI / ACP 适配 / provider→model 两级配置 / 中文优先
   规模化时按 FR-5.6 拉起 N × haomao —— "百千并发密度"的可视化证明
        │ JSONL 执行协议（唯一缝，规范单一来源）
L1 haomao（产品本体，≤1MB，Linux-only）
   进程树击杀 / 死因解读 / 可编程 PTY / 双管道排干 / 限额
   + landlock/seccomp 轻量沙箱（deepseek landlock-run 范式）
   + 结构化事件上报（错误分类、rusage、退出语义）+ golden-replay
   —— 卖给所有 harness 作者 / supervisor / 脚本（它们全都在私下重写这一层）
```

### 为什么这样更好

1. **避开红海**：完整 TUI agent 赛道 10+ 成熟玩家且轻量位已被 fx 占据；执行层无直接竞品，且需求被全行业"每家私下重写 bash 包装"的行为反复证明（codex `shell_snapshot`、grok `shell_state`、crush 内嵌解释器是最强需求证据）。
2. **与长期愿景同构**：OS+Agent+LLM 一体化的地基正是执行层；TUI agent 只是地基上的第一个应用。先地基后应用，次序才对。
3. **开源叙事现成**：learn-claude-code 的"harness = 车辆"话语体系（74.8k★，中文受众巨大）+ subzeroclaw 的 55KB/2MB 对比表 → haomao 可以给出自己的量化对比表：**同样 ≤1MB 量级，但有协议、有沙箱、有流式、有死因解读**（subzeroclaw 全没有；pz 有安全但 macOS-only 且是完整 agent 不是执行服务；fx 有协议但 7.8MB、Linux 无沙箱）。
4. **双实现逻辑更顺**：Rust 完整版（客户）与 Zig 薄版（服务）从"同层竞争"变为天然分层；共享 golden-replay 用例验证协议一致性比 NFR 主从对照更有产品价值。
5. **风险被正确定价**：与 fx 正面竞争 TUI agent 的赢面小；而 fx（完整 agent、Linux 无沙箱）恰好不会去做"独立执行协议"——那是拆自己产品的前提。

### 对 ruyi / 一体化愿景的衔接

执行层标准做成了，ruyi（supervisor）的 "instance accounting / orphan management / 全局资源策略" 才有可管理的对象语义；L3 模型层的数据回流（agent 使用轨迹 → 微调语料）只有经过 L1 的结构化事件（rusage、退出语义、错误分类）才可能高质量。三层是同一条因果链。

---

## 五、技术选型建议（修订表）

| 层 | 选型 | 参照 / 理由 |
|---|---|---|
| **执行协议** | JSONL over stdio/unix socket 为核心；语义覆盖 spawn/PTY/signal/限额/沙箱声明/结构化事件/rusage；版本协商（学 pz hello/版本失配 exit 78） | pz 子代理 RPC + codex exec 事件设计；规范文档为第一交付物（实现无关资产单一来源原则落地） |
| **对外适配** | Rust 完整版上做薄 ACP 适配（ACP v1 JSON-RPC/stdio）；预留 MCP 桥接位 | ACP 是编辑器侧事实标准（JetBrains 已采），适配成本低、免费接入生态 |
| **进程治理** | process group + `PR_SET_PDEATHSIG` + TERM→宽限轮询→KILL 升级；非阻塞排干（固定 scratch buffer 边读边推）；PID 身份防复用 | pz `terminateAndReap` / grok `ProcessGroup` / fx `process_tree.zig`（含 macOS libproc 系谱） |
| **沙箱（Linux）** | landlock self-restrict-then-exec（宿主不受限、fail-closed、能力分级探测）+ seccomp 断网（pre_exec 注入）+ PR_SET_NO_NEW_PRIVS；从阶段四**部分前置到 M2** | deepseek `landlock-run`（~300 行 C，可直接照抄语义用 Rust/Zig 重写）+ grok `child_net` |
| **Rust 完整版 TUI** | `ratatui-core` + 按需 widgets；Linux-first 可评估 termion/自写 ANSI，绕过 crossterm | 网络调研 §5；zerostack 证明自研 TUI 可行但成本高，起步用 ratatui-core |
| **Rust 网络栈** | rustls 系薄客户端（ureq 或最小 reqwest feature 集）；严控依赖预算 | zerostack 反证 reqwest/rig 拖大体积；每 crate 引入回答"是否真正降低复杂度" |
| **体积工程** | opt-level=z + thin LTO + strip + mimalloc（Rust 版）；**每 PR 字节级 CI 预算 + 启动预算**（两版都做） | zerostack（26MB/16MB RAM）+ fx `binary-size.yml`；把 NFR-1 从文档变成 CI 门槛 |
| **测试体系** | golden-replay（协议级：input/session/expected 三元组逐回合回放，双实现跑同一组）+ crash 矩阵 + tape 录制回放（TUI 渲染，后置） | deepseek golden-replay + fx tape；协议一致性成为双实现首要对照物 |
| **本地推理** | llama.cpp `llama-server`（OpenAI 兼容 API + MCP），wukong 只做客户端 | 事实标准，后端/量化/多模态全齐；不写内核 |
| **本地微调（远期）** | burn（safetensors 导入、小 LoRA/适配器自研）+ 数据回流管线 | 训推同栈的唯一 Rust 候选；llm.c/llm.zig 作自定义 kernel 教材 |
| **分发形态（远期）** | 借 llamafile 思路研究"单文件模型产品"；日常发"haomao ≤1MB 单二进制 + wukong 单二进制" | llamafile 证明分发即产品 |
| **Zig 版边界** | 维持无 TLS/无脑；理由改为范围收敛 + 1MB 算术；可钉稳定版 Zig（fx 绑 0.16 激流的教训） | fx 证伪了"做不到"，但验证了"不值得做"（代价：激流版本 + Linux 无沙箱的短板） |

### 需要同步修订的文档清单

1. `产品方向.md` 第 7 节：竞品表把 fx / pz / subzeroclaw / zerostack 提为一等对照对象（fx 头号），codex/grok 降为"大厂形态参照"。
2. `产品方向.md` 6.3 节：Zig 裁剪论据更新（"生态最弱"→"范围收敛 + 变更频率经济学"，注明 fx 反例与其代价）。
3. `产品方向.md` 8.2 节：差异化表增加"执行协议独立产品化 / Linux 轻量沙箱 / 百千并发密度"三行，"体积"改为门槛项。
4. `需求.md`：FR-4.2（自研 JSONL 协议）从阶段三提前至 M1 核心；FR-7 中 landlock+seccomp+PDEATHSIG 子集从阶段四提前至 M2。
5. `工作计划.md`：阶段 1 交付物首项改为"协议规范文档（实现无关）+ golden-replay 用例集"；增加 fx 对照检查点。

---

## 六、风险

1. **fx 是最大威胁**（同语言、同体积哲学、有 Vercel 背书、已占"轻量完整 agent"心智）。应对：建立可量化对照表（体积/沙箱/协议独立性/中文/并发密度），其中 **Linux 沙箱**与**执行协议独立产品化**是 fx 结构上不会跟进的两条（跟进 = 拆自己的产品前提）。
2. **执行层独立产品的市场教育成本**：受众窄（harness/supervisor 作者）。应对：协议规范 + 参考实现 + 量化对比表三件套首发；借 learn-claude-code 系"harness 工程"中文话语体系传播。
3. **pz 若补齐 Linux 沙箱并开放其子代理协议**，会直接进入该生态位。应对：速度 + 协议规范性（pz 无 MCP/ACP、macOS-only 是现成窗口）。
4. **单人开发 + 双实现战线**：本方向反而收窄战线——Rust 完整版可推迟重投入（先 haomao + 最小驱动器），TUI 打磨降级。
