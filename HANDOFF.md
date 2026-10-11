# HANDOFF — docs 术语一致性清理（猴头/猴脑 命名收敛）

> 会话交接文件。目的：下一会话**直接前台执行**（**勿派子任务**），从「待做」继续。
> 权威源：`docs/命名收敛.md`（先读它，别重新推导概念）。

## 使命

统一 `docs/` 里 6 个文档（`产品方向.md` / `架构设计.md` / `需求.md` / `工作计划.md` /
`架构定形.md` / `JSONL执行协议.md`，外加 `命名收敛.md`）的 4 类术语问题，**只改 docs**
（不动 src/tests/bench/build），git 可回滚。

## ✅ 完成状态（2026-09-14 会话收尾）

问题 4（llama-server 当脑名 → 猴头，共 17 处，覆盖 5 文件）、问题 1（工作计划 L55/L167
Rust 前瞻口径作废）、问题 2+3（`需求.md` 术语表 `haomao`/`毫毛` 合并为一条）均已完成并
`git diff` 通读验收，无 KEEP 误伤。附带修正：`架构设计.md` L214 归档标题「现行单实现以
`zig/` 为准」→「仓库根扁平工程」（与 v11 changelog 一致）。剩余 `llama-server` 命中全部
为 KEEP 类。**未 commit / 未 push。**

## ⚠️ 状态修正（历史）——旧 HANDOFF 误报「问题4 已完成 21 行」

**问题4 其实未完成。** 本会话 fresh `grep -n "llama-server" docs/*.md` 显示还有一批
「用 llama-server 当脑/引擎名」的残留（表格 / ASCII 图 / FR 死亡语义行 / 竞品段 / NFR
指标行）。旧文件的行号**已全部漂移**（它把 `工作计划.md L113` 列为已改，但该行仍为
「llama-server / 递归子实例由 daemon 直接 fork」——脑名残留）。**以本文「待做」清单
为准（2026-09-14 fresh grep）**，别信旧行号。

## 问题4 分类规则（判定 CHANGE / KEEP 用）

- **CHANGE → 猴头**：llama-server 被当作**脑/引擎的名字**用（「本地脑 llama-server」「托管
  llama-server 子进程」「llama-server / 递归子实例」「llama-server 回环 HTTP」等）
  → 改「**猴头**（当前实现 llama-server）」，**保留「当前实现 llama-server / llama.cpp」**
  以留住事实。
- **KEEP（勿改）**：llama-server 指**实际二进制/实现**——changelog 行（各文件头部 v11/v10/
  v8…）、argv（`--host/--port/-m/-c`）、env（`WUKONG_LLAMASERVER`）、mock
  （`wukong-brain-mock`）、测试（`wukong_real_brain.sh` / `TinyLLama`）、以及
  「当前实现为 llama-server」「不以当前实现命名」「当前实现程序名 llama-server」这类
  **陈述事实**的写法。

## 已完成（fresh 验证过，**勿重做**）

- **问题4 第一波（描述句）已改且正确**：`产品方向.md` L19/L90/L115/L163、`需求.md`
  L20/L30、`架构设计.md` L18/L93/L211/L249、`工作计划.md` L160、`架构定形.md` 全部、
  `句柄协议.md` L215 —— 均已写成「猴头（当前实现 llama-server）」，保持。
- **问题1 大部分**：`需求.md` L134 已加「（2026-09-11：Rust 轨道移除…下表保留为历史
  档案）」；`产品方向.md` L195/L204、`架构设计.md` L233 已用「原/历史」框定 Rust。
- **问题2 去「独立产品」强调**：已清，**仅剩纠正记录**（「原…（独立产品位）」的叙事
  废止、「而不是把脑（`houtou`）当独立产品卖」）——这些是合法纠正记录，**KEEP**。

## 待做（按顺序，前台 edit）

### 问题4（主量，~16 处）——先做完这个

逐文件、**同一文件内从上往下读、从下往上改**（行号才不漂移），`edit` 的 `old_string`
用**完整句段**保证唯一。下面每条 edit 前**先 read 整行确认**；若该行其实是 impl-fact
（argv/env/changelog/当前实现）则 KEEP 不动。统一改法：→「猴头（当前实现
llama-server）」（保留事实）。

- **产品方向.md**：
  - L10 「托管 llama-server 子进程，不依赖任何云 LLM」
  - L80 「…tool 执行）；llama-server / 递归子实例直接 fork」
  - L100 「收尾任务树，llama-server 等直接子进程经 kernel 回收」
  - L118 「**脑只来自本机（托管 llama-server，零云依赖）**」
  - L378 「协议层只面向本地 llama-server，不接入云 provider」
  - （borderline，建议改）L314 「均可把端点指向本地 llama-server」
- **需求.md**：
  - L75 「收尾任务树，llama-server 等直接子进程经 kernel 回收」
  - L88 「本地脑链路延迟（llama-server 启动/健康检查/首 token）」
- **架构设计.md**：
  - L5 「LLM 仅本地脑（托管 llama-server，无 TLS、无多 provider 抽象）」
  - L130 「llama-server 亦为 JSON API」
  - L132 「唯一 LLM 客户端是面向 llama-server 的薄 OpenAI 兼容客户端」
  - L203 「本地-only（llama-server 回环 HTTP + ACP/MCP stdio）」
  - L205 「llama-server / 递归实例由 daemon 直接 fork」
  - L305 「…适用于 llama-server（daemon 直接 fork、全部实例共享一份」
- **工作计划.md**：
  - L113 「…llama-server / 递归子实例由 daemon 直接 fork」
  - L159 「daemon 直接 fork（llama-server / 递归实例）」
- **句柄协议.md**：
  - L35 「现行「llama-server 由 daemon 直接 fork、全部实例共享」」
- **KEEP（勿改）**：changelog 行、argv/env/mock/test、`架构定形.md` 全部、
  `JSONL执行协议.md`（无 llama-server）、各「当前实现 llama-server / 不以当前实现
  命名」。

### 问题1（Rust 残留）

- **工作计划.md L55**「Zig 轨道不阻塞 Rust 主线里程碑…与对应 Rust 版做一次同机
  footprint 对照」→「Rust 主线 / Rust 版对照」是**前瞻**，与 `产品方向 6.9`「Rust
  轨道移除」矛盾 → 改为已移除/历史口径。
- **工作计划.md L167**「…Rust 主线优先，Zig 允许落后一个阶段」→ 同上。
- 复核（大概率已 OK，确认「原/历史」框定在即可）：`产品方向.md` L195「原"为什么是
  Rust"的论据仍然成立」、`架构设计.md` L222「能力 | Rust 版 | Zig 版」表、`产品方向.md`
  L204「由双版本 NFR 对照验证」。

### 问题2 + 问题3（`需求.md` 术语表 中英/双术语同物，合并处理）

- **`需求.md` 术语表**：`haomao`（L11）与 `毫毛`（L17）是**同一物**两行（文档自己写
  「haomao 即毫毛」）→ 合并为一条规范：「**haomao（毫毛）= 执行核心 / wukong 内部
  执行组件**」。现 L17 毫毛行偏窄（只说「shell 命令等叶子执行进程」）→ 并入执行核心
  角色，写成「执行核心（运行时 = 分身 spawn 的叶子执行进程，含其驱动的 shell/命令树，
  不经 daemon，对照 FR-9.3）」。
- 复核其他文档术语表/章节标题无 `猴头+houtou`、`毫毛+haomao`、`wukong+悟空` 分两行
  同物（fresh 看只有 `需求.md` 术语表 命中，其余文档是 inline 使用，无需改）。

### 自检（最后）

- `grep -n "llama-server" docs/*.md`：确认**只剩** KEEP 类（当前实现 / 实装 / argv /
  env / mock / test / changelog / 不以当前实现命名），无「当脑名」残留。
- `git diff` 通读验收：确认 4 类问题无漏、**无误伤**（尤其别把 KEEP 的 impl-fact
  误改成「猴头」）。

## 关键教训（务必遵守）

- **这类任务不能用子任务（task 工具）**：① `edit`/写文件在子任务内会被审批机制
  **拒绝**；② 子任务陷入「read 确认」死循环不收敛（前次 task 均 todo 0/N 被杀）。
  **必须前台**：`grep -n` 定位 → `read` 精确行 → `edit`（`old_string` 用**完整句段**
  保证唯一），一批一批做。
- **同文件内从下往上改**，行号才不漂移。
- 概念判断密集（changelog vs 现行、fact vs 命名、纠正记录 vs 错误强调）——**拿不准
  就 KEEP**，最后在 `git diff` 里复核，别误伤。
- **避免再卡**：一次别贪多。按「问题4（全 5 文件）→ 问题1 → 问题2/3 → 自检」四批推进，
  每批做完 `git diff` 看一眼再进下一批。

## 环境

- repo：`/home/jzjian/projects/wukong`；`origin = zenkj:gitrepo/wukong`（**勿 push**
  除非用户要求）。
- 用户已授权改 docs，前台 edit 不会被拒。
- 本次改动 = docs-only（当前未提交 4 文件：`产品方向`/`架构设计`/`需求`/`工作计划`）。
