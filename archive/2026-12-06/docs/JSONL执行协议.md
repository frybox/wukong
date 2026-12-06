# JSONL 执行协议规范（haomao 内部执行组件驱动契约）

> 配套文档：产品方向（第 6 节、6.8）、需求（FR-4.2 / FR-5 / FR-8）、架构设计、数据飞轮数据契约
> 文档状态：v11 — 2026-09-11 移除 zig/ 目录层级：Zig 工程扁平化到仓库根（build.zig / src/ / c-src/ / haomao_blackbox.sh 上移一层；`haomao_blackbox.sh` = 仓库根**测试脚本**，非产品可执行程序），CI/测试/文档路径同步；单语言单工程后不再需要双目录对称结构（见产品方向 6.9）。v0（M1 实装目标）— 2026-08-23 立，同日追记：**wukong 侧的参考驱动方自 M2.5 起是 daemon fork 的 agent 实例子进程**（每任务一个；实例 spawn haomao 托管工具/命令任务，dogfooding 常态化——产品方向 6.4/6.5、架构设计第 13 节）；haomao（JSONL 壳）与 wukong（agent 实例驱动路径）共享本规范与由其派生的黑盒用例。**2026-09-02 定位修订（产品方向 6.8）：haomao 是 wukong 的内部执行组件（非独立产品），本协议性质改注为内部契约——无对外兼容承诺；版本握手 / lockstep / N/N-1 兼容窗口等工程纪律保留（成本为零），演进纪律自本版生效。**
> 状态：**草案，随 M1 实装校订**。M1 期间版本号冻结前允许非 additive 修订（外部无依赖者）；若将来升格为公共契约（出现真实外部采用者）转 additive-only。

## 1. 定位

haomao（内部执行组件）的驱动协议：驱动方（wukong 的 agent 实例、任意 supervisor、脚本）经 stdin/stdout 与 haomao 交换**执行语义**——spawn、流式 IO、信号、超时、树击杀、结构化死因。本协议把"每个 harness 私下重写又都写漏的 bash 包装层"钉成可审计的文本协议：一行一帧，jq / grep 直接可读。内部契约性质见文档头注（2026-09-02 定位修订）。

- 无 shell：协议只接受 `argv` 数组，从不隐式调用 shell。需要管道 / 通配时由驱动方显式传 `["bash","-lc","a | b"]`（bash 是管辖下的普通程序，不是执行通道）。
- 结构化优先：死因、击杀原因、耗时都是机器可判读的字段，不靠解析文本。
- 一实例一任务树：一个 haomao 实例同一时刻至多一个活动任务（见 §7）；规模化 = 多实例，不是单实例多路复用。

**口径限定（2026-10-11 补注，对齐项目目标要求 2/3/5/6）：**

- **本协议是 wukong 内部执行角色（haomao）与驱动方之间的驱动契约**，不是两个可执行程序之间的对外协议。执行角色由**同一个 `wukong` 二进制**以 `--internal-haomao` 复入承担（分派点 `src/wukong/main.zig:232`；进程路径取 `platform.siblingExePath("wukong")`，见 `src/wukong/haomao_driver.zig:78`；`src/wukong/instance.zig:144` 注记「自身即 haomao 宿主」），**不是独立可执行程序**——整个产品只有 `wukong` 与 `houtou` 两个可执行程序（`build.zig` 只 install 二者，另装 `models.toml`；`bench` / `mock_houtou` 为开发/测试产物，不安装）。
- **默认驱动方 = daemon fork 的 agent 实例子进程**（每任务一个），不是客户端进程、也不是 daemon 本身；client 经 daemon 与 agent 实例交互，agent 实例在实例内跑 agent loop 并**直连 `houtou`**（不经 daemon）。
- **生命周期限定（防与「client 退出」误读）**：本协议的 `driver_gone` / 驱动方消失语义只适用于「驱动方 = agent 实例（或测试脚本）」这一层。**client 的退出 / detach 不属于驱动方消失**——client 正常退出由 daemon 关闭对应 agent 实例；client detach 或异常退出时 agent 实例继续执行、可再次 attach（见 `架构设计.md` 生命周期节）。

## 2. 传输与帧

- 载体：stdin（驱动方 → haomao 请求）、stdout（haomao → 驱动方事件）。stderr 不承载协议，仅供 haomao 自身诊断输出。
- 帧 = 一行 UTF-8 JSON 对象，以 `\n` 结尾。空行忽略。
- 行长上限：请求 ≤ 1 MiB（超出 → `parse_error`，haomao 退出，见 §9）；haomao 发出的 `output` 帧自行切分，`data` 载荷 ≤ 64 KiB，驱动方按流重组、不得假设任何分块边界。
- 所有事件在产生后立即 flush（行级实时，不攒批）。

## 3. 版本握手

驱动方首帧**必须**是 `hello`；haomao 回 `hello_ok` 或 `error(version_mismatch)` 后退出。

```json
→ {"type":"hello","protocol_version":1}
← {"type":"hello_ok","protocol_version":1,"server_version":"0.1.0"}
```

- `protocol_version`：整数。不匹配 → `{"type":"error","code":"version_mismatch",...}`，haomao 以退出码 2 结束。
- 握手前收到其他帧 → `error(out_of_order)`，退出码 2。
- wukong 与 haomao 角色同 commit lockstep 构建（产品方向 6.5）；CI 维持 N/N-1 兼容窗口。内部契约无对外兼容承诺（2026-09-02 定位修订，6.8）；若升格为公共契约，additive-only 自彼时起对外生效。

## 4. 消息总表

请求（驱动方 → haomao）：

| type | 字段 | 时机 |
|---|---|---|
| `hello` | `protocol_version` | 首帧 |
| `ping` | `id` | ready 后任意空闲时刻 |
| `execute` | 见 §5 | ready 后（严格串行，见 §7） |
| `signal` | `id`, `sig`, `scope?` | 活动任务期间（见 §7） |
| `stdin` | `id`, `data` | 活动 pty 任务期间（流式输入，见 §5.1） |
| `resize` | `id`, `cols`, `rows` | 活动 pty 任务期间（改终端尺寸，见 §5.1） |
| `shutdown` | `id` | 空闲时刻 |

事件（haomao → 驱动方）：

| type | 字段 | 含义 |
|---|---|---|
| `hello_ok` | `protocol_version`, `server_version` | 握手成功 |
| `pong` | `id` | ping 应答 |
| `started` | `id`, `pid` | 任务已 spawn |
| `output` | `id`, `stream`, `data`, `encoding?` | stdout/stderr 数据块 |
| `exited` | `id`, `term`, `kill_reason?`, `duration_ms` | 结构化结果（任务终结帧） |
| `signaled` | `id`, `sig` | 已向目标树发出信号（best-effort 回执，不代表已死） |
| `error` | `id?`, `code`, `message` | 请求级或协议级错误 |
| `shutdown_ack` | `id` | 确认退出 |

公共约定：

- `id`：请求序号，u64，由驱动方分配；关联事件原样带回。M1 串行模型下仅作对账，未来多路复用时升级为关联键（additive）。
- 未知字段**一律忽略**（前向兼容）；已知但当前版本不支持的保留字段（`limits`）非空时 → `error(unsupported_feature)`，任务不启动。
- 未知 `type` → `error(unknown_method)`，不致命，协议继续。

## 5. execute 请求

```json
→ {"type":"execute","id":7,"argv":["bash","-lc","make test"],"cwd":"/src","env":{"LANG":"C"},"stdin_data":"","timeout_ms":30000,"grace_ms":2000}
← {"type":"started","id":7,"pid":4242}
← {"type":"output","id":7,"stream":"stdout","data":"ok\n"}
← {"type":"output","id":7,"stream":"stderr","data":"...","encoding":"base64"}
← {"type":"exited","id":7,"term":{"kind":"exited","code":0},"duration_ms":1820}
```

| 字段 | 类型 | 语义 |
|---|---|---|
| `argv` | string[]（必填，非空） | 无 shell 语义；argv[0] 按 PATH 解析 |
| `cwd` | string? | 工作目录，缺省继承 haomao 的 |
| `env` | object? | 增量合并到 haomao 环境（不清空继承环境） |
| `stdin_data` | string? | 一次性写入后关闭 stdin；缺省 = 子进程 stdin 接 /dev/null。流式 stdin（M2+）另设字段，不改本字段语义 |
| `stdin_encoding` | `"utf8"`（默认）/`"base64"` | `stdin_data` 的编码；二进制安全 |
| `timeout_ms` | u32? | 软超时：到期 haomao 对树升级击杀（TERM → `grace_ms` → KILL），`kill_reason:"timeout"` |
| `grace_ms` | u32?（默认 2000） | 升级击杀的 TERM 宽限 |
| `pty` | object? | 终端语义（FR-5.2）：`{"cols":u16?,"rows":u16?}`，缺省 80×24。非 null 时子进程的 0/1/2 接到伪终端 slave（isatty 成立、`stty size` 读到打开时尺寸），haomao 经 master 流式转发输出（`output`），驱动方可用 `stdin` 帧写输入、`resize` 帧改尺寸（见 §5.1）；不设会话首领/控制终端，SIGWINCH 由驱动方显式 `resize` 表达。缺省 = 管道模式（非 tty） |
| `limits` | 保留 | 资源限额（FR-6.3 / FR-7.2）；同上 |

### 5.1 流式 stdin 与 resize（pty 任务）

`pty` 任务的活动期间（`started`…`exited`），驱动方可以发：

```json
→ {"type":"stdin","id":7,"data":"hello\n"}
→ {"type":"resize","id":7,"cols":132,"rows":43}
```

- `stdin.data`：UTF-8 明文，经 master 写入子进程 stdin；不携带 EOF 语义（EOF 由任务终结表达）。写入 best-effort：任务已终结后写入被静默丢弃。
- `resize`：经 TIOCSWINSZ 改 master 窗口尺寸；子进程于下次读取时经 SIGWINCH / `stty size` 观察到。对非 pty 任务，`stdin` / `resize` → `error(unsupported_feature)`。
- `data` 单帧 ≤ 1 MiB（同 §2 行长上限）；无独立 `stdin_encoding`，当前仅 UTF-8（二进制经 base64 待 additive）。

## 6. 输出编码与二进制安全

- `output.data` 默认 UTF-8 文本；当块内含非法 UTF-8 字节时，haomao 将**该块**整块 base64 编码并置 `"encoding":"base64"`。同一流中两种块可交错。
- 驱动方必须同时处理两种编码（这是协议一致性要求，黑盒用例覆盖）。
- 驱动方不得假设块的边界与子进程 write() 边界有任何对应关系。

## 7. 顺序模型（M1：严格串行）

- 同一 haomao 实例同一时刻**至多一个**活动 `execute`：`started`…`exited` 完结前，非 `signal` / `stdin` / `resize` 请求 → `error(out_of_order)`。
- 请求按行顺序处理；驱动方可以预写多行（如 execute + shutdown 连写），haomao 按序消化。
- 多任务并发 = 驱动方拉起 N 个 haomao 实例（产品方向 6.4 拓扑规则）。多路复用（单实例并发任务）留待 v1+ 以 additive 方式评估，不承诺。

## 8. 死因与击杀语义（协议核心）

### 8.1 term（怎么死的）

```json
{"kind":"exited","code":0}
{"kind":"signaled","signal":"SIGKILL"}
{"kind":"stopped"}
{"kind":"unknown"}
```

- `exited.code`：u32，跨平台统一（Windows 退出码原样进入）。
- `signaled.signal`：跨平台信号**名**（"SIGKILL"/"SIGTERM"/…）。Windows 无信号：`TerminateProcess` 致死归一为 `"SIGKILL"`，`GenerateConsoleCtrlEvent(CTRL_BREAK)` 归一为 `"SIGINT"`——归一表是协议定义的一部分，黑盒用例锁定。
- `stopped` / `unknown`：M1 原样上报（对照 wait status），消费方不得依赖。

### 8.2 kill_reason（谁杀的）

`exited` 中仅当死亡由 haomao 的击杀动作导致时出现：

| 值 | 语义 |
|---|---|
| `timeout` | 软超时触发升级击杀（TERM→grace→KILL） |
| `driver` | 驱动方 `signal` 请求转发的致死信号 |
| `driver_gone` | 驱动方消失（stdin EOF / haomao 自身收到 SIGTERM）触发升级击杀 |
| `resource_limit` | 限额击杀（FR-7.2，M1 后实装） |

自然死亡（子进程自己退出或被第三方所杀）**无** `kill_reason`。驱动方发 `signal(TERM)` 后子进程自行 exit(0) 的归自然死亡——`driver` 标注仅在 haomao 确认转发过致死信号时成立，竞态窗口由本条定义兜底。

### 8.3 树击杀

- 任务 spawn 时子进程**自立进程组**（Unix：spawn 时设 pgid；Windows：Job Object，`KILL_ON_JOB_CLOSE`，M2 起实装）。全部击杀动作（升级击杀、`signal` 转发）面向**树**（`kill(-pgid)` / Job Object），不只打头进程。
- 诚实边界：子进程若自己 `setsid` 逃组，pgid 击杀覆盖不到（Windows Job Object 反而不可逃逸，除非显式 breakaway）。逃逸者的收容属于沙箱层（FR-7），不属于本协议的 M1 语义。
- 驱动方显式 `signal` 请求 = **精确转发**（发什么是什么，不升级）；升级击杀仅用于 timeout / driver_gone 场景。`scope` 字段保留（"tree" 默认 / 未来 "process"），M1 只接受缺省。

### 8.4 驱动方消失与无 orphan 保证

- 活动任务期间 stdin EOF，或 haomao 自身收到 SIGTERM/SIGINT：haomao 立即对活动树升级击杀（TERM→grace→KILL），尽力发出最终 `exited(kill_reason:"driver_gone")` 后退出。**驱动方死不能留下活树**——这是 NFR-3「无无限 orphan」的机制化。
- **适用层限定**：本节语义以「驱动方 = agent 实例（或测试脚本）」为前提。**client 正常退出不算驱动方消失**（由 daemon 关闭对应 agent 实例）；**client detach / 异常退出也不算**——此时 agent 实例继续执行、可再次 attach，驱动方（agent 实例）仍在（见 `架构设计.md` 生命周期节）。
- 空闲时 stdin EOF = 干净结束，退出码 0。

## 9. 错误模型与退出码

`error` 事件的 `code` 枚举：

| code | 级别 | 后续 |
|---|---|---|
| `parse_error` | 协议级 | 退出码 2（含超长行、非法 JSON） |
| `version_mismatch` | 协议级 | 退出码 2 |
| `out_of_order` | 请求级 | 继续服务（握手前收到 → 退出码 2） |
| `unknown_method` | 请求级 | 继续服务 |
| `invalid_params` | 请求级 | 继续服务（缺 argv、空 argv、坏编码…） |
| `unsupported_feature` | 请求级 | 继续服务（`limits` 非 null，或非 pty 任务收 `stdin`/`resize`） |
| `pty_open_failed` | 请求级 | 继续服务（pty 请求但伪终端打开失败；`exited` 不发） |
| `spawn_failed` | 请求级 | 继续服务（找不到可执行文件等；`exited` 不发） |
| `internal` | 协议级 | 退出码 3 |

haomao 自身退出码：`0` 干净（shutdown / stdin EOF 排干）；`2` 协议错误；`3` 内部错误。协议事件（含错误）永远只出现在 stdout。

## 10. shutdown

- 空闲时收到 `shutdown` → `shutdown_ack` → 排干 stdout → 退出 0。
- 活动任务时收到 `shutdown`（M1 定义为非法时序）：`error(out_of_order)`。驱动方应先 `signal(KILL)` / 等待 `exited` 再 shutdown。规则与 §7 一致，无特权通道。

## 11. 黑盒一致性用例（单一来源，wukong 与 haomao 角色同跑）

由本规范直接派生，haomao（JSONL 壳）与 wukong（agent 实例子进程作为驱动方托管任务，M2.5 起）跑同一组：

1. 握手：合法 hello → hello_ok；错误版本 → version_mismatch + 退出码 2；首帧非 hello → out_of_order + 退出码 2。
2. ping → pong。
3. happy path：echo → output(stdout) + exited(exited,0)。
4. 非零退出码原样返回（exit 3 → code 3）。
5. 信号死亡：子进程 kill -9 自身 → term(signaled,SIGKILL)，无 kill_reason。
6. 超时：sleep 长任务 + timeout_ms → kill_reason:timeout，TERM→KILL 升级可观测（先 TERM 后 KILL 的时间线）。
7. 树击杀：头进程 spawn 孙进程后自杀，孙进程仍在跑 → timeout/driver_gone 后孙进程死亡（pgrep 无残留）。
8. 驱动方消失：启动任务后关闭 stdin → 树被升级击杀 → haomao 退出 0，无 orphan。
9. 二进制输出：子进程输出 \xff\xfe 字节 → 对应块 encoding:base64，重组后逐字节一致。
10. 大输出：>64 KiB 输出分多块，重组完整。
11. 非法 JSON 行 / 未知 type / 缺 argv / `limits` 非 null → 对应 error code，协议不中断（协议级除外）。
12. stdin_data 注入：子进程 cat 读到注入内容后 EOF。
13. signal 转发：活动任务 signal(TERM) → signaled 回执 + term(signaled,SIGTERM) + kill_reason:driver。
14. pty 任务：pty {200,50} → 子进程 isatty(0/1/2) 全真、`stty size` 读到 "50 200"；`stdin` 帧注入回显；`resize` {132,43} → `stty size` 读到 "43 132"。
15. pty 时序错误：非 pty 任务收 `stdin`/`resize` → `unsupported_feature`；pty 任务 `id` 不匹配 / 无活动任务 → `out_of_order`。

## 12. 演进政策

- 当前为内部契约（2026-09-02 定位修订，6.8）：以实装反馈校订，允许破坏性修订（外部无依赖者，无兼容承诺）。
- 若升格为公共契约（出现真实外部采用者）：additive-only（加字段、加枚举值；不删不改语义），`protocol_version` 递增，CI 维持 N/N-1 窗口。
- 与 ACP/MCP 的关系：本协议是执行层私有协议，不做 JSON-RPC 兼容（帧模型不同：流式事件无一一对应响应）。若未来需要 JSON-RPC 传输面，另立映射规范，不修改本协议。
