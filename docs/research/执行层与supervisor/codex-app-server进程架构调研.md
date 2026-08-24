# codex app-server 进程架构调研（对照 wukong）

- 状态：v1，2026-08-24
- 范围：`~/research/harness/codex`（codex-rs 仓库，HEAD ~2151d3a5b7, 2026-08）的 `app-server` / `app-server-daemon` / `app-server-transport` / `app-server-protocol` 四个 crate，以及其依赖的 `core`（session/agent loop）、`rollout`（轨迹落盘）、`history`、`feedback`、`analytics` 等 crate。
- 方法：四个只读探查代理分别深挖 daemon 进程模型、会话/任务执行模型、IPC 传输、数据与上下文实践；每条结论标注「确认」（源码实证+行号）或「推断」（推导）。未发现项单独列明。
- 目的：回答「codex app-server 设计对 wukong 进程架构有何参考价值」，为 wukong tmux 式 client-server 架构（架构设计 v5 §13）与数据飞轮契约提供对照输入。

## 1. 进程拓扑总览

codex 的进程拓扑与直觉不同：**`app-server-daemon` 并不是常驻进程**，而是一组短命生命周期命令（`start/stop/restart/version/bootstrap`）。它通过 `setsid` 把一个 **`app-server` 子进程**脱离进程组，交给 init 收养；真正的常驻 server 是 `app-server` 进程本身。app-server 内部是纯 tokio 异步多任务：**agent loop、全部会话（thread）、命令执行 spawner 都在同一个进程内**，以 async task 形式共存。

```
客户端 (CLI/TUI)
   │  stdio / unix socket / websocket
   ▼
app-server（常驻，tokio multi-thread runtime）
   ├─ 每个 thread = Session(agent loop) async task + 1 个 listener 事件扇出 task
   ├─ CommandExecManager 进程内 spawn 命令子进程（进程组+pdeathsig 隔离）
   └─ 子代理 = 从 history fork 出新的 Session task（进程内，非进程 fork）
   │
   ├─ rollout JSONL（不可变轨迹）
   └─ SQLite（元数据 / 状态 / 日志）
```

关键分歧点：codex **没有「每任务一子进程」**，隔离靠「进程内 task + CancellationToken + 命令子进程组」。这与 wukong「每任务一个 agent 实例子进程」的硬隔离模型相反（见 §4）。

## 2. 进程模型对照

### 2.1 启动 / 连接 / 防双实例 / 鉴权

- 启动是「先当 client 探测、失败才拉 server」：`Daemon::start()` 先 `client::probe(socket)` 完成 JSON-RPC initialize 即 `AlreadyRunning`；probe 失败再查 pid 后端，最后才 spawn（`app-server-daemon/src/lib.rs:299-330`、`client.rs:33-63`）。等待就绪为 50ms 轮询、10s 超时。
- 防双实例三层：daemon 命令级 `daemon.lock`（flock，只串行化各条命令）；app-server 级 `acquire_app_server_startup_lock`（仅 unix-socket transport 持有，`transport/unix_socket.rs:139-158`）；pid 后端 `app-server.pid` + `app-server.pid.lock` 预订锁 + 启动时间记录。
- 控制 socket 位于 `$CODEX_HOME/app-server-control/app-server-control.sock`，目录 0700、socket 0600。**鉴权仅靠文件权限，无 SO_PEERCRED**（peercred 仅出现在 IDE IPC，非 app-server 路径）。
- **死进程判定**：pid 记录含 `ps lstart` 启动时间，`process_matches_record` = `kill(pid,0)` 存在 且 启动时间一致，抗 PID 复用；stale pid 自动清除。

### 2.2 daemon 化方式

- 不是经典 daemon(3) 双 fork；是 tokio `Command::spawn` + `pre_exec{setsid()}`，stdin/stdout 置 null、stderr 重定向日志文件（`backend/pid.rs:169-182`）。**无 socketpair 首连接**——probe 走真实 socket，首个连接就是 daemon 命令的 probe 连接，随即 close。
- 强制 kill 用进程组 `kill(-pid, SIGKILL)`（`pid.rs:546-559`）。

### 2.3 执行模型（agent loop 在哪跑）

- agent loop 以 tokio async task 运行在 app-server 进程内：`tokio::spawn(submission_loop(...))`（`core/src/session/mod.rs:781-785`）；每个 thread 另有 1 个 listener task 事件扇出（`thread_lifecycle.rs:217-234`）。
- 命令执行由 app-server 进程内 `CommandExecManager` 直接 spawn 子进程（`utils/pty`），子进程放入独立进程组，终止走 `killpg(pgid, SIGKILL)`，父进程死亡由 `set_parent_death_signal`（pdeathsig）兜底。`src/bin/exec_server.rs` 只是 integration-test 夹具，不是独立常驻 exec 服务。
- 子代理（sub-agent）是从持久化 history fork 出的新 thread（进程内），非进程 fork（`ext/agent`、`core/src/thread_manager.rs:939-970`）。

### 2.4 会话生命周期

- 状态双写：进程内内存 `Session` 实时运行 + SQLite 落盘；完整可重放轨迹另以 JSONL 落盘（见 §3）。
- **client 断开不终止会话**：`ConnectionClosed` 只 spawn 一个 cleanup task；运行中的 turn 继续。unix-socket 多 client 模式 server 继续跑，仅 stdio 单 client 模式 EOF 时 break。
- **多 client 并发 attach**：thread 维护 `connection_ids: Vec<ConnectionId>` 订阅集合，出站经 outbound router 按连接广播（`thread_lifecycle.rs:165-190`）。
- **惰性卸载**：thread 无订阅者且 inactive 时，经 `THREAD_UNLOADING_DELAY`（30 分钟）后卸载内存、保留磁盘、可重挂。
- **resume 二分法**：线程已加载且在跑 → `resume_running_thread` 订阅重放；已卸载 → `resume_thread_with_history` 从历史重建 Session。

### 2.5 exit 语义

- **无 exit-empty、无空闲自退出**：server 常驻至收到信号。SIGTERM/SIGINT=Forceable，SIGHUP=GracefulOnly。
- 优雅停机：置 shutdown.requested、停止接收新连接、等待 running turn 归零、DisconnectAll、退出；二次信号强杀。daemon stop 发 SIGTERM，60s 后 SIGKILL，70s 超时。
- **未发现 PDEATHSIG**（app-server 本身未用，仅 linux-sandbox/pty 等用）——因 app-server 已 setsid 独立，kill daemon 命令进程不影响它。

### 2.6 IPC 传输

- 4 种传输：`Stdio` / `UnixSocket` / `WebSocket` / `Off`。Unix socket accept 后**再叠一层 WebSocket 升级**（`tokio_tungstenite::accept_async`），与 TCP websocket 完全同路径（`transport/unix_socket.rs:78-88`）。
- 消息格式：JSON-RPC 四元枚举（请求/通知/响应/错误），无二进制帧。stdio 为 JSONL 行帧，socket/ws 为每消息一个 text 帧。流式输出=一串小 notification 帧（`item/*/delta`），非 SSE、非原始 token 流——**流式是协议语义而非帧类型**。
- 版本协商 = JSON-RPC `initialize`（LSP 风格），传输层无专用版本号。
- 扇出不在 transport：transport 只按连接交付（每连接独立 writer + ConnectionId），扇出在 app-server 按「thread → connection_ids 集合」广播（`outgoing_message.rs`）。
- 本地传输**无 attach/cursor 断线续传**（只有 remote_control 有：`x-codex-subscribe-cursor` 头 + seq_id + Ack + base64 分片 ≤150KB）。

## 3. 数据与上下文实践

### 3.1 会话落盘：双轨（JSONL 轨迹 + SQLite 元数据）

- 轨迹文件：`rollout-<timestamp>-<conversation_id>.jsonl`，目录 `sessions/`；每行 `{ timestamp, ordinal, item }`，`item` 为枚举（SessionMeta / ResponseItem / InterAgentCommunication / Compacted / TurnContext / WorldState / EventMsg 等）。
- **持久化白名单策略**（`rollout/src/policy.rs::is_persisted_rollout_item`）：Message/Reasoning/FunctionCall/CallOutputs/Compaction/TurnContext 落盘；EventMsg 仅 TurnStarted/TurnComplete/TokenCount/ThreadGoalUpdated 落盘；**Error/Warning/RawResponseItem/RequestUserInput 等 transient 项不落盘**。
- SQLite `threads` 表：id、rollout_path、created/updated_at、model_provider、cwd、title、approval_mode、tokens_used、git_sha 等；另有 `logs` 表把 tracing 日志镜像进 SQLite。

### 3.2 反馈：codex 没有「反馈一等公民」

- `feedback` crate 不是用户评分，而是 4MiB 环形缓冲 + `feedback_tags` 的崩溃/问题上报（bug/bad_result/good_result/safety_check），携带日志与 rollout 附件发 Sentry，受用户同意门控。**不持久化用户 👍/👎**。
- History Notes（云端扩展，model-only 私有态）：工具描述明言「private model-only state…Never disclose…to the user」，`ToolExposure::DirectModelOnly`。
- `request_user_input`（用户插话）在 policy 中不落盘——**codex 轨迹缺「纠错对」**。

### 3.3 上下文管理

- 内存态 `ContextManager` 维护 oldest→newest 转录，按 `TruncationPolicy` 截断 FunctionCallOutput/CustomToolCallOutput。
- token 估算为字节启发式：≈4 bytes/token，图片/音频/加密内容特判（非精确计数）。
- 压缩（compaction）分本地（模型调用摘要）与远程（Responses V2 Memento）。`CompactedItem` 带 window_number/first/previous/window_id 形成**窗口链**；摘要作为最后一条用户消息（`SUMMARY_PREFIX`）。三阶段 StandaloneTurn/PreTurn/MidTurn，触发 Manual/Auto，原因 UserRequested/ContextLimit/ModelDownshift/CompHashChanged。
- token 预算三段式（`token_budget.rs`）：剩余 ≤ 阈值注入 TokenBudgetReminder；为 0 注入 AutoCompactFallbackPrompt；另有「跳过摘要直接换窗」的降级路径。超窗兜底：丢最旧 item（保留 cache 前缀）。

### 3.4 遥测：无训练回流

- `analytics` 事件极全（turn id、model、reasoning_effort、TurnStatus、tool 计数、token 分项、各阶段耗时），但只做产品/成本观测（`turn_cost_worker` 每 150s 轮询成本）。
- **未发现任何「遥测→训练数据」回流管道**；与 rollout JSONL 无耦合。

## 4. 对 wukong 的参考价值

### 4.1 可复用（采纳建议）

| # | codex 做法 | wukong 落地处 |
|---|---|---|
| 1 | pid 记录 + `ps lstart` 启动时间判定活性，抗 PID 复用 | daemon 监管 agent 实例子进程；stale 判定 |
| 2 | flock 分层锁（命令操作锁 + 启动锁 + pid 预订锁） | 多命令并发安全，无需常驻单例锁 |
| 3 | 状态双写：内存实时 + SQLite 落盘，resume 二分法（在跑→订阅重放 / 卸载→从历史重建） | session continuation（架构 §13） |
| 4 | token 预算三段式（提醒→降级摘要→直接换窗）+ 窗口链 | 数据契约 §5 上下文管理 |
| 5 | compaction 天然产出「长历史→摘要」对齐对 + 前后 token 数遥测 | 数据契约 §5：摘要本身是训练信号 |
| 6 | 持久化白名单策略：显式区分「该落盘的信号」与 transient 噪声 | 数据契约 §3 事件总表（哪些事件落盘） |
| 7 | socket 生命周期工程：connect 探测→stale 检测→启动文件锁→Drop 守卫删 socket | daemon IPC 双实例防护 |
| 8 | 流式=增量 notification 帧（`item/*/delta`），非帧类型 | agent 实例事件流的事件语义 |
| 9 | 增量即复放：多 client 订阅同一 thread 按连接广播 | TUI 重连/多 client attach |
| 10 | 窗口链 + 压缩即遥测，可对齐「原始 vs 压缩」 | 未来转换器的摘要样本来源 |

### 4.2 需警惕（不要照搬）

1. **无「每任务一子进程」**：agent loop 全在 server 进程内，单 agent 崩溃会影响同进程其他会话；wukong 的「每任务一个 agent 实例子进程」是更强的隔离，**不应照 codex 砍掉**。
2. **无 PDEATHSIG、无 exit-empty、无空闲自退出**：server 常驻靠手动 stop；wukong 若要让 daemon 被 kill 后不留孤儿、无人用时自退出，需自建机制（haomao 的 driver_gone 已覆盖一部分）。
3. **短命 spawner 而非常驻 daemon**：监管责任分散在每次命令 + pid 文件；wukong 常驻 daemon 的事件扇出/子进程监管定位不同，直接对照价值有限。
4. **socket 鉴权仅靠 0600**：同一 uid 下任何进程都能连；wukong 可叠加 SO_PEERCRED（架构 §13 已计划）。
5. **unix socket 上再叠 WebSocket** 明显更重（握手+帧开销）；wukong「socket + JSONL 行帧」更轻，不必模仿。
6. **30 分钟无订阅卸载**依赖「有连接即订阅」判定，client 断连场景易误卸；wukong 常驻 daemon 应显式区分 idle 与 detached。
7. **无会话级并发配额**（只靠 provider 限流）；wukong 需自行加限额闸门。

### 4.3 数据飞轮维度的关键结论

- codex 的 rollout JSONL 是**可重放轨迹**而非训练数据集；其持久化白名单刻意丢弃错误/用户插话——这些恰是 wukong 数据飞轮**最高价值的信号**（纠错对、失败样本）。
- codex 无反馈一等公民；wukong 若把 👍/👎/纠正落盘需自建（数据契约 §4）。
- codex 遥测与轨迹无耦合；wukong 应把两者在契约里统一（同一事件流既驱动产品 UI，又作为训练数据源）。
- 字节近似 ≠ 精确 token：训练时需用真实 tokenizer 重算。

## 5. 结论

codex app-server 对 wukong 的最大参考价值不在「进程模型」（两者分歧大：codex 单进程揉合，wukong 每任务子进程硬隔离），而在**生命周期工程与数据工程**：pid+启动时间活性判定、flock 分层锁、双写状态与 resume 二分法、token 预算三段式与 compaction 窗口链、持久化白名单策略。这些直接输入 wukong 的 daemon（M2.5）与数据契约（M3）设计。数据飞轮侧，codex 的空白（无反馈、丢弃纠错对、遥测与轨迹分离）正是 wukong 的差异化落点。
