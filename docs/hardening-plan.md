# 如意安全与自足计划（M9–M15）

本文承接[悟空一期系统能力计划](phase-2-plan.md)的 M0–M8。M9 之后不再增加新的系统调用面，先把已有能力变成可安全承载模型生成代码的执行底座，再补齐智能体日常使用所需的缺口。

## 边界决定

**模型能力归猴头。** 如意不增加 `model.call` Effect、模型 opcode 或模型 Host 回调。猴头负责模型接入、提示与上下文、会话、调度、子代理和工作流；如意负责验证、编译、执行，以及把文件、进程、网络和工具调用记录到审计流。

这个边界要求猴头通过窄接口使用如意：

- 模型生成的如意程序由猴头交给 `ruyi verify`/`ruyi compile`/`ruyi run`。
- 猴头把模型请求和响应写入自己的审计流，并用同一 trace id 关联如意的审计事件。
- 如意程序需要模型结果时，通过工具调用、文件、命令行参数或宿主注入的输入获得；如意语言不接触模型协议。
- 需要 HTTPS 的模型调用留在猴头进程；如意只保留 TCP、DNS 和本地进程能力。若后续要让如意程序直接访问 HTTPS，再单独增加 TLS 宿主能力并更新语言版本。
- **token 与文本的转换归猴头。** 模型 tokenizer、token 流到 UTF-8 文本的解码、以及约束解码所需的 token 级掩码都由猴头按具体模型处理。如意编译器的输入继续是 UTF-8 文本，字节码保持 tokenizer 无关；如意不增加 token opcode 或 tokenizer 表。

闭包、注释和语言内结构化并发继续按一期决定延期。程序间编排由猴头负责；如意保持单线程、可审计的执行单元。

## 原则

- **不可信字节码。** `.rbc` 与源码一样来自生成侧，加载器必须先验证再执行。
- **先验证后授权。** 加载期检查结构、寄存器、操作数和 Effect 一致性；执行期再按宿主策略拒绝未授权能力。
- **默认拒绝。** 宿主没有显式允许的 Effect、工具、路径、主机或环境变量不可使用。
- **可计量。** 步数、工具调用、截止时间、内存和宿主侧配额都有明确上限和错误映射。
- **可回放。** 审计事件记录足够复现一次执行；模型事件由猴头用 trace id 关联。
- **单一版本。** 当前仍是语言初始定义阶段，格式和安全语义可以直接调整，不维护旧字节码兼容层。

## 里程碑

| 阶段 | 范围 | 验收 |
| --- | --- | --- |
| M9 字节码验证器（完成） | 寄存器、操作数、跳转目标、常量/函数索引、直接调用 Effect 一致性 | 构造过的 `.rbc` 被加载器拒绝；合法程序全部通过；无 panic |
| M10 Effect 执行策略（完成） | `Options.allowed_effects`、`--allow-effect`、入口与工具函数检查 | 未声明的 Effect 在执行前被拒绝；工具函数按自身掩码授权 |
| M11 内存与资源配额（完成） | VM 总分配预算、分配失败映射；子进程资源限制并入 M12 | 分配风暴返回受控错误；宿主可设置内存上限 |
| M12 宿主隔离（部分完成） | 文件路径 `openat2(RESOLVE_BENEATH)`、进程/主机/环境允许名单、子进程 uid/gid；seccomp、cgroup、namespace 待后续 | 越界路径、符号链接逃逸、未授权程序/主机/环境读取被拒绝 |
| M13 审计与回放（部分完成） | 审计序号、trace id、可注入种子和固定时钟、回放完整性检查；完整宿主调用重放待后续 | 同一审计流可检查连续性；模型事件由猴头按 trace id 关联 |
| M14 诊断与生成集成（部分完成） | 字节码单字节变异测试；常量类型和长度字段的加载期校验；随机模糊测试和源码范围待后续 | 加载器遇到任意字节翻转都返回错误而不 panic |
| M15 标准库与语言缺口（部分完成） | 已加入 `mkdir`/`stat`、`and`/`or`/`not`、位运算、`split`/`replace`/`substring`、十六进制编解码、进程流式输出与取消；流式文件、通用编码、跨包用户类型待后续 | 典型智能体任务不依赖外部运行时 |

## M9 验收细节

加载器在返回 `Program` 前执行全量验证：

1. 函数记录的 `registers >= params`，函数名是符号常量，结果类型是类型名常量，代码区间位于指令数组内。
2. 每条指令的 `dst` 和读取的寄存器都小于函数的 `registers`。
3. 连续寄存器区间（`make_array`、`make_record`、`invoke`、`call_indirect`、`vec_of`、`format`、`json_array`、`json_object`）不越界。
4. 跳转目标位于当前函数代码区间内，且不会造成 `pc - 1` 下溢。
5. 常量索引、函数索引和 `convert` 的类型常量在合法范围内。
6. 指令所需的 Effect 是所属函数掩码的子集；`invoke` 的被调函数掩码是调用者掩码的子集。
7. 未知 opcode、保留 opcode 和非法 `enum_new` flags 继续被拒绝。

验证失败统一返回 `error.InvalidBytecode`，由 CLI 报告为无效字节码。

## M10 验收细节

- `vm.Options.allowed_effects` 是本次执行允许的 Effect 掩码，默认包含全部已知位。
- `ruyi run --allow-effect NAME` 可重复；出现该选项时，掩码从空集开始累加，只允许列出的 Effect。
- 入口函数、普通调用和工具函数都按掩码检查；工具函数的检查发生在 `tool.call` begin 审计之前。
- `--expr` 的 `--effect NAME` 继续表示源码声明；`--allow-effect` 表示宿主策略，两者互不替代。
- 测试覆盖：未声明 `io.write` 的入口被拒绝；工具函数带额外 Effect 时被拒绝；允许后正常执行。

## M11–M15 约束

- M11 先做计数分配器，所有 VM 分配走同一个预算；预算耗尽返回受控错误，不 panic。
- M12 的文件部分优先替换为 `openat2(RESOLVE_BENEATH)` 或 fd 相对操作，消除检查与打开之间的符号链接竞态。
- M12 的进程部分先提供允许名单和 uid/gid；没有隔离配置时默认放行，嵌入宿主应显式设置允许名单。seccomp、cgroup、namespace 启动器待后续。
- M13 的完整事件记录要考虑敏感数据：默认记录长度、哈希和可配置的脱敏字段，不默认落盘参数原文。
- M14 的 JSON 诊断与现有 `verify` 反馈兼容；错误码稳定后写入规格和包文档。
- M15 的语言改动同步更新中文规格、英文规格、类型文档、字节码 ABI 和测试。

## 当前实现状态

- 文件系统：Linux 上 `read`、`write`、`append`、`remove`、`rename`、`list`、`exists` 全部通过 `openat2` 打开；`RESOLVE_BENEATH | RESOLVE_NO_MAGICLINKS` 由内核拒绝绝对路径、`..` 逃逸和 magic link。不支持 `openat2` 的内核返回 `Denied`，不回退。
- 进程：`--allow-proc` 按完整路径或 basename 精确匹配；`--proc-uid`、`--proc-gid` 传给 `std.process.spawn`。seccomp、cgroup 和 namespace 尚未接入。
- 网络：`--allow-host` 对 `connect`、`listen`、`dns` 生效，主机名比较不区分大小写。
- 环境变量：`--allow-env` 限制 `std.env.get`；`std.env.args` 不受影响。
- 审计：每条事件带连续 `seq`；设置 `--trace-id` 或 `RUYI_TRACE_ID` 时带 `trace`。`ruyi replay` 校验序号连续性。
- 确定性：`--seed N` 让 `random_u64` 走 SplitMix64；`--fixed-clock-ns N` 让两个时钟和截止时间检查使用同一固定值。
- M15 已落地：`std.fs.mkdir` 走父目录 fd 的 `createDir`；`std.fs.stat` 走 `openat2(O_PATH)` 加 `fstat`，返回 `is_dir`/`is_file`/`size`；`and`/`or` 在字节码中短路，`not` 用布尔比较实现；`&`/`|`/`^`/`<<`/`>>` 按声明宽度执行整数位运算，有符号右移使用算术右移；`std.text` 增加按字节的 `substring`、按非空分隔串的 `split`、全量 `replace` 和 `to_hex`/`from_hex`；`std.process.spawn` 启动三条管道，`read_stdout`/`read_stderr`/`write_stdin` 流式读写，`wait` 取退出状态，`kill` 取消子进程，`close` 释放句柄。流式文件、通用编码和跨包用户类型仍待实现。

## 风险

- **验证器与编译器不同步。** 每个新增 opcode 必须同时更新验证器、Effect 映射和测试；否则加载器会拒绝合法程序。
- **策略默认值影响现有 CLI。** `--allow-effect` 采用显式启用，默认保持当前行为；嵌入宿主应主动设置 `allowed_effects`。
- **宿主隔离依赖平台。** `openat2`、seccomp 和 cgroup 需要 Linux 版本和权限；不可用时返回 `Denied`，不回退到无隔离执行。
- **回放完整性与隐私冲突。** 默认记录摘要，需要复现的任务显式开启参数记录并承担脱敏责任。
