# 悟空 · 如意语言

本仓库实现如意语言和 `ruyi` 工具链：验证、编译并运行如意程序。如意源码由独立的生成项目产出，不属于本仓库范围。如意聚焦悟空之上运行的应用语言，不做系统开发语言和 kernel 语言，产品定位与红线见[产品目标](docs/product-goals.md)。第一期由虚拟机执行寄存器式字节码，后续再支持独立可执行文件。命令的输入、产物和入口规则见[产品目标](docs/product-goals.md)。

## 第一期命令示例

`examples/settings.ruyi` 的 `start` 用 `std.text.parse_u32` 解析 `"42"`，将结果转换为 `i32`。在仓库根目录用 Zig 0.17 构建后，可直接运行源码，也可保存字节码后运行。

```sh
zig build
export PATH="$PWD/zig-out/bin:$PATH"
ruyi verify examples/settings.ruyi
ruyi verify < examples/settings.ruyi
ruyi run examples/settings.ruyi
ruyi compile examples/settings.ruyi -o /tmp/settings.rbc
ruyi run /tmp/settings.rbc --entry start
ruyi run examples/settings.ruyi --audit /tmp/ruyi-audit.jsonl -- 参数一 参数二
echo $?  # 预期退出码为 42
ruyi run --expr "(+ 40 2)"                # 表达式入口，退出码为 42
ruyi run --expr '(block (write_out "hi\n") 0)' --effect io.write
ruyi tools examples/settings.ruyi         # 打印工具清单
ruyi replay /tmp/ruyi-audit.jsonl         # 汇总审计流
zig build bench -Doptimize=ReleaseFast    # 运行性能基准
```

没有 `(module ...)` 外壳的源文件按脚本执行：可选首部 `(effects ...)` 声明默认效果，声明之后写尾随表达式，脚本按顺序执行并以 `return` 的值或 0 退出。脚本同样可以编译成字节码：

```sh
cat > /tmp/hello.ruyi <<'SAMPLE'
(effects io.write)
(write_out "hello\n")
(return 3)
SAMPLE
ruyi run /tmp/hello.ruyi
ruyi compile /tmp/hello.ruyi -o /tmp/hello.rbc
```

`verify` 读取标准输入时，每次接收一批字节便向标准输出写一行 JSON：`bytes` 是累计输入长度，`checked_bytes` 是最近一次通过语义检查的前缀长度。尚未解析的后置导入可使语义检查暂缓（`deferred_import`）。模块尚未闭合时还会给出光标类别 `focus_kind`、期望类型 `expected`、期望错误类型 `expected_error`、语法强制的下一段字节 `required_suffix`，以及按当前作用域和类型生成的 `completions` 候选；每个候选包含 `text`、`kind` 和 `detail`。输入结束且整个模块通过验证后返回 `{"status":"complete"}`。错误写到标准错误，进程以非零状态结束。`verify FILE` 成功时保持静默。

`compile` 默认将产物写在源码旁，例如 `app.ruyi` 生成 `app.rbc`；产物包含已解析的包依赖。`run` 默认调用 `start`，以返回值的低 8 位作为 Linux 进程退出状态；`--entry` 可以选择其他入口。入口的唯一参数声明为 `(slice string)` 时直接接收命令行参数列表，否则用 `std.env.args` 读取，两者首个元素都是脚本或字节码路径。`std.io.print`、`std.io.eprint`、`std.env.get` 分别写标准输出、标准错误和读取环境变量，声明对应 Effect 后使用。`std.fs` 提供读取、写入、追加、删除、重命名、目录遍历、目录创建、状态查询、路径检查和沙箱根查询；`--root DIR` 把文件操作限制在指定目录内。标准输入由 `std.io.stdin` 返回能力值，`std.io.read` 逐字节读取，两者需要 `io.read`；按路径读取文件需要 `file.read`。`std.process` 以参数数组直接执行程序并收集退出码、信号、标准输出和标准错误，可用 `run_with` 设置沙箱内工作目录、标准输入和替换环境；`spawn` 启动带管道的子进程，`read_stdout`/`read_stderr`/`write_stdin` 流式读写，`wait` 取退出状态，`kill` 与 `close` 负责取消和释放；`std.net` 提供 TCP 连接、监听、DNS、读写和关闭；`std.clock` 和 `std.random` 提供时钟与加密随机数，并有毫秒、秒和上界随机数辅助函数；`std.json` 提供解析、序列化、结构读取和类型化取值，`std.collections` 提供字符串切片查询；`--audit FILE` 输出逐次宿主调用的 JSON 审计记录，`ruyi replay` 可汇总这些事件。根模块用 `(tool FN "描述")` 把只接收一个记录参数的顶层函数声明为工具；编译器生成 JSON Schema 清单，`ruyi tools` 打印清单，`(tool_list)`/`(tool_call name args)` 和 `std.tool` 在程序内分发。宿主用 `--allow-tool NAME` 按名单授权，`--steps`、`--tool-calls` 和 `--deadline-ms` 限制执行资源，每次尝试写 `tool.call` 审计事件。数据层内置动态数组 `(vec T)`、`StringBuilder`、`format`、`text_join` 和 `Json`，支持 JSON 解析、序列化、类型读取、构造与 schema 校验；`std.text` 提供格式化、连接、标量转字符串、字节比较、前后缀、查找、裁剪、重复、按字节截取、拆分、替换和 ASCII 大小写转换；`and`/`or` 短路求值，`not` 取反；`&`、`|`、`^`、`<<`、`>>` 提供同宽整数位运算；`to_hex`/`from_hex` 提供十六进制编解码。`examples/agents/task_runner.ruyi` 演示不经过 shell 的端到端工具编排：读取任务 JSON，按步骤调用文件、进程工具，并把结果写成 JSONL；`tests/agent.sh` 覆盖授权、拒绝和审计。性能基准程序在 `bench/`，记录方式见[基准文档](docs/benchmarks.md)。语言层支持 `(type N (record ...))` 记录别名和 `(type N (enum ...))` 名义枚举，`match` 统一消除 Result、bool 和用户枚举，严格检查要求臂齐全。

## 本地推理引擎与模型选型

`wukong` 命令负责探测本机硬件并规划 `houtou` 调推一体引擎（推理与 LoRA 微调）与模型。设计见[硬件探测与 houtou 选型](docs/hardware-selection.md)。

```sh
zig build
wukong detect --json
wukong plan --catalog catalog.json --site hf --disk-free 107374182400
```

当前实现离线探测、目录解析、引擎构建匹配、模型资源估算与推荐、固定路径 URL 生成以及本机已有模型匹配；女娲目录下载与站点测速在后续阶段接入。

## 开发资料

- 用 `zig build` 构建工具，用 `zig build test` 运行仓库测试。
- 生成或检查如意源码时，使用 [v0.6 中文规格](docs/ruyi-spec.txt)或[英文规格](docs/ruyi-spec-en.txt)。表达式、函数类型、命名错误类型、数组、记录与浮点数见[类型示例](docs/types.md)。
- 解析本地依赖、校验哈希或导入标准库时，见[包与标准库](docs/packages.md)。文件读取、标准输入输出、环境变量和参数的宿主接口见[运行时](docs/runtime.md)。
- 编译器、字节码加载器和 VM 的 RUYI v3 实现规范见[如意字节码实现规范](docs/ruyi-bytecode-abi.md)。一期里程碑和标准库/版本策略见[阶段计划](docs/phase-2-plan.md)；性能基线见[基准文档](docs/benchmarks.md)。
