# 悟空一期系统能力工作计划

本文把“悟空在 Linux 内核之上自行提供智能体运行系统”拆成可验收的阶段。目标是让如意程序直接完成标准输入输出、文件读写、进程执行、网络、环境变量、时钟、随机数、JSON、动态数组、字符串构建、通用模式匹配、用户自定义数据类型、脚本入口、命令行参数和工具调用，不依赖 shell、Python、TypeScript 或其他本地语言运行时。闭包和注释暂不进入本期。

## 范围说明

本仓库包含如意语言、字节码 VM、标准库和 `ruyi` 命令行，不包含猴头的实现。本计划先把猴头所需的系统能力做进如意和宿主边界；猴头自身的模型接入、会话与调度需要单独的实现仓库，不能由本仓库的测试覆盖。下文的“悟空一期”指如意运行系统这一半。

## 总体原则

- **能力显式声明。** 系统服务通过 Effect 进入函数类型，编译器检查调用链；宿主只授予清单允许的能力，运行时可以撤销。
- **宿主提供系统边界。** VM 不直接拼接 shell 命令，也不暴露文件描述符、socket 或进程句柄的原始内存。每个能力由宿主实现并记录审计事件。
- **先打通纵向切片。** 每个里程碑都必须包含语法、类型、字节码、VM、标准库、宿主、测试和文档，避免只增加无法执行的表面语法。
- **单一版本。** 语言处于初始定义阶段，Effect、类型和入口形态可以直接调整，不维护旧语法兼容层；每次调整同步更新规格、测试和文档。
- **默认拒绝。** 未声明 Effect、未授予能力、未配置资源限制时，宿主调用返回 `Denied`，而不是隐式降级到 shell 或本地运行时。

## 里程碑

| 阶段 | 范围 | 验收 |
| --- | --- | --- |
| M0 规格与 ABI | 确定 Host 接口、Effect 集合、能力授权、审计事件、错误映射和资源限制格式 | 规格和字节码 ABI 文档更新；宿主接口有单元测试；能力缺失路径可复现 |
| M1 进程接口 | 标准输出、标准错误、标准输入、命令行参数、环境变量、时钟、随机数 | 如意程序可打印、读取参数和环境变量、读取标准输入、取时间和随机数；CLI 与 VM 测试覆盖授权、拒绝和错误 |
| M2 文件系统 | 打开、读取、写入、追加、创建、删除、重命名、目录遍历、路径与 cwd | 能力区分只读/只写/读写；路径越界、符号链接和权限错误有明确 Result |
| M3 进程执行 | spawn、参数数组、环境、cwd、stdin/stdout/stderr 管道、退出状态、信号、超时 | 不经过 shell 就能执行程序并收集输出；无 shell 拼接；取消和超时有测试 |
| M4 网络（已完成） | TCP 连接/监听、DNS、读写、关闭；可选的 TLS 由宿主能力提供 | 本机回环测试通过；连接、读写、超时和拒绝路径有 Result 与审计 |
| M5 数据层（已完成） | 动态数组、字符串构建与格式化、JSON 值/解析/序列化、JSON schema 校验 | 可构造任意 JSON，解析后再序列化保持语义；动态数组可增长；格式化覆盖整数、浮点、字符串和转义 |
| M6 语言层（已完成） | 用户自定义记录/枚举类型、通用模式匹配、表达式入口、脚本入口、命令行参数入口 | 同一份前端支持 `ruyi run script.ruyi`、表达式入口和模块入口；匹配覆盖用户类型；旧模块入口兼容 |
| M7 工具 API 与安全（已完成） | 工具描述、参数 schema、JSON 与类型化记录互转、分发、超时/取消、审计与回放、资源配额 | 模型只写如意工具调用；宿主按声明授权；拒绝、超时、取消和审计可验证 |
| M8 标准库与工程化（已完成） | 文本、集合、JSON、时间、随机、文件、进程、网络工具库；包与版本策略；性能基准 | 不依赖外部运行时完成典型智能体任务；基准记录延迟、内存和系统调用次数 |

## M1 拆分与本轮范围

M1 先建立所有后续系统能力共用的宿主接口，再逐项增加服务：

1. **M1.1 Output/Env/Args。** Effect 从单一 `file.read` 扩展为集合；VM 增加宿主写标准输出、写标准错误、读环境变量和读命令行参数；标准库增加 `std.io.print`、`std.io.eprint`、`std.env.args`、`std.env.get`；`ruyi run` 支持 `--` 后的程序参数。
2. **M1.2 Stdin。** 把标准输入接入 `IoReadCap`，支持逐字节读取和 EOF；读取标准输入使用 `io.read`。
3. **M1.3 Clock/Random。** 增加单调时钟、墙上时钟和加密随机源；Effect 分别为 `clock.read`、`random.read`。
4. **M1.4 审计与配额。** 每次宿主调用记录能力、参数摘要、结果和耗时；为输出、参数、环境变量设置大小上限。

M1.1 的验收：

- 未声明 `io.write` 或 `env.read` 的函数调用被编译器拒绝。
- 未提供 Host 时，宿主调用返回 `Denied`，不崩溃。
- `ruyi run app.ruyi -- a b` 中程序能读到 `a`、`b`，打印到标准输出，退出码仍来自入口函数。
- 输出 UTF-8、空字符串、长字符串和写入失败路径有测试。
- 中英文规格、包文档、运行时文档和 README 同步。

M1.3 状态：已完成。`clock_mono_ns`、`clock_wall_ns`、`random_u64`、`std.clock` 和 `std.random` 已落地；宿主拒绝时返回 `Denied`。

M1.4 状态：已完成。`ruyi run --audit FILE` 记录能力名、参数长度与哈希、结果和耗时；写输出和环境变量读取有大小配额。

M1.2 状态：已完成。`std.io.stdin`、`stdin_cap`、`vm.Host.read` 和 `ruyi run` 的标准输入授权已落地；EOF 映射为 `EndOfInput`，无授权返回 `Denied`。

M1.1 状态：已完成。Effect 集合、`vm.Host`、四个宿主 opcode、`std.io.print/eprint`、`std.env.args/get`、`ruyi run ... -- ARG*`、编译器/VM/包/补全测试和 shell 验收均已落地。`process.exec` 已在 M3 接入；`net.connect` 仍只有 Effect 名称，宿主操作留给 M4。

## M2 文件系统

M2 增加一组统一的文件系统 opcode 和宿主回调，文件能力不再复用标准输入句柄：

1. **读取。** `fs_read_text`、`fs_read_bytes`、`fs_cwd` 需要 `file.read`；文本读取校验 UTF-8。
2. **写入。** `fs_write`、`fs_append`、`fs_remove`、`fs_rename` 需要 `file.write`。
3. **目录。** `fs_list` 返回排序后的目录项，`fs_exists` 返回布尔值，二者需要 `file.read`。
4. **沙箱。** 路径必须是相对路径；拒绝绝对路径、空段、`.`、`..` 和 NUL。宿主解析真实路径后再次确认位于 `--root` 内。
5. **配额与审计。** 单文件 8 MiB、单目录 4096 项；`fs.read`、`fs.write` 等操作写入审计流。

M2 状态：已完成。`fs_read_text`、`fs_read_bytes`、`fs_write`、`fs_append`、`fs_remove`、`fs_rename`、`fs_list`、`fs_cwd`、`fs_exists`、`std.fs`、`--root`、`Error.NotFound`、VM/编译器/包/shell 测试和文档均已落地。剩余风险是检查与打开之间的符号链接竞态，已在运行时文档中说明。

## M3 进程执行

M3 增加 `proc_run` 和 `proc_run_with` 两个 opcode 与宿主回调：

1. **直接执行。** 程序名和参数数组直接交给 `std.process.spawn`，不拼接 shell 命令；参数原样传递。
2. **管道。** stdout 和 stderr 同时收集，单路上限 1 MiB；stdin 先写入宿主临时文件，再作为子进程输入，上限 1 MiB。
3. **状态。** 返回记录包含退出码 `code`、信号 `signal`、`stderr` 和 `stdout`；被信号终止时 `code` 为 0，无法识别的状态 `code` 为 -1。
4. **环境与 cwd。** `run_with` 的 `cwd` 为空时继承，非空时按沙箱根解析；`env` 完整替换子进程环境，空数组表示空环境。
5. **配额与超时。** 参数最多 64 个、总长 64 KiB，环境最多 64 项、总长 64 KiB；默认超时 30 秒，`RUYI_PROC_TIMEOUT_MS` 可在 1 到 300000 毫秒间调整，超时终止子进程并返回 `Io`。
6. **审计。** 每次调用写 `process.exec`，记录程序名长度与哈希、结果和耗时。

M3 状态：已完成。`proc_run`、`proc_run_with`、`std.process.run`、`std.process.run_with`、宿主进程回调、超时、配额、审计、编译器/VM/shell 测试和文档均已落地。record_of 的运行期字段改为按名称排序存放，同时保留书写顺序的求值顺序；字段访问由类型检查阶段写入字段序号，修复了跨函数返回记录的字段读取。剩余风险是进程以宿主用户身份运行，第一版只提供 cwd 沙箱和参数/输出配额，没有 uid、seccomp 或 cgroup 隔离。

## M4 网络

M4 增加 `net_connect`、`net_dns`、`net_read`、`net_write`、`net_close`、`net_listen` 和 `net_accept` 七个 opcode：

1. **连接与 DNS。** `net_connect` 接收主机名或 IP 字面量和端口，返回 `NetConn`；`net_dns` 返回一个地址文本。两者需要 `net.connect`。
2. **监听与接受。** `net_listen` 绑定主机和端口并返回 `NetListener`；`net_accept` 接受一个连接。两者需要 `net.listen`，接受出的连接由 `net.connect` 的读写操作使用。
3. **读写与关闭。** `net_read` 单次最多 1 MiB，对端关闭返回 `EndOfInput`；`net_write` 接受字符串或字节切片；`net_close` 同时支持连接和监听器。
4. **句柄模型。** VM 只保存宿主分配的整数句柄，不接触文件描述符；同时存在的连接和监听器上限为 256，进程结束时统一关闭。
5. **配额与超时。** 单次读写 1 MiB，累计读写各 64 MiB；读取和写入默认超时 30 秒，`RUYI_NET_TIMEOUT_MS` 可在 1 到 300000 毫秒间调整。连接建立没有单独超时，由操作系统决定。
6. **审计。** 每次网络调用写 `net.connect`、`net.dns`、`net.read`、`net.write`、`net.close`、`net.listen` 或 `net.accept` 事件，记录目标、结果和耗时。

M4 状态：已完成。`std.net.connect/dns/read/write/write_bytes/close/listen/accept`、`NetConn`/`NetListener` 类型、`net.connect`/`net.listen` Effect、VM 宿主网络回调、句柄生命周期、配额、超时、错误映射、审计、编译器/VM/shell 测试和中英文文档均已落地。回环 echo、DNS、读取超时、连接拒绝和审计事件有自动化测试。剩余限制：本版本不提供 TLS；连接建立依赖操作系统超时；DNS 只返回一个解析地址。

## M5 数据层

M5 增加动态数组、字符串构建器、格式化、字符串连接和 JSON 操作：

1. **动态数组。** 新增 `(vec T)` 类型与 `vec_new`、`vec_of`、`vec_push`、`vec_set`、`vec_pop`、`vec_clear`。数组按引用共享，`len`、`at` 和 `for` 与定长数组一致；`vec_pop` 在空数组上返回 `EndOfInput`，越界 `at`/`vec_set` 终止执行，元素上限 1048576。
2. **字符串构建。** 新增 `StringBuilder` 类型与 `sb_new`、`sb_append`、`sb_append_byte`、`sb_build`、`sb_len`。构建器最多 16 MiB，`sb_build` 复制内容且不清空缓冲。
3. **格式化。** 新增 `format`、`text_join`、`to_string`；`format` 支持顺序、索引、花括号转义、整数进制和浮点小数位，模板或实参不匹配时终止执行。
4. **JSON。** 新增 `Json` 类型，以及 `json_parse`、`json_serialize`、`json_type`、`json_get`、`json_index`、`json_len`、`json_as_*`、`json_null`、`json_of_*`、`json_array`、`json_object`、`json_validate`。解析器接受 RFC 8259 子集并在语法、UTF-8、代理项或上限错误时返回 `Invalid`；序列化保持对象书写顺序。
5. **Schema 校验。** `json_validate` 支持类型名字符串和含 `type`、`items`、`properties`、`required`、`minItems`、`maxItems`、`enum`、`const` 的对象 schema；schema 非法或不匹配返回 `Invalid`。
6. **限制与诊断。** JSON 输入上限 8 MiB、嵌套上限 128 层，聚合数据上限 16 MiB；新增 opcode 187 至 218，加载器拒绝范围外指令。

M5 状态：已完成。`(vec T)`、`StringBuilder`、`Json` 类型，全部数据层 opcode、VM 引用计数与限额、`std.text` 包装函数、编译器/VM/引擎测试、中英文规格、类型、包、运行时和字节码 ABI 文档均已落地。测试覆盖数组增长、删除、越界、构建器追加、格式化转义与进制、JSON 解析/序列化往返、类型读取、对象构造、schema 接受与拒绝、语法错误和编译后字节码执行。剩余限制：JSON schema 只实现上列关键字；格式化模板错误以终止执行报告，不通过 Result 返回。

## M6 语言层

M6 让如意程序自己表达数据形状和控制流，不再借助外部脚本拼装：

1. **用户记录类型。** `(type N (record (field T) ...))` 是模块局部的结构化别名，字段访问与匿名 record 完全一致。
2. **用户枚举类型。** `(type N (enum Variant ...))` 是名义类型，变体按声明顺序编号；变体可带一个载荷字段，载荷可以引用枚举自身，从而表达递归结构。构造必须写成列表，`(Color.Red)` 与 `(Shape.Square 3)` 与普通应用同形。
3. **通用模式匹配。** `match` 从 Result 扩展为三种操作数：Result 沿用 `(ok N E)`/`(err N E)`，bool 使用 `(true E)`/`(false E)`，用户枚举每个变体一个臂。严格检查下 Result、bool 和枚举都要求臂齐全，枚举臂还必须互不重复。无载荷枚举支持 `=`，载荷枚举必须 match。
4. **表达式入口。** `ruyi run --expr EXPR` 把表达式作为 `start` 的返回值，退出码即该整数；宿主能力用可重复的 `--effect NAME` 显式声明。
5. **脚本入口。** 没有 `(module ...)` 外壳的源文件按脚本处理：可选首部 `(effects ...)` 作为默认效果集，声明必须在表达式之前，尾随表达式按顺序进入合成的 `start`，默认返回 0，末条为 `return` 时保留其值。脚本也可自带 `start`。
6. **命令行参数入口。** 入口函数的唯一参数声明为 `(slice string)` 时接收宿主参数列表，argv[0] 为源文件或字节码路径；字节码在函数标记里保留该签名，加载后同样生效。
7. **兼容与诊断。** 模块源、字节码格式（新增 `enum_new`/`enum_tag`/`enum_value`，opcode 219 至 221）和已有测试保持不变；补全与增量校验认识 `type`、`enum`、`record`，用户类型名进入类型补全；编辑中的不完整 match 不触发穷尽性错误。

M6 状态：已完成。`src/entry.zig` 负责三种入口的统一合成，`ruyi compile`、`ruyi run` 共用同一条包解析和类型检查路径；编译器新增用户类型表、枚举构造推断和 match 分派，字节码新增三个 opcode，VM 增加枚举聚合值；`tests/script.sh` 覆盖脚本、表达式、参数、记录/枚举、穷尽性、重复臂、递归枚举与字节码往返。`ruyi verify` 对文件形式的脚本做一次性校验；标准输入的增量校验仍只接受模块源。剩余限制：用户类型不跨包导出；闭包和注释按本期范围不实现。

## M7 工具 API 与安全

M7 把如意函数直接暴露为模型可调用的工具，并把授权、配额和审计放在宿主边界：

1. **工具声明。** 根模块用 `(tool FN "description")` 声明工具；`FN` 必须是只接收一个记录参数的顶层函数。记录字段按名称排序后生成 JSON Schema，整数带最小/最大值，字符串、字节切片、布尔、数组、记录、`Json`、unit 和 Result 递归展开；枚举、函数、能力、句柄和 `StringBuilder` 不能进入工具签名。描述上限 1024 字节。
2. **清单。** 编译器把类型表和工具清单写成 `{"version":1,"types":{...},"tools":[...]}`，作为符号常量存进字节码。Effect 表位于函数表之后，工具函数的能力对宿主可见。`ruyi tools SOURCE|PROGRAM.rbc` 打印清单，`ruyi replay AUDIT_FILE` 汇总审计事件。
3. **调用。** 语言内置 `(tool_list)` 和 `(tool_call NAME ARGS)`，都需要 `tool.call`；`std.tool.list/call` 是薄包装。参数 JSON 按清单里的记录和数组类型逐层转成 VM 值，工具返回值再按声明类型转回 JSON；Result 编码为 `{"ok":...}` 或 `{"ok":false,"err":"标签"}`。
4. **授权与配额。** 宿主通过 `vm.Host.tool` 决定是否放行；`--allow-tool NAME` 可重复，名单为空时允许清单里的全部工具。`--steps`、`--tool-calls` 和 `--deadline-ms` 分别限制指令步数、工具调用次数和总运行时间；未知工具返回 `NotFound`，参数不匹配返回 `Invalid`，宿主拒绝或配额用尽返回 `Denied`。
5. **审计。** 每次工具调用写 `tool.call` 的 begin/end 事件，记录工具名、参数长度与哈希、结果和耗时；拒绝和配额耗尽也留下完整事件对。截止时间用宿主单调时钟检查，不产生额外审计。

M7 状态：已完成。编译器、清单编码、VM 分发与 JSON/记录互转、宿主授权、步数/调用次数/截止时间配额、`ruyi tools`、`ruyi replay`、`tests/tools.sh` 和中英文文档均已落地。剩余限制：工具只在根模块声明；取消是执行级截止时间，没有单独的每工具取消回调；审计日志不保存参数原文。

## M8 标准库与工程化

M8 把已打通的能力整理成智能体可直接使用的库和工程基线，不增加新的系统边界：

1. **文本库。** `std.text` 增加 `equals`、`starts_with`、`ends_with`、`contains`、`index_of`、`trim`、`repeat`、`to_upper`、`to_lower`；全部为纯函数，按字节工作。`index_of` 找不到时返回 `NotFound`。
2. **JSON 与集合。** 新增 `std.json`，把解析、序列化、类型、长度、按键/下标取值和类型化取值收拢为稳定命名；新增 `std.collections`，为字符串切片提供 `contains` 和 `index_of`。动态数组仍由语言内置的 `vec_*` 和 `for` 操作。
3. **时间与随机。** `std.clock` 增加 `unix_ms`、`unix_seconds` 和 `monotonic_ms`；`std.random` 增加 `next_u32` 和拒绝采样的 `below(bound)`，`bound` 为 0 返回 `Invalid`。
4. **包与版本。** 修复导入模块内部非限定函数调用和 UFCS 调用，包函数可以调用同模块的辅助函数；局部绑定和参数不得遮蔽模块级函数、类型或导入。`docs/packages.md` 增加版本与兼容性策略：语言/字节码 `0.6`、标准库随编译器发布、本地包以摘要锁定、升级即更换摘要。
5. **性能基准。** 新增 `bench/` 的算术、JSON、文件读取和工具调用程序，`tests/bench.sh` 记录墙钟、峰值内存和可选系统调用数，`zig build bench` 单独运行，不阻塞常规测试。
6. **端到端任务。** 新增 `examples/agents/task_runner.ruyi`：读取任务 JSON，按 `steps` 数组逐个调用声明好的 `read_text`、`write_text`、`run_program` 工具，把每个结果写成 JSONL，并受宿主授权、配额和审计约束。`tests/agent.sh` 覆盖成功路径、工具拒绝、文件系统结果、进程输出和审计回放。

M8 状态：已完成。新增 `std.json`、`std.collections` 和 `std.text`/`std.clock`/`std.random` 扩展，包内兄弟函数调用与遮蔽检查修复，`tests/stdlib.sh`、`tests/agent.sh`、`tests/bench.sh`、`bench/` 和 `docs/benchmarks.md` 已落地；完整测试套件通过。剩余限制：进程、网络和文件工具库以标准库函数和示例工具集呈现，工具声明仍只能写在根模块；集合只覆盖字符串切片的两个常用查询，没有泛型容器抽象。

## 安全与审计契约

- **Effect。** 函数类型携带 Effect 集合；调用者的集合必须覆盖被调者。当前支持 `file.read`、`io.write`、`env.read`、`clock.read`、`random.read`、`file.write`、`process.exec`、`net.connect`、`net.listen`、`tool.call`。
- **Grant。** 宿主按请求构造能力对象。能力对象不可伪造，只能接收、复制和传递；声明 Effect 不授予能力。
- **Sandbox。** 文件路径、进程参数、网络地址、超时和内存/输出配额由宿主策略决定；VM 只看到经过检查的接口。
- **Audit。** 宿主调用产生结构化事件：能力名、请求摘要、结果、错误、耗时、进程/程序标识。审计日志与回放使用同一事件流。
- **失败映射。** 未授权返回 `Denied`，系统调用失败返回 `Io`，参数或格式错误返回 `Invalid`，输入结束返回 `EndOfInput`。需要区分“不存在”与“拒绝”时，优先新增错误标签，不改变已有标签语义。

## 实施顺序与依赖

- M0 先于 M1，避免每加一个系统调用就改一次 ABI。
- M1 先于 M2/M3/M4，因为文件、进程和网络都复用宿主调用、Effect、错误映射和审计。
- M5 先于 M6/M7，因为 JSON、动态数组和字符串格式化是工具 API 的数据基础。
- M6 的用户类型和通用匹配先于 M7 的类型化工具分发。
- M3 和 M4 可以并行，但都必须先有 M1 的宿主接口和 M2 的路径/句柄规则。
- 每个里程碑完成后运行 `zig fmt --check src build.zig`、`zig build test --summary all` 和对应 shell 验收。

## 主要风险

- **ABI 反复变动。** 用 Effect 集合和 Host 版本号一次定型；新增服务只追加 opcode 和能力名。
- **动态数据与现有值语义冲突。** 动态数组、字符串构建器和 JSON 树需要明确共享、复制和释放规则；先在 M5 做独立设计，再进编译器。
- **进程与网络阻塞 VM。** 宿主接口需要同步返回或可取消的异步模型；第一版可用阻塞宿主调用加超时，后续再引入事件循环。
- **安全边界被语言特性绕过。** 所有系统调用必须经过 Effect 检查和 Grant；禁止为方便实现而暴露原始 fd、指针或 shell 字符串。
- **工具 API 与模型输出耦合。** 先用类型化记录和 JSON schema 定义工具，再决定模型侧格式；不要把宿主私有协议写进语言核心。

## Effect 细化：io.read

读取通道不复用 `file.read`。`stdin_cap`、`read_byte`、`std.io.stdin` 和 `std.io.read` 使用 `io.read`；文件和目录读取继续使用 `file.read`。这样只读标准输入的智能体不会被授予沙箱文件读取权限，反过来只读文件的程序也不能消费标准输入。能力类型相应命名为 `IoReadCap`，表示宿主授予的字节读取通道。

编译器、VM 测试、shell 验收、标准库、两份规格、类型文档和包文档已同步。
