# 如意运行时

第一期运行时由 RUYI 字节码 VM 提供。`ruyi run` 将源码或 `.rbc` 文件加载为 `bytecode.Program`，由寄存器式 VM 解释线性指令流。入口函数不接收参数，返回 `i32`，结果作为进程退出码。

字节码文件格式、类型表、函数表和 opcode 见[如意字节码实现规范](ruyi-bytecode-abi.md)。

## 值与聚合对象

VM 使用内部值表示整数、浮点数、布尔值、错误值、字符串、字节序列、数组、记录、Result、unit、函数引用、动态数组、字符串构建器和 JSON 树。聚合对象由 VM 管理引用计数，寄存器写入新值前释放旧值，函数返回时释放局部寄存器中的值。

错误值保存规范化的 `所属类型.标签` 符号，例如 `Error.Io`、`StorageError.NotFound`、`ruyi_pkg_0_LibError.NotFound`。源码中的 `.Tag` 和 `Type.Tag` 在编译时按期望类型补齐所属类型；同名标签属于不同错误类型时符号不同，比较和 `try` 传播都按完整符号识别。VM 内置失败映射为 `Error.Denied`、`Error.Io`、`Error.Invalid`、`Error.EndOfInput`、`Error.NotFound`。

`unit` 通过类型码 7 的常量加载，`()` 在源码中就是 unit 值。函数体按表达式序列降低，最后一个表达式的寄存器就是返回值；空函数体加载 unit。`return` 直接跳到函数返回。分支与 `block` 只执行选中路径或顺序路径。

`result_ok` 和 `result_err` 构造 Result，`result_try` 提取成功值并传播失败 Result，`result_match` 和 `result_value` 支持匹配和读取 Result 内容。`make_error` 从符号常量构造错误值，符号已由编译器规范化为 `所属类型.标签`。

动态数组与定长数组共用内部数组值；可增长数组以非零容量标记，`vec_push` 按需扩容，`vec_pop` 在空数组上返回 `EndOfInput`，越界 `vec_set` 终止执行，元素上限 1048576。字符串构建器使用独立的字节缓冲，追加上限 16 MiB；`sb_build` 复制当前内容，不清空缓冲。格式化、字符串连接和 JSON 序列化先写入临时缓冲，再复制为字符串。JSON 解析器是递归下降实现，输入上限 8 MiB、嵌套上限 128 层；字符串必须是有效 UTF-8，`\u` 代理对合并为一个码点，对象以交替的键值保存并按书写顺序序列化。`json_as_int` 只接受整数，`json_as_float` 接受整数或浮点，其余类型不匹配返回 `Invalid`。

## 函数值

函数值是指向函数表的引用。`load_function` 把函数索引写入目标寄存器，`call_indirect` 从寄存器读取被调函数，从连续寄存器读取实参，再把结果写入目标寄存器。直接调用仍使用 `invoke`。调用前编译器已经检查实参数量、类型和 Effect，VM 仍检查函数索引、参数寄存器和返回值。

## Capability

Effect 是编译期的权限类别声明，回答“这个函数可能使用哪类宿主能力”。Capability 是对某个具体资源的不可伪造引用和操作授权，回答“这次执行实际拿到了哪个通道或连接”。前者让权限沿调用链传播并在编译期检查，后者让授权可以显式传递、由宿主控制生命周期并撤销。只有 Effect 时，函数可以使用环境中全部同类资源；只有 Capability 时，资源使用无法在编译期审查。两者配合，才能同时得到静态可见的权限面和运行期的最小授权。

### 为什么需要 Effect 和 Capability

Effect 系统和对象能力都不是新概念：Koka、Unison 把 Effect 放进类型，E、Capsicum、seL4、WASI 使用 capability。主流通用语言通常不把它们放进类型系统，因为默认代码作者可信，权限交给操作系统、用户、容器和 seccomp 管理。如意的前提不同：

- **代码由模型生成，默认不可信。** 宿主无法逐行审查，需要在执行前知道程序可能申请哪些权限。
- **如意是底座，程序本身要执行系统操作。** 文件、进程、网络都由如意程序发起；宿主需要在每次调用上决定是否授权，不能只在进程启动时给一个粗粒度沙箱。
- **宿主能力可以裁剪。** 同一个 `.rbc` 可能运行在没有网络、只有只读文件或受限标准输入的环境，程序应在编译期就暴露依赖。

Effect 和 Capability 分别承担静态和动态两端：

- **Effect 是静态上限。** 它存在于函数类型中，沿调用链传播，编译期检查。入口的 Effect 集合给出静态调用链上的权限上限；通过 `tool_call` 动态调用的工具函数需要单独检查自己的 Effect。一个工具函数如果内部执行进程，它的类型就带 `process.exec`，调用者和宿主都能看到。
- **Capability 是动态凭据。** 它指称具体资源实例，不指称权限类别。`io.read` 只说明函数可能读字节通道；`IoReadCap` 才指向实际的标准输入通道。`NetConn` 同理，指向一条具体连接；两个连接是不同的 Capability，撤销其中一个不影响另一个。

两者缺一不可：只有 Effect，类别内的资源是环境权限；只有 Capability，权限面在运行前不可见，调用链无法静态检查。Effect 和 Capability 不替代沙箱和配额，宿主仍须执行真正的检查。

代价是注解负担、Effect 粒度偏粗（`file.read` 覆盖所有路径，靠 `--root` 细化）和不追踪数据流。当前规模是 11 个 Effect 位和一个正式 Capability 类型，成本可控；局部函数以后可以考虑推断，入口保持显式。

`IoReadCap` 是如意语言中的能力值，表示宿主授予的字节读取通道；标准输入是当前由 `ruyi run` 接入该通道的来源。`stdin_cap` 和 `read_byte` 需要 `io.read`，`read_byte` 指令通过 VM 传入的 `ReadGrant` 回调读取一个字节。宿主未提供读取授权时返回 `Denied`，系统 I/O 失败返回 `Io`，输入结束返回 `EndOfInput`。按路径读取文件、目录和 cwd 使用 `file.read`，与标准输入分开授权。

VM 的读取通道入口是 `vm.runWithReadGrant`。宿主提供上下文指针和读取函数，VM 只把能力作为值传给如意程序。路径打开、文件描述符管理和授权生命周期由宿主负责。

## 宿主接口

标准输出、标准错误、环境变量、命令行参数、标准输入和文件系统通过 `vm.Host` 暴露给程序。宿主提供上下文指针和写标准输出、写标准错误、读取环境变量三个回调，另有只读参数列表、可选的 `ReadGrant`、单调时钟、墙钟、不写审计的 `now_ns`、加密随机源回调，以及统一的文件系统回调 `fs`、进程回调 `proc`、流式进程回调 `proc_stream`、网络回调 `net` 和工具回调 `tool`。VM 把回调结果复制成内部值，因此宿主可以在调用返回后释放或复用缓冲区。没有宿主时，`write_out`、`write_err`、`host_args`、`host_env`、全部 `fs_*`、进程和网络操作返回 `Denied`；写失败返回 `Io`。`ruyi run` 把标准输入接到 `Host.read`，`std.io.stdin` 返回能力值，`read_byte` 再通过该授权逐字节读取；读取标准输入的函数声明 `io.read`，读取文件路径的函数声明 `file.read`，EOF 映射为 `EndOfInput`。时钟回调使用 `std.Io.Clock.awake` 和 `std.Io.Clock.real`，随机回调使用 `std.Io.randomSecure`；宿主拒绝或系统调用失败时返回 `Denied`。

文件系统回调接收操作码、一个或两个路径参数，返回字节、目录项列表、布尔值、文件状态（大小与文件类型）、unit 或错误码。`std.fs.mkdir` 通过父目录 fd 创建单个目录；`std.fs.stat` 先用 `openat2(O_PATH)` 打开目标，再对 fd 执行 `fstat`，不在打开前单独解析路径。VM 不持有 fd，也不自行解析路径。`ruyi run --root DIR` 在启动时把 `DIR` 解析为真实路径并打开为根目录；所有相对路径先经过词法检查，再解析真实路径并确认仍在根目录内。默认根是进程当前目录。`std.fs.cwd` 返回该根的真实路径，而非进程原始工作目录。

进程回调接收程序、参数数组、可选的相对 cwd、标准输入字节和可选的环境项列表。VM 不持有原始进程句柄，也不拼接 shell 字符串。宿主用 `std.process.spawn` 直接执行程序，stdout 和 stderr 通过管道同时收集，退出状态、信号和两路输出组成记录返回。cwd 先经过与文件系统相同的沙箱解析；环境项必须是 `NAME=VALUE`，且完整替换子进程环境。第一版采用阻塞宿主调用加超时：默认 30 秒，`RUYI_PROC_TIMEOUT_MS` 可调整，超时后终止子进程并返回 `Io`。

流式进程回调使用宿主分配的整数句柄管理子进程，VM 只保存句柄，不接触文件描述符。`proc_spawn` 用 `std.process.spawn` 建立 stdin、stdout、stderr 三条管道；`proc_read_out`/`proc_read_err` 通过 `std.Io.operateTimeout` 读取，当前 100 毫秒窗口内没有数据时返回空切片，管道关闭返回 `EndOfInput`；`proc_write_in` 写入 stdin；`proc_wait` 用非阻塞 `waitpid` 轮询退出状态，超过进程超时返回 `Io` 且句柄保留；`proc_kill` 发送 SIGTERM 并回收，`proc_close` 释放句柄并在必要时先终止。句柄上限 64 个，宿主退出时统一终止并回收。

网络回调使用宿主分配的整数句柄管理 TCP 连接和监听器，VM 只保存句柄，不接触文件描述符。`std.net.connect` 通过 `std.Io.net.IpAddress.resolve` 解析主机名并建立流；`listen` 绑定地址；`accept` 阻塞等待一个连接。读取和写入通过 `std.Io.operateTimeout` 应用超时；连接建立没有单独的超时，由操作系统决定。单次和累计配额由宿主检查。句柄在 `net_close` 或进程结束时关闭。TLS 不在本版本内。

## 原生扩展边界

### 设计约束

如意不提供通用 FFI。语言没有指针类型、外部函数符号、动态装载，也没有调用任意原生函数的表达式。程序接触宿主环境的唯一通道是 `vm.Host` 回调和对应的 Effect。这条约束把原生代码的执行权限留在宿主侧，使以下机制同时成立：

- Effect 在编译期检查，函数类型携带副作用集合，调用者必须覆盖被调者。
- 宿主在调用点决定允许或拒绝，并按能力写审计事件。
- 步数、工具调用次数和截止时间由 VM 统一执行。
- 路径沙箱、进程超时、网络句柄上限和写配额由宿主统一执行。
- `.rbc` 在函数表后携带每个函数的 `u16` Effect 掩码，原生依赖不进入字节码。

如果允许程序直接调用任意原生符号，Effect 无法描述该符号的实际副作用，审计只能记录符号名，配额无法限制原生代码内部的循环，沙箱对已经获得的指针和 fd 失效。集成现有原生库优先使用进程外方案。

### 字节码中的 Effect

RUYI v3 字节码在函数表之后保存 Effect 表：每条 `u16`，与函数表一一对应，位定义见[字节码实现规范](ruyi-bytecode-abi.md)。加载器校验未知位，并把它暴露为 `bytecode.Program.effects`，宿主可以在执行前读取。

这张表覆盖普通函数和工具函数。普通调用链的 Effect 由编译器向上传播，入口掩码给出静态可达调用的上限；工具函数通过 `tool_call` 在运行期调用，因此各自保留掩码，不能只看入口。

Effect 表记录编译期检查的结果，本身不是证明。被篡改的 `.rbc` 可以少报 Effect；需要信任分发产物时，应使用签名或重新编译。运行期的真正边界仍是 `Host` 回调和 Capability：缺少授权时调用返回 `Denied`。当前 `ruyi run` 不按 Effect 表拒绝程序，宿主嵌入 VM 时可以直接检查 `Program.effects`。

### 宿主 ABI 约定

`vm.Host` 是源码级 ABI：宿主与 `ruyi` 一起编译，不承诺跨编译器版本的二进制兼容。增加字段时新字段必须有默认值；删除字段、改名或改变语义时，同步更新所有宿主、本页、规格和测试。VM 单线程执行，同一个 `Host` 不被并发调用；回调不得重入同一个 VM。

- `context` 在整次执行期间有效，由宿主管理。
- 输入切片（路径、参数、请求体、工具名和 JSON）只在本次回调期间有效，VM 不保留；`args` 和 `args_get` 每次按需读取。
- 回调返回的字节、列表和记录由 VM 立即复制；宿主可以在返回后释放或复用缓冲区。
- 缺少必需回调或宿主拒绝时返回 `Denied`；系统调用失败返回 `Io`；参数、格式或配额错误按各能力定义返回 `Invalid`、`NotFound` 或 `EndOfInput`。
- 授权生命周期由宿主掌握；宿主让后续读取返回 `Denied` 即视为撤销。
- Effect 名称和回调签名属于语言版本面；改动时同步更新本页、规格、测试和语言版本号。配额是宿主策略，调整时更新本页和测试。

| 回调 | 返回 | 审计名 | 配额 |
| --- | --- | --- | --- |
| `write_out` | `bool`，false 映射为 `Io` | `io.write` | 单次 1 MiB，累计 16 MiB |
| `write_err` | `bool`，false 映射为 `Io` | `io.eprint` | 单次 1 MiB |
| `env_get` | `?[]const u8`，null 映射为 `Denied` | `env.read` | 名 4 KiB，值 64 KiB |
| `args_get` | `[]const []const u8` | `env.args` | 无 |
| `ReadGrant.read` | `ReadResult` | 当前不逐字节记录 | 无 |
| `fs` | `FsResult` | `fs.read`、`fs.write`、`fs.append`、`fs.remove`、`fs.rename`、`fs.list`、`fs.cwd`、`fs.exists` | 单文件读写 8 MiB，目录 4096 项 |
| `proc` | `ProcResult` | `process.exec` | 30 秒，64 个参数、总长 64 KiB，stdin 和每路输出各 1 MiB |
| `proc_stream` | `ProcStreamResult` | `process.spawn`、`process.read`、`process.write`、`process.wait`、`process.kill`、`process.close` | 64 个句柄，单次读写 1 MiB，读取窗口 100 ms，等待超时 30 秒 |
| `net` | `NetResult` | `net.connect`、`net.dns`、`net.read`、`net.write`、`net.close`、`net.listen`、`net.accept` | 256 个句柄，单次 1 MiB，累计读写各 64 MiB |
| `tool` | `ToolDecision` | `tool.call` 的 begin 和 end | 每次运行 1000 次调用 |
| `clock_mono_ns`、`clock_wall_ns` | `?u64`，null 映射为 `Denied` | `clock.mono`、`clock.wall` | 无 |
| `now_ns` | `?u64` | 不记录 | 无 |
| `random_u64` | `?u64`，null 映射为 `Denied` | `random.u64` | 无 |

### 第三方原生库

需要复用无法重写的 C 库时，把库放在独立进程中，通过窄接口调用，有两种形态：

1. **一次性 helper。** 原生可执行文件按参数和标准输入接收请求，把结果写到标准输出；如意侧用 `std.process.run` 或 `std.process.run_with` 调用。适合无状态、低频操作。可以再包一个 `(tool ...)` 函数，让模型通过 `tool_call` 使用，并复用工具清单、JSON schema、允许名单和审计。
2. **常驻本地服务。** 原生库作为独立进程运行，通过 Unix 域套接字或 localhost TCP 暴露窄协议；如意侧用 `std.net.connect` 访问。适合有状态、高频、需要复用连接或加载大型模型的库。宿主负责启动、健康检查、认证和关闭。

两种形态都使用独立子进程，与 VM 共享的只有序列化后的请求和响应。这样做的收益是内存隔离（库崩溃、泄漏或越界不会破坏 VM）、权限隔离（helper 只获得它需要的文件、网络和环境）、独立升级（替换库实现不需要重编如意程序）、审计边界清晰（每次调用对应一次进程启动或一次 RPC）以及语言无关（helper 可以用 C、C++、Rust、Zig 或现有 CLI 编写）。代价是序列化、延迟、进程生命周期和协议版本管理；低频调用用一次性 helper，高频调用用常驻服务。

只有当库属于受信任的平台代码、测量显示 IPC 成本不可接受，并且能力可以收敛成窄回调时，才增加新的 `Host` 回调和 Effect，把库接入进程内。这仍属于宿主能力，不属于通用 FFI。

### 扩展清单延期

暂不定义原生扩展包的 manifest、加载器和 ABI。等出现第一个必须集成的原生库时，按该库的类型、调用频率和隔离要求设计；现在预留会提前扩大攻击面，也没有真实用例约束。选择顺序是：现有标准库、进程外 helper、常驻服务、新增 `Host` 回调，最后才考虑进程内扩展。

## 工具分发

工具清单由编译器写进字节码的符号常量，头格式不变。VM 第一次遇到 `tool_list` 或 `tool_call` 时解析清单，缓存类型表、工具名、参数记录类型和结果类型；未知工具返回 `NotFound`，JSON 与记录/数组/标量互转失败返回 `Invalid`。工具函数仍走普通 `invoke`，因此递归深度、步数和截止时间限制同时生效。

`tool_call` 在调用前把参数序列化为紧凑 JSON 并发出 begin 事件，宿主回调返回 `allow` 或 `deny`；结束后发 end 事件。调用次数、指令步数和绝对截止时间分别是 `Options.max_tool_calls`、`max_steps` 和 `deadline_ns`。宿主拒绝和配额耗尽都返回 `Denied`，拒绝不会执行工具函数。

`ruyi run` 构造宿主上下文，使用 `std.Io.File.stdout()`、`std.Io.File.stderr()` 和 `std.process.Init.environ_map`，并把 `--` 之后的参数连同脚本路径组成 `argv`。Effect 检查在编译期完成；字节码加载器校验格式、Effect 位的已知集合、opcode 和寄存器合法性。`--steps`、`--tool-calls`、`--deadline-ms` 和 `--max-memory-mib` 设置执行配额，`--allow-tool NAME` 可重复并构成工具允许名单；名单为空时允许清单里的全部工具。`--allow-effect NAME` 也可重复，出现后执行期允许掩码从空集开始累加，入口函数、普通调用和工具函数都必须落在该掩码内；未列出的通道在执行前返回 `EffectDenied`，嵌入宿主用 `vm.Options.allowed_effects` 设置同一策略。VM 的存活值统一经过 `quota.Quota` 计数，默认上限 64 MiB；配额拒绝映射为 `MemoryLimit`，宿主真实的内存不足仍报告 `OutOfMemory`。

文件操作在 Linux 上通过 `openat2` 和 `RESOLVE_BENEATH | RESOLVE_NO_MAGICLINKS` 打开，路径解析与打开由内核一次完成，不会在 `realpath` 和 `open` 之间被符号链接替换；内核不支持 `openat2` 时返回 `Denied`。`--allow-proc` 限制 `process.exec` 的可执行文件，`--proc-uid`/`--proc-gid` 设置子进程身份；`--allow-host` 限制网络主机，`--allow-env` 限制环境变量读取。这些名单为空时保持原有放行行为，嵌入宿主应显式设置。

审计事件带从 1 开始连续递增的 `seq`；设置 `--trace-id` 或 `RUYI_TRACE_ID` 时同时带 `trace`，供猴头关联模型请求与如意执行。`ruyi replay FILE` 校验事件序号连续性并汇总能力与工具调用。`--seed N` 把 `random_u64` 切换为 SplitMix64 序列，`--fixed-clock-ns N` 让单调时钟、墙钟和截止时间检查都使用同一固定值，从而让依赖时钟和随机数的程序可重复执行；真实时间与截止时间语义需要去掉这两个选项。

## 审计与配额

`ruyi run --audit FILE` 把每次宿主调用写成一行 JSON：`cap`、参数长度 `arg_bytes`、参数 Wyhash `arg_hash`、`ok` 和耗时 `ns`。日志不保存参数原文。审计写失败不会改变程序结果，只在结束时向标准错误报告。

宿主对单次写设置 1 MiB 上限、对进程总写设置 16 MiB 上限，环境变量名上限 4 KiB、值上限 64 KiB，单文件读取和单次写入上限 8 MiB，单目录遍历上限 4096 项，进程参数最多 64 个且总长 64 KiB，标准输入和每路进程输出上限 1 MiB，进程环境最多 64 项且总长 64 KiB，流式进程句柄最多 64 个，网络句柄最多 256 个，单次读写 1 MiB，累计读写各 64 MiB。超限的写返回 `Io`，超限或超长的环境变量读取返回 `Denied`，超限的文件和目录返回 `Invalid`。

文件系统调用也写审计事件：`fs.read`、`fs.write`、`fs.append`、`fs.remove`、`fs.rename`、`fs.list`、`fs.cwd`、`fs.exists`。进程调用写 `process.exec`，摘要使用程序名；流式进程写 `process.spawn`、`process.read`、`process.write`、`process.wait`、`process.kill`、`process.close`；网络调用写 `net.connect`、`net.dns`、`net.read`、`net.write`、`net.close`、`net.listen` 和 `net.accept`。工具调用为每次尝试写一对 `tool.call` 事件，字段包括 `tool`、`phase`（`begin` 或 `end`）、`arg_bytes`、`arg_hash`、`ok` 和 `ns`；未知工具、拒绝和配额耗尽也写 begin，已执行的调用再写 end。事件只记录参数的长度和哈希。

`ruyi replay AUDIT_FILE` 读取同一 JSONL 流，输出事件总数、按能力名计数，以及每个工具的 begin/end/denied/failed 计数。它不重新执行程序，也不恢复参数原文。

`ruyi run` 默认最多执行一亿条指令、一千次工具调用；`--steps` 和 `--tool-calls` 覆盖这两个上限，零表示禁止工具调用。`--deadline-ms` 设置从启动开始的相对截止时间，超时返回 `Deadline`，步数超限返回 `StepLimit`。截止时间每 1048576 条指令检查一次，宿主没有 `now_ns` 或单调时钟时忽略。

沙箱在调用时解析真实路径，因此仍存在检查与打开之间的符号链接竞态窗口。当前版本把“不跟随符号链接逃逸”作为尽力而为的边界；需要强隔离时，应把 `--root` 指向专用目录，并配合操作系统级挂载或用户隔离。

## 执行边界

整数除零、整数溢出、数组越界、非法字节码、无效指令、非法格式模板和超出集合上限会终止当前执行。`convert`、JSON 解析、JSON schema 校验、缺失的对象键或数组下标等语言规定的可恢复失败通过 Result 返回。

运行测试：

```sh
zig build test
```
