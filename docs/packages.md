# 本地包

一个包是一个源文件中的一个如意模块。在模块内，`(import util)` 让 `util` 对该模块的所有函数可见。`(util.twice 7)` 调用该模块的 `twice`。包函数都通过包名访问。非限定调用在当前模块内解析，可以指向当前函数或之前的函数。导入别名、顶层函数名和错误类型名共用一个模块级命名空间，彼此不得重名；局部绑定也不得遮蔽这些名字。导入按模块生效；需要间接依赖的调用方必须自己声明并导入该依赖。

## 示例

创建 `lib/util.ruyi`，字节必须完全一致，包括末尾一个换行。

```ruyi
(module util (fn twice ((x i32)) i32 (+ x x)))
```

把 `main.ruyi` 和 `ruyi.pkg` 放在 `lib` 的父目录。入口源文件可以任意命名。

```ruyi
(module app
  (import util)
  (import std.math)
  (fn start () i32
    (util.twice (std.math.square_i32 3))))
```

```lisp
(packages
  (root app (util))
  (pkg util lib/util.ruyi 7578c1cb6782f4e2805bb7b2847e73871ebbc3004faa7b6bd2b2043e2bec2bac ()))
```

在第一期命令契约下，`ruyi compile main.ruyi -o demo.rbc` 写出字节码。`ruyi run demo.rbc` 调用 `start`，以 18 退出。修改 `lib/util.ruyi` 后，运行 `sha256sum lib/util.ruyi` 并更新 `ruyi.pkg` 中的摘要以接受改动。

## 应用、函数值与 UFCS

跨包调用使用统一应用形式：列表头是包限定名时按包函数解析。包限定函数也可以作为函数值传递：

```ruyi
(module app
  (import util)
  (fn apply ((f (fn (i32) i32)) (x i32)) i32 (f x))
  (fn start () i32 (apply util.twice 9)))
```

`(obj.method args)` 在 `obj` 不是已导入包别名，且 `method` 是当前模块的顶层函数时，改写为 `(method obj args)`。计算出的接收者写成 `(method E args)`。字段访问使用 `(. E N)`，不要写成裸点号值。

## 跨包错误类型

导入的命名错误类型写作 `pkg.Type`，标签写作 `pkg.Type.Tag`；期望类型已知时也可以写 `.Tag`。当前模块可以用 `(includes pkg.Type)` 把它加入自己的直接成员，也可以用 `pkg.Type.Tag` 或 `.Tag` 构造错误值：

```ruyi
(module app
  (import storage)
  (errtype AppError (includes storage.StorageError) InvalidPath)
  (fn load ((id i32)) (result string AppError)
    (let data string (try (storage.read id)))
    (ok data)))
```

成员身份不会展开：`AppError` 只把 `storage.StorageError` 当作一个直接成员，`try` 因直接成员关系而合法，但 `AppError` 不复制 `storage.StorageError` 的标签。解析器给导入的错误类型分配内部名并改写 `includes`、类型位置和限定错误标签；前导点标签留给编译器按期望类型解析。标签所属类型在多包之间保持不同。包函数签名中的 Result 也按同样规则改写。

## 清单文法与解析

```text
manifest = (packages row*)
row      = (root module-name (alias*))
         | (pkg alias relative-path sha256 (alias*))
```

- 清单使用如意的 S 表达式词法。括号和 ASCII 空白分隔原子。除显式列表外，每个字段是单个原子。不支持引号和注释。
- 恰好一个 `root` 行命名入口模块。每个 `pkg` 行把一个本地别名绑定到路径和哈希。文件必须声明 `(module alias ...)`。别名是大小写敏感的如意标识符。根模块与本地包的名字互不相同。包路径和别名各自唯一。行顺序没有影响。
- 每行的最后一个列表命名该模块可以导入的本地包。列表中的每个名字都必须有 `pkg` 行，且在同一个列表中至多出现一次。`()` 只允许标准库导入。允许声明未使用的权限。每个模块对同一个别名只能导入一次。导入可以出现在模块函数之间的任意位置。
- 解析器在遇到第一个本地导入时打开入口源文件目录下的 `ruyi.pkg`。所有包路径都相对于该目录。路径由斜杠分隔的非空组件组成，组件只含 ASCII 字母、数字、`_`、`-` 或 `.`；`.` 和 `..` 非法。文件系统按普通符号链接语义处理。没有注册表、包搜索路径或版本选择。
- `sha256` 是整个文件字节的 64 字符小写十六进制 SHA-256，覆盖空白和行尾。解析器先读取并校验每个可达文件，再解析同一批字节。拒绝导入环。不可达的包仍需要合法的清单条目，但它们的文件不会被打开。
- 依赖按源码导入顺序深度优先发出，先于调用者；共享依赖只出现一次。解析器给导入的函数分配不同的内部名，并保留根函数的拼写和声明顺序。`--entry` 传入原始根函数名。生成的包函数名是实现细节。

## 内置标准库

`std.math`、`std.text`、`std.json`、`std.collections`、`std.io`、`std.env`、`std.clock`、`std.random`、`std.fs`、`std.process`、`std.net` 和 `std.tool` 是内置导入别名。使用它们的模块要显式导入。它们的如意源码随 `ruyi` 发布，因此这些别名不需要清单行或依赖列表条目。只使用标准库的模块不需要清单。编译器构建决定标准库版本。

| 限定函数 | 参数 | 结果 | Effect |
| --- | --- | --- | --- |
| `std.math.min_i32` | `a i32`, `b i32` | `i32` | 纯 |
| `std.math.max_i32` | `a i32`, `b i32` | `i32` | 纯 |
| `std.math.square_i32` | `x i32` | `i32` | 纯，检查乘法 |
| `std.text.parse_u32` | `s string` | `(result u32)` | 纯，ASCII 十进制 |
| `std.text.equals` | `a string`, `b string` | `bool` | 纯，逐字节 |
| `std.text.starts_with` | `s string`, `prefix string` | `bool` | 纯 |
| `std.text.ends_with` | `s string`, `suffix string` | `bool` | 纯 |
| `std.text.contains` | `s string`, `needle string` | `bool` | 纯 |
| `std.text.index_of` | `s string`, `needle string` | `(result usize)` | 纯，找不到返回 `NotFound` |
| `std.text.trim` | `s string` | `string` | 纯，去掉 ASCII 空白 |
| `std.text.repeat` | `s string`, `count usize` | `string` | 纯 |
| `std.text.to_upper` | `s string` | `string` | 纯，ASCII |
| `std.text.to_lower` | `s string` | `string` | 纯，ASCII |
| `std.text.format1` | `fmt string`, `a string` | `string` | 纯 |
| `std.text.format2` | `fmt string`, `a string`, `b string` | `string` | 纯 |
| `std.text.format3` | `fmt string`, `a string`, `b string`, `c string` | `string` | 纯 |
| `std.text.join` | `sep string`, `items (slice string)` | `string` | 纯 |
| `std.text.from_int` | `n i64` | `string` | 纯 |
| `std.text.from_float` | `n f64` | `string` | 纯 |
| `std.text.from_bool` | `n bool` | `string` | 纯 |
| `std.text.builder` | 无 | `StringBuilder` | 纯 |
| `std.text.append` | `b StringBuilder`, `s string` | `unit` | 纯 |
| `std.text.append_byte` | `b StringBuilder`, `n u8` | `unit` | 纯 |
| `std.text.length` | `b StringBuilder` | `usize` | 纯 |
| `std.text.build` | `b StringBuilder` | `string` | 纯 |
| `std.json.parse` | `text string` | `(result Json)` | 纯 |
| `std.json.stringify` | `value Json` | `string` | 纯 |
| `std.json.kind` | `value Json` | `string` | 纯 |
| `std.json.length` | `value Json` | `usize` | 纯 |
| `std.json.get` | `value Json`, `key string` | `(result Json)` | 纯 |
| `std.json.index` | `value Json`, `i usize` | `(result Json)` | 纯 |
| `std.json.as_string` | `value Json` | `(result string)` | 纯 |
| `std.json.as_int` | `value Json` | `(result i64)` | 纯 |
| `std.json.as_float` | `value Json` | `(result f64)` | 纯 |
| `std.json.as_bool` | `value Json` | `(result bool)` | 纯 |
| `std.json.get_string` | `value Json`, `key string` | `(result string)` | 纯 |
| `std.json.get_int` | `value Json`, `key string` | `(result i64)` | 纯 |
| `std.json.get_float` | `value Json`, `key string` | `(result f64)` | 纯 |
| `std.json.get_bool` | `value Json`, `key string` | `(result bool)` | 纯 |
| `std.collections.contains` | `items (slice string)`, `value string` | `bool` | 纯 |
| `std.collections.index_of` | `items (slice string)`, `value string` | `(result usize)` | 纯，找不到返回 `NotFound` |
| `std.io.print` | `s string` | `(result unit)` | `io.write` |
| `std.io.eprint` | `s string` | `(result unit)` | `io.write` |
| `std.io.stdin` | 无 | `IoReadCap` | `io.read` |
| `std.io.read` | `cap IoReadCap` | `(result u8)` | `io.read` |
| `std.env.args` | 无 | `(slice string)` | `env.read` |
| `std.env.get` | `name string` | `(result string)` | `env.read` |
| `std.clock.monotonic_ns` | 无 | `(result u64)` | `clock.read` |
| `std.clock.unix_ns` | 无 | `(result u64)` | `clock.read` |
| `std.clock.unix_ms` | 无 | `(result u64)` | `clock.read` |
| `std.clock.unix_seconds` | 无 | `(result u64)` | `clock.read` |
| `std.clock.monotonic_ms` | 无 | `(result u64)` | `clock.read` |
| `std.random.next_u64` | 无 | `(result u64)` | `random.read` |
| `std.random.next_u32` | 无 | `(result u32)` | `random.read` |
| `std.random.below` | `bound u64` | `(result u64)` | `random.read`，拒绝采样，`bound` 为 0 返回 `Invalid` |
| `std.fs.read` | `path string` | `(result string)` | `file.read` |
| `std.fs.read_bytes` | `path string` | `(result (slice u8))` | `file.read` |
| `std.fs.write` | `path string`, `data string` | `(result unit)` | `file.write` |
| `std.fs.append` | `path string`, `data string` | `(result unit)` | `file.write` |
| `std.fs.remove` | `path string` | `(result unit)` | `file.write` |
| `std.fs.rename` | `from string`, `to string` | `(result unit)` | `file.write` |
| `std.fs.list` | `path string` | `(result (slice string))` | `file.read` |
| `std.fs.cwd` | 无 | `(result string)` | `file.read` |
| `std.fs.exists` | `path string` | `(result bool)` | `file.read` |
| `std.process.run` | `program string`, `args (slice string)` | `(result (record (code i32) (signal i32) (stderr string) (stdout string)))` | `process.exec` |
| `std.process.run_with` | `program string`, `args (slice string)`, `cwd string`, `stdin string`, `env (slice string)` | 同上 | `process.exec` |
| `std.net.connect` | `host string`, `port u16` | `(result NetConn)` | `net.connect` |
| `std.net.dns` | `host string` | `(result (slice string))` | `net.connect` |
| `std.net.read` | `conn NetConn`, `max usize` | `(result (slice u8))` | `net.connect` |
| `std.net.write` | `conn NetConn`, `data string` | `(result unit)` | `net.connect` |
| `std.net.write_bytes` | `conn NetConn`, `data (slice u8)` | `(result unit)` | `net.connect` |
| `std.net.close` | `conn NetConn` | `(result unit)` | `net.connect` |
| `std.net.listen` | `host string`, `port u16` | `(result NetListener)` | `net.listen` |
| `std.net.accept` | `listener NetListener` | `(result NetConn)` | `net.listen` |
| `std.tool.list` | 无 | `Json` | `tool.call` |
| `std.tool.call` | `name string`, `args Json` | `(result Json)` | `tool.call` |

`std.io.stdin` 返回宿主授予的读取能力，`ruyi run` 把它接到标准输入；没有授权时 `read_byte` 返回 `Denied`。`std.io.read` 调用 `(read_byte cap)` 并返回其结果，包括读取错误。读取标准输入需要 `io.read`；`file.read` 只授权按路径读取文件、目录和 cwd，不授权标准输入。`std.io.print`、`std.io.eprint`、`std.env.args` 和 `std.env.get` 分别调用 `write_out`、`write_err`、`host_args` 和 `host_env`。调用方须声明相同 Effect。函数体是表达式序列，最后一个表达式的值就是返回值。

`std.tool.list` 与 `std.tool.call` 分别包装 `(tool_list)` 和 `(tool_call name args)`；工具声明、清单和授权见[类型示例](types.md#工具-api)。动态数组、字符串构建器、`format`、`text_join` 和 JSON 形式是语言内置表达式，不需要导入；`std.text` 的 `format1/2/3`、`join`、`from_*` 和 `builder`/`append`/`length`/`build` 只是对内置形式的薄包装。

`std.json` 把 JSON 内置形式收拢为可发现的命名：`parse` 与 `stringify` 互为逆操作，`kind` 返回 `null`、`boolean`、`integer`、`float`、`string`、`array` 或 `object`，`length`、`get`、`index` 读取结构，`as_*` 与 `get_*` 做类型化取值。`get_*` 在键缺失或类型不符时返回 `Invalid` 或 `NotFound`，由内层 `json_get`/`json_as_*` 决定。`std.collections` 为字符串切片提供 `contains` 和 `index_of`；动态数组的通用操作仍由 `vec_new`、`vec_push`、`vec_set`、`vec_pop`、`vec_clear` 和 `for` 提供。`std.text` 的 `equals`、`starts_with`、`ends_with`、`contains`、`index_of`、`trim`、`repeat`、`to_upper` 和 `to_lower` 都是纯函数，按字节或 ASCII 工作。

`std.clock.monotonic_ns` 返回单调时钟纳秒，`std.clock.unix_ns` 返回 Unix 墙钟纳秒，`unix_ms`、`unix_seconds` 和 `monotonic_ms` 提供常用单位。`std.random.next_u64` 返回加密随机数，`next_u32` 截取低 32 位，`below` 用拒绝采样返回小于上界的均匀值；宿主拒绝时都返回 `Denied`。`std.env.args` 的首个元素是 `ruyi run` 的源码或字节码路径，其后是 `--` 之后的参数。`std.env.get` 在变量不存在时返回 `Denied`。

`std.fs` 的路径相对于 `ruyi run --root DIR` 指定的沙箱根，默认为进程当前目录。绝对路径、空段、`.` 和 `..` 都会被拒绝并返回 `Denied`。宿主在解析真实路径后再次检查包含关系，防止通过符号链接逃逸。`std.fs.read` 要求内容是有效 UTF-8；`read_bytes` 返回原始字节。读取不存在的文件返回 `NotFound`，系统调用失败返回 `Io`，超出单文件大小配额返回 `Invalid`。`std.fs.list` 返回排序后的目录项名字，不包含 `.` 和 `..`。

`std.net` 提供阻塞式 TCP 客户端与服务端。`connect` 解析主机名或 IP 字面量并建立连接；`read` 单次最多读取 1 MiB，对端关闭返回 `EndOfInput`；`write` 与 `write_bytes` 单次最多写入 1 MiB；`close` 可关闭连接或监听器。`listen` 绑定地址，`accept` 接受一个连接。累计读写上限均为 64 MiB，句柄上限 256。读取和写入使用 `RUYI_NET_TIMEOUT_MS` 配置的超时，默认 30 秒；连接建立没有单独的超时，由操作系统决定。

`std.process.run` 直接以参数数组执行程序，不经过 shell；`run_with` 额外设置工作目录、标准输入和环境。`cwd` 为空表示继承，非空时必须是 `--root` 内的相对目录。`env` 完整替换子进程环境，空数组表示空环境；需要继承时使用 `std.process.run`。返回值记录退出码 `code`、信号 `signal` 和分别收集的 `stderr`、`stdout`。宿主限制参数最多 64 个、总长 64 KiB，标准输入 1 MiB，每路输出 1 MiB，环境最多 64 项、总长 64 KiB，默认超时 30 秒；`RUYI_PROC_TIMEOUT_MS` 可在 1 到 300000 毫秒间调整。

```ruyi
(module reader
  (import std.io)
  (fn next ((cap IoReadCap)) (result u8) (effects io.read)
    (std.io.read cap)))
```

## 版本与兼容性

如意当前的语言版本是 `0.6`，字节码头记录 `language_major = 0` 和 `language_minor = 6`；字节码格式版本独立，当前为 `3`。标准库与编译器一起发布，内置模块的源码由构建产物决定，没有独立的库版本号。标准库只做增量扩展：新增函数不改变已有签名；删除函数、改名或改变参数、结果和 Effect 会同步更新本页和规范。当前处于语言初始定义阶段，Effect 划分可以调整；`io.read` 管标准输入，`file.read` 管文件系统路径。

本地包没有版本字段。一个依赖由别名、相对路径、整文件 SHA-256 和允许导入列表唯一确定；升级就是替换文件并更新摘要，没有注册表、版本范围和自动选择。摘要变化视为不兼容变更，升级前应审查源码差异，再把新摘要提交到 `ruyi.pkg`。清单只锁定直接依赖，传递依赖由各包自己的清单行锁定；每个可达文件都会在解析前重新校验摘要。

字节码格式版本当前为 `3`；格式变更时提升版本号，加载器拒绝其他版本，不维护旧格式加载路径。新增操作码不改变旧操作码的编号。工具清单的 `version` 字段当前为 `1`；增加清单字段时提升该版本，旧加载器遇到未知版本会拒绝执行。
