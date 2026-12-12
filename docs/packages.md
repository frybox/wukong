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

`std.math`、`std.text` 和 `std.io` 是内置导入别名。使用它们的模块要显式导入。它们的如意源码随 `ruyi` 发布，因此这些别名不需要清单行或依赖列表条目。只使用标准库的模块不需要清单。编译器构建决定标准库版本。

| 限定函数 | 参数 | 结果 | Effect |
| --- | --- | --- | --- |
| `std.math.min_i32` | `a i32`, `b i32` | `i32` | 纯 |
| `std.math.max_i32` | `a i32`, `b i32` | `i32` | 纯 |
| `std.math.square_i32` | `x i32` | `i32` | 纯，检查乘法 |
| `std.text.parse_u32` | `s string` | `(result u32)` | 纯，ASCII 十进制 |
| `std.io.read` | `cap FileReadCap` | `(result u8)` | `file.read` |

`std.io.read` 调用 `(read_byte cap)` 并返回其结果，包括读取错误。调用方须声明相同 Effect。函数体是表达式序列，最后一个表达式的值就是返回值。

```ruyi
(module reader
  (import std.io)
  (fn next ((cap FileReadCap)) (result u8) (effects file.read)
    (std.io.read cap)))
```
