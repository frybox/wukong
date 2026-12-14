# 类型与值示例

| 形式 | 结果 |
| --- | --- |
| `()` | unit 值，类型为 `unit` |
| `(float f32 A)` 或 `(float f64 A)` | IEEE 754 binary32 或 binary64 值 |
| `(array D T)` | 含 `D` 个 `T` 的定长数组类型 |
| `(array_of T E ...)` | 长度等于表达式个数的定长数组 |
| `(len S)` | 数组或切片的长度，类型 `usize` |
| `(at S I)` | 数组或切片中以下标 `I` 索引的元素 |
| `(record (N T) ...)` | 含一个或多个命名字段的结构化记录类型 |
| `(record_of ((N T E) ...))` | 每个字段一个带类型初始化式的记录值 |
| `(field E N)` 或 `(. E N)` | 记录 `E` 的字段 `N` |
| `(fn (T*) T Fx?)` | 参数类型、结果类型和 Effect 集合确定的函数类型 |
| `(type N (record (N T) ...))` | 模块局部的记录类型别名 |
| `(type N (enum V ...))` | 模块局部的名义枚举，`V` 为 `N` 或 `(N T)` |
| `(Type.Variant)` 或 `(Type.Variant E)` | 枚举构造；括号不能省略 |

## unit 与 never

`unit` 表示没有有意义的值，写法只有 `()`。函数体为空，或最后一个表达式是 `let`、`var`、`set`、`while`、`for`、两臂 `if` 时，都产生 `unit`。`let` 注解在当前版本必须写出。

`never` 是内部类型，表示不会正常产生值的表达式，例如 `return`。它不能写成源码类型；可以赋给任意类型，在统一 `if` 或 `match` 的分支类型时被另一类型吸收。

## 函数类型与函数值

函数类型按 `(fn (T*) T Fx?)` 书写，例如 `(fn (i32 i32) i32)`、`(fn () unit (effects file.read))`。Effect 还包括 `io.read`、`io.write`、`env.read`、`clock.read`、`random.read`、`file.write`、`process.exec`、`net.connect`、`net.listen` 和 `tool.call`；当前宿主已实现全部这些 Effect。`file.read` 授权按路径读取文件、目录和 cwd；`io.read` 授权从宿主读取字节通道，标准输入走这一项；`io.write` 授权写标准输出和标准错误。Effect 集合是类型的一部分：实参 Effect 集合是目标 Effect 集合的子集时，函数值可赋给目标类型；调用时调用者的 Effect 必须覆盖被调者的全部 Effect。

函数值只能是顶层函数名（可带包限定）或类型为函数类型的局部绑定。没有 lambda 和闭包。列表头可以是返回函数的表达式：

```ruyi
(module higher
  (fn inc ((x i32)) i32 (+ x 1))
  (fn apply ((f (fn (i32) i32)) (x i32)) i32 (f x))
  (fn main () i32 (apply inc 41)))
```

`(f x)` 中 `f` 是局部函数值，通过间接调用执行；`inc` 作为参数时被加载为函数值引用。

## 浮点数

每个浮点字面量都写出宽度，包括带类型构造器中的字面量。`A` 的 ASCII 十进制文法是 `-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?`。编译器把十进制直接舍入到声明宽度，并拒绝舍入为无穷的值。支持负零、次正规数与舍入到零。`+`、`-`、`*`、`/`、`<`、`>`、`<=`、`>=`、`=` 接受两个同宽浮点数；算术遵循 IEEE 754，可以溢出为无穷。`and` 和 `or` 是短路逻辑运算，两个操作数须为 `bool`，结果为 `bool`；`not` 是一元取反，操作数与结果都是 `bool`。`&`、`|`、`^`、`<<`、`>>` 只接受同宽整数，结果与左操作数同型；`<<` 和 `>>` 的右操作数按左操作数类型检查，负数或大于等于位宽的移位次数终止执行。

## 数组与记录

`D` 是无前导零的 ASCII 十进制 `usize`，`0` 本身除外。`(array_of i32)` 构造类型为 `(array 0 i32)` 的空数组。数组长度参与类型检查。`at` 先求序列再求下标，各求值一次；`I >= (len S)` 时终止执行。`for` 按下标顺序遍历数组和切片。

字段名必须是非保留 ASCII 标识符 `[A-Za-z_][A-Za-z0-9_]*`，在同一记录内唯一。字段名和对应类型相同、顺序不同时，两个记录类型仍匹配。字段初始化式按源码顺序求值。类型可以嵌套在数组、切片、Result 和记录中。

```ruyi
(module demo
  (fn sample () (record (count usize) (weights (array 2 f32)))
    (record_of ((weights (array 2 f32) (array_of f32 (float f32 0.25) (float f32 0.75)))
                (count usize 2))))
  (fn first () f32
    (at (. (sample) weights) 0)))
```

`sample` 的最后一个表达式就是返回值；`first` 用 `(. E N)` 读取字段。字段访问也可以写成 `(field E N)`。

## 动态数组、字符串构建与 JSON

`(vec T)` 是可增长的动态数组类型，按引用共享。`(vec_new T)` 创建空数组，`(vec_of T E ...)` 用实参创建，`vec_push` 追加，`vec_set` 以 `usize` 下标更新，`vec_pop` 返回 `(result T)` 并在空数组上返回 `EndOfInput`，`vec_clear` 清空。`len`、`at` 和 `for` 对动态数组与定长数组、切片一致；越界的 `at` 和 `vec_set` 终止执行。动态数组最多 1048576 个元素。

`StringBuilder` 是可变的 UTF-8 字节缓冲。`sb_new` 创建，`sb_append` 追加字符串，`sb_append_byte` 追加 `0` 至 `255` 的整数，`sb_len` 返回字节数，`sb_build` 返回当前内容的 `string` 且不清空缓冲。缓冲最多 16 MiB。

`format` 用模板和标量实参构造字符串：`{}` 顺序取实参，`{N}` 取第 N 个实参，`{{` 与 `}}` 表示字面花括号；整数支持 `{:x}`、`{:X}`、`{:o}`、`{:b}`，浮点支持 `{:.N}`（0 到 32 位小数）。`text_join` 用分隔符连接字符串序列，`to_string` 接受标量或 `Json`。

```ruyi
(module data (import std.io)
  (fn start () i32 (effects io.write)
    (let v (vec i32) (vec_of i32 1 2))
    (vec_push v 3)
    (let b StringBuilder (sb_new))
    (sb_append b (format "{}:{:x}" (len v) (int i32 255)))
    (let out (result unit) (std.io.print (sb_build b)))
    (match (vec_pop v)
      (ok last (if (= last 3) 0 1))
      (err e 2))))
```

`Json` 表示 `null`、`bool`、整数、浮点、字符串、数组或对象。`json_parse` 返回 `(result Json)`，`json_serialize` 生成紧凑 JSON，`json_type` 返回 `null`、`bool`、`int`、`float`、`string`、`array` 或 `object`。`json_get` 按对象键取值，`json_index` 按 `usize` 取数组元素，缺失返回 `NotFound`；`json_len` 返回字符串字节数、数组元素数或对象成员数。`json_as_string`、`json_as_int`、`json_as_float`、`json_as_bool` 只在类型匹配时成功，`json_as_float` 也接受整数。

```ruyi
(module payload
  (fn count ((value Json)) usize
    (match (json_get value "items")
      (ok items (json_len items))
      (err e 0)))

  (fn valid ((value Json)) bool
    (match (json_validate "{\"type\":\"object\",\"required\":[\"items\"]}" value)
      (ok u true)
      (err e false)))

  (fn roundtrip ((text string)) (result string)
    (let value Json (try (json_parse text)))
    (ok (json_serialize value))))
```

`count` 的 `err` 臂字面量沿用 `ok` 臂的 `usize` 类型。`json_validate` 的 schema 支持类型名字符串（`any`、`null`、`bool`、`integer`、`number`、`string`、`array`、`object`），以及含 `type`、`items`、`properties`、`required`、`minItems`、`maxItems`、`enum`、`const` 的对象。

解析输入上限 8 MiB、嵌套上限 128 层；语法错误、非有限数字、孤立代理项、无效 UTF-8 和尾随内容返回 `Invalid`。`json_of_float` 拒绝非有限浮点。JSON 对象保留重复键和书写顺序。

## 方法与 UFCS

调用 `(obj.method args)` 时，如果 `obj` 不是已导入的包别名，且 `method` 是当前模块的顶层函数，编译器把它改写为 `(method obj args)`。接收者是计算表达式时，直接写 `(method E args)`。

```ruyi
(module methods
  (fn twice ((x i32)) i32 (* x 2))
  (fn main () i32
    (let x i32 21)
    (x.twice)))
```

包限定名优先：`(std.math.square_i32 3)` 按包函数解析，不做 UFCS。

## 错误类型

`Error` 是内置错误类型，标签为 `Denied`、`Io`、`Invalid`、`EndOfInput`、`NotFound`。模块可以声明命名错误类型，`(errtype N ErrItem*)` 中每项要么是本地标签，要么是 `(includes TE)` 形式的直接成员错误类型：

```ruyi
(module app
  (errtype StorageError NotFound)
  (errtype NetworkError Timeout)
  (errtype AppError
    (includes StorageError)
    (includes NetworkError)
    InvalidPath))
```

`AppError` 拥有本地标签 `AppError.InvalidPath` 和两个直接成员错误类型。成员标签保留自己的类型身份，`StorageError.NotFound` 不会变成 `AppError.NotFound`；`AppError` 自身不定义 `NotFound`，在期望 `AppError` 的位置写 `.NotFound` 会解析到直接成员 `StorageError.NotFound`。包含关系不得成环，每个错误类型至少有一项。需要把内置错误并入自定义类型时写 `(includes Error)`：

```ruyi
(errtype AppError (includes Error) InvalidPath)
```

这样 `(err .Io)` 和 `(err .Invalid)` 可以直接构造 `(result T AppError)`，错误值仍保留 `Error.Io`、`Error.Invalid` 的身份。

模块级名字共用一个命名空间：导入别名、顶层函数名和错误类型名彼此不得重名，重复定义在声明处报错。错误标签位于所属错误类型内部，不占用模块级名字，因此不同错误类型可以各有 `NotFound`。局部绑定不得遮蔽任何顶层函数、错误类型、导入名或外层局部。

Result 类型写作 `(result T E)`，其中 `E` 必须是错误类型。`(result T)` 等价于 `(result T Error)`。一个 Result 只携带一个错误类型。

错误值由标签构成，写作 `.Tag`、`Type.Tag` 或 `pkg.Type.Tag`。`.Tag` 在当前预期错误类型中解析：先查该类型自身的标签，再查其直接成员；多个直接成员含同名标签时报歧义。`Type.Tag` 只查该类型自身的标签；包限定的 `pkg.Type.Tag` 由包解析器改写成内部限定名。错误值只支持 `=` 比较，比较的是完整的 `所属类型.标签` 身份。

```ruyi
(fn fail () (result i32 IoError)
  (err .NotFound))

(fn check ((e IoError)) bool
  (= e IoError.NotFound))
```

`(err Tag)` 构造失败的 Result，标签的所属类型须等于该 Result 的错误类型或是它的直接成员；错误值本身直接写作标签，例如 `(let e IoError .NotFound)`。

## 用户类型

`(type N (record (field T) ...))` 给结构化记录起一个模块内名字，之后的字段类型、`record_of`、`field` 都照常使用，类型按结构匹配，所以别名和匿名写法可以互换：

```ruyi
(type Point (record (x i32) (y i32)))
(fn offset ((p Point)) i32
  (+ (field p x) (field p y)))
```

`(type N (enum Variant ...))` 是名义枚举，变体按声明顺序编号。无载荷变体写裸名，有载荷变体写 `(Variant T)`，载荷只允许一个字段，需要多个值时用记录。载荷类型可以引用枚举本身，因此可以写递归结构：

```ruyi
(type Tree (enum Leaf (Node (record (left Tree) (right Tree)))))
(fn total ((t Tree)) i32
  (match t
    (Leaf 1)
    (Node n (+ (total (field n left)) (total (field n right))))))
```

构造枚举必须写成列表：`(Tree.Leaf)`、`(Tree.Node r)`。无载荷枚举支持 `=`，比较变体编号；载荷枚举必须用 `match` 取出内容。用户类型只在当前模块可见，跨包导出尚未支持。

## 工具 API

根模块可以用 `(tool FN "description")` 把顶层函数声明成工具。`FN` 只能接收一个记录参数，字段按名称排序后构成输入 schema：

```ruyi
(type EchoInput (record (text string) (times i32)))

(fn echo ((input EchoInput)) (result string)
  (effects io.write)
  (block
    (write_out (format "{} x{}\n" (field input text) (field input times)))
    (ok (field input text))))

(tool echo "Echo text")

(fn start () i32
  (effects tool.call)
  (match (tool_call "echo"
           (json_object "text" (json_of_string "hi")
                        "times" (json_of_int (int i32 2))))
    (ok result 0)
    (err e (if (= e .Denied) 1 2))))
```

`(tool_list)` 返回清单里的全部工具 JSON；`(tool_call NAME ARGS)` 按名称分发，返回 `(result Json)`。参数 JSON 按清单里的记录、数组和标量类型递归校验并转换，字段缺失或类型不符返回 `Invalid`；未知工具返回 `NotFound`；宿主拒绝或配额用尽返回 `Denied`。工具函数的结果按声明类型转成 JSON，Result 编码为 `{"ok":true,"value":...}` 或 `{"ok":false,"err":"错误标签"}`。

工具声明只允许出现在根模块。工具名就是函数名，描述上限 1024 字节。字节切片 `(slice u8)` 在参数和结果里都按 JSON 字符串编码。枚举、函数、能力、句柄和 `StringBuilder` 不能出现在工具参数或结果里。`ruyi tools` 打印清单，宿主用 `--allow-tool` 授权，`ruyi run` 的 `--steps`、`--tool-calls` 和 `--deadline-ms` 限制执行资源。

## Result 消除

`match` 接受 Result、bool 或用户枚举，分支都是表达式，值类型必须统一。Result 的两个臂是 `(ok N E)` 和 `(err N E)`，`err` 臂绑定到该 Result 的错误类型：

```ruyi
(fn limit ((text string)) i32
  (match (std.text.parse_u32 text)
    (ok n (match (convert i32 n)
            (ok v v)
            (err e 0)))
    (err e 0)))
```

bool 使用 `(true E)` 和 `(false E)`；枚举每个变体一个臂，无载荷写 `(Variant E)`，有载荷写 `(Variant N E)`。严格检查下三种匹配都要求臂齐全，枚举臂还不得重复：

```ruyi
(type Color (enum Red Green Blue))
(fn code ((c Color)) i32
  (match c
    (Red 1)
    (Green 2)
    (Blue 3)))
```

`try` 只用于返回 Result 的函数，成功时给出载荷，失败时立即把错误原样返回。只有来源错误类型等于当前函数的错误类型，或是它的直接成员时，`try` 才合法；不会沿成员链传递。`block` 不建立错误边界，`try` 始终针对整个函数的错误类型：

```ruyi
(fn load ((id i32) (url string)) (result string AppError)
  (let local string (try (storage.read id)))
  (try (network.fetch url))
  (ok local))
```

`storage.read` 返回 `(result string StorageError)`，`network.fetch` 返回 `(result unit NetworkError)`；两者都是 `AppError` 的直接成员，所以可以 `try`。当前版本允许丢弃 Result 值，尚未强制检查。
