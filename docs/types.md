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

## unit 与 never

`unit` 表示没有有意义的值，写法只有 `()`。函数体为空，或最后一个表达式是 `let`、`var`、`set`、`while`、`for`、两臂 `if` 时，都产生 `unit`。`let` 注解在当前版本必须写出。

`never` 是内部类型，表示不会正常产生值的表达式，例如 `return`。它不能写成源码类型；可以赋给任意类型，在统一 `if` 或 `match` 的分支类型时被另一类型吸收。

## 函数类型与函数值

函数类型按 `(fn (T*) T Fx?)` 书写，例如 `(fn (i32 i32) i32)`、`(fn () unit (effects file.read))`。Effect 集合是类型的一部分：实参 Effect 集合是目标 Effect 集合的子集时，函数值可赋给目标类型；调用时调用者的 Effect 必须覆盖被调者的全部 Effect。

函数值只能是顶层函数名（可带包限定）或类型为函数类型的局部绑定。没有 lambda 和闭包。列表头可以是返回函数的表达式：

```ruyi
(module higher
  (fn inc ((x i32)) i32 (+ x 1))
  (fn apply ((f (fn (i32) i32)) (x i32)) i32 (f x))
  (fn main () i32 (apply inc 41)))
```

`(f x)` 中 `f` 是局部函数值，通过间接调用执行；`inc` 作为参数时被加载为函数值引用。

## 浮点数

每个浮点字面量都写出宽度，包括带类型构造器中的字面量。`A` 的 ASCII 十进制文法是 `-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?`。编译器把十进制直接舍入到声明宽度，并拒绝舍入为无穷的值。支持负零、次正规数与舍入到零。`+`、`-`、`*`、`/`、`<`、`>`、`<=`、`>=`、`=` 接受两个同宽浮点数；算术遵循 IEEE 754，可以溢出为无穷。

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

`Error` 是内置错误类型，标签为 `Denied`、`Io`、`Invalid`、`EndOfInput`。模块可以声明命名错误类型，`(errtype N ErrItem*)` 中每项要么是本地标签，要么是 `(includes TE)` 形式的直接成员错误类型：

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

## Result 消除

`match` 只接受 Result，两个臂都是表达式，值类型必须统一；`err` 臂绑定到该 Result 的错误类型：

```ruyi
(fn limit ((text string)) i32
  (match (std.text.parse_u32 text)
    (ok n (match (convert i32 n)
            (ok v v)
            (err e 0)))
    (err e 0)))
```

`try` 只用于返回 Result 的函数，成功时给出载荷，失败时立即把错误原样返回。只有来源错误类型等于当前函数的错误类型，或是它的直接成员时，`try` 才合法；不会沿成员链传递。`block` 不建立错误边界，`try` 始终针对整个函数的错误类型：

```ruyi
(fn load ((id i32) (url string)) (result string AppError)
  (let local string (try (storage.read id)))
  (try (network.fetch url))
  (ok local))
```

`storage.read` 返回 `(result string StorageError)`，`network.fetch` 返回 `(result unit NetworkError)`；两者都是 `AppError` 的直接成员，所以可以 `try`。当前版本允许丢弃 Result 值，尚未强制检查。
