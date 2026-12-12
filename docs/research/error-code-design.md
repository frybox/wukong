# 如意错误码设计调研

> 状态：调研报告，供语言设计决策使用；不修改规格与实现。
> 范围：错误类型/错误码的表示、跨模块签名、增量校验、自动补全。
> 约定：第 2、3 节只陈述可核对事实；第 4 节起为基于事实的分析与推荐。
>
> 后续决策：方案 B（具名封闭错误类型）已被采纳，但传播规则落在“来源错误类型等于当前类型，或是它的**直接成员**”，成员用 `(includes TE)` 声明，不引入 `match-error`。最终构造语法不使用 `(error Tag)`：错误值直接写作 `.Tag`、`Type.Tag` 或 `pkg.Type.Tag`。模块级导入别名、函数名和错误类型名共用一个命名空间，标签位于所属错误类型内部，局部绑定不得遮蔽全局。最终语法与语义以[如意规格](../ruyi-spec.txt)为准；本文第 5 节保留为当时的设计记录。

## 0. 结论摘要

- **推荐方案 B：具名、封闭的错误类型**。`(errtype AppError NotFound Timeout)` 声明类型，`(result T AppError)` 携带错误类型，`try` 只接受同一错误类型，跨类型必须显式 `match-error` 映射。
- B 对增量编译最友好：函数签名只存错误类型的**名义 id**；给 `AppError` 增加一个标签不改变任何函数签名，只失效“引用该类型标签或做穷尽匹配”的节点，失效范围由导入图界定。
- B 对补全最精确：`(err `、`(error ` 由期望的结果类型直接收窄到该类型的标签；`(result T ` 只提示可见错误类型名；`(try ` 用“同一错误类型 + 载荷类型”过滤候选。
- **不建议把 C 作为首版**：结构错误集一旦允许隐式子集到超集传播，或允许 `!T` 式推断，就会把局部修改扩散到调用图，甚至需要全程序不动点；这与如意“无隐式转换、按 Token 增量维护类型环境”的方向冲突。
- **A 可作为过渡基线，但不宜作为长期设计**：全局标签表会让所有模块共享一个命名空间，补全候选被无关代码污染，新增标签会失效全程序的穷尽匹配。
- **建议对具名错误类型做穷尽性检查**。穷尽检查只需要该类型声明处的标签表，不需要全程序推断；新增标签只在“依赖该类型的穷尽 match”处报错，是对增量最友好的安全检查。
- **错误载荷（消息、路径）不进入本次设计**。首版保持标签即可比较、可内联、无分配；载荷以后按标签逐步加入，不改变具名错误类型的签名身份。

## 1. 如意的现状与约束

### 1.1 现有 Result

当前规格中，`(result T)` 恰含成功值 `T` 或失败值 `Error`；`Error` 是编译器内置的具名错误类型，只有 `Denied`、`Io`、`Invalid`、`EndOfInput` 四个标签。错误值直接写作 `.Tag`、`Type.Tag` 或 `pkg.Type.Tag`；`(ok E)` 构造成功，`(err Tag)` 需要期望的结果类型，`(try E)` 在失败时把错误原样返回，`match` 只消除 `(result T)`，`(err N E)` 臂把错误值绑定为 `N`。类型按结构精确匹配，没有隐式转换。[如意规格](../ruyi-spec.txt) [类型示例](../types.md)

实现上，`compiler.zig` 把内置 `Error` 注册进 `error_types`，其标签固定为上述四个；`resolveTag`/`tagIn` 按期望错误类型查标签，`errExpr` 要求上下文给出结果类型并校验标签所属类型，`tryExpr` 用当前函数的结果类型校验来源。VM 的 `ErrorCode` 是固定枚举，字节码用 `make_error` 的规范符号常量表示错误值。[compiler.zig](../../src/compiler.zig) [vm.zig](../../src/vm.zig)

### 1.2 增量验证与补全

如意的前端按 Token 维护未闭合节点：每个节点保存种类、下一个槽位和期望类型；块保存可见绑定，模块保存已注册的函数签名。候选 Token 必须在临时状态中消费全部字节，失败不得改变主状态；只有完整模块通过收尾检查才允许结束。当前 `ruyi verify` 仍在检查点重新解析并验证前缀，真正的增量 AST、符号表和类型环境是目标。[语言设计](../language-design.md)

这意味着错误设计必须满足：

1. 类型环境里的条目是**局部可确定**的；不能因为某个函数体里出现了 `try` 就要求先分析整条调用链。
2. 新增错误码/错误类型时，失效范围应能由**声明与导入关系**算出，而不是靠重新分析全程序。
3. 任何补全候选都应能从“当前开放前缀 + 已提交的签名/绑定”直接算出；不能依赖尚未写完的函数体。

## 2. 事实：各语言/系统的错误设计

### 2.1 Rust

- `Result<T, E>` 是标准库的名义枚举，`E` 是任意类型，不要求实现 `Error`。[Rust Result](https://doc.rust-lang.org/std/result/enum.Result.html)
- `?` 作用于 `Result<T, E>` 时，`Ok(v)` 给出 `v`，`Err(e)` 立即返回 `Err(From::from(e))`；目标错误类型来自当前函数的返回类型/残差类型。[Rust Reference: ?](https://doc.rust-lang.org/reference/expressions/operator-expr.html)
- `std::error::Error` 是可选 trait，要求 `Debug + Display`，可提供 `source()` 形成错误链；`Box<dyn Error>` 会擦除具体错误类型。[Rust Error](https://doc.rust-lang.org/std/error/trait.Error.html)
- `From` 是值到值的转换 trait，Rust 文档明确把它用于“一个函数返回一个封装多种错误类型的统一错误类型”。[Rust From](https://doc.rust-lang.org/std/convert/trait.From.html)
- 类型推断以函数体为推理上下文，使用扩展的 Hindley–Milner；函数签名是边界。[rustc 类型推断](https://rustc-dev-guide.rust-lang.org/type-inference.html)
- 增量编译基于查询 DAG 的 red-green 算法，查询按参数指纹缓存。[rustc 增量编译](https://rustc-dev-guide.rust-lang.org/queries/incremental-compilation.html)
- 事实层面的失效特征：给具体错误枚举新增 variant，会破坏针对该枚举的穷尽 `match`；但函数签名若只写该枚举名，签名本身不变。新增 `From` 实现可能改变 `?` 可用的转换集合，trait 解析需要 crate 级实现表。

### 2.2 Zig

- 错误集写作 `error{A, B}`，是结构性的标签集合；`A || B` 合并两个错误集。[Zig Errors](https://ziglang.org/documentation/master/#Errors)
- 错误可以从子集强转到超集；超集到子集不允许。错误名在整个编译单元内分配整数 id，同名错误共享 id。[Zig Errors](https://ziglang.org/documentation/master/#Errors)
- `!T` 省略错误集时由编译器推断；文档指出这会使函数变成泛型，影响取函数指针、跨目标一致性，并且**与递归不兼容**，建议改用显式错误集。[Zig 推断错误集](https://ziglang.org/documentation/master/#Inferred-Error-Sets)
- `anyerror` 是整个编译单元所有错误的并集；文档建议避免使用，因为它让编译器不知道某处可能有哪些错误，不利于文档和 `switch` 的穷尽提示。[Zig 全局错误集](https://ziglang.org/documentation/master/#The-Global-Error-Set)
- `try` 把错误原样向上传播；错误值只有标签，业务载荷需要另放结构体/联合体。
- 事实层面的失效特征：显式错误集是签名的一部分，改集合就是改签名；`!T` 的推断集合可能随被调函数变化而改变，且递归/函数指针场景需要显式化。

### 2.3 Swift

- `Result<Success, Failure: Error>` 是标准库枚举，`Failure` 受 `Error` 协议约束。[SE-0235](https://github.com/swiftlang/swift-evolution/blob/main/proposals/0235-add-result.md)
- `throws(E)`（SE-0413，Swift 6.0 实现）把具体错误类型放进函数类型；`E` 必须符合 `Error`，无标注的 `throws` 等价于 `throws(any Error)`，不抛错的函数错误类型为 `Never`。[SE-0413](https://github.com/swiftlang/swift-evolution/blob/main/proposals/0413-typed-throws.md)
- 函数类型对抛出类型是协变的：`throws(SubError)` 可转换为 `throws(BaseError)`，再擦除为 `throws(any Error)`。[SE-0413 子类型规则](https://github.com/swiftlang/swift-evolution/blob/main/proposals/0413-typed-throws.md#subtyping-rules)
- 提案明确说 typed throws “限制函数实现的演进”，建议只在模块/包内部、或依赖固定的场景使用；把具体错误类型放宽会破坏依赖它的调用方。[SE-0413 何时使用](https://github.com/swiftlang/swift-evolution/blob/main/proposals/0413-typed-throws.md#when-to-use-typed-throws)
- `do...catch` 的穷尽性只由“无条件的 `catch`”判定；提案指出一般性的穷尽检查在编译期很昂贵。[SE-0413](https://github.com/swiftlang/swift-evolution/blob/main/proposals/0413-typed-throws.md)
- 事实层面的失效特征：给错误枚举加 case 会破坏对该枚举的穷尽 `switch`（除非使用 `@unknown default` 等兼容手段）；把 `throws(E)` 改成更宽的类型会破坏调用方。

### 2.4 Java

- checked exception 是 `Throwable` 的子类中除 `RuntimeException` 及其子类、`Error` 及其子类之外的类；unchecked exception 不要求声明。[JLS 11.1.1](https://docs.oracle.com/javase/specs/jls/se21/html/jls-11.html)
- 方法体若能抛出 checked exception `E`，而 `E` 不是 `throws` 子句中某个类型的子类，就是编译期错误。[JLS 11.2.3](https://docs.oracle.com/javase/specs/jls/se21/html/jls-11.html)
- `throws` 子句列出 checked exception 类型；写 unchecked 类型是允许但不要求的。[JLS 8.4.6](https://docs.oracle.com/javase/specs/jls/se21/html/jls-8.html#jls-8.4.6)
- 修改 `throws` 子句不破坏已有二进制，因为这些子句只在编译期检查。[JLS 13.4.21](https://docs.oracle.com/javase/specs/jls/se21/html/jls-13.html#jls-13.4.21)
- 事实层面的失效特征：给方法新增一个 checked exception 到 `throws`，已有调用方重新编译时必须捕获或继续声明；捕获父类型可以吸收新子类型。异常是名义类，没有标签穷尽检查。

### 2.5 OCaml / Haskell

- OCaml 的 `result` 是名义代数数据类型：`type ('a, 'b) result = Ok of 'a | Error of 'b`。[OCaml Stdlib](https://ocaml.org/manual/5.2/api/Stdlib.html#TYPEresult)
- OCaml 多态变体的标签不属于某个固定类型，类型系统按使用位置推断；`[> ...]` 表示至少包含这些标签的开放行，`[< ...]` 表示标签集合的上界；不带 `<`/`>` 的显式注解可固定类型。[OCaml 多态变体](https://ocaml.org/manual/5.2/polyvariant.html)
- OCaml 的编译单元由接口和实现组成，类型检查在“其他编译单元已有签名”的初始环境中进行；`.mli` 固定外部可见签名。[OCaml 编译单元](https://ocaml.org/manual/5.2/compunit.html)
- Haskell 的 `Either a b = Left a | Right b` 是名义 ADT；按惯例 `Left` 放错误、`Right` 放成功值。[Data.Either](https://hackage.haskell.org/package/base/docs/Data-Either.html)
- `MonadError e m` 用函数依赖 `m -> e` 把错误类型与 monad 绑定，提供 `throwError`/`catchError`；常见 `Either String` 作为错误 monad。[MonadError](https://hackage.haskell.org/package/mtl/docs/Control-Monad-Error-Class.html)
- 事实层面的失效特征：给封闭变体加标签会改变类型并破坏 `match`；开放多态变体允许调用点扩展，但推断出的行类型可能很宽。Haskell 加构造器会破坏 `case`；类型类实例是开放的，新增实例可能改变既有代码的行为。

### 2.6 TypeScript

- 可辨识联合用共同的字面量字段区分成员；控制流分析会按判别字段收窄类型。[TS Narrowing](https://www.typescriptlang.org/docs/handbook/2/narrowing.html#discriminated-unions)
- TypeScript 没有内建穷尽性检查；常用做法是在 `default` 分支把值赋给 `never`，新增联合成员时该赋值报错。[TS 穷尽检查](https://www.typescriptlang.org/docs/handbook/2/narrowing.html#exhaustiveness-checking)
- `--incremental` 把上次编译的项目图信息写入 `.tsbuildinfo` 文件；`tsc -b` 依据项目引用判断哪些项目过期并只重建过期项目。[TS incremental](https://www.typescriptlang.org/tsconfig/incremental.html) [TS project references](https://www.typescriptlang.org/docs/handbook/project-references.html)
- 事实层面的失效特征：联合类型是结构性的，新增成员会破坏写了 `never` 穷尽检查的代码；没有写穷尽检查的地方不会报错。类型检查以项目为单位，不是按 Token 的局部推理。

### 2.7 Go

- 预声明 `error` 是接口：`type error interface { Error() string }`；函数通常返回 `(T, error)`。[Go spec](https://go.dev/ref/spec#Errors)
- `errors.Is` 按错误树比较目标值，`errors.As` 按类型匹配；`fmt.Errorf` 的 `%w` 建立包装链。[Go 1.13 errors](https://go.dev/blog/go1.13-errors)
- `errors.Join` 把多个错误组合成一个错误；`Unwrap` 返回底层错误或错误切片。[errors 包](https://pkg.go.dev/errors)
- 事实层面的失效特征：返回类型里的静态错误类型永远只是 `error`，新增一个 sentinel 或具体错误类型不改变任何签名；调用方只能运行时用 `Is/As` 判断，编译期无法枚举可能的错误。

### 2.8 C++

- `std::expected<T, E>` 是 C++23 的模板；`T` 和 `E` 只要求是完整对象类型且可析构，`E` 可以是任意类型。[P0323R12](https://wg21.link/P0323R12)
- 访问成功值用 `has_value()`/`operator bool`/`value()`；`value()` 在没有值时抛 `bad_expected_access<E>`，`operator*` 有“有值”的前置条件。[P0323R12](https://wg21.link/P0323R12)
- C++23 为 `expected` 增加 `and_then`、`transform`、`or_else`、`transform_error` 等显式单子操作；标准没有语言级的 `?` 传播运算符。[P2505R5](https://wg21.link/P2505R5)
- 事实层面的失效特征：`E` 是模板参数，改 `E` 就是改实例化类型；加 variant 会破坏针对 `E` 的 `switch`；没有统一错误协议，也没有穷尽检查。模板实例化会增加编译期成本。

### 2.9 Elm / F# / Kotlin（补充）

- Elm 的 `Result error value = Ok value | Err error` 是自定义类型；Elm 编译器要求 `case` 覆盖所有变体，因此新增变体会破坏未更新的分支。[Elm Result](https://package.elm-lang.org/packages/elm/core/latest/Result) [Elm Maybe 指南](https://guide.elm-lang.org/error_handling/maybe.html)
- F# 的 `Result<'T,'TError>` 是结构体判别联合；不完整匹配给出 FS0025 警告（默认为警告，可提升为错误）。[F# Results](https://learn.microsoft.com/en-us/dotnet/fsharp/language-reference/results) [FS0025](https://learn.microsoft.com/en-us/dotnet/fsharp/language-reference/compiler-messages/fs0025)
- Kotlin 的 `Result<T>` 失败载荷固定为任意 `Throwable`；需要具体错误类型时通常用 sealed class 层次，`when` 对 sealed 子类做穷尽检查，新增子类会破坏未更新的穷尽 `when`。[Kotlin Result](https://kotlinlang.org/api/core/kotlin-stdlib/kotlin/-result/) [Kotlin sealed classes](https://kotlinlang.org/docs/sealed-classes.html)

## 3. 事实对比表

### 3.1 类型、组合与签名

| 系统 | 错误类型 | 并集/组合 | 载荷 | 跨模块签名 |
| --- | --- | --- | --- | --- |
| Rust | `Result<T,E>` 名义枚举，`E` 任意 | 无语言级并集；自定义枚举或 `Box<dyn Error>` | `E` 任意，可携带结构化数据 | 返回类型写出 `E`；`?` 用 `From` 转到签名的 `E` |
| Zig | `error{...}` 结构集合；`!T` 可推断 | `\|\|` 合并集合；子集到超集强转 | 只有标签，业务载荷另放 | 函数返回 `E!T`；`!T` 推断集合 |
| Swift | `throws(E)` 的 `E`；`Result<Success,Failure: Error>` | 无并集；用枚举组合 | `Error` 类型可携带任意数据 | `throws(E)` 进入函数类型；`Result` 的 `Failure` 参数 |
| Java | checked exception 名义类 | 无并集；继承与多 catch | 异常对象任意字段 | `throws E1,E2` 进入方法签名 |
| OCaml | `result` 名义 ADT；多态变体结构行 | 多态变体 `[> ...]` 可开放组合 | `Error of 'b` 任意 | `.mli`/编译单元签名写出类型；推断可泛化 |
| Haskell | `Either e a` 名义 ADT | 无并集；嵌套 `Either` 或和类型 | `Left e` 任意 | 签名写出 `e`；`MonadError e m` 约束 |
| TypeScript | 结构化可辨识联合 | 联合类型 `A \| B` | 任意字段 | 类型别名/接口；结构匹配 |
| Go | `error` 接口，具体类型动态 | 无静态并集；`errors.Join` 运行时组合 | 任意实现 | 返回 `(T, error)`；静态类型总是 `error` |
| C++ | `expected<T,E>` 模板，`E` 任意 | 无并集；`std::variant` 可组合 | `E` 任意对象 | 模板实例化类型写出 `E` |

### 3.2 推断、失效与工具

| 系统 | 推断局部性 | 新增错误码/类型的失效范围 | IDE/补全可获得的信息 | 实现复杂度 |
| --- | --- | --- | --- | --- |
| Rust | 函数体内 HM 推断；签名写 `E`；trait 解析用 crate 级 impl | 给 `E` 的枚举加 variant：该枚举的穷尽 `match` 失效；签名不变；`Box<dyn Error>` 无此失效 | 知道 `E` 时可补全 variant；`?` 不暴露来源错误类型 | 高（trait、coherence、查询系统） |
| Zig | `!T` 推断整个错误集；函数变泛型 | 显式集合改动即签名改动；`!T` 可能沿调用图级联；`anyerror` 使穷尽信息退化 | 显式集合可补全；`!T` 没有集合可提示 | 中高（全函数体推断、全局错误 id） |
| Swift | 签名写 `E`；闭包/`do` 可推断；typed throws 协变 | 放宽/收窄 `E` 破坏调用方；给 enum 加 case 破坏穷尽 `switch` | 知道 `E` 可补全 case；`catch` 可收窄 | 中高（类型系统、ABI、穷尽检查） |
| Java | 方法体异常分析；`throws` 写出 | 新增 checked exception 到 `throws`：调用方源码破坏，二进制兼容 | 可补全 `throws`/`catch` 的异常类；无值级枚举 | 中（名义类、检查规则） |
| OCaml | 编译单元 HM 推断；`.mli` 固定外部签名 | 封闭变体加标签改变类型并破坏 `match`；开放变体可被调用方扩展 | 可提示多态变体标签，但推断类型可能很宽 | 中（行多态、模块系统） |
| Haskell | 编译单元 HM；类型类实例全局开放 | 加构造器破坏 `case`；加实例可能改变既有行为 | 可补全构造器；错误类型常被 `Either` 嵌套 | 中（类型类、实例） |
| TypeScript | 项目级检查；narrowing 流敏感 | 联合加成员：写了 `never` 穷尽检查处报错；非穷尽处静默；增量按项目图 | 判别字段联合补全好；跨文件依赖项目信息 | 中（结构化类型、增量缓存） |
| Go | 函数内无类型推断；`error` 接口 | 新增 sentinel 不影响签名；调用方无法静态枚举 | 只能补全 `error`/变量；无法提示具体错误值 | 低（接口） |
| C++ | 模板实例化；`E` 任意 | 加 `E` 的 variant 破坏 `switch`；改 `E` 破坏调用方 | 知道 `E` 可补全成员；无统一协议 | 中高（模板、编译期） |

## 4. 分析：三种候选方案

以下为基于第 2、3 节事实的分析，不是语言规格。

### 4.1 方案 A：全局自定义错误码

`(errtype NotFound Timeout)` 扩展唯一的全局 `Error` 类型，`(result T)` 不变。

**类型与签名。** 只有一种错误类型，标签属于全局命名空间。函数签名不写错误类型，因此签名文本最稳定；但“错误契约”完全丢失，调用方无法从签名知道某函数可能返回哪些错误。跨包时，两个包都定义 `NotFound` 要么合并为同一个标签（语义碰撞），要么必须引入包限定名，而包限定名会让“全局类型”实际上变成带命名空间的标签集合。

**增量失效。** 有两种实现选择，都不理想：

1. 把标签集合视为 `Error` 类型身份的一部分：增加一个标签会改变所有引用 `(result T)` 的类型，所有模块签名失效。
2. 保持 `Error` 的名义身份不变，只维护一张全局标签表：签名不变，但所有对 `Error` 做穷尽 `match` 的节点都依赖这张表；任意模块新增标签，都可能失效全程序的错误匹配与补全缓存。

失效范围是“全程序”，而不是“该类型的导入者”。这与如意按 Token 增量维护类型环境的目标相反。

**补全。** `(err ` 只能列出全局所有标签；`(error ` 同样；`(result T ` 没有第二个类型参数可补；`(try ` 没有错误类型约束，任何 `(result U)` 都是候选。候选集大、相关性低、容易被无关包的标签污染。

**实现。** 最低：现有 `Error` 枚举改成可增长的全局表即可；`try`/`match` 语义几乎不变。适合作为原型或单包脚本的过渡。

**何时应升级。** 当出现以下任一情况时，A 的收益耗尽：两个包需要不同含义的 `NotFound`；需要按函数声明错误契约；需要穷尽匹配；全局标签数量使补全噪声不可接受。升级到 B 是源破坏性的：所有使用全局标签的 `(result T)` 都要决定归属哪个错误类型；而如果一开始就有 B，`(result T)` 可以保留为内置 `Error` 的简写，迁移反而更平滑。

### 4.2 方案 B：具名错误类型

`(errtype AppError NotFound Timeout)` 声明一个具名、封闭的错误类型；`(result T AppError)` 携带错误类型；`try` 要求操作数与当前函数的结果错误类型相同；跨类型必须显式 `match`/`match-error` 映射。

**类型与签名。** 错误类型是名义的，标签属于该类型而不是模块或全局。`(result T AppError)` 是二元类型构造；`AppError` 的身份由“定义模块 + 类型名”决定，标签集合是类型的值域，不是类型身份的一部分。增加标签是**值域扩展**，不是签名变更。跨包引用写作 `pkg.AppError`，标签写作 `pkg.AppError.NotFound`；不同包的 `NotFound` 天然不冲突。

**增量失效。** 函数签名只存 `AppError` 的名义 id。编译器为每个错误类型维护 `{tags, version}`；依赖边从“引用标签/做穷尽匹配的节点”指向该类型。新增标签时：

- 所有函数签名保持不变；
- 只有导入 `AppError` 且对其实施穷尽 `match`、或需要标签补全的节点失效；
- `try` 站点不失效，因为它只检查“同一错误类型”，不依赖标签集合；
- 没有调用图级联，没有全程序推断。

这是三种方案中失效范围最小、最容易做依赖追踪的。

**补全。** 期望类型已经存在于开放节点上，因此可以直接收窄：

- `(err `：若期望 `(result T AppError)`，候选就是 `AppError` 的标签；没有期望类型时，候选是可见错误类型名，而不是所有标签。
- `(error `：同上；若在 `let` 初始化式或实参位置，期望错误类型由绑定/形参给出。
- `(result T `：候选是当前模块与导入包中可见的**错误类型名**（`AppError`、`std.error.IoError`），不是标签；若允许省略，还可提示 `(result T)` 简写。
- `(try `：当前函数的结果错误类型 `E` 已知；候选是类型为 `(result U E)` 的表达式/调用，且 `U` 还要满足当前期望的载荷类型。这是简单的等式过滤，不需要搜索被调函数体。

**穷尽性。** `AppError` 是封闭集合，声明处就有完整标签表；对错误值的 `match-error` 可以做穷尽检查，缺失标签即编译错误。新增标签时，只有那些穷尽匹配报错；非穷尽处若写了 `(else ...)` 则显式接受未来标签。这个行为与 Rust enum/Swift enum/Java checked exception 的“显式错误契约”一致，但比 Java/Swift 更好的一点是：**新增标签不改函数签名**，只改需要更新的匹配点。

**代价。** 每个返回 Result 的函数要写错误类型；从 `(result T)` 迁移需要选择类型；跨类型映射有样板代码；错误类型声明、标签解析、穷尽检查、字节码表示都要实现。实现复杂度中等，但远低于 C 的集合代数。

### 4.3 方案 C：错误集合

`(result T (errors NotFound Timeout))` 用结构集合表示错误；支持子集到超集的显式/隐式传播。

**类型与签名。** 集合是结构性的：`(errors A B)` 与 `(errors B A)` 相同，增加成员就改变类型身份。若 `try` 允许子集到超集自动传播，调用方的结果类型可能需要随之加宽；若允许 `!T` 式推断调用方的集合，则签名不再是源码里写的样子。

**增量失效。** 这是 C 的核心风险：

- 显式集合：被调函数新增错误 `C`，其返回类型从 `(errors A B)` 变为 `(errors A B C)`；所有通过 `try` 把该结果传播出去的调用方，必须把自身集合加宽到至少包含 `C`，否则类型检查失败。失效沿反向调用图向上传播，直到某个已经声明了超集的函数。
- 隐式加宽：调用方集合自动变大，源码签名可能不变，但类型环境里的类型变了；缓存键（结构集合）变化，仍需重新验证调用方。
- 推断集合（Zig `!T` 式）：被调函数体或更深层调用变化会改变推断集合，可能级联到整条调用链；递归需要显式标注；函数指针/跨目标一致性也受影响。

因此 C 的失效范围可能是全调用图，甚至全程序；这与如意“局部唯一可确定”的原则冲突。

**补全。** 若集合完全显式，`(err ` 由期望集合给出成员标签，`(result T ` 可提示集合类型/成员，`(try ` 需要做子集判断；候选仍然精确，但需要集合规范化（排序、去重）和子集算法。若集合可推断，补全必须先求解约束，无法只靠当前前缀。

**与如意原则的冲突。** 如意明确“类型按结构精确匹配，无隐式转换”。C 的“子集到超集自动传播”就是一种隐式转换；如果改成显式加宽（如 `(widen ...)`），则每次调用都要写转换，样板代码会超过 B 的显式映射。C 的优点是“不必先声明一个具名类型”，但这个便利可以用 B 的类型别名或局部类型声明替代。

**结论。** C 不是不能做，而是不适合作为首版：它把错误传播变成集合约束求解，增量与补全都要处理集合代数和调用图。若未来确实需要匿名并集，建议把它实现为**显式的结构类型**，只能通过显式转换与具名错误类型互操作，且禁止推断集合；这样 B 仍是演化单位，C 只是局部组合工具。

### 4.4 三方案对比

| 维度 | A 全局错误码 | B 具名错误类型 | C 错误集合 |
| --- | --- | --- | --- |
| 错误类型身份 | 单一全局名义类型 | 每个声明一个名义类型 | 结构集合 |
| 新增标签的签名影响 | 无（但全局表变化） | 无 | 改变集合类型 |
| 增量失效范围 | 全程序匹配/全局补全缓存 | 该类型的导入者中引用标签/穷尽匹配的节点 | 反向调用图，可能全程序 |
| `(err ` 补全 | 全局所有标签 | 期望类型的标签 | 期望集合的标签 |
| `(result T ` 补全 | 无有效候选 | 可见错误类型名 | 集合类型/成员 |
| `(try ` 约束 | 无错误类型约束 | 同一错误类型 | 子集关系 |
| 穷尽性 | 全局集合，新增即全程序失效 | 局部封闭集合，失效点精确 | 集合运算，传播后难界定 |
| 与“无隐式转换” | 兼容 | 兼容（同类型才传播） | 冲突（子集到超集） |
| 实现复杂度 | 低 | 中 | 高 |
| 迁移成本 | 无 | 中（新代码逐步采用） | 高 |

## 5. 推荐与具体设计

### 5.1 为什么推荐 B

1. **增量最优。** 错误类型名进入签名，标签集合不进入签名；新增标签只改类型声明的版本，不改任何函数类型。失效范围由导入图界定，`try` 站点不受影响。
2. **补全最精确。** 四个关键位置都能从期望类型直接收窄：`(err `、`(error ` 到标签；`(result T ` 到错误类型名；`(try ` 到“同错误类型 + 载荷类型”的表达式。
3. **符合如意的类型原则。** B 不引入隐式转换；跨类型错误必须显式映射，错误契约写在签名里。
4. **跨包自然。** `pkg.AppError.NotFound` 是普通的限定名，不需要全局标签表，也不会与别的包冲突。
5. **穷尽性可局部检查。** 封闭标签表在声明处，`match-error` 的穷尽检查是集合差，不需要全程序推断；新增标签的报错点正好是需要更新的匹配点。
6. **演进路径清晰。** B 是“具名封闭枚举”这一最小原语；A 是它退化为一个全局类型，C 是它把类型表达式结构化的扩展。先把 B 做对，A/C 都可以在其上派生。

### 5.2 增量编译

建议的编译器状态与依赖规则：

- 模块表新增 `ErrorType { qualified_name, tags, version }`；函数签名存 `error_type_id`，不存标签集合。
- 类型环境中的 `(result T E)` 存两个类型 id；`try` 只做 `operand.error_type_id == current_function.error_type_id` 的等式检查。
- 依赖边：`(err Tag)`、`(error Tag)`、`(match-error ...)`、以及错误类型补全缓存，依赖对应 `ErrorType.version`。普通函数签名只依赖 `error_type_id`，不依赖版本。
- 新增标签时，bump `version`；只重新验证依赖该版本的节点。若某模块只导入 `AppError` 但从不引用标签/不匹配，则不需要重新验证。
- 不做错误集推断、不做 `From` 式转换搜索、不做子集约束求解；这三者都会把局部检查变成调用图或全程序问题。
- 对开放前缀，期望类型必须在进入槽位时就写入；`(err ` 的候选只依赖当前期望类型，不依赖函数体其余部分。

### 5.3 自动补全

| 位置 | 编译器已知 | B 的候选 | 说明 |
| --- | --- | --- | --- |
| `(err ` | 期望结果类型 `(result T E)` | `E` 的标签；`E` 未知时只给可见错误类型名 | 不给无关类型的标签 |
| `(error ` | 期望错误类型 `E`（来自绑定/形参/返回） | `E` 的标签；无期望时给可见错误类型名 | 与 `(err ` 共用标签解析 |
| `(result T ` | 载荷类型 `T` 已解析 | 可见错误类型名（`AppError`、`std.error.IoError`） | 不把标签当类型名 |
| `(try ` | 当前函数结果错误类型 `E`、期望载荷 `T` | 类型为 `(result U E)` 且 `U` 可赋给 `T` 的表达式 | 同类型过滤，局部可算 |

补充建议：

- 在 `verify` 的 `Feedback` 中增加 `expected_type`/`candidate_kinds`，让生成侧不只看到 `required_suffix`，还能看到“当前位置期望的错误类型 id/标签列表”。这是把补全价值落到约束解码接口的关键。
- 若复用 `match` 同时消除 Result 和错误值，`(match ` 在尚未解析 scrutinee 时无法决定臂语法（`(ok ...)`/`(err ...)` 还是 `(Tag ...)`），补全候选会退化。首版建议独立的 `(match-error ...)` 特殊形式；这样 `(match ` 仍只对应 Result，前缀语法唯一。
- 标签补全按“期望类型完全匹配 > 同包类型 > 导入类型”排序；跨包时显示 `pkg.Type.Tag`，同包且期望类型已知时可省略前缀。

### 5.4 穷尽性检查

**建议做，且只对具名错误类型做。**

- `match-error` 的标签集合来自 `ErrorType.tags`，检查是“声明标签集 − 已覆盖标签集”；缺失即编译错误。无需全程序推断。
- 允许显式通配 `(else E)`（或 `_`）作为“我接受未来标签”的声明；对同包错误类型可给出 lint，提示通配会掩盖新增标签。
- 新增标签的影响：只有穷尽 `match-error` 报错；函数签名、`try` 站点、非穷尽/通配匹配都不失效。失效范围等于“确实需要更新语义的地方”，这是最理想的安全/增量平衡。
- 若不做穷尽检查，新增标签会静默落入通配或未处理分支；对如意这种强调“系统行为的关键选择显式表达”的语言，不建议。
- 对跨包公开错误类型，新增标签是对穷尽消费者的破坏性变更；应在包版本规则中说明，或让消费者用 `(else ...)` 显式选择向前兼容。这与 Swift/Java 的 API 演进问题同源，但 B 的破坏面仅限匹配点，不是所有调用方。

### 5.5 跨包命名、标准库与宿主错误

- **声明与引用。** 错误类型在模块顶层声明：`(errtype AppError ...)`。导出名是 `pkg.AppError`；标签是 `pkg.AppError.NotFound`。标签不是模块级名字，不参与函数/值命名空间；不同包的 `NotFound` 不冲突。同包内、期望类型已知时可写 `NotFound`；跨包建议总是写全限定名。
- **可见性。** 错误类型公开则其标签全部公开；否则消费者无法做穷尽匹配。若需要隐藏标签，应改为不透明类型/包装类型，而不是公开一个无法穷尽的集合。
- **标准库。** 把现有 `Error` 定义为编译器内置的具名错误类型（标签仍是 `Denied/Io/Invalid/EndOfInput`）；`(result T)` 保留为 `(result T Error)` 的简写。`std.io.read`、`std.text.parse_u32` 的签名不变。新增标准库 API 可以使用自己的具名类型（如 `std.error.IoError`）；用户函数若要返回 `AppError`，在边界处显式 `match-error` 映射。
- **宿主错误。** 宿主系统调用/IO 的 errno 在边界转换为标准库错误标签；用户错误类型通过显式映射吸收。不要允许宿主错误隐式注入用户类型，否则错误契约又变成动态的。若宿主错误需要携带路径/errno，先放在诊断通道，不放进标签。
- **跨包扩展。** 一个包不能给另一个包的错误类型增加标签；需要扩展时定义新类型并包装/映射。这保证穷尽性在包边界仍然可靠，也避免“开放类/开放变体”的分布式演化问题。

### 5.6 语法草案（方案 B）

```ruyi
(module files
  (errtype AppError
    NotFound
    Timeout
    InvalidPath
    PermissionDenied
    Denied
    Io
    Invalid
    EndOfInput)

  (fn read_config ((path string)) (result string AppError)
    (if (= path "")
      (err AppError.InvalidPath)
      (try (read_config_checked path))))

  (fn read_config_checked ((path string)) (result string AppError)
    (match (std.io.read_text path)
      (ok text (ok text))
      (err e (match-error e
               (Denied (err AppError.PermissionDenied))
               (Io (err AppError.Io))
               (Invalid (err AppError.InvalidPath))
               (EndOfInput (err AppError.NotFound))))))

  (fn bad ((path string)) (result string AppError)
    (try (std.io.read_text path))))
```

上例中 `read_config` 与 `read_config_checked` 使用同一错误类型，`try` 合法；`bad` 试图把内置 `Error` 直接传播进 `AppError`，属于跨类型传播，应编译失败并提示改用 `match-error` 映射。`match-error` 是本文建议但尚未实现的特殊形式。

要点：

- `(errtype Name Tag...)` 是类型声明；`Error` 作为类型原子仍指内置类型。
- `(result T E)` 是二元类型；`(result T)` 仍是 `(result T Error)` 的简写。
- `(err Tag)`、`(error Tag)` 的 `Tag` 在当前期望错误类型下解析；跨包写 `pkg.Type.Tag`。
- `(try E)` 要求 `E` 的错误类型与当前函数结果错误类型相同；错误类型不同时报错，并给出“用 match-error 映射”的诊断。
- `(match-error E (Tag Expr) ... (else Expr)?)` 消除具名错误值；标签臂不绑定载荷（首版无载荷）；`else` 是显式通配。
- `(= e AppError.NotFound)` 可用于简单比较；穷尽分支用 `match-error`。

### 5.7 最小实现路径（方案 B）

1. **规格与测试先行。** 按仓库约定同步 `docs/ruyi-spec.txt`、`docs/ruyi-spec-en.txt` 和 `tests/`；先加语法/类型规则，再加实现。
2. **声明与类型表。** 在模块预扫描阶段注册 `(errtype Name Tag...)`；每个类型分配稳定 id，存 `{qualified_name, tags, version}`；检查类型名/标签重复、保留字、空标签集。
3. **类型表示。** `parseType` 接受 `(result T E)` 和 `Error`；`payload`/`assignable`/`unify` 比较错误类型 id；`(result T)` 在解析时补成内置 `Error`。
4. **标签解析。** `errorTag` 从“全局四码”改为“按期望错误类型查标签”；支持同包裸标签和跨包限定标签；未知/歧义标签给出范围诊断。
5. **`try`。** 比较操作数错误类型 id 与当前函数结果错误类型 id；不同即报错，不尝试隐式映射。
6. **`match-error` 与穷尽性。** 新增特殊形式；解析标签臂，计算缺失标签；`else` 标记为非穷尽接受。若要复用 `match`，需按 scrutinee 类型切换臂语法，并接受 `(match ` 前缀补全变差。
7. **字节码/VM。** 常量表增加错误类型名/标签名；`make_error` 携带 `(type_id, tag_id)`；新增 `match_error` 指令或降为标签比较链；内置 `Error` 的四个 id 固定，保证旧字节码/旧程序兼容。
8. **增量依赖。** 先实现“标签表版本 + 模块级依赖”的粗粒度失效，再缩到节点级；`try`/签名只依赖类型 id，不依赖版本。
9. **补全接口。** 在 `Verify.Feedback` 暴露期望类型和候选类别；为 `(err `、`(error `、`(result T `、`(try ` 写逐 Token 回放测试，验证不会把无关类型标签放进候选。
10. **诊断。** 至少覆盖：未知错误类型、未知标签、重复标签、`try` 错误类型不匹配、`match-error` 缺失标签、通配掩盖同包标签（lint）。

### 5.8 错误载荷是否进入本次设计

**建议不进入。** 理由：

- 标签-only 的错误值可以比较（现有 `Error` 支持 `=`）、可以内联为两个整数 id、无堆分配、字节码稳定；载荷会引入记录布局、相等性、序列化和 ABI 问题。
- 穷尽性按标签检查最简单；带载荷后，每个标签的载荷类型不同，`match-error` 臂要绑定载荷，补全要同时处理“标签槽”和“载荷槽”。
- 消息/路径属于诊断信息，不必进入类型化错误契约。首版可以通过宿主日志/诊断记录携带；如果语言内需要，放在成功载荷或单独的 `(diagnostic ...)` 值里，而不是塞进错误标签。
- 若以后确实需要，建议按标签声明载荷类型（如 `(errtype AppError (NotFound (record (path string))) ...)`），错误值不再是可 `=` 比较的纯标签；这是向后兼容的扩展，因为函数签名仍只写 `AppError`，受影响的只是构造点和 `match-error` 臂。

## 6. 风险与未决问题

- **错误类型版本与包版本。** 公开错误类型新增标签会破坏穷尽消费者；需要 semver/文档约定，或建议消费者使用 `(else ...)`。
- **跨包类型别名/重导出。** 若允许 `(typealias MyError pkg.AppError)`，要明确别名是否同一名义类型；建议首版不做别名，只做直接限定引用。
- **`try` 的人体工学。** 跨类型映射样板较多；后续可加 `map-error` 辅助或用户库，但不要加隐式转换。
- **标准库迁移。** 内置 `Error` 长期保留会增加“两套错误类型”的认知成本；建议在规格中明确它是内置具名类型，并给出新代码使用 `AppError` 的指南。
- **生成侧候选接口。** 当前 `Feedback` 只有 `required_suffix` 等字段；若不暴露期望错误类型，补全价值无法传到约束解码器。
- **缓存键。** 错误类型 id 必须稳定；不要把标签集合哈希进类型 id，否则新增标签会改变类型身份，退化成 C 的结构集合。

## 7. 参考链接

### 语言规范与提案

1. Rust Reference, Operator expressions（`?` 的 `From::from` 语义）：https://doc.rust-lang.org/reference/expressions/operator-expr.html
2. Rust std, `Result<T, E>`：https://doc.rust-lang.org/std/result/enum.Result.html
3. Rust std, `From`：https://doc.rust-lang.org/std/convert/trait.From.html
4. Rust std, `Error` trait：https://doc.rust-lang.org/std/error/trait.Error.html
5. rustc Dev Guide, Type inference：https://rustc-dev-guide.rust-lang.org/type-inference.html
6. rustc Dev Guide, Incremental compilation：https://rustc-dev-guide.rust-lang.org/queries/incremental-compilation.html
7. Zig Language Reference, Errors（错误集、子集到超集、全局错误集）：https://ziglang.org/documentation/master/#Errors
8. Zig Language Reference, Inferred Error Sets：https://ziglang.org/documentation/master/#Inferred-Error-Sets
9. Zig Language Reference, Type Coercion: Error Unions：https://ziglang.org/documentation/master/#Type-Coercion-Error-Unions
10. SE-0413, Typed throws：https://github.com/swiftlang/swift-evolution/blob/main/proposals/0413-typed-throws.md
11. SE-0235, Add Result to the Standard Library：https://github.com/swiftlang/swift-evolution/blob/main/proposals/0235-add-result.md
12. JLS SE 21, Chapter 11（异常、checked/unchecked、异常分析）：https://docs.oracle.com/javase/specs/jls/se21/html/jls-11.html
13. JLS SE 21, 8.4.6 Method Throws：https://docs.oracle.com/javase/specs/jls/se21/html/jls-8.html#jls-8.4.6
14. JLS SE 21, 13.4.21 Method and Constructor Throws（二进制兼容）：https://docs.oracle.com/javase/specs/jls/se21/html/jls-13.html#jls-13.4.21

### 类型系统、工具与运行时

15. OCaml Manual, Polymorphic variants：https://ocaml.org/manual/5.2/polyvariant.html
16. OCaml Stdlib, `result`：https://ocaml.org/manual/5.2/api/Stdlib.html#TYPEresult
17. OCaml Manual, Compilation units：https://ocaml.org/manual/5.2/compunit.html
18. Haskell `Data.Either`：https://hackage.haskell.org/package/base/docs/Data-Either.html
19. Haskell `Control.Monad.Error.Class`（MonadError）：https://hackage.haskell.org/package/mtl/docs/Control-Monad-Error-Class.html
20. TypeScript Handbook, Narrowing / Discriminated unions / Exhaustiveness：https://www.typescriptlang.org/docs/handbook/2/narrowing.html
21. TypeScript TSConfig, `incremental`：https://www.typescriptlang.org/tsconfig/incremental.html
22. TypeScript Handbook, Project References：https://www.typescriptlang.org/docs/handbook/project-references.html
23. The Go Programming Language Specification, Errors：https://go.dev/ref/spec#Errors
24. Go Blog, Working with Errors in Go 1.13：https://go.dev/blog/go1.13-errors
25. Go `errors` package：https://pkg.go.dev/errors
26. P0323R12, `std::expected`：https://wg21.link/P0323R12
27. P2505R5, Monadic Functions for `std::expected`：https://wg21.link/P2505R5

### 其他语言

28. Elm Core, `Result`：https://package.elm-lang.org/packages/elm/core/latest/Result
29. Elm Guide, Maybe（编译器要求覆盖所有变体）：https://guide.elm-lang.org/error_handling/maybe.html
30. F# Language Reference, Results：https://learn.microsoft.com/en-us/dotnet/fsharp/language-reference/results
31. F# Compiler Error FS0025：https://learn.microsoft.com/en-us/dotnet/fsharp/language-reference/compiler-messages/fs0025
32. Kotlin Stdlib, `Result`：https://kotlinlang.org/api/core/kotlin-stdlib/kotlin/-result/
33. Kotlin Docs, Sealed classes and interfaces：https://kotlinlang.org/docs/sealed-classes.html
