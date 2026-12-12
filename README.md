# 悟空 · 如意语言

本仓库实现如意语言和 `ruyi` 工具链：验证、编译并运行如意程序。如意源码由独立的生成项目产出，不属于本仓库范围。第一期由虚拟机执行寄存器式字节码，后续再支持独立可执行文件。命令的输入、产物和入口规则见[产品目标](docs/product-goals.md)。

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
echo $?  # 预期退出码为 42
```

`verify` 读取标准输入时，每次接收一批字节便向标准输出写一行 JSON：`bytes` 是累计输入长度，`checked_bytes` 是最近一次通过语义检查的前缀长度。尚未解析的后置导入可使语义检查暂缓（`deferred_import`）。模块尚未闭合时还会给出光标类别 `focus_kind`、期望类型 `expected`、期望错误类型 `expected_error`、语法强制的下一段字节 `required_suffix`，以及按当前作用域和类型生成的 `completions` 候选；每个候选包含 `text`、`kind` 和 `detail`。输入结束且整个模块通过验证后返回 `{"status":"complete"}`。错误写到标准错误，进程以非零状态结束。`verify FILE` 成功时保持静默。

`compile` 默认将产物写在源码旁，例如 `app.ruyi` 生成 `app.rbc`；产物包含已解析的包依赖。`run` 默认调用 `start`，以返回值的低 8 位作为 Linux 进程退出状态。

## 开发资料

- 用 `zig build` 构建工具，用 `zig build test` 运行仓库测试。
- 生成或检查如意源码时，使用 [v0.6 中文规格](docs/ruyi-spec.txt)或[英文规格](docs/ruyi-spec-en.txt)。表达式、函数类型、命名错误类型、数组、记录与浮点数见[类型示例](docs/types.md)。
- 解析本地依赖、校验哈希或导入标准库时，见[包与标准库](docs/packages.md)。文件读取的 Effect、句柄和错误见[运行时](docs/runtime.md)。
- 编译器、字节码加载器和 VM 的 RUYI v2 实现规范见[如意字节码实现规范](docs/ruyi-bytecode-abi.md)。
