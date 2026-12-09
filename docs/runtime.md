# 如意运行时

第一期运行时由 RUYI 字节码 VM 提供。`ruyi run` 将源码或 `.rbc` 文件加载为 `bytecode.Program`，由寄存器式 VM 解释线性指令流。入口函数不接收参数，返回 `i32`，结果作为进程退出码。

字节码文件格式、类型表、函数表和 opcode 见[如意字节码实现规范](ruyi-bytecode-abi.md)。

## 值与聚合对象

VM 使用内部值表示整数、浮点数、布尔值、错误码、字符串、字节序列、数组、记录和 Result。聚合对象由 VM 管理引用计数，寄存器写入新值前释放旧值，函数返回时释放局部寄存器中的值。

`result_ok` 和 `result_err` 构造 Result，`result_try` 提取成功值并传播失败 Result，`result_match` 和 `result_value` 支持匹配和读取 Result 内容。

## Capability

`FileReadCap` 是如意语言中的能力值。`read_byte` 指令通过 VM 传入的 `FileReadGrant` 回调读取一个字节。普通 `ruyi run` 不会隐式授予文件读取能力，缺少能力或授权时返回 `Denied`。宿主读取失败返回 `Io`，输入结束返回 `EndOfInput`。

VM 的文件读取入口是 `vm.runWithFileRead`。宿主提供上下文指针和读取函数，VM 只把能力作为值传给如意程序。路径打开、文件描述符管理和授权生命周期由宿主负责。

## 执行边界

整数除零、整数溢出、数组越界、非法字节码和无效指令会终止当前执行。`convert` 和文件读取等语言规定的可恢复失败通过 Result 返回。

运行测试：

```sh
zig build test
```
