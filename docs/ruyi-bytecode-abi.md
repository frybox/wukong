# 如意字节码实现规范

本文定义 RUYI v2 字节码文件格式、类型表、函数表和寄存器指令流。它服务于编译器、加载器和 VM 实现，不属于如意语言规格。

字节码文件使用小端序和固定宽度字段。文件头固定为 42 字节。

偏移  长度  字段
0     4     魔数 ASCII "RUYI"
4     2     格式版本，当前为 2
6     1     目标主机，当前 0 表示 x86-64 Linux
7     1     指针宽度，当前为 8
8     1     如意主版本，当前为 0
9     1     如意次版本，当前为 6
10    2     opcode 空间大小，当前为 256
12    2     保留，必须为 0
14    4     常量数量
18    4     函数数量
22    4     指令数量
26    4     记录类型数量
30    4     类型字段数量
34    4     头部长度，必须为 42
38    4     常量区起始偏移，当前为 42

常量区由数量个记录组成。每条记录为 kind:u8、length:u32、bytes[length]。kind 1 是普通原子，2 是字符串内容，3 是符号，4 是规范化类型名。记录类型表位于常量区之后。每条记录类型固定为 12 字节，包含 name:u32、field_start:u32、field_count:u16、flags:u16。字段表每条记录固定为 8 字节，包含 name:u32、type_name:u32。记录构造时按字段表顺序写入值，record_field 使用类型索引和字段序号定位字段。函数记录固定为 28 字节，依次包含 name:u32、result_type:u32、code_start:u32、code_len:u32、registers:u16、params:u16、flags:u16、reserved:u16。指令固定为 16 字节，字段顺序是 op:u8、flags:u8、dst:u16、a:u32、b:u32、c:u32。

RUYI v2 是寄存器式指令流。函数的寄存器编号从 0 开始，参数占用前 params 个寄存器，code_start 和 code_len 定义函数在全局指令数组中的区间。跳转目标是全局指令索引。加载器必须检查所有常量、函数区间、寄存器编号、跳转目标和 opcode 范围。

`load_const` 的 flags 是值类型码：0 表示推断或函数类型名，1 是普通整数，2/3 是 f32/f64，4 是 bool，5 是错误值，6 是 FileReadCap，7 是 unit，10 至 18 是各整数宽度。`unit` 值通过 flags=7 的常量加载；函数类型名以 `RFnN` 规范化存放并使用 flags=0。错误值的常量是符号记录，内容为规范化的 `所属类型.标签`，例如 `Error.Io` 或 `ruyi_pkg_0_LibError.NotFound`；源码写作 `.Tag`、`Type.Tag` 或 `pkg.Type.Tag`，编译时补齐所属类型。`make_error` 直接保存该符号，`result_err` 接受错误值。`=` 对错误值比较完整符号。

正式 opcode 数值如下。

128 load_const   将常量解析后写入 dst，flags 表示值类型
129 load_local   从局部寄存器槽 a 读入 dst
130 store_local  将寄存器 b 写入局部寄存器槽 a
131 add          dst = a + b
132 sub          dst = a - b
133 mul          dst = a * b
134 div          dst = a / b
135 rem          dst = a % b
136 compare      按 c 选择比较运算并写入 dst
137 jump         跳转到 c
138 jump_if      当寄存器 a 为 false 时跳转到 c
139 invoke       调用函数 a，从寄存器 b 开始传递 c 个参数
140 return_reg   返回寄存器 a
141 result_ok    构造成功 Result
142 result_err   构造失败 Result
143 result_try   提取成功 Result，失败时返回当前函数
144 result_match 检查 Result 是否成功
145 make_array   从寄存器 a 开始构造 b 个元素
146 make_record  从寄存器 a 开始构造 b 个字段
147 make_string  从常量 a 构造字符串
148 read_byte    通过能力寄存器 a 读取字节
149 make_bytes   将字符串转换为字节序列
150 make_error   从符号常量 a 构造错误码
151 convert      将整数转换为类型常量 b 指定的类型并返回 Result
152 array_at     从序列 a 按索引 b 读取元素
153 array_len    读取序列 a 的长度
154 record_field 从记录 a 读取字段 b，c 是字段序号
155 move         将寄存器 a 复制到 dst
156 保留         v2 中必须拒绝
157 result_value 从 Result a 读取成功值或错误码
158 halt         结束当前指令流
159 load_function 将函数索引 a 作为函数值写入 dst
160 call_indirect 调用寄存器 a 中的函数，从寄存器 b 开始传递 c 个参数

128 以下、156 和 161 以上的 opcode 在 v2 中必须拒绝。新增 opcode 只能在后续格式版本中定义。
