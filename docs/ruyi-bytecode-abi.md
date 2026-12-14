# 如意字节码实现规范

本文定义 RUYI v3 字节码文件格式、类型表、函数表、Effect 表和寄存器指令流。它服务于编译器、加载器和 VM 实现，不属于如意语言规格。

字节码文件使用小端序和固定宽度字段。文件头固定为 42 字节。

偏移  长度  字段
0     4     魔数 ASCII "RUYI"
4     2     格式版本，当前为 3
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

常量区由数量个记录组成。每条记录为 kind:u8、length:u32、bytes[length]。kind 1 是普通原子，2 是字符串内容，3 是符号，4 是规范化类型名。记录类型表位于常量区之后。每条记录类型固定为 12 字节，包含 name:u32、field_start:u32、field_count:u16、flags:u16。字段表每条记录固定为 8 字节，包含 name:u32、type_name:u32。记录构造时按字段名排序后的字段顺序写入值，record_field 使用字段序号定位字段。函数记录固定为 24 字节，依次包含 name:u32、result_type:u32、code_start:u32、code_len:u32、registers:u16、params:u16、flags:u16、reserved:u16。指令固定为 16 字节，字段顺序是 op:u8、flags:u8、dst:u16、a:u32、b:u32、c:u32。

函数表之后是 Effect 表，每条记录为 `u16`，条数与函数表相同，顺序与函数索引一致。位定义如下：

| 位 | Effect | 位 | Effect |
| --- | --- | --- | --- |
| 0 | `file.read` | 6 | `process.exec` |
| 1 | `io.write` | 7 | `net.connect` |
| 2 | `env.read` | 8 | `net.listen` |
| 3 | `clock.read` | 9 | `tool.call` |
| 4 | `random.read` | 10 | `io.read` |
| 5 | `file.write` | | |

加载器必须拒绝含未知位的掩码，并要求 Effect 表长度等于函数数。VM 执行时不按这些位分支；它们供宿主在运行前检查权限面，并让工具函数的原生能力在 `tool_call` 之外也可见。Effect 检查仍在编译期完成，运行期授权由宿主在每次回调时决定。工具清单不重复记录 Effect，工具函数的掩码就在这张表里。

RUYI v3 是寄存器式指令流。函数的寄存器编号从 0 开始，参数占用前 params 个寄存器，code_start 和 code_len 定义函数在全局指令数组中的区间。跳转目标是全局指令索引。加载器必须检查所有常量、函数区间、寄存器编号、跳转目标和 opcode 范围。

`load_const` 的 flags 是值类型码：0 表示推断或函数类型名，1 是普通整数，2/3 是 f32/f64，4 是 bool，5 是错误值，6 是 IoReadCap，7 是 unit，10 至 18 是各整数宽度。`unit` 值通过 flags=7 的常量加载；函数类型名以 `RFnN` 规范化存放并使用 flags=0。错误值的常量是符号记录，内容为规范化的 `所属类型.标签`，例如 `Error.Io` 或 `ruyi_pkg_0_LibError.NotFound`；源码写作 `.Tag`、`Type.Tag` 或 `pkg.Type.Tag`，编译时补齐所属类型。`make_error` 直接保存该符号，`result_err` 接受错误值。`=` 对错误值比较完整符号。动态数组、字符串构建器和 JSON 值只在运行时构造，不占用常量类型码。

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
154 record_field 从记录 a 读取字段 c，b 保留为 0
155 move         将寄存器 a 复制到 dst
156 保留         v3 中必须拒绝
157 result_value 从 Result a 读取成功值或错误码
158 halt         结束当前指令流
159 load_function 将函数索引 a 作为函数值写入 dst
160 call_indirect 调用寄存器 a 中的函数，从寄存器 b 开始传递 c 个参数
161 write_out     将寄存器 a 的字符串写标准输出，成功结果写入 dst
162 write_err     将寄存器 a 的字符串写标准错误，成功结果写入 dst
163 host_args     将宿主参数列表写入 dst
164 host_env      用寄存器 a 的字符串查环境变量，结果写入 dst
165 stdin_cap     将宿主标准输入能力写入 dst
166 clock_mono_ns 将宿主单调时钟纳秒写入 dst，结果为 Result
167 clock_wall_ns 将宿主 Unix 墙钟纳秒写入 dst，结果为 Result
168 random_u64    将宿主加密随机数写入 dst，结果为 Result
169 fs_read_text  读取寄存器 a 指向的相对路径为文本，Result 写入 dst
170 fs_read_bytes 读取寄存器 a 指向的相对路径为字节，Result 写入 dst
171 fs_write      将寄存器 b 的数据写入寄存器 a 的路径，Result 写入 dst
172 fs_append     将寄存器 b 的数据追加到寄存器 a 的路径，Result 写入 dst
173 fs_remove     删除寄存器 a 的路径，Result 写入 dst
174 fs_rename     将寄存器 a 的路径重命名为寄存器 b 的路径，Result 写入 dst
175 fs_list       列出寄存器 a 的目录，Result 写入 dst
176 fs_cwd        将沙箱根真实路径写入 dst，结果为 Result
177 fs_exists     检查寄存器 a 的路径是否存在，Result 写入 dst
178 proc_run      用寄存器 a 的程序和寄存器 b 的参数数组执行程序，Result 写入 dst
179 proc_run_with 用寄存器 a 的程序、b 的参数数组和 c 的选项记录执行程序，Result 写入 dst
180 net_connect  用寄存器 a 的主机和 b 的端口建立 TCP 连接，句柄 Result 写入 dst
181 net_dns      解析寄存器 a 的主机名，地址列表 Result 写入 dst
182 net_read     从寄存器 a 的连接读取 b 字节上限，字节 Result 写入 dst
183 net_write    将寄存器 b 的数据写入寄存器 a 的连接，Result 写入 dst
184 net_close    关闭寄存器 a 的连接或监听器，Result 写入 dst
185 net_listen   用寄存器 a 的主机和 b 的端口监听 TCP，句柄 Result 写入 dst
186 net_accept   从寄存器 a 的监听器接受一个连接，句柄 Result 写入 dst
187 vec_new      创建空动态数组写入 dst，b 保留为 0
188 vec_of      从寄存器 a 起读取 b 个元素构造动态数组，写入 dst
189 vec_push     将寄存器 b 追加到动态数组 a，unit 写入 dst
190 vec_set      将动态数组 a 的 b 下标更新为寄存器 c，unit 写入 dst
191 vec_pop      弹出动态数组 a 的末尾元素，Result 写入 dst
192 vec_clear    清空动态数组 a，unit 写入 dst
193 format       用寄存器 a 的模板和从 b 起的 c 个标量构造字符串，写入 dst
194 join         用寄存器 a 的分隔符连接寄存器 b 的字符串序列，写入 dst
195 to_string    将寄存器 a 的标量或 JSON 值转为字符串，写入 dst
196 sb_new       创建空字符串构建器写入 dst
197 sb_append    将寄存器 b 的字符串追加到构建器 a，unit 写入 dst
198 sb_append_byte 将寄存器 b 的字节追加到构建器 a，unit 写入 dst
199 sb_build     将构建器 a 的当前内容复制为字符串写入 dst
200 sb_len       将构建器 a 的字节数写入 dst
201 json_parse   解析寄存器 a 的 JSON 文本，Result 写入 dst
202 json_serialize 将寄存器 a 的 JSON 值序列化为紧凑文本，写入 dst
203 json_type    将寄存器 a 的 JSON 类型名写入 dst
204 json_get     按寄存器 b 的键读取对象 a 的成员，Result 写入 dst
205 json_index   按寄存器 b 的 usize 下标读取数组 a 的元素，Result 写入 dst
206 json_len     将寄存器 a 的 JSON 容器的长度写入 dst
207 json_as_string 将字符串 JSON a 转为 string，Result 写入 dst
208 json_as_int  将整数 JSON a 转为 i64，Result 写入 dst
209 json_as_float 将整数或浮点 JSON a 转为 f64，Result 写入 dst
210 json_as_bool 将布尔 JSON a 转为 bool，Result 写入 dst
211 json_null    将 JSON null 写入 dst
212 json_of_string 将寄存器 a 的字符串包装为 JSON，写入 dst
213 json_of_int  将寄存器 a 的整数包装为 JSON，写入 dst
214 json_of_float 将寄存器 a 的有限浮点包装为 JSON，写入 dst
215 json_of_bool 将寄存器 a 的布尔值包装为 JSON，写入 dst
216 json_array   从寄存器 a 起读取 b 个 JSON 值构造数组，写入 dst
217 json_object  从寄存器 a 起读取 b 组键值对构造对象，写入 dst
218 json_validate 用寄存器 a 的 schema 文本校验 JSON b，unit Result 写入 dst
219 enum_new     构造枚举值：a 是变体编号；flags=0 无载荷，flags=1 时 b 是载荷寄存器
220 enum_tag     将寄存器 a 的枚举变体编号写入 dst
221 enum_value   将寄存器 a 的枚举载荷写入 dst；无载荷枚举是非法指令
222 tool_call     用寄存器 a 的工具名和寄存器 b 的 JSON 参数调用工具，Result 写入 dst
223 tool_list     把清单中的工具 JSON 数组写入 dst
224 fs_mkdir      在寄存器 a 的路径创建单个目录，Result 写入 dst
225 fs_stat       读取寄存器 a 的路径状态，Result 记录含 is_dir、is_file、size，写入 dst
226 bit_and       按 flags 的类型宽度计算寄存器 a 与 b 的按位与，写入 dst
227 bit_or        按 flags 的类型宽度计算寄存器 a 与 b 的按位或，写入 dst
228 bit_xor       按 flags 的类型宽度计算寄存器 a 与 b 的按位异或，写入 dst
229 shl           将寄存器 a 左移 b 位，按 flags 的类型宽度截断，写入 dst
230 shr           将寄存器 a 右移 b 位；有符号类型做算术右移，无符号类型做逻辑右移
231 proc_spawn    用寄存器 a 的程序、b 的参数数组和 c 的选项记录启动子进程，句柄 Result 写入 dst
232 proc_read_out 从寄存器 a 的进程句柄读取 b 字节标准输出，字节 Result 写入 dst
233 proc_read_err 从寄存器 a 的进程句柄读取 b 字节标准错误，字节 Result 写入 dst
234 proc_write_in 将寄存器 b 的数据写入寄存器 a 的进程标准输入，Result 写入 dst
235 proc_wait     等待寄存器 a 的进程结束，code/signal 记录 Result 写入 dst
236 proc_kill     终止寄存器 a 的进程，Result 写入 dst
237 proc_close    释放寄存器 a 的进程句柄，仍在运行时先终止，Result 写入 dst

128 以下、156 和 237 以上的 opcode 加载器必须拒绝。新增 opcode 只能在后续格式版本中定义。

枚举值是独立的聚合值，带变体编号和一个可选载荷。`enum_new` 的 32 位变体编号由编译器按类型声明顺序分配；`enum_tag` 只读取编号，`enum_value` 要求载荷存在。类型名为 `REnumN` 的规范化文本只用于编译期类型统一，字节码不携带枚举表；变体编号和载荷类型完全由编译期检查保证。入口函数的 flags 位 0 表示唯一参数接收宿主参数列表，此时参数类型固定为 `[]const RString`。

工具清单是常量区里的一个 kind 3 符号，内容以 `__ruyi_tools:` 开头，其后是紧凑 JSON：`{"version":1,"types":{...},"tools":[...]}`。`types` 只包含工具签名可达的记录类型，字段数组按运行时字段顺序排列；`tools` 保持声明顺序，每项含 `name`、`description`、`params`、`result` 和 `input_schema`。工具清单仍是独立的 kind 3 符号；Effect 表位于函数表之后，两者互不替代。`tool_call` 的 a 必须是字符串寄存器，b 必须是 JSON 寄存器；`tool_list` 不使用 a、b、c。
