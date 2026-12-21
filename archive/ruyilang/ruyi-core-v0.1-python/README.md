# 悟空 · 如意编译器

如意 Core v0.1 的本机编译器。前端用 Python 3.10+ 实现，原生后端生成 C11，调用 Linux 本机 GCC 或 Clang 生成 ELF。语言定义见[中文规格](docs/ruyi-spec.txt)和[英文规格](docs/ruyi-spec-en.txt)。

## 编译并执行

在仓库根目录运行以下命令。示例中 `start` 返回 7，宿主将其作为进程退出码。

```sh
cat > /tmp/seven.ruyi <<'EOF'
(module demo (fn start () i32 (block (return (add 3 4)))))
EOF
python3 -m ruyi /tmp/seven.ruyi --emit exe --entry start -o /tmp/seven
/tmp/seven
echo $?
```

`--emit check` 只做源语言检查。`--emit c` 和 `--emit header` 默认输出到标准输出，可用 `-o` 写入文件。默认的 `--emit obj` 在源码旁生成同名 `.o` 文件。调用带参数的函数时，将宿主与 `.o` 链接，并在宿主中包含生成的头文件。只有 `--emit exe` 的入口适配器要求 `() -> i32`。`--cc clang` 可选择本机 C 编译器；`usize` 使用本机指针宽度。

## 增量前端

```python
import struct
from ruyi.frontend import Frontend

parser = Frontend(struct.calcsize('P') * 8)
parser.feed('(module demo (fn start () i32 (block (return ')
parser.feed('(add 3 4)))))')
module = parser.finish()
```

`feed` 接受任意分块的源码文本；括号或分隔符明确原子边界后即可检查该原子。`finish` 检查文件结尾并返回带类型的模块树。命令行从同一棵树生成 C。当前接口用于推进已接受的文本，候选 Token 的试探、回滚和猴头采样集成属于后续工作。

运行测试：`python3 -m unittest discover -s tests -v`。
