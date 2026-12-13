# 性能基准

基准脚本在 `tests/bench.sh`，程序在 `bench/`。它只使用如意源码和宿主能力，不启动 shell、Python 或 Node。

```sh
zig build bench -Doptimize=ReleaseFast
BENCH_STRACE=1 zig build bench -Doptimize=ReleaseFast
```

`zig build bench` 运行四个程序：

| 名称 | 程序 | 负载 |
| --- | --- | --- |
| `arith` | `bench/arith.ruyi` | 500 万次整数自增循环 |
| `json` | `bench/json.ruyi` | 5 万次 JSON 解析与序列化 |
| `fs` | `bench/fs.ruyi` | 200 次读取 1 MiB 文本文件 |
| `tool` | `bench/tool.ruyi` | 5000 次工具调用和参数/结果 JSON 转换 |

脚本用 `/usr/bin/time -f '%e %M'` 记录墙钟秒数和峰值常驻内存（KiB）。设置 `BENCH_STRACE=1` 时再用 `strace -c -f` 记录系统调用总数；系统调用数只统计该次进程及其子进程。

## 参考数据

2026-12-12，Linux x86_64，8 核。Zig 构建方式为 `ReleaseFast`。

| 名称 | 墙钟 | 峰值内存 | 系统调用 |
| --- | --- | --- | --- |
| `arith` | 0.63 s | 2816 KiB | 未记录 |
| `json` | 0.06 s | 3584 KiB | 未记录 |
| `fs` | 0.19 s | 211040 KiB | 未记录 |
| `tool` | < 0.01 s | 3072 KiB | 未记录 |

同一组程序在默认 `Debug` 构建下为 `arith` 7.26 s、`json` 0.59 s、`fs` 0.86 s、`tool` 0.05 s；峰值内存分别约 9728、10752、218032、10240 KiB。调试构建适合验证正确性，比较性能时使用 `ReleaseFast`。

`fs` 的峰值内存主要来自每次读取 1 MiB 文件时的分配；当前实现按调用返回独立字符串，不复用缓冲区。`tool` 的耗时包含清单解析（只在第一次调用时）、参数 JSON 转记录、函数调用、结果转 JSON 和审计回调。

## 记录方式

基准数字依赖机器、内核和构建选项。提交性能改动时，在同一台机器上用相同构建选项运行前后两组数据，并记录在变更说明中。脚本不设阈值，避免把共享机器的噪声当成回归；需要守门时，单独比较多次运行的中位数。
