# 悟空（wukong）· 本地调推一体引擎

`wukong` 是运行在用户本机的**调推一体**引擎：用单个可执行文件完成 GGUF 模型的本地推理与 LoRA 微调，向上层智能体、IDE 和应用提供通用的 OpenAI Chat Completions、OpenAI Responses、Anthropic Messages 接口，面向消费级算力卡。它借鉴 Strata 一类引擎的形态，聚焦推理、微调、反馈数据闭环与版本管理；不实现智能体 harness，也不绑定某一种编程语言。产品定位与命令契约见[产品目标](docs/product-goals.md)，引擎方向见[产品方向](docs/product-direction.md)。

> 2026-12-21 调整：原悟空项目的如意语言和 `ruyi` 工具链已迁出为独立的 `ruyilang` 项目；原 houtou 推理引擎已合入本仓库，统一为 `wukong` 可执行文件。

## 构建与运行

需要 Zig 0.17（`make` 会自动回退到 `/home/wisedu/software/zig-x86_64-linux-0.17.0/zig`）。仓库在 NFS 上时，构建缓存放在 `/mnt/tmp/wukong-cache`。

```sh
make cpu            # CPU 版：zig build
make                # CPU + CUDA（-Dcuda=true）
make test           # zig build test --summary all
zig build --cache-dir /mnt/tmp/wukong-cache
```

推理示例（CUDA 构建默认走 CUDA，CPU 构建走 CPU）：

```sh
./zig-out/bin/wukong /mnt/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q8_0.gguf               # 查看 GGUF 元数据与张量
./zig-out/bin/wukong run /mnt/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q8_0.gguf '用一句话介绍杭州。' -n 64
./zig-out/bin/wukong chat /mnt/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q8_0.gguf request.json -n 96
./zig-out/bin/wukong serve /mnt/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q8_0.gguf --model qwen --port 8080
./zig-out/bin/wukong tui /mnt/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q8_0.gguf
```

`serve` 在同一端口提供 `POST /v1/chat/completions`、`POST /v1/responses` 和 `POST /v1/messages`（`anthropic-version: 2023-06-01`），支持流式 SSE、工具调用与 Qwen3.5 图文输入。细节见[对话 API](docs/chat-api.md)。

硬件探测与选型：

```sh
./zig-out/bin/wukong detect --json
./zig-out/bin/wukong plan --catalog catalog.json --site hf --disk-free 107374182400
./zig-out/bin/wukong caps --json
./zig-out/bin/wukong adapter list
```

`detect` 输出本机硬件指纹，`plan` 解析女娲目录、选择匹配构建并估算/推荐模型，`caps` 声明本构建能力，`adapter` 管理 adapter 版本目录。设计见[硬件探测与选型](docs/hardware-selection.md)。`tune`/`eval` 子命令当前返回“未实现”，待调推里程碑落地。

## 当前状态

- **推理**：支持 Qwen3、Qwen3.5、Qwen4（`qwen4exp`）、DeepSeek-V4.1-Flash（`deepseek41`）和 Inkling 2 Mini 的 GGUF 推理，CPU 与 CUDA 后端；支持推测解码（MTP / DSpark）、多模态（Qwen3.5）与 safetensors 模型目录。
- **对话服务**：OpenAI Chat Completions / Responses 与 Anthropic Messages 三套协议共用内部消息模型，工具调用、SSE 流式输出已接入。
- **Adapter 运行时**：读取 GGUF LoRA adapter，在 qwen35 选定线性层执行旁路 `y = W_q x + scale·(x A)B`；支持 `--adapter FILE|active` 与 `adapter` 版本目录热切换。
- **调推一体**：需求、设计与计划见[需求](docs/requirements.md)、[调推一体设计](docs/tuning-design.md)、[调推一体工作计划](docs/tuning-plan.md)。LoRA 训练内核与 `tune`/`eval` 尚未实现；`caps` 当前声明 `tuning.supported=false`。
- **硬件探测与选型**：`detect`、`plan` 已实现离线探测、目录解析、构建匹配、资源估算与固定路径 URL；女娲目录 HTTP 获取、模型站点测速、断点下载与 `--tuning` 选型待实现。

## 目录

| 路径 | 职责 |
| --- | --- |
| `src/main.zig`、`src/cli/` | 命令分派、推理参数、GGUF 查看与聊天模板诊断、`caps`、`adapter` |
| `src/engine.zig`、`src/root.zig` | 引擎加载与库模块公共接口 |
| `src/engine/` | 硬件探测与 `wukong` 构建/模型选型（`detect`/`plan`） |
| `src/engines/`、`src/backend.zig`、`src/backends/` | 各模型架构的前向与生成；执行接口与 CPU/CUDA 实现及 kernel |
| `src/gguf.zig`、`src/tokenizer/`、`src/chat/`、`src/vision/` | GGUF 解析、分词、对话模板与输出解析、图像解码与视觉编码 |
| `src/server/`、`src/tui/` | HTTP 服务与各 API 协议适配；交互式终端界面 |
| `src/adapter*.zig`、`src/model_adapters.zig`、`src/tune/` | adapter 读写与运行时、调推状态目录 |
| `src/tests/`、`tests/`、`testdata/` | 模块内跨组件测试、C kernel 对拍、进程级验收脚本与参考数据 |
| `docs/`、`archive/` | 模型与量化规范、产品/调推文档；历史归档（`archive/ruyilang/` 为迁出前的如意语言内容） |

## 开发资料

- 内核开发规则、调试开关、性能分析与踩坑记录见[引擎开发总体要求](AGENTS-engine.md)。
- 对话接口与模板渲染见[对话 API](docs/chat-api.md)；模型规范见 `docs/qwen35-spec.md`、`docs/qwen35-gdn.md`、`docs/quant-correctness.md`；性能分析见 `docs/perf-analysis.md`、`docs/cuda-bench*.md`。
- 调推一体：[需求](docs/requirements.md)、[设计](docs/tuning-design.md)、[工作计划](docs/tuning-plan.md)。
- 项目许可：代码仓库暂未声明许可证文件（`ruyilang` 项目使用 MIT 许可证，见其仓库 `LICENSE`）。
