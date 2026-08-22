# LoRA 适配器服务与热交换（截至 2026 年 8 月）

## 1. llama.cpp / llama-server

**CLI 参数**（已在 `tools/server/README.md` 中验证）：
- `--lora FNAME` — LoRA GGUF 适配器路径；**逗号分隔可加载多个适配器**
- `--lora-scaled FNAME:SCALE,...` — 带每适配器缩放系数的适配器（如 `lora_a.gguf:0.5,lora_b.gguf:0.5`）
- `--lora-init-without-apply` — 加载适配器但初始为禁用状态（scale 0）；之后可通过 HTTP API 启用

**同时多适配器：** 支持。可以加载多个适配器，不同的适配器/缩放系数可以并行运行在不同的 server slot 上。每个 `/completion` 或 `/v1/chat/completions` 请求接受按请求生效的 `"lora": [{"id":0,"scale":0.7}]` 字段，会覆盖全局 scale（由服务器单元测试 `test_lora_per_request` 证实）。

**不重启热交换——支持，但有注意事项。** 服务器暴露：
- `GET /lora-adapters` → 返回已加载的适配器，形如 `[{"id":0,"path":"my_adapter_1.gguf","scale":0.0}, ...]`
- `POST /lora-adapters` → 设置全局 scale：`[{"id":0,"scale":0.2},{"id":1,"scale":0.8}]`；设为 scale 0（或移除条目）即可禁用
- 按请求的 `lora` 字段（见上）

注意事项：根据 `server-context.cpp`（`construct_lora_list` 只修改启动时已加载适配器的 scale），`/lora-adapters` 端点**只对启动时通过 `--lora` 注册的适配器做开关/重新调 scale**——它不能在不重启的情况下把一个全新的适配器*文件*从磁盘加载进运行中的服务器。所以 llama.cpp 当前的"热交换"含义是对预加载适配器的启用/禁用/调 scale（以及切换哪些 slot 使用它们），而不是在运行时注册任意新的 GGUF 文件。

**`convert_lora_to_gguf.py` 工作流**（已从脚本本身和 `tests/test-lora-conversion-inference.sh` 验证）：
- 把 HF PEFT LoRA（`adapter_config.json` + `adapter_model.safetensors` 或 `.bin`）转换为 GGUF 适配器
- `python convert_lora_to_gguf.py <lora_dir> --base <base_model_config_dir> --outtype f16`（也支持 `bf16`、`q8_0`、`f32`、`auto`；或用 `--base-model-id <hf-id>` 从 HF 拉取基座配置）
- 只需要基座模型的**配置**，不需要权重；读取 `lora_alpha`，处理 mergekit-extract-lora 适配器、aLoRA 调用 token、新词表 embedding（PR #9948）
- Unsloth 流程（已在 Unsloth 文档中验证）：训练 → `model.save_pretrained("finetuned_lora")`（PEFT 格式）→ `convert_lora_to_gguf.py` → 用 `llama-server --lora` 服务。Unsloth 还文档化了用于导出完全合并模型的 `save_pretrained_gguf`，而 Ollama 的导入文档明确指出 `convert_lora_to_gguf.py` 是产出 GGUF 适配器的方法。

**量化 LoRA：** 支持——`--outtype q8_0` 产出 Q8_0 量化的 LoRA GGUF，服务器像普通适配器一样加载。另有 `llama-export-lora`，可把适配器合并进基座 GGUF：`llama-export-lora -m base.gguf --lora lora.gguf -o merged.gguf`。

## 2. vLLM multi-LoRA（已从 docs.vllm.ai + 源码验证）

- `--enable-lora` 开启 LoRA 支持
- `--lora-modules {name}={path}` 在启动时注册适配器（或 JSON 形式 `'{"name":..., "path":..., "base_model_name":...}'`）
- 配置项（默认值来自 `vllm/config/lora.py`）：`max_loras`（默认 **1**）、`max_lora_rank`（默认 **16**）、`max_cpu_loras`（默认等于 `max_loras`）、`lora_dtype`（"auto"）、`--lora-target-modules`（把 LoRA 限制到特定模块后缀如 `o_proj`）
- **动态加载（热交换）：** 设置 `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True`，然后 `POST /v1/load_lora_adapter {"lora_name":..., "lora_path":...}` 和 `POST /v1/unload_lora_adapter {"lora_name":...}`。`load_inplace: true` 在保留名字的情况下替换已有适配器的权重（用于异步 RL 循环）
- **LoRAResolver 插件**（文件系统、HF Hub）在首次请求新模型名时自动加载适配器（vLLM 自带 `lora_filesystem_resolver` / `lora_hf_hub_resolver`）；被标记为不安全/不建议生产使用
- 请求通过 OpenAI `model` 参数（即 lora 名字）选择适配器。基座模型和多个 LoRA 可以在同一批次中并发服务（每批次最多 `max_loras` 个）
- 较新特性：带 `base_model_name` + 模型卡血统的 JSON `--lora-modules`、混合 2D/3D MoE LoRA 格式、按模态默认的多模态 LoRA

## 3. LoRAX 与 Predibase——维护状态（已通过 GitHub API 验证）

- 仓库 `predibase/lorax`：Apache-2.0，约 3.8k stars，**未归档**
- **`main` 最后一次 commit：2026-05-28**（`fix: make AlternativeToken.logprob optional (#785)`）；`pushed_at` 2026-05-28；仓库元数据 2026-08-21 有更新 → 2026 年中仍在接收 commit
- **但是：** 最后一个打了 tag 的 GitHub *release* 是 `lorax-0.4.0`（2025-01-13；更早的 release 是 2024 年 11 月的 v0.12.x），PyPI 上 `lorax-client` 包的最后版本是 **0.6.3（2024-09-18）** → 尽管服务器 commit 仍在继续，正式 release 和 Python 客户端已停滞约 1.5–2 年
- 我**无法验证** Predibase 商业化/托管平台在 2026 年的状态（本次调研期间所有搜索引擎都在超时）——标记为**无法验证**
- 特性（来自 README/文档）：按请求的动态 just-in-time 适配器加载（`adapter_id` 可来自 HF/Predibase/本地/S3）、异构连续批处理、"Adapter Exchange Scheduling"（在 GPU 与 CPU 之间异步预取/卸载适配器）、按请求的适配器合并、SGMV/Punica 内核、张量并行、量化基座模型（bitsandbytes/GPTQ/AWQ）、OpenAI 兼容 API；从 TGI v0.9.4 fork 而来

## 4. Ollama ADAPTER / Modelfile（已从文档 + 解析器源码验证）

- 在 Modelfile 中写 `ADAPTER <path to safetensor adapter dir>` 或 `ADAPTER ./ollama-lora.gguf`
- 支持的 safetensor 适配器：**Llama (2/3/3.1)、Mistral (1/2/Mixtral)、Gemma (1/2)**；支持架构的 GGUF 适配器
- **限制：** 适配器在 `ollama create` 时**被烘焙进模型——没有运行时热交换**（切换适配器 = 构建新模型）。每个 Modelfile 只支持**一个适配器**——已在 `parser/parser.go` 中确认，`adapter` 命令执行 `req.Adapters = digestMap`（赋值而非追加）。文档警告必须使用与训练时完全相同的基座模型（`FROM`），并优先使用**非量化（非 QLoRA）适配器**（否则"行为会不稳定"）。GGUF 适配器可以用 llama.cpp 的 `convert_lora_to_gguf.py` 生成（见 Ollama 导入文档）。

## 5. mlx-lm（已从 PyPI + `mlx_lm/LORA.md` 验证）

- **现在是独立仓库：** `ml-explore/mlx-lm`（从 mlx-examples 拆出）；持续发版——最新 **0.31.3（2026 年 4 月 22 日）**；仅支持 Apple Silicon（MLX）
- **`mlx_lm.lora`**（微调）：`mlx_lm.lora --model <model> --train --data <train.jsonl> --iters 600 [--adapter-path ...] [--fine-tune-type lora|dora|full] [--num-layers N]`；训练**量化**基座模型时自动使用 QLoRA；适配器保存为 `adapters/`（safetensors + 配置）
- **加载适配器生成**（无服务器；加载时生效）：`mlx_lm.generate --model <model> --adapter-path <path> --prompt "..."`；用 `mlx_lm.lora --test` 评估
- **`mlx_lm.fuse`**：`mlx_lm.fuse --model <model> [--adapter-path ...] [--save-path ...]` 把适配器融进权重；可选 `--upload-repo`、`--hf-path`、`--export-gguf`（GGUF 导出仅限 **Mistral/Mixtral/Llama 类模型的 fp16**）、`--gguf-path`
- mlx-lm 本身没有多适配器服务/热交换（单进程，加载时应用适配器；用 fuse 持久化）

## 6. 每适配器内存开销与切换延迟

**已验证（定性）：**
- **vLLM：** 内存随 `max_lora_rank` 增长（rank 越大内存越多；应设为实际最大 rank）和 `max_loras` 增长（每个 LoRA 槽位需要自己的预分配张量）；通过 `max_cpu_loras` 做 CPU 缓存；LoRA 权重相对基座模型只是微小的低秩 A/B 矩阵。官方文档有指引但**没有具体 MB 数字**。
- **LoRAX：** 宣称"单 GPU 上数千个微调模型"、JIT 适配器加载"不阻塞并发请求"、并发适配器数增长时延迟"近乎恒定"（GPU/CPU 间的适配器交换调度）。
- **llama.cpp：** 当某个 slot 的活跃 LoRA 集合变化时，该 slot 的 prompt 缓存会被清空，prompt 必须重新处理（已在 `server-context.cpp` 验证：`"clearing cache for lora change"`）——所以切换成本 ≈ 重新处理 prompt；切换已加载适配器的 scale 很便宜（张量重新指向）。

**估算（未验证——未找到官方来源）：** 对 7B 级模型（32 层、hidden 4096、适配 q/k/v/o/gate/up/down），rank-`r` LoRA ≈ 2 × 32 × 7 × 4096 × r ≈ 190 万·r 参数 → r=8 时约 1500 万参数（fp16 约 30 MB），r=16 时约 59 MB；Q8_0 量化大致把存储减半。首次加载新适配器可能需要数秒（下载/解析），而切换已加载的适配器实际是毫秒级；在 llama.cpp 中额外成本主要来自适配器切换后的 prompt 重处理。这些数字应视为粗略估算，不是有来源的实测。

---

## 来源
- https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/server/README.md
- https://raw.githubusercontent.com/ggml-org/llama.cpp/master/convert_lora_to_gguf.py
- https://github.com/ggml-org/llama.cpp/blob/master/tools/export-lora/README.md
- https://github.com/ggml-org/llama.cpp/blob/master/tools/server/server-context.cpp
- https://github.com/ggml-org/llama.cpp/blob/master/tools/server/server.cpp
- https://github.com/ggml-org/llama.cpp/blob/master/tools/server/tests/unit/test_lora.py
- https://docs.vllm.ai/en/latest/features/lora.html
- https://github.com/vllm-project/vllm/blob/main/vllm/config/lora.py
- https://github.com/vllm-project/vllm/blob/main/examples/features/lora/multilora_offline.py
- https://github.com/predibase/lorax
- https://api.github.com/repos/predibase/lorax
- https://api.github.com/repos/predibase/lorax/commits?per_page=1
- https://api.github.com/repos/predibase/lorax/releases?per_page=3
- https://pypi.org/pypi/lorax-client/json
- https://predibase.github.io/lorax/ 与 https://predibase.github.io/lorax/models/adapters/
- https://docs.ollama.com/modelfile
- https://github.com/ollama/ollama/blob/main/docs/import.mdx
- https://github.com/ollama/ollama/blob/main/parser/parser.go
- https://pypi.org/project/mlx-lm/
- https://raw.githubusercontent.com/ml-explore/mlx-lm/main/mlx_lm/LORA.md
- https://unsloth.ai/docs/basics/inference-and-deployment/vllm-guide/lora-hot-swapping-guide.md
- https://unsloth.ai/docs/basics/inference-and-deployment/saving-to-gguf.md
- https://unsloth.ai/docs/basics/inference-and-deployment/saving-to-ollama.md
- https://unsloth.ai/docs/basics/inference-and-deployment/llama-server-and-openai-endpoint.md
