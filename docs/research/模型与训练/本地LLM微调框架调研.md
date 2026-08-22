# 个人视角下的本地 LLM 微调全景（2025–2026）

所有 star 数均为 **2026-08-22** 从 GitHub API 获取的实时值。全景概述：Python/PyTorch 生态（Unsloth、LLaMA-Factory、axolotl、TRL+PEFT）依然占主导并已收敛整合；**torchtune 已于 2025 年停止维护**；Rust 生态（burn、candle、mistral.rs）以**推理为先**——burn 在 2026 年新增了原生 LoRA/QLoRA 原语，但没有开箱即用的 LLM 微调器；**llama.cpp 技术上能训练，但只是 WIP 概念验证**。

## 1. Python/PyTorch 框架

### Unsloth
- **GitHub：** https://github.com/unslothai/unsloth · **Stars：** 约 74,277 · **许可证：** 双许可 Apache-2.0（核心）+ AGPL-3.0（Studio UI）
- **2026 年状态：** 非常活跃（最近推送 2026-08-22）。现有桌面应用 + "Unsloth Studio" Web UI + `Unsloth Core` Python 库。支持 NVIDIA（RTX 30/40/50）、AMD、Intel、Apple、CPU、多 GPU；宣称"快 2 倍、省 70% 显存"。
- **最低硬件（1.5–8B）：** 免费 Colab（T4，16 GB）notebook 能跑 Llama 3.1 8B QLoRA 甚至 gpt-oss 20B QLoRA；8B QLoRA 在约 8–16 GB 显存上轻松可行。
- **LoRA/QLoRA：** 支持——LoRA、QLoRA、全量微调、预训练、DPO、GRPO、RL、FP8。（当前 README 未单独列出 DoRA；LoRA/QLoRA/全量/RL 有列出。）
- **GGUF 导出：** **原生支持**——"Export models with including GGUF, NVFP4, FP8 and more formats."

### LLaMA-Factory
- **GitHub：** https://github.com/hiyouga/LLaMA-Factory · **Stars：** 约 74,283 · **许可证：** Apache-2.0
- **2026 年状态：** 非常活跃；"Unified Efficient Fine-Tuning of 100+ LLMs & VLMs (ACL 2024)"；零代码 CLI + LLaMA-Board Web UI；2025 年 10 月加入 Megatron-core 后端。
- **最低硬件（来自 README 表格）：** QLoRA 4-bit：**7B 约 6 GB**、14B 约 12 GB、30B 约 24 GB、70B 约 48 GB。LoRA 16-bit：7B 约 16 GB。全量 bf16：7B 约 60 GB。1.5B 约 2–6 GB（QLoRA）即可。
- **LoRA/QLoRA：** 支持——LoRA、2/3/4/5/6/8-bit QLoRA（通过 AQLM/AWQ/GPTQ/LLM.int8/HQQ/EETQ），另有 DoRA、LongLoRA、LoftQ、PiSSA、GaLore、BAdam、APOLLO、OFT 等。
- **GGUF 导出：** 非原生——输出 HF 格式；用 llama.cpp `convert_hf_to_gguf.py` 转换。

### axolotl
- **GitHub：** https://github.com/axolotl-ai-cloud/axolotl · **Stars：** 约 12,385 · **许可证：** Apache-2.0
- **2026 年状态：** 非常活跃（例如 2025–2026 年加入 NVFP4 MoE LoRA、GRPO/GDPO、专家并行、BitNet 1.58-bit）。YAML 配置驱动。
- **最低硬件（1.5–8B）：** 需要 NVIDIA Ampere 及以上（bf16/FlashAttention）或 AMD GPU。7–8B 的 QLoRA 在约 10–16 GB 上可行（有针对单 GPU 的专项 "LoRA optimizations"）；1.5B 更少。
- **LoRA/QLoRA：** 支持——全量微调、LoRA、QLoRA、GPTQ、QAT（int8/int4/FP8/NVFP4/MXFP4）、DPO/IPO/KTO/ORPO、GRPO/GDPO、RM/PRM。
- **GGUF 导出：** **不支持**——文档明确："We do not currently support quantization techniques such as GGUF/GPTQ, EXL2 at the moment"；GGUF 是由 llama.cpp 转换产出的"部署工件"。

### torchtune（PyTorch）
- **GitHub：** https://github.com/meta-pytorch/torchtune（由 pytorch/torchtune 重定向）· **Stars：** 约 5,802 · **许可证：** BSD-3-Clause
- **2026 年状态：** **⚠️ 已停止维护**——README 横幅："Torchtune is no longer actively maintained: torchtune development wound down in 2025." 新项目请用 torchtitan/其他工具。
- **最低硬件（实测，Llama 3.1）：** 8B **QLoRA = 7.4 GiB**（1× RTX 4090）；8B LoRA = 16.2 GiB；8B 全量 = 18.9 GiB；Llama 3.2 3B QLoRA = 4.6 GiB。
- **LoRA/QLoRA：** 支持（曾是强项）——SFT、KD、DPO、PPO、GRPO、QAT，均有 LoRA/QLoRA 单设备配置。
- **GGUF 导出：** 非原生（HF checkpoint；torchao 量化 → llama.cpp 转换）。

### HuggingFace TRL
- **GitHub：** https://github.com/huggingface/trl · **Stars：** 约 19,118 · **许可证：** Apache-2.0
- **2026 年状态：** 活跃；RLHF 式后训练的标准（SFTTrainer、GRPOTrainer、DPOTrainer、KTOTrainer、RewardTrainer、DistillationTrainer），现已稳定。
- **最低硬件（1.5–8B）：** 从 1 块 GPU 起步（Accelerate/DDP/DeepSpeed/FSDP）。QLoRA 8B 放进 16 GB 消费级 GPU；HF 文档记录过 24 GB 消费级 GPU 上做 20B RLHF。
- **LoRA/QLoRA：** 通过 PEFT 集成（LoRA/QLoRA）与 Unsloth 内核支持；单 GPU 到多节点。
- **GGUF 导出：** 非原生（HF/PEFT 适配器；通过 llama.cpp 转换）。

## 2. DoRA / LoRA / QLoRA 工具

### HuggingFace PEFT
- **GitHub：** https://github.com/huggingface/peft · **Stars：** 约 21,572 · **许可证：** Apache-2.0
- LoRA、**DoRA**（`LoraConfig(use_dora=True)`）、**量化 QDoRA**，另有 VeLoRA、aLoRA、PiSSA、CorDA、LoRA-GA、OFT、AdaLoRA、IA3 等。4-bit QLoRA 通过 bitsandbytes 实现；3B LoRA 约 14.4 GB，12B LoRA 带 CPU offload 约 22 GB（A100 数据）。
- **GGUF 导出：** 不支持（HF 适配器；用 llama.cpp `convert_lora_to_gguf.py`）。

### bitsandbytes（QLoRA 量化后端）
- **GitHub：** https://github.com/bitsandbytes-foundation/bitsandbytes · **Stars：** 约 8,430 · **许可证：** MIT
- PyTorch 的 k-bit（8/4-bit）量化；大多数 QLoRA 技术栈的底层引擎。

## 3. Rust 框架

### burn（Rust）
- **GitHub：** https://github.com/tracel-ai/burn · **Stars：** 约 15,795 · **许可证：** 双许可 MIT + Apache-2.0
- **2026 年 LLM 微调状态：** 这是 Rust 侧的显著更新——**burn 在 2026 年把原生 LoRA 和 QLoRA 原语加进了核心**（`Module::apply_lora` / `Module::apply_qlora`、`Lora`/`QLora` 重参数化器、`burn-core/src/module/` 中的 `LoraAdapter`）。后端：CUDA、ROCm、Metal、Vulkan、WebGPU、CPU（CubeCL）。
- **注意：** 这些是低层积木，不是开箱即用的"微调 Llama-8B"工具；没有官方 1.5–8B 配方。硬件 = 任意受支持后端（消费级 GPU 或 CPU）。
- **GGUF：** 不支持 GGUF 导出；改为导入 ONNX / PyTorch / Safetensors。

### candle（HuggingFace Rust）
- **GitHub：** https://github.com/huggingface/candle · **Stars：** 约 20,940 · **许可证：** Apache-2.0（README 标注 MIT/Apache 双许可）
- **2026 年状态：** 以推理为主（"core goal is serverless inference"）；支持加载 llama.cpp GGUF **量化**模型做推理（如量化 LLaMA、量化 Qwen3 MoE）。后端 CPU/CUDA/WASM。
- **LLM 微调：** 非其目标；**LoRA 只能通过外部的 `candle-lora`**（https://github.com/EricLBuehler/candle-lora）。无 QLoRA/DoRA，无 GGUF 导出。

### mistral.rs
- **GitHub：** https://github.com/EricLBuehler/mistral.rs · **Stars：** 约 7,620 · **许可证：** MIT
- **2026 年状态：** 快速推理/服务引擎（兼容 OpenAI 与 Anthropic API），支持 GGUF（2–8-bit）与 UQFF 加载、ISQ、**用于推理的** LoRA 与 X-LoRA（按请求选择适配器）、硬件感知的 `mistralrs tune`（量化/设备推荐）。
- **LLM 微调：** **不支持**——它**不**训练/微调模型（仓库中没有训练模块）。用它来服务你在别处训练的模型/适配器。GGUF 导出：不适用（消费 GGUF）。

## 4. llama.cpp 本身——2026 年能训练吗？

- **GitHub：** https://github.com/ggml-org/llama.cpp · **Stars：** 约 125,053 · **许可证：** MIT
- **finetune 子项目状态：** 旧的顶层 `finetune/` 目录已**消失**；训练移到了 `examples/training/`（`llama-finetune` 二进制，来自 `finetune.cpp`）。官方 README 写道：
  > "So far finetuning is technically functional (for FP32 models and limited hardware setups) but the code is very much WIP. Finetuning of Stories 260K and LLaMA 3.2 1b seems to work with 24 GB of memory."
- **结论：** 2026 年仍是**概念验证 / WIP**——仅 FP32、无 LoRA/QLoRA、实际只对微型（≤1B）模型可用。**不是** 1.5–8B 微调的可行路径。
- llama.cpp 真正提供的是：`convert_hf_to_gguf.py`（HF→GGUF）和 **`convert_lora_to_gguf.py`**（HF LoRA 适配器 → GGUF LoRA），所以你可以用 PEFT/TRL/Unsloth 训练，然后**用 `--lora` 加载 GGUF 适配器**做本地服务。

## 5. 单台 Linux 机器上的完全本地微调 + 服务（RTX 4090 或纯 CPU）

**可以，这在 2026 年是成熟工作流。** 推荐技术栈：

- **RTX 4090（24 GB）：** QLoRA 轻松微调 1.5–8B；通过 QLoRA 甚至可到 14–32B。
  - Unsloth（最快内核、省 70% 显存；Llama 3.1 8B QLoRA 约 8–16 GB），**原生 GGUF 导出** → 用 `llama.cpp` 的 `llama-server`（OpenAI 兼容 API）或 Ollama 服务。Unsloth Desktop/Studio 在 Linux 上把运行+训练+部署打包在一个应用里。
  - LLaMA-Factory（Web UI + CLI，8B QLoRA 约 6–10 GB）→ 导出 HF → `convert_hf_to_gguf.py` → 用 llama.cpp/Ollama/vLLM 服务。
  - TRL + PEFT（+bitsandbytes/Unsloth），如果你用 transformers 写脚本；8B QLoRA 16 GB。
  - axolotl 用于 YAML 配置/高级方法（8B QLoRA 放得下）。
- **纯 CPU：** 微调可行但**慢**——坚持 0.5–3B + QLoRA（Unsloth 有 CPU 模式；LLaMA-Factory 可跑 CPU；llama.cpp `llama-finetune` 在 CPU 上适用于 ≤1B）。CPU 服务没问题，用 llama.cpp/Ollama GGUF（8B 量化也行）。
- **端到端全本地闭环：** 用 **Unsloth** 训练 → 直接导出 **GGUF** → 用 **llama.cpp/Ollama** 服务——全在同一台 Linux 机器上，不需要云。（Unsloth 甚至把 llama.cpp 打包为它的 GGUF 后端，支持 CPU/CUDA/ROCm/Vulkan GGUF 推理。）

**关键注意事项：**
- **torchtune 已死**（2025 年停更）——不要在上面开新项目。
- Rust（burn/candle/mistral.rs）以推理为先；burn 的 2026 LoRA/QLoRA 原语有前景，但训练管线得自己搭。
- llama.cpp 原生训练仍是 WIP；只用于微型实验。

## 来源
- https://github.com/unslothai/unsloth（README：特性、LoRA/QLoRA、GGUF 导出、许可证、硬件/notebook）
- https://api.github.com/repos/unslothai/unsloth（stars、许可证、活跃度）
- https://raw.githubusercontent.com/hiyouga/LLaMA-Factory/main/README.md（特性、DoRA、硬件表、许可证）
- https://api.github.com/repos/hiyouga/LLaMA-Factory（stars、许可证）
- https://raw.githubusercontent.com/axolotl-ai-cloud/axolotl/main/README.md（训练方法、硬件、许可证）
- https://github.com/axolotl-ai-cloud/axolotl（通过 sourcegraph 的 docs/quantize.qmd 与 support-matrix.qmd：不支持 GGUF、GGUF 不可训练）
- https://api.github.com/repos/axolotl-ai-cloud/axolotl（stars、许可证）
- https://raw.githubusercontent.com/meta-pytorch/torchtune/main/README.md（停更横幅、显存表、方法、许可证）
- https://api.github.com/repos/pytorch/torchtune（stars、许可证、组织迁移）
- https://raw.githubusercontent.com/huggingface/trl/main/README.md（trainer、PEFT/Unsloth 集成、许可证）
- https://api.github.com/repos/huggingface/trl（stars、许可证）
- https://raw.githubusercontent.com/huggingface/peft/main/README.md（显存数字、LoRA、集成）
- https://api.github.com/repos/huggingface/peft（stars、许可证）
- https://github.com/huggingface/peft（通过 sourcegraph 的 src/peft/tuners/lora/config.py：use_dora/DoRA）
- https://api.github.com/repos/bitsandbytes-foundation/bitsandbytes（stars、许可证）
- https://raw.githubusercontent.com/tracel-ai/burn/main/README.md（后端、许可证、生态）
- https://github.com/tracel-ai/burn（通过 sourcegraph 的 crates/burn-core/src/module/lora.rs：原生 LoRA/QLoRA）
- https://api.github.com/repos/tracel-ai/burn（stars、许可证）
- https://raw.githubusercontent.com/huggingface/candle/main/README.md（推理定位、GGUF 量化模型、candle-lora、许可证）
- https://api.github.com/repos/huggingface/candle（stars、许可证）
- https://raw.githubusercontent.com/EricLBuehler/mistral.rs/master/README.md（推理用 LoRA、GGUF/UQFF、无训练）
- https://api.github.com/repos/EricLBuehler/mistral.rs（stars、许可证）
- https://raw.githubusercontent.com/ggml-org/llama.cpp/master/examples/training/README.md（llama-finetune WIP 状态）
- https://api.github.com/repos/ggml-org/llama.cpp（stars、许可证、仓库根目录列表显示无 finetune/ 目录但有 convert_lora_to_gguf.py）
- https://github.com/ggml-org/llama.cpp（通过 sourcegraph 的 examples/training/finetune.cpp 与 CMakeLists.txt）
