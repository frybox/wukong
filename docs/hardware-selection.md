# 硬件探测与 wukong 选型

本文定义 `wukong` 根据本机软硬件配置选择 `wukong` 构建变体、推荐模型以及从固定站点路径下载的设计。选型逻辑由数据驱动：女娲目录提供 `wukong` 构建与支持模型（含调推能力与调推元数据），本机探测结果提供资源约束，站点测速结果决定下载来源。本地推理/调推的实现约束见 `docs/product-goals.md`、`docs/requirements.md` 与 `docs/tuning-design.md`。

## 总体流程

1. 探测本机硬件，生成 `HardwareFingerprint`。
2. 从女娲（`nuwa.ruyiai.dev`）获取 `wukong` 版本目录，选出匹配本机的构建；若需要本地调推，优先选择声明了 `capabilities.tuning.supported=true` 的构建。当前二进制不匹配时可下载更合适的构建变体并替换自身（自举分发）。
3. 对 `hf`、`hf-mirror`、`ms` 三个站点测速，选出最合适的站点。
4. 从所选 `wukong` 构建对应的明确支持模型清单中筛选模型；该清单由 `wukong` 声明，随女娲目录提供。调推模式下同时检查模型条目的 `tuning` 元数据。
5. 按本机显存、内存和硬盘空间估算每个模型的运行占用与适配等级；调推模式下另外读取训练显存要求和主机卸载要求，并显示可调推/仅推理/不适合的结论。默认推荐最适合本机的一款。
6. 用户确认模型，或选择本机已经下载的模型。
7. 根据所选站点，使用模型中记录的固定路径，直接从该站点下载。
8. 运行时由同一 `wukong` 二进制内建引擎执行推理；空闲时段按调推能力与资源预算触发 `tune`/`eval`（单模式串行，训练前释放推理显存），并按 adapter 清单原子切换或回滚。

三个站点都对应同一套明确的模型路径，模型条目为每个站点记录固定路径，下载时直接使用：

```text
hf:        <site>/models/<repo>/<file>
hf-mirror: <site>/models/<repo>/<file>
ms:        <site>/models/<repo>/<file>
```

代码实现允许站点前缀与路径拼接，也允许模型条目直接提供完整 URL。

## 本机硬件探测

统一输出 `HardwareFingerprint`：

```text
os: { name, version, arch, abi }
cpu: {
  arch: x86_64 | arm64 | riscv64,
  vendor, model, physical_cores, logical_cores,
  features: [avx2, avx512f, amx, neon, sve, dotprod, i8mm, rvv, ...],
  total_mem_bytes, available_mem_bytes
}
gpus: [{
  vendor, model, pci_vendor_id, pci_device_id,
  integrated,
  unified_memory,          // Apple Silicon、APU、Jetson 等
  vram_total_bytes, vram_free_bytes,
  recommended_working_set_bytes,
  driver_version,
  runtimes: { cuda, rocm, oneapi, metal, vulkan, runtime },
  compute_capability,      // NVIDIA sm_xx
  gfx_arch,                // AMD gfxNNN
  metal_family,            // Apple
  supported_backends
}]
storage: [{ path, free_bytes, total_bytes }]
```

各平台探测方式：

- **Linux**：`/proc/cpuinfo`、`/proc/meminfo`、`/sys/class/drm`、`/sys/module/*/version`；NVIDIA 通过 `nvidia-smi` 补全型号、显存、驱动和计算能力；AMD/Intel 读取 sysfs 和内核驱动；RISC-V 读取 ISA 信息检测 RVV。
- **Windows**：`RtlGetVersion` 读取系统版本，`GlobalMemoryStatusEx` 读取内存，注册表读取 CPU 型号与厂商，`GetNativeSystemInfo` 与 `GetLogicalProcessorInformationEx` 读取核心数，`IsProcessorFeaturePresent` 检测指令集，`GetDiskFreeSpaceExW` 读取磁盘；GPU 通过 `nvidia-smi` 与 PowerShell 查询 `Win32_VideoController` 获取型号、显存和驱动。
- **macOS**：`sw_vers` 读取系统版本，`sysctl` 读取 CPU 型号、核心数、内存与指令集，`vm_stat` 估算可用内存，`df -Pk` 读取磁盘；GPU 通过 `system_profiler SPDisplaysDataType` 读取型号、显存和 Metal 版本，Apple Silicon 按统一内存处理。

集成显卡和统一内存设备不能让显存和内存相加：GPU 与 CPU 共用同一个内存池，可用上限取系统内存余量与推荐工作集的较小值。

探测只做读取和本机运行时查询，不通过 shell 拼接命令；单项失败时保留空值并降低匹配优先级，不整体失败。

## 女娲上的 wukong 构建目录

构建变体命名：

```text
wukong-<version>-<os>-<arch>-<backend>[-<flavor>]
```

示例：

- `linux-x86_64-cuda12.4`
- `linux-x86_64-rocm6.2`
- `linux-x86_64-vulkan`
- `linux-x86_64-cpu-avx2`
- `windows-x86_64-cuda12.4`
- `windows-arm64-cpu-neon`
- `macos-arm64-metal`
- `linux-riscv64-cpu-rvv`

目录条目包含：

```text
id, version
os, arch, min_os_version
backend, gpu_vendors
min_driver, min_runtime
min_compute_capability, compute_capabilities, gfx_arches
cpu_features
capabilities: {
  quant_types, model_architectures,
  max_context, partial_offload,
  tensor_split, tool_calling,
  tuning?: {
    supported, methods, adapter_formats, adapter_dtypes,
    base_quant_types, host_offload,
    gradient_checkpointing, chunked_cross_entropy,
    gradient_accumulation, lora_dropout, max_seq_len
  }
}
size_bytes, sha256, url, mirrors
```

`capabilities.tuning` 为可选扩展：缺失或 `supported=false` 的构建只作纯推理构建；调推模式下优先选择声明了调推能力的构建。字段的权威定义由 `wukong caps` 的能力声明声明，女娲目录只做发布与传递。

选型优先级：

| GPU 厂商 | 首选 | 次选 | 兜底 |
| --- | --- | --- | --- |
| NVIDIA | CUDA | Vulkan | CPU |
| AMD | ROCm/HIP（驱动和 gfx 架构匹配） | Vulkan | CPU |
| Intel | Level Zero/oneAPI | Vulkan | CPU |
| Apple | Metal | CPU | — |
| 国产 GPU | 目录声明的厂商后端 | 通用后端 | CPU |

CPU 构建按指令集匹配：

- x86_64：`avx512` > `avx2` > 基础版
- arm64：`dotprod/i8mm/sve` > 基础 NEON
- riscv64：`rvv` > 标量版

硬性条件包括操作系统、架构、系统版本、驱动和运行时版本、计算能力或 gfx 架构、CPU 特性和 ABI。满足硬性条件后，比较主 GPU 后端优先级、能力匹配程度、调推能力（调推模式下）和 `wukong` 版本。没有匹配的调推构建时明确提示，并回退到纯推理构建（若可用）。

多 GPU 机器先为每个 GPU 与构建的配对打分，选出最佳主 GPU。构建声明支持 `tensor_split` 时，可以进一步评估多卡合并显存；对于专家权重需要主机卸载或跨卡切分的大模型（如 Qwen3.8-Flash-Next 在 24 GB 卡上），选型结果必须标注“需要主机卸载/训练受限”，不能按全显存驻留估算。

## 三个站点测速与固定路径

拿到 `wukong` 构建后：

1. 对 `hf`、`hf-mirror`、`ms` 分别请求探测路径的小文件或文件前几 MiB（Range 请求），记录首字节延迟和吞吐，每站测两轮并设置超时。
2. 综合分按首字节延迟占 30%、吞吐占 70% 计算，失败站点直接排除。
3. 选分最高的站点，缓存结果（默认 24 小时），支持用户手动覆盖。
4. 读取所选 `wukong` 构建明确声明的支持模型清单。清单来自 `wukong` 能力数据，不依赖站点返回的模型目录。
5. 模型条目包含三个站点的固定路径，选中站点后直接解析为下载 URL。

模型条目字段：

```text
id, display_name, file, size_bytes, sha256,
quant, format, model_arch, context_max,
kv_bytes_per_token, tool_calling, multimodal,
quality: { agentic, coding, general },
min_wukong_version,
tuning?: {
  supported, methods, adapter_format,
  default_rank, max_rank, default_alpha, default_dropout, targets,
  train_min_vram_bytes, train_recommended_vram_bytes,
  host_offload_required, notes
},
paths: { hf, hf-mirror, ms }
```

`tuning` 字段缺失时按仅推理处理；`methods` 首期支持 `lora`，`adapter_format` 首期为 `gguf`。`targets` 使用 wukong 定义的逻辑模块名（如 `attn_q`、`attn_k`、`attn_v`、`attn_output`、`ffn_gate`、`ffn_up`、`ffn_down`；`qwen4exp` 采用 SelfForge 风格共享主干集合，含 GDN 投影、HC/残差混合与共享专家模块）。已确认默认值：`qwen35` 为 rank 8 / alpha 16 / dropout 0；`qwen4exp` 为 rank 64 / alpha 128 / dropout 0.05（冻结全部路由专家、Router、PLE 表等）。训练显存字段由 wukong 实测基准填写；未实测的模型不得用占位值宣称支持本机训练。

## 调推能力选择与运行时协作

### 调推选型规则（已确认，实现待开发）

1. **构建选择**：基础硬性条件通过后，调推模式要求 `build.capabilities.tuning.supported == true`；多个候选仍按 GPU 后端优先级、能力匹配度和版本排序。没有调推构建时回退到纯推理构建并提示。
2. **模型选择**：`--tuning` 模式要求模型 `tuning.supported == true`，且 `build.capabilities.tuning.base_quant_types` 与模型 `quant`、`build.capabilities.model_architectures` 与模型 `model_arch` 兼容。按 `train_min_vram_bytes` / `train_recommended_vram_bytes` 与设备可用显存、主机内存估算比较：
   - 显存/内存满足推荐值：可本地全流程调推；
   - 仅满足最小值或需要 `host_offload_required=true`：标记为受限调推（训练更慢，建议只在空闲窗口或降低目标层/序列长度）；
   - 都不满足：标记为仅推理，不把该模型放入本地训练候选。
3. **不虚报**：默认推荐仍以推理适配等级和质量分为主；调推候选额外展示“调推：全量/受限/不支持”和原因。24 GB 卡上的 Qwen3.8-Flash-Next 等大模型必须按 wukong 资源评估显示主机卸载限制，不能显示为全显存可训练。

### 运行时协作流程（已确认，实现待开发）

1. **内建执行**：按女娲目录拉取 `wukong` 构建与模型后，由同一可执行文件内建引擎执行推理与调推；二进制版本/模型/adapter 信息写入审计与回放记录。若当前二进制与硬件不匹配，先下载匹配的构建变体再执行。
2. **能力核对**：运行 `wukong caps --json`，核对实际二进制的模型架构、量化、后端与调推能力是否与女娲目录一致，不一致时拒绝启用本地调推。
3. **反馈采集与 Golden Set**：调用方执行任务后，把外部验证器的 `verify`/`compile`/`run`/测试结果按共享事件合同（见 `docs/tuning-design.md` §2.3）写入 `$WUKONG_HOME/tuning/events/`，`trace_id` 与推理请求关联。**Golden Set 由调用方提供并维护**（默认位于 `$WUKONG_HOME/tuning/golden/`，也可由命令行传入路径），`wukong eval` 只读消费并执行评测；本仓库仅保留通用内核/数值测试与最小冒烟回归。
4. **共享状态与隐私默认值**：`WUKONG_HOME` 可由环境变量覆盖；Linux 默认 `${XDG_STATE_HOME:-$HOME/.local/state}/wukong`，macOS `$HOME/Library/Application Support/wukong`，Windows `%LOCALAPPDATA%\wukong`。默认目录 0700、文件 0600；`events/` 由调用方写、`adapters/active.json` 由 `wukong adapter` 原子更新、`golden/` 由调用方提供；`datasets/`、`runs/`、`adapters/<id>/` 由 `wukong tune/eval` 写。默认采集模式 `verified`（仅验证通过轨迹保留完整训练文本，其余只留哈希/元数据）；事件保留 30 天或 2 GiB，其余清理规则详见 `docs/tuning-design.md` §2.3。
5. **触发与训练**：调度逻辑主导触发。空闲/样本量满足条件时调用 `wukong tune`（也可在开发/CI/离线验证中直接运行）读取数据集，输出候选 adapter 与训练清单；`tune` 与推理单模式串行，训练前释放推理占用的 KV 与临时显存，失败不改变活动版本。`qwen4exp` 采用 SelfForge 风格 Targeted MoE LoRA（冻结全部路由专家与 Router、只训共享主干模块），先 SFT、后 DPO 两阶段（DPO 排在独立里程碑）。
6. **评测与门禁**：调用 `wukong eval` 对候选与活动 adapter 在 Golden Set 上对比，门禁检查目标任务提升、通用回归、格式/重复/空输出等；不通过则丢弃候选并保留旧版本。
7. **切换与回滚**：门禁判定通过后通过原子替换 `$WUKONG_HOME/tuning/adapters/active.json` 切换活动 adapter，新请求使用新版本；`wukong` 校验候选清单并按指针加载，保留版本清单，可在异常时立即切回旧版本。基座 GGUF 始终只读。

共享对象（事件 schema、数据集 manifest、adapter manifest、能力清单）带版本号，权威字段定义在 `docs/tuning-design.md`；实现解析、校验和编排时以其为准。adapter 采用 GGUF adapter 约定（`general.type=adapter`、`adapter.type=lora`、`adapter.lora.alpha`、`<tensor>.lora_a/.lora_b` 及 wukong 扩展元数据）。

## 显存、内存和硬盘估算

对每个模型变体计算运行内存：

```text
W        = 模型文件大小（权重）
W_mem    = ceil(W × 1.03)                     // 运行时对齐与元数据开销
KV       = kv_bytes_per_token × context × 并发数
Compute  = max(256 MiB, 0.08 × W_mem)
Fixed    = 128 MiB
M_total  = W_mem + KV + Compute + Fixed
```

默认上下文取 `min(模型最大上下文, 用户或智能体默认值)`，上下文变化后重新计算 `KV` 和适配等级。对 `Muse-Glimmer` 这类按显存自动选上下文的直启引擎，默认值改为由本机显存、模型权重、每 token KV 字节、并发槽位（`WUKONG_SLOTS`，默认 1）以及同目录 DFlash/mmproj 预留共同计算，并在模型最大上下文内向下对齐到 32K；显式 `--ctx-size` 始终优先。`WUKONG_SLOTS` 大于 1 时，`serve` 为每个槽启动一个 worker 线程，stage 流水线按槽隔离 KV、采样器、前缀缓存与完成队列，多个请求可并行生成；草稿（DFlash）路径仅支持单槽。

调推模式额外估算（使用模型 `tuning` 字段；具体算法由 wukong 基准校准）：

```text
W_base_mem = 基座在显存/主机侧的驻留量（含需主机卸载的专家可扩展字段）
Train_mem  = max(train_min_vram_bytes, W_base_mem 对应的训练占用)
适配条件   = 设备可用显存 V ≥ Train_mem 或（host_offload_required 且 V + R 满足训练预算）
```

模型条目中的训练显存值按固定基准配置测量（默认 rank=8、序列长度、梯度检查点、分块交叉熵配置记录在 `tuning.notes` 或 wukong 基准文档中）；`wukong` 只做预算过滤和展示，不在本地重新推算未经校准的数字。

可用预算：

- **独立显卡**：`V = vram_total - display_reserve`，`display_reserve = max(512 MiB, 8% × vram_total)`。
- **系统内存**：`R = min(mem_available, mem_total) - os_reserve`，`os_reserve = max(1 GiB, 15% × mem_total)`。
- **统一内存**：`U = mem_total - os_reserve`，GPU 上限再受 `recommended_working_set_bytes` 等限制；GPU 与 CPU 共用 `U`，不相加。

适配等级：

| 等级 | 条件 |
| --- | --- |
| 全 GPU | `M_total ≤ V` |
| 部分卸载 | 构建支持部分卸载，GPU 至少承载 `25% × W_mem`，且 `M_total ≤ V + R` |
| 仅 CPU | `M_total ≤ R` |
| 不适合 | 超过所有预算 |

硬盘检查：目标目录剩余空间需大于 `W + max(512 MiB, 5% × W)`；已有未完成下载时扣除已下载部分。用户直接选择本机模型时原地使用，跳过下载空间要求，只要求路径可读。

## 推荐排序

排序依据：

- **适配等级**：全 GPU 优先于部分卸载，优先于仅 CPU。
- **调推适配**（仅调推模式）：全流程调推优先于受限调推；不支持的模型不进入调推推荐。
- **质量分**：按任务类型取 `agentic`、`coding` 或 `general`，缺失时取已有分数的平均值。
- **工具调用能力**：智能体场景默认要求 `tool_calling`。
- **占用**：同等级、同质量时优先体积更小、速度更高的模型。

默认推荐在同等级候选中取质量最高者，同时输出 2–3 个备选：更轻更快、质量更高但资源需求更大、或仅 CPU 可用。每个候选显示文件大小、量化、适配等级、预计显存/内存占用、硬盘需求和推荐理由。

## 本机已有模型

用户已下载模型时：

- 扫描模型目录和用户指定的模型路径。
- 按文件名匹配 `wukong` 支持清单中的模型条目，复用目录里的元数据、质量分和兼容性检查。
- 选中本机模型后跳过站点测速和下载，直接进入资源估算和适配检查。
- 本机文件不在支持清单中时给出提示，不进入默认推荐。

## 国产 GPU 扩展

核心选型逻辑只认识通用 GPU 描述和后端标识。国产 GPU 通过探测插件扩展：

```text
ProbeProvider → 返回 GenericGpu（厂商 ID、型号、显存、驱动、运行时版本、能力）
目录条目     → 声明支持的厂商、后端名、最低驱动和运行时
```

华为昇腾、海光 DCU、寒武纪、摩尔线程、壁仞、天数智芯、沐曦等只需提供探测实现，并在女娲目录中发布对应 `wukong` 构建。核心不需要硬编码厂商分支。

## 目录格式

女娲目录使用 JSON，`schema` 固定为 1：

```json
{
  "schema": 1,
  "engine": {
    "version": "0.1.0",
    "builds": [
      {
        "id": "wukong-0.1.0-linux-x86_64-cuda12.4",
        "version": "0.1.0",
        "os": "linux",
        "arch": "x86_64",
        "backend": "cuda",
        "gpu_vendors": ["nvidia"],
        "min_driver": "550.0",
        "min_runtime": "12.4",
        "min_compute_capability": "8.0",
        "cpu_features": [],
        "capabilities": {
          "quant_types": ["Q4_K_M", "Q5_K_M", "Q8_0"],
          "model_architectures": ["qwen3", "llama"],
          "max_context": 131072,
          "partial_offload": true,
          "tensor_split": false,
          "tool_calling": true,
          "tuning": {
            "supported": true,
            "methods": ["lora"],
            "adapter_formats": ["gguf"],
            "adapter_dtypes": ["f16", "bf16"],
            "base_quant_types": ["Q4_K_M", "Q5_K_M", "Q8_0"],
            "host_offload": true,
            "gradient_checkpointing": true,
            "chunked_cross_entropy": true,
            "gradient_accumulation": true,
            "lora_dropout": true,
            "max_seq_len": 4096
          }
        },
        "size_bytes": 104857600,
        "sha256": "...",
        "url": "https://nuwa.ruyiai.dev/builds/..."
      }
    ]
  },
  "models": [
    {
      "id": "qwen3-8b-q4_k_m",
      "display_name": "Qwen3 8B Q4_K_M",
      "file": "qwen3-8b-q4_k_m.gguf",
      "size_bytes": 5500000000,
      "sha256": "...",
      "quant": "Q4_K_M",
      "format": "gguf",
      "model_arch": "qwen3",
      "context_max": 32768,
      "kv_bytes_per_token": 131072,
      "tool_calling": true,
      "multimodal": false,
      "quality": { "agentic": 70, "coding": 72, "general": 75 },
      "min_wukong_version": "0.1.0",
      "tuning": {
        "supported": true,
        "methods": ["lora"],
        "adapter_format": "gguf",
        "default_rank": 8,
        "max_rank": 16,
        "default_alpha": 16,
        "default_dropout": 0.0,
        "targets": ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"],
        "train_min_vram_bytes": 6291456000,
        "train_recommended_vram_bytes": 8589934592,
        "host_offload_required": false,
        "notes": "示例数值；发布时由 wukong 实测基准填入"
      },
      "paths": {
        "hf": "models/qwen3/8b/qwen3-8b-q4_k_m.gguf",
        "hf-mirror": "models/qwen3/8b/qwen3-8b-q4_k_m.gguf",
        "ms": "models/qwen3/8b/qwen3-8b-q4_k_m.gguf"
      }
    }
  ],
  "sites": [
    { "id": "hf", "base_url": "https://huggingface.co" },
    { "id": "hf-mirror", "base_url": "https://hf-mirror.com" },
    { "id": "ms", "base_url": "https://modelscope.cn" }
  ],
  "probe": {
    "path": "models/probe/1m.bin",
    "range_bytes": 1048576
  }
}
```

## 命令行接口

构建后 `zig-out/bin/wukong` 提供以下命令：

```sh
wukong detect [--json]
wukong plan --catalog FILE [--json] [--context N] [--concurrency N]
            [--profile agentic|coding|general] [--site ID]
            [--model ID|FILE] [--local-model PATH]... [--disk-free BYTES]
            [--storage PATH] [--no-tools]
```

`detect` 输出本机硬件指纹。`plan` 读取女娲目录文件，选择匹配本机的 `wukong` 构建，估算模型显存/内存/磁盘占用并给出推荐。指定 `--site` 时按该站点的固定路径生成下载 URL；`--local-model` 支持模型文件或目录，命中后直接使用本机路径并跳过磁盘空间检查。`--site` 目前作为手动选择结果传入，HTTP 测速完成后由探测流程自动填充。

调推选型的命令行扩展（已确认设计，待实现）：`wukong plan --tuning` 在构建/模型筛选与推荐中启用调推能力与训练显存条件，并在输出中标明“全流程调推 / 受限调推 / 仅推理”及原因。当前实现尚未解析 `capabilities.tuning` 与模型 `tuning` 字段；在这些字段缺失时保持现有推理选型行为。

## 当前实现状态

当前已实现：

- 本机硬件探测（Linux 完整实现；macOS 与 Windows 已实现探测逻辑并完成交叉编译验证，待在对应平台运行验证；覆盖 x86_64/arm64/riscv64 和 NVIDIA/AMD/Intel/Apple 显卡字段）。
- 女娲目录解析与校验。
- `wukong` 构建匹配与优先级排序。
- 模型资源估算、适配等级、硬盘检查与推荐排序。
- 站点测速结果评分与选择函数。
- 固定路径解析与模型下载 URL 生成。
- 本机模型文件与目录匹配。
- `wukong detect` 与 `wukong plan` 命令行、JSON 与人类可读输出。
- `src/detect` 单元测试和 `tests/wukong.sh` 验收测试。

后续阶段：

- 调推能力字段：`capabilities.tuning` 与模型 `tuning` 的解析、校验、选型、`--tuning` 输出与测试。
- `wukong caps --json` 实机核对；调推任务编排、共享事件/Adapter 清单读取、门禁与原子切换集成。
- 女娲目录 HTTP 获取与校验签名。
- 三站点 HTTP 测速探测与缓存。
- 断点续传下载、校验和验证与原子落盘。
- Windows/macOS 实机运行验证、DXGI/IOKit 等原生 GPU 探测补充与国产 GPU 探测插件。
