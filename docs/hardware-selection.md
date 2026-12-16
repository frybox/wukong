# 悟空硬件探测与 houtou 选型

本文定义悟空根据本机软硬件配置选择 `houtou` 推理引擎、推荐模型以及从固定站点路径下载的设计。选型逻辑由数据驱动：女娲目录提供 `houtou` 构建与支持模型，本机探测结果提供资源约束，站点测速结果决定下载来源。

## 总体流程

1. 探测本机硬件，生成 `HardwareFingerprint`。
2. 从女娲（`nuwa.ruyiai.dev`）获取 `houtou` 版本目录，选出匹配本机的构建。
3. 对 `hf`、`hf-mirror`、`ms` 三个站点测速，选出最合适的站点。
4. 从所选 `houtou` 构建对应的明确支持模型清单中筛选模型；该清单由 `houtou` 项目声明，随女娲目录提供。
5. 按本机显存、内存和硬盘空间估算每个模型的占用与适配等级，默认推荐最适合本机的一款。
6. 用户确认模型，或选择本机已经下载的模型。
7. 根据所选站点，使用模型中记录的固定路径，直接从该站点下载。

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

## 女娲上的 houtou 构建目录

构建变体命名：

```text
houtou-<version>-<os>-<arch>-<backend>[-<flavor>]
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
  tensor_split, tool_calling
}
size_bytes, sha256, url, mirrors
```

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

硬性条件包括操作系统、架构、系统版本、驱动和运行时版本、计算能力或 gfx 架构、CPU 特性和 ABI。满足硬性条件后，比较主 GPU 后端优先级、能力匹配程度和 `houtou` 版本。

多 GPU 机器先为每个 GPU 与构建的配对打分，选出最佳主 GPU。构建声明支持 `tensor_split` 时，可以进一步评估多卡合并显存。没有可用 GPU 构建时回退到匹配的 CPU 构建，并明确提示。

## 三个站点测速与固定路径

拿到 `houtou` 构建后：

1. 对 `hf`、`hf-mirror`、`ms` 分别请求探测路径的小文件或文件前几 MiB（Range 请求），记录首字节延迟和吞吐，每站测两轮并设置超时。
2. 综合分按首字节延迟占 30%、吞吐占 70% 计算，失败站点直接排除。
3. 选分最高的站点，缓存结果（默认 24 小时），支持用户手动覆盖。
4. 读取所选 `houtou` 构建明确声明的支持模型清单。清单来自 `houtou` 能力数据，不依赖站点返回的模型目录。
5. 模型条目包含三个站点的固定路径，选中站点后直接解析为下载 URL。

模型条目字段：

```text
id, display_name, file, size_bytes, sha256,
quant, format, model_arch, context_max,
kv_bytes_per_token, tool_calling, multimodal,
quality: { agentic, coding, general },
min_houtou_version,
paths: { hf, hf-mirror, ms }
```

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

默认上下文取 `min(模型最大上下文, 用户或智能体默认值)`，上下文变化后重新计算 `KV` 和适配等级。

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
- **质量分**：按任务类型取 `agentic`、`coding` 或 `general`，缺失时取已有分数的平均值。
- **工具调用能力**：智能体场景默认要求 `tool_calling`。
- **占用**：同等级、同质量时优先体积更小、速度更高的模型。

默认推荐在同等级候选中取质量最高者，同时输出 2–3 个备选：更轻更快、质量更高但资源需求更大、或仅 CPU 可用。每个候选显示文件大小、量化、适配等级、预计显存/内存占用、硬盘需求和推荐理由。

## 本机已有模型

用户已下载模型时：

- 扫描模型目录和用户指定的模型路径。
- 按文件名匹配 `houtou` 支持清单中的模型条目，复用目录里的元数据、质量分和兼容性检查。
- 选中本机模型后跳过站点测速和下载，直接进入资源估算和适配检查。
- 本机文件不在支持清单中时给出提示，不进入默认推荐。

## 国产 GPU 扩展

核心选型逻辑只认识通用 GPU 描述和后端标识。国产 GPU 通过探测插件扩展：

```text
ProbeProvider → 返回 GenericGpu（厂商 ID、型号、显存、驱动、运行时版本、能力）
目录条目     → 声明支持的厂商、后端名、最低驱动和运行时
```

华为昇腾、海光 DCU、寒武纪、摩尔线程、壁仞、天数智芯、沐曦等只需提供探测实现，并在女娲目录中发布对应 `houtou` 构建。核心不需要硬编码厂商分支。

## 目录格式

女娲目录使用 JSON，`schema` 固定为 1：

```json
{
  "schema": 1,
  "engine": {
    "version": "0.1.0",
    "builds": [
      {
        "id": "houtou-0.1.0-linux-x86_64-cuda12.4",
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
          "tool_calling": true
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
      "min_houtou_version": "0.1.0",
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

`detect` 输出本机硬件指纹。`plan` 读取女娲目录文件，选择匹配本机的 `houtou` 构建，估算模型显存/内存/磁盘占用并给出推荐。指定 `--site` 时按该站点的固定路径生成下载 URL；`--local-model` 支持模型文件或目录，命中后直接使用本机路径并跳过磁盘空间检查。`--site` 目前作为手动选择结果传入，HTTP 测速完成后由探测流程自动填充。

## 当前实现状态

当前已实现：

- 本机硬件探测（Linux 完整实现；macOS 与 Windows 已实现探测逻辑并完成交叉编译验证，待在对应平台运行验证；覆盖 x86_64/arm64/riscv64 和 NVIDIA/AMD/Intel/Apple 显卡字段）。
- 女娲目录解析与校验。
- `houtou` 构建匹配与优先级排序。
- 模型资源估算、适配等级、硬盘检查与推荐排序。
- 站点测速结果评分与选择函数。
- 固定路径解析与模型下载 URL 生成。
- 本机模型文件与目录匹配。
- `wukong detect` 与 `wukong plan` 命令行、JSON 与人类可读输出。
- `src/wukong` 单元测试和 `tests/wukong.sh` 验收测试。

后续阶段：

- 女娲目录 HTTP 获取与校验签名。
- 三站点 HTTP 测速探测与缓存。
- 断点续传下载、校验和验证与原子落盘。
- Windows/macOS 实机运行验证、DXGI/IOKit 等原生 GPU 探测补充与国产 GPU 探测插件。
