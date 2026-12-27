# 对话 API 设计与工作计划

目标是让同一份对话历史经 OpenAI Chat Completions、Responses 或 Anthropic Messages 输入后，得到相同的模型输入。Qwen3.5 和 Inkling 2 Mini（`inkling2_loop`）均有原生文本生成引擎。

## 设计

- **协议适配**。三个入口分别负责验证请求、响应对象和 SSE 事件。内部保存有序的消息与内容块，涵盖文本、图片引用、工具调用和工具结果。调用保存稳定的调用 ID、工具名和解析后的参数对象，结果引用调用 ID。Responses 的 item ID 单独保存。工具定义、工具选择和生成参数属于请求。首版工具由客户端执行并回传结果。
- **模型输入**。按 GGUF 的 `tokenizer.chat_template` 和分词配置选择模板能力。把内部消息投影到模板要求的字段，保留图文、工具及结果顺序。OpenAI 的函数字符串参数在边界解析一次。运行期使用 Zig 编写的聊天模板 Jinja 子集，以 Python/Jinja2 作为开发时的字节参照。用户原文和可信控制标记需要区分，模板渲染字节与最终输入 token 分开验证。
- **模型输出**。沿用已有生成循环的 EOS ID 判定和逐 token 回调，按模型配置结束标记。输出解析器增量产生正文、工具调用开始、参数片段、调用结束和终止原因。保留跨 token 的 UTF-8、控制标记和 JSON 片段，完整调用再校验。流式和非流式共享同一套事件；三个适配器各自编码结束原因。工具调用结束和整个助手回合结束分别判定。
- **图片**。保留有序的图片引用和模板占位位置。视觉处理器解码图像，运行对应 mmproj，按模型约定把视觉 embedding 插入 prefill，并计入实际上下文长度。尚未接入视觉处理器的模型对图片请求返回明确的能力错误。
- **会话**。首版逐请求串行生成，每次重置状态。若实现 `previous_response_id`，先保存结构化历史并按 Responses 语义恢复；KV 前缀复用是独立优化。工具声明改变 prompt 内容，计算图复用依据仍是执行路径、缓冲和形状。

## 里程碑及验收

1. **模板参照（本次）**。CLI 导出原始模板。开发脚本使用 Jinja2 渲染实际 Qwen3.5 和 Inkling 模板，保存工具调用往返、两张图交错文本的四份 `.prompt` 字节基准。
2. **模型输入（进行中）**。原生模板编译与渲染已接入 CLI。渲染片段已接入分词；后续接入协议适配与参数验证。以两种模型的基准检验字节，对照参考 tokenizer 检验 ID。补普通多轮、并行调用、引号换行和非法参数用例。
3. **工具闭环**。先接 `/v1/chat/completions` 与 Qwen3.5。客户端声明工具，接收结构化调用，回传结果，再收到最终文本。对同一段录制输出逐字节切分，检查 SSE 重组结果等于非流式结果，同时覆盖截断、取消和多个调用。
4. **其余协议**。接 `/v1/messages` 的 `tool_use` / `tool_result` 和 `/v1/responses` 的 `function_call` / `function_call_output`。用各自的客户端验证调用 ID、顺序、终止原因和 SSE 生命周期。逐项公布支持的选项，对尚未支持的有语义字段返回错误。
5. **视觉推理**。用匹配语言模型的投影器验证单图、双图换序和上下文上限。逐位置比较视觉 embedding 与参考实现，随后从三种 API 走完整图文请求。

## 复现第一步

构建 CPU CLI 后，下面的命令比较工具往返的实际渲染字节。开发脚本使用 Python 3 和 Jinja2，本次验证版本为 3.1.6。

```bash
set -o pipefail
python3 scripts/render_chat_ref.py \
  /mnt/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-IQ3_XXS.gguf \
  testdata/chat/tool-roundtrip.json | cmp - testdata/chat/inkling-tool-roundtrip.prompt
```

替换为 `image-order.json` 可检查图片占位顺序。Qwen3.5 使用 `qwen35-*.prompt`。模型元数据中的模板本身可用 `zig-out/bin/wukong <file.gguf> --chat-template` 查看。

## 原生模板渲染

```bash
zig-out/bin/wukong /mnt/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-IQ3_XXS.gguf \
  --render-chat testdata/chat/tool-roundtrip.json
```

JSON 文件提供模板上下文，包括 `messages`、`tools` 和模型相关选项。CLI 将 prompt 原样写入标准输出。`chat_template.Template.compile` 的结果可复用，`render` 的变量和输出由请求单独持有。宏和捕获块返回带来源标记的字符串片段，供 `Tokenizer.encodeParts` 识别控制词。CLI 当前输出这些片段的拼接字节。

`make test` 读取 `testdata/chat/*.jinja` 中从真实 GGUF 导出的模板快照，核对多轮历史、工具往返、并行工具、双图交错和控制词边界的十份输出。Qwen3.5 的 `run` 从 GGUF 模板渲染单轮请求，随后将片段直接编码进入 prefill。模板语言覆盖范围以当前两份模型和测试为准。

## 核对最终 token ID

`wukong <model.gguf> --chat-ids testdata/chat/tool-roundtrip.json` 输出完整 ID 的 JSON 数组。普通 BPE 可以跨越模板片段与用户片段的边界；只有完全由模板产生的控制标记会获得专用 ID。图片占位 ID 属于文本模板阶段，视觉特征扩展发生在后续多模态 prefill。

本机可用以下命令运行独立对拍。脚本使用 `gguf`、Hugging Face `tokenizers` 和 `tiktoken`，普通文本和控制词分别编码，保留样例中用户原文的控制词字面值。

```bash
export PYTHONPATH=/mnt/llm-dev/llama.cpp/gguf-py
python3 tests/check_chat_ids.py /mnt/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q8_0.gguf \
  --hf-tokenizer /mnt/Qwen3.5-0.8B/tokenizer.json
python3 tests/check_chat_ids.py /mnt/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-IQ3_XXS.gguf
```

## 结构化工具调用输出

```bash
zig-out/bin/wukong chat /mnt/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q8_0.gguf \
  testdata/chat/weather-request.json -n 96 --backend cpu
```

`chat` 根据 GGUF 的架构选择生成引擎及输出解析器，逐 token 解析，再向标准输出写一份 JSON。`message` 中包含 `content`、`reasoning_content`、`tool_calls`。每次完整调用有独立的 `id`、`function.name` 和对象形式的 `function.arguments`。客户端可以把 `message` 整体追加到 `messages`，再追加 `{"role":"tool","tool_call_id":"实际返回的 ID","content":"工具结果"}`，交给同一命令生成下一轮。客户端负责执行工具。

解析器仅在单独的控制 token 上切换正文、思考和调用通道。Qwen 工具参数按声明的单一 JSON 类型解释，字符串保留原始内容；无单一类型时尝试 JSON，可回退到字符串。Inkling 直接读取调用载荷里的 JSON 对象并核对工具名。到达长度上限返回 `finish_reason=length`，只发布已闭合的调用；正常结束返回 `tool_calls` 或 `stop`。显式闭合但格式有误的调用报错。当前 CLI 聚合输出一轮消息；协议层的 SSE 事件和完整 JSON Schema 校验属于后续工作。

## Inkling 2 Mini 文本推理

```bash
model=/mnt/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-IQ3_XXS.gguf
zig-out/bin/wukong run "$model" '2+2 等于几？' -n 128
zig-out/bin/wukong serve "$model" --model ink --port 8080
zig-out/bin/wukong run "$model" '2+2 等于几？' --backend cpu --no-spec --threads 12 -n 128
```

引擎按 GGUF 声明复用循环层权重，每次层访问独立维护 KV 和短卷积历史。默认上下文上限为 16384 token（`--ctx-size` 可调），包含输入和输出。CUDA 后端在设备上执行矩阵投影、目标模型相对注意力，以及选中专家的上投影、SiTU、下投影和加权求和。KV 常驻显存，主机保留环形槽的备份以支持回滚。路由、短卷积和采样在 CPU 上执行。`chat` 的模板上下文和 Chat Completions 请求可以传 `reasoning_effort`，省略时采用模型模板默认值。当前多模态支持范围仍限于 Qwen3.5。

`run`、`chat`、`serve` 在 CUDA 构建中默认使用 CUDA，CPU 构建使用 CPU。Inkling 默认从目标模型目录加载 `dspark-Inkling-2-Mini-Q8_0.gguf`，也可用 `--dspark FILE` 指定路径。带 nextn 头的 `qwen35` 架构以及 CUDA 上的 `qwen4exp` 默认启用 MTP。跨请求前缀复用默认开启，并通过固定的 N 个缓存 slot 与 `previous_response_id`、Responses 协议会话缓存相互独立。`--backend cpu` 或 `WUKONG_BACKEND=cpu` 可单独切换到 CPU，`--no-spec` 或 `WUKONG_SPEC=0` 可单独关闭推测解码。`--draft-max N` 可限制每轮草稿数，CUDA 默认 1，CPU 默认 2，上限取决于草稿模型的块宽。草稿模型读取目标模型的四路隐藏状态，使用自身的三层注意力和 Markov 头提出候选。目标模型批量验证，从左往右按用户的采样配置取 token，遇到首个分歧就采用目标 token 并截断状态。流式接口只发布已确认的 token。`run` 结束时的 `Spec` 行给出轮数、提出数和接受数。

## Qwen3.5 跨请求前缀复用

Qwen3.5 纯文本推理默认启用跨请求前缀复用。引擎固定保留 N 个缓存 slot（默认 4），每个 slot 独立保存一份完整终态（全注意力层 KV、GDN 卷积/递归状态及对应的 token 序列），因此多个智能体或会话交替推进时可以各自命中自己的缓存。

- 复用开关：默认开启；`WUKONG_PREFIX_SLOTS=N` 设置 slot 数（默认 4，0 表示关闭，上限 64）；`WUKONG_NO_PREFIX_CACHE=1` 关闭复用。设置 `WUKONG_PREFIX_STAT=1` 后，CLI 标准错误与服务日志每次生成打印 `PREFIX hit=… saved=… prompt=…`。
- 命中规则：在已保存的 slot 中选与当前 prompt 共享最长严格前缀的 slot（旧序列必须严格短于新 prompt，至少重算最后一个 token 才有 logits；平手时取最近使用的 slot），跳过公共前缀的前向，只计算新增后缀，位置、RoPE、KV 与 GDN 状态从该 slot 的终态继续。命中后旧终态直接作为新请求的前缀基线，超出公共前缀的旧 token 不再参与计算，随后由本次前向覆盖对应位置。
- 槽位不足时按 LRU 淘汰最久未使用的 slot；未命中的请求优先使用空槽，否则淘汰 LRU slot。
- KV 动态增长：每个 slot 的全注意力 KV 初始只分配 128 行（不超过上下文上限），prefill 与解码追加 token 需要更多行时按 2 倍扩容并搬运已有行，直到上下文上限；不再按上下文上限为每个 slot 预分配。GDN 状态每层固定一份（含推测解码所需的快照块）。
- 清空条件：带输入行的请求（图片等多模态输入）不复用也不写入 slot，并清空当前绑定 slot 的有效标记；请求出错或 prompt 超过上下文上限时使当前 slot 失效；推测解码（MTP/tap）不参与前缀复用并使当前 slot 失效，其他 slot 保留。其他 slot 的有效缓存不受影响。
- 显存与内存：每 slot 的 KV 占用随实际使用长度增长。满 128k 上下文的 27B 纯文本模型，单 slot 全注意力层 KV 约 32 MiB、GDN 状态约 32 MiB，默认 4 个 slot 合计约 256 MiB，远低于按 256 token 逐份保存 GDN 状态（512 份 × 约 32 MiB ≈ 16 GiB）的方案。
- 对拍测试：`python3 tests/check_prefix_cache.py`（CPU）或 `python3 tests/check_prefix_cache.py --backend cuda --base-port 19090`（CUDA），分别启动关闭与开启前缀复用的服务，比较生成结果，覆盖冷启动、重复、扩展、分叉、多轮、随机采样、停止/截断/流式、多模态请求，以及多 slot 场景（多会话交替命中、最长前缀优先、LRU 淘汰）。

## OpenAI Chat Completions

```bash
zig-out/bin/wukong serve /mnt/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q8_0.gguf \
  --model qwen --host 127.0.0.1 --port 8080 --backend cpu --threads 4
```

服务支持 `POST /v1/chat/completions`，模型、tokenizer 和模板常驻内存。HTTP 连接由独立线程并发接收，生成任务进入队列后由单个推理 worker 串行执行；`/health`、`/metrics` 和 `/v1/models` 不经过推理队列，生成期间仍可立即响应。`/health` 返回 `status`、当前模型、队列深度、活跃连接、推理是否占用、请求计数、生成 token 数和前缀命中 token 数；`/metrics` 以 Prometheus 文本格式暴露同组指标。默认监听 `127.0.0.1:8080`，模型名默认是 GGUF 文件名。`GET /v1/models` 返回 OpenAI 格式的模型列表，仅包含启动时指定的当前模型，并附带当前有效上下文窗口（输入加输出，随显存自适应或 `--ctx-size` 确定）：`context_window`、`contextWindow`、`context_length` 和 `max_model_len` 四个字段值相同，便于不同 OpenAI 兼容客户端读取。三个协议入口均支持 Qwen3.5 和 Inkling 2 Mini 文本推理，且不校验请求中的 `model` 名称：服务只运行一个模型，任意模型名字符串都会路由到当前模型。配置 OpenAI 客户端时使用 `base_url="http://127.0.0.1:8080/v1"`，模型名可填任意字符串。服务当前无需认证。

流式响应在等待排队、预填充或工具参数闭合的静默期每 10 秒发送一次 SSE 注释心跳（`:`），避免代理或客户端空闲超时；`WUKONG_SSE_PING_INTERVAL` 可调整秒数（`0` 关闭）。客户端断开或写回失败会取消当前任务；各引擎在解码阶段逐 token 检查取消，Muse-Glimmer、Qwen3.5、Qwen4exp、DeepSeek41、Inkling2 的预填充也在 chunk 或 token 边界检查取消。单连接读写超时默认 60 秒（`WUKONG_CONNECTION_TIMEOUT`，`0` 关闭），同时连接上限默认 128（`WUKONG_MAX_CONNECTIONS`）。HTTP/1.1 支持连接复用，客户端发送 `Connection: close` 时在响应后关闭。Chat Completions 与 Responses 的 usage 通过 `prompt_tokens_details.cached_tokens` / `input_tokens_details.cached_tokens` 返回前缀命中 token 数。Muse-Glimmer 纯文本请求默认复用跨请求 KV 前缀，`WUKONG_NO_PREFIX_CACHE=1` 可关闭；DFlash 草稿路径会保存已提交前缀，后续请求命中前缀时切换到普通缓存解码路径。Qwen3.5/Qwen3.8 在 CUDA 上超过 8192 上下文时自动切换到长上下文 flash 注意力路径，支持 `head_dim=128/256` 和 f16/q8_0/q4_0 KV（Turing 构建与 f32 KV 仍需保持 8192 以内）。所有引擎在未指定 `--ctx-size` 时都按可用资源自动估算上下文：Muse-Glimmer、Qwen3.5/Qwen3.8、Qwen4exp、Inkling2 和 Qwen3 在 CUDA 上根据剩余显存扣除权重、scratch 与池化状态预留后计算；DeepSeek41 的上下文状态与 CPU 后端则按可用主机内存计算。

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen","messages":[{"role":"user","content":"2+2 等于几？"}],"temperature":0,"max_completion_tokens":32}'
```

- 支持 `system`、`user`、`assistant`、`tool`，文本内容可用字符串或有序 `text` 块。工具调用历史和响应使用 OpenAI 的 JSON 字符串 `function.arguments`。服务按 `tool_call_id` 匹配工具结果。
- 支持 `temperature`、`top_p`、`seed`、`max_completion_tokens`（兼容 `max_tokens`）、最多四个 `stop` 字符串以及单个 choice。`tool_choice` 接受 `auto` 和 `none`。强制调用和其他尚未实现的顶层参数会返回请求错误。
- `stream=true` 返回 SSE。正文随生成发送，工具调用闭合并通过解析后发送带 `index` 的结构化 delta。最后一条 choice 携带 `finish_reason`；开启 `stream_options.include_usage` 后，还会收到 `choices: []` 的用量块，然后是 `[DONE]`。
- 思考内容通过 `reasoning_content` 返回：流式响应使用 `delta.reasoning_content` 增量发送，非流式响应的 `message.reasoning_content` 给出完整文本。助手历史里的 `reasoning_content` 会随消息传给对话模板。思考开关和强度由模型模板默认值或请求中的 `reasoning_effort` 决定。
- 服务的 HTTP 集成测试可用 `python3 tests/check_openai_chat.py --model qwen --port 8080` 运行，需加载上述模型。

## OpenAI Responses

`wukong serve` 在同一端口提供 `POST /v1/responses`。例如：

```bash
curl http://127.0.0.1:8080/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen","input":"2+2 等于几？","temperature":0,"max_output_tokens":32}'
```

- `input` 接受字符串或有序 item 数组。用户消息支持 `input_text` 和 `input_image` 混排。工具定义采用扁平的 `{"type":"function","name":"weather","parameters":{...}}`。模型生成的 `function_call` 带有独立的 item `id`、`call_id` 和 JSON 字符串 `arguments`。
- 客户端执行工具后，发送 `{"type":"function_call_output","call_id":"上轮调用的 call_id","output":"执行结果"}`。可同时给出 `previous_response_id`，也可在 `input` 中显式回传原始消息、上一轮 `output` 和工具结果。新一轮重新指定 `instructions` 和需要提供的工具。
- `store` 默认开启。服务进程缓存最近 **256 条写入的响应及其结构化历史**，支持 `GET /v1/responses/{id}` 和 `DELETE /v1/responses/{id}`。重启后清空；`store:false` 的响应可通过显式历史续轮。
- `stream:true` 返回带 `sequence_number` 的具名 SSE 事件。文本使用 `response.output_text.delta`，函数参数在调用闭合后通过 `response.function_call_arguments.delta` 交付。最终事件为 `response.completed` 或 `response.incomplete`，中途生成失败使用 `response.failed`。结束响应的 `output` 保留文本和调用的顺序。
- 当前支持 Qwen3.5 文本、函数工具、`tool_choice=auto|none`、`temperature`、`top_p`、`metadata` 和 `max_output_tokens`。达到生成上限时返回 `status:"incomplete"` 和原因 `max_output_tokens`。内置工具、严格 schema 和后台执行尚未实现，相关请求会收到错误。

真实模型回归命令为 `python3 tests/check_openai_responses.py --model qwen --port 8080`。

## Anthropic Messages

同一个 `wukong serve` 进程提供 `POST /v1/messages`，请求使用 `anthropic-version: 2023-06-01`。本地服务沿用现有的无认证配置。最小请求如下。

```bash
curl http://127.0.0.1:8080/v1/messages \
  -H 'Content-Type: application/json' \
  -H 'anthropic-version: 2023-06-01' \
  -d '{"model":"qwen","max_tokens":32,"messages":[{"role":"user","content":"2+2 等于几？"}]}'
```

- 每次请求携带完整历史和必填的 `max_tokens`。顶层 `system` 与消息正文接受文本，支持 `text` 块数组。支持 `temperature`、`top_k`、`top_p` 和最多四个 `stop_sequences`。
- 工具用 `name`、`description`、`input_schema` 声明。收到 `stop_reason:"tool_use"` 后，客户端保存助手的 `content` 块，执行对应工具，再提交一条 `user` 消息，将结果放入 `{"type":"tool_result","tool_use_id":"实际调用 ID","content":"执行结果"}`。并行调用使用各自的 ID；同一用户回合的工具结果排在补充正文之前。`is_error:true` 会在传给模型的结果中标记失败。
- `stream:true` 按 `message_start`、各内容块的 `content_block_start/delta/stop`、`message_delta`、`message_stop` 发送。正文使用 `text_delta`，完整解析的工具输入作为 `input_json_delta.partial_json` 交付。`stop_reason` 区分 `end_turn`、`tool_use`、`max_tokens` 和 `stop_sequence`；命中自定义停止串时，`stop_sequence` 返回实际匹配的值。
- 当前支持 Qwen3.5 文本和客户端自定义工具，`tool_choice` 支持 `auto` 和 `none`。内置工具、强制指定调用、扩展思考和助手预填暂未支持。历史中的助手正文须置于该回合工具调用之前。

实际模型回归命令为 `python3 tests/check_anthropic_messages.py --model qwen --port 8080`。

## Qwen3.5 图像输入

普通 CPU 和 CUDA 构建均包含原生 Qwen3.5 视觉编码器。Zig 使用项目的 GGUF 读取器加载投影器，通过 CPU 线程池执行视觉 Transformer。启用 `--mmproj` 时需要系统的 GdkPixbuf 2.0 图像解码库（`libgdk_pixbuf-2.0.so.0`），用于把内联 PNG、JPEG 解码为像素。

```sh
zig build --cache-dir /mnt/tmp/wukong-cache -Doptimize=ReleaseFast
zig-out/bin/wukong serve /mnt/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q8_0.gguf \
  --mmproj /mnt/Qwen3.5-0.8B-GGUF/mmproj-F16.gguf --model qwen --threads 4
python3 tests/check_multimodal.py --model qwen
```

| 接口 | 用户消息中的图片块 |
|---|---|
| Chat Completions | `{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}` |
| Responses | `{"type":"input_image","image_url":"data:image/png;base64,..."}` |
| Messages | `{"type":"image","source":{"type":"base64","media_type":"image/png","data":"..."}}` |

支持内联 PNG、JPEG 和多图。OpenAI 的 `detail` 可省略或设为 `auto`。请求体上限为 8 MiB，单图最多 1600 万像素，视觉处理器最多分配 1024 个视觉 token。模板边界、文本和展开的图像行共同占用模型上下文窗口（默认 16384 行或 `--ctx-size`），三个接口都按实际行数返回输入用量。Responses 保存原始图片块，可用 `previous_response_id` 续轮。

`--mmproj` 选用与语言模型配套的投影器。服务检查投影器类型和嵌入宽度。视觉编码在 CPU 执行，wukong 的语言后端按模板顺序预填充文本与视觉行；图像使用时间、高度、宽度三个交错的位置坐标。未配置投影器的服务对图片返回 HTTP 400。语音和视频输入暂未接入。

### DeepSeek-V4.1-Flash 与 Muse-Glimmer 1.5 简化模板

两者的官方 `chat_template.jinja` 使用了通用 Jinja 解释器尚未覆盖的大量特性，因此 `serve`、`chat` 和 `tui` 使用逐字节对齐官方输出的简化渲染器，并分别按模型格式回读工具调用：DeepSeek-V4.1 使用 `｜DSML｜` 调用格式，Muse-Glimmer 使用 ATEM `<atem:function_calls>` 格式。三种 HTTP 入口均支持工具定义、工具调用历史（OpenAI/Messages 的 JSON 字符串参数会在边界解析）与工具结果；简化模板还处理 DeepSeek 的工具结果重排、图片占位符以及模板上下文中的 `response_format`。

### Qwen4-35B-A3B 文本推理

Qwen4-35B-A3B 使用 GGUF 架构 `qwen4exp`。`run`、`chat` 和 `serve` 均接收第一片路径，其余分片按同目录的标准 GGUF 名称加载。例如：

```sh
model=/mnt/Qwen4-35B-A3B-GGUF/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf
zig-out/bin/wukong run "$model" '用一句话介绍杭州。' -n 64
zig-out/bin/wukong serve "$model" --model qwen4 --port 8080
```

CUDA 预填充每块默认最多 1024 个 token，短提示和最后一块按实际长度运行。`--batch-k N` 可将每块上限设为 1 至 32768，例如显存紧张时可用 `--batch-k 256`。该设置只控制提示词批宽。

在可见 CUDA 设备不少于 2 张时，qwen4exp 默认启用多卡流水线并行：按各卡空闲显存动态把连续层段分到每张卡，显存放不下的尾部层留在 CPU 上执行。设备选择通过 CUDA 标准的 `CUDA_VISIBLE_DEVICES` 指定；`--no-stage` 可关闭多卡流水线回到单卡路径。

CUDA 在设备上执行循环状态更新、稀疏注意力、专家路由、投影和贪心取样。温度大于零时，主机从目标行的 logits 采样。PLE 表通过主机 mmap 按需读取，每个 token 只上传命中的行。带 NextN 头的权重默认每轮提出一个草稿，主干批量验证两行。`--no-spec` 可切换到普通解码。CPU 路径支持普通文本生成。思考强度通过模型模板的 `reasoning_effort` 字段选择 `off`、`low`、`high` 或 `xhigh`。

Flash-Next 的专家权重留在主机时，可为 CUDA 直传设置锁页预算。下面的示例在 RTX 4090 D 上为 UD-IQ3_XXS 注册最多 48 GiB 的只读 GGUF 专家映射，并为显存专家缓存设定 12 GiB 预算。启动时会打印实际注册量，超出预算或未注册的层仍用原有暂存上传路径。

```sh
export WUKONG_QWEN4_PIN_EXPERTS_MIB=49152
export WUKONG_QWEN4_EXPERT_CACHE_MIB=12288
export WUKONG_QWEN4_PROMPT_CACHE=1
export WUKONG_QWEN4_SUFFIX_DRAFT=3
```

`WUKONG_QWEN4_PROMPT_CACHE=1` 根据末批提示词的路由更新已注册层的显存专家槽。对 CUDA 上没有 NextN 草稿头的模型，`WUKONG_QWEN4_SUFFIX_DRAFT=3` 在贪心解码中查找至少 3 个词元相同的历史后缀，再由主干批量验证其后续词元。使用 `--no-spec` 可关闭推测解码。

在 Linux CUDA 上，256 个 token 以内的提示可启用短批预填充。短批模式把专家权重装入连续主机区并请求透明大页，通过独立 CUDA 流上传冷专家，同时计算已经在显存和 CPU 上的专家。主机区需要能容纳全部专家权重，空间不足时会使用 GGUF 映射。

下面是在 24 GiB RTX 4090 D 上测试 128 token 的配置。显存预留和波次槽数按短提示设置。测试长提示时使用前面的 12 GiB 配置。

```sh
export WUKONG_QWEN4_SHORT_PREFILL=1
export WUKONG_QWEN4_PIN_EXPERTS_MIB=49152
export WUKONG_QWEN4_EXPERT_CACHE_MIB=19000
export WUKONG_QWEN4_EXPERT_RESERVE_MIB=384
export WUKONG_QWEN4_STAGE_SLOTS=64
```

### Qwen4exp CUDA 显存预算

Qwen4exp 按模型加载时的 CUDA 空闲显存和推理预留量选择专家放置。显存足够时整组路由专家驻留显卡。需要卸载时，冷专家留在主机，显卡上的热专家槽按稠密权重、上传暂存、**最大上下文会话预留**和推理预留之后的余量计算。加载阶段会按上下文上限（模型元数据或 `--ctx-size`）计算 KV/QSA/状态/临时区的最大会话显存并实际预留；若显存不足以容纳该上下文，会自动下调实际上下文上限并在启动日志打印。单卡未显式指定 `--ctx-size` 时，默认按剩余显存自动计算上下文上限；可用 `WUKONG_QWEN4_AUTO_CTX` 显式设置额外上限（未设置或 `0` 表示不设上限）。生成前释放预留供本轮图和会话使用，结束后立即重新占回，因此生成阶段不再临时申请上下文缓存，也不会因热专家槽占满或其它进程抢占而中途 OOM。预填充和生成时按权重的实际位置分流。

`run`、`chat`、`serve` 可用 `--max-vram` 进一步限制 Qwen4exp 的 CUDA 显存。模型权重、专家缓存、KV 和 CUDA 图暂存共享预算，CUDA 运行时另有预留。预算过小导致必需分配放不下时返回 `VramLimitExceeded`。

```sh
zig-out/bin/wukong run "$model" '请用一句话回答，2加2等于几？' -n 64 --max-vram 6GB
```

`6GB` 等于 6,000,000,000 字节，`6GiB` 等于 6,442,450,944 字节。启动日志会打印自动放置结果和每层热专家槽数。

### RTX 2060 Max-Q 等 6 GiB 图灵卡

Linux 上的图灵卡用 `sm_75` 构建。Makefile 接收 `CUDA_ARCH=sm_75`。未指定时，CUDA 构建仍默认使用 `sm_89`。

```sh
export CUDA_HOME=/usr/local/cuda
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
zig build -Dcuda=true -Dcuda-arch=sm_75 -Doptimize=ReleaseFast
model=/path/to/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf
zig-out/bin/wukong run "$model" '用一句话介绍杭州。' -n 64
```

显存不足以全驻留时，Qwen4 自动把路由专家映射到主机，并在设备上保留稠密主干和一部分热专家。小显存模式按需读取词嵌入，默认用 128 行预填充批宽和 32 个上传槽，并为推理暂存预留 1 GiB 显存。启动日志会打印各层热槽容量，生成多个词元时，引擎会按提示词的实际路由热度填槽。两片 GGUF 需要在同一目录。冷专家的速度受主机内存和模型盘读取速度影响。
