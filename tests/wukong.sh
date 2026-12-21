#!/usr/bin/env bash
# 悟空硬件探测与选型验收：目录解析、构建选择、推荐、固定路径和本机模型。
set -eu
wukong=$(realpath "$1")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"

os=$(uname -s | tr '[:upper:]' '[:lower:]')
case "$os" in
  linux) ;;
  darwin) os=macos ;;
  *) os=linux ;;
esac
machine=$(uname -m)
case "$machine" in
  x86_64|amd64) arch=x86_64 ;;
  aarch64|arm64) arch=arm64 ;;
  riscv64) arch=riscv64 ;;
  *) arch=x86_64 ;;
esac

"$wukong" detect --json > detect.json
grep -q '"os":"' detect.json
grep -q '"cpu":{' detect.json
grep -q '"arch":"' detect.json
grep -q '"logical_cores":' detect.json
"$wukong" detect > detect.txt
grep -q '^CPU:' detect.txt
grep -q '^内存:' detect.txt

cat > catalog.json <<EOF
{
  "schema": 1,
  "engine": {
    "version": "0.1.0",
    "builds": [
      {
        "id": "wukong-cpu-test",
        "version": "0.1.0",
        "os": "$os",
        "arch": "$arch",
        "backend": "cpu",
        "cpu_features": [],
        "size_bytes": 10485760,
        "url": "https://nuwa.example/wukong-cpu-test"
      }
    ]
  },
  "models": [
    {
      "id": "qwen3-8b",
      "display_name": "Qwen3 8B",
      "file": "qwen3-8b.gguf",
      "size_bytes": 5000000000,
      "quant": "Q4_K_M",
      "model_arch": "qwen3",
      "context_max": 32768,
      "kv_bytes_per_token": 131072,
      "tool_calling": true,
      "quality": { "agentic": 75, "coding": 70, "general": 70 },
      "paths": {
        "hf": "models/qwen3-8b.gguf",
        "hf-mirror": "models/qwen3-8b.gguf",
        "ms": "models/qwen3-8b.gguf"
      }
    },
    {
      "id": "qwen3-32b",
      "display_name": "Qwen3 32B",
      "file": "qwen3-32b.gguf",
      "size_bytes": 18000000000,
      "quant": "Q4_K_M",
      "model_arch": "qwen3",
      "context_max": 32768,
      "kv_bytes_per_token": 262144,
      "tool_calling": true,
      "quality": { "agentic": 85 },
      "paths": { "hf": "models/qwen3-32b.gguf" }
    },
    {
      "id": "qwen3-1b",
      "display_name": "Qwen3 1B",
      "file": "qwen3-1b.gguf",
      "size_bytes": 800000000,
      "quant": "Q4_K_M",
      "model_arch": "qwen3",
      "context_max": 32768,
      "kv_bytes_per_token": 32768,
      "tool_calling": true,
      "quality": { "agentic": 50 },
      "paths": {
        "hf": "models/qwen3-1b.gguf",
        "hf-mirror": "models/qwen3-1b.gguf",
        "ms": "models/qwen3-1b.gguf"
      }
    }
  ],
  "sites": [
    { "id": "hf", "base_url": "https://huggingface.co" },
    { "id": "hf-mirror", "base_url": "https://hf-mirror.com/" },
    { "id": "ms", "base_url": "https://modelscope.cn" }
  ],
  "probe": { "path": "models/probe.bin" }
}
EOF

# 固定路径拼接：站点 base_url 去掉尾部斜杠后与模型固定路径组合。
"$wukong" plan --catalog catalog.json --json --site ms --model qwen3-8b --disk-free 100000000000 > plan.json
grep -q '"id":"wukong-cpu-test"' plan.json
grep -q '"site":"ms"' plan.json
grep -q 'https://modelscope.cn/models/qwen3-8b.gguf' plan.json
grep -q '"selected_model":{"id":"qwen3-8b"' plan.json
grep -q '"profile":"agentic"' plan.json

# 模型没有某个站点的固定路径时必须拒绝。
if "$wukong" plan --catalog catalog.json --site hf-mirror --model qwen3-32b >/dev/null 2>err.txt; then
  echo "expected missing site path to fail" >&2
  exit 1
fi
grep -q '固定路径' err.txt

# 默认推荐输出包含完整候选和人类可读信息。
"$wukong" plan --catalog catalog.json --disk-free 100000000000 > plan.txt
grep -q '^wukong 构建: wukong-cpu-test' plan.txt
grep -q '^模型候选 (3):' plan.txt
grep -q 'qwen3-8b' plan.txt
grep -q 'qwen3-1b' plan.txt

# 本机已有模型跳过下载空间限制，并支持目录扫描。
mkdir -p local-models
printf 'fake-gguf' > local-models/qwen3-8b.gguf
"$wukong" plan --catalog catalog.json --json --site hf --model qwen3-8b \
  --local-model local-models --disk-free 1 > local.json
grep -q '"local_path":"local-models/qwen3-8b.gguf"' local.json
grep -q '"disk_ok":true' local.json
grep -q '"download_url":null' local.json
grep -q '"selected_model":{"id":"qwen3-8b"' local.json

# 未知模型过滤器给出明确错误。
if "$wukong" plan --catalog catalog.json --model missing --disk-free 100000000000 >/dev/null 2>err.txt; then
  echo "expected missing model to fail" >&2
  exit 1
fi
grep -q '没有找到匹配的模型' err.txt

# 损坏的目录必须报告 schema 或字段错误。
printf '{"schema":2,"engine":{"builds":[]}}' > bad.json
if "$wukong" plan --catalog bad.json >/dev/null 2>err.txt; then
  echo "expected invalid catalog to fail" >&2
  exit 1
fi
grep -q 'schema' err.txt
