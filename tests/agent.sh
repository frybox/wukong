#!/usr/bin/env bash
# M8 验收：不依赖 shell 或外部运行时完成一次工具编排任务。
set -eu
compiler=$(realpath "$1")
example=$(realpath "$(dirname "$0")/../examples/agents/task_runner.ruyi")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"

cat > task.json <<'EOF'
{"steps":[
  {"tool":"write_text","args":{"path":"note.txt","text":"hello agent"}},
  {"tool":"read_text","args":{"path":"note.txt"}},
  {"tool":"run_program","args":{"program":"/bin/echo","args":["from-agent"]}}
]}
EOF

"$compiler" tools "$example" | grep -q '"name":"write_text"'
status=0
"$compiler" run --root "$tmp" --audit audit.jsonl "$example" -- task.json out.jsonl || status=$?
test "$status" -eq 0
test "$(cat note.txt)" = "hello agent"
grep -q '"tool":"write_text","phase":"end".*"ok":true' audit.jsonl
grep -q '^read_text {"ok":true,"value":"hello agent"}$' out.jsonl
grep -q '"stdout":"from-agent\\n"' out.jsonl
"$compiler" replay audit.jsonl | grep -q 'tool run_program begin 1 end 1 denied 0 failed 0'

# 未授权的工具由宿主拒绝，任务继续执行并把失败写进结果。
status=0
"$compiler" run --root "$tmp" --allow-tool write_text --audit denied.jsonl "$example" -- task.json denied-out.jsonl || status=$?
test "$status" -eq 0
grep -q '^read_text {"error":"tool"}$' denied-out.jsonl
grep -q '^run_program {"error":"tool"}$' denied-out.jsonl
"$compiler" replay denied.jsonl | grep -q 'tool read_text begin 1 end 1 denied 1 failed 1'
"$compiler" replay denied.jsonl | grep -q 'tool run_program begin 1 end 1 denied 1 failed 1'

echo "agent: ok"
