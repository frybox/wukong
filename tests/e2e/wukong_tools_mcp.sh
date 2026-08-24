#!/usr/bin/env bash
# wukong 阶段 3 ② tool execution 框架 + MCP 客户端接入 e2e（FR-6 / FR-4.3）：
# 黑盒验证实例内工具执行（--goal 的 '@工具 <参数JSON>' 步骤经注册表 dispatch）：
#   - 内置工具（FR-6.1）：write_file（深层路径父目录自动补建）/ read_file /
#     list_dir / get_env，事件流逐步骤 tool_call → output；
#   - run_shell 作为显式 @ 工具步骤（FR-6.2，与 shell 步骤同驱动）；
#   - 未知工具 / 参数非法 → 统一文案失败 + 决策层中止（后续步骤不执行）；
#   - MCP 接入（FR-4.3）：--mcp-server 拉起 mock server，tools/list 注册工具
#     → @ 调用 → tools/call 结果回显；
#   - MCP 接入失败非致命：发 "MCP 接入失败" 事件，任务照常执行内置步骤。
# 用法: bash wukong_tools_mcp.sh [wukong 路径]
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
W="${1:-$REPO/zig/zig-out/bin/wukong}"
WORK=/tmp/wukong_s3d2_tools
rm -rf "$WORK"; mkdir -p "$WORK"
PASS=0; FAIL=0
ok()  { PASS=$((PASS+1)); echo "  ok    $1" >&2; }
bad() { FAIL=$((FAIL+1)); echo "  FAIL  $1" >&2; }
check() { # check <desc> <needle> <haystack>
  if [[ "$3" == *"$2"* ]]; then ok "$1"; else bad "$1  (want '$2', got: [$3])"; fi
}
# 统计文件内某子串出现次数
count_of() { grep -o -F "$2" "$1" | wc -l; }
# 等待 task 进入 exited（task list 第 7 列完整串 "exited=y"，上限 5s）
wait_task_done() {
  local id="$1"
  for _ in $(seq 1 50); do
    if $W task list 2>/dev/null | awk -F'\t' -v id="$id" '$1==id && $7=="exited=y" {f=1} END{exit !f}'; then
      return 0
    fi
    sleep 0.1
  done
  return 1
}
# 派生任务并等待收口，事件写 $WORK/ev_<tag>.txt，返回事件文件路径
spawn_and_wait() { # <tag> <args...>
  local tag="$1"; shift
  local out="$WORK/sp_$tag.txt" ev="$WORK/ev_$tag.txt"
  $W task spawn "$tag" "$@" > "$out" 2>&1
  local id
  id=$(sed -n 's/.*task_spawned id=\([0-9]*\).*/\1/p' "$out")
  echo "$id" > "$WORK/id_$tag.txt"
  if ! wait_task_done "$id"; then
    bad "$tag: 任务未收口（id=$id）"
    return 1
  fi
  $W task events "$id" > "$ev" 2>&1
  echo "$ev"
}

echo "== 0. 干净起跑（kill 残留 daemon）=="
$W kill-server > /dev/null 2>&1
sleep 1

echo "== 1. 内置工具链：write_file（深层 mkdir -p）/ read_file / list_dir / get_env =="
GOAL=$(printf '@write_file {"path":"%s/hello.txt","content":"你好 wukong\\n第二行"}\n@write_file {"path":"%s/sub/data.txt","content":"deep"}\n@read_file {"path":"%s/hello.txt"}\n@list_dir {"path":"%s/sub"}\n@get_env {"name":"PATH"}' "$WORK" "$WORK" "$WORK" "$WORK")
EV=$(spawn_and_wait tools --goal "$GOAL")
check "1a write_file 两次工具调用（含深层路径）" "2" "$(count_of "$EV" 'tool_call write_file')"
check "1b 写入成功文案（已写入 x2）" "2" "$(count_of "$EV" 'output 已写入')"
check "1c read_file 读回中文首段" "output 你好 wukong" "$(cat "$EV")"
check "1d read_file 读回换行后第二段" "第二行" "$(cat "$EV")"
check "1e list_dir 列出条目" "output data.txt" "$(cat "$EV")"
check "1f get_env 输出 PATH" "output /" "$(cat "$EV")"
check "1g 全部步骤成功收尾" "instance_exit code=0" "$(tail -1 "$EV")"

echo "== 2. 未知工具 → 统一文案失败 + 中止（后续步骤不执行）=="
EV=$(spawn_and_wait unknown --goal "$(printf '@no_such_tool {"a":1}\necho never')")
check "2a 未知工具 tool_call 帧" "tool_call no_such_tool" "$(cat "$EV")"
check "2b 统一失败文案" "output 未知工具：no_such_tool" "$(cat "$EV")"
check "2c 中止思考帧" "thinking 步骤失败，任务中止" "$(cat "$EV")"
check "2d 携带失败码收尾" "instance_exit code=1" "$(tail -1 "$EV")"
if grep -q 'never' "$EV"; then bad "2e 失败后步骤不执行（never 缺席）"; else ok "2e 失败后步骤不执行（never 缺席）"; fi

echo "== 3. 参数非法 → 带文案失败 + 中止 =="
EV=$(spawn_and_wait badargs --goal "$(printf '@write_file {}\necho never')")
check "3a 参数无效文案" "output 参数无效" "$(cat "$EV")"
check "3b 中止思考帧" "thinking 步骤失败，任务中止" "$(cat "$EV")"
check "3c 携带失败码收尾" "instance_exit code=1" "$(tail -1 "$EV")"
if grep -q 'never' "$EV"; then bad "3d 失败后步骤不执行（never 缺席）"; else ok "3d 失败后步骤不执行（never 缺席）"; fi

echo "== 4. run_shell 作为显式 @ 工具步骤（FR-6.2）=="
EV=$(spawn_and_wait shelltool --goal "$(printf '@run_shell {"cmd":"echo tool-step-ok"}\n@run_shell {"cmd":"printf two"}')")
check "4a 两次 run_shell 工具调用" "2" "$(count_of "$EV" 'tool_call run_shell')"
check "4b 输出 tool-step-ok" "output tool-step-ok" "$(cat "$EV")"
check "4c 输出 two" "output two" "$(cat "$EV")"
check "4d 成功收尾" "instance_exit code=0" "$(tail -1 "$EV")"

echo "== 5. MCP 接入：--mcp-server 注册工具 → @ 调用回显（FR-4.3）=="
cat > "$WORK/mock_mcp.sh" <<'EOF'
#!/bin/sh
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p')
  case "$line" in
    *notifications/initialized*) continue;;
    *tools/call*)
      case "$line" in
        *boom*) echo "{\"jsonrpc\":\"2.0\",\"id\":$id,\"error\":{\"code\":-32602,\"message\":\"bad tool\"}}";;
        *) echo "{\"jsonrpc\":\"2.0\",\"id\":$id,\"result\":{\"content\":[{\"type\":\"text\",\"text\":\"hello mock\"}],\"isError\":false}}";;
      esac;;
    *tools/list*) echo "{\"jsonrpc\":\"2.0\",\"id\":$id,\"result\":{\"tools\":[{\"name\":\"greet\",\"description\":\"say hi\",\"inputSchema\":{}}]}}";;
    *initialize*) echo "{\"jsonrpc\":\"2.0\",\"id\":$id,\"result\":{\"protocolVersion\":\"2025-03-26\",\"capabilities\":{},\"serverInfo\":{\"name\":\"mock\",\"version\":\"1.0\"}}}";;
    *) echo "{\"jsonrpc\":\"2.0\",\"id\":$id,\"error\":{\"code\":-32601,\"message\":\"method not found\"}}";;
  esac
done
EOF
EV=$(spawn_and_wait mcp --mcp-server "sh $WORK/mock_mcp.sh" --goal '@greet {"who":"world"}')
check "5a MCP 工具作为步骤执行" "tool_call greet" "$(cat "$EV")"
check "5b tools/call 结果回显" "output hello mock" "$(cat "$EV")"
check "5c 全部成功收尾" "instance_exit code=0" "$(tail -1 "$EV")"

echo "== 6. MCP 接入失败非致命：任务照常执行 =="
EV=$(spawn_and_wait mcpfail --mcp-server "sh $WORK/no_such_mcp.sh" --goal 'echo hi')
check "6a 接入失败事件" "output MCP 接入失败" "$(cat "$EV")"
check "6b 内置步骤照常执行" "output hi" "$(cat "$EV")"
check "6c 任务完成收尾" "instance_exit code=0" "$(tail -1 "$EV")"

$W kill-server > /dev/null 2>&1
echo ""
echo "== 汇总：PASS=$PASS FAIL=$FAIL =="
exit $(( FAIL > 0 ? 1 : 0 ))
