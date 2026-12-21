#!/usr/bin/env bash
# wukong FR-2 猴头（houtou）推理引擎符号链接启动 e2e（架构设计 §14.3/§14.4/§14.8）：
#   - 符号链接分发：WUKONG_HOME 隔离下建 bin/houtou → zig-out/bin/houtou 符号链接，
#     `model serve --model <路径> --port <端口>`（无 --bin、无 env）由 daemon
#     resolveHoutouServer 自解析符号链接派生（argv：--host/--port/-m/-c）；
#   - 握手：health 就绪；model status 可见运行/健康/模型路径；
#   - 决策路径：任务 --houtou=<地址> 经真实 HTTP+SSE 拿决策 JSON，finish 收尾；
#   - 回收：kill-server 回收 daemon 与猴头进程。
# 前置：zig build 已产出 zig-out/bin/houtou（CPU 变体桩，零运行时 .so）。
# 用法: bash wukong_houtou_stub.sh [wukong]
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
W="${1:-$REPO/zig-out/bin/wukong}"
HOUTOU_BIN="$REPO/zig-out/bin/houtou"
PORT=18131
WORK=/tmp/wukong_houtou_stub
rm -rf "$WORK"; mkdir -p "$WORK"

if [[ ! -x "$HOUTOU_BIN" ]]; then
  echo "SKIP: 无猴头可执行 $HOUTOU_BIN（先 zig build）。"
  exit 0
fi

# 符号链接分发（架构设计 §14.4）：真实文件 = zig-out/bin/houtou（构建产物），
# 符号链接 = $WUKONG_HOME/bin/houtou。daemon 启动只读符号链接。
export WUKONG_HOME="$WORK/home"
export XDG_RUNTIME_DIR="$WORK/runtime"
mkdir -p "$WUKONG_HOME/bin" "$XDG_RUNTIME_DIR"
ln -sf "$HOUTOU_BIN" "$WUKONG_HOME/bin/houtou"

PASS=0; FAIL=0
ok()  { PASS=$((PASS+1)); echo "  ok    $1" >&2; }
bad() { FAIL=$((FAIL+1)); echo "  FAIL  $1" >&2; }
check() { # check <desc> <needle> <haystack>
  if [[ "$3" == *"$2"* ]]; then ok "$1"; else bad "$1  (want '$2', got: [$3])"; fi
}
wait_task_done() {
  local id="$1"
  for _ in $(seq 1 75); do
    if $W task list 2>/dev/null | awk -F'\t' -v id="$id" '$1==id && $7=="exited=y" {f=1} END{exit !f}'; then
      return 0
    fi
    sleep 0.2
  done
  return 1
}
spawn_and_wait() { # <tag> <args...>
  local tag="$1"; shift
  local out="$WORK/sp_$tag.txt" ev="$WORK/ev_$tag.txt"
  $W task spawn "$tag" "$@" > "$out" 2>&1
  local id
  id=$(sed -n 's/.*task_spawned id=\([0-9]*\).*/\1/p' "$out")
  if [[ -z "$id" ]]; then
    bad "$tag: 无 task_spawned（$(cat "$out")）"
    return 1
  fi
  if ! wait_task_done "$id"; then
    bad "$tag: 任务未收口（id=$id）"
    return 1
  fi
  $W task events "$id" > "$ev" 2>&1
  echo "$ev"
}

echo "== 0. 干净起跑（kill 残留 daemon / 猴头）=="
$W kill-server > /dev/null 2>&1
pkill -x houtou 2>/dev/null
sleep 1

echo "== 1. model serve 经符号链接托管猴头 + model status =="
# 模型用假路径（绝对路径原样透传，猴头桩不装载权重；真引擎合入后须真 GGUF）。
STUB_MODEL="$WORK/stub-model.gguf"
: > "$STUB_MODEL"
$W model serve --model "$STUB_MODEL" --port $PORT > "$WORK/serve.txt" 2>&1
check "1a model_served url=...（符号链接托管成功，无 --bin 无 env）" "model_served url=http://127.0.0.1:$PORT" "$(cat "$WORK/serve.txt")"
check "1b 就绪即健康" "healthy=y" "$(cat "$WORK/serve.txt")"
check "1c 有托管 pid" "pid=" "$(cat "$WORK/serve.txt")"
$W model status > "$WORK/status.txt" 2>&1
check "1d 状态可见 want_running=y" "want_running=y" "$(cat "$WORK/status.txt")"
check "1e 状态可见健康" "healthy=y" "$(cat "$WORK/status.txt")"
check "1f 状态回显模型路径" "$STUB_MODEL" "$(cat "$WORK/status.txt")"

echo "== 2. 直接验证猴头接口（health + 流式 SSE）=="
check "2a GET /health 200 ok" '"status":"ok"' "$(curl -s http://127.0.0.1:$PORT/health)"
curl -s http://127.0.0.1:$PORT/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"hi"}],"stream":true}' > "$WORK/stream.txt"
check "2b 流式含 data: 帧" "data: {" "$(cat "$WORK/stream.txt")"
check "2c 流式含 [DONE] 收尾帧" "data: [DONE]" "$(cat "$WORK/stream.txt")"
check "2d 决策 JSON 含 action.type=finish" "finish" "$(cat "$WORK/stream.txt")"

echo "== 3. LLM 决策路径：任务 --houtou 经猴头拿决策（finish 收尾）=="
EV=$(spawn_and_wait flow --houtou=http://127.0.0.1:$PORT/v1 --goal "$(printf 'echo alpha')")
check "3a health 通过 → houtou已接入" "houtou已接入" "$(cat "$WORK/ev_flow.txt")"
check "3b 以 instance_exit code=0 收尾" "instance_exit code=0" "$(tail -1 "$WORK/ev_flow.txt")"

echo "== 4. 符号链接指向错误目标 → 仍经符号链接解析（更新即生效，daemon 零改动）=="
# 先停当前托管，再把符号链接指向同一真实文件（模拟"更新猴头只改符号链接"）。
$W kill-server > /dev/null 2>&1
sleep 0.5
ln -sf "$HOUTOU_BIN" "$WUKONG_HOME/bin/houtou"
$W model serve --model "$STUB_MODEL" --port $PORT > "$WORK/serve2.txt" 2>&1
check "4a 重新 serve 仍成功（符号链接解析）" "model_served url=http://127.0.0.1:$PORT" "$(cat "$WORK/serve2.txt")"

echo "== 5. 收尾：kill-server 回收 daemon 与猴头进程 =="
$W kill-server > /dev/null 2>&1
sleep 1
pgrep -x houtou > /dev/null && bad "5a 回收后 猴头 仍在" || ok "5a kill-server 已回收猴头进程"

echo ""
echo "== 汇总：PASS=$PASS FAIL=$FAIL =="
rm -rf "$WORK"
exit $(( FAIL > 0 ? 1 : 0 ))
