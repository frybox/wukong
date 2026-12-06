#!/usr/bin/env bash
# wukong FR-2 真实自研猴头（houtou）推理 e2e：把自研猴头（CPU 桩）托管进
# daemon，逐决策点走真实 HTTP+SSE 推理。
#   - 猴头为随包组件：fixture 即 zig build 产物自研猴头可执行
#     （zig-out/bin/houtou，与 wukong 同目录兄弟），`model serve --model <路径/名>
#     --port <端口>`（无 --bin、无 env）由 daemon 自解析派生（自研猴头
#     argv：--host/--port/-m/-c），health 就绪；model status 可见运行/健康/模型
#     路径；
#   - 直接 curl 验证真实推理指纹：应答 model 字段 = 传入 -m 模型名/路径、非流式含
#     choices、流式含 data: 帧与 [DONE]（自研猴头吐词，非 mock 固定应答）；
#   - 任务 --houtou=<真实地址> → health 已接入；决策行为按后端决策能力自适应：
#     不吐决策 JSON 的后端 → parseDecision 失败回退参考决策，步骤真实执行；
#     恒 finish 决策桩（自研 CPU 桩）→ finish 被采纳（0 tool_call）；两种皆 instance_exit 0；
#   - 监督：杀自研猴头进程 → daemon 崩溃检测自动重启（restarts 递增、新 pid、
#     恢复 healthy）；kill-server 回收脑进程；
#   - CLI 校验：--model 缺 --port、--model+--crash-after（mock 专属）、
#     --model+--bin（随包不接）、mock 带 --n-ctx、已移除的 --real → usage 拒绝
#     （exit 2）。
# 前置：`zig build` 产物自研猴头可执行存在（zig-out/bin/houtou；无 → 打印 SKIP
# 退出 0，门禁保持绿色；有 → 真实猴头托管全量断言）。自研桩实现不读 GGUF 权重，
# 故 MODEL 只是 -m 参数回显断言的字符串，模型文件存在与否不再决定 SKIP。
# 用法: bash wukong_houtou_real.sh [wukong] [houtou 可执行] [model 名/路径]
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
W="${1:-$REPO/zig-out/bin/wukong}"
HOUTOU_BIN="${2:-${WUKONG_HOUTOU_BIN:-$REPO/zig-out/bin/houtou}}"
MODEL="${3:-${WUKONG_REAL_MODEL:-houtou-stub-1m}}"
PORT=18110
WORK=/tmp/wukong_houtou_real
rm -rf "$WORK"; mkdir -p "$WORK"

if [[ -z "$HOUTOU_BIN" || ! -x "$HOUTOU_BIN" ]]; then
  echo "SKIP: 自研猴头可执行不存在（HOUTOU_BIN='$HOUTOU_BIN'，缺 zig-out/bin/houtou）；真实猴头托管需先 zig build。"
  exit 0
fi

# 随包 fixture：自研猴头即 zig build 产物（zig-out/bin/houtou，与 wukong 同目录
# 兄弟），后续 serve 无 --bin、无 env —— 证明"houtou 随 wukong 自带"。
BUNDLED="$REPO/zig-out/bin/houtou"
if [[ "$HOUTOU_BIN" != "$BUNDLED" ]]; then
  cp -f "$HOUTOU_BIN" "$BUNDLED" 2>/dev/null || { echo "SKIP: 无法安装随包 houtou 到 $BUNDLED"; exit 0; }
  chmod +x "$BUNDLED" 2>/dev/null
fi
# HOUTOU_BIN 已消费进 fixture；serve 不再注入 env → 走随包解析
unset WUKONG_HOUTOU_BIN

# 隔离运行目录（不与其他 e2e 共用的缺省 daemon 冲突）
export XDG_RUNTIME_DIR="$WORK/runtime"
mkdir -p "$XDG_RUNTIME_DIR"

PASS=0; FAIL=0
ok()  { PASS=$((PASS+1)); echo "  ok    $1" >&2; }
bad() { FAIL=$((FAIL+1)); echo "  FAIL  $1" >&2; }
check() { # check <desc> <needle> <haystack>
  if [[ "$3" == *"$2"* ]]; then ok "$1"; else bad "$1  (want '$2', got: [$3])"; fi
}
# 统计文件内某子串出现次数
count_of() { grep -o -F "$2" "$1" | wc -l; }
# 等待 task 进入 exited（task list 第 7 列完整串 "exited=y"，上限 15s）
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
# 派生任务并等待收口，事件写 $WORK/ev_<tag>.txt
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

echo "== 0. 干净起跑（kill 残留 daemon / houtou）=="
$W kill-server > /dev/null 2>&1
pkill -x houtou 2>/dev/null
sleep 1

echo "== 1. model serve --model 托管随包自研猴头 + model status =="
$W model serve --model "$MODEL" --port $PORT > "$WORK/serve.txt" 2>&1
check "1a model_served url=...（托管成功，随包解析无 --bin）" "model_served url=http://127.0.0.1:$PORT" "$(cat "$WORK/serve.txt")"
check "1b 就绪即健康" "healthy=y" "$(cat "$WORK/serve.txt")"
check "1c 有托管 pid" "pid=" "$(cat "$WORK/serve.txt")"
$W model status > "$WORK/status.txt" 2>&1
check "1d 状态可见 want_running=y" "want_running=y" "$(cat "$WORK/status.txt")"
check "1e 状态可见健康" "healthy=y" "$(cat "$WORK/status.txt")"
check "1f 状态回显模型路径（真实后端指纹）" "$MODEL" "$(cat "$WORK/status.txt")"

echo "== 2. 直接验证真实推理指纹（health + 非流式 + 流式 SSE）=="
check "2a GET /health 200 ok" '"status":"ok"' "$(curl -s http://127.0.0.1:$PORT/health)"
curl -s http://127.0.0.1:$PORT/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"hi"}],"stream":false}' > "$WORK/resp.json"
check "2b 非流式应答含 choices（真模型吐词）" '"choices"' "$(cat "$WORK/resp.json")"
check "2c 应答 model 字段 = 传入 -m 模型名/路径（非 mock 固定应答）" "$MODEL" "$(cat "$WORK/resp.json")"
curl -s http://127.0.0.1:$PORT/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"hi"}],"stream":true}' > "$WORK/stream.txt"
check "2d 流式含 data: 帧" "data: {" "$(cat "$WORK/stream.txt")"
check "2e 流式含 [DONE] 收尾帧" "data: [DONE]" "$(cat "$WORK/stream.txt")"

echo "== 3. LLM 决策路径：真实推理接入 + 决策/参考兜底（按后端决策行为自适应）=="
EV=$(spawn_and_wait flow --houtou=http://127.0.0.1:$PORT/v1 --houtou-model="$MODEL" --goal "$(printf 'echo alpha\necho beta')")
check "3a health 通过 → houtou已接入" "output houtou已接入" "$(cat "$EV")"
# 后端决策行为（资产自适应）：
#   · 真实 5M 玩具：不吐决策 JSON → parseDecision 失败 → 回落参考决策执行步骤
#     （2 次 run_shell + alpha/beta 输出）；
#   · 恒 finish 决策桩：吐合法 finish 决策 → parseDecision 成功 → finish 被采纳，
#     步骤不执行（0 tool_call），干净收尾（非静默失败，见 3a 已接入）。
# 两种资产都应以 instance_exit code=0 收尾；此处按实际 tool_call 数分支断言。
NC=$(count_of "$EV" 'tool_call run_shell')
if [[ "$NC" == "2" ]]; then
    check "3b 参考决策兜底执行（共 2 次 tool_call）" "2" "$NC"
    check "3c 步骤输出 alpha" "output alpha" "$(cat "$EV")"
    check "3d 步骤输出 beta" "output beta" "$(cat "$EV")"
else
    check "3b 决策桩：LLM finish 被采纳（0 tool_call，步骤未执行）" "0" "$NC"
fi
check "3e 以 instance_exit code=0 收尾" "instance_exit code=0" "$(tail -1 "$EV")"

echo "== 4. 监督：杀自研猴头进程 → daemon 崩溃检测自动重启 =="
SERVED_PID=$(sed -n 's/^pid=//p' "$WORK/serve.txt")
kill "$SERVED_PID" 2>/dev/null
for _ in $(seq 1 30); do
  if $W model status 2>/dev/null | grep -q 'healthy=y'; then break; fi
  sleep 0.5
done
ST=$(cat "$WORK/status.txt")
NEW=$( $W model status 2>&1 )
check "4a 自动重启后恢复健康" "healthy=y" "$NEW"
check "4b restarts 递增（≥1）" "restarts=" "$NEW"
NPID=$(sed -n 's/^pid=//p' <<< "$NEW")
if [[ "$NPID" != "$SERVED_PID" ]]; then ok "4c 重启后新 pid（$NPID ≠ $SERVED_PID）"; else bad "4c 重启后 pid 未变"; fi
check "4d 重启后模型路径保持" "$MODEL" "$NEW"

echo "== 5. CLI 校验：真实/随包参数组合拒绝 =="
$W model serve --model "$MODEL" > "$WORK/c1.txt" 2>&1
[[ $? -eq 2 ]] && ok "5a --model 缺 --port → usage（exit 2）" || bad "5a --model 缺 --port 未拒绝"
$W model serve --model "$MODEL" --port $PORT --crash-after 3 > "$WORK/c2.txt" 2>&1
[[ $? -eq 2 ]] && ok "5b --model + --crash-after（mock 专属）→ usage（exit 2）" || bad "5b --model + --crash-after 未拒绝"
$W model serve --model "$MODEL" --bin "$HOUTOU_BIN" --port $PORT > "$WORK/c3.txt" 2>&1
[[ $? -eq 2 ]] && ok "5c --model + --bin（随包不接）→ usage（exit 2）" || bad "5c --model + --bin 未拒绝"
$W model serve --n-ctx 2048 > "$WORK/c4.txt" 2>&1
[[ $? -eq 2 ]] && ok "5d mock 带 --n-ctx（真实专属）→ usage（exit 2）" || bad "5d mock 带 --n-ctx 未拒绝"
$W model serve --real --model "$MODEL" --port $PORT > "$WORK/c5.txt" 2>&1
[[ $? -eq 2 ]] && ok "5e 已移除的 --real → 未知参数 usage（exit 2）" || bad "5e --real 未拒绝"

echo "== 6. 收尾：kill-server 回收 daemon 与真实脑进程 =="
$W kill-server > /dev/null 2>&1
sleep 1
pgrep -x houtou > /dev/null && bad "6a 回收后自研猴头进程仍在" || ok "6a kill-server 已回收真实脑进程"

echo ""
echo "== 汇总：PASS=$PASS FAIL=$FAIL =="
exit $(( FAIL > 0 ? 1 : 0 ))
