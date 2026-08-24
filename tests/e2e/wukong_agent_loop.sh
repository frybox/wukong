#!/usr/bin/env bash
# wukong M2.5 ⑩ 真实 agent loop e2e：任务目标（--goal 换行步骤 / --cmd 单步）
# → 实例内逐步骤执行（thinking → tool_call → 真实执行 → output）→ 参考决策
# （agent_loop.decide：成功续步 / 失败中止 / 步骤耗尽完成）。
# 覆盖工作计划 line 106（任务拓扑落地）子项"实例内跑 agent loop"：
#   - 多步 plan 成功：每步一个真实 run_shell 工具调用，事件流逐步骤体现，instance_exit 0；
#   - 任一步失败 → 中止：后续步骤不执行，instance_exit 携带失败码；
#   - --cmd 单步回归（与 M2.5 ③ 行为一致）；
#   - --cmd 与 --goal 互斥（CLI 层拒绝）；
#   - 空/纯注释 goal → 零工具调用、instance_exit 0；
#   - 循环内工具执行期 task kill → M2.5 ④ 优雅击杀路径仍成立（instance_exit 143）。
# 用法: bash wukong_agent_loop.sh [wukong 路径]
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
W="${1:-$REPO/zig/zig-out/bin/wukong}"
WORK=/tmp/wukong_m25d10_agent_loop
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
  # 任务名即 tag（spawn 首个位置参数）；后续为 --cmd/--goal 等选项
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

echo "== 1. 多步 plan 成功：逐步骤真实执行 =="
EV=$(spawn_and_wait multi --goal "$(printf 'echo alpha\necho beta\necho gamma')")
check "1a 每步一个 tool_call（共 3）" "3" "$(count_of "$EV" 'tool_call run_shell')"
check "1b 步骤输出 alpha" "output alpha" "$(cat "$EV")"
check "1c 步骤输出 beta" "output beta" "$(cat "$EV")"
check "1d 步骤输出 gamma" "output gamma" "$(cat "$EV")"
check "1e 步骤推理文本（第 1/3 步）" "thinking 执行步骤 1/3：echo alpha" "$(cat "$EV")"
check "1f 以 instance_exit code=0 收尾" "instance_exit code=0" "$(tail -1 "$EV")"

echo "== 2. 任一步失败 → 中止：后续步骤不执行 =="
EV=$(spawn_and_wait abort --goal "$(printf 'echo first\nfalse\necho never')")
check "2a 前两步执行（first 输出 + false 工具调用）" "2" "$(count_of "$EV" 'tool_call run_shell')"
check "2b first 已输出" "output first" "$(cat "$EV")"
check "2c 中止思考帧" "thinking 步骤失败，任务中止" "$(cat "$EV")"
if grep -q 'never' "$EV"; then bad "2d 失败后步骤不执行（never 缺席）"; else ok "2d 失败后步骤不执行（never 缺席）"; fi
check "2e 携带失败码收尾" "instance_exit code=1" "$(tail -1 "$EV")"

echo "== 3. --cmd 单步回归（与 M2.5 ③ 一致）=="
EV=$(spawn_and_wait single --cmd 'echo single-ok')
check "3a 恰一个工具调用" "1" "$(count_of "$EV" 'tool_call run_shell')"
check "3b 输出 single-ok" "output single-ok" "$(cat "$EV")"
check "3c 以 instance_exit code=0 收尾" "instance_exit code=0" "$(tail -1 "$EV")"

echo "== 4. --cmd 与 --goal 互斥（CLI 拒绝）=="
$W task spawn both --cmd 'echo a' --goal 'echo b' > "$WORK/both1.txt" 2>&1
RC1=$?
$W task spawn both2 --goal 'echo a' --cmd 'echo b' > "$WORK/both2.txt" 2>&1
RC2=$?
check "4a --cmd 先于 --goal 被拒" "0" "$([ "$RC1" -ne 0 ]; echo $?)"
check "4b --goal 先于 --cmd 被拒" "0" "$([ "$RC2" -ne 0 ]; echo $?)"

echo "== 5. 空/纯注释 goal → 零工具调用、instance_exit 0 =="
EV=$(spawn_and_wait empty --goal "$(printf '# only a comment\n\n  \n')")
check "5a 无任何工具调用" "0" "$(count_of "$EV" 'tool_call run_shell')"
check "5b 直接完成收尾" "instance_exit code=0" "$(tail -1 "$EV")"

echo "== 6. 循环内工具执行期 task kill → 优雅击杀路径（M2.5 ④ 回归）=="
$W task spawn killme --goal "$(printf 'echo hi\nsleep 30')" > "$WORK/killme.txt" 2>&1
KM_ID=$(sed -n 's/.*task_spawned id=\([0-9]*\).*/\1/p' "$WORK/killme.txt")
# 等 step2 的 tool_call（sleep 30）已发出、进入工具执行期，再 kill——保证 SIGTERM
# 落在工具执行窗口 → 走"任务被中断，收尾清理"路径（落在非执行窗口只发 instance_exit）。
for _ in $(seq 1 50); do
  if $W task events "$KM_ID" 2>/dev/null | grep -Fq 'tool_call run_shell {"cmd":"sleep 30"}'; then break; fi
  sleep 0.1
done
$W task kill "$KM_ID" > /dev/null 2>&1
if wait_task_done "$KM_ID"; then ok "6a kill 后任务收口"; else bad "6a kill 后任务未收口"; fi
$W task events "$KM_ID" > "$WORK/ev_killme.txt" 2>&1
check "6b 中断思考帧" "thinking 任务被中断，收尾清理" "$(cat "$WORK/ev_killme.txt")"
check "6c 以工具码 143 收尾（SIGTERM→128+15）" "instance_exit code=143" "$(tail -1 "$WORK/ev_killme.txt")"
# kill 后 step2（echo never）不得执行
if grep -q 'never' "$WORK/ev_killme.txt"; then bad "6d 中断后后续步骤不执行"; else ok "6d 中断后后续步骤不执行"; fi

$W kill-server > /dev/null 2>&1
echo ""
echo "== 汇总：PASS=$PASS FAIL=$FAIL =="
exit $(( FAIL > 0 ? 1 : 0 ))
