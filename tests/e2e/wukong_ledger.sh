#!/usr/bin/env bash
# wukong M5 会话台账持久化：ledger.jsonl 追加落账 + daemon 重启后恢复回放。
# 覆盖：默认会话元数据落账；任务事件写穿；kill-server 后文件仍在；重启后
# session list / attach 回放事件齐全且 seq 不重复不重置；重启后新事件续号。
# 用法: bash wukong_ledger.sh [wukong 路径]
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
W="${1:-$REPO/zig/zig-out/bin/wukong}"
RT_DIR="${XDG_RUNTIME_DIR:-/tmp/wukong-$(id -u)}"
LEDGER="$RT_DIR/ledger.jsonl"
WORK=/tmp/wukong_m5_ledger
rm -rf "$WORK"; mkdir -p "$WORK"
PASS=0; FAIL=0
ok()  { PASS=$((PASS+1)); echo "  ok    $1"; }
bad() { FAIL=$((FAIL+1)); echo "  FAIL  $1"; }
check() { # check <desc> <needle> <haystack>
  if [[ "$3" == *"$2"* ]]; then ok "$1"; else bad "$1  (want '$2', got: [$3])"; fi
}
# 等待 task 进入 exited（task list 第 7 列 "exited=y"，上限 5s）。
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
# 取会话 1 的事件数（session list 第 4 列 events=N）。
sess_events() { $W session list 2>/dev/null | awk -F'\t' '$1==1 { sub(/^events=/,"",$4); print $4 }'; }
# 取会话 1 的任务数（session list 第 3 列 tasks=N；跨重启恢复即验证任务 id 水位）。
sess_tasks() { $W session list 2>/dev/null | awk -F'\t' '$1==1 { sub(/^tasks=/,"",$3); print $3 }'; }

echo "== 0. 清场：kill 残留 daemon + 删旧台账 =="
$W kill-server > /dev/null 2>&1
sleep 1
rm -f "$LEDGER"
check "0a 旧台账已删" "gone" "$( [ -e "$LEDGER" ] && echo exists || echo gone )"
$W info > "$WORK/info0.txt" 2>&1
check "0b info 拉起 daemon" "pid=" "$(cat "$WORK/info0.txt")"
check "0c 台账文件已创建" "exists" "$( [ -e "$LEDGER" ] && echo exists || echo missing )"

echo "== 1. 默认会话元数据落账 =="
SL0=$($W session list 2>/dev/null)
check "1a 默认会话在列表" "1	default" "$SL0"
check "1b 初始事件数 0" "events=0" "$SL0"
check "1c 台账含 session 行" "type\":\"session" "$(cat "$LEDGER")"

echo "== 2. 任务事件写穿台账 =="
$W task spawn led-a --cmd 'echo ledger-hello-42' > "$WORK/leda.txt" 2>&1
A_ID=$(sed -n 's/.*task_spawned id=\([0-9]*\).*/\1/p' "$WORK/leda.txt")
check "2a 任务 led-a 派生" "task_spawned id=" "$(cat "$WORK/leda.txt")"
wait_task_done "$A_ID"
check "2b 任务 led-a 完成" "exited=y" "$($W task list 2>/dev/null | awk -F'\t' -v id="$A_ID" '$1==id {print $7}')"
$W task events "$A_ID" > "$WORK/leda_ev.txt" 2>&1
check "2c 任务事件含输出" "ledger-hello-42" "$(cat "$WORK/leda_ev.txt")"
EA=$(sess_events)
if [[ "$EA" =~ ^[0-9]+$ ]] && [ "$EA" -ge 4 ]; then
  ok "2d 会话事件数已增长（$EA ≥ 4）"
else
  bad "2d 会话事件数异常（$EA）"
fi
check "2e 台账含 event 行" "type\":\"event" "$(cat "$LEDGER")"

echo "== 3. kill-server 后台账文件仍在，重启可恢复 =="
$W kill-server > /dev/null 2>&1
sleep 1
check "3a 台账文件非空" "nonempty" "$( [ -s "$LEDGER" ] && echo nonempty || echo empty )"
$W info > "$WORK/info1.txt" 2>&1
check "3b 重启拉起 daemon" "pid=" "$(cat "$WORK/info1.txt")"
SL1=$($W session list 2>/dev/null)
check "3c 重启后默认会话仍在" "1	default" "$SL1"
EB=$(sess_events)
if [[ "$EB" =~ ^[0-9]+$ ]] && [ "$EB" -eq "$EA" ]; then
  ok "3d 重启后事件数与重启前一致（$EB = $EA）"
else
  bad "3d 事件数不一致（重启前 $EA → 重启后 $EB）"
fi
( sleep 2; echo q ) | $W attach 1 --since 0 > "$WORK/att1.txt" 2>&1
check "3e 重启后 attach 回放旧事件" "ledger-hello-42" "$(cat "$WORK/att1.txt")"
check "3f attach 正常分离" "detached session=1" "$(cat "$WORK/att1.txt")"
check "3g 重启后任务数恢复（tasks=1）" "tasks=1" "$SL1"

echo "== 4. 重启后新事件续号，seq 全程唯一 =="
$W task spawn led-b --cmd 'echo ledger-hello-43' > "$WORK/ledb.txt" 2>&1
B_ID=$(sed -n 's/.*task_spawned id=\([0-9]*\).*/\1/p' "$WORK/ledb.txt")
wait_task_done "$B_ID"
check "4a 任务 led-b 完成" "exited=y" "$($W task list 2>/dev/null | awk -F'\t' -v id="$B_ID" '$1==id {print $7}')"
EC=$(sess_events)
if [[ "$EC" =~ ^[0-9]+$ ]] && [ "$EC" -gt "$EB" ]; then
  ok "4b 重启后事件续号（$EB → $EC）"
else
  bad "4b 重启后事件数未增长（$EB → $EC）"
fi
( sleep 2; echo q ) | $W attach 1 --since 0 > "$WORK/att2.txt" 2>&1
check "4c 回放含两次重启前的旧事件" "ledger-hello-42" "$(cat "$WORK/att2.txt")"
check "4d 回放含重启后的新事件" "ledger-hello-43" "$(cat "$WORK/att2.txt")"
grep '^#' "$WORK/att2.txt" | sed -n 's/^#\([0-9]*\) .*/\1/p' | sort -n | uniq -d > "$WORK/dup.txt"
check "4e 回放 seq 无重复" "0" "$(wc -l < "$WORK/dup.txt")"

echo "== 5. 再重启一次，跨重启累计回放完整 =="
$W kill-server > /dev/null 2>&1
sleep 1
$W info > "$WORK/info2.txt" 2>&1
check "5a 二次重启拉起 daemon" "pid=" "$(cat "$WORK/info2.txt")"
ED=$(sess_events)
if [[ "$ED" =~ ^[0-9]+$ ]] && [ "$ED" -eq "$EC" ]; then
  ok "5b 二次重启事件数保持（$ED = $EC）"
else
  bad "5b 二次重启事件数异常（期望 $EC，实得 $ED）"
fi
( sleep 2; echo q ) | $W attach 1 --since 0 > "$WORK/att3.txt" 2>&1
check "5c 跨重启累计回放含 42 与 43" "ledger-hello-42" "$(cat "$WORK/att3.txt")"
check "5d 跨重启累计回放含新任务事件" "ledger-hello-43" "$(cat "$WORK/att3.txt")"
SL3=$($W session list 2>/dev/null)
check "5e 二次重启后任务数恢复（tasks=2，任务 id 跨重启不复用）" "tasks=2" "$SL3"

echo "== 6. 并发任务同会话：重启后 tasks= 精确（防事件交错超计） =="
$W task spawn led-c --cmd 'sleep 2' > "$WORK/ledc.txt" 2>&1 &
P1=$!
$W task spawn led-d --cmd 'echo ledger-hello-44' > "$WORK/ledd.txt" 2>&1 &
P2=$!
wait $P1 $P2
C_ID=$(sed -n 's/.*task_spawned id=\([0-9]*\).*/\1/p' "$WORK/ledc.txt")
D_ID=$(sed -n 's/.*task_spawned id=\([0-9]*\).*/\1/p' "$WORK/ledd.txt")
check "6a 并发任务 led-c 已派生" "task_spawned id=" "$(cat "$WORK/ledc.txt")"
check "6b 并发任务 led-d 已派生" "task_spawned id=" "$(cat "$WORK/ledd.txt")"
wait_task_done "$C_ID"
check "6c led-c 完成" "exited=y" "$($W task list 2>/dev/null | awk -F'\t' -v id="$C_ID" '$1==id {print $7}')"
wait_task_done "$D_ID"
check "6d led-d 完成" "exited=y" "$($W task list 2>/dev/null | awk -F'\t' -v id="$D_ID" '$1==id {print $7}')"
# 会话此前已累计 2 个任务（led-a/led-b），并发再派 2 个后权威计数应为 4，
# 且重启后仍为 4——若按事件交错去重超计，会大于 4。
check "6e 并发两任务后 tasks=4" "4" "$(sess_tasks)"
$W kill-server > /dev/null 2>&1
sleep 1
$W info > "$WORK/info3.txt" 2>&1
check "6f 重启后 tasks=4（事件交错不超计）" "4" "$(sess_tasks)"

echo "== 7. 任务台账持久化：per-task 事件视图跨重启（M5 扩展） =="
# 6f 已重启，当前 daemon 从台账恢复了 led-a/led-b/led-c/led-d 任务对象；
# task events / task list 应跨重启回放历史任务的事件与元数据。
check "7a 重启后 led-d 事件可回放" "ledger-hello-44" "$($W task events "$D_ID" 2>/dev/null)"
TL7=$($W task list 2>/dev/null)
check "7b 重启后 task list 含历史 led-a" "led-a" "$TL7"
check "7c 重启后 task list 含历史 led-d" "led-d" "$TL7"
check "7d 历史任务状态 done" "done" "$($W task list 2>/dev/null | awk -F'\t' -v id="$D_ID" '$1==id {print $3}')"
ED7=$($W task list 2>/dev/null | awk -F'\t' -v id="$D_ID" '$1==id { sub(/^events=/,"",$6); print $6 }')
if [[ "$ED7" =~ ^[0-9]+$ ]] && [ "$ED7" -ge 1 ]; then
  ok "7e 历史任务事件数恢复（$ED7 ≥ 1）"
else
  bad "7e 历史任务事件数未恢复（$ED7）"
fi
$W task spawn led-e --cmd 'echo ledger-hello-45' > "$WORK/lede.txt" 2>&1
E_ID=$(sed -n 's/.*task_spawned id=\([0-9]*\).*/\1/p' "$WORK/lede.txt")
if [[ "$E_ID" =~ ^[0-9]+$ ]] && [ "$E_ID" -gt "$D_ID" ] && [ "$E_ID" -gt "$C_ID" ]; then
  ok "7f 重启后新任务 id 不复用历史 id（$E_ID > $D_ID/$C_ID）"
else
  bad "7f 新任务 id 复用历史 id（新=$E_ID, C=$C_ID, D=$D_ID）"
fi
wait_task_done "$E_ID"
check "7g 新任务 led-e 完成" "exited=y" "$($W task list 2>/dev/null | awk -F'\t' -v id="$E_ID" '$1==id {print $7}')"

$W kill-server > /dev/null 2>&1
echo ""
echo "== 汇总：PASS=$PASS FAIL=$FAIL =="
exit $(( FAIL > 0 ? 1 : 0 ))
