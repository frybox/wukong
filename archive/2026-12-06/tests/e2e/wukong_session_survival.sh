#!/usr/bin/env bash
# wukong FR-9.4 会话驻留（client 侧）e2e：client 可随时 detach / 退出 / 崩溃，
# session 与执行中任务不受影响；多 client 可并发 attach 同一 session。
# 覆盖：
#   - attach 后 detach（stdin q）→ 会话仍在、执行中任务不受影响、继续完成；
#   - attach 后 SIGKILL 崩溃 → 会话仍在、任务不受影响、继续完成；
#   - 多 client 并发 attach 同一会话 → 各自回放/实时互不干扰；
#   - 全程 session 事件计数只增不减（client 断开不产生/丢失事件）。
# 与 wukong_ledger.sh（daemon 重启恢复）互补：本脚本专测 client 生命周期。
# 用法: bash wukong_session_survival.sh [wukong]
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
W="${1:-$REPO/zig-out/bin/wukong}"
WORK=/tmp/wukong_session_survival
RT_DIR="${XDG_RUNTIME_DIR:-/tmp/wukong-$(id -u)}"
LEDGER="$RT_DIR/ledger.jsonl"
rm -rf "$WORK"; mkdir -p "$WORK"
PASS=0; FAIL=0
ok()  { PASS=$((PASS+1)); echo "  ok    $1" >&2; }
bad() { FAIL=$((FAIL+1)); echo "  FAIL  $1" >&2; }
check() { if [[ "$3" == *"$2"* ]]; then ok "$1"; else bad "$1  (want '$2', got: [$3])"; fi; }
wait_task_done() {
  local id="$1"
  for _ in $(seq 1 100); do
    if $W task list 2>/dev/null | awk -F'\t' -v id="$id" '$1==id && $7=="exited=y" {f=1} END{exit !f}'; then
      return 0
    fi
    sleep 0.2
  done
  return 1
}
task_state() { # task list 第 3 列状态
  local id="$1"
  $W task list 2>/dev/null | awk -F'\t' -v id="$id" '$1==id {print $3}'
}
sess_events() { $W session list 2>/dev/null | awk -F'\t' '$1==1 { sub(/^events=/,"",$4); print $4 }'; }

echo "== 0. 清场 =="
$W kill-server > /dev/null 2>&1
sleep 1
$W info > "$WORK/info0.txt" 2>&1
check "0a daemon 拉起" "pid=" "$(cat "$WORK/info0.txt")"

echo "== 1. 派生长任务（sleep 6）=="
$W task spawn surv-a --cmd 'echo surv-start; sleep 6; echo surv-end' > "$WORK/spa.txt" 2>&1
A_ID=$(sed -n 's/.*task_spawned id=\([0-9]*\).*/\1/p' "$WORK/spa.txt")
check "1a 任务 surv-a 派生" "task_spawned id=" "$(cat "$WORK/spa.txt")"
sleep 1
check "1b 任务执行中（非 done）" "running" "$(task_state "$A_ID")"
EA0=$(sess_events)

echo "== 2. attach 后 detach（stdin q）→ 会话与任务不受影响 =="
( sleep 1; echo q ) | $W attach 1 > "$WORK/att1.txt" 2>&1
check "2a attach 正常分离" "detached session=1" "$(cat "$WORK/att1.txt")"
check "2b detach 后任务仍在执行" "running" "$(task_state "$A_ID")"
check "2c detach 后会话仍在" "1	default" "$($W session list 2>/dev/null)"

echo "== 3. attach 后 SIGKILL 崩溃 → 会话与任务不受影响 =="
$W attach 1 > "$WORK/att2.txt" 2>&1 &
APID=$!
sleep 1
kill -9 "$APID" 2>/dev/null
wait "$APID" 2>/dev/null
check "3a 崩溃后任务仍在执行" "running" "$(task_state "$A_ID")"
check "3b 崩溃后会话仍在" "1	default" "$($W session list 2>/dev/null)"

echo "== 4. 多 client 并发 attach 同一会话（互不干扰）=="
$W attach 1 > "$WORK/conc1.txt" 2>&1 &
C1=$!
$W attach 1 > "$WORK/conc2.txt" 2>&1 &
C2=$!
sleep 2
kill "$C1" "$C2" 2>/dev/null
wait "$C1" "$C2" 2>/dev/null
check "4a 并发 client 1 收到任务事件" "surv-start" "$(cat "$WORK/conc1.txt")"
check "4b 并发 client 2 收到任务事件" "surv-start" "$(cat "$WORK/conc2.txt")"

echo "== 5. 任务自然完成（surv-start/surv-end 事件齐全）=="
wait_task_done "$A_ID"
check "5a 任务完成" "done" "$(task_state "$A_ID")"
$W task events "$A_ID" > "$WORK/ev_a.txt" 2>&1
check "5b 事件含 surv-start" "surv-start" "$(cat "$WORK/ev_a.txt")"
check "5c 事件含 surv-end" "surv-end" "$(cat "$WORK/ev_a.txt")"
EA1=$(sess_events)
if [[ "$EA1" =~ ^[0-9]+$ ]] && [[ "$EA0" =~ ^[0-9]+$ ]] && [ "$EA1" -ge "$EA0" ]; then
  ok "5d 会话事件只增不减（$EA0 → $EA1）"
else
  bad "5d 会话事件数异常（$EA0 → $EA1）"
fi

echo "== 6. kill-server + 重启：会话/任务跨重启仍在（与 ledger 互补验证）=="
$W kill-server > /dev/null 2>&1
sleep 1
$W info > "$WORK/info1.txt" 2>&1
check "6a 重启拉起" "pid=" "$(cat "$WORK/info1.txt")"
check "6b 重启后会话仍在" "1	default" "$($W session list 2>/dev/null)"
check "6c 重启后任务 surv-a 可查（done）" "done" "$($W task list 2>/dev/null | awk -F'\t' -v id="$A_ID" '$1==id {print $3}')"
( sleep 1; echo q ) | $W attach 1 --since 0 > "$WORK/att3.txt" 2>&1
check "6d 重启后回放含 surv-start" "surv-start" "$(cat "$WORK/att3.txt")"
check "6e 回放含 surv-end" "surv-end" "$(cat "$WORK/att3.txt")"

$W kill-server > /dev/null 2>&1
echo ""
echo "== 汇总：PASS=$PASS FAIL=$FAIL =="
rm -rf "$WORK"
exit $(( FAIL > 0 ? 1 : 0 ))
