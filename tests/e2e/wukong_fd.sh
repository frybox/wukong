#!/usr/bin/env bash
# wukong M5 继承 fd 收敛：实例上行 fd 重设 CLOEXEC 后不再泄入命令执行树。
# 覆盖：命令执行树无 socket fd（上行 fd 是实例唯一 socket，泄入 → 探测 1，
# 修复后 → 0）；正常任务回归；实例 SIGKILL 后上行 EOF 即时（任务在命令树
# 存活时即收敛 drained，不依赖后代进程逐个退场）。
# 用法: bash wukong_fd.sh [wukong 路径]
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
W="${1:-$REPO/zig/zig-out/bin/wukong}"
WORK=/tmp/wukong_m5_fd
rm -rf "$WORK"; mkdir -p "$WORK"
PASS=0; FAIL=0
ok()  { PASS=$((PASS+1)); echo "  ok    $1"; }
bad() { FAIL=$((FAIL+1)); echo "  FAIL  $1"; }
check() { # check <desc> <needle> <haystack>
  if [[ "$3" == *"$2"* ]]; then ok "$1"; else bad "$1  (want '$2', got: [$3])"; fi
}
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
# 取任务 output 事件文本（去 "#N output " 前缀，取末条）。
task_output() { $W task events "$1" 2>/dev/null | sed -n 's/^#[0-9]* output //p' | tail -1; }
# 等待任务 drained（第 8 列，上限 ms/100）。
wait_drained() {
  local id="$1"; local cap="${2:-10}"
  for _ in $(seq 1 "$cap"); do
    if $W task list 2>/dev/null | awk -F'\t' -v id="$id" '$1==id && $8=="drained=y" {f=1} END{exit !f}'; then
      return 0
    fi
    sleep 0.1
  done
  return 1
}

echo "== 0. 清场 =="
$W kill-server > /dev/null 2>&1
sleep 1

echo "== 1. 命令执行树不继承上行 fd =="
$W task spawn fdprobe --cmd 'ls -l /proc/self/fd/ 2>/dev/null | grep -c socket' > "$WORK/probe.txt" 2>&1
PID=$(sed -n 's/.*task_spawned id=\([0-9]*\).*/\1/p' "$WORK/probe.txt")
check "1a 探测任务派生" "task_spawned id=" "$(cat "$WORK/probe.txt")"
wait_task_done "$PID"
check "1b 探测任务完成" "exited=y" "$($W task list 2>/dev/null | awk -F'\t' -v id="$PID" '$1==id {print $7}')"
check "1c 命令树无继承 socket fd（0 = 未泄漏）" "0" "$(task_output "$PID")"

echo "== 2. 正常任务回归 =="
$W task spawn regress --cmd 'echo fd-hygiene-ok' > "$WORK/reg.txt" 2>&1
RID=$(sed -n 's/.*task_spawned id=\([0-9]*\).*/\1/p' "$WORK/reg.txt")
wait_task_done "$RID"
check "2a 回归任务完成" "exited=y" "$($W task list 2>/dev/null | awk -F'\t' -v id="$RID" '$1==id {print $7}')"
check "2b 输出正常" "fd-hygiene-ok" "$(task_output "$RID")"
check "2c instance_exit code=0" "instance_exit code=0" "$($W task events "$RID" 2>/dev/null | tail -1)"

echo "== 3. 实例 SIGKILL → 上行 EOF 即时收敛（命令树存活时不卡 drained） =="
$W task spawn sleeper --cmd 'sleep 300' > "$WORK/slp.txt" 2>&1
SID=$(sed -n 's/.*task_spawned id=\([0-9]*\).*/\1/p' "$WORK/slp.txt")
sleep 1.5
VPID=""
for _ in $(seq 1 50); do
  VPID=$($W task list 2>/dev/null | awk -F'\t' -v id="$SID" '$1==id { sub(/^pid=/,"",$5); print $5 }')
  [[ -n "$VPID" && "$VPID" =~ ^[0-9]+$ ]] && break
  sleep 0.1
done
if [[ -n "$VPID" && "$VPID" =~ ^[0-9]+$ ]]; then
  ok "3a 实例 pid 可获（$VPID）"
else
  bad "3a 实例 pid 缺失（$VPID）"
fi
kill -9 "$VPID" 2>/dev/null || true
# 1s 内收敛 drained：实例死亡 → 上行 EOF 即时（fd 不再被 sleep 树持有）。
# 修复前此窗口任务会停在 exited=y/drained=n，直到 haomao driver_gone 杀树。
if wait_drained "$SID" 10; then
  ok "3b 实例死亡后任务 1s 内收敛（drained=y）"
else
  bad "3b 任务未即时收敛（drained 卡住）"
  $W task list 2>/dev/null | awk -F'\t' -v id="$SID" '$1==id' | sed 's/^/    /'
fi
# 清场：等 driver_gone 击杀 sleep 树（兜底强杀）。
for _ in $(seq 1 50); do
  [ "$(ps -eo args= | awk '$1=="sleep" && $2=="300" {n++} END{print n+0}')" -eq 0 ] && break
  sleep 0.1
done
pkill -9 -f 'sleep 300' 2>/dev/null || true
sleep 0.3

$W kill-server > /dev/null 2>&1
echo ""
echo "== 汇总：PASS=$PASS FAIL=$FAIL =="
exit $(( FAIL > 0 ? 1 : 0 ))
