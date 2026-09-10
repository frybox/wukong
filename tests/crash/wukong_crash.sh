#!/usr/bin/env bash
# wukong M2.5 ⑧ crash 注入（NFR-3）：daemon SIGKILL / client 崩溃 / 实例崩溃 /
# attach 竞态 / 双 daemon 竞态——验证无 orphan、无状态损坏。
# 覆盖需求 NFR-3 crash 层（docs/需求.md §NFR-3.4）：daemon kill（实例经上行
# EOF / PDEATHSIG 收尾、haomao driver_gone 收尾、直接子进程无 orphan）、
# agent 实例崩溃（daemon 对实例死亡的处置与事件流收口）、client 崩溃 /
# attach 竞态；并发抢拉 daemon 只产生单实例（flock 仲裁）。
# 用法: bash wukong_crash.sh [wukong 路径]
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
W="${1:-$REPO/zig/zig-out/bin/wukong}"
WORK=/tmp/wukong_m25d8_crash
rm -rf "$WORK"; mkdir -p "$WORK"
PASS=0; FAIL=0
ok()  { PASS=$((PASS+1)); echo "  ok    $1"; }
bad() { FAIL=$((FAIL+1)); echo "  FAIL  $1"; }
check() { # check <desc> <needle> <haystack>
  if [[ "$3" == *"$2"* ]]; then ok "$1"; else bad "$1  (want '$2', got: [$3])"; fi
}
# 统计匹配某 -f 模式的进程数（bracket 防 pgrep 自匹配）。
# 注意：模式不能以 '--' 开头（会被 getopt 当作未知长选项而静默失败）。
pcount() { pgrep -f "$1" 2>/dev/null | wc -l; }
# 统计真正在跑的 "sleep <sec>" 命令数：只匹配 argv 首参恰为 sleep 的进程，
# 实例/daemon 自身的 cmdline（含 --cmd=sleep N）不计入。
sleep_count() { ps -eo args= | awk -v d="$1" '$1=="sleep" && $2==d {n++} END{print n+0}'; }
# 等待 pid 进程消失（上限 5s）
wait_gone() {
  local pid="$1"
  for _ in $(seq 1 50); do
    if ! kill -0 "$pid" 2>/dev/null; then return 0; fi
    sleep 0.1
  done
  return 1
}
# 等待 task 进入 exited（task list 第 7 列 "exited=y"，上限 5s）。
# 注意：客户端输出第 7 列为完整串 "exited=y"（带前缀），不能只匹配 "y"。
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
PAT_DAEMON='wukong --internal-daem[o]n'
PAT_INSTANCE='wukong --internal-instanc[e]'
PAT_HAOMAO='wukong --internal-haoma[o]'
# 清理上一轮崩溃测试残留的孤儿命令树（ppid=1 的 sleep 300/360 标记进程）。
# NFR-3 验证无 orphan，环境残留会污染本轮计数，故起跑前先清场。
stale_pids() { ps -eo pid=,ppid=,args= | awk '$2==1 && $3=="sleep" && ($4==300 || $4==360) {print $1}'; }

echo "== 0. 干净起跑（kill 残留 daemon + 清理孤儿标记）+ 保活任务 =="
$W kill-server > /dev/null 2>&1
sleep 1
STALE=$(stale_pids)
[ -n "$STALE" ] && kill -9 $STALE 2>/dev/null
sleep 0.3
check "0z 无残留孤儿命令树" "0" "$(stale_pids | wc -l)"
$W info > "$WORK/info0.txt" 2>&1
PID0=$(sed -n 's/^pid=\([0-9]*\)$/\1/p' "$WORK/info0.txt")
SOCKET=$(sed -n 's/^socket=\(.*\)$/\1/p' "$WORK/info0.txt")
check "0a info 拉起 daemon" "pid=" "$(cat "$WORK/info0.txt")"
check "0b 单 daemon 实例" "1" "$(pcount "$PAT_DAEMON")"
$W task spawn k0 --cmd 'sleep 360' > "$WORK/k0.txt" 2>&1
check "0c 保活任务派生（防 exit-empty）" "task_spawned id=" "$(cat "$WORK/k0.txt")"

echo "== 1. daemon SIGKILL → 实例 PDEATHSIG 收尾、无孤儿、无状态损坏 =="
$W task spawn k1 --cmd 'sleep 300' > "$WORK/k1.txt" 2>&1
K1_ID=$(sed -n 's/.*task_spawned id=\([0-9]*\).*/\1/p' "$WORK/k1.txt")
check "1a 任务 k1 派生" "task_spawned id=" "$(cat "$WORK/k1.txt")"
sleep 1.5 # 等 k0/k1 实例各自起 haomao + bash sleep 树
check "1b 两个实例在跑" "2" "$(pcount "$PAT_INSTANCE")"
check "1c 命令树在跑（sleep 300）" "1" "$(sleep_count 300)"
check "1d 命令树在跑（sleep 360）" "1" "$(sleep_count 360)"
kill -9 "$PID0" # SIGKILL：无任何收尾机会
if wait_gone "$PID0"; then ok "1e daemon SIGKILL 后进程消失"; else bad "1e daemon 仍在"; fi
sleep 5 # 给实例 PDEATHSIG + driver 击杀 haomao 树留时间
check "1f 无孤儿实例" "0" "$(pcount "$PAT_INSTANCE")"
check "1g 无孤儿 haomao" "0" "$(pcount "$PAT_HAOMAO")"
check "1h 无孤儿命令树（sleep 300）" "0" "$(sleep_count 300)"
check "1i 无孤儿命令树（sleep 360）" "0" "$(sleep_count 360)"
# 陈旧 socket 自愈 + 无状态损坏：新 client 自动拉起新 daemon，任务正常执行
$W task spawn rec --cmd 'echo recovery-ok' > "$WORK/rec.txt" 2>&1
check "1j 新 daemon 自动拉起并执行任务" "task_spawned id=" "$(cat "$WORK/rec.txt")"
REC_ID=$(sed -n 's/.*task_spawned id=\([0-9]*\).*/\1/p' "$WORK/rec.txt")
wait_task_done "$REC_ID"
$W task events "$REC_ID" > "$WORK/recev.txt" 2>&1
check "1k 新 daemon 事件流正常（recovery-ok）" "recovery-ok" "$(cat "$WORK/recev.txt")"
$W info > "$WORK/info1.txt" 2>&1
PID1=$(sed -n 's/^pid=\([0-9]*\)$/\1/p' "$WORK/info1.txt")
if [[ -n "$PID0" && -n "$PID1" && "$PID0" != "$PID1" ]]; then
  ok "1l 新 daemon pid 不同（${PID0} → ${PID1}）"
else
  bad "1l 新 daemon pid 异常（${PID0} → ${PID1}）"
fi
$W task spawn k2 --cmd 'sleep 360' > "$WORK/k2.txt" 2>&1
check "1m 新 daemon 保活任务派生" "task_spawned id=" "$(cat "$WORK/k2.txt")"

echo "== 2. client 崩溃：attach 中被 SIGKILL → daemon/任务不受影响 =="
S_EV=$($W session list 2>/dev/null | awk -F'\t' '$1==1 { sub(/^events=/,"",$4); print $4 }')
$W task spawn crash-client --cmd 'sleep 300' > "$WORK/cc.txt" 2>&1
CC_ID=$(sed -n 's/.*task_spawned id=\([0-9]*\).*/\1/p' "$WORK/cc.txt")
check "2a crash-client 派生" "task_spawned id=" "$(cat "$WORK/cc.txt")"
sleep 1
$W attach 1 --since "$S_EV" < <(sleep 30) > "$WORK/att_crash.txt" 2>&1 &
ATT_PID=$!
sleep 2 # 让 attach 建立并进入实时流
kill -9 "$ATT_PID" # client 崩溃：无 detach 帧，socket 直接关闭
if kill -0 "$PID1" 2>/dev/null; then ok "2b daemon 存活"; else bad "2b daemon 死了"; fi
CLINE=$($W task list 2>/dev/null | awk -F'\t' -v id="$CC_ID" '$1==id {print}')
check "2c 任务仍运行（client 崩溃不影响任务）" "running" "$CLINE"
$W task events "$CC_ID" --since 0 > "$WORK/ccev.txt" 2>&1
check "2d 任务台账仍可读" "instance_ready pid=" "$(cat "$WORK/ccev.txt")"
( sleep 2; echo q ) | $W attach 1 --since "$S_EV" > "$WORK/att_ok.txt" 2>&1
check "2e 崩溃后可再 attach 并分离" "detached session=1" "$(cat "$WORK/att_ok.txt")"

echo "== 3. 实例崩溃：SIGKILL 实例 → daemon 收口 + haomao driver_gone 无孤儿 =="
$W task spawn victim --cmd 'sleep 300' > "$WORK/victim.txt" 2>&1
VIC_ID=$(sed -n 's/.*task_spawned id=\([0-9]*\).*/\1/p' "$WORK/victim.txt")
sleep 1.5
# 轮询取实例 pid（等 task list 出现 pid 字段，避免过早快照）
VPID=""
for _ in $(seq 1 50); do
  VPID=$($W task list 2>/dev/null | awk -F'\t' -v id="$VIC_ID" '$1==id { sub(/^pid=/,"",$5); print $5 }')
  [[ -n "$VPID" && "$VPID" =~ ^[0-9]+$ ]] && break
  sleep 0.1
done
if [[ -n "$VPID" && "$VPID" =~ ^[0-9]+$ ]]; then
  ok "3a 实例 pid 可获（$VPID）"
else
  bad "3a 实例 pid 缺失（$VPID）"
fi
check "3b 命令树在跑（sleep 300，victim + 上节 crash-client）" "2" "$(sleep_count 300)"
if [[ "$VPID" =~ ^[0-9]+$ ]]; then
  kill -9 "$VPID" # 实例崩溃：无 instance_exit，上行 EOF
fi
if wait_task_done "$VIC_ID"; then ok "3c daemon 收口任务（exited）"; else
  bad "3c 任务未收口"
  echo "  (diagnostic: task list 快照如下)"
  $W task list 2>/dev/null | head -10 | sed 's/^/    /'
fi
for _ in $(seq 1 50); do
  [ "$(sleep_count 300)" -le 1 ] && break
  sleep 0.1
done
check "3d haomao driver_gone 击杀 victim 命令树（剩 crash-client 的 1 个）" "1" "$(sleep_count 300)"
if kill -0 "$PID1" 2>/dev/null; then ok "3e daemon 存活"; else bad "3e daemon 死了"; fi

echo "== 4. attach 竞态：多 client 并发 + 一 client 中途崩溃 =="
S_EV4=$($W session list 2>/dev/null | awk -F'\t' '$1==1 { sub(/^events=/,"",$4); print $4 }')
$W task spawn ticker --cmd 'for i in 1 2 3 4; do echo race-$i; sleep 0.4; done' > "$WORK/ticker.txt" 2>&1
$W attach 1 --since "$S_EV4" < <(sleep 30) > "$WORK/attA.txt" 2>&1 &
PA=$!
( sleep 4; echo q ) | $W attach 1 --since "$S_EV4" > "$WORK/attB.txt" 2>&1 &
PB=$!
( sleep 4; echo q ) | $W attach 1 --since "$S_EV4" > "$WORK/attC.txt" 2>&1 &
PC=$!
sleep 1.5
kill -9 "$PA" # 一 client 中途崩溃
wait "$PB"; wait "$PC"
check "4a 存活 client B 看到全部 race 事件" "race-4" "$(cat "$WORK/attB.txt")"
check "4b 存活 client C 看到全部 race 事件" "race-4" "$(cat "$WORK/attC.txt")"
grep '^#' "$WORK/attB.txt" > "$WORK/evB.txt"
grep '^#' "$WORK/attC.txt" > "$WORK/evC.txt"
if diff -q "$WORK/evB.txt" "$WORK/evC.txt" >/dev/null 2>&1; then
  ok "4c 双 client 事件流逐条一致（$(wc -l < "$WORK/evB.txt") 行）"
else
  bad "4c 双 client 事件流不一致"
  diff "$WORK/evB.txt" "$WORK/evC.txt" | head
fi
LASTB=$(grep '^#' "$WORK/attB.txt" | tail -1)
check "4d B 以 instance_exit 收尾" "instance_exit" "$LASTB"
check "4e B/C 正常分离" "detached session=1" "$(cat "$WORK/attB.txt")"
if kill -0 "$PID1" 2>/dev/null; then ok "4f daemon 存活"; else bad "4f daemon 死了"; fi
( sleep 1; echo q ) | $W attach 1 --since "$S_EV4" > "$WORK/attD.txt" 2>&1
check "4g 竞态后可再 attach 并分离" "detached session=1" "$(cat "$WORK/attD.txt")"

echo "== 5. 双 daemon 竞态：并发抢拉只产生单实例 =="
$W kill-server > /dev/null 2>&1
sleep 3
check "5a 无残留 daemon" "0" "$(pcount "$PAT_DAEMON")"
for i in $(seq 1 10); do
  $W info > "$WORK/race_$i.txt" 2>&1 &
done
wait
# 立即保活，防新 daemon exit-empty
$W task spawn race-hold --cmd 'sleep 360' > "$WORK/racehold.txt" 2>&1
check "5b 竞态后 daemon 可执行任务" "task_spawned id=" "$(cat "$WORK/racehold.txt")"
PIDS=""
for i in $(seq 1 10); do
  p=$(sed -n 's/^pid=\([0-9]*\)$/\1/p' "$WORK/race_$i.txt")
  PIDS="$PIDS $p"
done
UNIQ=$(echo "$PIDS" | tr ' ' '\n' | sed '/^$/d' | sort -u | wc -l)
check "5c 10 并发都连到同一 daemon" "1" "$UNIQ"
check "5d 只产生一个 daemon 进程" "1" "$(pcount "$PAT_DAEMON")"

$W kill-server > /dev/null 2>&1
echo ""
echo "== 汇总：PASS=$PASS FAIL=$FAIL =="
exit $(( FAIL > 0 ? 1 : 0 ))
