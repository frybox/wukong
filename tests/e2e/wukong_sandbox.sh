#!/usr/bin/env bash
# wukong FR-7 沙箱 e2e（阶段 4，工作计划 line 138/139）：
#   - seccomp 隔离：危险 syscall（unshare）差分探针——同一 python 探针，无沙箱时
#     unshare(CLONE_NEWUSER) 成功并打印 rc=0；--sandbox seccomp 下进程被 SIGSYS
#     击杀、无任何输出（过滤器随 fork/exec 覆盖整棵执行树）；
#   - 资源上限：--mem-limit-mb 128 下 500MB 分配失败（python MemoryError）；
#     --cpu-limit-secs 1 下忙循环被 SIGXCPU 击杀（任务快速收口，cpu_ms≈1s）；
#   - 资源指标（FR-7.4）：cpu_ms/rss_kb/wall_ms/exit 在 task list 可见；运行中
#     exit 列为 "-"，终结后为实例退出码（0=正常完成）；
#   - 显式降级：未知沙箱模式 CLI 报错（exit 2）；沙箱启用/上限告知随 output 事件。
#
# 说明：exit 列为实例（daemon 直接子进程）退出码，非命令退出码；命令侧信号/退出
# 码在事件流可见。daemon 空闲约 2s 自退并清空任务状态——断言须紧跟 spawn 轮询完成。
# 用法: bash wukong_sandbox.sh [wukong 路径]
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
W="${1:-$REPO/zig/zig-out/bin/wukong}"
WORK=$(mktemp -d /tmp/wukong_sandbox_XXXXXX)
PASS=0; FAIL=0
ok()  { PASS=$((PASS+1)); echo "  ok    $1" >&2; }
bad() { FAIL=$((FAIL+1)); echo "  FAIL  $1" >&2; }
check() { # check <desc> <needle> <haystack>
  if [[ "$3" == *"$2"* ]]; then ok "$1"; else bad "$1  (want '$2', got: [$3])"; fi
}
notcheck() { # notcheck <desc> <needle> <haystack>：断言 haystack 不含 needle
  if [[ "$3" != *"$2"* ]]; then ok "$1"; else bad "$1  (不该含 '$2', got: [$3])"; fi
}

cleanup() { "$W" kill-server >/dev/null 2>&1; rm -rf "$WORK"; }
trap cleanup EXIT

# 派生并回显 id：spawn_id <tag> <args...>
spawn_id() {
  local tag="$1"; shift
  local out="$WORK/sp_$tag.txt"
  "$W" task spawn "$tag" "$@" > "$out" 2>&1
  sed -n 's/.*task_spawned id=\([0-9]*\).*/\1/p' "$out"
}
# 等待指定 id 进入 exited（task list 第 7 列 "exited=y"，上限 6s）
wait_task_done() {
  local id="$1"
  for _ in $(seq 1 60); do
    if "$W" task list 2>/dev/null | awk -F'\t' -v id="$id" '$1==id && $7=="exited=y" {f=1} END{exit !f}'; then
      return 0
    fi
    sleep 0.1
  done
  return 1
}
# 取 task list 第 c 列整 token（如 cpu_ms=38 / exit=-）：task_col <id> <c>
task_col() {
  "$W" task list 2>/dev/null | awk -F'\t' -v id="$1" -v c="$2" '$1==id {print $c}'
}
# 取数值列：task_num <id> <c>（去前缀，如 cpu_ms=）
task_num() {
  task_col "$1" "$2" | sed 's/^[a-z_]*=//'
}
task_events() { "$W" task events "$1" 2>/dev/null; }
# 仅取 output 事件行（工具调用行会回显命令文本，干扰结果断言）
task_output() { task_events "$1" | grep ' output ' | sed 's/^#[0-9]* output //'; }

"$W" kill-server >/dev/null 2>&1  # 清场
sleep 0.3

echo "== 1. seccomp 隔离：危险 syscall 差分探针 =="
# 探针：unshare(CLONE_NEWUSER)。无沙箱成功打印 rc=0；沙箱内被 SIGSYS 击杀（无输出）。
PROBE='python3 -c "import ctypes,os; l=ctypes.CDLL(None,use_errno=True); r=l.syscall(272,0x10000000); print(\"rc=%d errno=%d\"%(r,ctypes.get_errno()))"'
P_SB=$(spawn_id psec --sandbox seccomp --cmd "$PROBE") || P_SB=""
if [ -n "$P_SB" ] && wait_task_done "$P_SB"; then ok "1a seccomp 探针收口"; else bad "1a seccomp 探针未收口"; fi
EV=$(task_output "$P_SB")
check "1b 沙箱启用告知随事件" "沙箱已启用：seccomp" "$EV"
notcheck "1c seccomp 阻断生效（探针未打印 rc=）" "rc=" "$EV"
P_PL=$(spawn_id pplain --cmd "$PROBE") || P_PL=""
if [ -n "$P_PL" ] && wait_task_done "$P_PL"; then ok "1d 无沙箱探针收口"; else bad "1d 无沙箱探针未收口"; fi
EV2=$(task_output "$P_PL")
check "1e 无沙箱探针成功（打印 rc=0）" "rc=0" "$EV2"

echo "== 2. 资源上限 =="
# 内存：128MB RLIMIT_AS 下 500MB 分配失败 → MemoryError，ALLOCATED 不出现
M_ID=$(spawn_id memt --sandbox seccomp --mem-limit-mb 128 --cmd "python3 -c \"x=bytearray(1024*1024*500); print('ALLOCATED-500MB')\"") || M_ID=""
if [ -n "$M_ID" ] && wait_task_done "$M_ID"; then ok "2a 内存上限任务收口"; else bad "2a 内存上限任务未收口"; fi
EV=$(task_output "$M_ID")
check "2b 内存上限告知" "内存上限已设（RLIMIT_AS）" "$EV"
check "2c 500MB 分配失败（MemoryError）" "Traceback" "$EV"
notcheck "2d 分配未成功（无 ALLOCATED）" "ALLOCATED-500MB" "$EV"
# CPU：1s RLIMIT_CPU 下忙循环被 SIGXCPU 击杀（快速收口，cpu_ms≈1s）
C_ID=$(spawn_id cput --sandbox seccomp --cpu-limit-secs 1 --cmd "python3 -c 'while True: pass'") || C_ID=""
if [ -n "$C_ID" ] && wait_task_done "$C_ID"; then ok "2e CPU 上限任务收口（忙循环被杀）"; else bad "2e CPU 上限任务未收口"; fi
EV=$(task_output "$C_ID")
check "2f CPU 上限告知" "CPU 上限已设（RLIMIT_CPU）" "$EV"
CPU_MS=$(task_num "$C_ID" 13)
if [ -n "$CPU_MS" ] && [ "$CPU_MS" -ge 500 ]; then ok "2g cpu_ms≈1s 命中上限（cpu_ms=$CPU_MS）"; else bad "2g cpu_ms 异常（=$CPU_MS，want >=500）"; fi

echo "== 3. 资源指标在 task list 可见（FR-7.4）=="
# 已完成任务：cpu_ms/rss_kb/wall_ms/exit 全填充（exit=0 正常完成）
check "3a cpu_ms 列" "cpu_ms=" "$(task_col "$M_ID" 13)"
check "3b rss_kb 列" "rss_kb=" "$(task_col "$M_ID" 14)"
check "3c wall_ms 列" "wall_ms=" "$(task_col "$M_ID" 15)"
check "3d exit=0（正常完成）" "exit=0" "$(task_col "$M_ID" 16)"
# 运行中任务：exit 列为 "-"，wall_ms 已实时累计
R_ID=$(spawn_id rsleep --sandbox seccomp --mem-limit-mb 128 --cpu-limit-secs 60 --cmd "sleep 30") || R_ID=""
STATE=""
for _ in $(seq 1 50); do
  STATE=$(task_col "$R_ID" 3)
  [ "$STATE" = "running" ] && break
  sleep 0.1
done
check "3e 运行中 state=running" "running" "$STATE"
check "3f 运行中 exit 列为 -" "exit=-" "$(task_col "$R_ID" 16)"
check "3g 运行中 wall_ms 已实时累计" "wall_ms=" "$(task_col "$R_ID" 15)"
"$W" task kill "$R_ID" > /dev/null 2>&1
wait_task_done "$R_ID" || bad "3h kill 后收口"
check "3i kill 后 exit 列非 -" "exit=1" "$(task_col "$R_ID" 16)"

echo "== 4. 显式降级 =="
OUT=$("$W" task spawn badmode --sandbox namespace --cmd "echo hi" 2>&1); RC=$?
check "4a 未知模式报错" "未知沙箱模式 namespace" "$OUT"
check "4b 提示支持列表" "支持：seccomp" "$OUT"
[ "$RC" = "2" ] && ok "4c 未知模式 exit 2" || bad "4c 未知模式 exit 2 (got $RC)"
OUT=$("$W" task spawn badmb --mem-limit-mb notanum --cmd "echo hi" 2>&1); RC=$?
[ "$RC" = "2" ] && ok "4d 非法内存值 exit 2" || bad "4d 非法内存值 exit 2 (got $RC)"

echo "== 沙箱 e2e 汇总：PASS=$PASS FAIL=$FAIL =="
exit $(( FAIL > 0 ? 1 : 0 ))
