#!/usr/bin/env bash
# wukong M2.5 ⑨ bench（NFR-1）——四项量测：
#   B0 可执行文件体积（NFR-1：软量测，不挡发布；2026-09-02 起原 haomao ≤1MB 发布门废止，见产品方向 6.8）
#   B1 daemon 自动拉起延迟：冷启动 → ready（首 session ready）/ 热启动 /
#      冷启动 → 首任务派发
#   B2 直接 fork vs haomao JSONL 托管往返延迟（快路径启用依据，wukong-bench）
#     + 系统级 warm spawn→done 对照（含实例 200ms 事件节拍，仅观测）
#   B3 多任务并发下 daemon RSS / FD 增长（含清理后 FD 回落 = 无泄漏检查）
# 缺省先构建 ReleaseFast 前缀树 zig-out-bench（不动 zig-out/bin 的 Debug
# 产物）；传 --bin-dir=DIR 复用既有构建。
# 用法: bash wukong_bench.sh [--bin-dir=DIR]
# 退出码 0 = 全部量测完成且过基线。
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
ZIG="${ZIG:-/home/jzjian/software/zig-x86_64-linux-0.16.0/zig}"
WORK=/tmp/wukong_m25d9_bench
rm -rf "$WORK"; mkdir -p "$WORK"
PASS=0; FAIL=0
ok()  { PASS=$((PASS+1)); echo "  ok    $1"; }
bad() { FAIL=$((FAIL+1)); echo "  FAIL  $1"; }

# ---- 二进制定位 ----
BIN_DIR=""
for a in "$@"; do
  case "$a" in
    --bin-dir=*) BIN_DIR="${a#--bin-dir=}" ;;
  esac
done
if [ -z "$BIN_DIR" ]; then
  BIN_DIR="$REPO/zig-out-bench"
  STRIP_DIR="$REPO/zig-out-bench-strip"
  if [ ! -x "$BIN_DIR/bin/wukong-bench" ]; then
    echo ">> 构建 ReleaseFast 前缀树 → $BIN_DIR ..."
    # wukong-bench 是测试件，不随 `zig build` 安装（2026-10 整理）：
    # 同一前缀树内显式再跑 build-bench。
    ( cd "$REPO" && "$ZIG" build -Doptimize=ReleaseFast -p zig-out-bench && \
      "$ZIG" build -Doptimize=ReleaseFast -p zig-out-bench build-bench ) || { echo "构建失败"; exit 1; }
  fi
  if [ ! -x "$STRIP_DIR/bin/wukong" ]; then
    echo ">> 构建 ReleaseFast+strip 前缀树（体积量测）→ $STRIP_DIR ..."
    ( cd "$REPO" && "$ZIG" build -Doptimize=ReleaseFast -Dstrip=true -p zig-out-bench-strip ) || { echo "构建失败"; exit 1; }
  fi
  STRIP_WUKONG="$STRIP_DIR/bin/wukong"
fi
W="$BIN_DIR/bin/wukong"
BENCH_BIN="$BIN_DIR/bin/wukong-bench"
# 2026-09-09 起 haomao 并入单一 wukong（产品方向 6.8）：无独立 haomao 二进制，
# B2 的 haomao JSONL 托管经 wukong-bench 内部 spawn `wukong --internal-haomao`。

# ---- helpers ----
PAT_DAEMON='wukong --internal-daem[o]n'
pcount() { pgrep -f "$1" 2>/dev/null | wc -l; }
daemon_pid() { pgrep -f "$PAT_DAEMON" 2>/dev/null | head -1; }
ns() { date +%s%N; }
median() { sort -n | awk '{a[NR]=$1} END{if(NR%2)print a[(NR+1)/2]; else print (a[NR/2]+a[NR/2+1])/2}'; }
mean()   { awk '{s+=$1;n++} END{if(n)print s/n}'; }

wait_daemon_gone() { # 上限 5s
  for _ in $(seq 1 50); do
    [ -z "$(daemon_pid)" ] && return 0
    sleep 0.1
  done
  return 1
}
# 等 task exited（task list 第 7 列完整串 "exited=y"）；上限 5s
wait_task_done() {
  local id="$1"
  for _ in $(seq 1 500); do
    if $W task list 2>/dev/null | awk -F'\t' -v id="$id" '$1==id && $7=="exited=y" {f=1} END{exit !f}'; then
      return 0
    fi
    sleep 0.01
  done
  return 1
}
# 等无 running 任务；上限 15s
wait_all_done() {
  for _ in $(seq 1 300); do
    local n
    n=$($W task list 2>/dev/null | awk -F'\t' '$3=="running"' | wc -l)
    [ "$n" -eq 0 ] && return 0
    sleep 0.05
  done
  return 1
}
rss_kb() { awk '/VmRSS/{print $2}' "/proc/$1/status" 2>/dev/null || echo 0; }
fd_count() { ls "/proc/$1/fd" 2>/dev/null | wc -l; }

cleanup() { "$W" kill-server >/dev/null 2>&1; }
trap cleanup EXIT

# ============================================================
echo "== B0. 可执行文件体积（ReleaseFast）=="
# 2026-09-09 起 haomao 并入单一 wukong 可执行（产品方向 6.8 修订）：
# 独立 haomao 产物不再安装，B0 以单一 wukong 本体体积量测（含 haomao 角色入口）。
for f in "$W" "$BENCH_BIN"; do
  [ -x "$f" ] && stat -c '  %n  %s bytes' "$f"
done
if [ -n "${STRIP_WUKONG:-}" ] && [ -x "$STRIP_WUKONG" ]; then
  echo "  (strip) ${STRIP_WUKONG##*/}: $(stat -c %s "$STRIP_WUKONG") bytes"
  if [ "$(stat -c %s "$STRIP_WUKONG")" -le 1048576 ]; then
    ok "B0 wukong strip 后 ≤1MB（软量测参考值，2026-09-09 起单二进制口径）"
  else
    echo "  注意: wukong strip 后 $(stat -c %s "$STRIP_WUKONG") bytes > 1MB 参考值（软指标，触发 review、不挡发布）"
  fi
else
  echo "  （未提供 strip 树，跳过体积量测）"
fi
echo

# ============================================================
echo "== B1. daemon 自动拉起延迟 =="
cleanup; wait_daemon_gone

COLD_S=(); WARM_S=(); COLD_TASK_S=()
# 冷启动 → ready：无 daemon 时 wukong info（client fork+exec + 拉起 + 握手 + 首 session ready）
for _ in $(seq 1 7); do
  "$W" kill-server >/dev/null 2>&1
  wait_daemon_gone
  local_t0=$(ns)
  "$W" info >/dev/null 2>&1
  local_t1=$(ns)
  COLD_S+=($(( (local_t1 - local_t0) / 1000 )))
done
# 热启动 → ready：daemon 已在跑时 wukong info（纯 IPC 往返）
for _ in $(seq 1 7); do
  local_t0=$(ns)
  "$W" info >/dev/null 2>&1
  local_t1=$(ns)
  WARM_S+=($(( (local_t1 - local_t0) / 1000 )))
done
# 冷启动 → 首任务派发：无 daemon 时 task spawn 到 task_spawned 响应
for _ in $(seq 1 5); do
  "$W" kill-server >/dev/null 2>&1
  wait_daemon_gone
  local_t0=$(ns)
  local_out=$("$W" task spawn bench-cold --cmd true 2>&1)
  local_t1=$(ns)
  COLD_TASK_S+=($(( (local_t1 - local_t0) / 1000 )))
  local_id=$(printf '%s' "$local_out" | sed -n 's/.*task_spawned id=\([0-9]*\).*/\1/p')
  [ -n "$local_id" ] && wait_task_done "$local_id"
done

cold_med=$(printf '%s\n' "${COLD_S[@]}" | median)
warm_med=$(printf '%s\n' "${WARM_S[@]}" | median)
ct_med=$(printf '%s\n' "${COLD_TASK_S[@]}" | median)
printf '  冷启动 → ready      median=%.2f ms  (%d 次)\n' "$(echo "$cold_med/1000" | bc -l)" "${#COLD_S[@]}"
printf '  热启动 → ready      median=%.2f ms\n' "$(echo "$warm_med/1000" | bc -l)"
printf '  冷启动 → 首任务派发 median=%.2f ms\n' "$(echo "$ct_med/1000" | bc -l)"
[ "$(echo "$cold_med < 500000" | bc)" = "1" ] && ok "B1 冷启动 < 500ms" || bad "B1 冷启动 ${cold_med}us ≥ 500ms"
[ "$(echo "$warm_med < 50000" | bc)" = "1" ] && ok "B1 热启动 < 50ms" || bad "B1 热启动 ${warm_med}us ≥ 50ms"
echo

# ============================================================
echo "== B2a. 直接 fork vs haomao JSONL 托管（实例级，快路径启用依据）=="
"$BENCH_BIN" --iters=500
echo

echo "== B2b. 系统级 warm spawn→done（含实例 200ms 事件节拍，仅观测）=="
SYS_S=()
for _ in $(seq 1 7); do
  local_t0=$(ns)
  local_out=$("$W" task spawn bench-sys --cmd true 2>&1)
  local_id=$(printf '%s' "$local_out" | sed -n 's/.*task_spawned id=\([0-9]*\).*/\1/p')
  wait_task_done "$local_id"
  local_t1=$(ns)
  SYS_S+=($(( (local_t1 - local_t0) / 1000 )))
done
sys_med=$(printf '%s\n' "${SYS_S[@]}" | median)
printf '  warm spawn→done median=%.2f ms（实例 4×200ms 事件节拍占大头）\n' "$(echo "$sys_med/1000" | bc -l)"
echo

# ============================================================
echo "== B3. 并发任务下 daemon RSS / FD 增长 =="
cleanup; wait_daemon_gone
"$W" info >/dev/null 2>&1
DPID=$(daemon_pid)
[ -n "$DPID" ] && ok "B3 daemon 就绪（pid=$DPID）" || bad "B3 daemon 未就绪"
echo "  daemon pid=$DPID"
base_rss=$(rss_kb "$DPID"); base_fd=$(fd_count "$DPID")
printf '  tasks=0   rss=%6d kB  fds=%3d   (基线)\n' "$base_rss" "$base_fd"

prev=0
for K in 1 10 25 50; do
  for i in $(seq $((prev + 1)) "$K"); do
    "$W" task spawn "b3-$i" --cmd 'sleep 120' >/dev/null 2>&1
  done
  prev=$K
  # 等全部实例起树（instance_ready 已出，任务进入 running）
  sleep 1
  rss=$(rss_kb "$DPID"); fd=$(fd_count "$DPID")
  printf '  tasks=%-3d rss=%6d kB  fds=%3d\n' "$K" "$rss" "$fd"
done
[ "$(fd_count "$DPID")" -lt 1000 ] && ok "B3 50 并发 fds < 1000" || bad "B3 fds=$(fd_count "$DPID") ≥ 1000"

# 清理：task kill 全部并发任务 → 等全部 finalize → 测 FD/RSS 回落（无泄漏检查）
ids=$($W task list 2>/dev/null | awk -F'\t' '$3=="running" {print $1}')
for id in $ids; do "$W" task kill "$id" >/dev/null 2>&1; done
wait_all_done
sleep 0.5
aft_rss=$(rss_kb "$DPID"); aft_fd=$(fd_count "$DPID")
printf '  清理后   rss=%6d kB  fds=%3d   (对照基线 tasks=0)\n' "$aft_rss" "$aft_fd"
if [ "$aft_fd" -le $((base_fd + 10)) ]; then
  ok "B3 清理后 fds 回落（无 FD 泄漏）"
else
  bad "B3 fds 未回落：基线 $base_fd → 清理后 $aft_fd"
fi
if [ "$aft_rss" -le $((base_rss + 20000)) ]; then
  ok "B3 清理后 rss 增长有界（台账保留）"
else
  bad "B3 rss 增长超界：基线 ${base_rss}kB → 清理后 ${aft_rss}kB"
fi
echo

# ============================================================
echo "== 汇总 =="
echo "  PASS=$PASS FAIL=$FAIL"
[ "$FAIL" -eq 0 ] && echo "  全部量测完成且过基线。"
exit $(( FAIL > 0 ? 1 : 0 ))
