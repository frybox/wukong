#!/usr/bin/env bash
# wukong M2.5 line 102 daemon 生命周期 e2e：client-first 拉起 + 运行目录
# 属性（0700/属本 uid/文件） + XDG 优先与 /tmp 回退 + exit-empty 自动回收。
# 覆盖工作计划 line 102（daemon 生命周期）子项：
#   - exit-empty：client 断开且无任务 → 2s 宽限后 daemon 自行退出；
#   - 运行目录：冷启动时 client 先 ensureRuntimeDir（0700、属本 uid），
#     socket 与锁文件落位于目录内；
#   - XDG 优先：XDG_RUNTIME_DIR 存在 → 用 <XDG>/wukong.sock；
#   - /tmp 回退：XDG 未设 → /tmp/wukong-<euid>/wukong.sock；
#   - 冷启动：运行目录缺失（自定义 XDG / /tmp 回退）仍能自建并拉起 daemon。
# 用法: bash wukong_lifecycle.sh [wukong 路径]
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
W="${1:-$REPO/zig/zig-out/bin/wukong}"
WORK=/tmp/wukong_m25d11_lifecycle
rm -rf "$WORK"; mkdir -p "$WORK"
PASS=0; FAIL=0
ok()  { PASS=$((PASS+1)); echo "  ok    $1" >&2; }
bad() { FAIL=$((FAIL+1)); echo "  FAIL  $1" >&2; }
check() { # check <desc> <needle> <haystack>
  if [[ "$3" == *"$2"* ]]; then ok "$1"; else bad "$1  (want '$2', got: [$3])"; fi
}
# 从 info 输出取 daemon pid（不能用 pgrep：会命中调用方包装进程，须用精确 pid）
info_pid() { sed -n 's/^pid=\([0-9][0-9]*\)$/\1/p' "$1"; }
info_sock() { sed -n 's/^socket=\(.*\)$/\1/p' "$1"; }
# 等待 pid 进程消失（上限 5s）
wait_gone() {
  local pid="$1"
  for _ in $(seq 1 50); do
    if ! kill -0 "$pid" 2>/dev/null; then return 0; fi
    sleep 0.1
  done
  return 1
}
EUID_N=$(id -u)
EUID_NAME=$(id -un)

echo "== 0. 干净起跑（kill 残留 daemon）=="
$W kill-server > /dev/null 2>&1
sleep 1

echo "== 1. exit-empty：client 断开且无任务 → daemon 自行退出 =="
$W info > "$WORK/info1.txt" 2>&1
P1=$(info_pid "$WORK/info1.txt")
if [[ "$P1" =~ ^[0-9]+$ ]]; then
  ok "1a info 返回 daemon pid"
else
  bad "1a info 未返回数字 pid（got: [$P1]）"
fi
if [ -n "$P1" ] && kill -0 "$P1" 2>/dev/null; then
  ok "1b info 后 daemon 存活（退出前窗口）"
else
  bad "1b info 后 daemon 应存活（退出前窗口）"
fi
if wait_gone "$P1"; then
  ok "1c 无客户端后 daemon 在宽限内退出（exit-empty）"
else
  bad "1c 无客户端后 daemon 未退出（exit-empty 失效）"
fi

echo "== 2. 冷启动自建运行目录：0700、属本 uid、socket+锁文件就位 =="
CUSTOM=/tmp/wukong_lifecycle_xdg_$$
rm -rf "$CUSTOM"
XDG_RUNTIME_DIR="$CUSTOM" $W info > "$WORK/info2.txt" 2>&1
RC2=$?
P2=$(info_pid "$WORK/info2.txt")
S2=$(info_sock "$WORK/info2.txt")
check "2a 目录缺失的冷启动成功" "0" "$([ "$RC2" -eq 0 ]; echo $?)"
check "2b socket 落在自定义 XDG 目录" "$CUSTOM/wukong.sock" "$S2"
if [ -d "$CUSTOM" ]; then
  ok "2c 运行目录已创建"
  MODE=$(stat -c '%a' "$CUSTOM")
  OWNER=$(stat -c '%u' "$CUSTOM")
  check "2d 目录权限 0700" "700" "$MODE"
  check "2e 目录属本 uid" "$EUID_N" "$OWNER"
  if [ -S "$CUSTOM/wukong.sock" ]; then ok "2f socket 文件存在（类型 S）"; else bad "2f socket 文件缺失"; fi
  if [ -f "$CUSTOM/wukong.sock.lock" ]; then ok "2g 锁文件存在"; else bad "2g 锁文件缺失"; fi
else
  bad "2c 运行目录未创建"; bad "2d 目录权限 0700 未验证"; bad "2e 目录属主未验证"; bad "2f socket 未验证"; bad "2g 锁文件未验证"
fi
[ -n "$P2" ] && wait_gone "$P2"

echo "== 3. XDG 优先 + /tmp 回退 =="
CUSTOM2=/tmp/wukong_lifecycle_xdg2_$$
rm -rf "$CUSTOM2"
XDG_RUNTIME_DIR="$CUSTOM2" $W info > "$WORK/info3a.txt" 2>&1
check "3a XDG 优先：socket 在 <XDG>/wukong.sock" "$CUSTOM2/wukong.sock" "$(info_sock "$WORK/info3a.txt")"
P3A=$(info_pid "$WORK/info3a.txt")
[ -n "$P3A" ] && wait_gone "$P3A"
env -u XDG_RUNTIME_DIR $W info > "$WORK/info3b.txt" 2>&1
check "3b XDG 未设 → /tmp/wukong-<euid>/wukong.sock" "/tmp/wukong-$EUID_N/wukong.sock" "$(info_sock "$WORK/info3b.txt")"
P3B=$(info_pid "$WORK/info3b.txt")
[ -n "$P3B" ] && wait_gone "$P3B"

echo "== 4. 收尾清理 =="
$W kill-server > /dev/null 2>&1
rm -rf "$WORK"
echo ""
echo "== 汇总：PASS=$PASS FAIL=$FAIL =="
exit $(( FAIL > 0 ? 1 : 0 ))
