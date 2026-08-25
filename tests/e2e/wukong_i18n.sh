#!/usr/bin/env bash
# wukong 多语言 e2e（FR-2.5）：断言中/英文案均按文案基座（i18n.zig）输出。
#
# 覆盖：
#   - usage：默认 zh（"用法："/"悟空 agent 外壳"）；`--lang en` 英文（"Usage:"/
#     "Wukong agent shell"）；exit 2；
#   - 会话不存在错误：zh 缺省 / `--lang en` / `WUKONG_LANG=en` / `--lang=en` 四种
#     路径各渲染对应语言，exit 2；
#   - 机器可读输出行（pid=/socket=）跨语言保持稳定（协议表面不进目录）；
#   - TUI 无控制终端：zh / en 各报对应文案、exit 3。
#
# 注意：--lang 为命令词前的全局旗标（`wukong --lang en <command> ...`）。
# 用法: bash wukong_i18n.sh [wukong 路径]
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
W="${1:-$REPO/zig/zig-out/bin/wukong}"
WORK=$(mktemp -d /tmp/wukong_i18n_XXXXXX)
PASS=0; FAIL=0
ok()  { PASS=$((PASS+1)); echo "  ok    $1" >&2; }
bad() { FAIL=$((FAIL+1)); echo "  FAIL  $1" >&2; }
check() { # check <desc> <needle> <haystack>
  if [[ "$3" == *"$2"* ]]; then ok "$1"; else bad "$1  (want '$2', got: [$3])"; fi
}

cleanup() { "$W" kill-server >/dev/null 2>&1; rm -rf "$WORK"; }
trap cleanup EXIT

"$W" kill-server >/dev/null 2>&1  # 清场

# ---- 1. usage 语言 ----
OUT=$("$W" badcmd 2>&1); RC=$?
check "usage zh 标题" "悟空 agent 外壳" "$OUT"
check "usage zh 用法" "用法：" "$OUT"
[ "$RC" = "2" ] && ok "usage zh exit 2" || bad "usage zh exit 2 (got $RC)"

OUT=$("$W" --lang en badcmd 2>&1); RC=$?
check "usage en 标题" "Wukong agent shell" "$OUT"
check "usage en Usage" "Usage:" "$OUT"
[ "$RC" = "2" ] && ok "usage en exit 2" || bad "usage en exit 2 (got $RC)"

# ---- 2. 会话不存在错误（四种语言路径）----
OUT=$("$W" task spawn foo --session nonexistent 2>&1); RC=$?
check "zh 缺省 会话不存在" "wukong：会话不存在" "$OUT"
[ "$RC" = "2" ] && ok "zh 缺省 exit 2" || bad "zh 缺省 exit 2 (got $RC)"

OUT=$("$W" --lang en task spawn foo --session nonexistent 2>&1); RC=$?
check "en 旗标 session not found" "wukong: session not found" "$OUT"
[ "$RC" = "2" ] && ok "en 旗标 exit 2" || bad "en 旗标 exit 2 (got $RC)"

OUT=$(WUKONG_LANG=en "$W" task spawn foo --session nonexistent 2>&1); RC=$?
check "en 环境变量 session not found" "wukong: session not found" "$OUT"
[ "$RC" = "2" ] && ok "en 环境变量 exit 2" || bad "en 环境变量 exit 2 (got $RC)"

OUT=$("$W" --lang=en task spawn foo --session nonexistent 2>&1); RC=$?
check "en --lang= 形式 session not found" "wukong: session not found" "$OUT"
[ "$RC" = "2" ] && ok "en --lang= 形式 exit 2" || bad "en --lang= 形式 exit 2 (got $RC)"

# ---- 3. 机器可读输出行跨语言稳定（不进文案目录）----
OUT=$("$W" --lang en info 2>&1)
check "en info pid= 行" "pid=" "$OUT"
check "en info socket= 行" "socket=" "$OUT"

# ---- 4. TUI 无控制终端：zh / en 各报对应文案、exit 3 ----
"$W" session create i18n_sess >/dev/null 2>&1 || { bad "session create"; exit 1; }
OUT=$("$W" tui i18n_sess < /dev/null 2>&1); RC=$?
check "zh tui 无 tty 需要控制终端" "wukong tui：需要控制终端" "$OUT"
[ "$RC" = "3" ] && ok "zh tui exit 3" || bad "zh tui exit 3 (got $RC)"

OUT=$("$W" --lang en tui i18n_sess < /dev/null 2>&1); RC=$?
check "en tui 无 tty requires a controlling terminal" "wukong tui: requires a controlling terminal" "$OUT"
[ "$RC" = "3" ] && ok "en tui exit 3" || bad "en tui exit 3 (got $RC)"

echo "== i18n e2e 汇总：PASS=$PASS FAIL=$FAIL =="
exit $(( FAIL > 0 ? 1 : 0 ))
