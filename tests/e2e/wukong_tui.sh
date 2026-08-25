#!/usr/bin/env bash
# wukong TUI e2e（FR-3）：真实二进制 `wukong tui <会话>` 全屏 attach 验证。
#
# 覆盖：
#   - TUI 在 pty 下启动：进入 alt screen，标题/状态栏渲染，markdown 缓冲流；
#   - 消费 attach 流：会话回放事件（#seq 行）在最终帧可见；
#   - q 分离退出：exit 0；
#   - 无 tty 启动（CI/重定向）→ 报"requires a controlling terminal"、exit 3；
#   - 启动两次捕获 {SCRATCH}/tui_launch.log 断言一致（确定性回放）。
#
# 确定性设计：两次启动必须看到同一份已落账的事件集。任务"echo 三行 + sleep 8"
# 在毫秒级就把 instance_ready/thinking/tool_call/output(#1-#4) 写入会话台账，
# 随后 sleep 8 拖住 daemon（避免 exit-empty 自退）且不产生新事件——两次 2s 的
# TUI 会话都在任务睡眠期间 attach，纯回放同一份 #1-#4，最终渲染帧逐字节一致。
# 无控制终端的 CI/agent 环境里 script 派生的 pty 尺寸为 0x0（vaxis 渲染空帧），
# 故先 stty rows 24 cols 80 固定 80x24。
#
# 注意：daemon 有 exit-empty 自退出（空闲 2s 后自杀）；本脚本靠未完成的任务
# （sleep 8）在两次 TUI 会话期间锁住 daemon。
# 用法: bash wukong_tui.sh [wukong 路径]
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
W="${1:-$REPO/zig/zig-out/bin/wukong}"
SCRATCH="${SCRATCH:-$REPO/.scratch-tui}"
WORK=$(mktemp -d /tmp/wukong_tui_XXXXXX)
mkdir -p "$SCRATCH"
PASS=0; FAIL=0
ok()  { PASS=$((PASS+1)); echo "  ok    $1" >&2; }
bad() { FAIL=$((FAIL+1)); echo "  FAIL  $1" >&2; }
check() { # check <desc> <needle> <haystack>
  if [[ "$3" == *"$2"* ]]; then ok "$1"; else bad "$1  (want '$2', got: [$3])"; fi
}

cleanup() { "$W" kill-server >/dev/null 2>&1; rm -rf "$WORK"; }
trap cleanup EXIT

# ---- 1. 会话准备：新建会话 + 派生任务（事件入历史，供回放）----
"$W" kill-server >/dev/null 2>&1  # 清场：确保干净 daemon
"$W" info >/dev/null 2>&1 || { bad "daemon 拉起"; exit 1; }
"$W" session create tui_test >/dev/null 2>&1 || { bad "session create"; exit 1; }
# 任务：3 行输出立即进台账，随后 sleep 8（锁住 daemon 且覆盖两次 TUI 会话，
# 期间不再产生新事件 → 确定性回放 #1-#4）
"$W" task spawn tui_probe --session tui_test \
  --cmd "echo '报告一'; echo '第二行'; echo '第三行'; sleep 8" \
  >/dev/null 2>&1 || { bad "task spawn"; exit 1; }
sleep 1  # 等 #1-#4 全部落账（instance_ready/thinking/tool_call/output）

# ---- 2. TUI 启动（pty，回放 + 实时，2s 后 q 分离）----
run_tui() { # run_tui <tag> —— 捕获 typescript + 退出码
  local tag="$1"
  ( sleep 2; echo q ) | TERM=xterm-256color script -qec "stty rows 24 cols 80; $W tui tui_test" \
    "$SCRATCH/tui_launch_$tag.typescript" > "$SCRATCH/tui_launch_$tag.log" 2>&1
  echo $?
}

RC1=$(run_tui 1)
RC2=$(run_tui 2)
TS1="$SCRATCH/tui_launch_1.typescript"
TS2="$SCRATCH/tui_launch_2.typescript"

# ---- 3. 断言 ----
check "启动1 exit 0"  "0" "$RC1"
check "启动2 exit 0"  "0" "$RC2"
check "启动1 有标题栏" "wukong TUI" "$(cat "$TS1")"
check "启动1 有事件头" "#1"        "$(cat "$TS1")"
check "启动1 有回放文本" "报告一"   "$(cat "$TS1")"
check "启动1 有状态栏" "LIVE"      "$(cat "$TS1")"
check "启动2 有回放文本" "报告一"   "$(cat "$TS2")"

# 两次启动一致性：同一份已落账事件集（确定性回放）→ 最终渲染帧应逐字节一致。
# 剥掉 script 带时间戳的首/尾行（"Script started/done on ..."）与 vaxis 的
# stderr debug 噪声（非渲染内容），只比较渲染输出。
strip_noise() { sed '1d;$d' "$1" | grep -v '^debug(vaxis): '; }
if diff <(strip_noise "$TS1") <(strip_noise "$TS2") >/dev/null; then
  ok "两次启动渲染一致"
else
  bad "两次启动渲染不一致（diff 见 $SCRATCH/tui_launch.diff）"
  diff <(strip_noise "$TS1") <(strip_noise "$TS2") | head -20 > "$SCRATCH/tui_launch.diff"
fi

# ---- 4. 无 tty：CI/重定向场景应报错 exit 3 而非挂死 ----
RC3=$("$W" tui tui_test < /dev/null > "$WORK/notty.log" 2>&1; echo $?)
check "无 tty exit 3" "3" "$RC3"
check "无 tty 报错"   "requires a controlling terminal" "$(cat "$WORK/notty.log")"

echo "== TUI e2e 汇总：PASS=$PASS FAIL=$FAIL =="
exit $(( FAIL > 0 ? 1 : 0 ))
