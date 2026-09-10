#!/usr/bin/env bash
# haomao PTY 语义 e2e（FR-5.2）：execute 帧带 pty 字段 → slave 作子进程
# 0/1/2（isatty 成立），master 桥接流式 stdin / resize / 合并输出。
# 覆盖：
#   - pty 任务：三流 isatty + 初始尺寸（stty size）+ 流式 stdin + resize
#     动态生效（子进程 stty size 读到新值）+ 正常退出；
#   - 非 pty 任务收到 stdin/resize → error(unsupported_feature)；
#   - pty 任务 stdin/resize id 不匹配 → error(out_of_order)；
#   - 无活动任务收 stdin → error(out_of_order)。
# 驱动方式：双 O_RDWR fifo 分离请求/响应路径（单 fifo 会因未读输出
# 被 haomao 当请求吃掉，协议错乱）。
# 用法: bash haomao_pty.sh [haomao 路径]
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
# 2026-09-09 起 haomao 并入单一 wukong 可执行（产品方向 6.8 修订）：
# 缺省入口 = wukong --internal-haomao（运行时真实路径）；
# 显式传参时把 $@ 整体视为命令（如独立 haomao 二进制路径，作对照）。
if [ -n "${1:-}" ]; then H=("$@"); else H=("$REPO/zig/zig-out/bin/wukong" "--internal-haomao"); fi
WORK=$(mktemp -d /tmp/wukong_pty_XXXXXX)
PASS=0; FAIL=0
ok()  { PASS=$((PASS+1)); echo "  ok    $1" >&2; }
bad() { FAIL=$((FAIL+1)); echo "  FAIL  $1" >&2; }
check() { # check <desc> <needle> <haystack>
  if [[ "$3" == *"$2"* ]]; then ok "$1"; else bad "$1  (want '$2', got: [$3])"; fi
}

# ---- 拉起 haomao：fd 7 = 请求(写)，fd 8 = 响应(读) ----
FIFO_IN="$WORK/in.fifo"; FIFO_OUT="$WORK/out.fifo"
mkfifo "$FIFO_IN" "$FIFO_OUT"
exec 7<>"$FIFO_IN"   # O_RDWR 打开不阻塞；写请求
exec 8<>"$FIFO_OUT"  # 读响应
"${H[@]}" <&7 >&8 2>"$WORK/haomao.err" &
H_PID=$!
cleanup() {
  kill "$H_PID" 2>/dev/null
  wait "$H_PID" 2>/dev/null
  exec 7>&- 8>&-
  rm -rf "$WORK"
}
trap cleanup EXIT

# 发一帧（请求行）
send() { echo "  >> $1" >&2; printf '%s\n' "$1" >&7; }

# 读到某个 type 的帧（跳过其他帧），输出该帧全文；10s 超时。
wait_type() {
  local want="$1" line
  for _ in $(seq 1 100); do
    if ! read -t 0.1 -r line <&8; then continue; fi
    echo "  << $line" >&2
    if [[ "$line" == *"\"type\":\"$want\""* ]]; then
      echo "$line"; return 0
    fi
  done
  echo ""; return 1
}

# 读到任一帧（等输出，10s 超时）
wait_any() {
  local line
  for _ in $(seq 1 100); do
    if read -t 0.1 -r line <&8; then
      echo "  << $line" >&2
      echo "$line"; return 0
    fi
  done
  echo ""; return 1
}

echo "== 1. 握手 =="
send '{"type":"hello","protocol_version":1}'
R=$(wait_type hello_ok)
check "1a hello_ok" '"type":"hello_ok"' "$R"

# 子进程脚本：报三流 isatty + 初始尺寸 → READY；按行回显；size 命令报新尺寸；quit 退出。
# 注意：isatty 检查不得用 $( ) 命令替换（其 stdout 是捕获管道，恒非 tty）。
CHILD='if [ -t 0 ];then t0=yes;else t0=no;fi;if [ -t 1 ];then t1=yes;else t1=no;fi;if [ -t 2 ];then t2=yes;else t2=no;fi;printf "tty:%s:%s:%s\n" "$t0" "$t1" "$t2";stty size;echo READY;while read -r l;do [ "$l" = quit ]&&break;[ "$l" = size ]&&{ stty size;continue; };echo "echo:$l";done;echo DONE'
# 以 JSON 转义嵌入 argv（用 python3 生成 execute 帧，避免手写转义出错）
EXE=$(python3 - "$CHILD" <<'PYEOF'
import json,sys
child=sys.argv[1]
print(json.dumps({"type":"execute","id":1,"argv":["sh","-c",child],"pty":{"cols":80,"rows":24}},separators=(",",":")))
PYEOF
)

echo "== 2. pty 任务：isatty + 初始尺寸 + 流式 stdin + resize =="
send "$EXE"
R=$(wait_type started)
check "2a started" '"type":"started"' "$R"

# 等 READY（期间已收 tty:yes:yes:yes 与初始 stty size "24 80"）
ALL=""
for _ in $(seq 1 100); do
  R=$(wait_any) || break
  ALL+="$R"$'\n'
  [[ "$R" == *"READY"* ]] && break
done
check "2b 三流 isatty" "tty:yes:yes:yes" "$ALL"
check "2c 初始尺寸 24 80（rows cols）" "24 80" "$ALL"

# 流式 stdin：子进程回显
send '{"type":"stdin","id":1,"data":"hello-pty\n"}'
R=""
for _ in $(seq 1 100); do
  R=$(wait_any) || break
  [[ "$R" == *"echo:hello-pty"* ]] && break
done
check "2d 流式 stdin 到达子进程" "echo:hello-pty" "$R"

# resize：动态改尺寸，子进程 stty size 应读到 43 132（rows cols）
send '{"type":"resize","id":1,"cols":132,"rows":43}'
send '{"type":"stdin","id":1,"data":"size\n"}'
R=""
for _ in $(seq 1 100); do
  R=$(wait_any) || break
  [[ "$R" == *"43 132"* ]] && break
done
check "2e resize 动态生效（子进程读到 43 132）" "43 132" "$R"

# 正常退出
send '{"type":"stdin","id":1,"data":"quit\n"}'
R=$(wait_type exited)
check "2f exited 且 code=0" '"term":{"kind":"exited","code":0}' "$R"

echo "== 3. 非 pty 任务收 stdin/resize → unsupported_feature =="
send '{"type":"execute","id":2,"argv":["sh","-c","sleep 0.5;echo bye"]}'
R=$(wait_type started)
check "3a started（非 pty）" '"type":"started"' "$R"
send '{"type":"stdin","id":2,"data":"x"}'
R=$(wait_type error)
check "3b stdin 拒绝" '"code":"unsupported_feature"' "$R"
send '{"type":"resize","id":2,"cols":80,"rows":24}'
R=$(wait_type error)
check "3c resize 拒绝" '"code":"unsupported_feature"' "$R"
R=$(wait_type exited)
check "3d 任务正常结束" '"term":{"kind":"exited","code":0}' "$R"

echo "== 4. pty 任务：stdin/resize id 不匹配 → out_of_order =="
EXE2=$(python3 - "$CHILD" <<'PYEOF'
import json,sys
child=sys.argv[1]
print(json.dumps({"type":"execute","id":3,"argv":["sh","-c",child],"pty":{}},separators=(",",":")))
PYEOF
)
send "$EXE2"
R=$(wait_type started)
check "4a started" '"type":"started"' "$R"
send '{"type":"stdin","id":99,"data":"x"}'
R=$(wait_type error)
check "4b stdin id 不匹配" '"code":"out_of_order"' "$R"
send '{"type":"resize","id":99,"cols":80,"rows":24}'
R=$(wait_type error)
check "4c resize id 不匹配" '"code":"out_of_order"' "$R"
send '{"type":"stdin","id":3,"data":"quit\n"}'
R=$(wait_type exited)
check "4d 任务正常结束" '"term":{"kind":"exited","code":0}' "$R"

echo "== 5. 无活动任务收 stdin → out_of_order =="
send '{"type":"stdin","id":3,"data":"x"}'
R=$(wait_type error)
check "5a 无活动任务拒绝" '"code":"out_of_order"' "$R"

echo "== 6. shutdown 收尾 =="
send '{"type":"shutdown","id":9}'
R=$(wait_type shutdown_ack)
check "6a shutdown_ack" '"type":"shutdown_ack"' "$R"
wait "$H_PID"
RC=$?
check "6b haomao 干净退出（code 0）" "0" "$RC"
if [ -s "$WORK/haomao.err" ]; then
  bad "6c haomao stderr 应为空（got: $(head -c 200 "$WORK/haomao.err")）"
else
  ok "6c haomao stderr 为空"
fi

echo ""
echo "== 汇总：PASS=$PASS FAIL=$FAIL =="
exit $(( FAIL > 0 ? 1 : 0 ))
