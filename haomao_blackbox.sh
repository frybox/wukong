#!/usr/bin/env bash
# haomao 黑盒冒烟（规范 §11 用例的子进程级形态）
# 用法: bash haomao_blackbox.sh [haomao 入口]
# 2026-09-09 起 haomao 并入单一 wukong 可执行（产品方向 6.8 修订）：
# 入口缺省 = wukong --internal-haomao（经 zig build 产出，非独立 haomao 产物）。
# 仍可显式传独立 haomao 二进制路径（zig build haomao → zig-out/bin/haomao）作对照。
set -u
H="${1:-./zig-out/bin/wukong --internal-haomao}"
pass=0; fail=0
ok()  { pass=$((pass+1)); echo "PASS: $1"; }
bad() { fail=$((fail+1)); echo "FAIL: $1"; }
# 输出包含指定串
has() { if grep -qF "$1" <<<"$out"; then ok "$2"; else bad "$2 (缺: $1)"; fi }
hasnt() { if grep -qF "$1" <<<"$out"; then bad "$2 (不该出现: $1)"; else ok "$2"; fi }
rcis() { if [ "$rc" -eq "$1" ]; then ok "$2"; else bad "$2 (rc=$rc 期望 $1)"; fi }

# ---- 1. 握手 + ping + happy path + shutdown（§11-1/2/3）----
# shutdown 行延后写：任务存活期收到非 signal 帧会被（正确的）串行约束拒绝（§7）
out=$({ printf '%s\n' \
  '{"type":"hello","protocol_version":1}' \
  '{"type":"ping","id":1}' \
  '{"type":"execute","id":2,"argv":["sh","-c","echo ok"]}';
  sleep 0.5;
  printf '%s\n' '{"type":"shutdown","id":3}'; } | $H); rc=$?
has '"type":"hello_ok"' "hello_ok"
has '"type":"pong","id":1' "pong"
has '"type":"started"' "started"
has '"data":"ok\n"' "output(stdout)"
has '"term":{"kind":"exited","code":0}' "exited code 0"
has '"type":"shutdown_ack","id":3' "shutdown_ack"
rcis 0 "干净退出"

# ---- 2. 版本不匹配 → exit 2（§11-1）----
out=$(echo '{"type":"hello","protocol_version":99}' | $H); rc=$?
has '"code":"version_mismatch"' "version_mismatch"
rcis 2 "版本错退出码 2"

# ---- 3. 首帧非 hello → out_of_order + exit 2（§11-1）----
out=$(echo '{"type":"ping","id":1}' | $H); rc=$?
has '"code":"out_of_order"' "首帧 out_of_order"
rcis 2 "首帧错退出码 2"

# ---- 4. 非法 JSON → parse_error + exit 2（§11-11）----
out=$(echo 'not json' | $H); rc=$?
has '"code":"parse_error"' "parse_error"
rcis 2 "解析错退出码 2"

# ---- 5. 请求级错误不中断（§11-11）----
# 注：unsupported_feature 由保留字段 limits 触发（§4）；pty 自 FR-5.2 起是
# 支持功能（请求终端语义任务），不再是保留字段，故此处不再用 pty 触发。
out=$(printf '%s\n' \
  '{"type":"hello","protocol_version":1}' \
  '{"type":"teleport"}' \
  '{"type":"execute","id":1}' \
  '{"type":"execute","id":2,"argv":["ls"],"limits":{}}' \
  '{"type":"ping","id":9}' | $H); rc=$?
has '"code":"unknown_method"' "unknown_method"
has '"code":"invalid_params"' "invalid_params"
has '"code":"unsupported_feature"' "unsupported_feature"
has '"type":"pong","id":9' "错误后续 pong"
rcis 0 "请求级错误退出码 0"

# ---- 6. 非零退出码原样（§11-4）----
out=$(printf '%s\n' \
  '{"type":"hello","protocol_version":1}' \
  '{"type":"execute","id":1,"argv":["sh","-c","exit 3"]}' | $H)
has '"term":{"kind":"exited","code":3}' "exit 3 → code 3"

# ---- 7. 信号死亡（§11-5）----
out=$(printf '%s\n' \
  '{"type":"hello","protocol_version":1}' \
  '{"type":"execute","id":1,"argv":["sh","-c","kill -9 $$"]}' | $H)
has '"term":{"kind":"signaled","signal":"SIGKILL"}' "SIGKILL term"
if grep '"type":"exited"' <<<"$out" | grep -q kill_reason; then bad "自然死亡不应有 kill_reason"; else ok "无 kill_reason"; fi

# ---- 8. stdin_data 注入（§11-12）----
out=$(printf '%s\n' \
  '{"type":"hello","protocol_version":1}' \
  '{"type":"execute","id":1,"argv":["cat"],"stdin_data":"injected\n"}' | $H)
has '"data":"injected\n"' "stdin 注入回显"

# ---- 9. 二进制输出整块 base64（§11-9）----
out=$(printf '%s\n' \
  '{"type":"hello","protocol_version":1}' \
  '{"type":"execute","id":1,"argv":["sh","-c","printf \"\\377\\376\""]}' | $H)
has '"encoding":"base64"' "base64 编码块"

# ---- 10. 超时升级击杀（§11-6）----
# 慢 feeder：stdin 须活过 timeout+grace，否则 EOF 触发 driver_gone 抢先击杀
t0=$(date +%s%N)
out=$({ printf '%s\n' \
  '{"type":"hello","protocol_version":1}' \
  '{"type":"execute","id":1,"argv":["sleep","30"],"timeout_ms":400,"grace_ms":100}';
  sleep 1; } | $H); rc=$?
t1=$(date +%s%N); ms=$(( (t1 - t0) / 1000000 ))
has '"kill_reason":"timeout"' "kill_reason:timeout"
has '"signal":"SIGTERM"' "TERM 致死"
rcis 0 "超时后干净退出"
if [ "$ms" -ge 350 ] && [ "$ms" -lt 5000 ]; then ok "击杀耗时合理 (${ms}ms)"; else bad "击杀耗时异常 (${ms}ms)"; fi

# ---- 11. 预写多行：signal 精确转发（§7 + §11-13）----
out=$(printf '%s\n' \
  '{"type":"hello","protocol_version":1}' \
  '{"type":"execute","id":1,"argv":["sleep","30"]}' \
  '{"type":"signal","id":1,"sig":"TERM"}' | $H); rc=$?
has '"type":"signaled","id":1,"sig":"SIGTERM"' "signaled 回执"
has '"kill_reason":"driver"' "kill_reason:driver"
rcis 0 "转发后退出码 0"

# ---- 12. 活动期间非 signal 帧拒绝；任务结束后 shutdown 可达（§7/§10）----
out=$(
  { printf '%s\n' \
    '{"type":"hello","protocol_version":1}' \
    '{"type":"execute","id":1,"argv":["sleep","0.3"]}' \
    '{"type":"ping","id":5}' \
    '{"type":"shutdown","id":6}';
    sleep 0.8;
    printf '%s\n' '{"type":"shutdown","id":7}'; } | $H); rc=$?
has '"id":5,"code":"out_of_order"' "活动期 ping 拒绝"
has '"id":6,"code":"out_of_order"' "活动期 shutdown 拒绝"
has '"type":"shutdown_ack","id":7' "任务后 shutdown_ack"
rcis 0 "退出码 0"

# ---- 13. 驱动方消失：EOF 中途 → 树升级击杀、无孤儿（§11-7/8）----
out=$(printf '%s\n' \
  '{"type":"hello","protocol_version":1}' \
  '{"type":"execute","id":1,"argv":["sh","-c","sleep 300 & sleep 300"]}' | $H); rc=$?
has '"kill_reason":"driver_gone"' "kill_reason:driver_gone"
rcis 0 "EOF 收尾退出码 0"
sleep 0.3
leftover=$(pgrep -fc "sleep 300" || true)
if [ "${leftover:-0}" -eq 0 ]; then ok "无 orphan 残留"; else bad "orphan 残留 ${leftover} 个"; fi

# ---- 14. 大输出分块 + 字节完整（§11-10）----
# 慢 feeder：任务产出期间保持 stdin 打开（EOF 即 driver_gone，会打断流式输出）
out=$({ printf '%s\n' \
  '{"type":"hello","protocol_version":1}' \
  '{"type":"execute","id":1,"argv":["sh","-c","yes abcdefghijklmnopqrstuvwxyz | head -c 300000"]}';
  sleep 2; } | $H)
n=$(grep -cF '"type":"output"' <<<"$out" || true)
if [ "${n:-0}" -gt 3 ]; then ok "多 output 帧 (${n})"; else bad "output 帧数不足 (${n})"; fi
total=$(printf '%s' "$out" | python3 -c '
import sys, json
got = 0
for line in sys.stdin.read().splitlines():
    if not line: continue
    f = json.loads(line)
    if f.get("type") == "output" and f.get("stream") == "stdout":
        got += len(f["data"].encode())
print(got)
')
if [ "${total:-0}" -eq 300000 ]; then ok "重组后 300000 字节完整"; else bad "字节数 ${total} != 300000"; fi

# ---- 15. 空行忽略（§2）----
out=$(printf '\n%s\n\n%s\n' \
  '{"type":"hello","protocol_version":1}' \
  '{"type":"ping","id":1}' | $H); rc=$?
has '"type":"pong","id":1' "空行不影响"
rcis 0 "退出码 0"

echo "===================="
echo "PASS=$pass FAIL=$fail"
[ "$fail" -eq 0 ]
