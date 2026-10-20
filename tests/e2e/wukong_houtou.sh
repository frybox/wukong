#!/usr/bin/env bash
# wukong FR-2 houtou e2e：测试替身 wukong-mock-houtou（真 HTTP+SSE，协议形状与自研
# 猴头 houtou 一致，不依赖 llama-server）驱动 agent loop 真实执行。
# 覆盖工作计划 阶段 3 ③「本地推理落地（FR-2）」（自研猴头托管 + 分级配脑 +
# wukong model 管理 + 薄 OpenAI 兼容客户端）与本 e2e 同批待办「houtou/LLM 决策
# （agent_loop.decide 换 LLM，输入不变、loop 骨架不动）」：
#   - model serve 托管 mock 脑（health 就绪）+ model status 可见运行/健康；
#   - 任务 --houtou=<url> --houtou-model=<名> → 实例逐决策点经真实 HTTP+SSE 与脑
#     对话（mock 镜像参考语义），shell/工具步骤真实执行，instance_exit 0；
#   - 决策计数证明（直接起 mock --log-file）：每步一次 chat、含 finish 帧、
#     模型名透传（--houtou-model 逐帧回显）；
#   - 工具步骤（@write_file/@read_file）同样由 LLM 决策驱动真实执行（文件落盘）；
#   - 脑不可达 → health 失败回退参考决策，任务照常完成（FR-2 兜底）。
#   - 无收养语义（2026-10 定形）：外部自管引擎占端口 → daemon 不收养，自拉自己的
#     进程（pid>0），外部进程不受影响仍存活。
# 用法: bash wukong_houtou.sh [wukong 路径] [mock 路径]
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
W="${1:-$REPO/zig-out/bin/wukong}"
MOCK="${2:-$REPO/zig-out/bin/wukong-mock-houtou}"
WORK=/tmp/wukong_fr2_houtou
rm -rf "$WORK"; mkdir -p "$WORK"
PASS=0; FAIL=0
ok()  { PASS=$((PASS+1)); echo "  ok    $1" >&2; }
bad() { FAIL=$((FAIL+1)); echo "  FAIL  $1" >&2; }
check() { # check <desc> <needle> <haystack>
  if [[ "$3" == *"$2"* ]]; then ok "$1"; else bad "$1  (want '$2', got: [$3])"; fi
}
# 统计文件内某子串出现次数
count_of() { grep -o -F "$2" "$1" | wc -l; }
# 清理残留 mock。pkill -f <全路径> 会命中调用方自身（脚本 argv / 包装进程
# cmdline 含 $MOCK 路径）→ 改按 comm 精确匹配（exe 名截断 15 字符）。
kill_mock() {
  pkill -x wukong-mock-hou 2>/dev/null
}
# 等待 task 进入 exited（task list 第 7 列完整串 "exited=y"，上限 12s）
wait_task_done() {
  local id="$1"
  for _ in $(seq 1 60); do
    if $W task list 2>/dev/null | awk -F'\t' -v id="$id" '$1==id && $7=="exited=y" {f=1} END{exit !f}'; then
      return 0
    fi
    sleep 0.2
  done
  return 1
}
# 派生任务并等待收口，事件写 $WORK/ev_<tag>.txt，返回事件文件路径
spawn_and_wait() { # <tag> <args...>
  local tag="$1"; shift
  local out="$WORK/sp_$tag.txt" ev="$WORK/ev_$tag.txt"
  $W task spawn "$tag" "$@" > "$out" 2>&1
  local id
  id=$(sed -n 's/.*task_spawned id=\([0-9]*\).*/\1/p' "$out")
  echo "$id" > "$WORK/id_$tag.txt"
  if ! wait_task_done "$id"; then
    bad "$tag: 任务未收口（id=$id）"
    return 1
  fi
  $W task events "$id" > "$ev" 2>&1
  echo "$ev"
}

echo "== 0. 干净起跑（kill 残留 daemon / mock）=="
$W kill-server > /dev/null 2>&1
kill_mock
sleep 1

echo "== 1. model serve 托管 mock 脑 + model status =="
$W model serve > "$WORK/serve.txt" 2>&1
check "1a model_served url=...（托管成功）" "model_served url=http" "$(cat "$WORK/serve.txt")"
check "1b 就绪即健康" "healthy=y" "$(cat "$WORK/serve.txt")"
check "1c 有托管 pid" "pid=" "$(cat "$WORK/serve.txt")"
$W model status > "$WORK/status.txt" 2>&1
check "1d 状态可见 want_running=y" "want_running=y" "$(cat "$WORK/status.txt")"
check "1e 状态可见健康" "healthy=y" "$(cat "$WORK/status.txt")"
HOUTOU_URL=$(sed -n 's/^url=//p' "$WORK/status.txt")
check "1f 状态给出脑地址" "http://127.0.0.1:" "$HOUTOU_URL"

echo "== 2. LLM 决策驱动 shell 步骤（daemon 托管脑，真实 HTTP+SSE）=="
EV=$(spawn_and_wait flow --houtou="$HOUTOU_URL" --houtou-model=qwen3-4b-instruct --goal "$(printf 'echo alpha\necho beta')")
check "2a 健康检查通过 → houtou已接入" "output houtou已接入" "$(cat "$EV")"
check "2b 每步一个 tool_call（共 2）" "2" "$(count_of "$EV" 'tool_call run_shell')"
check "2c 步骤输出 alpha" "output alpha" "$(cat "$EV")"
check "2d 步骤输出 beta" "output beta" "$(cat "$EV")"
check "2e 步骤推理文本（第 1/2 步）" "thinking 执行步骤 1/2：echo alpha" "$(cat "$EV")"
check "2f 以 instance_exit code=0 收尾" "instance_exit code=0" "$(tail -1 "$EV")"

echo "== 3. 决策计数：直接起 mock --log-file（每步一次真实 chat）=="
"$MOCK" --port=18231 --log-file="$WORK/mock.log" > "$WORK/mock_stdout.txt" 2>&1 &
MOCK_PID=$!
sleep 0.5
if ! kill -0 "$MOCK_PID" 2>/dev/null; then
  bad "3x 直接起 mock（18231）失败：" "$(cat "$WORK/mock_stdout.txt")"
else
  ok "3x 直接起 mock（18231）监听成功"
fi
EV=$(spawn_and_wait counted --houtou=http://127.0.0.1:18231 --houtou-model=qwen3-1.7b-instruct --goal "$(printf 'echo one\necho two')")
check "3a LLM 决策任务完成" "instance_exit code=0" "$(tail -1 "$EV")"
sleep 0.3 # 等日志行 flush（O_APPEND 无缓冲，容错等待）
check "3b 两次步骤决策 + 一次完成决策 = 3 行" "3" "$(wc -l < "$WORK/mock.log")"
check "3c 模型名透传（首行回显 qwen3-1.7b-instruct）" "qwen3-1.7b-instruct" "$(head -1 "$WORK/mock.log")"
check "3d 步骤 1 决策为 run_shell echo one" 'run_shell","cmd":"echo one"' "$(head -1 "$WORK/mock.log")"
check "3e 完成帧决策为 finish" '"type":"finish"' "$(tail -1 "$WORK/mock.log")"

echo "== 4. 工具步骤由 LLM 决策驱动（@write_file/@read_file 真实落盘）=="
GOAL4=$(printf '@write_file {"path":"%s/bf.txt","content":"houtou-ok"}\n@read_file {"path":"%s/bf.txt"}\necho done' "$WORK" "$WORK")
EV=$(spawn_and_wait tools --houtou=http://127.0.0.1:18231 --houtou-model=qwen3-4b-instruct --goal "$GOAL4")
check "4a 工具步骤真实执行（write_file tool_call）" "tool_call write_file" "$(cat "$EV")"
check "4b 读回工具步骤（read_file tool_call）" "tool_call read_file" "$(cat "$EV")"
check "4c 文件已落盘且内容正确" "houtou-ok" "$(cat "$WORK/bf.txt" 2>/dev/null)"
check "4d read_file 输出回显内容" "output houtou-ok" "$(cat "$EV")"
check "4e 以 instance_exit code=0 收尾" "instance_exit code=0" "$(tail -1 "$EV")"
check "4f mock 日志出现 write_file 决策（真实 chat 驱动工具步）" '"name":"write_file"' "$(cat "$WORK/mock.log")"
check "4g mock 日志出现 read_file 决策" '"name":"read_file"' "$(cat "$WORK/mock.log")"
check "4h shell 步骤 echo done 也经 LLM 决策" '"cmd":"echo done"' "$(cat "$WORK/mock.log")"
kill "$MOCK_PID" 2>/dev/null; wait "$MOCK_PID" 2>/dev/null

echo "== 5. 脑不可达 → health 失败回退参考决策，任务照常完成 =="
# 起一个 mock 取到端口后立刻杀掉 → 该端口必拒（确定性不可达）
"$MOCK" --port=18233 > /dev/null 2>&1 &
TMP_PID=$!
sleep 0.5
kill "$TMP_PID" 2>/dev/null; wait "$TMP_PID" 2>/dev/null
EV=$(spawn_and_wait fallback --houtou=http://127.0.0.1:18233 --houtou-model=qwen3-4b-instruct --goal "$(printf 'echo fallback-ok')")
check "5a 发回退告知事件" "output houtou不可用（health 失败），回退参考决策" "$(cat "$EV")"
check "5b 参考决策仍驱动步骤（1 次 tool_call）" "1" "$(count_of "$EV" 'tool_call run_shell')"
check "5c 步骤真实输出" "output fallback-ok" "$(cat "$EV")"
check "5d 以 instance_exit code=0 收尾" "instance_exit code=0" "$(tail -1 "$EV")"

echo "== 6. 远程脑端点测试（非 127.0.0.1 地址，证明支持远程 GPU）=="
# 起 mock 在 127.0.0.2:18234（不同主机名，验证 URL 驱动而非硬编码 localhost）
# 注：FR-2.4 允许用户自备远程 GPU，本端只提供 HTTP（TLS 由用户负责，如 SSH tunnel）
"$MOCK" --port=18234 --host=127.0.0.2 --log-file="$WORK/remote_mock.log" > "$WORK/remote_mock_stdout.txt" 2>&1 &
REMOTE_PID=$!
sleep 0.5
if ! kill -0 "$REMOTE_PID" 2>/dev/null; then
  bad "6x 远程 mock（127.0.0.2:18234）启动失败：" "$(cat "$WORK/remote_mock_stdout.txt")"
else
  ok "6x 远程 mock（127.0.0.2:18234）监听成功"
fi
EV=$(spawn_and_wait remote --houtou=http://127.0.0.2:18234 --houtou-model=qwen3-4b-instruct --goal "$(printf 'echo remote-ok')")
check "6a 远程脑决策任务完成" "instance_exit code=0" "$(tail -1 "$EV")"
check "6b 远程脑驱动 shell 步骤" "output remote-ok" "$(cat "$EV")"
check "6c 远程脑有真实 chat 决策（mock log）" 'run_shell","cmd":"echo remote-ok"' "$(cat "$WORK/remote_mock.log")"
kill "$REMOTE_PID" 2>/dev/null; wait "$REMOTE_PID" 2>/dev/null

echo "== 7. 无收养语义：外部自管 mock 占端口 → daemon 不收养，自拉自己的进程 =="
# 定形口径：daemon 只管理自己 spawn 的猴头进程，不支持用户自管引擎。外部 mock
# 先占 18235，daemon serve --port 18235 必须自拉自己的子进程（pid>0 且 ≠ 外部
# pid，父进程为 wukong daemon），status 里不出现 -1 收养哨兵，且外部 mock 进程
# 不受影响仍存活。
$W kill-server > /dev/null 2>&1   # 干净 daemon（避免 1-6 的幂等 serve 掩盖 --port）
kill_mock
sleep 0.5
"$MOCK" --port=18235 > "$WORK/ext_mock_stdout.txt" 2>&1 &
EXT_PID=$!
sleep 0.5
if ! kill -0 "$EXT_PID" 2>/dev/null; then
  bad "7x 外部自管 mock（18235）启动失败：" "$(cat "$WORK/ext_mock_stdout.txt")"
else
  ok "7x 外部自管 mock（18235）监听成功（pid=$EXT_PID）"
fi
$W model serve --port=18235 > "$WORK/serve_ext.txt" 2>&1
$W model status > "$WORK/status_ext.txt" 2>&1
DPID=$(sed -n 's/^pid=//p' "$WORK/status_ext.txt")
HAS_ADOPT=$(grep -qiE 'adopt|收养' "$WORK/serve_ext.txt" "$WORK/status_ext.txt" && echo yes || echo no)
check "7a serve/status 输出无 adopt/收养 字样" "no" "$HAS_ADOPT"
check "7b status pid 不是 -1 收养哨兵" "0" "$([ "$DPID" != "-1" ]; echo $?)"
check "7c status pid 是 daemon 派生（>0）且 ≠ 外部 pid" "0" "$([ "$DPID" -gt 0 ] && [ "$DPID" != "$EXT_PID" ]; echo $?)"
check "7d daemon 派生 pid 真实存活（kill -0）" "0" "$(kill -0 "$DPID" 2>/dev/null; echo $?)"
check "7e 该 pid 的父进程是 wukong daemon（自拉而非收养）" "wukong" "$(ps -o comm= -p "$(ps -o ppid= -p "$DPID" | tr -d ' ')")"
check "7f 外部 mock 进程未被杀，仍存活" "0" "$(kill -0 "$EXT_PID" 2>/dev/null; echo $?)"
kill "$EXT_PID" 2>/dev/null; wait "$EXT_PID" 2>/dev/null

$W kill-server > /dev/null 2>&1
kill_mock
echo ""
echo "== 汇总：PASS=$PASS FAIL=$FAIL =="
exit $(( FAIL > 0 ? 1 : 0 ))

