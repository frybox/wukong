#!/usr/bin/env bash
# wukong 阶段 3 ① nested wukong 递归执行与资源记账 e2e（FR-5.6，工作计划 line 126）：
#   - A→B→C 递归：任务命令内跑 wukong task spawn 自动继承会话 + 父任务归属
#     （WUKONG env 第 4 字段 task id → nested client 自动带 parent_task_id）；
#   - 归属与记账：B.parent=A、C.parent=B；A.children=1、A.descendants=2、
#     B.descendants=1；全部完成后 subtree_running 归 0；
#   - task tree：按父链缩进渲染 A/B/C；
#   - 嵌套 info：任务命令内 wukong info 输出 nested_session/nested_task；
#   - 运行期记账：B 运行中 A.subtree_running=1，B 终结后回 0；
#   - kill 语义：kill 父任务不影响独立运行的子任务（kill 不级联）；
#   - daemon kill：嵌套链进程随 destroy-all 回收，无孤儿。
# 用法: bash wukong_nested.sh [wukong 路径]
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
W="${1:-$REPO/zig-out/bin/wukong}"
WORK=/tmp/wukong_st3_nested
rm -rf "$WORK"; mkdir -p "$WORK"
# 隔离运行目录：独立 XDG_RUNTIME_DIR，daemon socket + 任务台账（ledger.jsonl）随
# $WORK 每次 rm -rf 重建 → 幂等。否则台账落在缺省 /run/user/<uid>/ledger.jsonl
# 跨 run 累积，name_id 按名称取最旧同名 A/B/C → 父链/记账断言串扰。
export XDG_RUNTIME_DIR="$WORK/runtime"
mkdir -p "$XDG_RUNTIME_DIR"
PASS=0; FAIL=0
ok()  { PASS=$((PASS+1)); echo "  ok    $1" >&2; }
bad() { FAIL=$((FAIL+1)); echo "  FAIL  $1" >&2; }
check() { # check <desc> <needle> <haystack>
  if [[ "$3" == *"$2"* ]]; then ok "$1"; else bad "$1  (want '$2', got: [$3])"; fi
}
# 按名称取 task id（task list 第 2 列；无 → 空）
name_id() {
  $W task list 2>/dev/null | awk -F'\t' -v n="$1" '$2==n {print $1}' | head -1
}
# 取某列值：task_col <id> <col>（task list 制表符分列，1 起）
task_col() {
  $W task list 2>/dev/null | awk -F'\t' -v id="$1" -v c="$2" '$1==id {print $c}'
}
# 等待 task 进入 exited（task list 第 7 列完整串 "exited=y"，上限 5s）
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
# 等待指定名称的任务出现并收口，回显其 id
wait_named_done() {
  local n="$1" id=""
  for _ in $(seq 1 50); do
    id=$(name_id "$n")
    [ -n "$id" ] && break
    sleep 0.1
  done
  if [ -z "$id" ]; then bad "$n: 任务未出现"; return 1; fi
  if wait_task_done "$id"; then echo "$id"; else bad "$n: 未收口（id=$id）"; return 1; fi
}
# 派生并回显 id：spawn_id <tag> <args...>
spawn_id() {
  local tag="$1"; shift
  local out="$WORK/sp_$tag.txt"
  $W task spawn "$tag" "$@" > "$out" 2>&1
  sed -n 's/.*task_spawned id=\([0-9]*\).*/\1/p' "$out"
}
# 等待 pid 进程消失（上限 5s）
wait_gone() {
  local pid="$1"
  for _ in $(seq 1 50); do
    if ! kill -0 "$pid" 2>/dev/null; then return 0; fi
    sleep 0.1
  done
  return 1
}
# 嵌套链驱动脚本：A 派生 B（B 再派生 C），或叶任务直接回显。
# $1 = 层级名（A|B），$2 = wukong 绝对路径（任务 shell 内无 PATH）。
cat > "$WORK/nested_chain.sh" <<'EOF'
#!/usr/bin/env bash
set -u
LVL="$1"; WK="$2"
case "$LVL" in
  A) exec "$WK" task spawn B --cmd "$0 B $WK" ;;
  B) exec "$WK" task spawn C --cmd "echo leaf-c-done" ;;
esac
EOF
chmod +x "$WORK/nested_chain.sh"

echo "== 0. 干净起跑（kill 残留 daemon）=="
$W kill-server > /dev/null 2>&1
sleep 1

echo "== 1. A→B→C 递归 + 父任务归属 + 资源记账 =="
A_ID=$(spawn_id A --cmd "$WORK/nested_chain.sh A $W")
check "1a A 已派生" "0" "$([ -n "$A_ID" ]; echo $?)"
B_ID=$(wait_named_done "B") || A_ID=""
C_ID=$(wait_named_done "C") || A_ID=""
wait_task_done "$A_ID" || bad "1b A 未收口"
check "1c A 独立任务（parent=0）" "0" "$(task_col "$A_ID" 9)"
check "1d A.children=1（直接子 B）" "1" "$(task_col "$A_ID" 10)"
check "1e A.descendants=2（B+C）" "2" "$(task_col "$A_ID" 11)"
check "1f A.subtree_running=0（全完成）" "0" "$(task_col "$A_ID" 12)"
check "1g B.parent=A" "$A_ID" "$(task_col "$B_ID" 9)"
check "1h B.children=1（直接子 C）" "1" "$(task_col "$B_ID" 10)"
check "1i B.descendants=1（C）" "1" "$(task_col "$B_ID" 11)"
check "1j C.parent=B" "$B_ID" "$(task_col "$C_ID" 9)"
check "1k C 无子任务（children=0）" "0" "$(task_col "$C_ID" 10)"
check "1l B 继承会话（nested 路由）" "session=1" "$(task_col "$B_ID" 4)"
check "1m C 继承会话（nested 路由）" "session=1" "$(task_col "$C_ID" 4)"
$W task events "$C_ID" > "$WORK/ev_c.txt" 2>&1
check "1n C 叶命令真实执行" "output leaf-c-done" "$(cat "$WORK/ev_c.txt")"

echo "== 2. task tree 按父链缩进渲染 =="
$W task tree > "$WORK/tree1.txt" 2>&1
check "2a 根层 A 无缩进" "#$A_ID A [done]" "$(cat "$WORK/tree1.txt")"
check "2b B 缩进一层" "  #$B_ID B [done]" "$(cat "$WORK/tree1.txt")"
check "2c C 缩进两层" "    #$C_ID C [done]" "$(cat "$WORK/tree1.txt")"

echo "== 3. 嵌套 info：nested_session/nested_task =="
A3=$(spawn_id Ainfo --cmd "$W info")
wait_task_done "$A3" || bad "3a Ainfo 未收口"
$W task events "$A3" > "$WORK/ev_ainfo.txt" 2>&1
check "3b 嵌套 client 识别会话" "nested_session=1" "$(cat "$WORK/ev_ainfo.txt")"
check "3c 嵌套 client 识别父任务" "nested_task=$A3" "$(cat "$WORK/ev_ainfo.txt")"

echo "== 4. 运行期记账 + kill 父不影响子 =="
A4=$(spawn_id Asleep --cmd "$W task spawn Bsleep --cmd 'sleep 30'; sleep 30")
check "4a Asleep 已派生" "0" "$([ -n "$A4" ]; echo $?)"
B4=""
for _ in $(seq 1 50); do
  B4=$(name_id "Bsleep")
  [ -n "$B4" ] && break
  sleep 0.1
done
check "4b Bsleep 已出现" "0" "$([ -n "$B4" ]; echo $?)"
# 等 B 进入 running 且 A 记账累计到 subtree_running=1（运行窗口）
for _ in $(seq 1 50); do
  if [ "$(task_col "$B4" 3)" = "running" ] && [ "$(task_col "$A4" 12)" = "1" ]; then break; fi
  sleep 0.1
done
check "4c 运行期 B.state=running" "running" "$(task_col "$B4" 3)"
check "4d 运行期 A.subtree_running=1" "1" "$(task_col "$A4" 12)"
check "4e A.descendants 已含 B" "1" "$(task_col "$A4" 11)"
$W task kill "$A4" > /dev/null 2>&1
wait_task_done "$A4" || bad "4f kill A 后 A 收口"
check "4g A 已 exited" "y" "$(task_col "$A4" 7)"
check "4h kill A 不级联：B 仍 running" "running" "$(task_col "$B4" 3)"
check "4i A 终结但 B 仍计入 A.subtree_running=1" "1" "$(task_col "$A4" 12)"
$W task kill "$B4" > /dev/null 2>&1
wait_task_done "$B4" || bad "4j kill B 后 B 收口"
check "4k B 终结后 A.subtree_running 归 0" "0" "$(task_col "$A4" 12)"

echo "== 5. daemon kill：嵌套链无孤儿 =="
A5=$(spawn_id A5 --cmd "$W task spawn B5 --cmd 'sleep 60'; sleep 60")
B5=""
for _ in $(seq 1 50); do
  B5=$(name_id "B5")
  [ -n "$B5" ] && break
  sleep 0.1
done
check "5a B5 已出现" "0" "$([ -n "$B5" ]; echo $?)"
PA5=$(task_col "$A5" 5)
PB5=$(task_col "$B5" 5)
check "5b A5 有 pid" "0" "$([ -n "$PA5" ] && [ "$PA5" != "-1" ]; echo $?)"
check "5c B5 有 pid" "0" "$([ -n "$PB5" ] && [ "$PB5" != "-1" ]; echo $?)"
$W kill-server > /dev/null 2>&1
if wait_gone "$PA5"; then ok "5d daemon kill 后 A5 进程回收（无孤儿）"; else bad "5d A5 进程残留"; fi
if wait_gone "$PB5"; then ok "5e daemon kill 后嵌套子任务 B5 进程回收（无孤儿）"; else bad "5e B5 进程残留"; fi

$W kill-server > /dev/null 2>&1
echo ""
echo "== 汇总：PASS=$PASS FAIL=$FAIL =="
exit $(( FAIL > 0 ? 1 : 0 ))
