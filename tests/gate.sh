#!/usr/bin/env bash
# wukong 提交门（gating 启动门）：全量回归入口。
# 顺序执行：build → 单元测试 → 全部 e2e（lifecycle/nested/agent_loop/tools_mcp/houtou/
# houtou_real/haomao pty/tui/i18n/sandbox/ledger/fd）→ crash 注入 → bench。任一环节失败 → 门红（exit 1），并打印
# 失败清单。
# 用法: bash tests/gate.sh [wukong 路径] [mock 路径]
# 工具链钉：zig 0.17.0（与 build.zig.zon minimum_zig_version 一致）
set -u
REPO=$(cd "$(dirname "$0")/.." && pwd)
ZIG="${ZIG:-/home/jzjian/software/zig-x86_64-linux-0.17.0/zig}"
W="${1:-$REPO/zig-out/bin/wukong}"
MOCK="${2:-$REPO/zig-out/bin/wukong-mock-houtou}"

RED='\033[31m'; GREEN='\033[32m'; NC='\033[0m'
pass() { echo -e "  ${GREEN}ok${NC}    $1"; }
fail() { echo -e "  ${RED}FAIL${NC}  $1"; }

PASS=0; FAIL=0
ok()  { PASS=$((PASS+1)); pass "$1"; }
bad() { FAIL=$((FAIL+1)); fail "$1"; }

run_suite() { # run_suite <name> <cmd...> —— 静默收集输出，仅红时回显
  local name="$1"; shift
  local log="$REPO/.zig-gate-${name// /_}.log"
  echo "== $name =="
  if "$@" > "$log" 2>&1; then
    ok "$name"
  else
    bad "$name （详见 $log）"
    sed -n '1,30p' "$log" | sed 's/^/    /'
  fi
}

echo "== 0. 构建（zig build + 测试件 bench/mock）=="
if (cd "$REPO" && "$ZIG" build) > "$REPO/.zig-gate-build.log" 2>&1; then
  ok "zig build"
else
  bad "zig build（详见 .zig-gate-build.log）"
fi
# bench / houtou-mock 是测试件，不随 `zig build` 安装（2026-10 整理）：
# 显式构建，供下方 e2e houtou/download 与 bench 套件使用。
if (cd "$REPO" && "$ZIG" build build-mock) >> "$REPO/.zig-gate-build.log" 2>&1; then
  ok "zig build build-mock"
else
  bad "zig build build-mock（详见 .zig-gate-build.log）"
fi

echo "== 1. 单元测试（zig build test）=="
if (cd "$REPO" && "$ZIG" build test --summary all) > "$REPO/.zig-gate-test.log" 2>&1; then
  ok "zig build test"
else
  bad "zig build test（详见 .zig-gate-test.log）"
fi

run_suite "e2e lifecycle"    bash "$REPO/tests/e2e/wukong_lifecycle.sh" "$W"
run_suite "e2e nested"       bash "$REPO/tests/e2e/wukong_nested.sh" "$W"
run_suite "e2e agent_loop"   bash "$REPO/tests/e2e/wukong_agent_loop.sh" "$W"
run_suite "e2e tools_mcp"    bash "$REPO/tests/e2e/wukong_tools_mcp.sh" "$W"
run_suite "e2e houtou (FR-2)" bash "$REPO/tests/e2e/wukong_houtou.sh" "$W" "$MOCK"
run_suite "e2e houtou_real (FR-2)" bash "$REPO/tests/e2e/wukong_houtou_real.sh" "$W"
run_suite "e2e download (FR-2.1)" bash "$REPO/tests/e2e/wukong_download.sh" "$W" "$MOCK"
run_suite "e2e haomao pty"   bash "$REPO/tests/e2e/haomao_pty.sh"
run_suite "e2e tui (FR-3)"   bash "$REPO/tests/e2e/wukong_tui.sh" "$W"
run_suite "e2e i18n (FR-2.5)" bash "$REPO/tests/e2e/wukong_i18n.sh" "$W"
run_suite "e2e sandbox (FR-7)" bash "$REPO/tests/e2e/wukong_sandbox.sh" "$W"
run_suite "e2e ledger (M5)"    bash "$REPO/tests/e2e/wukong_ledger.sh" "$W"
run_suite "e2e fd (M5)"        bash "$REPO/tests/e2e/wukong_fd.sh" "$W"
run_suite "crash 注入"       bash "$REPO/tests/crash/wukong_crash.sh" "$W"
# bench 自建 ReleaseFast 前缀树（zig-out-bench，不动 Debug 产物），不接二进制路径。
run_suite "bench (NFR-1)"    bash "$REPO/tests/bench/wukong_bench.sh"

echo ""
echo "== 提交门汇总：PASS=$PASS FAIL=$FAIL =="
exit $(( FAIL > 0 ? 1 : 0 ))
