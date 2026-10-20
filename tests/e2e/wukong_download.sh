#!/usr/bin/env bash
# wukong 猴脑下载链路 e2e（全本地 mock，无外网）：models.toml v2 下载源 +
# 断点续传 + sha256 校验 + 多源回退 + serve --model <id> 自动下载编排。
# 覆盖工作计划「猴脑下载链路」（models.toml 扩展 → 下载 → 校验 → fallback →
# 编排）：
#   - model download <id>：整下载落盘 ~/.wukong/models/<id>.gguf（sha256 一致）、
#     重复跑报"已就绪"、断点续传（.part 前缀 + Range 206）、落盘文件损坏 →
#     删掉重下、坏 sha 源 → 下一源、源 1 不可达 → 源 2、无源/未知 id → exit 3；
#   - serve --model <id>：id 缺失先自动下载，自研猴头 houtou 自 ~/.wukong/bin/
#     解析（WUKONG_HOME 隔离），真实后端 health 就绪（不依赖 llama-server 之类
#     外部可执行，猴头只有自研 houtou 一种后端）。
# 下载源 = wukong-mock-houtou --files 文件端点（真 HTTP Range 200/206/416）；
# 模型资产 = 本地 GGUF fixture（$WUKONG_REAL_MODEL 指定真实资产；无则生成合成
# GGUF 桩 —— 下载链路只校验字节 + sha256，不解析权重，门禁不依赖外部资产）。
# 用法: bash wukong_download.sh [wukong] [mock] [gguf]
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
W="${1:-$REPO/zig-out/bin/wukong}"
MOCK="${2:-$REPO/zig-out/bin/wukong-mock-houtou}"
GGUF="${3:-${WUKONG_REAL_MODEL:-}}"
PORT=18777
WORK=/tmp/wukong_download
rm -rf "$WORK"; mkdir -p "$WORK/models" "$WORK/files" "$WORK/home/bin" "$WORK/fixtures"

if [[ -z "$GGUF" || ! -f "$GGUF" ]]; then
  # 无本地 GGUF 资产 → 生成合成 GGUF 桩（下载链路只校验字节 + sha256，不解析权重），
  # 门禁不依赖外部模型资产。
  GGUF="$WORK/fixtures/tm.gguf"
  head -c 1048576 /dev/urandom > "$GGUF"
  echo "NOTE: 无本地 GGUF 资产（GGUF='$GGUF'），用合成桩（1 MiB）驱动下载链路断言。" >&2
fi

# mock 文件端点：files 目录放一份待下载 GGUF（改名 tm.gguf）
cp -f "$GGUF" "$WORK/files/tm.gguf"
SHA=$(sha256sum "$WORK/files/tm.gguf" | cut -d' ' -f1)
SZ=$(stat -c%s "$WORK/files/tm.gguf")

# 隔离：WUKONG_HOME（models/ + bin/ 落盘根）+ WUKONG_MODELS_TOML（fixture）+
# 独立 XDG_RUNTIME_DIR（daemon socket 不与其他 e2e 冲突）
export WUKONG_HOME="$WORK/home"
export XDG_RUNTIME_DIR="$WORK/runtime"
mkdir -p "$XDG_RUNTIME_DIR"

# fixture catalog：tiny 单源；fb（坏 sha 源 + 好源）；dead（死源 + 好源）；ghost 无源
cat > "$WORK/cat.toml" <<EOF
version = 2

[[models]]
id = "tiny"
name = "Tiny fixture 1M (mock source)"
[[models.sources]]
url = "http://127.0.0.1:$PORT/file/tm.gguf"
sha256 = "$SHA"
size = $SZ

[[models]]
id = "fb"
name = "fallback: bad-sha first"
[[models.sources]]
url = "http://127.0.0.1:$PORT/file/tm.gguf"
sha256 = "0000000000000000000000000000000000000000000000000000000000000000"
[[models.sources]]
url = "http://127.0.0.1:$PORT/file/tm.gguf"
sha256 = "$SHA"
size = $SZ

[[models]]
id = "dead"
name = "fallback: dead first source"
[[models.sources]]
url = "http://127.0.0.1:18799/file/tm.gguf"
[[models.sources]]
url = "http://127.0.0.1:$PORT/file/tm.gguf"
sha256 = "$SHA"
size = $SZ

[[models]]
id = "ghost"
name = "no-source model"
EOF
export WUKONG_MODELS_TOML="$WORK/cat.toml"

PASS=0; FAIL=0
ok()  { PASS=$((PASS+1)); echo "  ok    $1" >&2; }
bad() { FAIL=$((FAIL+1)); echo "  FAIL  $1" >&2; }
# 等值断言：eq <desc> <want> <got>
eq() { if [[ "$2" == "$3" ]]; then ok "$1"; else bad "$1  (want '$2', got: '$3')"; fi; }
# 输出含某子串：has <desc> <needle> <haystack>
has() { if [[ "$3" == *"$2"* ]]; then ok "$1"; else bad "$1  (want ~'$2', got: [$3])"; fi; }

"$MOCK" --port="$PORT" --files="$WORK/files" --port-file="$WORK/pf" > "$WORK/mock.log" 2>&1 &
MPID=$!
# 等 mock 就绪（health 200，上限 5s）
for _ in $(seq 1 25); do
  if curl -s -m 1 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q ok; then break; fi
  sleep 0.2
done

cleanup() {
  $W kill-server 2>/dev/null
  kill "$MPID" 2>/dev/null
  pkill -x houtou 2>/dev/null
  wait 2>/dev/null
}
trap cleanup EXIT

echo "== 1. model download 基础 =="
OUT=$("$W" model download tiny 2>&1); RC=$?
eq "1a 整下载 exit 0" "0" "$RC"
eq "1b 落盘 <models>/<id>.gguf" "yes" "$([[ -f $WUKONG_HOME/models/tiny.gguf ]] && echo yes || echo no)"
GOT=$(sha256sum "$WUKONG_HOME/models/tiny.gguf" 2>/dev/null | cut -d' ' -f1)
eq "1c 落盘 sha256 一致" "$SHA" "$GOT"

OUT=$("$W" model download tiny 2>&1); RC=$?
eq "1d 重复下载 exit 0" "0" "$RC"
has "1e 重复下载报已就绪" "已就绪" "$OUT"

echo "== 2. 断点续传（.part 前缀 + Range 206） =="
head -c 500000 "$WUKONG_HOME/models/tiny.gguf" > "$WUKONG_HOME/models/tiny.gguf.part"
rm -f "$WUKONG_HOME/models/tiny.gguf"
"$W" model download tiny >/dev/null 2>&1; RC=$?
eq "2a 续传 exit 0" "0" "$RC"
GOT=$(sha256sum "$WUKONG_HOME/models/tiny.gguf" 2>/dev/null | cut -d' ' -f1)
eq "2b 续传后 sha256 一致" "$SHA" "$GOT"

echo "== 3. 落盘文件损坏 → 删掉重下 =="
printf 'XX' | dd of="$WUKONG_HOME/models/tiny.gguf" bs=1 seek=1000 conv=notrunc 2>/dev/null
OUT=$("$W" model download tiny 2>&1); RC=$?
eq "3a 损坏重下 exit 0" "0" "$RC"
has "3b 校验不匹配告警" "校验不匹配" "$OUT"
GOT=$(sha256sum "$WUKONG_HOME/models/tiny.gguf" 2>/dev/null | cut -d' ' -f1)
eq "3c 重下后 sha256 恢复一致" "$SHA" "$GOT"

echo "== 4. 多源回退 =="
rm -f "$WUKONG_HOME/models/fb.gguf"
"$W" model download fb >/dev/null 2>&1; RC=$?
GOT=$(sha256sum "$WUKONG_HOME/models/fb.gguf" 2>/dev/null | cut -d' ' -f1)
eq "4a 坏 sha 源 → 好源" "$([[ $RC -eq 0 && $GOT == $SHA ]] && echo ok || echo "rc=$RC sha=${GOT:0:12}")" "ok"

rm -f "$WUKONG_HOME/models/dead.gguf"
"$W" model download dead >/dev/null 2>&1; RC=$?
GOT=$(sha256sum "$WUKONG_HOME/models/dead.gguf" 2>/dev/null | cut -d' ' -f1)
eq "4b 源1不可达 → 源2" "$([[ $RC -eq 0 && $GOT == $SHA ]] && echo ok || echo "rc=$RC sha=${GOT:0:12}")" "ok"

echo "== 5. 不可下载模型 =="
"$W" model download ghost >/dev/null 2>&1; RC=$?
eq "5a 无源模型 exit 3" "3" "$RC"
"$W" model download nosuch >/dev/null 2>&1; RC=$?
eq "5b 未知 id exit 3" "3" "$RC"

echo "== 6. serve --model <id> 自动下载 + 自研猴头 houtou 解析 =="
HOUTOU_BIN="${WUKONG_HOUTOU_BIN:-$REPO/zig-out/bin/houtou}"
if [[ -x "$HOUTOU_BIN" ]]; then
  cp -f "$HOUTOU_BIN" "$WUKONG_HOME/bin/houtou" 2>/dev/null
  chmod +x "$WUKONG_HOME/bin/houtou" 2>/dev/null
  rm -f "$WUKONG_HOME/models/tiny.gguf"   # 强制走自动下载
  OUT=$("$W" model serve --model tiny --port 18778 2>&1); RC=$?
  eq "6a serve --model <id> exit 0" "0" "$RC"
  eq "6b 自动下载落盘" "yes" "$([[ -f $WUKONG_HOME/models/tiny.gguf ]] && echo yes || echo no)"
  has "6c 托管 healthy" "healthy=y" "$OUT"
  # 自研猴头进程确从 WUKONG_HOME/bin 解析（argv 首参 = 该路径）
  HPID=$(pgrep -f "houtou --host" | head -1)
  if [[ -n "$HPID" ]]; then
    HPATH=$(tr '\0' ' ' < /proc/$HPID/cmdline 2>/dev/null | awk '{print $1}')
    eq "6d 自研猴头取自 ~/.wukong/bin/houtou" "$WUKONG_HOME/bin/houtou" "$HPATH"
  else
    bad "6d 自研猴头进程未找到"
  fi
  $W kill-server 2>/dev/null
else
  echo "  skip  6: 无 zig-out/bin/houtou（真实后端编排断言）" >&2
fi

echo ""
echo "== wukong_download: PASS=$PASS FAIL=$FAIL =="
exit $(( FAIL > 0 ? 1 : 0 ))
