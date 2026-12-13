#!/usr/bin/env bash
# M8 基准：记录墙钟、峰值内存，可选记录系统调用次数。
set -eu
compiler=$(realpath "$1")
root=$(cd "$(dirname "$0")/.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
dd if=/dev/zero bs=1M count=1 2>/dev/null | tr '\0' 'a' > data.txt

run_arith=("$compiler" run --steps 500000000 "$root/bench/arith.ruyi")
run_json=("$compiler" run --steps 500000000 "$root/bench/json.ruyi")
run_fs=("$compiler" run --root "$tmp" "$root/bench/fs.ruyi")
run_tool=("$compiler" run --tool-calls 5000 "$root/bench/tool.ruyi")

measure() {
    name=$1
    shift
    if [ -x /usr/bin/time ]; then
        if ! stats=$(/usr/bin/time -f '%e %M' "$@" 2>&1 >/dev/null); then
            printf '%-8s failed\n' "$name"
            return 1
        fi
        read -r seconds rss <<<"$stats"
        printf '%-8s %6s s %8s KiB' "$name" "$seconds" "$rss"
    else
        start=$(date +%s%N)
        "$@" >/dev/null 2>&1
        end=$(date +%s%N)
        printf '%-8s %6s s %8s KiB' "$name" "$(( (end - start) / 1000000000 ))" "-"
    fi
    if [ "${BENCH_STRACE:-0}" = "1" ] && command -v strace >/dev/null; then
        trace="$tmp/trace.txt"
        strace -c -f -o "$trace" "$@" >/dev/null 2>&1 || true
        calls=$(awk '$NF == "total" { print $4 }' "$trace")
        printf ' %10s calls' "$calls"
    fi
    printf '\n'
}

echo "benchmark: $(uname -s) $(uname -m), $(nproc) cpus"
measure arith "${run_arith[@]}"
measure json "${run_json[@]}"
measure fs "${run_fs[@]}"
measure tool "${run_tool[@]}"
