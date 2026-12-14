#!/usr/bin/env bash
set -eu
compiler=$(realpath "$1")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
cat > util.ruyi <<'EOF'
(module util (import std.math)
  (fn score ((n i32)) (result i32)
    (if (< n 0) (return (err .Invalid)))
    (ok (std.math.square_i32 n))))
EOF
read -r digest _ < <(sha256sum util.ruyi)
printf '(packages (root demo (util)) (pkg util util.ruyi %s ()))\n' "$digest" > ruyi.pkg
cat > demo.ruyi <<'EOF'
(module demo (import util)
  (fn get ((n i32)) (result i32)
    (ok (+ (try (util.score n)) 1)))
  (fn run () i32
    (var n i32 0)
    (while (< n 3) (set n (+ n 1)))
    (match (get n)
      (ok x x)
      (err e 99))))
EOF
"$compiler" verify demo.ruyi
"$compiler" compile demo.ruyi -o demo.rbc
status=0
"$compiler" run demo.rbc --entry run || status=$?
test "$status" -eq 10
# Modifying even whitespace must invalidate the pin and preserve the last binary.
printf '\n' >> util.ruyi
if "$compiler" compile demo.ruyi -o demo.rbc 2>err; then exit 1; fi
grep -q 'SHA-256' err
status=0
"$compiler" run demo.rbc --entry run || status=$?
test "$status" -eq 10
cat > io.ruyi <<'EOF'
(module app (import std.io)
  (fn read ((cap IoReadCap)) (result u8) (effects io.read)
    (ok (try (std.io.read cap)))))
EOF
"$compiler" compile io.ruyi
sed 's/(effects io.read)//' io.ruyi > pure.ruyi
if "$compiler" verify pure.ruyi 2>err; then exit 1; fi
grep -q 'io.read' err

cat > host.ruyi <<'EOF'
(module host (import std.io) (import std.env)
  (fn start () i32 (effects io.write env.read)
    (let out (result unit) (std.io.print "out\n"))
    (let err_out (result unit) (std.io.eprint "err\n"))
    (let args (slice string) (std.env.args))
    (let first (result unit) (std.io.print (at args 0)))
    (match (std.env.get "RUYI_ENV_TEST")
      (ok value 3)
      (err e 4))))
EOF
status=0
RUYI_ENV_TEST=value "$compiler" run host.ruyi -- alpha beta >out 2>err || status=$?
test "$status" -eq 3
grep -q '^out$' out
grep -q '^err$' err
grep -q 'host.ruyi' out
status=0
env -u RUYI_ENV_TEST "$compiler" run host.ruyi -- alpha >/dev/null 2>/dev/null || status=$?
test "$status" -eq 4
# 缺少 io.write 时编译期拒绝写标准输出。
sed 's/(effects io.write env.read)/(effects env.read)/' host.ruyi > host.noeffect.ruyi
if "$compiler" verify host.noeffect.ruyi 2>err; then exit 1; fi
grep -q 'io.write' err
"$compiler" compile host.ruyi -o host.rbc
status=0
RUYI_ENV_TEST=value "$compiler" run host.rbc -- alpha >out 2>err || status=$?
test "$status" -eq 3

cat > stdin.ruyi <<'EOF'
(module stdin (import std.io)
  (fn start () i32 (effects io.write io.read)
    (let cap IoReadCap (std.io.stdin))
    (var n i32 0)
    (var more bool true)
    (while more
      (match (std.io.read cap)
        (ok b (set n (+ n 1)))
        (err e (set more false))))
    n))
EOF
status=0
printf 'abcde' | "$compiler" run stdin.ruyi >/dev/null 2>err || status=$?
test "$status" -eq 5
status=0
printf '' | "$compiler" run stdin.ruyi >/dev/null 2>err || status=$?
test "$status" -eq 0
# 标准输入由 io.read 授权，file.read 不再覆盖。
sed 's/io.read/file.read/' stdin.ruyi > stdin.badeffect.ruyi
if "$compiler" verify stdin.badeffect.ruyi 2>err; then exit 1; fi
grep -q 'io.read' err

# 执行期 Effect 策略：--allow-effect 从空集开始，只放行列出的通道。
cat > policy.ruyi <<'EOF'
(module policy (import std.io)
  (fn start () i32 (effects io.write)
    (let out (result unit) (std.io.print "policy\n"))
    0))
EOF
"$compiler" run policy.ruyi >out 2>err
test "$(cat out)" = "policy"
if "$compiler" run policy.ruyi --allow-effect env.read >/dev/null 2>err; then exit 1; fi
grep -q 'effect not allowed by host policy' err
"$compiler" run policy.ruyi --allow-effect io.write >/dev/null 2>err
# 未声明的 Effect 在编译期就被拒绝，宿主策略不能放行。
sed 's/(effects io.write)//' policy.ruyi > policy.pure.ruyi
if "$compiler" run policy.pure.ruyi --allow-effect io.write >/dev/null 2>err; then exit 1; fi
grep -q 'io.write' err

cat > sys.ruyi <<'EOF'
(module sys (import std.clock) (import std.random)
  (fn start () i32 (effects clock.read random.read)
    (match (std.clock.unix_ns)
      (ok wall
        (match (std.clock.monotonic_ns)
          (ok mono
            (if (>= wall mono)
              (match (std.random.next_u64)
                (ok r 7)
                (err e 1))
              2))
          (err e 3)))
      (err e 4))))
EOF
status=0
"$compiler" run sys.ruyi >/dev/null 2>err || status=$?
test "$status" -eq 7

status=0
RUYI_ENV_TEST=value "$compiler" run host.ruyi --audit audit.jsonl -- alpha >out 2>err || status=$?
test "$status" -eq 3
grep -q '"cap":"io.write"' audit.jsonl
grep -q '"cap":"env.read"' audit.jsonl
grep -q '"cap":"env.args"' audit.jsonl
status=0
"$compiler" run sys.ruyi --audit audit.jsonl >/dev/null 2>err || status=$?
test "$status" -eq 7
grep -q '"cap":"clock.mono"' audit.jsonl
grep -q '"cap":"clock.wall"' audit.jsonl
grep -q '"cap":"random.u64"' audit.jsonl

# 固定时钟和种子让时钟、随机数可回放；trace id 关联猴头事件。
cat > deterministic.ruyi <<'EOF'
(module deterministic (import std.clock) (import std.random) (import std.io)
  (fn start () i32 (effects clock.read random.read io.write)
    (match (std.clock.unix_ns)
      (ok wall
        (match (std.random.next_u64)
          (ok value
            (block
              (let out (result unit) (std.io.print (format "{} {}\n" wall value)))
              0))
          (err e 2)))
      (err e 1))))
EOF
"$compiler" run deterministic.ruyi --seed 42 --fixed-clock-ns 99 >first.txt 2>err
"$compiler" run deterministic.ruyi --seed 42 --fixed-clock-ns 99 >second.txt 2>err
cmp first.txt second.txt
grep -q '^99 ' first.txt
"$compiler" run deterministic.ruyi --seed 42 --fixed-clock-ns 99 --trace-id trace-abc --audit trace.jsonl >/dev/null 2>err
grep -q '"trace":"trace-abc"' trace.jsonl
# 审计序号必须连续；删除中间一行后 replay 拒绝。
sed '1d' trace.jsonl > broken.jsonl
if "$compiler" replay broken.jsonl >/dev/null 2>err; then exit 1; fi
grep -q 'invalid audit sequence' err

mkdir sandbox
mkdir sandbox/sub
printf 'outside' > outside.txt
cat > fs_write.ruyi <<'EOF'
(module fsw (import std.fs)
  (fn start () i32 (effects file.write)
    (match (std.fs.write "data.txt" "hello")
      (ok u 0)
      (err e 3))))
EOF
"$compiler" run fs_write.ruyi --root sandbox >/dev/null 2>err
test "$(cat sandbox/data.txt)" = "hello"
cat > fs_append.ruyi <<'EOF'
(module fsa (import std.fs)
  (fn start () i32 (effects file.write)
    (match (std.fs.append "data.txt" " world")
      (ok u 0)
      (err e 4))))
EOF
"$compiler" run fs_append.ruyi --root sandbox >/dev/null 2>err
test "$(cat sandbox/data.txt)" = "hello world"
cat > fs_read.ruyi <<'EOF'
(module fsr (import std.fs) (import std.io)
  (fn start () i32 (effects file.read io.write)
    (match (std.fs.read "data.txt")
      (ok text (block (let out (result unit) (std.io.print text)) 0))
      (err e 5))))
EOF
"$compiler" run fs_read.ruyi --root sandbox >out 2>err
test "$(cat out)" = "hello world"
cat > fs_bytes.ruyi <<'EOF'
(module fsb (import std.fs)
  (fn start () i32 (effects file.read)
    (match (std.fs.read_bytes "data.txt")
      (ok bytes (if (= (len bytes) (int usize 11)) 0 6))
      (err e 6))))
EOF
"$compiler" run fs_bytes.ruyi --root sandbox >/dev/null 2>err
cat > fs_cwd.ruyi <<'EOF'
(module fsc (import std.fs) (import std.io)
  (fn start () i32 (effects file.read io.write)
    (match (std.fs.cwd)
      (ok dir (block (let out (result unit) (std.io.print dir)) 0))
      (err e 7))))
EOF
"$compiler" run fs_cwd.ruyi --root sandbox >out 2>err
test "$(cat out)" = "$(cd sandbox && pwd -P)"
cat > fs_list.ruyi <<'EOF'
(module fsl (import std.fs)
  (fn start () i32 (effects file.read)
    (match (std.fs.list ".")
      (ok names (if (>= (len names) (int usize 2)) 0 1))
      (err e 1))))
EOF
"$compiler" run fs_list.ruyi --root sandbox >/dev/null 2>err
cat > fs_exists.ruyi <<'EOF'
(module fse1 (import std.fs)
  (fn start () i32 (effects file.read)
    (match (std.fs.exists "data.txt")
      (ok yes (if yes 0 1))
      (err e 1))))
EOF
"$compiler" run fs_exists.ruyi --root sandbox >/dev/null 2>err
cat > fs_rename.ruyi <<'EOF'
(module fsrn (import std.fs)
  (fn start () i32 (effects file.write)
    (match (std.fs.rename "data.txt" "renamed.txt")
      (ok u 0)
      (err e 2))))
EOF
"$compiler" run fs_rename.ruyi --root sandbox >/dev/null 2>err
test -e sandbox/renamed.txt
cat > fs_remove.ruyi <<'EOF'
(module fsrm (import std.fs)
  (fn start () i32 (effects file.write)
    (match (std.fs.remove "renamed.txt")
      (ok u 0)
      (err e 3))))
EOF
"$compiler" run fs_remove.ruyi --root sandbox >/dev/null 2>err
test ! -e sandbox/renamed.txt
cat > fs_gone.ruyi <<'EOF'
(module fsg (import std.fs)
  (fn start () i32 (effects file.read)
    (match (std.fs.exists "renamed.txt")
      (ok gone (if gone 1 0))
      (err e 4))))
EOF
"$compiler" run fs_gone.ruyi --root sandbox >/dev/null 2>err
cat > fs_escape.ruyi <<'EOF'
(module fse (import std.fs)
  (fn start () i32 (effects file.read)
    (match (std.fs.read "../outside.txt")
      (ok x 1)
      (err e (if (= e .Denied) 9 0)))))
EOF
status=0
"$compiler" run fs_escape.ruyi --root sandbox >/dev/null 2>err || status=$?
test "$status" -eq 9
cat > fs_absolute.ruyi <<'EOF'
(module fsa2 (import std.fs)
  (fn start () i32 (effects file.read)
    (match (std.fs.read "/etc/passwd")
      (ok x 1)
      (err e (if (= e .Denied) 9 0)))))
EOF
status=0
"$compiler" run fs_absolute.ruyi --root sandbox >/dev/null 2>err || status=$?
test "$status" -eq 9
# 符号链接不能成为跳出 root 的通道；openat2 在打开时拒绝。
ln -s ../outside.txt sandbox/link.txt
cat > fs_symlink.ruyi <<'EOF'
(module fslink (import std.fs)
  (fn start () i32 (effects file.read)
    (match (std.fs.read "link.txt")
      (ok x 1)
      (err e (if (= e .Denied) 9 0)))))
EOF
status=0
"$compiler" run fs_symlink.ruyi --root sandbox >/dev/null 2>err || status=$?
test "$status" -eq 9
rm sandbox/link.txt
cat > fs_write_escape.ruyi <<'EOF'
(module fswe (import std.fs)
  (fn start () i32 (effects file.write)
    (match (std.fs.write "../outside.txt" "changed")
      (ok u 1)
      (err e (if (= e .Denied) 9 0)))))
EOF
status=0
"$compiler" run fs_write_escape.ruyi --root sandbox >/dev/null 2>err || status=$?
test "$status" -eq 9
test "$(cat outside.txt)" = "outside"
printf '\377' > sandbox/bad.bin
cat > fs_invalid.ruyi <<'EOF'
(module fsi (import std.fs)
  (fn start () i32 (effects file.read)
    (match (std.fs.read "bad.bin")
      (ok x 1)
      (err e (if (= e .Invalid) 5 0)))))
EOF
status=0
"$compiler" run fs_invalid.ruyi --root sandbox >/dev/null 2>err || status=$?
test "$status" -eq 5
cat > fs_missing.ruyi <<'EOF'
(module fsn (import std.fs)
  (fn start () i32 (effects file.read)
    (match (std.fs.read "missing.txt")
      (ok x 1)
      (err e (if (= e .NotFound) 4 0)))))
EOF
status=0
"$compiler" run fs_missing.ruyi --root sandbox >/dev/null 2>err || status=$?
test "$status" -eq 4
head -c 8388609 /dev/zero | tr '\0' a > sandbox/big.txt
cat > fs_big.ruyi <<'EOF'
(module fsbig (import std.fs)
  (fn start () i32 (effects file.read)
    (match (std.fs.read "big.txt")
      (ok x 1)
      (err e (if (= e .Invalid) 5 0)))))
EOF
status=0
"$compiler" run fs_big.ruyi --root sandbox >/dev/null 2>err || status=$?
test "$status" -eq 5
rm sandbox/big.txt
cat > fs_audit.ruyi <<'EOF'
(module fsaudit (import std.fs)
  (fn start () i32 (effects file.write)
    (match (std.fs.write "audit.txt" "x")
      (ok u 0)
      (err e 3))))
EOF
"$compiler" run fs_audit.ruyi --root sandbox --audit fs-audit.jsonl >/dev/null 2>err
grep -q '"cap":"fs.write"' fs-audit.jsonl
cat > fs_mkdir.ruyi <<'EOF'
(module fsmk (import std.fs)
  (fn start () i32 (effects file.write)
    (match (std.fs.mkdir "nested")
      (ok u 0)
      (err e 3))))
EOF
"$compiler" run fs_mkdir.ruyi --root sandbox >/dev/null 2>err
test -d sandbox/nested
printf 'hello' > sandbox/stat.txt
cat > fs_stat.ruyi <<'EOF'
(module fsst (import std.fs)
  (fn start () i32 (effects file.read)
    (match (std.fs.stat "stat.txt")
      (ok st
        (if (field st is_file)
          (if (= (field st size) (int u64 5))
            (if (field st is_dir) 1 0)
            1)
          1))
      (err e 2))))
EOF
"$compiler" run fs_stat.ruyi --root sandbox >/dev/null 2>err
cat > fs_stat_dir.ruyi <<'EOF'
(module fsstd (import std.fs)
  (fn start () i32 (effects file.read)
    (match (std.fs.stat "nested")
      (ok st (if (if (field st is_dir) (field st is_file) true) 1 0))
      (err e 2))))
EOF
"$compiler" run fs_stat_dir.ruyi --root sandbox >/dev/null 2>err
cat > fs_stat_missing.ruyi <<'EOF'
(module fsstm (import std.fs)
  (fn start () i32 (effects file.read)
    (match (std.fs.stat "missing-stat")
      (ok st 1)
      (err e (if (= e .NotFound) 4 0)))))
EOF
status=0
"$compiler" run fs_stat_missing.ruyi --root sandbox >/dev/null 2>err || status=$?
test "$status" -eq 4
cat > bool_ops.ruyi <<'EOF'
(module boolops
  (fn start () i32
    (if (if (and true (not false))
          (if (or false true) (not false) false)
          true)
      0 1)))
EOF
"$compiler" run bool_ops.ruyi >/dev/null 2>err
cat > bool_short.ruyi <<'EOF'
(module boolshort
  (fn explode () bool
    (= (/ (int i32 1) (int i32 0)) (int i32 0)))
  (fn start () i32
    (let a bool (and false (explode)))
    (let b bool (or true (explode)))
    (if (if a false (if b true false)) 0 1)))
EOF
"$compiler" run bool_short.ruyi >/dev/null 2>err
cat > bit_ops.ruyi <<'EOF'
(module bitops
  (fn start () i32
    (let a u8 (& (int u8 12) (int u8 10)))
    (let b u8 (| (int u8 12) (int u8 10)))
    (let c u8 (^ (int u8 12) (int u8 10)))
    (let d u8 (<< (int u8 1) (int u8 3)))
    (let e u8 (>> (int u8 8) (int u8 3)))
    (let f i8 (>> (int i8 -8) (int i8 2)))
    (let g i8 (& (int i8 -1) (int i8 15)))
    (if (if (= a (int u8 8))
          (if (= b (int u8 14))
            (if (= c (int u8 6))
              (if (= d (int u8 8))
                (if (= e (int u8 1))
                  (if (= f (int i8 -2)) (= g (int i8 15)) false)
                  false)
                false)
              false)
            false)
          false)
      0 1)))
EOF
"$compiler" run bit_ops.ruyi >/dev/null 2>err
cat > bit_shift.ruyi <<'EOF'
(module bitshift
  (fn start () i32
    (let x u8 (<< (int u8 1) (int u8 8)))
    (if (= x (int u8 0)) 0 1)))
EOF
if "$compiler" run bit_shift.ruyi >/dev/null 2>err; then exit 1; fi
printf 'hello world' > sandbox/data.txt
"$compiler" compile fs_read.ruyi -o fs_read.rbc
"$compiler" run fs_read.rbc --root sandbox >out 2>err
test "$(cat out)" = "hello world"

cat > proc_out.ruyi <<'RUYI'
(module procout (import std.process) (import std.io)
  (fn start () i32 (effects process.exec io.write)
    (match (std.process.run "/bin/echo" (array_of string "hello"))
      (ok out (block (let w (result unit) (std.io.print (field out stdout))) (field out code)))
      (err e 3))))
RUYI
status=0; "$compiler" run proc_out.ruyi >out 2>err || status=$?
test "$status" -eq 0
test "$(cat out)" = "hello"
cat > proc_args.ruyi <<'RUYI'
(module procargs (import std.process) (import std.io)
  (fn start () i32 (effects process.exec io.write)
    (match (std.process.run "/bin/echo" (array_of string "a; echo pwned"))
      (ok out (block (let w (result unit) (std.io.print (field out stdout))) 0))
      (err e 4))))
RUYI
status=0; "$compiler" run proc_args.ruyi >out 2>err || status=$?
test "$status" -eq 0
test "$(cat out)" = "a; echo pwned"
cat > proc_stderr.ruyi <<'RUYI'
(module procstderr (import std.process)
  (fn start () i32 (effects process.exec)
    (match (std.process.run "/bin/cat" (array_of string "missing-proc-file"))
      (ok out (if (> (len (utf8_bytes (field out stderr))) 0) (if (= (field out code) 1) 0 5) 6))
      (err e 7))))
RUYI
status=0; "$compiler" run proc_stderr.ruyi >/dev/null 2>err || status=$?
test "$status" -eq 0
cat > proc_stdin.ruyi <<'RUYI'
(module procstdin (import std.process) (import std.io)
  (fn start () i32 (effects process.exec io.write)
    (match (std.process.run_with "/bin/cat" (array_of string) "" "abc" (array_of string))
      (ok out (block (let w (result unit) (std.io.print (field out stdout))) 0))
      (err e 8))))
RUYI
status=0; "$compiler" run proc_stdin.ruyi >out 2>err || status=$?
test "$status" -eq 0
test "$(cat out)" = "abc"
cat > proc_cwd.ruyi <<'RUYI'
(module proccwd (import std.process) (import std.io)
  (fn start () i32 (effects process.exec io.write)
    (match (std.process.run_with "/bin/pwd" (array_of string) "sub" "" (array_of string))
      (ok out (block (let w (result unit) (std.io.print (field out stdout))) 0))
      (err e 9))))
RUYI
status=0; "$compiler" run proc_cwd.ruyi --root sandbox >out 2>err || status=$?
test "$status" -eq 0
test "$(cat out)" = "$(cd sandbox/sub && pwd -P)"
cat > proc_cwd_escape.ruyi <<'RUYI'
(module proccwd2 (import std.process)
  (fn start () i32 (effects process.exec)
    (match (std.process.run_with "/bin/pwd" (array_of string) "../" "" (array_of string))
      (ok out 1)
      (err e (if (= e .Denied) 0 2)))))
RUYI
status=0; "$compiler" run proc_cwd_escape.ruyi --root sandbox >/dev/null 2>err || status=$?
test "$status" -eq 0
cat > proc_env.ruyi <<'RUYI'
(module procenv (import std.process)
  (fn start () i32 (effects process.exec)
    (match (std.process.run_with "/usr/bin/env" (array_of string) "" "" (array_of string "RUYI_PROC=yes"))
      (ok out (if (= (len (utf8_bytes (field out stdout))) 14) 0 4))
      (err e 5))))
RUYI
status=0; "$compiler" run proc_env.ruyi >/dev/null 2>err || status=$?
test "$status" -eq 0
cat > proc_missing.ruyi <<'RUYI'
(module procmiss (import std.process)
  (fn start () i32 (effects process.exec)
    (match (std.process.run "/no/such/ruyi-prog" (array_of string))
      (ok out 1)
      (err e (if (= e .NotFound) 0 2)))))
RUYI
status=0; "$compiler" run proc_missing.ruyi >/dev/null 2>err || status=$?
test "$status" -eq 0
cat > proc_exit.ruyi <<'RUYI'
(module procexit (import std.process)
  (fn start () i32 (effects process.exec)
    (match (std.process.run "/bin/false" (array_of string))
      (ok out (field out code))
      (err e 3))))
RUYI
status=0; "$compiler" run proc_exit.ruyi >/dev/null 2>err || status=$?
test "$status" -eq 1
cat > proc_sleep.ruyi <<'RUYI'
(module procsleep (import std.process)
  (fn start () i32 (effects process.exec)
    (match (std.process.run "/bin/sleep" (array_of string "5"))
      (ok out 1)
      (err e 0))))
RUYI
status=0; RUYI_PROC_TIMEOUT_MS=100 "$compiler" run proc_sleep.ruyi >/dev/null 2>err || status=$?
test "$status" -eq 0

cat > proc_stream.ruyi <<'RUYI'
(module procstream (import std.process) (import std.io)
  (fn start () i32 (effects process.exec io.write)
    (match (std.process.spawn "/bin/sh" (array_of string "-c" "printf hello; exit 7") "" (array_of string))
      (ok h (block
        (let out StringBuilder (sb_new))
        (var done bool false)
        (while (not done)
          (block
            (match (std.process.read_stdout h (int usize 64))
              (ok chunk
                (if (= (len chunk) (int usize 0))
                  (set done true)
                  (for b chunk (sb_append_byte out b))))
              (err e (set done true)))))
        (let w (result unit) (std.io.print (sb_build out)))
        (match (std.process.wait h)
          (ok st (if (= (field st code) (int i32 7))
                  (block (let c (result unit) (std.process.close h)) 0)
                  1))
          (err e 2))))
      (err e 3))))
RUYI
status=0; "$compiler" run proc_stream.ruyi --audit proc-stream-audit.jsonl >out 2>err || status=$?
test "$status" -eq 0
test "$(cat out)" = "hello"
cat > proc_stream_buffered.ruyi <<'RUYI'
(module procstreambuffered (import std.process) (import std.io)
  (fn start () i32 (effects process.exec io.write)
    (match (std.process.spawn "/bin/echo" (array_of string "after") "" (array_of string))
      (ok h (block
        (match (std.process.wait h)
          (ok st (block
            (let got StringBuilder (sb_new))
            (var done bool false)
            (while (not done)
              (block
                (match (std.process.read_stdout h (int usize 64))
                  (ok chunk
                    (if (= (len chunk) (int usize 0))
                      (set done true)
                      (for b chunk (sb_append_byte got b))))
                  (err e (set done true)))))
            (let w (result unit) (std.io.print (sb_build got)))
            (let c (result unit) (std.process.close h))
            0))
          (err e 1))))
      (err e 2))))
RUYI
status=0; "$compiler" run proc_stream_buffered.ruyi >out 2>err || status=$?
test "$status" -eq 0
test "$(cat out)" = "after"
grep -q '"cap":"process.spawn"' proc-stream-audit.jsonl
grep -q '"cap":"process.wait"' proc-stream-audit.jsonl
cat > proc_stream_err.ruyi <<'RUYI'
(module procstreamerr (import std.process) (import std.io)
  (fn start () i32 (effects process.exec io.write)
    (match (std.process.spawn "/bin/sh" (array_of string "-c" "printf oops >&2; exit 3") "" (array_of string))
      (ok h (block
        (let got StringBuilder (sb_new))
        (var done bool false)
        (while (not done)
          (block
            (match (std.process.read_stderr h (int usize 64))
              (ok chunk
                (if (= (len chunk) (int usize 0))
                  (set done true)
                  (for b chunk (sb_append_byte got b))))
              (err e (set done true)))))
        (let w (result unit) (std.io.print (sb_build got)))
        (match (std.process.wait h)
          (ok st (if (= (field st code) (int i32 3))
                  (block (let c (result unit) (std.process.close h)) 0)
                  1))
          (err e 2))))
      (err e 3))))
RUYI
status=0; "$compiler" run proc_stream_err.ruyi >out 2>err || status=$?
test "$status" -eq 0
test "$(cat out)" = "oops"
cat > proc_stream_cancel.ruyi <<'RUYI'
(module procstreamkill (import std.process) (import std.text)
  (fn start () i32 (effects process.exec)
    (match (std.process.spawn "/bin/cat" (array_of string) "" (array_of string))
      (ok h (block
        (let w (result unit) (std.process.write_stdin h "abc"))
        (let got StringBuilder (sb_new))
        (var done bool false)
        (while (not done)
          (block
            (match (std.process.read_stdout h (int usize 3))
              (ok chunk
                (if (= (len chunk) (int usize 0))
                  (set done true)
                  (for b chunk (sb_append_byte got b))))
              (err e (set done true)))))
        (let text string (sb_build got))
        (let k (result unit) (std.process.kill h))
        (if (std.text.equals text "abc")
          (match (std.process.wait h)
            (ok st (if (= (field st signal) (int i32 15))
                    (block (let c (result unit) (std.process.close h)) 0)
                    1))
            (err e 2))
          (block (let c (result unit) (std.process.close h)) 2))))
      (err e 3))))
RUYI
status=0; "$compiler" run proc_stream_cancel.ruyi --audit proc-cancel-audit.jsonl >/dev/null 2>err || status=$?
test "$status" -eq 0
grep -q '"cap":"process.write"' proc-cancel-audit.jsonl
grep -q '"cap":"process.kill"' proc-cancel-audit.jsonl
status=0; "$compiler" run proc_out.ruyi --audit proc-audit.jsonl >/dev/null 2>err || status=$?
test "$status" -eq 0
grep -q '"cap":"process.exec"' proc-audit.jsonl
# 可执行文件允许名单：完整路径或 basename 精确匹配。
status=0; "$compiler" run proc_out.ruyi --allow-proc echo >/dev/null 2>err || status=$?
test "$status" -eq 0
status=0; "$compiler" run proc_out.ruyi --allow-proc /bin/true >/dev/null 2>err || status=$?
test "$status" -eq 3

# 环境变量允许名单：未列出的变量读取返回 Denied。
status=0; RUYI_ENV_TEST=value "$compiler" run host.ruyi --allow-env RUYI_ENV_TEST >/dev/null 2>err || status=$?
test "$status" -eq 3
status=0; RUYI_ENV_TEST=value "$compiler" run host.ruyi --allow-env OTHER >/dev/null 2>err || status=$?
test "$status" -eq 4

cat > net_dns.ruyi <<'RUYI'
(module netdns (import std.net)
  (fn start () i32 (effects net.connect)
    (match (std.net.dns "127.0.0.1")
      (ok names (if (= (len names) 1) 0 1))
      (err e 9))))
RUYI
status=0; "$compiler" run net_dns.ruyi >/dev/null 2>err || status=$?
test "$status" -eq 0
# 主机允许名单对 connect/listen/dns 生效，比较不区分大小写。
status=0; "$compiler" run net_dns.ruyi --allow-host 127.0.0.1 >/dev/null 2>err || status=$?
test "$status" -eq 0
status=0; "$compiler" run net_dns.ruyi --allow-host example.com >/dev/null 2>err || status=$?
test "$status" -eq 9
cat > net_server.ruyi <<'RUYI'
(module netserver (import std.net) (import std.env) (import std.text)
  (fn start () i32 (effects net.listen net.connect env.read)
    (match (std.env.get "RUYI_TEST_PORT")
      (ok text
        (match (std.text.parse_u32 text)
          (ok n
            (match (convert u16 n)
              (ok port
                (match (std.net.listen "127.0.0.1" port)
                  (ok listener
                    (match (std.net.accept listener)
                      (ok conn
                        (match (std.net.read conn 16)
                          (ok data
                            (match (std.net.write_bytes conn data)
                              (ok u 0)
                              (err e 5)))
                          (err e 6)))
                      (err e 7)))
                  (err e 8)))
              (err e 9)))
          (err e 10)))
      (err e 11))))
RUYI
cat > net_client.ruyi <<'RUYI'
(module netclient (import std.net) (import std.env) (import std.text)
  (fn start () i32 (effects net.connect env.read)
    (match (std.env.get "RUYI_TEST_PORT")
      (ok text
        (match (std.text.parse_u32 text)
          (ok n
            (match (convert u16 n)
              (ok port
                (match (std.net.connect "127.0.0.1" port)
                  (ok conn
                    (match (std.net.write conn "ping")
                      (ok u
                        (match (std.net.read conn 16)
                          (ok data (if (= (len data) 4) 0 4))
                          (err e 5)))
                      (err e 6)))
                  (err e 7)))
              (err e 8)))
          (err e 9)))
      (err e 10))))
RUYI
"$compiler" compile net_server.ruyi -o net_server.rbc
"$compiler" compile net_client.ruyi -o net_client.rbc
port=$((30000 + RANDOM % 20000))
RUYI_TEST_PORT=$port timeout 10 "$compiler" run net_server.rbc >/dev/null 2>net-server-err &
server_pid=$!
connected=0
for _ in $(seq 1 30); do
  if RUYI_TEST_PORT=$port "$compiler" run net_client.rbc >/dev/null 2>err; then connected=1; break; fi
  sleep 0.05
done
wait "$server_pid"
test "$connected" -eq 1
cat > net_timeout.ruyi <<'RUYI'
(module nettimeout (import std.net) (import std.env) (import std.text)
  (fn start () i32 (effects net.connect env.read)
    (match (std.env.get "RUYI_TEST_PORT")
      (ok text
        (match (std.text.parse_u32 text)
          (ok n
            (match (convert u16 n)
              (ok port
                (match (std.net.connect "127.0.0.1" port)
                  (ok conn
                    (match (std.net.read conn 16)
                      (ok data 1)
                      (err e 0)))
                  (err e 7)))
              (err e 8)))
          (err e 9)))
      (err e 10))))
RUYI
cat > net_hold.ruyi <<'RUYI'
(module nethold (import std.net) (import std.env) (import std.text) (import std.process)
  (fn start () i32 (effects net.listen net.connect env.read process.exec)
    (match (std.env.get "RUYI_TEST_PORT")
      (ok text
        (match (std.text.parse_u32 text)
          (ok n
            (match (convert u16 n)
              (ok port
                (match (std.net.listen "127.0.0.1" port)
                  (ok listener
                    (match (std.net.accept listener)
                      (ok conn
                        (match (std.process.run "/bin/sleep" (array_of string "1"))
                          (ok out 0)
                          (err e 5)))
                      (err e 6)))
                  (err e 7)))
              (err e 8)))
          (err e 9)))
      (err e 10))))
RUYI
"$compiler" compile net_hold.ruyi -o net_hold.rbc
port=$((30000 + RANDOM % 20000))
RUYI_TEST_PORT=$port timeout 10 "$compiler" run net_hold.rbc >/dev/null 2>net-hold-err &
server_pid=$!
timed_out=0
for _ in $(seq 1 30); do
  if RUYI_NET_TIMEOUT_MS=100 RUYI_TEST_PORT=$port "$compiler" run net_timeout.ruyi >/dev/null 2>err; then timed_out=1; break; fi
  sleep 0.05
done
wait "$server_pid"
test "$timed_out" -eq 1
cat > net_refused.ruyi <<'RUYI'
(module netrefused (import std.net) (import std.env) (import std.text)
  (fn start () i32 (effects net.connect env.read)
    (match (std.env.get "RUYI_TEST_REFUSED_PORT")
      (ok text
        (match (std.text.parse_u32 text)
          (ok n
            (match (convert u16 n)
              (ok port
                (match (std.net.connect "127.0.0.1" port)
                  (ok conn 1)
                  (err e 0)))
              (err e 8)))
          (err e 9)))
      (err e 10))))
RUYI
status=0; RUYI_TEST_REFUSED_PORT=1 "$compiler" run net_refused.ruyi >/dev/null 2>err || status=$?
test "$status" -eq 0
status=0; "$compiler" run net_dns.ruyi --audit net-audit.jsonl >/dev/null 2>err || status=$?
test "$status" -eq 0
grep -q '"cap":"net.dns"' net-audit.jsonl

cat > limits.ruyi <<'EOF'
(module limits (import std.env)
  (fn start () i32 (effects env.read)
    (match (std.env.get "RUYI_BIG_ENV")
      (ok value 1)
      (err e (if (= e .Denied) 8 0)))))
EOF
big=$(head -c 70000 /dev/zero | tr '\0' a)
status=0
RUYI_BIG_ENV="$big" "$compiler" run limits.ruyi >/dev/null 2>err || status=$?
test "$status" -eq 8

# VM 内存配额按存活字节计算；超限返回受控错误，不 panic。
cat > mem.ruyi <<'EOF'
(module mem
  (fn start () i32
    (let v (vec i32) (vec_new i32))
    (var i i32 0)
    (while (< i 1000000)
      (block (vec_push v i) (set i (+ i 1))))
    0))
EOF
if "$compiler" run mem.ruyi --max-memory-mib 1 >/dev/null 2>err; then exit 1; fi
grep -q 'memory limit exceeded' err
"$compiler" run mem.ruyi --max-memory-mib 64 >/dev/null 2>err

cat > types.ruyi <<'END_RUYI'
(module types (import std.math)
  (fn row () (record (samples (array 2 f32)) (score i32))
    (record_of ((score i32 (std.math.square_i32 3))
                (samples (array 2 f32) (array_of f32 (float f32 -0) (float f32 1.25e+1))))))
  (fn value ((r (record (score i32) (samples (array 2 f32))))) f32
    (* (at (field r samples) 1) (float f32 2)))
  (fn last ((s (slice i32))) i32 (at s (- (len s) 1)))
  (fn empty () usize (len (array_of bool)))
  (fn total () i32
    (var n i32 0)
    (for x (array_of i32 1 2 3) (set n (+ n x)))
    n)
  (fn smaller () bool
    (< (- (float f64 1) (float f64 1e-1)) (float f64 1)))
  (fn start () i32
    (if (= (value (row)) (float f32 25))
      (if (smaller) (return (total))))
    -1))
END_RUYI
"$compiler" compile types.ruyi
for input in types.ruyi types.rbc; do
    status=0; "$compiler" run "$input" || status=$?; test "$status" -eq 6
done
cat > bounds.ruyi <<'END_RUYI'
(module bounds (fn run () i32 (at (array_of i32) 0)))
END_RUYI
if "$compiler" run bounds.ruyi --entry run 2>err; then exit 1; fi
test -s err
cat > strings.ruyi <<'RUYI'
(module strings (import std.text)
  (fn number ((text string)) u32
    (match (std.text.parse_u32 text)
      (ok n n)
      (err e 0)))
  (fn bytes () usize (len (utf8_bytes "如意 (\"\n)")))
  (fn main_value () i32
    (if (= (number "4294967295") 4294967295)
      (if (= (number "4294967296") 0)
        (if (= (number "3x") 0)
          (if (= (bytes) 11) (return 17)))))
    1))
RUYI
"$compiler" verify strings.ruyi
"$compiler" compile strings.ruyi
status=0
"$compiler" run strings.rbc --entry main_value || status=$?
test "$status" -eq 17
# A compiled package is self-contained; execution does not require sources or a toolchain.
mv strings.rbc detached-image
rm strings.ruyi
status=0; PATH=/nonexistent "$compiler" run detached-image --entry main_value || status=$?
test "$status" -eq 17
head -c 5 detached-image > truncated.rbc
if "$compiler" run truncated.rbc 2>err; then exit 1; fi
test -s err
printf '(module sticky (fn start () i32 0))\n' > sticky.ruyi
if "$compiler" compile sticky.ruyi -o sticky.ruyi 2>err; then exit 1; fi
"$compiler" verify sticky.ruyi
# Keep the producer open: prefix acceptance and a semantic rejection must precede EOF.
coproc VERIFY { "$compiler" verify - 2>stream-error; }
pid=$VERIFY_PID
exec {input}>&"${VERIFY[1]}" {output}<&"${VERIFY[0]}"
printf '(module m (fn start () i32 (let x bool ' >&"$input"
IFS= read -r -t 5 reply <&"$output"; [[ $reply == *'"prefix"'* ]]
printf '42 ' >&"$input"
if IFS= read -r -t 5 reply <&"$output"; then echo "invalid prefix accepted: $reply" >&2; exit 1; fi
kill -0 "$pid" 2>/dev/null && { test -s stream-error || exit 1; }
if wait "$pid"; then exit 1; fi
test -s stream-error
printf '(module ok_module)' | "$compiler" verify | grep -q '"complete"'
# 流式输出带上光标类型、期望类型和作用域内的补全候选。
printf '(module m (errtype E NotFound) (fn start () (result i32 E) (err ' \
  | "$compiler" verify - >preview.json 2>/dev/null || true
grep -q '"focus_kind":"tag"' preview.json
grep -q '"expected_error":"E"' preview.json
grep -q '\.NotFound' preview.json

cat > vec.ruyi <<'EOF'
(module vectest (import std.io)
  (fn start () i32 (effects io.write)
    (let v (vec i32) (vec_of i32 1 2))
    (vec_push v 3)
    (vec_set v (int usize 1) 20)
    (let n usize (len v))
    (var total i32 0)
    (for x v (set total (+ total x)))
    (let out (result unit) (std.io.print (format "{} {} {}" n total (at v (int usize 1)))))
    (let nl (result unit) (std.io.print "\n"))
    (match (vec_pop v)
      (ok last (if (= last 3) 0 1))
      (err e 2))))
EOF
"$compiler" verify vec.ruyi
"$compiler" compile vec.ruyi -o vec.rbc
status=0; "$compiler" run vec.rbc >out 2>err || status=$?
test "$status" -eq 0
test "$(cat out)" = "3 24 20"
cat > vec_empty.ruyi <<'EOF'
(module vecempty
  (fn start () i32
    (let v (vec string) (vec_new string))
    (vec_clear v)
    (match (vec_pop v)
      (ok x 1)
      (err e (if (= e .EndOfInput) 0 2)))))
EOF
"$compiler" run vec_empty.ruyi >/dev/null 2>err
cat > vec_bounds.ruyi <<'EOF'
(module vecbounds
  (fn start () i32
    (let v (vec i32) (vec_of i32 1))
    (vec_set v (int usize 3) 9)
    0))
EOF
if "$compiler" run vec_bounds.ruyi 2>err; then exit 1; fi
grep -q 'IndexOutOfBounds' err

cat > builder.ruyi <<'EOF'
(module buildertest (import std.io)
  (fn start () i32 (effects io.write)
    (let b StringBuilder (sb_new))
    (sb_append b "ab")
    (sb_append_byte b 99)
    (let n usize (sb_len b))
    (let s string (sb_build b))
    (let out (result unit) (std.io.print s))
    (let nl (result unit) (std.io.print "\n"))
    (if (= n (int usize 3)) 0 1)))
EOF
"$compiler" run builder.ruyi >out 2>err
test "$(cat out)" = "abc"

cat > fmt.ruyi <<'EOF'
(module fmttest (import std.io)
  (fn line ((s string)) i32 (effects io.write)
    (let out (result unit) (std.io.print s))
    (let nl (result unit) (std.io.print "\n"))
    0)
  (fn start () i32 (effects io.write)
    (let a i32 (line (format "{} {} {}" (int i64 42) (float f64 3.5) true)))
    (let b i32 (line (format "{1}-{0}" "a" "b")))
    (let c i32 (line (format "{{{}}}" (int i32 7))))
    (let d i32 (line (format "{:x} {:X} {:o} {:b}" (int i32 255) (int i32 255) (int i32 255) (int i32 255))))
    (let e i32 (line (format "{:.2} {:.0}" (float f64 3.14159) (float f64 2.6))))
    0))
EOF
"$compiler" run fmt.ruyi >out 2>err
printf '42 3.5 true\nb-a\n{7}\nff FF 377 11111111\n3.14 3\n' > expected
cmp out expected

cat > text.ruyi <<'EOF'
(module texttest (import std.text) (import std.io)
  (fn line ((s string)) i32 (effects io.write)
    (let out (result unit) (std.io.print s))
    (let nl (result unit) (std.io.print "\n"))
    0)
  (fn start () i32 (effects io.write)
    (let a i32 (line (std.text.join "-" (array_of string "a" "b" "c"))))
    (let b i32 (line (std.text.format2 "{}={}" "k" "v")))
    (let c i32 (line (std.text.from_int (int i64 9))))
    (let d i32 (line (std.text.from_bool true)))
    (let e i32 (line (std.text.from_float (float f64 1.5))))
    (let builder StringBuilder (std.text.builder))
    (std.text.append builder "x")
    (std.text.append_byte builder 121)
    (if (= (std.text.length builder) (int usize 2))
      (line (std.text.build builder))
      (line "bad"))))
EOF
"$compiler" run text.ruyi >out 2>err
printf 'a-b-c\nk=v\n9\ntrue\n1.5\nxy\n' > expected
cmp out expected

cat > json.ruyi <<'EOF'
(module jsontest (import std.io)
  (fn line ((s string)) i32 (effects io.write)
    (let out (result unit) (std.io.print s))
    (let nl (result unit) (std.io.print "\n"))
    0)
  (fn start () i32 (effects io.write)
    (match (json_parse "{\"a\":[1,2.5],\"s\":\"h\\u00e9\",\"n\":null}")
      (ok j
        (block
          (let a i32 (line (json_serialize j)))
          (let b i32 (line (json_type j)))
          (let c i32 (line (format "{}" (json_len j))))
          (match (json_get j "a")
            (ok arr
              (block
                (let d i32 (line (json_serialize arr)))
                (match (json_index arr (int usize 1))
                  (ok second
                    (match (json_as_float second)
                      (ok f (line (format "{}" f)))
                      (err err1 4)))
                  (err err2 5))))
            (err err3 6))
          (match (json_validate "{\"type\":\"object\",\"required\":[\"a\"],\"properties\":{\"a\":{\"type\":\"array\",\"items\":{\"type\":\"number\"}}}}" j)
            (ok u (line "valid"))
            (err err4 (line "invalid1")))
          (match (json_validate "{\"required\":[\"b\"]}" j)
            (ok u (line "invalid2"))
            (err err5 (line "rejected")))
          (let o Json
            (json_object "k" (json_of_int (int i64 7)) "arr" (json_array (json_of_string "x") (json_null))))
          (let g i32 (line (json_serialize o)))
          (match (json_parse "[1,]")
            (ok bad (line "bad"))
            (err err6 (if (= err6 .Invalid) (line "syntax") 10)))))
      (err err7 11))))
EOF
"$compiler" verify json.ruyi
"$compiler" compile json.ruyi -o json.rbc
status=0; "$compiler" run json.rbc >out 2>err || status=$?
test "$status" -eq 0
printf '{"a":[1,2.5],"s":"h\xc3\xa9","n":null}\nobject\n3\n[1,2.5]\n2.5\nvalid\nrejected\n{"k":7,"arr":["x",null]}\nsyntax\n' > expected
cmp out expected

# 命名错误类型跨包保留所属类型身份，并通过 includes 组合。
mkdir named && cd named
mkdir -p pkg
cat > pkg/store.ruyi <<'EOF'
(module store
  (errtype StoreError Missing)
  (fn read ((id i32)) (result i32 StoreError)
    (if (= id 0) (return (err .Missing)))
    (ok id)))
EOF
read -r digest _ < <(sha256sum pkg/store.ruyi)
printf '(packages (root app (store)) (pkg store pkg/store.ruyi %s ()))\n' "$digest" > ruyi.pkg
cat > app.ruyi <<'EOF'
(module app (import store)
  (errtype AppError (includes store.StoreError) InvalidPath)
  (fn load ((id i32)) (result i32 AppError)
    (ok (try (store.read id))))
  (fn classify ((id i32)) i32
    (match (load id)
      (ok n n)
      (err e (if (= e store.StoreError.Missing) 7 0))))
  (fn start () i32 (classify 0))
  (fn nonzero () i32 (classify 1)))
EOF
"$compiler" verify app.ruyi
"$compiler" compile app.ruyi -o named.rbc
status=0; "$compiler" run named.rbc --entry start || status=$?
test "$status" -eq 7
status=0; "$compiler" run named.rbc --entry nonzero || status=$?
test "$status" -eq 1
# 成员结果不能不经 try 直接当作父类型返回。
sed 's/(ok (try (store.read id)))/(store.read id)/' app.ruyi > broken.ruyi
if "$compiler" verify broken.ruyi 2>err; then exit 1; fi
grep -q 'expected' err
