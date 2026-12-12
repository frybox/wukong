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
  (fn read ((cap FileReadCap)) (result u8) (effects file.read)
    (ok (try (std.io.read cap)))))
EOF
"$compiler" compile io.ruyi
sed 's/(effects file.read)//' io.ruyi > pure.ruyi
if "$compiler" verify pure.ruyi 2>err; then exit 1; fi
grep -q 'file.read' err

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
