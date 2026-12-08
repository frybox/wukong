#!/usr/bin/env bash
set -eu
compiler=$(realpath "$1")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
cat > util.ruyi <<'EOF'
(module util (import std.math)
  (fn score ((n i32)) (result i32)
    (if (< n 0) (then (return (err Invalid))))
    (return (ok (call std.math.square_i32 n)))))
EOF
read -r digest _ < <(sha256sum util.ruyi)
printf '(packages (root demo (util)) (pkg util util.ruyi %s ()))\n' "$digest" > ruyi.pkg
cat > demo.ruyi <<'EOF'
(module demo (import util)
  (fn get ((n i32)) (result i32)
    (return (ok (+ (try (call util.score n)) 1))))
  (fn run () i32
    (var n i32 0)
    (while (< n 3) (set n (+ n 1)))
    (match (call get n)
      (ok x (return x))
      (err e (return 99)))))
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
    (return (ok (try (call std.io.read cap))))))
EOF
"$compiler" compile io.ruyi
sed 's/(effects file.read)//' io.ruyi > pure.ruyi
if "$compiler" verify pure.ruyi 2>err; then exit 1; fi
grep -q 'file.read' err

cat > types.ruyi <<'END_RUYI'
(module types (import std.math)
  (fn row () (record (samples (array 2 f32)) (score i32))
    (return (record_of ((score i32 (call std.math.square_i32 3))
                        (samples (array 2 f32) (array_of f32 (float f32 -0) (float f32 1.25e+1)))))))
  (fn value ((r (record (score i32) (samples (array 2 f32))))) f32
    (return (* (at (field r samples) 1) (float f32 2))))
  (fn last ((s (slice i32))) i32 (return (at s (- (len s) 1))))
  (fn empty () usize (return (len (array_of bool))))
  (fn total () i32
    (var n i32 0)
    (for x (array_of i32 1 2 3) (set n (+ n x)))
    (return n))
  (fn smaller () bool
    (return (< (- (float f64 1) (float f64 1e-1)) (float f64 1))))
  (fn start () i32
    (if (= (call value (call row)) (float f32 25))
      (then (if (call smaller) (then (return (call total))))))
    (return -1)))
END_RUYI
"$compiler" compile types.ruyi
for input in types.ruyi types.rbc; do
    status=0; "$compiler" run "$input" || status=$?; test "$status" -eq 6
done
cat > bounds.ruyi <<'END_RUYI'
(module bounds (fn run () i32 (return (at (array_of i32) 0))))
END_RUYI
if "$compiler" run bounds.ruyi --entry run 2>err; then exit 1; fi
test -s err
cat > strings.ruyi <<'RUYI'
(module strings (import std.text)
  (fn number ((text string)) u32
    (match (call std.text.parse_u32 text)
      (ok n (return n))
      (err e (return 0))))
  (fn bytes () usize (return (len (utf8_bytes "如意 (\"\n)"))))
  (fn main_value () i32
    (if (= (call number "4294967295") 4294967295)
      (then (if (= (call number "4294967296") 0)
        (then (if (= (call number "3x") 0)
          (then (if (= (call bytes) 11) (then (return 17)))))))))
    (return 1)))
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
printf '(module sticky (fn start () i32 (return 0)))\n' > sticky.ruyi
if "$compiler" compile sticky.ruyi -o sticky.ruyi 2>err; then exit 1; fi
"$compiler" verify sticky.ruyi
# Keep the producer open: prefix acceptance and a semantic rejection must precede EOF.
coproc VERIFY { "$compiler" verify - 2>stream-error; }
pid=$VERIFY_PID
exec {input}>&"${VERIFY[1]}" {output}<&"${VERIFY[0]}"
printf '(module m (fn start () i32 (return ' >&"$input"
IFS= read -r -t 5 reply <&"$output"; [[ $reply == *'"prefix"'* ]]
printf 'false)' >&"$input"
if IFS= read -r -t 5 reply <&"$output"; then echo "invalid prefix accepted: $reply" >&2; exit 1; fi
kill -0 "$pid" 2>/dev/null && { test -s stream-error || exit 1; }
if wait "$pid"; then exit 1; fi
test -s stream-error
printf '(module ok_module)' | "$compiler" verify | grep -q '"complete"'
