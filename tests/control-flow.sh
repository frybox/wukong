#!/usr/bin/env bash
set -eu
compiler=$(realpath "$1")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
cat > control.ruyi <<'RUYI'
(module control
  (import std.math)
  (fn choose ((x i32)) i32
    (var a i32 0)
    (set a (if (> x 5) 8 9))
    (return a))
  (fn lazy ((take bool)) i32 (return (if take (/ 1 0) (if true 7 (% 1 0)))))
  (fn optional ((take bool)) (result i32)
    (return (ok (if take (try (err Invalid)) 7))))
  (fn quotient ((a i8) (b i8)) i8 (return (/ a b)))
  (fn residue ((a i8) (b i8)) i8 (return (% a b)))
  (fn fdiv ((a f64) (b f64)) f64 (return (/ a b)))
  (fn inclusive ((x i32) (y i32)) bool (return (if (<= x y) (>= x y) false)))
  (fn flow () i32
    (var acc i32 0)
    (for x (array_of i32 1 2 3)
      (let y i32 (call std.math.square_i32 x))
      (if (= x 2)
        (then (let v i32 7) (set acc (+ acc v)))
        (else (let v i32 y) (set acc (+ acc v)))))
    (while (< acc 20) (let delta i32 1) (set acc (+ acc delta)))
    (return acc))
  (fn start () i32
    (if (= (call choose 6) 8) (then) (else (return 1)))
    (if (= (call choose 5) 9) (then) (else (return 2)))
    (if (= (call lazy false) 7) (then) (else (return 3)))
    (match (call optional true) (ok x (return 4)) (err e (if (= e (error Invalid)) (then) (else (return 5)))))
    (if (= (call flow) 20) (then) (else (return 6)))
    (if (= (call quotient -7 3) -2) (then) (else (return 7)))
    (if (= (call residue -7 -3) 2) (then) (else (return 8)))
    (if (= (call residue -128 -1) 0) (then) (else (return 9)))
    (if (call inclusive -2 -2) (then) (else (return 10)))
    (if (<= (int u8 2) 1) (then (return 11)))
    (if (>= (int i32 -5) -4) (then (return 12)))
    (let nan f32 (/ (float f32 0) (float f32 0)))
    (if (<= nan nan) (then (return 13)))
    (if (>= nan nan) (then (return 14)))
    (if (>= (float f64 0) (float f64 -0)) (then) (else (return 15)))
    (return 0)))
RUYI
"$compiler" compile control.ruyi
"$compiler" run control.ruyi
"$compiler" run control.rbc
for body in '(return (add 1 2))' '(return (if (<= true false) 1 0))' '(return (if (>= (int i32 0) (int u32 0)) 1 0))' '(return (if true 8))' '(return (if true 8 false))' '(return (if true (then 8) (else 9)))' '(if true (then (let x i32 8))) (return x)' '(if true (then (return 1)))' '(return (% (float f32 2) (float f32 1)))' '(block (return 1))'; do
    printf '(module invalid (fn f () i32 %s))\n' "$body" > bad.ruyi
    if "$compiler" verify bad.ruyi 2>err; then echo "unexpected acceptance: $body" >&2; exit 1; fi
done
for expr in '(/ 1 0)' '(% 1 0)' '(/ -2147483648 -1)'; do
    printf '(module fault (fn f () i32 (return %s)))\n' "$expr" > trap.ruyi
    "$compiler" compile trap.ruyi
    if "$compiler" run trap.rbc --entry f 2>err; then exit 1; fi
    test -s err
done
