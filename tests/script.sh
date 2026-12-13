#!/usr/bin/env bash
# M6 验收：用户自定义类型、通用模式匹配、表达式/脚本入口和命令行参数。
set -eu
compiler=$(realpath "$1")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"

# 脚本入口：首部 effects 默认作用于所有函数，尾随表达式按顺序执行。
cat > script.ruyi <<'EOF'
(effects io.write)
(fn twice ((x i32)) i32 (* x 2))
(write_out "script start\n")
(let v i32 (twice 21))
(write_out (format "answer={}\n" v))
(return 9)
EOF
"$compiler" verify script.ruyi
status=0
out=$("$compiler" run script.ruyi) || status=$?
test "$status" -eq 9
test "$out" = "$(printf 'script start\nanswer=42')"
"$compiler" compile script.ruyi -o script.rbc
status=0
out=$("$compiler" run script.rbc) || status=$?
test "$status" -eq 9
test "$out" = "$(printf 'script start\nanswer=42')"

# 没有尾随表达式时，脚本直接使用自己声明的 start。
cat > own.ruyi <<'EOF'
(fn start () i32 4)
EOF
status=0
"$compiler" run own.ruyi || status=$?
test "$status" -eq 4

# 声明出现在表达式之后、或 start 与尾随表达式并存都报错。
cat > bad-order.ruyi <<'EOF'
1
(fn f () i32 1)
EOF
if "$compiler" verify bad-order.ruyi 2>err; then exit 1; fi
grep -q 'declaration after script expression' err
cat > bad-start.ruyi <<'EOF'
(fn start () i32 1)
2
EOF
if "$compiler" verify bad-start.ruyi 2>err; then exit 1; fi
grep -q 'trailing expressions' err

# 表达式入口：表达式就是退出码，需要效果时必须显式声明。
status=0
"$compiler" run --expr "(+ 40 2)" || status=$?
test "$status" -eq 42
status=0
out=$("$compiler" run --expr '(block (write_out "expr\n") 6)' --effect io.write) || status=$?
test "$status" -eq 6
test "$out" = "expr"
if "$compiler" run --expr '(write_out "x")' --effect io.write 2>err; then exit 1; fi
grep -q 'expected i32' err
if "$compiler" run --expr '(write_out "x")' 2>err; then exit 1; fi
grep -q 'io.write' err
# --effect 只用于表达式入口。
if "$compiler" run script.ruyi --effect io.write 2>err; then exit 1; fi
grep -q 'ruyi run' err

# 命令行参数：唯一参数声明为 (slice string) 时接收宿主参数，argv[0] 是源或字节码路径。
cat > args.ruyi <<'EOF'
(module args (import std.io)
  (fn start ((args (slice string))) i32 (effects io.write)
    (let n usize (len args))
    (write_out (format "count={}\n" n))
    (write_out (format "argv0={}\n" (at args 0)))
    (if (> n 1) (let seen (result unit) (write_out (format "arg1={}\n" (at args 1)))))
    (match (convert i32 n) (ok v v) (err e 99))))
EOF
status=0
out=$("$compiler" run args.ruyi -- alpha beta) || status=$?
test "$status" -eq 3
test "$out" = "$(printf 'count=3\nargv0=args.ruyi\narg1=alpha')"
"$compiler" compile args.ruyi -o args.rbc
status=0
out=$("$compiler" run args.rbc -- x y z) || status=$?
test "$status" -eq 4
test "$out" = "$(printf 'count=4\nargv0=args.rbc\narg1=x')"

# 脚本也能读取宿主参数。
cat > script-args.ruyi <<'EOF'
(effects env.read)
(let args (slice string) (host_args))
(return (match (convert i32 (len args)) (ok v v) (err e 99)))
EOF
status=0
"$compiler" run script-args.ruyi -- a b || status=$?
test "$status" -eq 3

# 用户记录类型是结构别名，字段访问照常。
cat > record.ruyi <<'EOF'
(module records
  (type Point (record (x i32) (y i32)))
  (type Shape (enum Empty (At (record (x i32) (y i32))) (Tag i32)))
  (fn area ((s Shape)) i32
    (match s
      (Empty 0)
      (At p (+ (field p x) (field p y)))
      (Tag n n)))
  (fn start () i32
    (+ (area (Shape.Empty))
       (+ (area (Shape.At (record_of ((x i32 3) (y i32 4)))))
          (area (Shape.Tag 5))))))
EOF
"$compiler" verify record.ruyi
status=0
"$compiler" run record.ruyi || status=$?
test "$status" -eq 12

# 无载荷枚举可以用 = 比较；载荷枚举必须用 match。
cat > eq.ruyi <<'EOF'
(module eq
  (type Color (enum Red Green Blue))
  (fn start () i32
    (let a Color (Color.Red))
    (if (= a (Color.Red)) (return 3))
    0))
EOF
status=0
"$compiler" run eq.ruyi || status=$?
test "$status" -eq 3
cat > payload-eq.ruyi <<'EOF'
(module eq
  (type Shape (enum (Tag i32)))
  (fn start () i32
    (if (= (Shape.Tag 1) (Shape.Tag 1)) (return 1))
    0))
EOF
if "$compiler" verify payload-eq.ruyi 2>err; then exit 1; fi
grep -q 'match' err

# 枚举匹配必须覆盖所有变体。
cat > missing.ruyi <<'EOF'
(module missing
  (type Color (enum Red Green Blue))
  (fn name ((c Color)) i32
    (match c
      (Red 1)
      (Green 2)))
  (fn start () i32 0))
EOF
if "$compiler" verify missing.ruyi 2>err; then exit 1; fi
grep -q 'missing variant Color.Blue' err

# 重复的匹配臂同样报错。
cat > duplicate.ruyi <<'EOF'
(module duplicate
  (type Color (enum Red Green))
  (fn name ((c Color)) i32
    (match c
      (Red 1)
      (Red 2)
      (Green 3)))
  (fn start () i32 0))
EOF
if "$compiler" verify duplicate.ruyi 2>err; then exit 1; fi
grep -q 'duplicate' err

# bool 也走同一套模式匹配。
cat > bool.ruyi <<'EOF'
(module bools
  (fn flag ((b bool)) i32
    (match b
      (true 1)
      (false 2)))
  (fn start () i32 (+ (flag true) (flag false))))
EOF
status=0
"$compiler" run bool.ruyi || status=$?
test "$status" -eq 3

# 递归枚举：载荷类型可以引用枚举自身。
cat > tree.ruyi <<'EOF'
(module tree
  (type Tree (enum Leaf (Node (record (left Tree) (right Tree)))))
  (fn total ((t Tree)) i32
    (match t
      (Leaf 1)
      (Node n (+ (total (field n left)) (total (field n right))))))
  (fn start () i32
    (total (Tree.Node (record_of ((left Tree (Tree.Leaf)) (right Tree (Tree.Node (record_of ((left Tree (Tree.Leaf)) (right Tree (Tree.Leaf))))))))))))
EOF
status=0
"$compiler" run tree.ruyi || status=$?
test "$status" -eq 3
