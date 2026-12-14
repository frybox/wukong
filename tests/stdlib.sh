#!/usr/bin/env bash
# M8 验收：文本、JSON、集合、时钟和随机标准库。
set -eu
compiler=$(realpath "$1")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"

cat > stdlib.ruyi <<'EOF'
(module stdlib
  (import std.text)
  (import std.json)
  (import std.collections)
  (import std.clock)
  (import std.random)
  (fn start () i32
    (effects io.write clock.read random.read)
    (block
      (write_out (format "trim={}\n" (std.text.trim " \t hi \n")))
      (write_out (format "upper={}\n" (std.text.to_upper "aZ1")))
      (write_out (format "lower={}\n" (std.text.to_lower "Az1")))
      (if (std.text.starts_with "hello" "he")
        (write_out "starts=yes\n")
        (write_out "starts=no\n"))
      (if (std.text.ends_with "hello" "lo")
        (write_out "ends=yes\n")
        (write_out "ends=no\n"))
      (if (std.text.contains "hello" "ell")
        (write_out "contains=yes\n")
        (write_out "contains=no\n"))
      (match (std.text.index_of "hello" "lo")
        (ok i (write_out (format "index={}\n" i)))
        (err e (write_out "index=err\n")))
      (write_out (format "repeat={}\n" (std.text.repeat "xy" 3)))
      (write_out (format "split={}\n" (std.text.join "|" (std.text.split "a,b,c" ","))))
      (write_out (format "replace={}\n" (std.text.replace "a-b-a" "a" "x")))
      (match (std.text.substring "hello" 1 4)
        (ok part (write_out (format "substring={}\n" part)))
        (err e (write_out "substring=err\n")))
      (match (std.text.substring "hi" 2 1)
        (ok part (write_out "substring-bad=yes\n"))
        (err e (write_out "substring-bad=no\n")))
      (write_out (format "hex={}\n" (std.text.to_hex "Hi")))
      (match (std.text.from_hex "4869")
        (ok decoded (write_out (format "unhex={}\n" decoded)))
        (err e (write_out "unhex=err\n")))
      (match (std.text.from_hex "4")
        (ok decoded (write_out "unhex-bad=yes\n"))
        (err e (write_out "unhex-bad=no\n")))
      (match (std.json.parse "{\"n\":7,\"s\":\"x\",\"flag\":true,\"items\":[10,20]}")
        (ok doc
          (block
            (match (std.json.get_int doc "n")
              (ok n (write_out (format "int={}\n" n)))
              (err e (write_out "int=err\n")))
            (match (std.json.get_string doc "s")
              (ok s (write_out (format "string={}\n" s)))
              (err e (write_out "string=err\n")))
            (match (std.json.get_bool doc "flag")
              (ok b (if b (write_out "bool=yes\n") (write_out "bool=no\n")))
              (err e (write_out "bool=err\n")))
            (write_out (format "length={}\n" (std.json.length doc)))
            (match (std.json.get doc "items")
              (ok items
                (match (std.json.index items 1)
                  (ok second
                    (match (std.json.as_int second)
                      (ok n (write_out (format "second={}\n" n)))
                      (err e (write_out "second=err\n"))))
                  (err e (write_out "second=err\n"))))
              (err e (write_out "second=err\n")))))
        (err e (write_out "parse=err\n")))
      (if (std.collections.contains (array_of string "a" "b") "b")
        (write_out "collection=yes\n")
        (write_out "collection=no\n"))
      (match (std.collections.index_of (array_of string "a" "b") "b")
        (ok i (write_out (format "position={}\n" i)))
        (err e (write_out "position=err\n")))
      (match (std.clock.unix_ms)
        (ok ms (if (> ms 0) (write_out "clock=ok\n") (write_out "clock=bad\n")))
        (err e (write_out "clock=bad\n")))
      (match (std.random.below 10)
        (ok n (if (< n 10) (write_out "random=ok\n") (write_out "random=bad\n")))
        (err e (write_out "random=bad\n")))
      0))
  (fn invalid () i32
    (effects random.read)
    (match (std.random.below 0)
      (ok n 1)
      (err e (if (= e .Invalid) 0 2)))))
EOF

expected=$(cat <<'EOF'
trim=hi
upper=AZ1
lower=az1
starts=yes
ends=yes
contains=yes
index=3
repeat=xyxyxy
split=a|b|c
replace=x-b-x
substring=ell
substring-bad=no
hex=4869
unhex=Hi
unhex-bad=no
int=7
string=x
bool=yes
length=4
second=20
collection=yes
position=1
clock=ok
random=ok
EOF
)
out=$("$compiler" run stdlib.ruyi)
test "$out" = "$expected"
"$compiler" run --entry invalid stdlib.ruyi

echo "stdlib: ok"
