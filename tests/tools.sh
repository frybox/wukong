#!/usr/bin/env bash
# M7 验收：工具描述、参数 schema、类型化分发、授权、配额和审计回放。
set -eu
compiler=$(realpath "$1")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"

cat > tools.ruyi <<'EOF'
(module tools
  (type EchoInput (record (text string) (times i32)))
  (fn echo ((input EchoInput)) (result string)
    (effects io.write)
    (block
      (write_out (format "tool:{}:{}\n" (field input text) (field input times)))
      (ok (field input text))))
  (tool echo "Echo text")
  (fn start () i32
    (effects tool.call io.write)
    (block
      (let listed Json (tool_list))
      (write_out (format "tools={}\n" (json_len listed)))
      (let args Json (json_object "text" (json_of_string "hi") "times" (json_of_int (int i32 2))))
      (match (tool_call "echo" args)
        (ok j 7)
        (err e (if (= e .Denied) 5 9))))))
EOF
"$compiler" verify tools.ruyi

# 清单是编译产物的一部分：名称、描述、类型和输入 schema 都来自声明。
manifest=$("$compiler" tools tools.ruyi)
case "$manifest" in
    *'"name":"echo"'*) ;;
    *) exit 1 ;;
esac
case "$manifest" in
    *'"description":"Echo text"'*) ;;
    *) exit 1 ;;
esac
case "$manifest" in
    *'"params":"RRecord0"'*) ;;
    *) exit 1 ;;
esac
case "$manifest" in
    *'"result":"RResult(RString,Error)"'*) ;;
    *) exit 1 ;;
esac
case "$manifest" in
    *'"required":["text","times"]'*) ;;
    *) exit 1 ;;
esac
case "$manifest" in
    *'"additionalProperties":false'*) ;;
    *) exit 1 ;;
esac

# 默认允许清单里声明的工具；参数 JSON 转成类型化记录后执行。
status=0
out=$("$compiler" run tools.ruyi) || status=$?
test "$status" -eq 7
test "$out" = "$(printf 'tools=1\ntool:hi:2')"

# 字节码保留清单，tools 和 run 都能从 .rbc 读取。
"$compiler" compile tools.ruyi -o tools.rbc
"$compiler" tools tools.rbc | grep -q '"name":"echo"'
status=0
out=$("$compiler" run tools.rbc) || status=$?
test "$status" -eq 7
test "$out" = "$(printf 'tools=1\ntool:hi:2')"

# 允许名单非空时，未列出的工具被宿主拒绝。
status=0
"$compiler" run --allow-tool other tools.ruyi >/dev/null || status=$?
test "$status" -eq 5
status=0
"$compiler" run --allow-tool other --allow-tool echo tools.ruyi >/dev/null || status=$?
test "$status" -eq 7

# 工具函数自身声明的 Effect 也受宿主策略约束，检查发生在 begin 审计之前。
cat > tool_effect.ruyi <<'EOF'
(module tooleffect
  (type In (record (x i32)))
  (fn f ((i In)) i32
    (effects io.write)
    (block (write_out "tool\n") (field i x)))
  (tool f "f")
  (fn start () i32
    (effects tool.call)
    (match (tool_call "f" (json_object "x" (json_of_int (int i32 1))))
      (ok n 1)
      (err e (if (= e .Denied) 8 9)))))
EOF
status=0
"$compiler" run --allow-effect tool.call --allow-effect io.write tool_effect.ruyi >/dev/null || status=$?
test "$status" -eq 1
status=0
"$compiler" run --allow-effect tool.call --audit tool-effect.jsonl tool_effect.ruyi >/dev/null || status=$?
test "$status" -eq 8
grep -q '"tool":"f","phase":"begin".*"ok":false' tool-effect.jsonl

# 未知工具和参数不匹配都走 Result 错误，不终止程序。
cat > unknown.ruyi <<'EOF'
(module unknown
  (type In (record (x i32)))
  (fn f ((i In)) i32 (field i x))
  (tool f "f")
  (fn start () i32
    (effects tool.call)
    (match (tool_call "missing" (json_null))
      (ok j 1)
      (err e (if (= e .NotFound) 3 4)))))
EOF
status=0
"$compiler" run unknown.ruyi || status=$?
test "$status" -eq 3

cat > invalid.ruyi <<'EOF'
(module invalid
  (type In (record (text string)))
  (fn f ((i In)) i32 (if (> (len (utf8_bytes (field i text))) 0) 1 0))
  (tool f "f")
  (fn start () i32
    (effects tool.call)
    (let bad Json (json_object "text" (json_of_int (int i32 1))))
    (match (tool_call "f" bad)
      (ok j 1)
      (err e (if (= e .Invalid) 4 9)))))
EOF
status=0
"$compiler" run invalid.ruyi || status=$?
test "$status" -eq 4

# 工具函数的 Result 错误按清单里的结果类型编码成 JSON。
cat > returned.ruyi <<'EOF'
(module returned
  (type In (record (x i32)))
  (fn f ((i In)) (result i32) (err .Io))
  (tool f "f")
  (fn start () i32
    (effects tool.call)
    (match (tool_call "f" (json_object "x" (json_of_int (int i32 1))))
      (ok j 6)
      (err e 9))))
EOF
status=0
"$compiler" run returned.ruyi || status=$?
test "$status" -eq 6

# 字节切片按 JSON 字符串编码，参数和结果都能往返。
cat > bytes.ruyi <<'EOF'
(module bytes
  (type In (record (data (slice u8))))
  (fn echo ((i In)) (slice u8) (field i data))
  (tool echo "bytes")
  (fn start () i32
    (effects tool.call)
    (match (tool_call "echo" (json_object "data" (json_of_string "abc")))
      (ok out (match (json_as_string out)
        (ok s (if (= (len (utf8_bytes s)) 3) 4 0))
        (err e 9)))
      (err e 9))))
EOF
"$compiler" tools bytes.ruyi | grep -q '"data":{"type":"string"}'
status=0
"$compiler" run bytes.ruyi || status=$?
test "$status" -eq 4

# 审计写 begin/end 两条事件，回放按工具汇总。
status=0
"$compiler" run --audit audit.jsonl tools.ruyi >/dev/null || status=$?
test "$status" -eq 7
grep -q '"cap":"tool.call","tool":"echo","phase":"begin"' audit.jsonl
grep -q '"cap":"tool.call","tool":"echo","phase":"end"' audit.jsonl
"$compiler" replay audit.jsonl | grep -q 'tool echo begin 1 end 1 denied 0 failed 0'

status=0
"$compiler" run --allow-tool other --audit denied.jsonl tools.ruyi >/dev/null || status=$?
test "$status" -eq 5
grep -q '"tool":"echo","phase":"begin".*"ok":false' denied.jsonl
"$compiler" replay denied.jsonl | grep -q 'tool echo begin 1 end 1 denied 1 failed 1'

# 工具调用配额在 begin 之前生效，拒绝同样留下完整事件。
status=0
"$compiler" run --tool-calls 0 --audit quota.jsonl tools.ruyi >/dev/null || status=$?
test "$status" -eq 5
grep -q '"tool":"echo","phase":"begin".*"ok":false' quota.jsonl
grep -q '"tool":"echo","phase":"end"' quota.jsonl

# 步数和截止时间保护宿主不被失控程序拖住。
cat > loop.ruyi <<'EOF'
(module loop (fn start () i32 (block (var i i32 0) (while true (set i (+ i 1))) 0)))
EOF
if "$compiler" run --steps 100 loop.ruyi 2>err; then exit 1; fi
grep -q 'StepLimit' err
if "$compiler" run --deadline-ms 0 loop.ruyi 2>err; then exit 1; fi
grep -q 'Deadline' err

# 工具声明只允许出现在根模块。
mkdir -p pkg
cat > pkg/lib.ruyi <<'EOF'
(module lib
  (type In (record (x i32)))
  (fn f ((i In)) i32 (field i x))
  (tool f "f"))
EOF
digest=$(sha256sum pkg/lib.ruyi | cut -d' ' -f1)
cat > ruyi.pkg <<EOF
(packages (root app (lib)) (pkg lib pkg/lib.ruyi $digest ()))
EOF
cat > uses-pkg.ruyi <<'EOF'
(module app (import lib) (fn start () i32 0))
EOF
if "$compiler" compile uses-pkg.ruyi 2>err; then exit 1; fi
grep -q 'root module' err

echo "tools: ok"
