# Local packages

A package is one Ruyi module in one source file. Inside a module, `(import util)` makes `util` available to every function. `(call util.twice 7)` calls `twice` from that module. All package functions are visible through the package name. Unqualified calls resolve within the calling module and can target the current function or an earlier function. Imports are per module. A caller that needs a transitive dependency directly must also declare and import it.

## Example

Create `lib/util.ruyi` with these exact bytes, including one final LF.

```ruyi
(module util (fn twice ((x i32)) i32 (return (+ x x))))
```

Place `main.ruyi` and `ruyi.pkg` in the parent directory of `lib`. The entry source can have any filename.

```ruyi
(module app
  (import util)
  (import std.math)
  (fn start () i32
    (return (call util.twice (call std.math.square_i32 3)))))
```

```lisp
(packages
  (root app (util))
  (pkg util lib/util.ruyi 9a5127ab3e484cee782aa88c507242d404d44d2f9a3c600b386941adb7f7c1a9 ()))
```

Under the phase-one CLI contract, `ruyi compile main.ruyi -o demo.rbc` writes bytecode. `ruyi run demo.rbc` calls `start` and exits with 18. After editing `lib/util.ruyi`, run `sha256sum lib/util.ruyi` and update the digest in `ruyi.pkg` to accept the change.

## Manifest grammar and resolution

```text
manifest = (packages row*)
row      = (root module-name (alias*))
         | (pkg alias relative-path sha256 (alias*))
```

- The manifest uses the Ruyi S-expression tokenizer. Parentheses and ASCII whitespace delimit atoms. Each field is a single atom except the explicit lists. Quoting and comments are unsupported.
- Exactly one `root` row names the entry module. Each `pkg` row binds one local alias to a path and hash. The file must declare `(module alias ...)`. Aliases are case-sensitive Ruyi identifiers. The root and local packages have distinct names. Package paths and aliases must each be unique. Row order has no effect.
- The final list of each row names the local packages that module may import. Every name in a list must have a `pkg` row and occur at most once per list. `()` permits only standard library imports. Unused permissions are allowed. Each module can import an alias once. Imports may occur anywhere among the module's functions.
- The resolver opens `ruyi.pkg` in the entry source's directory when it encounters the first local import. Every package path is relative to that same directory. Paths consist of slash-separated, nonempty components containing only ASCII letters, digits, `_`, `-`, or `.`. Components `.` and `..` are invalid. The filesystem's ordinary symlink behavior applies. There is no registry, package search path, or version selection.
- `sha256` is the 64-character lowercase hexadecimal SHA-256 of the entire file as bytes. It covers whitespace and line endings. The resolver reads and verifies each reachable file before parsing those same bytes. It rejects import cycles. Unreachable packages need valid manifest entries but their files are never opened.
- Dependencies are emitted before their callers, in depth-first source import order. Shared dependencies appear once. The resolver gives imported functions distinct internal names and retains the spelling and declaration order of root functions. Pass the original root function name to `--entry`. Generated package function names are an implementation detail.

## Embedded standard library

`std.math`, `std.text`, and `std.io` are built-in import aliases. Import each explicitly in the module that uses it. Their Ruyi source ships with `ruyi`, so these aliases need no manifest rows or dependency-list entries. A standard-library-only module needs no manifest. The compiler build determines the standard library version.

| Qualified function | Parameters | Result | Effect |
| --- | --- | --- | --- |
| `std.math.min_i32` | `a i32`, `b i32` | `i32` | Pure |
| `std.math.max_i32` | `a i32`, `b i32` | `i32` | Pure |
| `std.math.square_i32` | `x i32` | `i32` | Pure, checked multiplication |
| `std.text.parse_u32` | `s string` | `(result u32)` | Pure, ASCII decimal |
| `std.io.read` | `cap FileReadCap` | `(result u8)` | `file.read` |

`std.io.read` delegates to `(read_byte cap)` and returns its result, including read errors. Callers declare the same effect.

```ruyi
(module reader
  (import std.io)
  (fn next ((cap FileReadCap)) (result u8) (effects file.read)
    (return (call std.io.read cap))))
```
