# Float, array, and record syntax

| Form | Result |
| --- | --- |
| `(float f32 A)` or `(float f64 A)` | An IEEE 754 binary32 or binary64 value |
| `(array D T)` | Type of a fixed array with `D` elements of type `T` |
| `(array_of T E ...)` | A fixed array whose length is the number of expressions |
| `(len S)` | Length of an array or slice, as `usize` |
| `(at S I)` | Element at zero-based `usize` index `I` in an array or slice |
| `(record (N T) ...)` | Structural record type with one or more named fields |
| `(record_of ((N T E) ...))` | Record value with one typed initializer per field |
| `(field E N)` | Value of field `N` in record `E` |

## Floating point

Write the width on every float literal, including literals in typed constructors. The ASCII decimal grammar for `A` is `-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?`. The compiler rounds the decimal directly to the declared width and rejects values that round to infinity. Signed zero, subnormals, and rounding to zero are supported. `+`, `-`, `*`, `/`, `<`, `>`, `<=`, `>=`, and `=` accept two floats of the same width. Arithmetic follows IEEE 754 and can overflow to infinity.

## Arrays and records

`D` is an ASCII decimal `usize` with no leading zeros except `0` itself. `(array_of i32)` constructs an empty array of type `(array 0 i32)`. Array lengths participate in type checking. `at` evaluates the sequence and index once, in that order, and traps when `I >= (len S)`. `for` traverses arrays and slices in index order.

Each field name must be a nonreserved ASCII identifier matching `[A-Za-z_][A-Za-z0-9_]*` and must be unique within its record. Two record types match when they have the same names and corresponding field types in any order. Field initializers evaluate in source order. Types can nest in arrays, slices, results, and records.

```lisp
(module demo
  (fn sample () (record (count usize) (weights (array 2 f32)))
    (return (record_of ((weights (array 2 f32) (array_of f32 (float f32 0.25) (float f32 0.75)))
                        (count usize 2)))))
  (fn first () f32
    (return (at (field (call sample) weights) 0))))
```
