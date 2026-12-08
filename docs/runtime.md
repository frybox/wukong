# Ruyi runtime

The phase-one engine runs source and compiled prefix bytecode on the same VM. The entry takes no arguments and returns an `i32` process exit code. See the [command contract](product-goals.md).

`file.read` declares a function’s effect. A Zig host may call `vm.runWithFileRead` with a `FileReadGrant` byte-source callback and a `(FileReadCap) -> i32` entry. The ordinary `ruyi run` command provides no implicit file grant. Reading a byte yields `(result u8)` with either a byte or an error code (`Denied`, `Io`, or `EndOfInput`).

## Historical Zig embedding API

The following API describes the native Zig prototype. Its handle registry and descriptor ownership rules apply to a host embedding that generated module.

The compiler embeds `src/runtime.txt` in each generated Zig module. On native Linux, compile with Zig 0.17 and link libc with `-lc`. Import that generated module from the Zig host. Each separately compiled copy of the prelude has its own registry, so use the same module instance to grant, use, and revoke a handle. Handles are process-local and valid only during that module instance’s lifetime.

A trusted host chooses and opens a descriptor. To pass it to a generated function such as `r_consume(cap: FileReadCap) RResult(u8)`, use this Zig host pattern, with `program` bound to the imported module.

```zig
fn consume(fd: c_int) !program.RResult(u8) {
    const cap = try program.rHostGrantFileRead(fd);
    defer _ = program.rHostRevokeFileRead(cap);
    return program.r_consume(cap);
}
```

`rHostGrantFileRead` borrows `fd` for the call. The host must keep it open and avoid rebinding its number until the call returns. The registry owns a close-on-exec duplicate. The host may then close its descriptor or continue using it. Both descriptors share the underlying file offset and file status flags. A failed grant leaves ownership with the host. Grant can return `error.Io` for a duplication failure, `error.OutOfMemory` for registry allocation failure, or `error.Exhausted` when all grant IDs have been issued.

`FileReadCap` is a value that Ruyi may copy, pass, and return. An embedder exposing it to Ruyi must make it an opaque language type, with `rReadByte` as the read primitive. Keep integer conversions, raw descriptors, path opening, and the `rHost` functions outside the Ruyi interface. Native Zig code is trusted. A host retaining a returned handle must keep its grant active for the intended lifetime.

| `rReadByte(cap)` result | Meaning |
| --- | --- |
| `.ok` | One byte, including zero |
| `.err = .Denied` | No active grant for the handle in this registry |
| `.err = .Io` | Descriptor duplication or read failed, including a nonblocking read that would block |
| `.err = .EndOfInput` | End of input |

`rHostRevokeFileRead` closes the registry’s descriptor and returns `true` once per grant. All copies of the handle then fail new reads. Within the same registry, grant IDs never repeat, even after OS descriptor numbers are recycled. An already-revoked or unknown handle returns `false` from revoke.

Threads may grant, read, and revoke concurrently. A read takes a private close-on-exec duplicate under the registry mutex, releases the mutex, and closes its duplicate after reading. A read that acquired its duplicate before revocation may complete afterward, including after a blocking read. Revoke does not wait for that read. Concurrent reads on the same open file description consume bytes in OS-selected order. Call these functions from ordinary threads, outside signal handlers. In a multithreaded host that forks, exec before using the runtime in the child.

Run `zig build test` from the repository root to exercise the native API with a pipe.
