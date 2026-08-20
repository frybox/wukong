//! Linux 进程底层操作（libc / nix 封装）
//!
//! 局部 unsafe，集中在 fork/exec/wait/signal 等系统调用。
//! 每个 unsafe block 需说明 Linux invariant。