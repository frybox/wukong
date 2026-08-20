//! 进程管理：spawn、stdin/stdout/stderr、wait、signal
//!
//! 使用 std::process::Command 或 nix::unistd 进行底层操作。
//! 子进程生命周期由 Session 拥有，确保退出后无残留 orphan。