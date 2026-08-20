/// Runtime Layer：Linux 原生资源执行
///
/// 负责进程、PTY、FD、信号、事件循环等底层资源管理。
/// 上层 Agent 层通过 Execution API 与 Runtime 通信，不直接调用 libc/fork/ioctl。

pub mod event_loop;
pub mod process;
pub mod pty;
pub mod fd;
pub mod signal;