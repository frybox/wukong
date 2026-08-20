//! PTY 管理：创建伪终端、attach 子进程、resize、流式 IO
//!
//! 阶段一：基本的 PTY master/slave 创建与子进程附着。
//! 阶段二：PTY resize、流式 stdin/stdout/stderr。