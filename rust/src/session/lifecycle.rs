//! Session 生命周期管理
//!
//! 状态机：
//!   Created → Running → (Completed | Terminated | Failed)
//!
//! 正常退出：best-effort cleanup + flush
//! SIGTERM：bounded shutdown
//! SIGKILL：kernel teardown（不做用户态逐个释放）