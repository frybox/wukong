//! 信号管理：发送、监视、等待
//!
//! 支持 SIGTERM / SIGKILL / SIGINT 等信号。
//! SIGTERM 启动 bounded shutdown，SIGKILL 由 kernel 最终回收。