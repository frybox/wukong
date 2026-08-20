//! Linux PTY 底层操作（openpty / ioctl / termios）
//!
//! 局部 unsafe，提供 safe PTY 抽象给上层 Runtime 使用。