/// 统一错误类型
///
/// 阶段一使用 std::io::Error 作为基础错误类型。
/// 后续阶段引入 thiserror 等 crate 后扩展。

use std::fmt;

#[derive(Debug)]
pub enum RyshError {
    Io(std::io::Error),
    Process(String),
    Pty(String),
    Protocol(String),
    Session(String),
}

impl fmt::Display for RyshError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RyshError::Io(e) => write!(f, "IO 错误: {}", e),
            RyshError::Process(msg) => write!(f, "进程错误: {}", msg),
            RyshError::Pty(msg) => write!(f, "PTY 错误: {}", msg),
            RyshError::Protocol(msg) => write!(f, "协议错误: {}", msg),
            RyshError::Session(msg) => write!(f, "会话错误: {}", msg),
        }
    }
}

impl std::error::Error for RyshError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            RyshError::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for RyshError {
    fn from(e: std::io::Error) -> Self {
        RyshError::Io(e)
    }
}

pub type Result<T> = std::result::Result<T, RyshError>;