/// Agent Layer：面向 Agent 的高层语义
///
/// 负责协议解析、消息处理、工具调用意图等。
/// 不直接操作 libc/fork/ioctl，通过 Runtime 的 Execution API 执行。

pub mod protocol;
pub mod message;
pub mod tool;