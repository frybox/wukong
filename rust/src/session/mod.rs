/// Session Layer：Agent 任务的执行上下文
///
/// Session 拥有 Process/PTY/Buffers 等资源的所有权。
/// 一个 Session 对应一次 Agent 任务的完整生命周期。

pub mod session;
pub mod lifecycle;