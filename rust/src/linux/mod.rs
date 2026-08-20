/// Linux 底层封装：局部 unsafe，优先使用 rustix
///
/// 所有 unsafe 集中在此外层，向上提供 safe 抽象。
/// 上层 agent/session/protocol/tool 应保持 safe Rust。

pub mod process;
pub mod pty;
pub mod namespace;
pub mod cgroup;