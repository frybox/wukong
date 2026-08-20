// wukong — CLI Agent Execution Harness
// 运行在 Linux 上的智能体执行运行时
//
// 双重形态：
//   - 面向终端用户的成品 agent（TUI 交互）
//   - 面向其他程序的组件（ACP server / JSONL protocol）

mod cli;
mod error;
mod runtime;
mod session;
mod agent;
mod io;
mod linux;

fn main() {
    println!("wukong v{}", env!("CARGO_PKG_VERSION"));
}