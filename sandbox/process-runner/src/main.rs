// 练手项目 C：process runner
//
// 学习要点：
//   - std::process::{Command, Child, Stdio, ExitStatus}
//   - std::io::Read（读取子进程输出）
//   - std::thread（并行读取 stdout/stderr）
//   - wait() / try_wait() / kill()
//   - 信号发送（nix::sys::signal）
//
// 用法：
//   cargo run -- <子命令> [参数...]
//   例如：cargo run -- ls -la

use std::env;
use std::io::{self, Read, Write};
use std::process::{Command, Stdio};
use std::thread;

fn main() -> io::Result<()> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("用法: {} <命令> [参数...]", args[0]);
        std::process::exit(1);
    }

    let cmd = &args[1];
    let cmd_args = &args[2..];

    // 创建子进程，捕获 stdout 和 stderr
    let mut child = Command::new(cmd)
        .args(cmd_args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;

    println!("启动进程 PID={}", child.id());

    // 并行读取 stdout 和 stderr（避免死锁）
    let mut stdout = child.stdout.take().expect("stdout 未捕获");
    let mut stderr = child.stderr.take().expect("stderr 未捕获");

    let stdout_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        stdout.read_to_end(&mut buf).ok();
        buf
    });

    let stderr_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        stderr.read_to_end(&mut buf).ok();
        buf
    });

    // 等待子进程结束
    let status = child.wait()?;

    let stdout_bytes = stdout_handle.join().unwrap();
    let stderr_bytes = stderr_handle.join().unwrap();

    // 输出结果
    io::stdout().write_all(&stdout_bytes)?;
    io::stderr().write_all(&stderr_bytes)?;

    println!("---");
    println!("进程 PID={} 退出", child.id());
    match status.code() {
        Some(code) => println!("退出码: {}", code),
        None => println!("被信号终止"),
    }

    Ok(())
}