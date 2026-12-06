// 练手项目 C：process runner
//
// 学习要点（C++ 对照）：
//   - Command 构建器 ≈ posix_spawn / fork+exec：argv、stdio 一次性声明再 spawn
//   - Stdio 三态：null()（/dev/null）/ piped()（建管道）/ inherit()（继承父进程）
//   - 子进程的管道是三个独立 owned 类型 ChildStdin/ChildStdout/ChildStderr，
//     child.stdout.take() 把所有权移出、move 进读线程——不 take 的话 Child
//     一直持有读端，read_to_end 永远等不到 EOF（echo-server 学的 move 闭包在此复用）
//   - 管道死锁：内核管道缓冲 ~64KB，写满前必须有人读——所以先把两个读线程
//     跑起来，再写 stdin；读 stdout/stderr 也要并行，这就是双线程的由来
//   - drop(stdin) = 关闭写端 = 子进程看到 EOF：忘 drop 是新手最经典的挂死 bug
//   - wait() 阻塞收尸（对照 waitpid）；try_wait() 非阻塞（对照 WNOHANG），
//     返回 Option<ExitStatus>，None = 还在运行
//   - kill() 固定发 SIGKILL（要发任意信号需 libc/nix，MVP 阶段不引依赖）；
//     kill 之后仍要 wait 一次收尸，否则子进程变 zombie
//   - 退出方式两层判断：code() 是 Option（被信号杀时为 None），
//     signal() 给信号编号——来自 unix 专属 trait ExitStatusExt
//
// 用法：
//   cargo run -- ls -la                          # 基本：捕获双流并回放
//   cargo run -- sh -c 'exit 3'                  # 观察退出码 3
//   cargo run -- sh -c 'kill -9 $$'              # 观察被信号终止
//   cargo run -- --stdin 'hello world' -- tr a-z A-Z   # 向子进程 stdin 写数据
//   cargo run -- --timeout 1 -- sleep 10         # 超时 1 秒发 SIGKILL
//   （自己的命令以 - 开头时，前面必须加 -- 分隔）

use std::env;
use std::io::{self, Read, Write};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};
// unix 专属扩展：ExitStatus::signal()。Windows 上不存在这个 trait
use std::os::unix::process::ExitStatusExt;

fn main() -> io::Result<()> {
    let args: Vec<String> = env::args().collect();

    // 手工解析选项（课程不引 clap）：--stdin <文本> / --timeout <秒>，
    // 遇到 "--" 或第一个非选项参数即停，其后整段是子命令
    let mut stdin_text: Option<String> = None;
    let mut timeout: Option<Duration> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--stdin" if i + 1 < args.len() => {
                stdin_text = Some(args[i + 1].clone());
                i += 2;
            }
            "--timeout" if i + 1 < args.len() => {
                timeout = match args[i + 1].parse::<u64>() {
                    Ok(secs) => Some(Duration::from_secs(secs)),
                    Err(_) => {
                        eprintln!("--timeout 需要整数秒，已忽略");
                        None
                    }
                };
                i += 2;
            }
            "--" => {
                i += 1;
                break;
            }
            _ => break,
        }
    }

    let cmd_args = &args[i..];
    if cmd_args.is_empty() {
        eprintln!("用法: {} [--stdin 文本] [--timeout 秒] -- <命令> [参数...]", args[0]);
        std::process::exit(1);
    }

    // spawn：stdin 仅在 --stdin 时建管道，否则接 /dev/null
    let mut child = Command::new(&cmd_args[0])
        .args(&cmd_args[1..])
        .stdin(if stdin_text.is_some() { Stdio::piped() } else { Stdio::null() })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;

    println!("启动进程 PID={}", child.id());

    // 1) 先并行读取 stdout/stderr（避免死锁）：
    //    take() 移走管道所有权，move 闭包带进线程，read_to_end 直到 EOF，
    //    返回值 Vec<u8> 由 join() 取回——这是线程回传结果的标准姿势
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

    // 2) 再写 stdin（读线程已在排水，写满也不会死锁）
    if let Some(text) = stdin_text {
        let mut stdin = child.stdin.take().expect("stdin 未捕获");
        stdin.write_all(text.as_bytes())?;
        // 关键：drop 关闭写端，子进程的 read 才会看到 EOF。
        // 试试注释掉这一行跑 --stdin -- cat：双方互等，永远挂死
        drop(stdin);
    }

    // 3) 等待退出：无超时直接阻塞 wait；有超时则轮询 try_wait。
    //    教学从简用 sleep 轮询；真正的 runtime 会用 waitpid + signalfd/epoll
    //    事件驱动（wukong 主线哲学：先语义正确，再谈事件循环）
    let status = match timeout {
        None => child.wait()?,
        Some(limit) => {
            let start = Instant::now();
            loop {
                if let Some(status) = child.try_wait()? {
                    break status; // 已退出：try_wait 顺便完成了收尸
                }
                if start.elapsed() >= limit {
                    eprintln!("超时 {:.1}s，发送 SIGKILL", limit.as_secs_f64());
                    child.kill()?; // SIGKILL 不可被捕获/忽略，必死
                    break child.wait()?; // kill 后仍要 wait 收尸，否则变 zombie
                }
                thread::sleep(Duration::from_millis(50));
            }
        }
    };

    let stdout_bytes = stdout_handle.join().unwrap();
    let stderr_bytes = stderr_handle.join().unwrap();

    // 回放：stdout 归 stdout，stderr 归 stderr（数据分流，汇总走 stdout）
    io::stdout().write_all(&stdout_bytes)?;
    io::stderr().write_all(&stderr_bytes)?;

    println!("---");
    println!("进程 PID={} 退出", child.id());
    // 两层判断：先问退出码；None 说明不是正常退出，再问信号编号
    match (status.code(), status.signal()) {
        (Some(code), _) => println!("退出码: {}", code),
        (None, Some(sig)) => println!("被信号 {} 终止", sig),
        _ => println!("未知退出方式"),
    }

    Ok(())
}
