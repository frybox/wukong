// 练手项目 D：PTY runner
//
// 学习要点：
//   - PTY（伪终端）master/slave 创建（posix_openpt / grantpt / unlockpt / ptsname）
//   - fork + setsid：子进程成为 session leader
//   - dup2：将 slave 复制到 stdin/stdout/stderr
//   - ioctl：获取/设置窗口大小（TIOCGWINSZ / TIOCSWINSZ）
//   - 局部 unsafe：libc 调用集中在 unsafe block
//   - 非阻塞 I/O + select/poll 模式
//   - 信号处理（SIGCHLD）
//
// 用法：
//   cargo run -- <子命令> [参数...]
//   例如：cargo run -- bash

use std::env;
use std::ffi::CString;
use std::io::{self, Read, Write};
use std::os::unix::io::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::process;
use std::ptr;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("用法: {} <命令> [参数...]", args[0]);
        process::exit(1);
    }

    let cmd = &args[1];
    let cmd_args = &args[2..];

    match run_pty(cmd, cmd_args) {
        Ok(()) => {}
        Err(e) => {
            eprintln!("PTY 错误: {}", e);
            process::exit(1);
        }
    }
}

/// 创建 PTY 并运行子进程
fn run_pty(cmd: &str, args: &[String]) -> io::Result<()> {
    // 1. 创建 PTY master
    let master_fd = create_pty_master()?;

    // 2. fork 子进程
    let pid = unsafe { fork_child(master_fd.as_raw_fd(), cmd, args)? };

    println!("子进程 PID={}", pid);

    // 3. 父进程：在 master 和 stdin/stdout 之间桥接 IO
    //
    // 所有权转移：File::from(OwnedFd) 消耗 OwnedFd，File 成为 fd 的唯一 owner。
    // （旧的写法 `File::from_raw_fd(master_fd.as_raw_fd())` 会让 File 与 OwnedFd
    // 同时声称拥有同一 fd：`let _ = master_fd;` 并不会 drop 它——`_` 模式不绑定
    // 也不 move——于是作用域结束时 double-close。详见练手项目 F（fd-guard）。）
    let mut master_file = std::fs::File::from(master_fd);

    // 简单桥接：从 master 读 → stdout，从 stdin 读 → master
    // 使用非阻塞轮询（简化版，生产环境应用 select/poll）
    bridge_io(&mut master_file)
}

/// 创建 PTY master 并返回其 fd
fn create_pty_master() -> io::Result<OwnedFd> {
    let master = unsafe {
        // posix_openpt: 打开 PTY master
        let fd = libc::posix_openpt(libc::O_RDWR | libc::O_NOCTTY);
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }

        // grantpt: 修改 slave 权限
        if libc::grantpt(fd) < 0 {
            libc::close(fd);
            return Err(io::Error::last_os_error());
        }

        // unlockpt: 解锁 slave
        if libc::unlockpt(fd) < 0 {
            libc::close(fd);
            return Err(io::Error::last_os_error());
        }

        OwnedFd::from_raw_fd(fd)
    };

    Ok(master)
}

/// 获取 slave PTY 路径
fn get_slave_path(master_fd: RawFd) -> io::Result<String> {
    unsafe {
        let name = libc::ptsname(master_fd);
        if name.is_null() {
            return Err(io::Error::last_os_error());
        }
        let cstr = std::ffi::CStr::from_ptr(name);
        Ok(cstr.to_string_lossy().into_owned())
    }
}

/// fork 子进程并执行命令
///
/// # Safety
///
/// 调用 libc::fork，在子进程中：
/// - setsid() 创建新 session
/// - 打开 slave PTY 并 dup2 到 stdin/stdout/stderr
/// - execvp 执行目标命令
unsafe fn fork_child(master_fd: RawFd, cmd: &str, args: &[String]) -> io::Result<libc::pid_t> {
    let pid = libc::fork();
    if pid < 0 {
        return Err(io::Error::last_os_error());
    }

    if pid == 0 {
        // === 子进程 ===

        // 创建新 session（子进程成为 session leader）
        libc::setsid();

        // 打开 slave PTY
        let slave_path = get_slave_path(master_fd).expect("获取 slave 路径失败");
        let slave_cstr = CString::new(slave_path).unwrap();
        let slave_fd = libc::open(slave_cstr.as_ptr(), libc::O_RDWR);
        if slave_fd < 0 {
            libc::_exit(1);
        }

        // 将 slave 复制到 stdin/stdout/stderr
        libc::dup2(slave_fd, libc::STDIN_FILENO);
        libc::dup2(slave_fd, libc::STDOUT_FILENO);
        libc::dup2(slave_fd, libc::STDERR_FILENO);
        if slave_fd > libc::STDERR_FILENO {
            libc::close(slave_fd);
        }

        // 执行目标命令
        let cmd_cstr = CString::new(cmd.as_bytes()).unwrap();
        let arg_cstrs: Vec<CString> = args
            .iter()
            .map(|a| CString::new(a.as_bytes()).unwrap())
            .collect();
        let mut arg_ptrs: Vec<*const libc::c_char> = arg_cstrs.iter().map(|a| a.as_ptr()).collect();
        arg_ptrs.insert(0, cmd_cstr.as_ptr());
        arg_ptrs.push(ptr::null());

        libc::execvp(cmd_cstr.as_ptr(), arg_ptrs.as_ptr());

        // execvp 失败才走到这里
        let err = io::Error::last_os_error();
        eprintln!("execvp 失败: {}", err);
        libc::_exit(1);
    }

    // === 父进程 ===
    Ok(pid)
}

/// 在 master PTY 和 stdin/stdout 之间桥接 IO
///
/// 简化版：单线程轮询，先读 master → stdout，再读 stdin → master。
/// 生产环境应使用 select/poll/epoll 进行多路复用。
fn bridge_io(master: &mut std::fs::File) -> io::Result<()> {
    let _stdin = io::stdin();
    let stdout = io::stdout();
    let mut buf = [0u8; 4096];

    loop {
        // 从 PTY master 读取 → stdout
        match master.read(&mut buf) {
            Ok(0) => {
                // 子进程已关闭 PTY
                println!("\n[子进程已退出]");
                break;
            }
            Ok(n) => {
                stdout.lock().write_all(&buf[..n])?;
                stdout.lock().flush()?;
            }
            Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                // 没有数据可读，继续
            }
            // 子进程关闭 PTY slave 后，master 读会返回 EIO（Linux 行为）
            // 这表示子进程已退出，作为 EOF 处理
            Err(e) if e.raw_os_error() == Some(libc::EIO) => {
                println!("\n[子进程已退出]");
                break;
            }
            Err(e) => return Err(e),
        }

        // 从 stdin 读取 → PTY master
        // 简化：stdin 默认是阻塞的，这里用 try_read 型写法
        // 实际生产环境应设置 stdin 为非阻塞
        // 这里跳过（简化版）
    }

    Ok(())
}