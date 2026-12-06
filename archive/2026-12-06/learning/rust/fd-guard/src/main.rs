// 练手项目 F：fd-guard —— RAII 与 Drop
//
// 学习要点：
//   - Drop trait：自定义析构（对应 C++ 的析构函数，但不可手动调用、参数是 &mut self）
//   - RAII：资源释放与所有权生命周期绑定，"忘记 close"在类型上不可能
//   - fd 唯一所有权规则：一个 raw fd 在任一时刻只能有一个 owner，否则 double-close
//   - Option<RawFd> + take()：手动关闭后让 Drop 变成 no-op，防御二次 close
//   - drop 顺序：局部变量按声明逆序 drop；结构体字段按声明顺序 drop
//   - ManuallyDrop / mem::forget：刻意不运行析构的逃生舱（以及代价：资源泄漏）
//   - AsRawFd / FromRawFd / IntoRawFd：std 表达 fd 所有权语义的 trait 词汇
//
// 背景：练手项目 D（pty-runner）中曾出现 double-close 隐患——
//   OwnedFd 和 File::from_raw_fd(...) 同时声明拥有同一个 fd。
//   本项目手写一个 Fd 类型，从根上理解这类 bug 的成因与防御。
//
// C++ 对照：
//   destructor      → impl Drop（drop(&mut self)，编译器在作用域结束自动调用）
//   移动构造/赋值   → Rust move 默认按位拷贝并使源失效，无需手写 move ctor
//   delete this     → drop(value) 或作用域结束；显式 drop(x) 只是普通函数调用
//
// 用法：
//   cargo run            # 观察各 Drop 行为的输出
//   cargo test           # 运行底部测试

use std::fmt;
use std::fs::File;
use std::io;
use std::os::unix::io::{AsRawFd, IntoRawFd, RawFd};
use std::sync::{Arc, Mutex};

// ============================================================
// Fd：拥有一个 raw fd 的 RAII guard
// ============================================================

/// fd guard：独占拥有一个已打开的 raw fd，Drop 时关闭它。
///
/// invariants：
///   - fd == Some(n)：我们拥有 n，必须且只会 close 一次
///   - fd == None：资源已释放（手动 close 或已被 move 走），Drop 是 no-op
struct Fd {
    fd: Option<RawFd>,
}

impl Fd {
    /// 接管一个已打开 fd 的所有权。
    ///
    /// # Safety
    ///
    /// 调用后原持有者不得再 close/使用该 fd（所有权已转移到这里）。
    unsafe fn adopt(fd: RawFd) -> Fd {
        Fd { fd: Some(fd) }
    }

    /// 消耗一个 File，接管其 fd。（File 被拆掉，此后由 Fd 负责 close）
    fn from_file(f: File) -> Fd {
        // into_raw_fd：放弃所有权换回裸 fd，随后立即交给 Fd——无泄漏窗口
        // SAFETY: into_raw_fd 返回的 fd 所有权此刻归我们
        unsafe { Fd::adopt(f.into_raw_fd()) }
    }

    /// 手动关闭：取出 fd 并 close，之后 Drop 变成 no-op。
    fn close(&mut self) -> io::Result<()> {
        match self.fd.take() {
            Some(fd) => {
                // close(2) 对已失效 fd 返回 -1 + EBADF
                if unsafe { libc::close(fd) } < 0 {
                    Err(io::Error::last_os_error())
                } else {
                    Ok(())
                }
            }
            None => Ok(()), // 已关闭，幂等
        }
    }
}

impl Drop for Fd {
    fn drop(&mut self) {
        // take() 保证：即使 close() 被手动调用过、或 Drop 意外执行两次，
        // 也只会 close 一次（Option 从 Some 变 None 后不再有 fd 可关）。
        if let Some(fd) = self.fd.take() {
            // Drop 中不能返回错误（fn drop(&mut self) 无返回值），
            // close 失败只能吞掉——这是 RAII 的固有取舍。
            unsafe { libc::close(fd) };
        }
    }
}

// 只借用 fd，不转移所有权：调用方拿到的 RawFd 用完即弃，不能 close 它
impl AsRawFd for Fd {
    fn as_raw_fd(&self) -> RawFd {
        // unwrap 安全：fd == None 时该值本就不可再被使用
        self.fd.expect("Fd 已关闭，不能再借用")
    }
}

impl fmt::Debug for Fd {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.fd {
            Some(fd) => write!(f, "Fd({})", fd),
            None => write!(f, "Fd(closed)"),
        }
    }
}

// ============================================================
// drop 顺序演示用的记录型 guard
// ============================================================

/// drop 时把自己的名字记进共享日志，用于观察 drop 顺序
struct Traced {
    name: &'static str,
    log: Arc<Mutex<Vec<&'static str>>>,
}

impl Drop for Traced {
    fn drop(&mut self) {
        self.log.lock().unwrap().push(self.name);
    }
}

// ============================================================
// 演示
// ============================================================

fn main() {
    drop_closes_fd();
    manual_close_then_drop();
    drop_order_demo();
    move_ownership_demo();
    escape_hatch_demo();
}

/// 演示 1：作用域结束自动 close
fn drop_closes_fd() {
    println!("== 1. RAII：作用域结束自动 close ==");
    let devnull = File::open("/dev/null").unwrap();
    let fd_number;
    {
        let fd = Fd::from_file(devnull);
        fd_number = fd.as_raw_fd();
        println!("创建 {:?}，离开作用域前 fd={} 仍有效", fd, fd_number);
    } // ← fd 在这里 drop，close(fd_number) 被调用
    assert!(fd_is_closed(fd_number));
    println!("离开作用域后 fd={} 已被关闭\n", fd_number);
}

/// 演示 2：手动 close 后 Drop 是 no-op，不会 double-close
fn manual_close_then_drop() {
    println!("== 2. 手动 close + take()：防御 double-close ==");
    let devnull = File::open("/dev/null").unwrap();
    let mut fd = Fd::from_file(devnull);
    let fd_number = fd.as_raw_fd();

    fd.close().unwrap(); // 手动关闭：Some(n) → None
    assert!(fd_is_closed(fd_number));
    drop(fd); // Drop 发现是 None，什么都不做——没有第二次 close
    println!("手动 close 后再 drop：fd={} 只被关闭了一次\n", fd_number);
}

/// 演示 3：drop 顺序——局部变量逆序，结构体字段按声明顺序
fn drop_order_demo() {
    println!("== 3. drop 顺序 ==");
    let log = Arc::new(Mutex::new(Vec::new()));

    {
        let _a = Traced { name: "a", log: log.clone() };
        let _b = Traced { name: "b", log: log.clone() };
        let _c = Traced { name: "c", log: log.clone() };
    } // 局部变量按声明逆序 drop：c → b → a

    // 结构体字段按声明顺序 drop：先 x 后 y
    // 字段只用于观察 drop 顺序，不读取内容
    #[allow(dead_code)]
    struct Pair {
        x: Traced,
        y: Traced,
    }
    let log2 = Arc::new(Mutex::new(Vec::new()));
    let p = Pair {
        x: Traced { name: "x", log: log2.clone() },
        y: Traced { name: "y", log: log2.clone() },
    };
    drop(p); // x → y

    let order = log.lock().unwrap().clone();
    let field_order = log2.lock().unwrap().clone();
    println!("局部变量 drop 顺序: {:?}（声明 a,b,c → 逆序回收）", order);
    println!("结构体字段 drop 顺序: {:?}（声明 x,y → 正序回收）\n", field_order);
    assert_eq!(order, vec!["c", "b", "a"]);
    assert_eq!(field_order, vec!["x", "y"]);
}

/// 演示 4：move 转移所有权，原变量失效（编译期保证）
fn move_ownership_demo() {
    println!("== 4. move 转移 fd 所有权 ==");
    let devnull = File::open("/dev/null").unwrap();
    let fd = Fd::from_file(devnull);
    let fd_number = fd.as_raw_fd();

    let fd = take_ownership(fd); // move：所有权进入函数，由它负责关闭
    // 此处再访问 move 前的 `fd` 会编译错误：value borrowed after move
    // （C++ 对照：不需要手写 move constructor，move 后源值直接不可用）

    assert!(!fd_is_closed(fd_number)); // move 本身不会 close
    drop(fd);
    assert!(fd_is_closed(fd_number)); // close 发生在新 owner drop 时
    println!("fd={} 随所有权 move 到新作用域，由新 owner 负责关闭\n", fd_number);
}

fn take_ownership(fd: Fd) -> Fd {
    fd
}

/// 演示 5：逃生舱——ManuallyDrop 与 mem::forget
fn escape_hatch_demo() {
    println!("== 5. 逃生舱：ManuallyDrop / mem::forget（刻意不 drop）==");

    // 顺带一个反直觉知识点：`let _ = x;` 并不会 drop x——
    // `_` 模式不绑定、不发生 move，x 会活到作用域结束才析构。
    // 想立刻析构要用 `drop(x)`。pty-runner 的隐患正源于此认知偏差。

    // mem::forget：直接泄漏。fd 永远不会被 close，直到进程退出由 kernel 回收。
    // 产品方向里"Rust 管正确地活着，Linux 管可靠地死亡"兜底的极端形式。
    let devnull = File::open("/dev/null").unwrap();
    let leaked = Fd::from_file(devnull);
    let leaked_number = leaked.as_raw_fd();
    std::mem::forget(leaked);
    assert!(!fd_is_closed(leaked_number)); // 确实没被关闭：泄漏了
    unsafe { libc::close(leaked_number) }; // 演示代码手动收尾，不留垃圾

    // ManuallyDrop：包装后 drop 不再自动运行析构；
    // 需要显式 unsafe 调用 ManuallyDrop::drop 才会执行
    let devnull = File::open("/dev/null").unwrap();
    let mut manual = std::mem::ManuallyDrop::new(Fd::from_file(devnull));
    let manual_number = manual.as_raw_fd();
    assert!(!fd_is_closed(manual_number)); // drop(manual) 不会关 fd
    // SAFETY: manual 尚未析构，且此后不再使用
    unsafe { std::mem::ManuallyDrop::drop(&mut manual) };
    assert!(fd_is_closed(manual_number));
    // 忘记上面这行 unsafe 调用 = 泄漏，编译器不会提醒。

    println!("forget 与 ManuallyDrop 都能跳过析构；代价是资源泄漏，需 unsafe 显式收尾\n");
}

// ============================================================
// 辅助：检查 fd 是否已关闭
// ============================================================

/// fcntl(fd, F_GETFD) 返回 -1 且 errno == EBADF ⇒ fd 已关闭
fn fd_is_closed(fd: RawFd) -> bool {
    let rc = unsafe { libc::fcntl(fd, libc::F_GETFD) };
    rc == -1 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EBADF)
}

// ============================================================
// 测试
// ============================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn open_devnull_fd() -> RawFd {
        let f = File::open("/dev/null").unwrap();
        f.into_raw_fd()
    }

    #[test]
    fn test_drop_closes_fd() {
        let n = open_devnull_fd();
        {
            // SAFETY: n 来自 into_raw_fd，所有权移交 Fd
            let _fd = unsafe { Fd::adopt(n) };
        }
        assert!(fd_is_closed(n));
    }

    #[test]
    fn test_manual_close_is_idempotent() {
        let n = open_devnull_fd();
        // SAFETY: 同上
        let mut fd = unsafe { Fd::adopt(n) };
        fd.close().unwrap();
        assert!(fd_is_closed(n));
        fd.close().unwrap(); // 第二次 close 是 no-op，不报错
        drop(fd); // Drop 同样是 no-op——全程只 close 了一次
    }

    #[test]
    fn test_move_does_not_close() {
        let n = open_devnull_fd();
        // SAFETY: 同上
        let fd = unsafe { Fd::adopt(n) };
        let moved = take_ownership(fd);
        assert!(!fd_is_closed(n)); // move 只是转移，不触发析构
        drop(moved);
        assert!(fd_is_closed(n));
    }

    #[test]
    fn test_drop_order_locals_reverse() {
        let log = Arc::new(Mutex::new(Vec::new()));
        {
            let _a = Traced { name: "a", log: log.clone() };
            let _b = Traced { name: "b", log: log.clone() };
            let _c = Traced { name: "c", log: log.clone() };
        }
        assert_eq!(*log.lock().unwrap(), vec!["c", "b", "a"]);
    }

    #[test]
    fn test_drop_order_struct_fields_forward() {
        struct Pair {
            first: Traced,
            second: Traced,
        }
        let log = Arc::new(Mutex::new(Vec::new()));
        let p = Pair {
            first: Traced { name: "first", log: log.clone() },
            second: Traced { name: "second", log: log.clone() },
        };
        drop(p);
        assert_eq!(*log.lock().unwrap(), vec!["first", "second"]);
    }

    #[test]
    fn test_mem_forget_leaks_fd() {
        let n = open_devnull_fd();
        // SAFETY: 同上
        let fd = unsafe { Fd::adopt(n) };
        std::mem::forget(fd);
        assert!(!fd_is_closed(n)); // 析构被跳过，fd 仍打开（泄漏）
        unsafe { libc::close(n) }; // 测试收尾，不留泄漏
    }

    // 编译期断言（不是运行期测试）：Fd 满足 Send/Sync，
    // 意味着可以安全地跨线程 move / 共享引用。
    // 对应 C++ 对照表里的 shared_ptr → Arc 之前的单线程所有权模型。
    fn _assert_send_sync<T: Send + Sync>() {}
    fn _compile_time_only() {
        _assert_send_sync::<Fd>();
    }
}
