// 练手项目 B：echo server
//
// 学习要点：
//   - std::net::{TcpListener, TcpStream}
//   - std::thread::spawn
//   - io::copy（标准库流拷贝）
//   - move 闭包（所有权移入线程）
//   - std::env::args 解析参数

use std::env;
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::thread;

fn main() -> io::Result<()> {
    let args: Vec<String> = env::args().collect();
    let port = if args.len() > 1 {
        args[1].parse::<u16>().unwrap_or(8080)
    } else {
        8080
    };

    let addr = format!("127.0.0.1:{}", port);
    let listener = TcpListener::bind(&addr)?;
    println!("echo server 监听 {}", addr);

    // 接受连接循环
    for stream in listener.incoming() {
        match stream {
            Ok(stream) => {
                // 每个连接一个线程
                // move 将 stream 所有权移入闭包
                thread::spawn(move || {
                    if let Err(e) = handle_client(stream) {
                        eprintln!("客户端错误: {}", e);
                    }
                });
            }
            Err(e) => {
                eprintln!("accept 错误: {}", e);
            }
        }
    }

    Ok(())
}

/// 处理单个客户端连接：读取并回写
fn handle_client(stream: TcpStream) -> io::Result<()> {
    let peer = stream.peer_addr()?;
    println!("客户端连接: {}", peer);

    // io::copy 将 reader 的内容全部写到 writer
    // 这里：从 stream 读 → 写回 stream（echo）
    //let mut reader = stream.try_clone()?;
    //let n = io::copy(&mut reader, &mut stream)?;
    let n = copy(stream)?;
    println!("客户端 {} 断开，传输 {} 字节", peer, n);

    Ok(())
}

fn copy(mut rw: TcpStream) -> io::Result<usize> {
    let mut buffer = [0u8; 8192];
    let mut total = 0;
    loop {
        let n = rw.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        rw.write_all(&buffer[..n])?;
        total += n;
    }
    Ok(total)
}
