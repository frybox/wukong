// 练手项目 A：cat
//
// 学习要点：
//   - std::io::{self, Read, Write, BufReader, BufWriter}
//   - std::fs::File
//   - std::env::args
//   - ? 操作符（Result 传播）
//   - match / if let 控制流
//   - Vec<u8> 作为字节缓冲区
//   - use 语句组织

use std::env;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};

fn main() {
    let args: Vec<String> = env::args().collect();

    // 无参数：从 stdin 读取
    if args.len() == 1 {
        eprintln!("self: {}", args[0]);
        if let Err(e) = cat_stdin() {
            eprintln!("错误: {}", e);
            std::process::exit(1);
        }
    } else {
        // 有参数：每个参数作为文件名
        for path in &args[1..] {
            if let Err(e) = cat_file(path) {
                eprintln!("{}: {}", path, e);
                std::process::exit(1);
            }
        }
    }
}

/// 从 stdin 读取并写入 stdout
fn cat_stdin() -> io::Result<()> {
    let stdin = io::stdin();
    let mut reader = BufReader::new(stdin.lock());
    let stdout = io::stdout();
    let mut writer = BufWriter::new(stdout.lock());
    copy_stream(&mut reader, &mut writer)
}

/// 从文件读取并写入 stdout
fn cat_file(path: &str) -> io::Result<()> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    let stdout = io::stdout();
    let mut writer = BufWriter::new(stdout.lock());
    copy_stream(&mut reader, &mut writer)
}

/// 通用流拷贝：从 reader 读到 writer，直到 EOF
///
/// 使用 8KB 缓冲区（与 BufReader 默认大小一致），
/// 避免逐字节读写。
fn copy_stream<R: Read, W: Write>(reader: &mut R, writer: &mut W) -> io::Result<()> {
    let mut buf = [0u8; 8192];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            // EOF
            break;
        }
        writer.write_all(&buf[..n])?;
    }
    writer.flush()?;
    Ok(())
}
