use std::env;
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::thread;

fn main() -> io::Result<()> {
  let args: Vec<String> = env::args().collect();
  let port = if args.len() > 1 {
    args[1].parse::<u16>().unwrap_or(8080)
  } else { 8080 };

  let addr = format!("127.0.0.1:{}", port);
  let listener = TcpListener::bind(&addr)?;
  eprintln!("bound address {}", addr);
  for stream in listener.incoming() {
    match stream {
      Ok(stream) => handle_stream(stream),
      Err(e) => eprintln!("accept error: {}", e), 
    }
  }
  Ok(())
}

fn handle_stream(stream: TcpStream) {
  thread::spawn(move || {
    match copy(stream) {
      Ok(n) => println!("copied {} bytes", n),
      Err(e) => eprintln!("客户端错误：{}", e),
    }
  });
}

fn copy(mut stream: TcpStream) -> io::Result<usize> {
  let mut buf = [0u8; 8192];
  let mut total = 0;
  loop {
    let n = stream.read(&mut buf)?;
    if n == 0 {
      break;
    }
    stream.write_all(&buf[..n])?;
    total += n;
  }
  Ok(total)
}
