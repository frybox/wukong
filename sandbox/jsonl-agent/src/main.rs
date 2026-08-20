// 练手项目 E：JSONL agent protocol
//
// 学习要点：
//   - serde / serde_json：序列化/反序列化
//   - #[derive(Serialize, Deserialize)]：自动派生 trait
//   - enum：表示请求/响应类型
//   - std::io::BufRead：逐行读取 JSONL
//   - 泛型：通用的请求/响应处理
//   - trait：定义 Protocol 接口
//
// 协议格式（JSONL = JSON Lines，每行一个 JSON 对象）：
//   输入（stdin）：{"type": "execute", "command": "ls", "args": ["-la"]}
//   输出（stdout）：{"type": "result", "exit_code": 0, "stdout": "...", "stderr": "..."}
//
// 用法：
//   echo '{"type":"execute","command":"echo","args":["hello"]}' | cargo run

use serde::{Deserialize, Serialize};
use std::io::{self, BufRead, Write};

// ============================================================
// 消息类型定义
// ============================================================

/// 请求类型
#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
enum Request {
    #[serde(rename = "execute")]
    Execute {
        command: String,
        #[serde(default)]
        args: Vec<String>,
    },
    #[serde(rename = "ping")]
    Ping,
    #[serde(rename = "shutdown")]
    Shutdown,
}

/// 响应类型
#[derive(Debug, Serialize)]
#[serde(tag = "type")]
enum Response {
    #[serde(rename = "result")]
    ExecuteResult {
        exit_code: i32,
        stdout: String,
        stderr: String,
    },
    #[serde(rename = "pong")]
    Pong,
    #[serde(rename = "error")]
    Error { message: String },
    #[serde(rename = "shutdown_ack")]
    ShutdownAck,
}

// ============================================================
// Agent trait：定义 Agent 的接口
// ============================================================

/// Agent 协议 trait
///
/// 任何实现了此 trait 的类型都可以处理请求并返回响应。
trait Agent {
    fn handle(&mut self, request: Request) -> Response;
}

// ============================================================
// 具体 Agent 实现
// ============================================================

/// 简单的命令执行 Agent
struct CommandAgent;

impl Agent for CommandAgent {
    fn handle(&mut self, request: Request) -> Response {
        match request {
            Request::Execute { command, args } => {
                execute_command(&command, &args)
            }
            Request::Ping => Response::Pong,
            Request::Shutdown => Response::ShutdownAck,
        }
    }
}

/// 执行命令并返回结果
fn execute_command(command: &str, args: &[String]) -> Response {
    let output = std::process::Command::new(command)
        .args(args)
        .output();

    match output {
        Ok(out) => Response::ExecuteResult {
            exit_code: out.status.code().unwrap_or(-1),
            stdout: String::from_utf8_lossy(&out.stdout).to_string(),
            stderr: String::from_utf8_lossy(&out.stderr).to_string(),
        },
        Err(e) => Response::Error {
            message: format!("执行失败: {}", e),
        },
    }
}

// ============================================================
// JSONL 协议处理
// ============================================================

/// 从 reader 读取 JSONL 请求，处理后写入 writer
fn run_protocol<R: BufRead, W: Write>(
    reader: R,
    writer: &mut W,
    agent: &mut dyn Agent,
) -> io::Result<()> {
    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();

        // 跳过空行
        if trimmed.is_empty() {
            continue;
        }

        // 解析 JSON 请求
        let request: Request = match serde_json::from_str(trimmed) {
            Ok(req) => req,
            Err(e) => {
                let resp = Response::Error {
                    message: format!("JSON 解析失败: {}", e),
                };
                let json = serde_json::to_string(&resp).unwrap();
                writeln!(writer, "{}", json)?;
                writer.flush()?;
                continue;
            }
        };

        // 检查是否退出
        let is_shutdown = matches!(request, Request::Shutdown);

        // 处理请求
        let response = agent.handle(request);

        // 序列化并输出响应
        let json = serde_json::to_string(&response).unwrap();
        writeln!(writer, "{}", json)?;
        writer.flush()?;

        if is_shutdown {
            break;
        }
    }

    Ok(())
}

// ============================================================
// main
// ============================================================

fn main() -> io::Result<()> {
    let stdin = io::stdin();
    let reader = io::BufReader::new(stdin.lock());
    let mut stdout = io::stdout();
    let mut agent = CommandAgent;

    // 如果没有 stdin 数据（管道输入），打印帮助
    // 简化：始终从 stdin 读取
    run_protocol(reader, &mut stdout, &mut agent)
}

// ============================================================
// 测试
// ============================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ping() {
        let input = r#"{"type":"ping"}"#;
        let mut output = Vec::new();
        let mut agent = CommandAgent;
        run_protocol(input.as_bytes(), &mut output, &mut agent).unwrap();
        let result = String::from_utf8(output).unwrap();
        assert!(result.contains(r#""type":"pong""#));
    }

    #[test]
    fn test_execute_echo() {
        let input = r#"{"type":"execute","command":"echo","args":["hello"]}"#;
        let mut output = Vec::new();
        let mut agent = CommandAgent;
        run_protocol(input.as_bytes(), &mut output, &mut agent).unwrap();
        let result = String::from_utf8(output).unwrap();
        assert!(result.contains("hello"));
        assert!(result.contains(r#""exit_code":0"#));
    }

    #[test]
    fn test_shutdown() {
        let input = r#"{"type":"shutdown"}"#;
        let mut output = Vec::new();
        let mut agent = CommandAgent;
        run_protocol(input.as_bytes(), &mut output, &mut agent).unwrap();
        let result = String::from_utf8(output).unwrap();
        assert!(result.contains(r#""type":"shutdown_ack""#));
    }

    #[test]
    fn test_invalid_json() {
        let input = "not json";
        let mut output = Vec::new();
        let mut agent = CommandAgent;
        run_protocol(input.as_bytes(), &mut output, &mut agent).unwrap();
        let result = String::from_utf8(output).unwrap();
        assert!(result.contains(r#""type":"error""#));
    }
}