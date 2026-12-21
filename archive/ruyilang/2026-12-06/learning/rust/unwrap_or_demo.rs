fn main() {
    // Option: Some 就取里面的值，None 就用你给的兜底值
    let a: Option<i32> = Some(5);
    let b: Option<i32> = None;
    println!("{}", a.unwrap_or(0)); // 5
    println!("{}", b.unwrap_or(0)); // 0

    // Result: Ok 就取值，Err 就用兜底值（丢弃错误详情）
    let ok: Result<i32, String> = Ok(5);
    let err: Result<i32, String> = Err("坏了".into());
    println!("{}", ok.unwrap_or(0)); // 5
    println!("{}", err.unwrap_or(0)); // 0

    // 兜底值永远会被求值，即使用不上 —— 打印证明这一点
    let expensive = { println!("兜底值被构造了"); 42 };
    println!("{}", a.unwrap_or(expensive)); // Some(5)，但仍打印"兜底值被构造了"
}
