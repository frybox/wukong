// 对比：同一个 Vec<String>，出现在两种位置
fn make() -> Vec<String> {          // 返回类型：类型位置
    let v: Vec<String> = Vec::<String>::new(); // 左边标注是类型位置，右边 new() 是表达式位置
    v
}

fn main() {
    let a = make();
    let b = Vec<String>::new();     // 表达式位置，但不带 ::
    println!("{:?} {:?}", a, b);
}
