use std::collections::HashMap;
use std::str::FromStr;

fn main() {
    // ============ parse 返回 Result<F, F::Err> ============
    let ok = "42".parse::<i32>();  // Ok(42)
    let bad = "4x".parse::<i32>(); // Err(ParseIntError)
    println!("{ok:?}");
    println!("{bad:?}");
    // FromStr 是 parse 的真身，等价写法：
    let also: i32 = i32::from_str("7").unwrap();

    // ============ Option 的定义与匹配 ============
    let stock: Option<u32> = Some(3);
    match stock {
        Some(n) if n > 0 => println!("还剩 {n} 台"),
        Some(_) => println!("有记录但为零"),
        None => println!("没有这个商品"),
    }

    // ============ 生活中处处是 Option ============
    let m: HashMap<&str, i32> = [("a", 1)].into_iter().collect();
    println!("get 命中: {:?}  get 落空: {:?}", m.get("a"), m.get("b"));
    let mut it = [1, 2].into_iter();
    println!("next: {:?} next: {:?} next: {:?}", it.next(), it.next(), it.next());
    println!("find: {:?}", "hello".find('l'));

    // ============ 组合子 ============
    let s: Option<&str> = Some(" 10 ");
    let n = s.map(str::trim).and_then(|t| t.parse::<u32>().ok());
    println!("组合子链: {n:?}");
    println!("filter: {:?}", Some(5).filter(|x| x % 2 == 0));

    // ============ Option <-> Result ============
    let none: Option<i32> = None;
    println!("ok_or: {:?}", none.ok_or("缺配置"));
    println!("ok(): {:?}", "x".parse::<i32>().ok());

    // ============ ? 也能用在 Option 上 ============
    fn double(s: Option<i32>) -> Option<i32> {
        Some(s? * 2)
    }
    println!("? 传播: {:?} {:?}", double(Some(21)), double(None));

    // ============ 零成本：niche 优化 ============
    use std::mem::size_of;
    println!(
        "i32={} Option<i32>={} &i32={} Option<&i32>={}",
        size_of::<i32>(),
        size_of::<Option<i32>>(),
        size_of::<&i32>(),
        size_of::<Option<&i32>>(),
    );
    let _ = also;
}
