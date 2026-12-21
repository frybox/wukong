fn main() {
    let (a, b, c) = (3u8, 2u8, 1u8);
    // 不带 :: 时，< 和 > 就是比较运算符，这是完全合法的表达式：
    let r = a < b > (c); // 解析为 ((a < b) > c)
    println!("{r}");
}
