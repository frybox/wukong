"""Muse 单请求自由生成基准。每次运行独立启动，不复用提示或生成历史。"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

PROMPTS = {
    "quiz": "请独立完成这八个小题，最终只输出一个 JSON 整数数组，按题目顺序写答案，不要写解释或代码块。\n1. 计算 37×16。\n2. 求 135 与 90 的最大公约数。\n3. 从 1 到 100 的整数中有几个 7 的倍数？\n4. Python 表达式 len(set(\"mississippi\")) 的值。\n5. 一个长 9、宽 7 的长方形的周长。\n6. 48 名学生中有 5/8 选择了足球，没选足球的有几位？\n7. 2 的 10 次方减 24 等于多少？\n8. 从 3、11、6、10、7 这五个数里取中位数。",
    "logic": "请独立解下列题目。最终仅返回由八个整数构成的 JSON 数组，依次给出答案。\n1. Python 的 9 // 2 + 2 ** 3 是多少？\n2. 先打八折再涨价 10%，原价 150 元，现在多少元？\n3. 17 时 43 分到 19 时 08 分共多少分钟？\n4. 一颗骰子连续掷两次，两个点数之和为 8 的有序结果有几个？\n5. 6 位选手进行单循环比赛，需要几场？\n6. 45 升混合液含 20% 的盐，再加 15 升水，盐占百分之几？只写百分数的数值。\n7. 将 100 转换为二进制后有几个 1？\n8. 1 到 80 中是 4 的倍数但不是 6 的倍数的正整数有多少个？",
    "sort": "请将下列中文数字分别转换为十进制整数，按输入顺序只输出一个 JSON 数组，不要解释。三千零一、九百八十、两万零三十、五十六、二千三百四十五、十一万、七千零七十、四百零二。",
    "func": "请设计一种高效算法，用 Python 实现函数 longest_unique(s: str) -> int，返回字符串中不包含重复字符的最长连续子串长度，时间复杂度 O(n)。支持空串与 Unicode 字符。最终只输出 Python 函数代码，不要解释。",
    "code": "请用Python编写一个支持并发读写、TTL过期和LRU淘汰的缓存类，给出完整的实现和单元测试。",
    "planets": "请用中文分点详细解释太阳系中八大行星的结构、物理特点、探索历史和大气成分。",
    "qa": "请详细解释为什么天空是蓝色的，日落时又会变红？用适合高中生的中文解释瑞利散射。",
    "story": "写一篇中文短篇科幻小说，主题是一位音乐老师在月球基地发现了一封发给未来的信。用具体的对白与动作推动故事，结局要出人意料。",
    "binary": "请用 Python 实现函数 lower_bound(nums: list[int], x: int) -> int，输入升序整数列表和目标值，返回第一个大于或等于目标值的位置；没有就返回列表长度。不能调用 bisect，要求对数时间。最终只输出函数代码。",
    "gcd": "请用 Python 实现函数 gcd(a: int, b: int) -> int，用辗转相除法求两个整数的最大公约数，正确处理负数与零，不准调用数学库。最终只输出函数代码。",
    "merge": "请用 Python 编写函数 merge_sorted(a: list[int], b: list[int]) -> list[int]，合并两个已排序的升序整数列表，保留重复元素。不能修改输入或调用排序函数。最终只返回函数代码。"
}

EXPECTED = {
    "quiz": [592, 45, 14, 4, 32, 18, 1000, 7],
    "logic": [12, 132, 85, 5, 15, 15, 3, 14],
    "sort": [3001, 980, 20030, 56, 2345, 110000, 7070, 402],
}


def measure(args, name, gap):
    env = dict(os.environ, WUKONG_MUSE_LOOKUP="0", WUKONG_MUSE_SPEC_PROF="1",
               WUKONG_MUSE_DRAFT_GAP=str(gap), WUKONG_SPEC="1")
    cmd = [str(args.bin.resolve()), "run", str(args.model), PROMPTS[name],
           "--backend", "cuda", "--ctx-size", "4096", "-n", str(args.tokens), "-t", "0"]
    run = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if run.returncode:
        raise RuntimeError(run.stderr[-1000:])
    text, sep, metrics = run.stdout.rpartition("\n-------------------\nPrefill:")
    if not sep or "[muse-spec]" not in run.stderr:
        raise RuntimeError("未找到推测解码统计，请检查模型和草稿文件")
    generated = re.search(r"Generate: (\d+) tokens in ([\d.]+) s\s+\(([\d.]+) tok/s\)", metrics)
    changed = re.search(r"\[muse-gap\] changed=(\d+)", run.stderr)
    if bool(gap) != bool(changed):
        raise RuntimeError("实际验证模式与请求不匹配")
    n, sec, rate = generated.groups()
    _, marker, body = text.rpartition("<|start|>assistant to=user<|message|>")
    if not marker:
        _, marker, body = text.partition("to=user<|message|>")
    answer = body.strip() if marker else ""
    row = dict(case=name, gap=gap, tokens=int(n), seconds=float(sec),
               tps=float(rate), eos="Stop reason: EOS" in metrics,
               changed=int(changed[1]) if changed else 0,
               rounds=int(re.search(r"Spec: rounds=(\d+)", metrics)[1]))
    if name in EXPECTED:
        try:
            got = json.loads(answer)
        except ValueError:
            got = None
        valid = isinstance(got, list) and len(got) == 8 and all(type(x) is int for x in got)
        row["correct"] = sum(a == b for a, b in zip(got, EXPECTED[name])) if valid and row["eos"] else 0
    # 仅保存最终回答。对程序题不自动执行生成代码。
    row["answer"] = answer
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--bin", type=Path, default=Path("zig-out/bin/wukong"))
    parser.add_argument("--cases", nargs="+", choices=tuple(PROMPTS), default=["quiz", "logic", "sort", "func", "code", "qa"])
    parser.add_argument("--gaps", type=float, nargs="+", default=[0, 6])
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.tokens <= 3500 or args.repeat < 1 or any(not 0 <= g <= 6 for g in args.gaps):
        parser.error("请使用 1 到 3500 的输出长度、正重复次数和 0 到 6 的分差")
    for _ in range(args.repeat):
        for name in args.cases:
            for gap in args.gaps:
                print(json.dumps(measure(args, name, gap), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
