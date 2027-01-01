#!/usr/bin/env python3
"""下载 WikiText-2 纯文本并转成 `wukong tune` 可吃的纯文本文件。

训练集：wikitext-2-v1 的 train 划分前 N 行段落 -> data/tune/train.txt
测试集：wikitext-2-v1 的 validation 划分前 M 行段落 -> data/tune/test.txt
（用官方 validation 划分做测试，避免与训练集重叠；当前 `wukong tune`
只做训练，测试集留给将来的 `wukong eval` perplexity 评估与手工对比。）

数据源走 hf-mirror.com 镜像：HF_HUB_ENDPOINT=https://hf-mirror.com
依赖：huggingface_hub + pyarrow（pip install --user huggingface_hub pyarrow）

用法：
    python3 scripts/fetch_tune_data.py [--train-rows 20000] [--test-rows 4000] [--out-dir data/tune]
"""

import argparse
import os
import sys

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REPO = "Salesforce/wikitext"
CONFIG = "wikitext-2-v1"


def fetch(split: str, rows: int, out_path: str) -> None:
    path = hf_hub_download(
        repo_id=REPO,
        repo_type="dataset",
        filename=f"{CONFIG}/{split}-00000-of-00001.parquet",
        endpoint="https://hf-mirror.com",
    )
    table = pq.read_table(path, columns=["text"])
    texts = table.column("text").to_pylist()[:rows]
    kept = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for text in texts:
            text = text.strip()
            if not text:
                continue
            f.write(text + "\n")
            kept += 1
    size = os.path.getsize(out_path)
    print(f"{split}: 写出 {kept} 行段落，{size / 1024:.0f} KiB -> {out_path}")


def main() -> int:
    ap = argparse.ArgumentParser(description="下载 WikiText-2 并转成 wukong tune 纯文本")
    ap.add_argument("--train-rows", type=int, default=20000, help="训练集前 N 行段落")
    ap.add_argument("--test-rows", type=int, default=4000, help="测试集前 M 行段落（validation 划分）")
    ap.add_argument("--out-dir", default="data/tune", help="输出目录")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    fetch("train", args.train_rows, os.path.join(args.out_dir, "train.txt"))
    fetch("validation", args.test_rows, os.path.join(args.out_dir, "test.txt"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
