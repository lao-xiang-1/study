"""把简答题笔记转成 Spaced Repetition 多行闪卡。

源格式（每题为 `## 序号. 题目`，下面是答案，题间用 `---` 分隔）：
    ## 1. 题目

    **答：**

    答案……

    ---

输出格式（`?` 之前不能有空行；`---` 前要留一个空行）：
    #flashcards/马原/简答

    **简答 1、**题目
    ?
    **答：**

    答案……

    ---
"""

import argparse
import re
import sys
from pathlib import Path

TAG = "#flashcards/马原/简答"
HEADING_RE = re.compile(r"^## (\d+)\. (.+)$")


def parse(content: str):
    """返回 [(题号, 题目, 答案行列表), ...]"""
    blocks = []
    current = None

    for raw in content.splitlines():
        m = HEADING_RE.match(raw.strip())
        if m:
            current = [m.group(1), m.group(2), []]
            blocks.append(current)
        elif current is not None:
            current[2].append(raw)

    for block in blocks:
        body = block[2]
        # 去掉题间分隔线（独立一行的 ---）以及首尾空行
        while body and (not body[0].strip() or body[0].strip() == "---"):
            body.pop(0)
        while body and (not body[-1].strip() or body[-1].strip() == "---"):
            body.pop()
        if not body:
            raise ValueError(f"简答 {block[0]} 没有答案")
        if any(line.strip() == "---" for line in body):
            raise ValueError(f"简答 {block[0]} 的答案里含有单独一行的 ---")

    if not blocks:
        raise ValueError("没有解析到任何题目")
    return blocks


def build_card(num, question, body) -> str:
    lines = [f"**简答 {num}、**{question}", "?"]
    lines.extend(body)
    lines += ["", "---"]
    return "\n".join(lines)


def convert(content: str) -> str:
    if "#flashcards" in content:
        raise ValueError("源文件已经包含 #flashcards 标签，拒绝重复转换")
    blocks = parse(content)
    cards = [build_card(*b) for b in blocks]
    return f"{TAG}\n\n" + "\n\n".join(cards) + "\n"


def main():
    parser = argparse.ArgumentParser(description="简答题 Markdown → 闪卡")
    parser.add_argument(
        "source",
        nargs="?",
        default=str(Path(__file__).with_name("简答题.md")),
        help="源 Markdown 路径（默认与本脚本同目录的 简答题.md，原地覆盖）",
    )
    parser.add_argument("-o", "--output", help="输出路径（默认覆盖源文件）")
    args = parser.parse_args()

    source = Path(args.source)
    target = Path(args.output) if args.output else source
    content = source.read_text(encoding="utf-8")

    result = convert(content)
    target.write_text(result, encoding="utf-8", newline="\n")

    print(f"已生成 {result.count(chr(10) + '---' + chr(10))} 张闪卡 → {target}")


if __name__ == "__main__":
    try:
        main()
    except ValueError as e:
        sys.exit(f"错误：{e}")
