"""按 Spaced Repetition 的闪卡间隔把 选择判断.md 拆成 easy / good / hard 三个笔记。

分类依据只有卡片的 SR 调度标记 `<!--SR:!日期,间隔,难度-->`：
- 间隔 4、难度 270（easy 按钮）→ easy
- 间隔 3、难度 250（good 按钮）  → good
- 间隔 1、难度 230（hard 按钮）  → hard

没有 SR 标记（从未复习过）的卡片留在原笔记里。
"""

import re
import sys
from pathlib import Path

SR_RE = re.compile(r"<!--SR:![^,]+,(\d+),(\d+)-->")

# 分类阈值（依据 ease；本笔记里 ease 与间隔一一对应：270↔4、250↔3、230↔1）
def classify(ease: int):
    if ease >= 260:
        return "easy"
    if ease <= 240:
        return "hard"
    return "good"


def parse(content: str):
    """返回 (标签行, [卡片文本, ...])。卡片之间以单独一行 `---` 分隔。"""
    lines = content.splitlines()
    tag = None
    blocks = []
    current = []
    for line in lines:
        if line.strip() == "---":
            blocks.append(current)
            current = []
        else:
            current.append(line)
    blocks.append(current)

    cards = []
    for block in blocks:
        while block and not block[0].strip():
            block.pop(0)
        while block and not block[-1].strip():
            block.pop()
        if not block:
            continue
        if tag is None and block[0].startswith("#"):
            tag = block[0].strip()
            block.pop(0)
            while block and not block[0].strip():
                block.pop(0)
        if block:
            cards.append("\n".join(block))
    if tag is None:
        raise ValueError("找不到开头的 #flashcards 标签行")
    return tag, cards


def build(tag: str, cards) -> str:
    body = "\n\n---\n\n".join(cards)
    return f"{tag}\n\n{body}\n\n---\n"


def main():
    base = Path(__file__).parent
    source = base / "选择判断.md"
    content = source.read_text(encoding="utf-8")
    tag, cards = parse(content)

    groups = {"easy": [], "good": [], "hard": [], "none": []}
    for card in cards:
        m = SR_RE.search(card)
        if not m:
            groups["none"].append(card)
        else:
            groups[classify(int(m.group(2)))].append(card)

    for name in ("easy", "good", "hard"):
        target = base / f"选择判断-{name}.md"
        target.write_text(build(tag, groups[name]), encoding="utf-8", newline="\n")
        print(f"{name}: {len(groups[name])} 张 → {target.name}")

    source.write_text(build(tag, groups["none"]), encoding="utf-8", newline="\n")
    print(f"未分类（无 SR 标记）: {len(groups['none'])} 张，留在 {source.name}")


if __name__ == "__main__":
    try:
        main()
    except ValueError as e:
        sys.exit(f"错误：{e}")
