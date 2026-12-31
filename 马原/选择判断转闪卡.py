"""把选择题 / 判断题题库 Markdown 转成 Spaced Repetition 多行闪卡。

源格式：
    **1****、题干**

    A、 选项
    ...
    正确答案： C

输出格式（一张题一张多行卡，正面题干 + 选项，背面答案，`---` 结束）：
    **单选 1、**题干
    A、选项
    ...
    ?
    **答案：C、选项内容**

    ---

注意：
- 本库配置了 multilineCardEndMarker: "---"，在遇到 `?` 之前只要出现空行就会
  重置当前卡片，所以卡片内部（`?` 之前）不能有空行。
- `---` 前面必须留一个空行，否则 Markdown 会把上一行当成 Setext 标题。
"""

import argparse
import re
import sys
from pathlib import Path

TAG = "#flashcards/马原"

QUESTION_RE = re.compile(r"^\*\*(\d+)\*\*\*\*、(.*)\*\*$")
OPTION_RE = re.compile(r"^([A-D])、\s*(.+)$")
ANSWER_RE = re.compile(r"^正确答案[：:]\s*(.+)$")
TYPE_RE = re.compile(r"(单选题|多选题|判断题)")


def parse_section_type(heading: str) -> str:
    m = TYPE_RE.search(heading)
    if not m:
        raise ValueError(f"无法识别题型：{heading}")
    return {"单选题": "单选", "多选题": "多选", "判断题": "判断"}[m.group(1)]


def parse(content: str):
    """返回 [(题型, 题号, 题干, 选项列表, 答案), ...]"""
    questions = []
    section_type = None

    for raw in content.splitlines():
        line = raw.strip()
        if not line:
            continue

        if line.startswith("######"):
            section_type = parse_section_type(line)
            continue

        if section_type is None:
            continue

        m = QUESTION_RE.match(line)
        if m:
            questions.append([section_type, m.group(1), m.group(2), [], None])
            continue

        m = OPTION_RE.match(line)
        if m:
            questions[-1][3].append(line)
            continue

        m = ANSWER_RE.match(line)
        if m:
            questions[-1][4] = m.group(1).strip()
            continue

        raise ValueError(f"无法识别的行：{line}")

    for qtype, num, text, options, answer in questions:
        if answer is None:
            raise ValueError(f"{qtype} {num} 缺少答案")
        letters = [opt[0] for opt in options]
        if qtype == "判断":
            if answer not in ("正确", "错误"):
                raise ValueError(f"判断 {num} 答案异常：{answer}")
        else:
            if not answer or any(c not in letters for c in answer):
                raise ValueError(f"{qtype} {num} 答案 {answer} 不在选项 {letters} 中")
    return questions


def build_card(qtype, num, text, options, answer) -> str:
    # `?` 之前不能有空行（否则插件会把已读入的题干清空）
    lines = [f"**{qtype} {num}、**{text}"]
    lines.extend(options)
    lines.append("?")

    if qtype == "判断":
        lines.append(f"**答案：{answer}**")
    elif len(answer) == 1:
        opt = next(o for o in options if o.startswith(answer + "、"))
        lines.append(f"**答案：{opt}**")
    else:
        lines.append(f"**答案：{answer}**")
        for letter in answer:
            lines.append(next(o for o in options if o.startswith(letter + "、")))

    lines += ["", "---"]
    return "\n".join(lines)


def convert(content: str) -> str:
    if "#flashcards" in content:
        raise ValueError("源文件已经包含 #flashcards 标签，拒绝重复转换")
    questions = parse(content)
    cards = [build_card(*q) for q in questions]
    return f"{TAG}\n\n" + "\n\n".join(cards) + "\n"


def main():
    parser = argparse.ArgumentParser(description="题库 Markdown → 闪卡")
    parser.add_argument(
        "source",
        nargs="?",
        default=str(Path(__file__).with_name("选择判断.md")),
        help="源 Markdown 路径（默认与本脚本同目录的 选择判断.md，原地覆盖）",
    )
    parser.add_argument("-o", "--output", help="输出路径（默认覆盖源文件）")
    args = parser.parse_args()

    source = Path(args.source)
    target = Path(args.output) if args.output else source
    content = source.read_text(encoding="utf-8")

    result = convert(content)
    target.write_text(result, encoding="utf-8", newline="\n")

    n = result.count("\n---\n")
    print(f"已生成 {n} 张闪卡 → {target}")


if __name__ == "__main__":
    try:
        main()
    except ValueError as e:
        sys.exit(f"错误：{e}")
