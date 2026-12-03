---
name: quiz
description: 根据笔记内容生成交互式问答测验，逐个提问并评判回答（实现已迁到 Pi 的 .pi/skills/quiz/）
disable-model-invocation: true
---

本 skill 的实现已迁到 Pi 的 skill 目录，避免两份说明各说一套：

- 完整流程：`../../../.pi/skills/quiz/SKILL.md`
- 调用方式不变：`/quiz <note_path>`，笔记路径由用户提供

执行前先读取上面那个文件，然后严格按它的流程主持测验。不要凭本文件推测步骤。