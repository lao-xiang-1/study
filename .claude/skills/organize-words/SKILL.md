---
name: organize-words
description: 导出有道单词本最新一批新增单词生成词块草稿（实现已迁到 Pi 的 .pi/skills/organize-words/）
disable-model-invocation: true
---

本 skill 的实现（脚本、`config.json`、`words.txt`、`browser_data/` 登录态）已整体迁到 Pi 的 skill 目录：

- 完整规则与步骤：`../../../.pi/skills/organize-words/SKILL.md`
- 脚本：`../../../.pi/skills/organize-words/prepare.py`、`export_words.py`
- 运行目录：以 `../../../.pi/skills/organize-words/` 为基准

执行前先读取那份 SKILL.md 并严格按其步骤进行；**不要**在这里另写一份流程。