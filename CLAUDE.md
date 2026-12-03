# CLAUDE.md

本仓库面向所有 AI agent 的统一说明维护在 **`AGENTS.md`**，下面直接导入，避免两份文档各说一套：

@AGENTS.md

## 仅 Claude Code 相关的补充

- Skills 的正本已经迁到 Pi 的目录（`.pi/skills/`），这里的 `.claude/skills/` 只保留指路存根：
  - `.claude/skills/quiz/SKILL.md` → `.pi/skills/quiz/SKILL.md`（`/quiz <note_path>`）
  - `.claude/skills/organize-words/SKILL.md` → `.pi/skills/organize-words/SKILL.md`（`/organize-words`）
- 只读保护规则：`.claude/rules/protect-original-files.md`（内容已包含在 AGENTS.md 第 8 节）
- `.claude/settings.local.json`、`skills/*/browser_data/`、`__pycache__/` 不入库。
