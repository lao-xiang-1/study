# AGENTS.md

给在本仓库（Obsidian 个人知识库）里工作的 AI agent 的统一说明。
Claude Code 通过 `CLAUDE.md` 里的 `@AGENTS.md` 导入本文件；OpenCode / Claudian 等直接读取本文件。

> 先读两份短文档，它们定义了「怎么改」和「为什么这样记」：
> - `.claude/rules/protect-original-files.md` —— 原文件默认只读
> - `review的标准.md` —— 复习方法论（卡片要小、要熟、不要混入待学内容）

---

## 1. 这是什么仓库

- 个人学习笔记库，Obsidian vault，**纯 Markdown**，没有构建、测试、lint 流程，也没有包管理器。
- 目标：把「学过的所有东西」沉淀成**能长期复习的短笔记**，配合 Spaced Repetition 插件反复过。
- 写作语言：中文为主；术语首次出现时在括号里注英文，如「阻尼比（Damping Ratio）」。
- 大量笔记由 AI 起草、人工审阅，**仍可能有错误**：修改时优先「指出问题并给出依据」（教材、推导、可核实的来源），不要凭印象大改。
- 内容原则：**只记最重要的、会长期复用的东西，宁短勿长**（见 `README.md`）。
- 远程：`git@github.com:lao-xiang-1/study.git`，主分支 `main`。

## 2. 目录结构

| 目录 | 内容 |
| --- | --- |
| `工程数学/` | 信号与系统、信号处理、复变函数与积分变换、自动控制原理（原顶层课目已并入此处） |
| `数学/` | `高等数学/`、`线性代数/`、`概率论/`，以及若干零散公式笔记 |
| `机器学习/` | 机器学习课程笔记，含 `理论/`、`神经网络/`、`论文阅读/`、`例题/` |
| `深度学习基础/` | 反向传播、优化器、激活函数、自动微分、损失函数等 |
| `最优化理论与方法/` | 凸优化、对偶、KKT、线性规划 |
| `数据结构与算法分析/` | 哈希表、图论、KMP、复杂度、著名问题 |
| `计算机基础/` | `计算机网络/`、`计算机系统结构/`（各含 `整理/` 提炼版） |
| `理论神经科学/` | 神经编码、调谐曲线 |
| `English/` | 词块 `lexical-chunk.md`、句子卡 `sentences.md`、短语 `Phrase.md`、作文 `My Experiences and Reflections in English/`、翻译 `note-translate/`、听力转写 `Youtube Video Transcript/` |
| `日本语/` | 五十音、新词、输入法 |
| `code/` | 工具与语言速查：`python/`、`linux基础/`、`leetcode/`、`jax/`、`uv/`、`opencv原理学习/`、`嵌入式开发/` |
| `project/` | 实际项目：`Cartpole/`（PPO/强化学习）、`pcx/`、`transformer-from-scratch/`、`uav_python/` |
| `paper/` | 论文阅读笔记 + PaddleOCR 转出的论文全文 |
| `cs/` | 杂项剪藏（当前只有一条游戏地图道具笔记，与「计算机科学」无关） |
| `Clippings/` | 网页剪藏，**已 gitignore，不入库** |
| `agent/` | 只有 `mcp.md`（MCP 协议笔记，与 agent 配置无关） |
| `assets/`（根） | 少量跨目录共用图片 |

**每个课程目录内部的通用子目录**：

- `assets/` —— 图片附件（Obsidian 的 attachment folder 就是 `./assets`）
- `attachment/` —— 单篇笔记的展开推导、补充材料（比正文更长的证明放这里）
- `例题/` —— 例题、作业、试卷
- `整理/` —— 从原始笔记 / OCR 全文提炼出的压缩版

## 3. 命名与链接约定

- 笔记文件名：`序号.中文标题.md`，序号通常对应课程章节，如 `5.网络层.md`
- 跨章节的补充笔记不编号，直接意译命名，如 `系统类型.md`、`频率特性.md`、`反馈回路变化量求解.md`。
- 原始素材（PDF / OCR 输出）保留 `xxx.pdf_by_PaddleOCR-VL-1.6.md` 这类带来源的名字，便于回溯。
- 图片放**就近的** `assets/`，命名两类都接受：`Pasted image YYYYMMDDHHMMSS.png`（插件自动）和 `笔记名-图4-10.jpg`（手工/批量下载）。
- 图片放**就近的** `assets/`，链接写**相对当前笔记**的路径：同目录笔记用 `![](assets/xxx.png)`，`attachment/`、`例题/` 里用 `![](../assets/xxx.png)`。少数早期笔记残留 `/课程/assets/...` 或 `![[xxx.png]]`，改到那篇时顺手统一成相对路径。
- 笔记开头的链接块：`**链接**：` + 有序列表的 Markdown 相对链接（如 `1. [MATLAB 实现](attachment/MATLAB%20实现.md)`），路径相对当前笔记，含空格用 `%20` 编码。

## 4. 排版规范

- 标题：可以用 H1「中文（English）」开头，如 `# 数据链路层（Data Link Layer）`；也有一批课目笔记直接从引言或正文开始（如 `工程数学/自动控制原理/`），不必强加 H1。
- 分节：`## 一、…` 与 `## 1. …` 两种编号风格都存在；**改某一篇时沿用该篇已有风格**，在一篇里不要混用。
- 列表：`-`，嵌套用 2 空格。
- 关键术语：`**加粗**`；首次出现的英文缩写给出全称，如「最大传送单元（MTU, Maximum Transfer Unit）」。
- 数学：块级 `$$...$$`、行内 `$...$`；不要用 `\(...\)`、`\[...\]`。多行推导用 `\begin{aligned}`。
- 补充说明、易错点、关键区分：`> ` 引用；Obsidian callout（`> [!note]`）也允许，与所在笔记保持一致。
- 表格：标准 Markdown，`| --- |` 或带对齐。
- 分节分隔：单独一行 `---`。
- 不要留 PPT / 课本页码、不要重复标题、不要在标题里带句号。
- 篇幅：一个知识点一段话 + 一张表/一个公式即可；能砍就砍。

## 5. 课程符号约定（同一门课内必须一致）

| 课程 | 规范符号 / 写法 |
| --- | --- |
| 自动控制原理 | `G(s)`、`H(s)`、`C(s)`、`R(s)`、`\Phi(s)`、`\omega_n`、`\zeta`、`\omega_d`、`\sigma=\zeta\omega_n` |
| 信号与系统 / 信号处理 | `f(t)`、`F(j\omega)`、`a_n`、`b_n`、`u(t)`（单位阶跃，**不用** `\varepsilon(t)`）、`\delta(t)`、`h(t)`、`\omega_0` |
| 复变函数与积分变换 | `z=x+iy`、`s=\sigma+j\omega`（拉氏域用 j）、`f(z)`、`\oint_C`、`\mathcal{L}` |
| 线性代数 | `A`、`\|A\|`（行列式）、`A^{-1}`、`R(A)`（秩）、`\lambda`、`\alpha` |
| 概率论 | `X`、`E(X)`、`D(X)` 或 `Var(X)`（方差，两种写法都存在，**单篇内保持一致**）、`Cov(X,Y)`、`p(x)`、`H(X)` |
| 最优化 | `\min f(x)\ \text{s.t.}\ g_i(x)\le 0`、`L(x,\lambda,\mu)`、KKT 条件、`\nabla f` |
| 机器学习 / 深度学习 | `\mathbf{x}`、`\mathbf{w}`、`\theta`、`\mathcal{L}`、`\nabla_\theta`、`\sigma(\cdot)` |
| 计算机网络 | CIDR 记法 `192.168.1.0/24`、`MTU`、`ARP`、`FCS`、五层模型命名（应用/运输/网络/链路/物理） |

新增内容时先搜同目录已有笔记用了什么写法，照抄，不要另起一套。

## 6. 间隔重复（本库的核心特性）

插件 `obsidian-spaced-repetition`（配置文件 `.obsidian/plugins/obsidian-spaced-repetition/data.json`，**不入库**）。

**卡片标签**——只有带这些标签的内容才会被解析成卡片：

`#flashcards`、`#en`、`#ja`、`#code`、`#flashpaper`、`#mathf`

**笔记复习标签**——整篇笔记进入复习队列：

`#review`、`#math`、`#ml`、`#code`、`#paper`、`#course`、`#circuit`、`#mpit`

标签可带子级，如 `#en/Phrase`、`#en/Sentence`。

**卡片语法**：

| 形式 | 写法 |
| --- | --- |
| 多行卡（正向） | 问题 → 单独一行 `?` → 答案 → 可选 `---` 结束 |
| 多行卡（反向） | 同上，分隔符换成 `??` |
| 单行卡 | `问题::答案` |
| 单行反向卡 | `问题:::答案` |
| 填空卡 | 用双等号包住挖空处（Obsidian 高亮语法，如 ==答案==），或 `{{答案}}` / `{{答案;;提示}}` |

> **坑：双等号挖空语法不能写进反引号。** 本库 Dataview 的 `inlineQueryPrefix` 是等号，
> 任何以等号开头的行内代码或代码块都会被当成行内查询去解析，弹出
> `Dataview (inline field '…'): PARSING FAILED`。要提到这个语法就用普通文本描述，
> 或给代码内容前面加一个反引号（双层反引号包裹），避免它被当成查询。

示例（摘自 `计算机基础/计算机网络/4.链路层.md`）：

```markdown
#flashcards
## 二、数据链路层的三大功能
?
### 1. 封装成帧（Framing）
…
---
```

**铁律**：

- `<!--SR:!2027-02-03,62,310-->` 是插件写入的调度数据：**绝不手改、删除、复制、批量重排**。
- 一张卡只放一个知识点，卡面要短到几秒能答出；一张卡里不要塞「还没学会的内容」（见 `review的标准.md`）。
- 已有卡片不要动；要补充就新增卡。**不要擅自给整篇笔记加 `#flashcards`**（会让复习队列暴涨），确有必要先问。
- 笔记级复习（`#review` 等）同理：不要批量添加标签。

## 7. 英语词块 / 词汇工作流

- 词块主文件：`English/lexical-chunk.md`（`#en`，按「同族词 / 严格近义反义 / 同一封闭范畴」组块）；草稿 `lexical-chunk-draft.md`。
- 由 `.pi/skills/organize-words/` 驱动（Claude/Claudian 侧只留指路存根）：从有道单词本导出新词（`prepare.py`、`export_words.py`、`words.txt`、`config.json`）。
- 该流程的硬性要求：改词块笔记前先确认 git 干净 → 先写草稿给用户筛选 → 用户确认后才改正文 → 不写 SR 标记、不补充词表外的单词。
- `English/sentences.md` 是中→英句子卡（`#en/Sentence`）；`English/Phrase.md` 是短语卡（`#en/Phrase`），用 `::` 单行卡。

## 8. 工作纪律

1. **默认只读**：见 `.claude/rules/protect-original-files.md` —— 未经明确许可，不修改、不删除、不改名、不移动任何已有文件；「帮我优化一下」不算许可，需要先提出方案（diff / 新建副本）。
2. 改名、移动、批量重排、删除等结构性操作：先列清单 + 理由，等用户确认再动手。
3. 删除交给 Obsidian（移入 `.trash/`），不要 `rm`；`.trash/` 已 gitignore。
4. 新增笔记：放到对应课程的合适子目录，沿用该目录的命名风格；跨课程的综合笔记放课程的 `整理/` 或课程根目录。
5. 改完要汇报：改了哪些文件、为什么；若修正了公式或结论，给出依据。
6. 不加 emoji 装饰、不写「本节小结」这类空话、不写「本文由 AI 生成」的免责声明（README 已经说明过）。
7. 回复用中文；路径、代码、命令保持原样。
8. 提交信息：简短中文或英文，如 `update 复变函数`、`add 网络层笔记`、`review`。

## 9. 环境与工具

- Windows 11，仓库根 `D:\docs\study`。路径含中文，写 shell 命令时注意加引号。
- Python：仓库有 `.venv/`（含 playwright，供 organize-words 使用）。优先 `uv run python <file>`，不要裸跑 `python`。
- 联网检索与抓取：只用 Tavily MCP（`tavily_search` / `tavily_extract` / `tavily_crawl` / `tavily_map` / `tavily_research`），不要用别的抓取方式。
- 仓库脚本：
  - `download_images.py` —— 把 PaddleOCR 输出里的远程图片下载到本地 `assets/`
  - `split_chapter.py` —— 拆分过大的章节笔记
- Obsidian 插件：spaced-repetition、dataview、marp-slides、excalidraw、paste-image-rename、fix-math、del-math-space、realclaudian 等。`.obsidian/` 不入库，**除非用户要求，不要改配置**。
- `.claude/` 中的 rules / settings.json 会随仓库同步；`settings.local.json`、`skills/*/browser_data/`、`__pycache__/` 不入库。

## 10. Agent 配置布局（pi 与 Claude 共存）

同一份仓库同时给 pi 和 Claude Code / Claudian 用，**规则和 skill 只存一份**：

| 位置 | 谁读 | 内容 |
| --- | --- | --- |
| `AGENTS.md`（根） | pi、Copilot 直接读；Claude 经 `CLAUDE.md` 的 `@AGENTS.md` 导入 | 唯一权威说明 |
| `CLAUDE.md`（根） | Claude Code / Claudian | 只做导入 + Claude 专属补充 |
| `.pi/skills/<name>/SKILL.md` | pi | skill 正本：`quiz`（纯说明）、`organize-words`（含脚本、`config.json`、登录态） |
| `.pi/prompts/<name>.md` | pi | prompt 模板，注册成 `/quiz`、`/organize-words` |
| `.claude/skills/<name>/SKILL.md` | Claude / Claudian | 只有指路存根，指向 `.pi/skills/<name>/SKILL.md` |
| `.claude/rules/`、`.claude/settings.json` | Claude / Claudian | Claude 专属：只读保护规则原文、权限白名单；pi 没有对应机制（靠项目信任 + 沙箱） |

- **改 skill 只改 `.pi/skills/` 里的正本**，不要在两处各写一份流程，否则必然跑偏。
- 根目录同时有 `AGENTS.md` 和 `CLAUDE.md`：pi 每个目录**只取第一个存在的**（`AGENTS.override.md` → `AGENTS.md` → `CLAUDE.md`），所以 pi 读 `AGENTS.md`、Claude 读 `CLAUDE.md` 并展开其中的 `@AGENTS.md`；两边不会重复加载。
- 调用方式：pi 用 `/skill:quiz <路径>` 或模板 `/quiz <路径>`（模板同样有 `/organize-words`）；Claude 用 `/quiz <路径>`。两个 skill 都设了 `disable-model-invocation: true`，模型不会自作主张触发，必须显式调用。
- 29 MB 的 `browser_data/`（有道登录态）、`__pycache__/`、`lexical-chunk-draft.md` 由 skill 自带 `.gitignore` 排除，不入库。
- pi 第一次在这个目录启动会问一次项目信任（`.pi/skills`、`.pi/prompts` 属于受保护资源，未信任时**完全不会加载**）；批准后记在 `~/.pi/agent/trust.json`，也可随时用 `/trust` 改。改完 skill / 模板后在当前会话用 `/reload` 生效。

## 11. 其他

- 根目录的 `书签浏览时间统计.md`（dataview 面板）、`cache.md`（gitignore）、`review的标准.md`、`README.md` 是仓库级文档，不属于任何课程。
