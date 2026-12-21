# LaTeX 语法

## 多行对齐
$$
\begin{aligned}
1+1 &= 2\\
2+2 &= 4\\
\end{aligned}
$$

## 间隔

在 LaTeX 中，直接按空格键通常无效（多个空格会被编译为一个，甚至被忽略），必须使用**专用命令**来表示间距。按使用场景分为以下几类：

### 1. 水平间距（行内）

- **固定标准间距**（适用于文本和数学模式）：
  - `\quad`：约为当前字体宽度（`1em`），是最常用的中等间隔。
  - `\qquad`：两个 `\quad`（`2em`），用于较大分隔。
- **自定义精确间距**：
  - `\hspace{长度}`：例如 `\hspace{1cm}`、`\hspace{20pt}`。
  - `\hspace*{长度}`：带星号版本可保证在行首或行尾的间距不被吞掉。
- **弹性填充间距**（用于撑满整行）：
  - `\hfill`：将元素推向左右两端（相当于左中右对齐分割）。

### 2. 数学模式专用间距

数学模式下字母和符号会自动调整间距，但以下命令可微调：

| 命令 | 效果 | 长度近似 |
| :--- | :--- | :--- |
| `\,` | 窄间距（最常用） | 3/18 em |
| `\:` | 中等间距 | 4/18 em |
| `\;` | 宽间距 | 5/18 em |
| `\!` | **负间距**（向左回退） | -3/18 em |

*示例*：`$\int x \, dx$`（在 `x` 和 `dx` 间加小空格）。

## 希腊字母

希腊字母用 `\` 加上其英文名称输入：**小写**命令直接写名称（如 `\alpha`），**大写**命令首字母大写（如 `\Gamma`）。

### 小写希腊字母

| 字母 | 命令 | 字母 | 命令 | 字母 | 命令 |
| :---: | :--- | :---: | :--- | :---: | :--- |
| $\alpha$ | `\alpha` | $\beta$ | `\beta` | $\gamma$ | `\gamma` |
| $\delta$ | `\delta` | $\epsilon$ | `\epsilon`（`\varepsilon`） | $\zeta$ | `\zeta` |
| $\eta$ | `\eta` | $\theta$ | `\theta`（`\vartheta`） | $\iota$ | `\iota` |
| $\kappa$ | `\kappa` | $\lambda$ | `\lambda` | $\mu$ | `\mu` |
| $\nu$ | `\nu` | $\xi$ | `\xi` | $o$ | 无命令，直接用 `o` |
| $\pi$ | `\pi`（`\varpi`） | $\rho$ | `\rho`（`\varrho`） | $\sigma$ | `\sigma`（`\varsigma`） |
| $\tau$ | `\tau` | $\upsilon$ | `\upsilon` | $\phi$ | `\phi`（`\varphi`） |
| $\chi$ | `\chi` | $\psi$ | `\psi` | $\omega$ | `\omega` |

### 大写希腊字母

| 字母 | 命令 | 字母 | 命令 | 字母 | 命令 |
| :---: | :--- | :---: | :--- | :---: | :--- |
| $\Gamma$ | `\Gamma` | $\Delta$ | `\Delta` | $\Theta$ | `\Theta` |
| $\Lambda$ | `\Lambda` | $\Xi$ | `\Xi` | $\Pi$ | `\Pi` |
| $\Sigma$ | `\Sigma` | $\Upsilon$ | `\Upsilon` | $\Phi$ | `\Phi` |
| $\Psi$ | `\Psi` | $\Omega$ | `\Omega` | | |

> 其余大写字母（$A$、$B$、$E$、$Z$、$H$、$I$、$K$、$M$、$N$、$O$、$P$、$T$、$X$）与拉丁字母同形，直接输入即可，不需要命令。
>
> 花体变体 `\varepsilon`、`\varphi`、`\vartheta` 等与标准形略有差别，国内外教材各有使用习惯，可自行统一。

## 比较与关系

| 含义 | 符号 | 命令 |
| :--- | :---: | :--- |
| 小于等于 | $\le$ | `\le` |
| 大于等于 | $\ge$ | `\ge` |
| 约等于 | $\approx$ | `\approx` |
| 恒等于 | $\equiv$ | `\equiv` |
| 正比于 | $\propto$ | `\propto` |
| 远小于 | $\ll$ | `\ll` |
| 远大于 | $\gg$ | `\gg` |

## 集合与逻辑

| 含义 | 符号 | 命令 |
| :--- | :---: | :--- |
| 属于 | $\in$ | `\in` |
| 不属于 | $\notin$ | `\notin` |
| 子集 | $\subset$ | `\subset` |
| 并集 | $\cup$ | `\cup` |
| 交集 | $\cap$ | `\cap` |
| 空集 | $\emptyset$ | `\emptyset` |
| 任意 | $\forall$ | `\forall` |
| 存在 | $\exists$ | `\exists` |
| 逻辑与 | $\land$ | `\land` |
| 逻辑或 | $\lor$ | `\lor` |
| 逻辑非 | $\neg$ | `\neg` |

## 微积分与分析

| 含义 | 符号 | 命令 |
| :--- | :---: | :--- |
| 无穷 | $\infty$ | `\infty` |
| 偏导 | $\partial$ | `\partial` |
| 梯度 | $\nabla$ | `\nabla` |
| 积分 | $\int$ | `\int` |
| 环路积分 | $\oint$ | `\oint` |
| 极限 | $\lim_{x \to 0}$ | `\lim_{x \to 0}` |
| 连乘 | $\prod_{i=1}^{n}$ | `\prod_{i=1}^{n}` |
| 根号 | $\sqrt{x}$ | `\sqrt{x}` |

## 希腊字母读音

| 中文名 | 字母 | 命令 |
| :--- | :---: | :--- |
| 阿尔法 | $\alpha$ | `\alpha` |
| 贝塔 | $\beta$ | `\beta` |
| 伽马 | $\gamma$ | `\gamma` |
| 德尔塔 | $\Delta$ | `\Delta` |
| 西塔 | $\theta$ | `\theta` |
| 拉姆达 | $\lambda$ | `\lambda` |
| 缪 | $\mu$ | `\mu` |
| 派 | $\pi$ | `\pi` |
| 西格马 | $\sigma$ | `\sigma` |
| 欧米伽 | $\omega$ | `\omega` |

## 其他常用

| 含义 | 符号 | 命令 |
| :--- | :---: | :--- |
| 省略号 | $\cdots$ | `\cdots` |
| 垂直 | $\perp$ | `\perp` |
| 平行 | $\parallel$ | `\parallel` |
| 角 | $\angle$ | `\angle` |
| 所以 | $\therefore$ | `\therefore` |
| 因为 | $\because$ | `\because` |

---

#flashcards
## 箭头

右箭头 $\rightarrow$ :: `\rightarrow`
<!--SR:!2027-02-08,56,310-->
左箭头 $\leftarrow$ :: `\leftarrow`
<!--SR:!2027-02-16,63,310-->
推出 $\Rightarrow$ :: `\Rightarrow`
<!--SR:!2027-01-24,43,290-->
等价 $\Leftrightarrow$ :: `\Leftrightarrow`
<!--SR:!2027-02-13,60,310-->

## 特殊字符

波浪线 $\sim$ :: `\sim`
<!--SR:!2027-02-10,66,310-->
关系符 $\mid$ :: `\mid`
<!--SR:!2027-01-28,55,310-->
不等于 $\ne$ :: `\ne`
<!--SR:!2027-01-27,54,310-->
求和 $\sum_{i=1}^{n} a_i$ :: `\sum_{i=1}^{n} a_i`
<!--SR:!2027-01-18,47,290-->
正负号 $\pm$ :: `\pm`
<!--SR:!2027-01-16,47,290-->
乘法 $\times$ :: `\times`
<!--SR:!2027-01-27,54,310-->
点乘 $\cdot$ :: `\cdot`
<!--SR:!2027-01-09,29,270-->
除号 $\div$ :: `\div`
<!--SR:!2027-02-21,67,310-->

---
