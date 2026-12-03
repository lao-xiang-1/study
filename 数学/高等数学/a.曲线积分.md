**链接**：
1. [[数学/高等数学/例题/例子：曲线积分|曲线积分例题]]
2. [积分的直觉](积分的直觉.md)

## 对弧长的曲线积分

#mathf
### 对弧长的曲线积分的概念
?
>函数本身的数值 乘以 弧长.
>可推广至空间曲线

![](assets/曲线积分_图11-1.jpg)

**定义**
- 设 $L$ 为 $xOy$ 面内的一条光滑曲线弧
- 在 $L$ 上任意插入一点列 $M_1,M_2,\cdots,M_{n-1}$ 把 $L$ 分成 $n$ 个小段。设第 $i$ 个小段的长度为 $\Delta s_i$
- $(\xi_i,\eta_i)$ 为第 $i$ 个小段上任意取定的一点，作乘积 $f(\xi_i,\eta_i)\Delta s_i$（$i=1,2,\cdots,n$），并作和 $\sum_{i=1}^{n}f(\xi_i,\eta_i)\Delta s_i$。
如果当各小弧段的长度的最大值 $\lambda\to0$ 时，这和的极限总存在，且与曲线弧 $L$ 的分法及点 $(\xi_i,\eta_i)$ 的取法无关，那么称此极限为函数 $f(x,y)$ 在曲线弧 $L$ 上**对弧长的曲线积分**或**第一类曲线积分**，记作 $\int_L f(x,y)\,\mathrm{d}s$，即
$$ \int_L f(x,y)\,\mathrm{d}s=\lim_{\lambda\to0}\sum_{i=1}^{n}f(\xi_i,\eta_i)\Delta s_i, $$

其中 $f(x,y)$ 叫做**被积函数**，$L$ 叫做**积分弧段**。

在第二目中我们将看到，当 $f(x,y)$ 在光滑曲线弧 $L$ 上连续时，对弧长的曲线积分 $\int_L f(x,y)\,\mathrm{d}s$ 是存在的。以后我们总假定 $f(x,y)$ 在 $L$ 上是连续的。
<!--SR:!2026-12-19,16,290-->

---

#mathf
#### 性质
?
>对弧长的曲线积分与方向无关

**性质 1** 设 $\alpha,\beta$ 为常数，则
$$ \int_L\left[\alpha f(x,y)+\beta g(x,y)\right]\mathrm{d}s=\alpha\int_L f(x,y)\,\mathrm{d}s+\beta\int_L g(x,y)\,\mathrm{d}s. $$

**性质 2** 若积分弧段 $L$ 可分成两段光滑曲线弧 $L_1$ 和 $L_2$，则
$$ \int_L f(x,y)\,\mathrm{d}s=\int_{L_1}f(x,y)\,\mathrm{d}s+\int_{L_2}f(x,y)\,\mathrm{d}s. $$

**性质 3** 设在 $L$ 上 $f(x,y)\leqslant g(x,y)$，则
$$ \int_L f(x,y)\,\mathrm{d}s\leqslant\int_L g(x,y)\,\mathrm{d}s. $$

特别地，有
$$ \left|\int_L f(x,y)\,\mathrm{d}s\right|\leqslant\int_L|f(x,y)|\,\mathrm{d}s. $$
<!--SR:!2026-12-18,15,290-->

---

#mathf
### 二、对弧长的曲线积分的计算法
?
**定理** 设 $f(x,y)$ 在曲线弧 $L$ 上有定义且连续，$L$ 的参数方程为

$$ \begin{cases} x=\varphi(t),\\ y=\psi(t) \end{cases}\quad(\alpha\leqslant t\leqslant\beta), $$

若 $\varphi(t)$、$\psi(t)$ 在 $[\alpha,\beta]$ 上具有一阶连续导数，且 $\varphi'^2(t)+\psi'^2(t)\neq0$，则曲线积分 $\int_L f(x,y)\,\mathrm{d}s$ 存在，且

$$ \int_L f(x,y)\,\mathrm{d}s=\int_\alpha^\beta f[\varphi(t),\psi(t)]\sqrt{\varphi'^2(t)+\psi'^2(t)}\,\mathrm{d}t\quad(\alpha<\beta). \tag*{(1-1)} $$
- $f[\varphi(t),\psi(t)]$ 其实就是 $f(x, y)$ 关于 $t$ 的参数方程。
- $\sqrt{\varphi'^2(t)+\psi'^2(t)}$ 可以看作**长度变化的速度**。

>计算对弧长的曲线积分 $\int_L f(x,y)\,\mathrm{d}s$ 时，只要把 $x,y,\mathrm{d}s$ 依次换为 $\varphi(t),\psi(t),\sqrt{\varphi'^2(t)+\psi'^2(t)}\,\mathrm{d}t$，然后从 $\alpha$ 到 $\beta$ 作定积分就行了。
<!--SR:!2026-12-13,11,270-->

---

#### 证明 
假定当参数 $t$ 由 $\alpha$ 变至 $\beta$ 时，$L$ 上的点 $M(x,y)$ 依点 $A$ 至点 $B$ 的方向描出曲线弧 $L$。在 $L$ 上取一列点

$$ A=M_0,M_1,M_2,\cdots,M_{n-1},M_n=B, $$

它们对应于一列单调增加的参数值

$$ \alpha=t_0<t_1<t_2<\cdots<t_{n-1}<t_n=\beta. $$

根据对弧长的曲线积分的定义，有

$$ \int_L f(x,y)\,\mathrm{d}s=\lim_{\lambda\to0}\sum_{i=1}^{n}f(\xi_i,\eta_i)\Delta s_i. $$

##### $\Delta s_i$ 的转换
设点 $(\xi_i,\eta_i)$ 对应于参数值 $\tau_i$，即 $\xi_i=\varphi(\tau_i)$，$\eta_i=\psi(\tau_i)$，这里 $t_{i-1}\leqslant\tau_i\leqslant t_i$。由于
$$ \Delta s_i=\int_{t_{i-1}}^{t_i}\sqrt{\varphi'^2(t)+\psi'^2(t)}\,\mathrm{d}t, $$
- $\sqrt{\varphi'^2(t)+\psi'^2(t)}$ 可以看作**长度变化的速度**。

应用积分中值定理，有

$$ \Delta s_i=\sqrt{\varphi'^2(\tau_i')+\psi'^2(\tau_i')}\,\Delta t_i, $$

其中 $\Delta t_i=t_i-t_{i-1}$，$t_{i-1}\leqslant\tau_i'\leqslant t_i$。于是

$$ \int_L f(x,y)\,\mathrm{d}s=\lim_{\lambda\to0}\sum_{i=1}^{n}f[\varphi(\tau_i),\psi(\tau_i)]\sqrt{\varphi'^2(\tau_i')+\psi'^2(\tau_i')}\,\Delta t_i. $$

---

由于函数 $\sqrt{\varphi'^2(t)+\psi'^2(t)}$ 在闭区间 $[\alpha,\beta]$ 上连续，我们可以把上式中的 $\tau_i'$ 换成 $\tau_i$，从而

$$ \int_L f(x,y)\,\mathrm{d}s=\lim_{\lambda\to0}\sum_{i=1}^{n}f[\varphi(\tau_i),\psi(\tau_i)]\sqrt{\varphi'^2(\tau_i)+\psi'^2(\tau_i)}\,\Delta t_i. $$

上式右端的和的极限就是函数 $f[\varphi(t),\psi(t)]\sqrt{\varphi'^2(t)+\psi'^2(t)}$ 在区间 $[\alpha,\beta]$ 上的定积分。因为这个函数在 $[\alpha,\beta]$ 上连续，所以这个定积分是存在的，因此上式左端的曲线积分 $\int_L f(x,y)\,\mathrm{d}s$ 也存在，并且有

$$ \int_L f(x,y)\,\mathrm{d}s=\int_\alpha^\beta f[\varphi(t),\psi(t)]\sqrt{\varphi'^2(t)+\psi'^2(t)}\,\mathrm{d}t\quad(\alpha<\beta). $$

---

#mathf
#### 特例
?
如果曲线弧 $L$ 由方程
$$ y=\psi(x)\quad(x_0\leqslant x\leqslant X) $$
给出，那么可以把这种情形看做是特殊的参数方程：
$$ x=t,\quad y=\psi(t)\quad(x_0\leqslant t\leqslant X) $$
从而得出
$$ \int_L f(x,y)\,\mathrm{d}s=\int_{x_0}^{X}f[x,\psi(x)]\sqrt{1+\psi'^2(x)}\,\mathrm{d}x\quad(x_0<X). \tag*{(1-2)} $$

类似地，如果曲线弧 $L$ 由方程
$$ x=\varphi(y)\quad(y_0\leqslant y\leqslant Y) $$
给出，那么有
$$ \int_L f(x,y)\,\mathrm{d}s=\int_{y_0}^{Y}f[\varphi(y),y]\sqrt{1+\varphi'^2(y)}\,\mathrm{d}y\quad(y_0<Y). \tag*{(1-3)} $$
<!--SR:!2026-12-15,12,270-->

---

## 第二节 对坐标的曲线积分

### 一、对坐标的曲线积分的概念与性质

**变力沿曲线所做的功** 设一个质点在 $xOy$ 面内受到力

$$ \boldsymbol{F}(x,y)=P(x,y)\,\boldsymbol{i}+Q(x,y)\,\boldsymbol{j} $$

的作用，从点 $A$ 沿光滑曲线弧 $L$ 移动到点 $B$，其中函数 $P(x,y)$ 与 $Q(x,y)$ 在 $L$ 上连续。要计算在上述移动过程中变力 $\boldsymbol{F}(x,y)$ 所做的功 $W$（图 11-4）。

![](assets/曲线积分_图11-4.jpg)

*图 11-4*

我们知道，如果力 $\boldsymbol{F}$ 是恒力，且质点从 $A$ 沿直线移动到 $B$，那么恒力 $\boldsymbol{F}$ 所做的功 $W$ 等于向量 $\boldsymbol{F}$ 与向量 $\overrightarrow{AB}$ 的数量积，即

$$ W=\boldsymbol{F}\cdot\overrightarrow{AB}. $$

现在 $\boldsymbol{F}(x,y)$ 是变力，且质点沿曲线 $L$ 移动，功 $W$ 不能直接按以上公式计算。然而第一节中用来处理曲线形构件质量问题的方法，原则上也适用于目前的问题。

先用曲线弧 $L$ 上的点 $M_1(x_1,y_1),M_2(x_2,y_2),\cdots,M_{n-1}(x_{n-1},y_{n-1})$ 把 $L$ 分成 $n$ 个小弧段，取其中一个有向小弧段 $\widehat{M_{i-1}M_i}$ 来分析：由于 $\widehat{M_{i-1}M_i}$ 光滑而且很短，可以用有向线段

$$ \overrightarrow{M_{i-1}M_i}=(\Delta x_i)\,\boldsymbol{i}+(\Delta y_i)\,\boldsymbol{j} $$

来近似代替它，其中 $\Delta x_i=x_i-x_{i-1}$，$\Delta y_i=y_i-y_{i-1}$。又由于函数 $P(x,y)$ 与 $Q(x,y)$ 在 $L$ 上连续，可以用 $\widehat{M_{i-1}M_i}$ 上任意取定的一点 $(\xi_i,\eta_i)$ 处的力

$$ \boldsymbol{F}(\xi_i,\eta_i)=P(\xi_i,\eta_i)\,\boldsymbol{i}+Q(\xi_i,\eta_i)\,\boldsymbol{j} $$

来近似代替这小弧段上各点处的力。这样，变力 $\boldsymbol{F}(x,y)$ 沿有向小弧段 $M_{i-1}M_i$ 所做的功 $\Delta W_i$ 可以认为近似地等于恒力 $\boldsymbol{F}(\xi_i,\eta_i)$ 沿 $\overrightarrow{M_{i-1}M_i}$ 所做的功：

$$ \Delta W_i\approx\boldsymbol{F}(\xi_i,\eta_i)\cdot\overrightarrow{M_{i-1}M_i}, $$

即

$$ \Delta W_i\approx P(\xi_i,\eta_i)\Delta x_i+Q(\xi_i,\eta_i)\Delta y_i. $$

于是

$$ W=\sum_{i=1}^{n}\Delta W_i\approx\sum_{i=1}^{n}\left[P(\xi_i,\eta_i)\Delta x_i+Q(\xi_i,\eta_i)\Delta y_i\right]. $$

用 $\lambda$ 表示 $n$ 个小弧段的最大长度，令 $\lambda\to0$ 取上述和的极限，所得到的极限自然地被认作变力 $\boldsymbol{F}$ 沿有向曲线弧所做的功，即

$$ \lim_{\lambda\to0}\sum_{i=1}^{n}\left[P(\xi_i,\eta_i)\Delta x_i+Q(\xi_i,\eta_i)\Delta y_i\right]. $$

这种和的极限在研究其他问题时也会遇到。现在引进下面的定义：

**定义** 设 $L$ 为 $xOy$ 面内从点 $A$ 到点 $B$ 的一条有向光滑曲线弧，函数 $P(x,y)$ 与 $Q(x,y)$ 在 $L$ 上有界。在 $L$ 上沿 $L$ 的方向任意插入一点列 $M_1(x_1,y_1),M_2(x_2,y_2),\cdots,M_{n-1}(x_{n-1},y_{n-1})$，把 $L$ 分成 $n$ 个有向小弧段

$$ \widehat{M_{i-1}M_i}\quad(i=1,2,\cdots,n;\ M_0=A,\ M_n=B). $$

设 $\Delta x_i=x_i-x_{i-1}$，$\Delta y_i=y_i-y_{i-1}$，点 $(\xi_i,\eta_i)$ 为 $\widehat{M_{i-1}M_i}$ 上任意取定的点，作乘积 $P(\xi_i,\eta_i)\Delta x_i$（$i=1,2,\cdots,n$），并作和 $\sum_{i=1}^{n}P(\xi_i,\eta_i)\Delta x_i$。如果当各小弧段长度的最大值 $\lambda\to0$ 时，这和的极限总存在，且与曲线弧 $L$ 的分法及点 $(\xi_i,\eta_i)$ 的取法无关，那么称此极限为函数 $P(x,y)$ 在有向曲线弧 $L$ 上**对坐标 $x$ 的曲线积分**，记作 $\int_L P(x,y)\,\mathrm{d}x$。类似地，如果 $\lim_{\lambda\to0}\sum_{i=1}^{n}Q(\xi_i,\eta_i)\Delta y_i$ 总存在，且与曲线弧 $L$ 的分法及点 $(\xi_i,\eta_i)$ 的取法无关，那么称此极限为函数 $Q(x,y)$ 在有向曲线弧 $L$ 上**对坐标 $y$ 的曲线积分**，记作 $\int_L Q(x,y)\,\mathrm{d}y$。即

$$ \int_L P(x,y)\,\mathrm{d}x=\lim_{\lambda\to0}\sum_{i=1}^{n}P(\xi_i,\eta_i)\Delta x_i, $$

$$ \int_L Q(x,y)\,\mathrm{d}y=\lim_{\lambda\to0}\sum_{i=1}^{n}Q(\xi_i,\eta_i)\Delta y_i, $$

其中 $P(x,y)$、$Q(x,y)$ 叫做**被积函数**，$L$ 叫做**积分弧段**。

以上两个积分也称为**第二类曲线积分**。

在第二目中我们将看到，当 $P(x,y)$ 与 $Q(x,y)$ 在有向光滑曲线弧 $L$ 上连续时，对坐标的曲线积分 $\int_L P(x,y)\,\mathrm{d}x$ 及 $\int_L Q(x,y)\,\mathrm{d}y$ 都存在。以后我们总假定 $P(x,y)$ 与 $Q(x,y)$ 在 $L$ 上连续。

上述定义可以类似地推广到积分弧段为空间有向曲线弧 $\Gamma$ 的情形：

$$ \int_\Gamma P(x,y,z)\,\mathrm{d}x=\lim_{\lambda\to0}\sum_{i=1}^{n}P(\xi_i,\eta_i,\zeta_i)\Delta x_i, $$

$$ \int_\Gamma Q(x,y,z)\,\mathrm{d}y=\lim_{\lambda\to0}\sum_{i=1}^{n}Q(\xi_i,\eta_i,\zeta_i)\Delta y_i, $$

$$ \int_\Gamma R(x,y,z)\,\mathrm{d}z=\lim_{\lambda\to0}\sum_{i=1}^{n}R(\xi_i,\eta_i,\zeta_i)\Delta z_i. $$

应用上经常出现的是

$$ \int_L P(x,y)\,\mathrm{d}x+\int_L Q(x,y)\,\mathrm{d}y $$

这种合并起来的形式。为简便起见，把上式写成

$$ \int_L P(x,y)\,\mathrm{d}x+Q(x,y)\,\mathrm{d}y, $$

也可写成向量形式

$$ \int_L \boldsymbol{F}(x,y)\cdot\mathrm{d}\boldsymbol{r}, $$

其中 $\boldsymbol{F}(x,y)=P(x,y)\,\boldsymbol{i}+Q(x,y)\,\boldsymbol{j}$ 为向量值函数，$\mathrm{d}\boldsymbol{r}=\mathrm{d}x\,\boldsymbol{i}+\mathrm{d}y\,\boldsymbol{j}$。

例如，本目开始时讨论过的变力所做的功可以表达成

$$ W=\int_L P(x,y)\,\mathrm{d}x+Q(x,y)\,\mathrm{d}y, $$

或

$$ W=\int_L \boldsymbol{F}(x,y)\cdot\mathrm{d}\boldsymbol{r}. $$

类似地，把

$$ \int_\Gamma P(x,y,z)\,\mathrm{d}x+\int_\Gamma Q(x,y,z)\,\mathrm{d}y+\int_\Gamma R(x,y,z)\,\mathrm{d}z $$

简写成

$$ \int_\Gamma P(x,y,z)\,\mathrm{d}x+Q(x,y,z)\,\mathrm{d}y+R(x,y,z)\,\mathrm{d}z, $$

或

$$ \int_\Gamma \boldsymbol{A}(x,y,z)\cdot\mathrm{d}\boldsymbol{r}, $$

其中 $\boldsymbol{A}(x,y,z)=P(x,y,z)\,\boldsymbol{i}+Q(x,y,z)\,\boldsymbol{j}+R(x,y,z)\,\boldsymbol{k}$，$\mathrm{d}\boldsymbol{r}=\mathrm{d}x\,\boldsymbol{i}+\mathrm{d}y\,\boldsymbol{j}+\mathrm{d}z\,\boldsymbol{k}$。

如果 $L$（或 $\Gamma$）是分段光滑的，我们规定函数在有向曲线弧 $L$（或 $\Gamma$）上对坐标的曲线积分等于在光滑的各段上对坐标的曲线积分之和。

根据上述曲线积分的定义，可以导出对坐标的曲线积分的一些性质。为了表达简便起见，我们用向量形式表达，并假定其中的向量值函数在曲线 $L$ 上连续。

**性质 1** 设 $\alpha$ 与 $\beta$ 为常数，则

$$ \int_L\left[\alpha\boldsymbol{F}_1(x,y)+\beta\boldsymbol{F}_2(x,y)\right]\cdot\mathrm{d}\boldsymbol{r}=\alpha\int_L\boldsymbol{F}_1(x,y)\cdot\mathrm{d}\boldsymbol{r}+\beta\int_L\boldsymbol{F}_2(x,y)\cdot\mathrm{d}\boldsymbol{r}. $$

**性质 2** 若有向曲线弧 $L$ 可分成两段光滑的有向曲线弧 $L_1$ 和 $L_2$，则

$$ \int_L\boldsymbol{F}(x,y)\cdot\mathrm{d}\boldsymbol{r}=\int_{L_1}\boldsymbol{F}(x,y)\cdot\mathrm{d}\boldsymbol{r}+\int_{L_2}\boldsymbol{F}(x,y)\cdot\mathrm{d}\boldsymbol{r}. $$

**性质 3** 设 $L$ 是有向光滑曲线弧，$L^-$ 是 $L$ 的反向曲线弧，则

$$ \int_{L^-}\boldsymbol{F}(x,y)\cdot\mathrm{d}\boldsymbol{r}=-\int_L\boldsymbol{F}(x,y)\cdot\mathrm{d}\boldsymbol{r}. $$

**证** 把 $L$ 分成 $n$ 小段，相应的 $L^-$ 也分成 $n$ 小段。对于每一个小弧段来说，当曲线弧的方向改变时，有向弧段在坐标轴上的投影，其绝对值不变，但要改变符号，因此性质 3 成立。

性质 3 表示，当积分弧段的方向改变时，对坐标的曲线积分要改变符号。因此关于对坐标的曲线积分，我们必须注意积分弧段的方向。

这一性质是对坐标的曲线积分所特有的，对弧长的曲线积分不具有这一性质。而对弧长的曲线积分所具有的性质 3，对坐标的曲线积分也不具有类似的性质。

### 二、对坐标的曲线积分的计算法

**定理** 设 $P(x,y)$ 与 $Q(x,y)$ 在有向曲线弧 $L$ 上有定义且连续，$L$ 的参数方程为

$$ \begin{cases}x=\varphi(t),\\ y=\psi(t),\end{cases} $$

当参数 $t$ 单调地由 $\alpha$ 变到 $\beta$ 时，点 $M(x,y)$ 从 $L$ 的起点 $A$ 沿 $L$ 运动到终点 $B$，若 $\varphi(t)$ 与 $\psi(t)$ 在以 $\alpha$ 及 $\beta$ 为端点的闭区间上具有一阶连续导数，且 $\varphi'^2(t)+\psi'^2(t)\neq0$，则曲线积分 $\int_L P(x,y)\,\mathrm{d}x+Q(x,y)\,\mathrm{d}y$ 存在，且

$$ \int_L P(x,y)\,\mathrm{d}x+Q(x,y)\,\mathrm{d}y=\int_\alpha^\beta\left\{P[\varphi(t),\psi(t)]\varphi'(t)+Q[\varphi(t),\psi(t)]\psi'(t)\right\}\mathrm{d}t. \tag*{(2-1)} $$

**证** 在 $L$ 上取一点列

$$ A=M_0,M_1,M_2,\cdots,M_{n-1},M_n=B, $$

它们对应于一列单调变化的参数值

$$ \alpha=t_0<t_1<t_2<\cdots<t_{n-1}<t_n=\beta. $$

根据对坐标的曲线积分的定义，有

$$ \int_L P(x,y)\,\mathrm{d}x=\lim_{\lambda\to0}\sum_{i=1}^{n}P(\xi_i,\eta_i)\Delta x_i. $$

设点 $(\xi_i,\eta_i)$ 对应于参数值 $\tau_i$，即 $\xi_i=\varphi(\tau_i)$，$\eta_i=\psi(\tau_i)$，这里 $\tau_i$ 在 $t_{i-1}$ 与 $t_i$ 之间。由于

$$ \Delta x_i=x_i-x_{i-1}=\varphi(t_i)-\varphi(t_{i-1}), $$

应用微分中值定理，有

$$ \Delta x_i=\varphi'(\tau_i')\Delta t_i, $$

其中 $\Delta t_i=t_i-t_{i-1}$，$\tau_i'$ 在 $t_{i-1}$ 与 $t_i$ 之间。于是

$$ \int_L P(x,y)\,\mathrm{d}x=\lim_{\lambda\to0}\sum_{i=1}^{n}P[\varphi(\tau_i),\psi(\tau_i)]\varphi'(\tau_i')\Delta t_i. $$

因为函数 $\varphi'(t)$ 在闭区间 $[\alpha,\beta]$（或 $[\beta,\alpha]$）上连续，我们可以把上式中的 $\tau_i'$ 换成 $\tau_i$，从而

$$ \int_L P(x,y)\,\mathrm{d}x=\lim_{\lambda\to0}\sum_{i=1}^{n}P[\varphi(\tau_i),\psi(\tau_i)]\varphi'(\tau_i)\Delta t_i. $$

上式右端的和的极限就是定积分 $\int_\alpha^\beta P[\varphi(t),\psi(t)]\varphi'(t)\,\mathrm{d}t$。由于函数 $P[\varphi(t),\psi(t)]\varphi'(t)$ 连续，这个定积分是存在的，因此上式左端的曲线积分 $\int_L P(x,y)\,\mathrm{d}x$ 也存在，并且有

$$ \int_L P(x,y)\,\mathrm{d}x=\int_\alpha^\beta P[\varphi(t),\psi(t)]\varphi'(t)\,\mathrm{d}t. $$

同理可证

$$ \int_L Q(x,y)\,\mathrm{d}y=\int_\alpha^\beta Q[\varphi(t),\psi(t)]\psi'(t)\,\mathrm{d}t. $$

把以上两式相加，得

$$ \int_L P(x,y)\,\mathrm{d}x+Q(x,y)\,\mathrm{d}y=\int_\alpha^\beta\left\{P[\varphi(t),\psi(t)]\varphi'(t)+Q[\varphi(t),\psi(t)]\psi'(t)\right\}\mathrm{d}t, $$

这里下限 $\alpha$ 对应于 $L$ 的起点，上限 $\beta$ 对应于 $L$ 的终点。

公式 (2-1) 表明，计算对坐标的曲线积分

$$ \int_L P(x,y)\,\mathrm{d}x+Q(x,y)\,\mathrm{d}y $$

时，只要把 $x,y,\mathrm{d}x,\mathrm{d}y$ 依次换为 $\varphi(t),\psi(t),\varphi'(t)\,\mathrm{d}t,\psi'(t)\,\mathrm{d}t$，然后从 $L$ 的起点所对应的参数值 $\alpha$ 到 $L$ 的终点所对应的参数值 $\beta$ 作定积分就行了。这里必须注意，下限 $\alpha$ 对应于 $L$ 的起点，上限 $\beta$ 对应于 $L$ 的终点，$\alpha$ 不一定小于 $\beta$。

如果 $L$ 由方程 $y=\psi(x)$ 或 $x=\varphi(y)$ 给出，可以看做参数方程的特殊情形。例如，当 $L$ 由 $y=\psi(x)$ 给出时，公式 (2-1) 成为

$$ \int_L P(x,y)\,\mathrm{d}x+Q(x,y)\,\mathrm{d}y=\int_a^b\left\{P[x,\psi(x)]+Q[x,\psi(x)]\psi'(x)\right\}\mathrm{d}x, $$

这里下限 $a$ 对应 $L$ 的起点，上限 $b$ 对应 $L$ 的终点。

公式 (2-1) 可推广到空间曲线 $\Gamma$ 由参数方程

$$ x=\varphi(t),\quad y=\psi(t),\quad z=\omega(t) $$

给出的情形，这样便得到

$$ \begin{aligned}
&\int_\Gamma P(x,y,z)\,\mathrm{d}x+Q(x,y,z)\,\mathrm{d}y+R(x,y,z)\,\mathrm{d}z\\
=&\int_\alpha^\beta\left\{P[\varphi(t),\psi(t),\omega(t)]\varphi'(t)+Q[\varphi(t),\psi(t),\omega(t)]\psi'(t)+R[\varphi(t),\psi(t),\omega(t)]\omega'(t)\right\}\mathrm{d}t,
\end{aligned} $$

这里下限 $\alpha$ 对应 $\Gamma$ 的起点，上限 $\beta$ 对应 $\Gamma$ 的终点。

**例 1** 计算 $\int_L xy\,\mathrm{d}x$，其中 $L$ 为抛物线 $y^2=x$ 上从点 $A(1,-1)$ 到点 $B(1,1)$ 的一段弧（图 11-5）。

![](assets/曲线积分_图11-5.jpg)

*图 11-5*

**解法一** 将所给积分化为对 $x$ 的定积分来计算。由于 $y=\pm\sqrt{x}$ 不是单值函数，所以要把 $L$ 分为 $AO$ 和 $OB$ 两部分。在 $AO$ 上，$y=-\sqrt{x}$，$x$ 从 $1$ 变到 $0$；在 $OB$ 上，$y=\sqrt{x}$，$x$ 从 $0$ 变到 $1$。因此

$$ \begin{aligned}
\int_L xy\,\mathrm{d}x&=\int_{AO}xy\,\mathrm{d}x+\int_{OB}xy\,\mathrm{d}x\\
&=\int_1^0 x\left(-\sqrt{x}\right)\mathrm{d}x+\int_0^1 x\sqrt{x}\,\mathrm{d}x=2\int_0^1 x^{3/2}\,\mathrm{d}x=\frac{4}{5}.
\end{aligned} $$

**解法二** 将所给积分化为对 $y$ 的定积分来计算。现在 $x=y^2$，$y$ 从 $-1$ 变到 $1$。因此

$$ \int_L xy\,\mathrm{d}x=\int_{-1}^{1}y^2\cdot y\cdot\left(y^2\right)'\,\mathrm{d}y=2\int_{-1}^{1}y^4\,\mathrm{d}y=2\left[\frac{y^5}{5}\right]_{-1}^{1}=\frac{4}{5}. $$

**例 2** 计算 $\int_L y^2\,\mathrm{d}x$，其中 $L$ 为（图 11-6）：

（1）半径为 $a$、圆心为原点、按逆时针方向绕行的上半圆周；
（2）从点 $A(a,0)$ 沿 $x$ 轴到点 $B(-a,0)$ 的直线段。

![](assets/曲线积分_图11-6.jpg)

*图 11-6*

**解**（1）$L$ 是参数方程

$$ x=a\cos\theta,\quad y=a\sin\theta $$

当参数 $\theta$ 从 $0$ 变到 $\pi$ 的曲线弧。因此

$$ \begin{aligned}
\int_L y^2\,\mathrm{d}x&=\int_0^\pi a^2\sin^2\theta\,(-a\sin\theta)\,\mathrm{d}\theta=a^3\int_0^\pi\left(1-\cos^2\theta\right)\mathrm{d}(\cos\theta)\\
&=a^3\left[\cos\theta-\frac{\cos^3\theta}{3}\right]_0^\pi=-\frac{4}{3}a^3.
\end{aligned} $$

（2）$L$ 的方程为 $y=0$，$x$ 从 $a$ 变到 $-a$。所以

$$ \int_L y^2\,\mathrm{d}x=\int_a^{-a}0\,\mathrm{d}x=0. $$

从例 2 看出，虽然两个曲线积分的被积函数相同，起点和终点也相同，但沿不同路径得出的积分值并不相等。

**例 3** 计算 $\int_L 2xy\,\mathrm{d}x+x^2\,\mathrm{d}y$，其中 $L$ 为（图 11-7）：

（1）抛物线 $y=x^2$ 上从 $O(0,0)$ 到 $B(1,1)$ 的一段弧；
（2）抛物线 $x=y^2$ 上从 $O(0,0)$ 到 $B(1,1)$ 的一段弧；
（3）有向折线 $OAB$，这里 $O,A,B$ 依次是点 $(0,0),(1,0),(1,1)$。

![](assets/曲线积分_图11-7.jpg)

*图 11-7*

**解**（1）化为对 $x$ 的定积分。$L:y=x^2$，$x$ 从 $0$ 变到 $1$。所以

$$ \int_L 2xy\,\mathrm{d}x+x^2\,\mathrm{d}y=\int_0^1\left(2x\cdot x^2+x^2\cdot2x\right)\mathrm{d}x=4\int_0^1 x^3\,\mathrm{d}x=1. $$

（2）化为对 $y$ 的定积分。$L:x=y^2$，$y$ 从 $0$ 变到 $1$。所以

$$ \int_L 2xy\,\mathrm{d}x+x^2\,\mathrm{d}y=\int_0^1\left(2y^2\cdot y\cdot2y+y^4\right)\mathrm{d}y=5\int_0^1 y^4\,\mathrm{d}y=1. $$

（3）有

$$ \int_L 2xy\,\mathrm{d}x+x^2\,\mathrm{d}y=\int_{OA}2xy\,\mathrm{d}x+x^2\,\mathrm{d}y+\int_{AB}2xy\,\mathrm{d}x+x^2\,\mathrm{d}y. $$

在 $OA$ 上，$y=0$，$x$ 从 $0$ 变到 $1$，所以

$$ \int_{OA}2xy\,\mathrm{d}x+x^2\,\mathrm{d}y=\int_0^1\left(2x\cdot0+x^2\cdot0\right)\mathrm{d}x=0. $$

在 $AB$ 上，$x=1$，$y$ 从 $0$ 变到 $1$，所以

$$ \int_{AB}2xy\,\mathrm{d}x+x^2\,\mathrm{d}y=\int_0^1\left(2y\cdot0+1\right)\mathrm{d}y=1. $$

从而

$$ \int_L 2xy\,\mathrm{d}x+x^2\,\mathrm{d}y=0+1=1. $$

从例 3 可以看出，虽然沿不同路径，曲线积分的值可以相等。

**例 4** 计算 $\int_\Gamma x^3\,\mathrm{d}x+3zy^2\,\mathrm{d}y-x^2y\,\mathrm{d}z$，其中 $\Gamma$ 是从点 $A(3,2,1)$ 到点 $B(0,0,0)$ 的直线段 $AB$。

**解** 直线段 $AB$ 的方程是

$$ \frac{x}{3}=\frac{y}{2}=\frac{z}{1}, $$

化为参数方程得

$$ x=3t,\quad y=2t,\quad z=t, $$

$t$ 从 $1$ 变到 $0$。所以

$$ \begin{aligned}
&\int_\Gamma x^3\,\mathrm{d}x+3zy^2\,\mathrm{d}y-x^2y\,\mathrm{d}z\\
=&\int_1^0\left[(3t)^3\cdot3+3t(2t)^2\cdot2-(3t)^2\cdot2t\right]\mathrm{d}t=87\int_1^0 t^3\,\mathrm{d}t=-\frac{87}{4}.
\end{aligned} $$

**例 5** 设一个质点在点 $M(x,y)$ 处受到力 $\boldsymbol{F}$ 的作用，$\boldsymbol{F}$ 的大小与点 $M$ 到原点 $O$ 的距离成正比，$\boldsymbol{F}$ 的方向恒指向原点。此质点由点 $A(a,0)$ 沿椭圆 $\frac{x^2}{a^2}+\frac{y^2}{b^2}=1$ 按逆时针方向移动到点 $B(0,b)$，求力 $\boldsymbol{F}$ 所做的功 $W$。

**解**

$$ \overrightarrow{OM}=x\,\boldsymbol{i}+y\,\boldsymbol{j},\quad\left|\overrightarrow{OM}\right|=\sqrt{x^2+y^2}. $$

由假设有 $\boldsymbol{F}=-k(x\,\boldsymbol{i}+y\,\boldsymbol{j})$，其中 $k>0$ 是比例常数。于是

$$ W=\int_{\widehat{AB}}\boldsymbol{F}\cdot\mathrm{d}\boldsymbol{r}=\int_{\widehat{AB}}-kx\,\mathrm{d}x-ky\,\mathrm{d}y=-k\int_{\widehat{AB}}x\,\mathrm{d}x+y\,\mathrm{d}y. $$

利用椭圆的参数方程

$$ \begin{cases}x=a\cos t,\\ y=b\sin t,\end{cases} $$

起点 $A$、终点 $B$ 分别对应参数 $t=0$、$t=\frac{\pi}{2}$。于是

$$ \begin{aligned}
W&=-k\int_0^{\frac{\pi}{2}}\left(-a^2\cos t\sin t+b^2\sin t\cos t\right)\mathrm{d}t\\
&=k(a^2-b^2)\int_0^{\frac{\pi}{2}}\sin t\cos t\,\mathrm{d}t=\frac{k}{2}(a^2-b^2).
\end{aligned} $$

### 三、两类曲线积分之间的联系

设有向曲线弧 $L$ 的起点为 $A$，终点为 $B$。曲线弧 $L$ 由参数方程

$$ \begin{cases}x=\varphi(t),\\ y=\psi(t)\end{cases} $$

给出，起点 $A$ 与终点 $B$ 分别对应参数 $\alpha$ 与 $\beta$。不妨设 $\alpha<\beta$（若 $\alpha>\beta$，可令 $s=-t$，$A$、$B$ 对应 $s=-\alpha$、$s=-\beta$，就有 $(-\alpha)<(-\beta)$，把下面的讨论对参数 $s$ 进行即可），并设函数 $\varphi(t)$ 与 $\psi(t)$ 在闭区间 $[\alpha,\beta]$ 上具有一阶连续导数，且 $\varphi'^2(t)+\psi'^2(t)\neq0$，又函数 $P(x,y)$ 与 $Q(x,y)$ 在 $L$ 上连续。于是，由对坐标的曲线积分计算公式 (2-1) 有

$$ \int_L P(x,y)\,\mathrm{d}x+Q(x,y)\,\mathrm{d}y=\int_\alpha^\beta\left\{P[\varphi(t),\psi(t)]\varphi'(t)+Q[\varphi(t),\psi(t)]\psi'(t)\right\}\mathrm{d}t. $$

我们知道，向量 $\boldsymbol{\tau}=\varphi'(t)\,\boldsymbol{i}+\psi'(t)\,\boldsymbol{j}$ 是曲线弧 $L$ 在点 $M(\varphi(t),\psi(t))$ 处的一个切向量，它的方向与参数 $t$ 的增长方向一致；当 $\alpha<\beta$ 时，这个方向就是有向曲线弧 $L$ 的方向。以后，我们称这种方向与有向曲线弧的方向一致的切向量为**有向曲线弧的切向量**。于是，有向曲线弧 $L$ 的切向量为

$$ \boldsymbol{\tau}=\varphi'(t)\,\boldsymbol{i}+\psi'(t)\,\boldsymbol{j}, $$

它的方向余弦为

$$ \cos\alpha=\frac{\varphi'(t)}{\sqrt{\varphi'^2(t)+\psi'^2(t)}},\quad\cos\beta=\frac{\psi'(t)}{\sqrt{\varphi'^2(t)+\psi'^2(t)}}. $$

由对弧长的曲线积分的计算公式可得

$$ \begin{aligned}
&\int_L\left[P(x,y)\cos\alpha+Q(x,y)\cos\beta\right]\mathrm{d}s\\
=&\int_\alpha^\beta\left\{P[\varphi(t),\psi(t)]\frac{\varphi'(t)}{\sqrt{\varphi'^2(t)+\psi'^2(t)}}+Q[\varphi(t),\psi(t)]\frac{\psi'(t)}{\sqrt{\varphi'^2(t)+\psi'^2(t)}}\right\}\sqrt{\varphi'^2(t)+\psi'^2(t)}\,\mathrm{d}t\\
=&\int_\alpha^\beta\left\{P[\varphi(t),\psi(t)]\varphi'(t)+Q[\varphi(t),\psi(t)]\psi'(t)\right\}\mathrm{d}t.
\end{aligned} $$

由此可见，平面曲线弧 $L$ 上的两类曲线积分之间有如下联系：

$$ \int_L P\,\mathrm{d}x+Q\,\mathrm{d}y=\int_L\left(P\cos\alpha+Q\cos\beta\right)\mathrm{d}s, \tag*{(2-2)} $$

其中 $\alpha(x,y)$ 与 $\beta(x,y)$ 为有向曲线弧 $L$ 在点 $(x,y)$ 处的切向量的方向角。

类似地可知，空间曲线弧 $\Gamma$ 上的两类曲线积分之间有如下联系：

$$ \int_\Gamma P\,\mathrm{d}x+Q\,\mathrm{d}y+R\,\mathrm{d}z=\int_\Gamma\left(P\cos\alpha+Q\cos\beta+R\cos\gamma\right)\mathrm{d}s, \tag*{(2-3)} $$

其中 $\alpha(x,y,z)$、$\beta(x,y,z)$、$\gamma(x,y,z)$ 为有向曲线弧 $\Gamma$ 在点 $(x,y,z)$ 处的切向量的方向角。

两类曲线积分之间的联系也可用向量的形式表达。例如，空间曲线弧 $\Gamma$ 上的两类曲线积分之间的联系可写成如下形式：

$$ \int_\Gamma\boldsymbol{A}\cdot\mathrm{d}\boldsymbol{r}=\int_\Gamma\boldsymbol{A}\cdot\boldsymbol{\tau}\,\mathrm{d}s, \tag*{(2-4)} $$

或

$$ \int_\Gamma\boldsymbol{A}\cdot\mathrm{d}\boldsymbol{r}=\int_\Gamma A_\tau\,\mathrm{d}s, \tag*{(2-4')} $$

其中 $\boldsymbol{A}=(P,Q,R)$，$\boldsymbol{\tau}=(\cos\alpha,\cos\beta,\cos\gamma)$ 为有向曲线弧 $\Gamma$ 在点 $(x,y,z)$ 处的单位切向量，$\mathrm{d}\boldsymbol{r}=\boldsymbol{\tau}\,\mathrm{d}s=(\mathrm{d}x,\mathrm{d}y,\mathrm{d}z)$ 称为**有向曲线元**，$A_\tau$ 为向量 $\boldsymbol{A}$ 在向量 $\boldsymbol{\tau}$ 上的投影。
