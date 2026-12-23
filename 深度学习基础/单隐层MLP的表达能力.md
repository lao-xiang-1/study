# 单隐层 MLP 的表达能力

> **核心结论**：单隐层 MLP 是**万能逼近器**，但这只回答「能不能逼近」，不回答「需要多少神经元」和「能不能学出来」。对一般连续函数，达到给定精度所需的宽度随输入维数指数增长；深度可以用更少参数表示某些单隐层需要指数宽度的函数。

这里的「单隐层」指：输入层 → 1 个隐藏层 → 输出层，文献中也叫 2-layer / one-hidden-layer / shallow network。其形式为

$$
f(x)=\sum_{j=1}^{m} a_j\,\sigma(w_j^\top x+b_j)
$$

其中 $m$ 是隐藏神经元个数，$\sigma$ 是激活函数。

## 1. 结论总览

| 研究问题 | 核心结论 | 代表工作 |
| --- | --- | --- |
| 万能逼近（density） | 连续非多项式激活、$m\to\infty$ 时，单隐层在紧集上稠密 | Cybenko 1989；Hornik et al. 1989；Leshno et al. 1993 |
| 定量速率 | Barron 类函数达到 $O(1/m)$；一般连续函数受维数灾难约束 | Barron 1993；Maiorov & Pinkus 1999；Pinkus 1999 |
| 深度分离 | 存在函数类，3 层网络多项式宽度可表示，单隐层需要指数宽度 | Telgarsky 2016；Eldan & Shamir 2016；Malach et al. 2021 |
| 几何复杂度 | 线性区域数随宽度多项式增长，随深度指数增长 | Montúfar et al. 2014；Raghu et al. 2017 |
| 记忆容量 | 单隐层记 $N$ 个样本约需 $\Theta(N)$ 个神经元；高维时可降到 $O(\lceil N/d\rceil)$ | Zhang et al. 2017；Yun et al. 2019；Bubeck et al. 2020 |
| 统计容量 | 分段线性网络的 VC 维约为 $\Theta(WU)$ | Bartlett et al. 2019 |

---

## 2. 经典万能逼近定理

这一阶段研究的是**存在性**：只要隐藏层足够宽，单隐层就能把任意连续函数逼近到任意精度。

- **Cybenko (1989)**：单隐层 sigmoid 网络在紧集上稠密。
- **Hornik, Stinchcombe & White (1989)**：多层前馈网络是万能逼近器。
- **Leshno et al. (1993)**：把激活函数条件放宽为「连续且非多项式」。

经典表述：设 $\sigma$ 是连续、非多项式的激活函数，$K\subset\mathbb{R}^d$ 是紧集，则对任意连续函数 $f\in C(K)$ 和任意 $\varepsilon>0$，存在 $m$、权重与偏置，使

$$
\sup_{x\in K}\left|f(x)-\sum_{j=1}^{m}a_j\sigma(w_j^\top x+b_j)\right|<\varepsilon
$$

需要注意：

- 定理只保证**存在一组权重**，不给出宽度上界；
- 不保证梯度下降能优化到；
- 不保证从有限样本泛化。

---

## 3. 定量逼近速率：Barron 定理与维数灾难

### 3.1 Barron 类的维度无关速率

**Barron (1993)**：若 $f$ 满足傅里叶一阶矩条件

$$
\int_{\mathbb{R}^d} |\omega|\,|\hat f(\omega)|\,d\omega<\infty
$$

则用 $n$ 个 sigmoid 隐藏神经元可以达到积分平方误差

$$
O\!\left(\frac{1}{n}\right)
$$

且这个速率**与输入维度 $d$ 无关**。网络参数数量约为 $nd$，而不是传统固定基展开所需的指数级参数。

直观理解：隐藏单元的位置（方向 $w_j$ 和阈值 $b_j$）是可学习的，网络可以把神经元集中放在函数变化最剧烈的地方；固定网格类方法做不到这一点。

### 3.2 一般连续函数的维数灾难

对**一般连续函数**（没有 Barron 类的频谱限制），单隐层无法摆脱维数灾难：

- **Maiorov & Pinkus (1999)**：单隐层 $n$ 个单元的逼近误差被「$n$ 个 ridge functions 的线性组合」的逼近误差下界约束；并指出双隐层在逼近阶上明显优于单隐层。
- **Pinkus (1999)**：综述了单隐层的 density、导数逼近、插值、逼近阶，以及多隐层带来的差异。
- **Poggio et al. (2017)**：浅层网络逼近一般连续函数时，上下界通常都关于输入维数指数增长；深层网络可以通过复合结构避开维数灾难。

结论：**单隐层是万能的，但在高维、一般函数上不高效**。

---

## 4. 深度分离：为什么不用单隐层

这一组结果直接比较浅层与深层在**参数效率**上的差距。

- **Telgarsky (2016)**：一维锯齿（sawtooth）构造。深度为 $m$、每层 2 个 ReLU 的网络可以产生 $2^m$ 段线性片段；单隐层若精确表示同一函数，需要至少 $2^m-1$ 个隐藏神经元。
- **Eldan & Shamir (2016)**：径向函数 $f(x)=\operatorname{ReLU}(1-\|x\|)$ 可由 3 层网络用多项式数量神经元表示，但任何 2 层（单隐层）网络要达到常数误差都需要指数宽度。
- **Safran & Shamir (2017)、Daniely (2017)**：更多 depth-2 与 depth-3 的分离结果。
- **Malach et al. (2021)**：把分离结果从径向函数推广到更一般的分段振荡函数类。

保留意见：

- 深度分离构造的目标函数往往比较「刻意」，不能直接推出所有自然任务都需要深度；
- 后续工作（如 Safran、Eldan & Shamir 2019）指出，许多自然的 1-Lipschitz 径向函数用多项式宽度的浅层随机特征网络也能很好逼近；
- 因此「深度一定更好」不是对任意函数、任意输入维数都成立的简单结论。

---

## 5. 线性区域数：几何视角

对 ReLU 网络，可用输入空间被划分成的线性区域数衡量复杂度。

- **Montúfar et al. (2014)**：ReLU/maxout 网络的线性区域数随深度指数增长；对单隐层，至多约为 $m$ 个超平面在 $\mathbb{R}^d$ 中的划分区域数：

$$
\sum_{i=0}^{d}\binom{m}{i}
$$

在固定输入维数 $d$ 下，这是 $m$ 的多项式。

- **Raghu et al. (2017)**、**Serra et al. (2018)** 给出更紧的上下界与精确计数方法。

这与深度分离相互呼应：**单隐层的线性区域数随宽度多项式增长，深层随深度指数增长**。

---

## 6. 宽度下界：允许多深时，宽度最少要多大

这一节的结果都是**允许任意深度、但限制每层宽度**的网络，不是单隐层的结论；它们说明了宽度的作用。

- **Lu et al. (2017)**：宽度为 $n+4$ 的 ReLU 网络（任意深度）可以逼近 $L^1(\mathbb{R}^n)$ 中任意函数；宽度为 $n$ 时不行。
- **Hanin & Sellke (2018)**：ReLU 网络逼近紧集上的连续函数，最小宽度为 $d_x+1$。
- **Park, Yun, Lee & Shin (2021)**：对 $L^p(\mathbb{R}^{d_x},\mathbb{R}^{d_y})$ 的万能逼近，ReLU 网络的最小宽度精确为

$$
\max\{d_x+1,\ d_y\}
$$

后续工作（arXiv:2309.10402）进一步讨论了紧域与全空间上最小宽度的差异。

注意：**单隐层若要万能逼近，宽度没有固定上限**；有限宽度只对「允许深度增加」的网络成立。

---

## 7. 有限样本表达力：记忆容量

万能逼近研究整个函数空间；记忆容量研究「给定 $N$ 个样本能不能完全拟合」。

- **Zhang et al. (2017)**：单隐层 ReLU 网络用 $N$ 个隐藏神经元可以记住 $N$ 个实值样本。
- **Yun, Sra & Jadbabaie (2019)**：单隐层记忆 $N$ 个样本需要 $\Theta(N)$ 个隐藏神经元；3 层网络只需 $\Theta(\sqrt{N})$，深度显著提升记忆容量。
- **Bubeck et al. (2020)**：若样本处于一般位置，单隐层只需要 $4\lceil N/d\rceil$ 个隐藏神经元即可记住 $N$ 个任意实标签样本。输入维数越高反而越容易记忆。
- 更早期阈值网络的结果：$N-1$ 个神经元可以记住任意 $N$ 个点（Huang et al. 1991；Sartori & Antsaklis 1991 等）。

注意：**记忆容量不等于泛化能力**。单隐层可以把训练集背下来，不代表它学到了可泛化的规律。

---

## 8. VC 维与统计容量

**Bartlett, Harvey, Liaw & Mehrabian (2019)**：对 ReLU（以及一般分段线性）网络，设 $W$ 为权重数量、$L$ 为层数、$U$ 为非线性单元数，则 VC 维满足

$$
O(WL\log W)
$$

的下界为 $\Omega(WL\log(W/L))$；用非线性单元数表示时，有紧的 $\Theta(WU)$ 界。

对单隐层，若隐藏层有 $m$ 个神经元、输入维数 $d$，则 $W\approx dm$、$U=m$，VC 维大约按 $\Theta(dm^2)$ 增长。

---

## 9. 与 NTK / 核方法的联系

在 NTK（神经正切核）/惰性训练极限下，网络近似于固定特征的核方法，此时表达能力受核空间限制。Yehudai & Shamir (2019) 等指出：核方法（包括 NTK）无法高效逼近单个 ReLU 神经元，而允许特征学习的 2 层网络用梯度法可以。

因此，**单隐层网络的表达能力是否「好用」，还取决于训练是否真的在做特征学习**，而不是停留在固定特征的核极限。

相关笔记：[[深度学习基础/激活函数的作用.md]]、[[深度学习基础/函数拟合的直觉.md]]、[[深度学习基础/网络训练.md]]

---

#flashcards
## 10. 应用直觉：MNIST 需要多大网络
?
### 10.1 输入空间有多大

MNIST 每张图是 $28\times28$ 个像素：

- 8 位灰度（每像素 $0\sim255$）：$256^{784}=2^{6272}\approx 1.15\times10^{1888}$ 种可能输入；
- 二值图：$2^{784}\approx 1.02\times10^{236}$ 种。

而 MNIST 训练集只有 $60{,}000$ 张、测试集 $10{,}000$ 张。真实手写数字只占这个巨大输入空间中极小的一部分（集中在低维流形附近），所以网络不可能覆盖所有可能输入，泛化只能依赖数据分布的结构。
<!--SR:!2027-01-02,10,270-->

---

一种任务本质是在训练集上拟合所有样本

即使在加上新任务，对模型来说也只是多加一些样本。

当然，同一个任务的样本在高维上是成簇的，而不同任务之间的距离 在高维上相差较远。

### 10.2 训练集零误差需要多少隐藏神经元

把“零误差识别”理解为在训练集上拟合所有样本（记忆/插值），而不是要求测试集零错误。标准 MNIST：$N=60{,}000$，$d=784$。

**参数计数下界**：单隐层参数量约为 $dm$，要拟合 $N$ 个任意实标签，至少需要

$$
dm\gtrsim N
\quad\Longrightarrow\quad
m\gtrsim\frac{N}{d}
=\frac{60{,}000}{784}\approx 76.5
$$

即至少约 **77 个隐藏神经元**。

**ReLU 构造性上界**（Bubeck et al. 2020）：数据处于一般位置、标签为任意实数时，$m\ge 4\lceil N/d\rceil$ 即可精确记住全部样本：

$$
m\ge 4\left\lceil\frac{60{,}000}{784}\right\rceil
=4\times77=308
$$

对应参数量约为 $2.45\times10^5$；$m=77$ 时约为 $6.1\times10^4$。

> 结论：最坏情况下，单隐层大约需要 $N/d$ 量级的隐藏神经元。对 MNIST，典型估算为 **约 77–308 个隐藏神经元**（约 $(0.6\sim2.5)\times10^5$ 个参数）。

注意：

- $308$ 是“存在一组权重使零误差”的充分条件，不是 MNIST 上的精确最小值，也不代表梯度下降一定能训出来；
- 对 10 类 one-hot 标签，数量级仍是 $N/d$，但精确常数可能不同；
- 若换成 $8\times8$ 手写数字（$N=1797$，$d=64$）：$4\lceil1797/64\rceil=4\times29=116$ 个隐藏神经元；
- 实验上单隐层 1024 个隐藏单元曾在 MNIST 训练集上达到 100% 准确率（特定训练算法），但这只是可行性参考，不是最小宽度；
- 若要求**测试集**零误差，那不是记忆容量能保证的问题：MNIST 测试集本身有约 $0.15\%$ 的标签错误，当前最好的模型也达不到零错误。

---

## 11. 主要文献

### 万能逼近

- Cybenko (1989), *Approximation by superpositions of a sigmoidal function*. [链接](https://link.springer.com/article/10.1007/BF02551274)
- Hornik, Stinchcombe & White (1989), *Multilayer feedforward networks are universal approximators*. [链接](https://www.sciencedirect.com/science/article/pii/0893608089900208)
- Leshno et al. (1993), *Multilayer feedforward networks with a nonpolynomial activation function can approximate any function*. [链接](https://www.sciencedirect.com/science/article/pii/S0893608005801315)

### 定量速率与下界

- Barron (1993), *Universal approximation bounds for superpositions of a sigmoidal function*. [PDF](http://www.stat.yale.edu/~arb4/publications_files/UniversalApproximationBoundsForSuperpositionsOfASigmoidalFunction.pdf)
- Maiorov & Pinkus (1999), *Lower bounds for approximation by MLP neural networks*. [链接](https://www.sciencedirect.com/science/article/pii/S0925231298001118)
- Pinkus (1999), *Approximation theory of the MLP model in neural networks*. [PDF](https://pinkus.net.technion.ac.il/files/2021/02/acta.pdf)
- Poggio et al. (2017), *Why and when can deep—but not shallow—networks avoid the curse of dimensionality*. [PDF](https://cbmm.mit.edu/sites/default/files/publications/02_761-774_00966_Bpast.No_.66-6_28.12.18_K1.pdf)

### 深度分离与几何复杂度

- Telgarsky (2016), *Benefits of Depth in Neural Networks*. [arXiv](https://arxiv.org/abs/1602.04485)
- Eldan & Shamir (2016), *The Power of Depth for Feedforward Neural Networks*. [arXiv](https://arxiv.org/abs/1512.03965)
- Malach et al. (2021), *The Connection Between Approximation, Depth Separation and Learnability in Neural Networks*. [arXiv](https://arxiv.org/abs/2102.00434)
- Montúfar et al. (2014), *On the Number of Linear Regions of Deep Neural Networks*. [arXiv](https://arxiv.org/abs/1402.1869)
- Raghu et al. (2017), *On the Expressive Power of Deep Neural Networks*. [arXiv](https://arxiv.org/abs/1706.06491)
- Serra et al. (2018), *Bounding and Counting Linear Regions of Deep Neural Networks*. [PDF](https://proceedings.mlr.press/v80/serra18b/serra18b.pdf)

### 宽度下界

- Lu et al. (2017), *The Expressive Power of Neural Networks: A View from the Width*. [arXiv](https://arxiv.org/abs/1709.02540)
- Hanin & Sellke (2018), *Approximating Continuous Functions by ReLU Nets of Minimal Width*. [arXiv](https://arxiv.org/abs/1710.11278)
- Park et al. (2021), *Minimum Width for Universal Approximation*. [arXiv](https://arxiv.org/abs/2006.08859)
- arXiv:2309.10402, *Minimum width for universal approximation using ReLU networks on compact domain*. [链接](https://arxiv.org/abs/2309.10402)

### 记忆容量与 VC 维

- Zhang et al. (2017), *Understanding deep learning requires rethinking generalization*. [arXiv](https://arxiv.org/abs/1611.03530)
- Yun, Sra & Jadbabaie (2019), *Small ReLU networks are powerful memorizers*. [PDF](https://papers.neurips.cc/paper/9688-small-relu-networks-are-powerful-memorizers-a-tight-analysis-of-memorization-capacity.pdf)
- Bubeck, Eldan, Lee & Mikulincer (2020), *Network size and size of the weights for memorization with two-layers neural networks*. [PDF](https://proceedings.neurips.cc/paper_files/paper/2020/file/34609bdc08a07ace4e1526bbb1777673-Paper.pdf)
- Rajput et al. (2021), *On the Optimal Memorization Power of ReLU Neural Networks*. [PDF](https://arxiv.org/pdf/2110.03187)
- Bartlett et al. (2019), *Nearly-tight VC-dimension and Pseudodimension Bounds for Piecewise Linear Neural Networks*. [PDF](https://www.jmlr.org/papers/volume20/17-612/17-612.pdf)

### 综述

- *A Survey on Universal Approximation Theorems* (2024). [arXiv](https://arxiv.org/abs/2407.12895)
- *Approximation Theory for Neural Networks: Old and New* (2026). [arXiv](https://arxiv.org/abs/2605.21451)