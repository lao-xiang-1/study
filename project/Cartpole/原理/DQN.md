# 5.2 DQN 的结构与实现

## 本节导读

**核心内容**

- 掌握 Q 网络的架构与损失函数：用神经网络近似 $Q(s,a)$，通过均方 TD Error 训练。
- 理解经验回放（Experience Replay）如何打破样本相关性、提高数据利用效率。
- 理解目标网络（Target Network）如何通过延迟参数更新稳定训练目标。

**核心公式**

$$
\mathcal{L}(\theta) = \mathbb{E}\left[\left( r + \gamma (1 - d) \max_{a'} Q(s', a'; \theta^-) - Q(s, a; \theta) \right)^2\right]
$$

> **深度 Q 网络损失函数（MSE TD Error）：**
>
> - $\theta$：Q 网络的参数——正在被训练的"学生"。
> - $\theta^-$：目标网络的参数——一个慢更新的副本，专门用来生成"标准答案"。
> - $Q(s, a; \theta)$：Q 网络对当前状态-动作对的打分，即"学生的回答"。
> - $d$：终止标记。若 episode 真正终止，$d=1$，没有下一状态价值；否则 $d=0$。
> - $r + \gamma (1-d) \max_{a'} Q(s', a'; \theta^-)$：TD Target，即时奖励加上目标网络给出的打折未来最高分，即"标准答案"。
> - 外层 $\mathbb{E}$：对所有可能的转移 $(s, a, r, s')$ 取期望，实践中从经验回放池随机采样来近似。

Sutton & Barto 所说的”致命三要素”（deadly triad）：函数逼近 + 自举 + 离线策略学习，三者同时出现会让训练极不稳定。

DQN 的答案是三个组件。
**Q 网络**负责替代表格，给每个动作输出价值估计；
**经验回放**负责把连续交互得到的样本打散，让训练 batch 不再只反映最近几步；
**目标网络**是 Q 网络的冻结副本，专门用来计算 TD Target，参数每隔 C 步才从 Q 网络硬拷贝一次，在两次拷贝之间靶子不动。
把这三件事合在一起，才得到通常意义上的深度 Q 网络。

>DQN 其实很容易发散，很难训练

#flashcards
## Q 网络与损失函数
?
只用一个网络会让 TD Target 跟着参数一起动。DQN 的解决方案是维护**两个结构相同但更新节奏不同的网络**：

- **Q 网络**（参数 $\theta$）：负责选择动作和日常训练，每步被梯度下降更新。这是”学生”。
- **目标网络**（参数 $\theta^-$）：Q 网络的冻结副本，专门用来计算 TD Target。参数每隔 C 步从 Q 网络硬拷贝一次，在两次拷贝之间完全不动。这是”阅卷老师”。

两个网络结构完全相同，区别只在于参数更新的节奏。这种设计把”预测”和”生成标准答案”解耦，让 Q 网络在一段时间内面对一个稳定的优化目标。

### Q 网络的架构

Q 网络做的事情很简单：接收一个状态 $s$，输出每个动作的 Q 值。

```python
import torch
import torch.nn as nn

class QNetwork(nn.Module):
    """Q-Network：输入状态，输出每个动作的 Q 值"""

    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

    def forward(self, x):
        return self.net(x)  # 输出形状: (batch_size, action_dim)
```

我们用和 Q-Learning 一样的方式构造 TD Target：
$$\text{TD Target} = r + \gamma (1-d) \max_{a'} Q(s', a')$$

然后最小化网络输出和 TD Target 之间的均方误差：
$$\mathcal{L}(\theta) = \mathbb{E}\left[\left( r + \gamma (1-d) \max_{a'} Q(s', a'; \theta^-) - Q(s, a; \theta) \right)^2\right]$$
- $\theta$ ：Q-Network 的参数（正在被训练的那个网络）
- $\theta^-$ ：目标网络的参数（Q 网络的冻结副本）
- $Q(s, a; \theta)$ ：学生当前的回答："我觉得这步值 $X$ 分"
- $r$ ：这一步实际拿到的即时奖励
- $d$ ：是否真正终止
- $\gamma (1-d) \max_{a'} Q(s', a'; \theta^-)$ ：从新局面出发，目标网络给出的最高未来分，再打个折
- $r + \gamma (1-d) \max_{a'} Q(s', a'; \theta^-)$ ：TD Target——"这件事应该值多少分"

外面的 $\mathbb{E}$ 表示"对所有可能的转移 $(s, a, r, s')$ 取平均"。在实践中，我们不可能穷举所有转移，所以从经验回放池里随机采样一批来近似这个期望——这就是 SGD（随机梯度下降）的"随机"的含义。
<!--SR:!2026-12-11,3,250-->

---

#flashcards
## 经验回放
?
在监督学习中，训练数据是预先收集好的、打乱顺序的，每个 mini-batch 里的样本近似独立。强化学习完全不是这样：智能体每走一步产生一条经验 $(s, a, r, s', d)$，连续几步的经验描述的是同一个场景的微小变化。

这意味着如果直接拿刚经历的数据训练网络，相邻样本几乎一模一样——CartPole 里连续两帧的观测向量可能只差小数点后几位。深度学习要求数据近似独立同分布（i.i.d.），用这样高度相关的数据训练，梯度方向会被最近几步的经历主导，网络会"遗忘"之前学过的东西。

经验回放（Experience Replay）的解决方案朴素但有效：把所有经历过的转移 $(s, a, r, s', d)$ 存进一个缓冲区，每次训练时随机采样一小批。随机采样打破了时间相关性——一个 batch 里可能同时包含训练初期的失败经验和后期的成功经验，梯度方向更加多样。

每一步交互产生一条五元组：

| 分量 | 含义       | CartPole 例子                                            |
| ---- | ---------- | -------------------------------------------------------- |
| $s$  | 当前状态   | `[0.03, 0.12, -0.05, -0.32]`（位置、速度、角度、角速度） |
| $a$  | 执行的动作 | `0`（左推）                                              |
| $r$  | 获得的奖励 | `1.0`（杆子没倒，每步 +1）                               |
| $s'$ | 下一状态   | `[0.03, -0.05, -0.06, 0.18]`（动作后的新观测）           |
| $d$  | 是否终止   | `False`（杆子还在立着）                                  |

```python
import random
from collections import deque

class ReplayBuffer:
    """经验回放池：存储和采样 (s, a, r, s', done) 转移"""

    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)  # 超出容量自动淘汰旧数据

    def push(self, state, action, reward, next_state, done):
        """存入一条经验"""
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        """随机采样一批经验"""
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (torch.FloatTensor(states),
                torch.LongTensor(actions),
                torch.FloatTensor(rewards),
                torch.FloatTensor(next_states),
                torch.FloatTensor(dones))

    def __len__(self):
        return len(self.buffer)
```

经验回放有三个好处：

1. **打破时间相关性**：随机采样保证每批训练数据来自不同时间段，梯度方向多样，不会被困在最近的经验里。
2. **提高数据利用效率**：每条经验可以被多次采样用于训练，而不是用一次就扔掉。在神经网络中，一条经验可以影响所有状态的 Q 值估计，重复利用很有价值。
3. **平滑训练过程**：旧经验和新经验混合在一起，网络不会过度拟合最近的经验。

经验回放池的大小是一个需要调整的超参数。太小的话，池子里经验不够多样，训练效果差。太大的话，很早之前的过时经验（基于当时还不准确的 Q 网络产生的）仍然会被采样，可能拖慢收敛。实践中常用的容量是 $10^4$ 到 $10^6$。
<!--SR:!2026-12-11,3,250-->

---

#flashcards
## 目标网络
?
为了防止出现自举的问题，DQN 分别维护两个网络：一个 Q-Network $\theta$ 用于选择动作和日常更新，另一个目标网络 $\theta^-$ 专门用来计算 TD Target。
目标网络的参数不参与梯度下降，而是每隔固定的步数从 Q-Network 复制过来：

```python
# 每隔 target_update 步，把 Q 网络的参数复制到目标网络
if step % target_update == 0:
    target_net.load_state_dict(q_net.state_dict())
```

计算 TD Target 时使用目标网络：

```python
# 用目标网络计算 TD Target（稳定的靶子）
with torch.no_grad():
    td_target = reward + gamma * target_net(next_state).max() * (1 - done)
```

这样一来，在两次参数复制之间，TD Target 是固定的——靶子不会乱动了。Q-Network 可以安心地向一个稳定的目标学习，而不是追一个不断移动的靶子。每隔固定步数更新一次目标网络，相当于让靶子每隔一段时间挪到一个新的位置，给 Q-Network 一个更准确的追逐目标。

目标网络的更新频率是另一个超参数。更新太频繁（比如每步都更新），目标网络和 Q-Network 几乎一样，起不到稳定作用。更新太稀疏（比如每 10000 步才更新），目标网络给出的 TD Target 太过时，Q-Network 学到的可能是过时的信息。实践中常用的更新频率是每 100 到 1000 步。
<!--SR:!2026-12-11,3,250-->

---

## 从零实现 DQN

前面从概念和公式角度拆解了 Q 网络、经验回放和目标网络。现在换一个视角：假设你要从零写一个 DQN，思路是什么？

思路并不复杂——先搭网络，再准备数据，然后定义更新逻辑，最后组装成训练循环。以 CartPole 为例（`state_dim=4, action_dim=2`），我们一步步搭建。每一步都会讲清楚参数为什么这么设、换成别的值会怎样。

### 定义 Q 网络

第一件事：写一个网络，输入状态，输出每个动作的 Q 值。CartPole 的观测是 4 维向量（小车位置、速度、杆子角度、角速度），动作是 2 个离散选择（左推、右推）。所以网络需要把 4 维输入映射成 2 维输出。

```python
import torch
import torch.nn as nn

class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),   # 输入层 → 隐藏层
            nn.ReLU(),                          # 激活函数
            nn.Linear(hidden_dim, hidden_dim),  # 隐藏层 → 隐藏层
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),  # 隐藏层 → 输出层
        )

    def forward(self, x):
        return self.net(x)  # 输出形状: (batch_size, action_dim)
```

逐个解释实现选择：

- **两层隐藏层**：一层表达能力有限，三层以上对 4 维输入容易过拟合。两层是低维任务的常用起点。
- **`hidden_dim=128`**：总参数约 $4 \times 128 + 128 \times 128 + 128 \times 2 \approx 17000$ 个。64 偏小、256 偏大，128 在精度和效率间取得平衡，迁移到 LunarLander 也够用。Atari 像素输入则需要 CNN 替代 MLP。
- **ReLU 激活**：计算快（只判断正负）、正区间梯度恒为 1 不消失、输出无上界不限制 Q 值范围。Sigmoid/Tanh 有梯度消失和输出范围受限的问题。
- **输出层不加激活**：Q 值可以是任意实数。ReLU 会截断负值，Sigmoid/Tanh 会限制输出范围。
- **一次输出所有动作的 Q 值**：选动作只需一次前向传播加 `argmax`，不用为每个动作各跑一遍。局限是只能处理离散动作，连续动作需要 Actor-Critic（第 7 章）。

> [!note]- 为什么是这些选择？
> **为什么是两层隐藏层？** 一层隐藏层的网络理论上也能工作，但表达能力有限——它只能学习输入的线性组合再做一个非线性变换。两层隐藏层让网络可以学习更复杂的状态-动作映射，比如"杆子往右倾且速度在增大时，右推的价值急剧上升"这种非线性关系。三层或更多层当然也行，但 CartPole 状态只有 4 维，网络太深反而容易过拟合、训练变慢。
>
> **为什么 `hidden_dim=128`？** 64 也能跑，但容量偏小，Q 值近似可能不够精确；256 甚至 512 对 CartPole 来说参数太多（超过 10 万个），训练更慢且容易过拟合。128 是一个经验性的平衡点——网络总参数约 17000 个，对 CPU 训练来说很轻量。迁移到 LunarLander（`state_dim=8, action_dim=4`）时同样够用。如果换成 Atari 像素输入，就需要用 CNN 替代 MLP。
>
> **为什么用 ReLU 而不是 Sigmoid 或 Tanh？** 三个原因。第一，ReLU 计算快——只需要判断是否大于 0，Sigmoid 和 Tanh 要算指数。第二，ReLU 在正区间梯度恒为 1，缓解了多层网络中的梯度消失问题——Sigmoid 的梯度最大也只有 0.25，堆叠两层后信号就衰减到 0.0625。第三，Q 值可能很大（CartPole 的累计回报可以超过 200），Sigmoid 把输出压到 $(0, 1)$、Tanh 压到 $(-1, 1)$，会严重限制 Q 值的表达范围。
>
> **为什么输出层不加激活函数？** Q 值是动作的期望累计回报，理论上可以是任意实数。如果加 ReLU，负 Q 值（"这个动作很烂"）会被截断为 0，网络无法表达"某动作应该主动回避"。如果加 Sigmoid 或 Tanh，Q 值范围被限制在 $(0,1)$ 或 $(-1,1)$，而 CartPole 的实际回报远超这个范围。
>
> **为什么一次输出所有动作的 Q 值？** 这比"输入状态和动作，输出单个 Q 值"高效得多——选择动作时只需要一次前向传播再取 `argmax`，而不是为每个动作各跑一遍网络。缺点是只能处理离散动作，不能直接迁移到连续动作空间（那需要 Actor-Critic 方法，我们在第 7 章会讲到）。

### 定义经验回放

第二件事：准备一个容器存历史经验，训练时随机采样打破相关性。智能体每走一步就产生一条转移 $(s, a, r, s', d)$，回放池就是把这些转移攒起来。

```python
import random
from collections import deque

class ReplayBuffer:
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            torch.FloatTensor(states),      # (B, state_dim)
            torch.LongTensor(actions),       # (B,)
            torch.FloatTensor(rewards),      # (B,)
            torch.FloatTensor(next_states),  # (B, state_dim)
            torch.FloatTensor(dones),        # (B,)
        )

    def __len__(self):
        return len(self.buffer)
```

逐个解释实现选择：

- **`capacity=10000`**：CartPole 500 局训练产生数千到数万条转移，10000 条大约保留最近几十到一百局。太小经验不够多样，太大保留过时经验拖慢收敛。LunarLander 常用 $10^4$ 到 $10^5$，Atari 用 $10^5$ 到 $10^6$。
- **`deque(maxlen=capacity)`**：满了自动淘汰最旧元素，比 `list` 头部删除 $O(1)$，比 numpy 数组更灵活。
- **`FloatTensor` 和 `LongTensor`**：状态、奖励等用 `FloatTensor` 参与数学运算；动作用 `LongTensor` 因为 `gather` 要求整数索引。`dones` 用 `FloatTensor` 是因为后面要做 `(1 - dones)` 乘法。

> [!note]- 为什么 capacity 是 10000？
> CartPole 每局通常 10\~200 步，500 局训练下来会产生数千到数万条转移。10000 条大约能保留最近几十到一百局的经验，足够提供多样化的训练样本。太小（比如 1000）池子里经验不够多样，训练容易被最近几局主导；太大（比如 $10^6$）会保留很早期的经验，那时 Q 网络还很差，产生的"标准答案"质量低，采到这些旧经验反而拖慢收敛。

### 定义损失函数与参数更新

第三件事：核心更新逻辑。这是整个 DQN 最关键的部分——把 Q 网络、目标网络和经验回放组合在一起，完成一次完整的梯度更新。我们先定义 `DQNAgent` 类的初始化，再写 `update` 方法。

为什么需要两个网络？Q 网络负责输出 Q 值和选择动作，同时不断被梯度下降更新。目标网络是 Q 网络的冻结副本，专门用来计算 TD Target。如果只用一个网络，网络一边改预测、一边又用刚改过的自己制造"标准答案"，就像学生一边考试一边改标准答案——永远追不上。两个网络分工明确：Q 网络是"学生"，目标网络是"阅卷老师"。老师每隔一段时间才更新一次答案（通过硬拷贝），在两次更新之间，学生有一个稳定的靶子可以追赶。

```python
import torch.optim as optim
from torch.nn.utils import clip_grad_norm_

class DQNAgent:
    def __init__(self, state_dim, action_dim, lr=1e-3, gamma=0.99):
        self.action_dim = action_dim
        self.gamma = gamma

        # Q 网络（学生）和目标网络（阅卷老师）
        self.q_net = QNetwork(state_dim, action_dim)
        self.target_net = QNetwork(state_dim, action_dim)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
        self.buffer = ReplayBuffer(capacity=10000)
```

逐个解释初始化参数：

- **`lr=1e-3`**：Adam 的默认学习率，也是 DQN 常用起点。太大 Q 值震荡不收敛，太小 500 局看不到改善。不稳定时先降到 $5 \times 10^{-4}$。
- **`gamma=0.99`**：折扣因子。0.99 让 100 步后的奖励衰减到 $0.99^{100} \approx 0.366$，兼顾眼前和未来。0.9 太短视，0.999 方差太大。
- **`target_net` 同步初始化**：两个网络参数相同，保证早期 TD Target 和 Q 值在同一量级。
- **`target_net.eval()`**：评估模式关闭 Dropout 和 BatchNorm 的随机行为。当前 MLP 没有这些层，但这是好习惯。
- **优化器只含 `q_net` 参数**：目标网络不参与梯度更新，只通过 `update_target()` 硬拷贝。

> [!note]- 为什么 target_net 要同步初始化？
> 如果目标网络用随机初始化的参数，而 Q 网络用另一组随机参数，两个网络的 Q 值输出可能在完全不同的量级——比如 Q 网络输出 -5.0，目标网络输出 200.0。这会导致 TD Target 极大或极小，MSE loss 爆炸，梯度把参数推到很远的地方。`load_state_dict(q_net.state_dict())` 保证两个网络从同一个起点出发，至少训练早期的 TD Target 和 Q 值在同一个量级。

现在写核心的 `update` 方法：

```python
    def update(self, batch_size):
        """核心更新：一个 batch 的前向传播 + 反向传播"""
        if len(self.buffer) < batch_size:
            return 0.0

        # 从回放池采样一个 batch
        states, actions, rewards, next_states, dones = self.buffer.sample(batch_size)

        # Q 网络前向传播
        q_values = self.q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # 目标网络前向传播
        with torch.no_grad():
            next_q_max = self.target_net(next_states).max(dim=1)[0]
            targets = rewards + self.gamma * next_q_max * (1 - dones)

        # 计算 MSE Loss
        loss = nn.MSELoss()(q_values, targets)

        # 反向传播与参数更新
        self.optimizer.zero_grad()
        loss.backward()
        clip_grad_norm_(self.q_net.parameters(), max_norm=10)
        self.optimizer.step()

        return loss.item()
```

`update()` 是整个 DQN 的计算核心。逐步拆解：

- **缓冲区检查**：`len(self.buffer) < batch_size` 时直接跳过。训练初期池子不够 64 条，`random.sample` 会报错。
- **`gather`**：从 `(B, action_dim)` 的输出中，按实际动作编号挑出对应的 Q 值。
- **`torch.no_grad()`**：目标网络冻结，不建计算图。梯度只经过 `q_values`，`targets` 是常数。
- **`.max(dim=1)[0]`**：取每行最大值，即 $\max_{a'} Q(s', a'; \theta^-)$。`[0]` 取值，`[1]` 取下标。
- **TD Target**：`rewards + gamma * next_q_max * (1 - dones)`。终止时 `dones=1`，未来价值清零。
- **MSE Loss**：$\frac{1}{B}\sum (y_i - Q_i)^2$。对大误差惩罚比 L1 更强（误差 2 时 MSE 罚 4 而 L1 罚 2）。
- **`zero_grad` → `backward` → `clip` → `step`**：PyTorch 固定的四步更新模式。

> [!note]- gather 操作的直觉
> `self.q_net(states)` 输出形状 `(B, 2)`，每行是两个动作的 Q 值。但损失函数只需要实际执行的那个动作的 Q 值。`gather(1, actions.unsqueeze(1))` 按 `actions` 指定的列号，从每行挑一个数出来：
>
> ```
> q_net 输出：                 actions:    gather 结果：
> [[ 0.3,  0.8],              [1,          [0.8,    ← 第 0 行取第 1 列
>  [ 1.2, -0.5],               0,           1.2,    ← 第 1 行取第 0 列
>  [-0.1,  0.6],               1,           0.6,    ← 第 2 行取第 1 列
>  ...]                         ...]         ...]
> ```
>
> `actions.unsqueeze(1)` 把形状从 `(B,)` 变成 `(B, 1)`——`gather` 需要索引和输入张量的维度匹配。`.squeeze(1)` 把结果从 `(B, 1)` 压回 `(B,)`。

> [!note]- 为什么梯度裁剪 max_norm=10？
> 强化学习的 loss 曲面比监督学习更崎岖——同一个 batch 里可能有 TD Error 为 0.1 的样本和 TD Error 为 50 的样本混在一起，后者产生的梯度可能把参数推到很远的地方。`max_norm=10` 是一个经验值，OpenAI 的很多实验也用 10 或 0.5。太大（100）等于没裁剪，太小（1）会限制学习速度。如果训练时 loss 突然暴涨然后不下降，可以尝试缩小这个值。

> [!note]- 为什么用 Adam 而不是 SGD？
> Adam 不仅用当前梯度，还维护一阶动量（梯度的指数移动平均）和二阶动量（梯度平方的指数移动平均），自动为每个参数调整有效学习率。DQN 的梯度方差很大——同一个 batch 里可能有大有小，Adam 的自适应性有助于稳定训练。原始 SGD 对学习率更敏感，需要更仔细的调参。

### 动作选择与目标网络同步

第四件事：补上动作选择和目标网络更新。

```python
    def select_action(self, state, epsilon):
        """ε-greedy 动作选择"""
        if random.random() < epsilon:
            return random.randint(0, self.action_dim - 1)
        with torch.no_grad():
            q_values = self.q_net(torch.FloatTensor(state).unsqueeze(0))
        return q_values.argmax(dim=1).item()

    def update_target(self):
        """硬更新：将 Q 网络参数复制到目标网络"""
        self.target_net.load_state_dict(self.q_net.state_dict())
```

逐个解释实现选择：

- **ε-greedy**：训练早期 Q 网络预测几乎随机，只选 `argmax` 会永远重复偶然高分的动作。ε-greedy 以概率 $\varepsilon$ 强制探索，后期衰减到很小时转为利用。
- **`unsqueeze(0)`**：`state` 形状 `(4,)`，网络期望 `(B, 4)`。`unsqueeze(0)` 插入 batch 维度变成 `(1, 4)`。
- **`argmax(dim=1).item()`**：`(1, 2)` → `argmax` → `(1,)` → `.item()` → Python int。`env.step()` 需要普通整数，不能传张量。
- **硬更新**：直接 $\theta^- \leftarrow \theta$，是 DQN 原始论文做法。软更新 $\theta^- \leftarrow \tau \theta + (1-\tau) \theta^-$ 更平滑，是 DDPG 等后续算法的改进。

> [!note]- 为什么用 ε-greedy 而不是其他探索策略？
> 训练早期 Q 网络的预测几乎随机，如果只选 `argmax`，智能体会一直重复最初偶然高分的那一两个动作，永远发现不了更好的策略。ε-greedy 以概率 $\varepsilon$ 强制随机探索，保证智能体有机会访问所有状态-动作对。训练后期 $\varepsilon$ 衰减到很小，智能体主要利用已学到的知识。更高级的探索策略（如 Noisy Networks、内在好奇心）会在后续章节讨论。

### 训练循环

最后一件事：把所有部件组装进训练循环。

```python
import gymnasium as gym

num_episodes = 500
batch_size = 64
epsilon_start, epsilon_end, epsilon_decay = 1.0, 0.01, 0.995
target_update_freq = 10

env = gym.make("CartPole-v1")
agent = DQNAgent(state_dim=4, action_dim=2)
epsilon = epsilon_start

for episode in range(num_episodes):
    state, _ = env.reset()
    while True:
        action = agent.select_action(state, epsilon)
        next_state, reward, done, truncated, _ = env.step(action)
        agent.buffer.push(state, action, reward, next_state, float(done))
        agent.update(batch_size)
        state = next_state
        if done or truncated:
            break

    epsilon = max(epsilon_end, epsilon * epsilon_decay)
    if (episode + 1) % target_update_freq == 0:
        agent.update_target()
```

逐个解释超参数选择：

- **`num_episodes=500`**：CartPole-v1 "解决"标准是连续 100 局平均 $\geq 475$，DQN 通常 200\~400 局达标。500 局足够。还没收敛通常不是轮数问题，而是其他超参数有误。
- **`batch_size=64`**：32 梯度方差大不稳定，256 被普通经验淹没关键样本。64 或 128 是 DQN 原始论文的常用范围。
- **`epsilon_start=1.0`**：初始完全随机，Q 网络刚初始化输出没意义，100% 探索确保均匀覆盖状态空间。
- **`epsilon_end=0.01`**：保留 1% 随机性作为安全网。完全消除探索后，Q 网络判断错误时永远无法纠正。
- **`epsilon_decay=0.995`**：100 局后 $\approx 0.61$，200 局后 $\approx 0.37$，400 局后 $\approx 0.14$。前半段充分探索，后半段逐步转向利用。0.95 太快，0.999 太慢。
- **`target_update_freq=10`**：每 10 局同步目标网络。太频繁等于没有目标网络，太稀疏目标过旧。LunarLander 通常按步数算，每 1000 步更新。
- **`float(done)`**：Gymnasium 返回布尔值，转浮点数后才能参与 `(1 - dones)` 乘法运算。
- **每步都 `update`**：边收集边训练，最大化数据利用。池子不够 batch 时 `update` 内部跳过。

> [!note]- epsilon 衰减速度对比
> 每局结束后 $\varepsilon \leftarrow \varepsilon \times \text{epsilon\_decay}$。不同衰减系数的效果：
>
> | 衰减系数  | 100 局后  | 200 局后  | 400 局后  | 效果                           |
> | --------- | --------- | --------- | --------- | ------------------------------ |
> | 0.95      | 0.006     | —         | —         | 太快，还没探索就固化策略       |
> | 0.99      | 0.366     | 0.134     | 0.018     | 稍快，某些任务可用             |
> | **0.995** | **0.606** | **0.368** | **0.135** | **平衡，前半段探索后半段利用** |
> | 0.999     | 0.905     | 0.819     | 0.670     | 太慢，500 局后还很随机         |
>

> [!note]- 为什么每步都调用 update？
> 这个训练循环里，每执行一步动作就立即从回放池采样训练一次。这是 DQN 原始论文的做法——边收集数据边训练，最大化数据利用效率。有些实现会改成每局结束后才训练，但那样数据利用效率更低，收敛也慢。回放池不够一个 batch 时，`update` 内部会直接跳过，所以不用担心训练初期数据不够的问题。

到这里，一个完整的 DQN 就从零搭好了。整个实现的核心就是 `update()` 方法——前向传播算 Q 值和 TD Target，MSE 算 loss，反向传播更新参数。其余的代码（网络定义、回放池、动作选择、训练循环）都是为这段逻辑服务的。

## 学习与推理 与 同一个网络的两种用法

训练阶段和推理阶段用的是同一个 Q 网络，但运行方式完全不同：

|          | 训练（学习）                            | 推理（使用）                                 |
| -------- | --------------------------------------- | -------------------------------------------- |
| 动作选择 | ε-greedy：以 $\varepsilon$ 概率随机探索 | 纯贪心：$a = \arg\max_{a'} Q(s, a'; \theta)$ |
| 经验收集 | 每步存入回放池                          | 不需要                                       |
| 参数更新 | 从回放池采样，计算 loss，反向传播       | 不更新参数                                   |
| 目标网络 | 参与计算 TD Target，定期复制            | 不使用                                       |
| 网络模式 | `q_net.train()`                         | `q_net.eval()`                               |

训练时需要探索是因为智能体要发现更好的策略——如果一开始就只选当前认为最好的动作，可能永远走不到更有价值的区域。推理时关闭探索是因为我们要评估网络**真正学到了什么**，而不是看它随机乱走的运气。

代码上的区别就一行：

```python
# 可能随机探索
action = agent.select_action(state, epsilon=0.1)

# 完全贪心
action = agent.select_action(state, epsilon=0.0)
```

`epsilon=0.0` 时，`random.random() < 0.0` 永远为假，始终走 `argmax` 分支。这就是为什么评估时要关闭探索——否则评估结果里混入了随机动作，无法判断网络本身学得好不好。

## 深度 Q 网络完整算法

三个组件在训练循环中的协作关系如下：

```mermaid
flowchart TD
    subgraph DQN Training Loop
        A["智能体与环境交互"] --> B["经验 (s,a,r,s') 存入回放池"]
        B --> C["从回放池随机采样一批"]
        C --> D["Q-Network 计算 Q(s,a; θ)"]
        C --> E["Target-Net 计算 r + γ(1-d) max Q(s',a'; θ⁻)"]
        D --> F["计算 Loss = MSE(TD Target - Q)"]
        E --> F
        F --> G["梯度下降更新 Q-Network 参数 θ"]
        G --> H{"每隔 C 步？"}
        H -->|"是"| I["θ⁻ ← θ（复制参数到目标网络）"]
        H -->|"否"| A
        I --> A
    end

    style D fill:#fff3e0,stroke:#f57c00,color:#000
    style E fill:#e8f5e9,stroke:#388e3c,color:#000
    style F fill:#fce4ec,stroke:#c62828,color:#000
    style I fill:#e3f2fd,stroke:#1976d2,color:#000
```

把三个组件拼在一起，深度 Q 网络的完整训练流程如下：

$$
\begin{aligned}
& \textbf{Algorithm: Deep Q-Network (DQN)} \\[6pt]
& \textbf{1:}\ \text{初始化 Q 网络参数 } \theta\text{，目标网络 } \theta^- \leftarrow \theta\text{，回放池 } \mathcal{D} \\
& \textbf{2:}\ \textbf{for}\ \mathrm{episode} = 1, 2, \ldots\ \textbf{do} \\
& \textbf{3:}\ \quad \text{获取初始状态 } s \\
& \textbf{4:}\ \quad \textbf{for}\ t = 1, 2, \ldots\ \textbf{do} \\
& \textbf{5:}\ \qquad a \leftarrow \varepsilon\text{-greedy}(Q(s, \cdot\,; \theta)) \\
& \textbf{6:}\ \qquad \text{执行 } a\text{，观察 } r, s', d \\
& \textbf{7:}\ \qquad \mathcal{D}.\mathrm{push}(s, a, r, s', d) \\
& \textbf{8:}\ \qquad \text{从 } \mathcal{D}\text{ 采样 batch } \{(s_i, a_i, r_i, s'_i, d_i)\}_{i=1}^{B} \\
& \textbf{9:}\ \qquad y_i \leftarrow r_i + \gamma (1 - d_i) \max_{a'} Q(s'_i, a'; \theta^-) \\
& \textbf{10:}\ \qquad \mathcal{L}(\theta) \leftarrow \frac{1}{B} \sum_{i=1}^{B} \bigl(y_i - Q(s_i, a_i; \theta)\bigr)^2 \\
& \textbf{11:}\ \qquad \theta \leftarrow \theta - \alpha \nabla_\theta \mathcal{L} \\
& \textbf{12:}\ \qquad \text{每隔 } C\text{ 步：} \theta^- \leftarrow \theta \\
& \textbf{13:}\ \qquad s \leftarrow s' \\
& \textbf{14:}\ \quad \textbf{end for} \\
& \textbf{15:}\ \textbf{end for}
\end{aligned}
$$

其中 $\varepsilon\text{-greedy}$ 表示以 $\varepsilon$ 概率随机探索，$1-\varepsilon$ 概率选 $a = \arg\max_{a'} Q(s, a'; \theta)$。

对比第 3 章的 Q-Learning 表格方法，深度 Q 网络只做了三处改变：用神经网络代替表格（泛化能力）、加经验回放（打破相关性）、加目标网络（稳定目标）。核心的 TD Error 逻辑——"预测与现实的落差"——完全没变。

<details>
<summary>思考题：经验回放池满了之后，旧经验被淘汰。如果一条"关键经验"（比如第一次到达终点）被淘汰了怎么办？</summary>

在标准的经验回放中，旧经验按照先进先出（FIFO）的方式被淘汰。确实有可能一条关键经验被淘汰，但由于训练初期回放池还没满，关键经验通常会被多次采样到。另外，DQN 的一个改进版本——Prioritized Experience Replay（优先经验回放）——会给 TD Error 大的经验更高的采样概率，这样"令人惊讶"的经验不容易被忽略。我们将在[5.4 DQN 改进方法](./dqn-family)中讨论这个改进。

</details>

现在我们已经拆解了深度 Q 网络的三个组件，接下来让我们在 LunarLander 上把它们放进一次完整训练中观察——[动手：LunarLander 实战](./lunar-lander)。

## 小结

- **Q 网络**用神经网络近似 $Q(s,a)$，一次前向传播输出所有动作的 Q 值，用 `gather` 选出实际执行动作的评分。
- **损失函数**由四块积木拼成：TD Target（标准答案）、TD Error（预测差距）、平方（惩罚大错）、取期望（batch 平均）。
- **经验回放**把连续交互得到的转移存入缓冲区，随机采样打破时间相关性，提高数据利用效率。
- **目标网络**通过延迟参数复制和 `torch.no_grad()` 提供稳定的 TD Target，避免"自己追自己"。
- **训练与推理**使用同一个 Q 网络：训练时 ε-greedy 探索 + 参数更新，推理时纯贪心 + 冻结参数。
- 一次参数更新的数据流：采样 batch → Q 网络前向 → 目标网络前向 → TD Target → MSE Loss → 反向传播 → 参数更新。



