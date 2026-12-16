
## $\lambda = 1$ 时 GAE 退化为蒙特卡洛的证明

简单证明（不严谨）：

取 $\lambda = 1$，假设只有三个状态，则：

$$
\begin{aligned}
\delta_t &= r_t+\gamma V(s_{t+1})-V(s_t)\\
\gamma\delta_{t+1} &= \gamma r_{t+1}+\gamma^2 V(s_{t+2})-\gamma V(s_{t+1})\\
\gamma^2\delta_{t+2} &= \gamma^2 r_{t+2}+\gamma^3 0-\gamma^2 V(s_{t+2})
\end{aligned}
$$

将三者相加，以计算 $A_t$，可得 $V(s)$ 中除了 $V(s_t)$ 都消去了：

$$
A_t = \delta_t+\gamma\delta_{t+1}+(\gamma)^2\delta_{t+2} = r_t+\gamma r_{t+1}+\gamma^2 r_{t+2} -V(s_t)=G_t-V(s_t)
$$

在状态数多的一般情况下，也能得到一样的结论。
