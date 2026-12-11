> 本文保存自 [[工程数学/信号处理/数字滤波器]] 中移出的 MATLAB 相关内容。

# 数字滤波器的 MATLAB 实现

## filter 函数

在 MATLAB 程序中，可以利用 filter 函数计算直接型滤波器的输出。

调用格式：

 $$ y=\mathrm{filter}(b,a,x) $$ 

其中，输入变量  $a=[a0, a1, a2, \ldots, aN]$， $b=[b0, b1, b2, \ldots, bN]$，分别表示式（4-2）中系统函数的分母和分子系数向量；x 是系统的输入信号向量；y 是系统的输出信号向量。

## tf2sos 函数

若已知数字滤波器的直接型结构，要把直接型转换为级联型，就必须将系统函数 $H(z)$的分子、分母进行因式分解。随着系统阶数的增大，因式分解的难度增加，实际上当阶数大于3时，手工进行因式分解已经比较困难，必须借助MATLAB语言编程计算。信号处理工具箱中提供的tf2sos(transfer function to second-order-section)函数可以实现由系统函数转换为多个二阶网络的级联形式。

调用方式：

 $$ [\mathrm{SOS},\mathrm{G}]=\mathrm{tf2sos}(\mathrm{b},\mathrm{a}) $$ 

输入参数：b、a 是系统函数  $H(z)$ 的分子、分母多项式的系数向量。

输出参数：G 为整个系统的归一化增益，SOS 为

 $$ \mathrm{SOS}=\begin{bmatrix}\beta_{01}&\beta_{11}&\beta_{21}&1&\alpha_{11}&\alpha_{21}\\\beta_{02}&\beta_{12}&\beta_{22}&1&\alpha_{12}&\alpha_{22}\\\vdots&\vdots&\vdots&\vdots&\vdots&\vdots\\\beta_{0K}&\beta_{1K}&\beta_{2K}&1&\alpha_{1K}&\alpha_{2K}\end{bmatrix} $$ 

矩阵 SOS 中每一行代表一个二阶网络，每一行中前三项是分子系数，后三项为分母系数。对应的二阶网络为

 $$ H_{i}(z)=\frac{\beta_{0i}+\beta_{1i}z^{-1}+\beta_{2i}z^{-2}}{1+\alpha_{1i}z^{-1}+\alpha_{2i}z^{-2}}\quad i=1,2,\dots,K $$ 

最后得到的级联型形式：

 $$ H(z)=GH_{1}(z)H_{2}(z)\dots H_{k}(z) $$