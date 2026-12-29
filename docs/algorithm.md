# 离散匹配条件与时间推进格式

[首页](../README.zh-CN.md) · [接口与网格约定](integration.md) · [算例复现](reproduction.md)

## 单格出射导纳

取 $x$ 为法向，$h=c=\epsilon_0=\mu_0=1$。对切向波数为 $(k_y,k_z)$、时间因子为 $z^n$ 的真空模态，消去磁场后，切向电场满足

$$
E_{j+1}-(2+P)E_j+E_{j-1}=0,\qquad
P=4\sin^2(k_y/2)+4\sin^2(k_z/2)+\frac{z+z^{-1}-2}{\Delta t^2}.
$$

记 $R$ 为 $R+R^{-1}=2+P$ 的出射根。将节点方程中的 $P$ 项均分给相邻两格，单格对端点 $a,b$ 的贡献分别为

$$
Q_a=E_a-E_b+\tfrac P2 E_a,\qquad Q_b=E_b-E_a+\tfrac P2 E_b.
$$

对出射模 $E_b=RE_a$，有 $Q_a=Y_\infty E_a$ 和 $Q_b=-Y_\infty E_b$，其中 $Y_\infty=(R^{-1}-R)/2$ 为真空出射导纳。相邻格具有相同出射导纳时，两格在公共节点处的贡献相消。

定义 $E_\pm=(E_a\pm E_b)/2$、$Q_\pm=(Q_a\pm Q_b)/2$。共模和差模响应 $Q_\pm=G_\pm E_\pm$ 的系数分别为 $G_+=P/2$ 和 $G_-=2+P/2$，满足

$$
G_+G_-=Y_\infty^2,\qquad
V=\frac{1-R}{1+R},\qquad V^2=\frac{G_+}{G_-}=\frac{P}{4+P}.
$$

第 $j$ 格取 $G_{+,j}=S_jG_+$、$G_{-,j}=G_-/S_j$。两系数的乘积保持不变，沿原出射支延拓得到 $Y_j=Y_\infty$。相应的端点场比为

$$
\frac{E_-}{E_+}=S_jV,\qquad F_j=\frac{E_b}{E_a}=\frac{1-S_jV}{1+S_jV}.
$$

当 $\operatorname{Re}(S_jV)>0$ 时，$|F_j|<1$。逐格匹配允许伸缩量沿法向变化。有限厚度吸收层的外端仍存在反射，其影响随入射模态及层厚而变。

## 伸缩参数

单侧层厚为 $L$。采用双线性时间变量 $s(z)$ 和单极点伸缩函数

$$
s(z)=\frac{2}{\Delta t}\frac{1-z^{-1}}{1+z^{-1}},
\qquad S_j(z)=1+\frac{\sigma_j}{s(z)+\alpha_j}.
$$

[`profile`](../yee_boundary/layer.py) 按零频极限 $\ell_j=S_j(1)$ 设置各格参数。令 $V_0(K)=K/\sqrt{4+K^2}$，在 $V_0(\sqrt8)$ 与 $V_0(0.01)$ 之间按降序等比取 $L$ 个值 $v_1,\ldots,v_L$。第一格为真空，$\ell_1=1$、$\sigma_1=0$。其余各格取

$$
\ell_j=(v_{j-1}v_j)^{-1/2},\qquad
\sigma_j=2\sqrt3,\qquad
\alpha_j=\frac{\sigma_j}{\ell_j-1},\qquad 2\le j\le L.
$$

默认 $L=12$，对应 $\sum_j\ell_j\simeq426.29394$。

## 记忆变量

对传递函数 $\kappa+\eta/(s+\gamma)$，记 $b=(2-\gamma\Delta t)/(2+\gamma\Delta t)$、$c=\eta\Delta t/(2+\gamma\Delta t)$。输入 $r^n$、输出 $\widetilde r^n$ 与记忆变量 $h^n$ 满足

$$
\widetilde r^n=(\kappa+c)r^n+h^n,\qquad
h^{n+1}=b h^n+(1+b)c r^n.
$$

记 $\bar E$ 为实际存储的电场变量，在物理区内等于总电场。$\delta_d^+$ 和 $\delta_d^-$ 分别为沿坐标轴 $d$ 的前向差分和后向差分。沿外法向编号的相邻节点间，平均算子和差分算子分别为 $(Aq)_j=(q_{j-1}+q_j)/2$ 和 $(Dq)_j=q_j-q_{j-1}$。每个有损格的每个极化对应三组递推系数。

| 记忆变量 | 输入 | $\kappa$ | $\gamma$ | $\eta$ |
| --- | --- | --- | --- | --- |
| $h_E$ | $\delta_d^+\bar E_k^n$ | $1$ | $\alpha+\sigma$ | $-\sigma$ |
| $h_+$ | $A\widetilde q$ | $1$ | $\alpha$ | $\sigma$ |
| $h_-$ | $D\widetilde q$ | $1/4$ | $\alpha+\sigma$ | $-\sigma/4$ |

## 场更新

磁场更新采用修正后的电场前向差分。`NormalChain.faraday` 将 $S_j^{-1}$ 直接作用于 $\delta_d^+\bar E_k^n$。各方向修正后的差分组成负旋度，用于将 $B^{n-1/2}$ 推进至 $B^{n+1/2}$。

电场更新采用新磁场的后向差分 $q=\delta_d^-B_k^{n+1/2}$。`NormalChain.ampere` 求解

$$
\left[A^\mathsf{T}(I+C_+)A+D^\mathsf{T}(I/4+C_-)D\right]\widetilde q
=q-A^\mathsf{T}h_+^n-D^\mathsf{T}h_-^n,
$$

其中 $C_+$、$C_-$ 为相应支路各格系数 $c$ 构成的对角阵。第一格的真空系数使界面节点与层内节点间的非对角元为零，外端取 $\widetilde q_L=0$。未知量为 $L-1$ 个内部节点上的修正差分。系数矩阵为对称三对角阵，初始化时作一次 $LDL^\mathsf{T}$ 分解。相同参数的法向线共用分解结果，每步每条线的计算量为 $O(L)$。

求解后，以 $A\widetilde q$ 和 $D\widetilde q$ 更新 $h_+$ 和 $h_-$。修正后的磁场差分组成电场更新所需的旋度，物理区另计电流项 $-\Delta tJ^{n+1/2}$。六面外端采用齐次理想导体边界条件 $\bar E_t^{n+1}=0$。

[单线算例](../examples/one_line.py)显式组装四格系统。[三维实现](../yee_boundary/layer.py)沿各法向批量求解，物理区保留原始 Yee 差分。

## 带电初态

[静电场初始化](../yee_boundary/initial.py)采用无限晶格七点泊松算子的格林函数与零填充卷积，求解 $-\Delta_h\phi_G=\rho^0$。记 $E_G=-\nabla_h^+\phi_G$。在每轴 $-1,\ldots,N_d$ 的节点上取 $\psi=\phi_G$，其余节点取零。物理区和相邻真空格取 $\ell_d=1$，有损格取相应方向的零频伸缩量。令 $g_E=(1+b_E)c_E$，则平衡场及其记忆为

$$
E_{\ast,k}=-\ell_k^{-1}\delta_k^+\psi,\qquad
h_{E,\ast}=\frac{g_E}{1-b_E}\delta_d^+ E_{\ast,k},\qquad
B_\ast=h_{+,\ast}=h_{-,\ast}=0 .
$$

在物理区及高斯定律所需的低侧法向样本上，$E_\ast=E_G$。代入递推式后，$h_{E,\ast}$ 保持不变，差分增益为 $1+c_E+g_E/(1-b_E)=1/\ell_d$。各方向的伸缩量只依赖本方向坐标，故伸缩差分相互对易，$E_\ast$ 的伸缩旋度为零。在零电流下，上述静电状态为离散推进的不动点。

[匀速前史装载](../yee_boundary/history.py)对应沿 $+x$ 方向以 $0.30c$ 运动的单粒子，$\Delta t=0.5$，每 20 步平移 3 格。[谱积分](../yee_boundary/_spectrum.py)采用一个平移周期内守恒电流的 20 个时间谐波，沿 $z$ 方向由出射根解析消元，沿 $x,y$ 方向分段求积。记 $\mathcal T$ 为逐轴交错延拓算子，$\mathcal T_0$ 为其零频形式，则初始场为

$$
\bar E^0_{\rm load}=E_\ast+(\mathcal T E_{\rm hist})^0-\mathcal T_0 E_G,
\qquad B^{-1/2}_{\rm load}=(\mathcal T B_{\rm hist})^{-1/2}.
$$

对谐波输入 $r^n=\widehat r z^n$，记忆增量为 $(1+b)c\widehat r/(z-b)$。电场差分支路将前史项与零频扣除项的记忆增量叠加在 $h_{E,\ast}$ 上。电场更新所需的初始记忆取自 $B^{1/2}$ 对应的差分。装载末段恢复物理区初场和低侧法向电场，并按节点所在的高侧面数分配磁散度修正。此后不再存储或逐步扣除 $E_G$。直线运动假设仅用于本例的前史计算。一般动态初态仍须给出与前史相容的层内场和记忆。

[粒子推进与沉积](../yee_boundary/particles.py)按粒子轨迹与网格面的交点分段，逐段积分 CIC 横向权重。电荷和电流沿三轴分别以 $(1/4,1/2,1/4)$ 平滑，场插值采用相同权重。Boris 推进使用时间居中的磁场，外加导引场仅参与粒子受力计算。
