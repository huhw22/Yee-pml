# 吸收层接口与网格约定

[首页](../README.zh-CN.md) · [离散格式](algorithm.md) · [三维调用示例](../examples/your_solver.py)

[`layer.py`](../yee_boundary/layer.py) 提供三个可独立调用的接口。`shape=(nx, ny, nz)` 表示物理区网格数，`layers` 表示单侧层厚 $L$，`dt` 为归一化时间步长。默认值为 $L=12$、$\Delta t=0.5$。

| 接口 | 输入 | 功能 |
| --- | --- | --- |
| `MatchedYee(shape, layers=12, dt=0.5, backend="numpy")` | 物理区半步电流 | 管理完整场数组，执行一次 Yee 推进及边界更新 |
| `MatchedLayer(shape, layers=12, dt=0.5, backend="numpy")` | 扩展网格上的方向差分 | 更新三组记忆变量，施加齐次外端条件 |
| `NormalChain(layers=12, dt=0.5)` | 沿外法向排列的差分及记忆数组 | 对单条或多条法向线执行差分修正 |

`MatchedYee` 与 `MatchedLayer` 支持 `backend="numba"`，依赖和递推计时见[实现说明](performance.md)。`NormalChain` 直接提供 NumPy 形式的单线算子。

## 场数组与网格下标

电场分量 $E_i$ 沿第 $i$ 轴偏移半格，磁场分量 $B_i$ 沿其余两轴各偏移半格。设第 $d$ 轴的物理区网格数为 $N_d$，扩展后为 $M_d=N_d+2L$。完整场数组在各轴高侧附加一层网格面，用于存储外端边界值。

```python
import numpy as np
from yee_boundary import MatchedLayer

layer = MatchedLayer((20, 16, 16), layers=6, dt=0.5)
e = np.zeros(layer.field_shape)
b = np.zeros_like(e)
e_physical = e[layer.physical]
```

| 数组 | 形状 | 示例尺寸 |
| --- | --- | --- |
| 完整场 `e`、`b` | $(3,M_x+1,M_y+1,M_z+1)$ | `(3, 33, 29, 29)` |
| 单个方向差分 | $(M_x,M_y,M_z)$ | `(32, 28, 28)` |
| 物理区场及半步电流 | $(3,N_x,N_y,N_z)$ | `(3, 20, 16, 16)` |

物理区下标为 $0\le m_d<N_d$，对应的存储下标为 $m_d+L$。下表采用物理坐标，深度 $j$ 从界面向外递增。低侧与高侧的差分均沿全局坐标正方向计算，低侧仅逆序排列样本。

| 位置 | 低侧 | 高侧 | 深度范围 |
| --- | --- | --- | --- |
| 电场前向差分的左端 | $-j$ | $N_d+j-1$ | $j=2,\ldots,L$ |
| 磁场后向差分的节点 | $-j$ | $N_d+j$ | $j=1,\ldots,L-1$ |
| 外端切向电场 | $-L$ | $N_d+L$ | $j=L$ |

每个方向差分覆盖完整的扩展横截面。棱、角区域分别施加各相关方向的修正。计算物理区电场后向散度和磁场前向散度时，还需分别读取低侧法向电场和高侧法向磁场。

## 时间推进

`MatchedYee.step(current)` 将 $(E^n,B^{n-1/2})$ 推进至 $(E^{n+1},B^{n+1/2})$，`current=None` 对应零电流。`box.E` 和 `box.B` 为物理区视图，`box.E_full` 和 `box.B_full` 包含吸收层。保存指定时刻的场数据需复制相应数组。

对于外部求解器，[`advance(e, b, current, layer)`](../examples/your_solver.py) 给出了 `MatchedLayer` 的调用顺序。

| 更新阶段 | 调用及其作用 |
| --- | --- |
| $B^{n+1/2}$ | 对 $E^n$ 的六项前向差分分别调用 `correct_e_difference`，再以负旋度更新磁场 |
| $E^{n+1}$ | 对 $B^{n+1/2}$ 的六项后向差分分别调用 `correct_b_difference`，以正旋度更新电场，并在物理区减去 $\Delta t J^{n+1/2}$ |
| 外端边界 | 调用 `restore_pec(e)`，将六面外端切向电场置零 |

`component` 为被求差的场分量，`axis` 为差分方向，0、1、2 分别对应 $x,y,z$。例如，$B_z$ 更新中的 $\delta_x^+ E_y$ 对应 `layer.correct_e_difference(dx_ey, component=1, axis=0)`。差分修正函数原地修改输入并推进记忆变量，每一项每步调用一次。旋度符号和时间步长由外部求解器施加。

## 初始条件

| 初始状态 | 初始化方法 |
| --- | --- |
| 零场 | `MatchedLayer` 默认采用零记忆 |
| 已知离散库仑势 | `e = layer.load_static(phi)` 同时设置平衡记忆并返回完整电场，磁场取 `b = np.zeros_like(e)` |
| 已知静止电荷密度 | [`static_box(rho)`](../yee_boundary/initial.py) 由物理区节点电荷密度计算初始库仑场 |
| 已知直线运动前史 | [`straight_box(shape, position, charge)`](../yee_boundary/history.py) 装载沿 $+x$ 方向以 $0.30c$ 匀速运动的单粒子初态，要求 $\Delta t=0.5$ |

后两种方法返回 `MatchedYee` 实例。外部时间循环应同时使用 `box.E_full`、`box.B_full` 和 `box.layer`，以保留场与记忆变量的时间交错关系。
`load_static(phi)` 的输入为节点势，沿各轴覆盖 $-1,\ldots,N_d$，形状为 `(nx+2, ny+2, nz+2)`。这一圈附加节点用于构造物理区电场及低侧法向样本。外部程序若已有场数组，应以 `e[:] = layer.load_static(phi)` 写回初场。`layer.reset()` 仅清零三组记忆，保留调用方的场数组。已装载的带电初态需要保留其平衡记忆。

电流沉积须满足离散连续性方程。`box.divergences()` 返回物理区的 $\nabla^-\cdot E$ 和 $\nabla^+\cdot B$，前者与节点电荷密度之差为高斯定律残差。

## 单条法向线

`NormalChain.faraday(raw, h_e)` 修正第 2 至第 $L$ 格的电场前向差分。`NormalChain.ampere(q, h_plus, h_minus)` 修正第 1 至第 $L-1$ 个内部节点的磁场后向差分。差分及记忆数组采用形状 `(L-1, ...)`，第一维从界面指向外端，其余维度用于批量计算。各条线及各极化独立保存记忆，共用系数矩阵的分解结果。

[`one_line.py`](../examples/one_line.py) 采用 $L=4$、$\Delta t=0.5$。外端 $\widetilde q_4=0$，三个内部节点对应的有损格平均与差分矩阵为

$$
A=\tfrac12\begin{pmatrix}1&1&0\\0&1&1\\0&0&1\end{pmatrix},\qquad
D=\begin{pmatrix}-1&1&0\\0&-1&1\\0&0&-1\end{pmatrix}.
$$

四格真空项之和为单位阵，第一格的记忆系数为零，故[电场更新方程](algorithm.md#场更新)中的矩阵可写为 $M=I+A^\mathsf{T}C_+A+D^\mathsf{T}C_-D$。此处 $A,D,C_+,C_-$ 均只保留第 2 至第 4 格。

算例分别给定两个半步的输入以检验差分算子。初始记忆为零。首步电场、磁场差分分别为 $[1,0,-1]$ 和 $[1,-0.5,0]$，后续两步的输入均为零。首步结果如下。

| 输出 | 第 0 项 | 第 1 项 | 第 2 项 |
| --- | ---: | ---: | ---: |
| `dE` | 0.6284410543 | 0 | −0.5384320634 |
| `dB` | 1.1128247598 | −0.7226485046 | 0.1922923831 |
| `h_E` | −0.3188267908 | 0 | 0.4920062602 |
| `h_+` | 0.1574912939 | −0.4094639065 | 0.1631702153 |
| `h_-` | 0.1462995126 | −0.1068983151 | 0.0236522641 |

## 独立运行

以下命令将三维示例及其唯一的本地依赖复制至临时目录。运行环境需安装 NumPy。

```sh
demo=$(mktemp -d)
cp yee_boundary/layer.py "$demo/yee_boundary.py"
cp examples/your_solver.py "$demo/"
python "$demo/your_solver.py"
```
