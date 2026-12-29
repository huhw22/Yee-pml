# 三维 Yee 网格的六面离散匹配吸收层

[English](README.md) · [离散格式](docs/algorithm.md) · [接口与网格约定](docs/integration.md) · [算例复现](docs/reproduction.md) · [递推实现与计时](docs/performance.md)

本仓库提供论文 *A discrete perfectly matched layer for the Yee scheme in systems with arbitrary charge* 的 Python 参考实现和数值实验。

**论文作者**　胡淏崴、孙嘉祎、张溢致、吴文煊、潘志龙、邓秀杰、唐传祥（通讯作者）。

吸收层的设计目标是复现真空 Yee 网格向外无限延伸时的边界响应。为此，我们在界面处保持各真空模态的离散导纳不变，同时改变逐格传播因子，使场在层内衰减。该构造适用于物理区内的任意电荷和电流分布。

[求解器](yee_boundary/layer.py)在三维网格的六个面上沿法向修正旋度中的方向差分，物理区采用原始 Yee 格式推进总场。带电初态由离散库仑势构造层内平衡场与相应的记忆初值。装载后，各类初态共用同一递推式，每条法向线的每个极化仅保存三组动态记忆。

计算采用等间距直角网格，归一化单位为 $h=c=\epsilon_0=\mu_0=1$，时间步长满足 $0<\Delta t<1/\sqrt{3}$。每面默认设置 12 格吸收层，其中与物理区相邻的第一格为真空。粒子轨迹以及电荷沉积、电流沉积和场插值的支撑域均须位于物理区内。

## 复现论文图表

在仓库根目录使用 Python 3.12 执行以下命令。`verify` 用原始 JSON 记录重新生成并核对六张 CSV 表，`figures` 在 `reproduced/figures/` 下输出九张独立的 PDF 和 PNG 子图。论文通过 LaTeX 将它们组合为四幅图。

```sh
python reproduce.py verify
python -m pip install -r requirements.txt
python reproduce.py figures
python -m unittest discover -s tests
```

| 论文图号 | 重算命令 | 结果 |
| --- | --- | --- |
| 3a | `python reproduce.py wave` | 球面脉冲的近壁误差 |
| 3b | `python reproduce.py static` | 静止单电荷的平衡误差 |
| 3c | `python reproduce.py bunch` | 四粒子束团的近壁误差与轨迹 |
| 4a | `python reproduce.py layers` | 不同层厚下单粒子磁偏转和自由漂移的峰值误差 |
| 4b | `python reproduce.py timing` | 物理区和六面吸收层的总场推进耗时、运算次数和存储量 |

重算结果保存在 `reproduced/`。默认绘图读取 [data/](data/) 中的论文记录。运行 `python reproduce.py figures --use-runs` 会优先使用本机的重算结果，缺项沿用论文记录，并列出各组输入文件。只需导出数据时，将命令中的 `figures` 换成 `tables`。

球面脉冲和运动粒子实验需要支持 C++17 和 OpenMP 的 `g++`，并需要预留数 GiB 的内存。运动粒子的初场和记忆装载包含数值积分，耗时较长。计时实验使用 Numba，排除了初始化、即时编译和预热。实际耗时随硬件及负载变化。论文的原始单步记录保存在 [timing.json](data/timing.json)。

[benchmarks/](benchmarks/) 保留论文实验用的求解、对照和参考场计算程序。[yee_boundary/](yee_boundary/) 是便于单独调用的参考实现，配套示例见 [examples/](examples/)。两套程序的浮点运算顺序有差别，静电平衡等接近舍入误差的数值可能略有出入。

## 实现与运行环境

| 文件 | 内容 |
| --- | --- |
| [one_line.py](examples/one_line.py) | 四格法向线上的差分修正和记忆变量递推，显式组装 $3\times3$ 线性系统 |
| [layer.py](yee_boundary/layer.py) | 法向三对角求解、六面差分修正及完整的 Yee 推进器 |
| [your_solver.py](examples/your_solver.py) | 在外部时间循环中调用吸收层，场数组由调用方管理 |
| [initial.py](yee_boundary/initial.py) 与 [history.py](yee_boundary/history.py) | 静止电荷的库仑场初始化及匀速运动电荷的前史装载 |

核心实现依赖 Python 3.10 及以上版本和 NumPy 1.26 及以上版本。以下命令在仓库根目录执行。

```sh
python -m pip install numpy
python examples/one_line.py
python -m examples.your_solver
```

`one_line.py` 可独立运行。三维程序也可直接引用单个源文件，将 `layer.py` 复制为 `yee_boundary.py` 并置于调用脚本所在目录。带电初态的计算另需 SciPy，安装命令为 `python -m pip install scipy`。

默认后端为 NumPy。安装 `python -m pip install numba` 后，`MatchedYee` 和 `MatchedLayer` 可通过 `backend="numba"` 启用[单线程编译的法向递推](yee_boundary/_compiled.py)。两种实现的差分、记忆和外端条件相同。首次调用包含编译时间，[计时说明](docs/performance.md)给出了预热与核对方法。

## 调用示例

物理区为 $20\times16\times16$ 格，每面附加 6 格吸收层。初始电磁场为零，前 12 步施加离散散度为零的闭合环电流。

```python
import numpy as np
from yee_boundary import MatchedYee

box = MatchedYee((20, 16, 16), layers=6, dt=0.5)
loop = np.zeros_like(box.E)
loop[0, 10, 8, 8], loop[0, 10, 9, 8] = 1, -1
loop[1, 11, 8, 8], loop[1, 10, 8, 8] = 1, -1

for n in range(120):
    current = np.sin(np.pi * (n + 0.5) / 12) ** 4 * loop if n < 12 else None
    box.step(current)
    if n + 1 in (12, 36, 72, 120):
        print(n + 1, np.linalg.norm(box.E))
```

`box.step(current)` 以 $J^{n+1/2}$ 为输入，将 $(E^n,B^{n-1/2})$ 推进至 $(E^{n+1},B^{n+1/2})$。`current`、`box.E` 和 `box.B` 的形状均为 `(3, nx, ny, nz)`。本例在第 12 和第 120 步的物理区电场二范数分别约为 0.3990 和 0.02410。

## 吸收层厚度与近壁场误差

[层厚对比算例](examples/thickness.py)采用[平滑脉冲源](examples/pulse.py)，各组计算共用同一真空参考解。近壁区取物理区各面向内两格。图中纵坐标为该区域内六个场分量的误差二范数除以参考场二范数在整个时间窗内的最大值。灰色区间为激励时段。

![层厚为 4、8、12 格时的近壁相对场误差](docs/thickness.png)

在该算例的 200 步观测窗内，层厚为 4、8、12 格时，近壁相对场误差峰值分别为 $9.95\times10^{-3}$、$1.04\times10^{-4}$ 和 $4.11\times10^{-6}$。计算命令为 `python -m examples.thickness`。绘图及其余算例的参数、误差定义和复现命令见[算例复现](docs/reproduction.md)。
