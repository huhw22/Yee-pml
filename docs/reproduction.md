# 数值算例与复现条件

[首页](../README.zh-CN.md) · [离散格式](algorithm.md) · [接口与网格约定](integration.md)

## 运行环境

算例验证环境为 Linux、Python 3.12.3、NumPy 2.5.5 和 SciPy 1.18.1。以下命令在仓库根目录执行。单线程设置用于减少小矩阵运算的线程调度开销。

```sh
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s tests -v
python -m examples.verify all
```

仅安装 NumPy 时，`python -m unittest tests.test_reuse -v` 可检验单线矩阵解、三维差分修正及外部时间循环。长计算域的单粒子参考解需要约 2 GiB 可用内存。

安装 `python -m pip install -r requirements.txt` 后，可由 `python -m examples.verify all --backend numba` 对相同的五组数据执行核对。两种后端使用同一组归档值和容差。单步耗时与首次编译分别处理，详见[递推实现与计时](performance.md)。

## 算例参数与核对量

除层厚对比外，各算例均采用 $\Delta t=0.5$、单侧层厚 $L=12$。`examples.verify all` 依次执行下列五项，也可按表中命令单独运行。

| 命令 | 物理区网格数 | 步号范围 | 核对量 |
| --- | --- | --- | --- |
| `python -m examples.verify static` | 20×16×16 | 0–80 | 静止电荷的近壁场相对漂移小于 $10^{-12}$ |
| `python -m examples.verify pulse` | 20×16×16 | 0–200 | 球面波近壁误差峰值 4.11379425e-6，第 138 步 |
| `python -m examples.verify relaxation` | 20×16×16 | 0–8192 | 末步相对终态平衡场的归一化误差 4.43987163e-6 |
| `python -m examples.verify short` | 20×16×16 | 0–80 | 进入磁区时的近壁误差峰值 6.71180092e-5，第 79 步 |
| `python -m examples.verify long` | 76×16×16 | 0–240 | 进入磁区时的近壁误差峰值 1.48930098e-4，第 233 步 |

[核对脚本](../examples/verify.py)将计算结果与[归档数值](../examples/expected.json)比较。峰值的相对容差为 $10^{-6}$，绝对容差为 $2\times10^{-12}$，峰值步号要求一致。单粒子算例另检验第 1 步和第 5 步的启动误差。场推进与真空参考解的计算均独立于归档数值。

[层厚对比](../examples/thickness.py)采用相同的球面波激励和真空参考解，分别计算 $L=4,8,12$ 的近壁误差。`python -m examples.thickness` 输出峰值及其步号。首页插图的生成命令为

```sh
python -m pip install -r requirements.txt
python -m examples.thickness --plot outputs/thickness.png
```

## 误差定义

对球面波与单粒子算例，记 $u^n=(E^n,B^{n-1/2})$。在观测区域 $R$ 和时间窗 $W$ 内，归一化场误差定义为

$$
e_R(n)=\frac{\|u^n-u_{\rm ref}^n\|_{2,R}}
{\max_{k\in W}\|u_{\rm ref}^k\|_{2,R}}.
$$

`wall` 为物理区各面向内两格的并集，`core` 为剔除各面向内三格后的区域，`full` 为整个物理区。归一化分母在同一时间窗内固定。该指标衡量六个场分量的相对误差，不能直接解释为反射能量比例。

[静止电荷算例](../examples/static.py)以初始近壁场为参考，采用其二范数归一化。[移位弛豫算例](../examples/relaxation.py)在 96 步内将电荷平滑移动 $(2.7,0.8,-0.5)$ 格，随后保持静止。误差分子为当前场与终态平衡场之差的近壁二范数，分母为初、终两平衡场之差的近壁二范数。终态平衡场仅用于误差计算。

## 单粒子对照与运动前史

[单粒子算例](../examples/pair.py)由进入静态磁区和无外磁场两组计算组成。两组采用相同的直线运动前史、初始交错场和半步动量，各自独立计算自场反馈。电荷 $Q=0.02$，质量为 1，初始速度为 $v=0.30c$，半步动量为 $(\gamma v,0,0)$。

短计算域的初始位置为 $(5.25,6.35,7.15)$。外磁场沿 $-z$ 方向，幅值从 $x=9.05$ 开始平滑增至平台值 $0.17\gamma/|Q|$，自 $x=14$ 起平滑降至零。两段过渡宽度均为 1.5 格。长计算域将粒子和磁区沿 $+x$ 方向共同平移 26 格。以初始时刻为第 0 步，进入磁区的粒子在第 26 步首次采样到非零导引力，两组状态自第 27 步起出现差异。

两组场之差记为 $\Delta u=u_{\rm entry}-u_{\rm drift}$。对匹配层解和参考解分别作差后，按上式计算增量误差。该增量同时包含辐射场与近场的变化。

| 计算域 | 入磁近壁误差峰值 | 无磁近壁误差峰值 | 增量近壁误差峰值 | 对应步号 |
| --- | ---: | ---: | ---: | --- |
| 短 | 6.71180092e-5 | 3.55274230e-5 | 2.75549132e-8 | 79、79、80 |
| 长 | 1.48930098e-4 | 1.28818975e-4 | 1.47349282e-4 | 233、175、233 |

吸收层前史装载采用 192 阶实轴分段求积。记 $\theta$ 为单步时间相位，$p=4\sin^2(k_x/2)+4\sin^2(k_y/2)-16\sin^2(\theta/2)$。沿 $k_y$ 的积分在出射根分支点 $p=0,-4$ 处分段，分别计算 $p$ 和 $p+4$ 以减小相消误差。物理区真空场的谱积分在短、长计算域分别采用 192 阶和 144 阶求积。上述阶数对应本仓库的固定参数。文稿另述复路径求积方法。

## 真空参考解

[真空求解器](../examples/reference.py)采用标准 Yee 格式。一次完整推进中，各坐标轴上的依赖范围至多扩展一格。对零初场且源始终位于物理区内的计算，第 $t$ 步的扰动范围与末步 $T$ 的观测依赖范围相交，所需的外部网格宽度为 $\min(t,T-t)$。磁场半步在低侧另保留一格。[单元测试](../tests/test_layer.py)将该参考解与边界影响在观测窗内无法返回的大周期域计算结果逐帧比较。

运动电荷的参考解由无限晶格匀速场和电流差 $J_{\rm actual}-J_{\rm straight}$ 激发的零初场真空响应叠加而成。参考粒子的场插值、推进和电流沉积独立于匹配层计算。

## 数据导出

```sh
python -m examples.pair --reference --output outputs/short.csv
python -m examples.pair --long --reference --output outputs/long.csv
python -m examples.relaxation --output outputs/relaxation.csv
```

单粒子 CSV 文件记录步号、两组粒子位置以及按 $|Q|$ 归一化的高斯定律残差、磁场散度和净通量残差。`--reference` 选项另输出各区域的入磁、无磁及增量误差。弛豫算例记录步号与近壁误差。指定 `--output` 时，已有同名文件将被覆盖。

## 文稿对应关系

物理版附录 B 的场更新和附录 D 的前史装载分别对应 [layer.py](../yee_boundary/layer.py) 和 [history.py](../yee_boundary/history.py)。图 4 的球面波及移位弛豫算例、图 5 的长域入磁及短域消融算例对应上述匹配层计算。完整版相应内容见第 4.3、5.1–5.3 和 7.1–7.5 节。图中的 CPML 对照曲线需另行计算。
