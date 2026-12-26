# A2 镂空楼梯仿真

实验结果统一存放在本工作树的 `logs/`，不提交 Git。`a2_stairs.run` 未指定 `--out` 时写入 `logs/a2_stairs/<控制器版本>/<地形来源>/<年月日_时分秒_微秒>/`。批量实验请在项目根目录指定 `--out logs/a2_stairs/<实验名>/<场景>/<种子>`。成片放在 `logs/videos/<主题>/`，历史调参记录放在 `logs/archive/`。

A2 从底部平地起步，登上 20 级独立薄踏板，在 4 m 高的顶部平台停稳。每级升高与进深均为 20 cm，板宽 80 cm、厚 1 cm，平台长 2 m。当前分支默认运行 V3。模拟 LiDAR 提供点云，规划器在线识别踏面并延长轨迹，MPC 和全身控制器执行运动。仿真仍提供机身与关节状态、足端载荷。

[点云识别下行楼梯、自动转身和倒退下楼](AUTO_DOWN.md) · [单独测试下楼步态](V5.md)

[统一点云识别与配对测试](UNIFIED.md) · [V4 自适应控制与验收](V4.md) · [V3 不等高楼梯测试](IRREGULAR.md) · [延迟模型、补偿和实测结果](LATENCY.md) · [点云方案、回放和验收](LIDAR.md) · [原 V3 真值地图基线](V3.md)

在已有环境中用 `python -m a2_stairs.run --controller v3 --terrain lidar --target-speed .30` 运行快速方案。V3 点云模式默认使用 `reference`，包含指令延迟、电机一阶响应、反馈延迟、地图延迟和补偿。`--no-delay-compensation` 保留全部延迟并关闭补偿。`--delay-profile manual` 可复现理想执行器基线。显式指定 `--terrain scene` 可复测原真值基线。下文的 V2 回归保留原场景读取方式。

## 运行

在仓库根目录使用 Python 3.11。A2 无界面入口使用 MuJoCo、Pinocchio、OSQP 和 quadprog，可独立于 MORS 的 ROS 2 工作区运行。视频编码需要系统的 ffmpeg 和可用的 MuJoCo 渲染后端。

```bash
python3.11 -m venv .venv-a2
source .venv-a2/bin/activate
python -m pip install -r a2_stairs/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

python -m a2_stairs.model
python -m unittest discover -s a2_stairs -t . -p 'test_*.py'
python -m a2_stairs.run --controller v3 --terrain lidar --target-speed .30
python -m a2_stairs.run --controller v2 --steps 20 --dynamics pinocchio --out logs/a2_stairs/v2/standard
python -m a2_stairs.replay logs/a2_stairs/v2/standard --speed 4
python -m a2_stairs.batch --controller v2 --steps 20 --jobs 4 --out logs/a2_stairs/grid
```

单次运行用 `--steps 1` 和 `--steps 4` 可分别复现单级转换和连续换级。起步偏差由 `--dx`、`--dy`（米）和 `--yaw-deg`（度）设置。`--verbose` 打印每次换相。批跑默认使用新的输出目录，执行 3×3×3 组组合，每例保存测量轨迹。任何一例失败，批跑返回非零退出码。如批跑被打断，可用相同代码、相同步数和相同输出目录追加 `--resume`，保留已生成汇总的试验，从起点重跑中断的试验。

## V2 控制和数据流

- **地形**从仿真场景读取各踏面的水平边界、板厚和顶面标高，生成 `StairModel`。本版本的地形坐标系为纵向 +X、向左 +Y、重力向下。运动学预测只使用由该模型另建的检查场景。接入 LiDAR 时，先将结果变换到相同坐标系，再提供有序踏面和平台。
- **落足和摆腿**以四个足球中心作为轨迹点。选步时检查支撑多边形、关节限位、静力矩和机身/腿与踏板的间隙。移重心末段逐步卸载，另外三足在对应踏面上各承重至少 6 N、待抬足低于 5 N，连续保持 12 ms 才起腿。确认新落足后渐进加载。意外少于三足支撑时冻结相位并尝试向下探足，200 ms 未恢复则结束试验。步态计划一次抬一足，实测各足法向力可从日志读取。
- **MPC**每 20 ms 或换相时重算未来四个 80 ms 区间的接触力。预测使用逐区间的接触表与力臂，根据加载进度调整法向力上下限，并惩罚接触力变化。MPC 和 WBC 默认均采用 |Fx| + |Fy| ≤ 0.48 Fz。**QP-WBC** 每 2 ms 同时优化全身加速度和支撑反力，约束浮基平衡和 12 个关节力矩，以软目标跟踪机身和足端，同时抑制力和力矩变化。支撑足水平锚点跨换步保留，在该足再次落地后更新。`--dynamics pinocchio` 使用官方 URDF 做 RNEA 计算偏置力，质量矩阵取自经一致性验证的 MuJoCo 模型，`--dynamics mujoco` 使用仿真模型的等价动力学。A2 使用这个同步 Python 实现；仓库原有 MORS C++/LCM 启动入口仍用于 MORS。
- **测量**以物理接触为准。四足须在顶部平台承重，且在零前进指令下机身线速度低于 0.05 m/s、角速度低于 0.10 rad/s，连续保持 2 秒。板侧、板底和非足端触板会导致试验失败。

`summary.json` 记录是否登顶、原因、耗时、越棱净空和饱和情况；`steps.csv` 为 30 Hz 状态与各足承重记录；`contacts.csv` 记录触地事件；`replay.npz` 保存实测关节和基座姿态供回放。`batch.csv` 和 `batch.json` 汇总全部起点。净空和支撑数据均按文件中的采样定义解释，摆腿小腿净空为采样值。模型和网格的来源见 [资产说明](assets/README.md)。

## V2 控制回归与扰动试验

默认移重心和摆腿分别为 0.70 s 和 0.74 s。实际摆腿还包括等待触地确认的时间。
以下命令分别测试地形误差、物理摩擦、组合扰动和缩短步态时间，建议使用独立输出目录。

```bash
python -m a2_stairs.run --controller v2 --steps 4 --height-bias .015 --bias-step 2 --refine-height --out logs/a2_stairs/height
python -m a2_stairs.run --controller v2 --steps 20 --plant-friction .45 --out logs/a2_stairs/friction
python -m a2_stairs.run --controller v2 --steps 20 --plant-friction .45 --map-dx .02 --height-bias .015 --bias-step 9 --yaw-deg 5 --refine-height --out logs/a2_stairs/combined
python -m a2_stairs.run --controller v2 --steps 20 --shift-time .528 --swing-time .624 --out logs/a2_stairs/fast
```

`--map-dx` 和 `--height-bias` 只改变规划器收到的踏面，单位为米。物理楼梯不动。`--plant-friction` 只改变物理接触。可用 `--control-mu .32` 单独收紧 MPC 和 WBC 的摩擦约束，控制器不读取物理摩擦参数。可选的 `--refine-height` 使用摆腿末段足中心和载荷反馈，要求触点接近目标且远离边缘，持续 12 ms 高度一致，偏差在 6 至 25 mm 之间。每级最多修正一次，更新规划碰撞场景并保存 `corrections.json`。它无法预防首次触地之前的碰撞，也未估计水平偏移。仿真仍使用真实机身状态，未验证实机实时性。

### 同口径对比

基线为提交 `60c6cbc` 的原控制器。使用相同的评估器重跑两组网格，避免从 30 Hz CSV 推测单周期峰值。以下命令从仓库根目录执行，先激活环境并设置上述线程变量。

```bash
mkdir -p logs/a2_stairs
baseline=$(mktemp -d)
git archive 60c6cbc a2_stairs | tar -x -C "$baseline"
cp a2_stairs/evaluation.py "$baseline/a2_stairs/"
out="$PWD/logs/a2_stairs/comparison/$(date +%Y%m%d_%H%M%S)"
(cd "$baseline" && python -m a2_stairs.batch --jobs 6 --out "$out/original")
python -m a2_stairs.batch --controller v2 --jobs 6 --out "$out/qp"
python -m a2_stairs.compare "$out/original" "$out/qp" --out "$out"
```

- `under_three_s` 和 `longest_under_three_s` 为全阶段少于三足承重的累计和最长连续时间，`shift_under_three_s` 单独统计移重心阶段。法向力门槛为 1 N。
- `peak_torque_change_Nm` 为任一关节相邻 2 ms 指令的最大绝对变化，不含首帧。力矩平滑为软惩罚，未标定电机带宽。
- `max_stance_foot_drift_m` 为同一踏面连续承重期间球心相对起点的最大水平位移，含滚动。`cumulative_contact_slide_m` 分足积分接触点切向速率。`min_loaded_edge_m` 为非地面承重期间足中心至踏面边界的最小水平距离。
- `paired.csv` 保留所有起点的结果，`comparison.json` 仅对两版都成功的匹配试验统计均值和极值，另列各自通过数。

### 平地八向行走与转向

在仓库根目录执行，默认保持初始朝向。速度指令以当前机头为前，左侧为正 y。
每个方向默认 14 个半步，每半步 0.30 秒。速度默认 0.20 m/s，上限 0.25 m/s。
换向时在一个半步内线性过渡速度。测试场地为 4 m 正方形，参考中心限于各轴 ±1.45 m。

```bash
python -m a2_stairs.flat left --speed 0.2
# 原地左转约 90 度，负值为右转
python -m a2_stairs.flat turn --yaw-rate 0.436332 --half-steps 12
# 边前进边右转
python -m a2_stairs.flat front --speed 0.2 --yaw-rate -0.4
python -m a2_stairs.flat front front-left left back-left back back-right right front-right --half-steps 7 --save eight.npz
```

`--yaw-rate` 以 rad/s 为单位，范围 ±0.5，作用于整条命令。每段目标转角等于角速度乘半步数再乘 0.30 秒。Python 可通过 `simulate(commands)` 按半步传入不同的 `[vx, vy, wz]`，也兼容原有的 `[vx, vy]`。输出中 `end_yaw_deg` 是展开后的最终偏航角，`max_yaw_deg` 是主值范围内的最大绝对值。指令在仿真前给定。

平地模式单独运行，假设地面水平，使用延迟的仿真位姿、对角步态、ForceMPC 和 WBC。
指令延迟 4 ms、电机时间常数 5 ms、反馈延迟 2 ms。未接入 LiDAR 自动切换楼梯。
输出包括终点位置、跟踪误差、最大横滚或俯仰绝对值、最大偏航绝对值及最后 0.2 秒的最大水平速度。

### V5 双雷达倒退下楼

从楼顶开始，由前后两路模拟点云建立下行踏面地图。使用独立下行入口，保持机头朝上坡。运行示例、时延模型、适用条件及验收口径见 [V5](V5.md)。

```bash
OPENBLAS_NUM_THREADS=1 python -m a2_stairs.down_run --steps 20 --seed 2026 --out logs/a2_stairs/descending/2026
MUJOCO_GL=egl python -m a2_stairs.down_video logs/a2_stairs/descending/2026
```
