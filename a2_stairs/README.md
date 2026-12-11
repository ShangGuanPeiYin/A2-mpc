# A2 镂空楼梯仿真

A2 从底部平地起步，登上 20 级独立薄踏板，在 4 m 高的顶部平台停稳。每级升高与进深均为 20 cm，板宽 80 cm、厚 1 cm，平台长 2 m。仿真直接提供踏面、机身状态和足端接触反馈。迈哪条腿、脚落在哪里、如何移动机身和分配力矩均由控制器在线决定。

## 运行

在仓库根目录使用 Python 3.11。A2 无界面入口使用 MuJoCo、Pinocchio 和 OSQP，可独立于 MORS 的 ROS 2 工作区运行。视频编码需要系统的 ffmpeg 和可用的 MuJoCo 渲染后端。

```bash
python3.11 -m venv .venv-a2
source .venv-a2/bin/activate
python -m pip install -r a2_stairs/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

python -m a2_stairs.model
python -m unittest discover -s a2_stairs -t . -p 'test_*.py'
python -m a2_stairs.run --steps 20 --dynamics pinocchio --out results/a2_stairs/standard
python -m a2_stairs.replay results/a2_stairs/standard --speed 4
python -m a2_stairs.batch --steps 20 --jobs 4 --out results/a2_stairs/grid
```

单次运行用 `--steps 1` 和 `--steps 4` 可分别复现单级转换和连续换级。起步偏差由 `--dx`、`--dy`（米）和 `--yaw-deg`（度）设置。`--verbose` 打印每次换相。批跑默认使用新的输出目录，执行 3×3×3 组组合，每例保存测量轨迹。任何一例失败，批跑返回非零退出码。如批跑被打断，可用相同代码、相同步数和相同输出目录追加 `--resume`，保留已生成汇总的试验，从起点重跑中断的试验。

## 对角双足步态

在独立 worktree 中使用 `--gait trot`。两组摆动腿依次为左前＋右后、右前＋左后。每组在踏面内部选择两个连续落足位置，前后足错开约一级半。四足换撑后才释放下一对，允许同组两脚有小幅落地时差。机身的支撑预测使用参数化楼梯，运行中直接读取仿真状态和足端接触。

在新 worktree 根目录执行以下命令。这里使用三足主检出的 Python 环境和已经测得的 27 组基线。新机器也可以按上面的安装步骤创建自己的环境。

```bash
base_repo="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")"
source "$base_repo/.venv-a2/bin/activate"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m a2_stairs.run --gait trot --steps 20 --dynamics pinocchio --out results/a2_stairs/trot_standard
python -m a2_stairs.replay results/a2_stairs/trot_standard --speed 1
python -m a2_stairs.batch --gait trot --steps 20 --jobs 4 \
  --crawl-baseline "$base_repo/results/a2_stairs/acceptance/batch.json" \
  --out results/a2_stairs/trot_grid
```

每个成对摆动窗从起摆持续到两脚均落地。用足球到碰撞体的实际间隙判定离地（大于 1 mm）。每窗要求两脚共同离地至少 50%，并在共同离地期间各自向最终落点产生水平净进展。记录在 `diagonal_windows.csv`，其中包括各腿目标面、共同离地时长、向目标推进量、落地时差和支撑腿减载时长。正常速度视频叠加显示计划腿对与各脚实测接触状态。批量评测将同一起点的三足与对角步态耗时写入同一行，`speedup` 等于三足耗时除以对角步态耗时。

### 平滑登阶与实测对比

对角步态沿楼梯建立一条连续的机身高度参考线，在入梯、出梯处用约一个机身长度平滑改变坡度。机身在摆腿过程中继续向前移动，两组支撑对角线交替时优先通过侧移调整重心。在 45° 楼梯上，名义机身仰角为 32°，实际姿态由动力学控制器跟踪。抬脚越棱时推迟水平前摆，在摆腿最高点保留前向速度，平踏面上的空摆高度为 3 cm。

用同一起点的两个实测回放比较姿态，以下路径对应本次工作树内的归档。

```bash
case_id=x+0.00_y+0.00_yaw+0
python -m a2_stairs.smoothness \
  "results/a2_stairs/trot_acceptance/$case_id" \
  "results/a2_stairs/smooth_trot/acceptance/$case_id"
```

比较窗口从四足都曾在梯级承重开始，到有足首次踏上顶部平台为止；摆动期间沿用该足最近一次承重面。工具按 30 Hz 对齐实测位姿，报告俯仰与横滚角速度、纵向速度波动、沿梯面法向的机身起伏，以及 12 个关节的加速度。小于 −1 cm/s 的纵向速度计入后退时间。角度以世界坐标系为准，向上仰头在原始数据中为负俯仰角。

## 控制和数据流

- **地形**从仿真场景读取各踏面的水平边界、板厚和顶面标高，生成 `StairModel`。本版本的地形坐标系为纵向 +X、向左 +Y、重力向下。运动学预测只使用由该模型另建的检查场景。接入 LiDAR 时，先将结果变换到相同坐标系，再提供有序踏面和平台。
- **落足和摆腿**以四个足球中心作为轨迹点。单足步态检查支撑多边形；对角步态预测两足支撑期间的姿态、反力和关节力矩。两种步态均检查运动学与踏板间隙，先移重心，再抬腿越棱。摆动足在目标踏面实际承重后才换相，各足法向力可从日志读取。
- **MPC**每 20 ms 或换相时重新计算接触力。三足模式预测四个 80 ms 区间；对角模式预测三十个 80 ms 区间，包含本对落地、换撑和另一对起摆，并在力优化中加入依姿态估计的关节力矩边界。预测使用逐区间的接触表与力臂，施加单边接触、法向力上限和线性化摩擦锥。**WBC**每 2 ms 跟踪机身及足端任务，修正支撑反力，用浮动基座逆动力学产生 12 个受限关节力矩。`--dynamics pinocchio` 使用官方 URDF 做 RNEA，`--dynamics mujoco` 使用仿真模型的等价动力学。A2 使用这个同步 Python 实现；仓库原有 MORS C++/LCM 启动入口仍用于 MORS。
- **测量**以物理接触为准。四足须在顶部平台承重，且在零前进指令下机身线速度低于 0.05 m/s、角速度低于 0.10 rad/s，连续保持 2 秒。板侧、板底和非足端触板会导致试验失败。

`summary.json` 记录是否登顶、原因、耗时、越棱净空和饱和情况；`steps.csv` 为 30 Hz 状态与各足承重记录；`contacts.csv` 记录触地事件；`replay.npz` 保存实测关节和基座姿态供回放。`batch.csv` 和 `batch.json` 汇总全部起点。净空和支撑数据均按文件中的采样定义解释，摆腿小腿净空为采样值。模型和网格的来源见 [资产说明](assets/README.md)。
