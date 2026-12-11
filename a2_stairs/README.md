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
python -m a2_stairs.run --gait trot --steps 20 --dynamics pinocchio --out results/a2_stairs/standard
python -m a2_stairs.replay results/a2_stairs/standard --speed 1
python -m a2_stairs.batch --gait crawl --steps 20 --jobs 4 --out results/a2_stairs/crawl_grid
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

### Go2 实测步态与 A2 重定向

对角步态的摆腿形状取自 EN3D-Lab 的 Unitree Go2 普通楼梯实测。对四秒记录中的完整低载摆动，按估计的足端终点升高分成两组，分别拟合向上跨级、同级挪步的前进和抬升曲线。每次起摆时，将归一化曲线映射到 A2 当前起点、计划落足点和所需高度。运行仿真只需仓库里的曲线系数。[数据来源、拟合方法和时间戳](GO2_SWING.md)

在 20 × 20 cm 楼梯上，机身名义仰角为 28°。进入连续登阶段时，机身相对于平滑楼梯轮廓的竖直目标高度由 37 cm 渐增至 38.5 cm，离开楼梯时回到 37 cm。四足首次同时在顶台承重后，对角步态沿平台继续向前走至少 0.8 m，再四足站稳两秒。两组对角落点在纵向错开，摆腿期间机身继续前进，缩短四足换撑阶段时也减小侧移幅度。名义摆动、换撑分别为 0.31 s、0.21 s。实际周期和两脚落地时差由物理接触决定，登顶后仍需四足在平台承重并连续停稳两秒。若实测足心距上一级前棱不足 5 cm，且常规足弧的所有候选姿态均失败，规划器尝试在前段摆动短暂向后收脚 4.5 cm，再以同一接触力、运动学和碰撞检查验证原落点。

可用下列命令把 Go2 真机和两版 A2 的实测轨迹按足名、摆动相位对齐。比较使用机身坐标系的前向与垂向位移。两轴共用该次摆动的水平足迹跨度做归一化，得到无量纲的形状误差。Go2 以原始足力估计摆动窗，A2 以几何离地量测，并另报其同级和跨级动作。

```bash
case_id=x+0.00_y+0.00_yaw+0
go2_csv=/path/to/Go2_IndoorStairwell00_ascent_4s.csv
python -m a2_stairs.fit_go2_swing "$go2_csv"
python -m a2_stairs.go2_compare "$go2_csv" \
  "results/a2_stairs/smooth_trot/acceptance/$case_id" \
  "results/a2_stairs/go2_trot/acceptance/$case_id"
```

抬高机身和增加平台续走之前的 Go2 参考步态在 27 个仿真起点中全部登顶，用时 58.48–60.79 s。标准起点从起步到站稳用了 59.61 s，前一版对角步态为 111.00 s。连续登阶段，机身后退超过 1 cm/s 的时间从 6.81% 降到 0.49%，沿楼梯坡面法向的机身位移跨度（第 95 百分位减第 5 百分位）从 26.7 mm 降到 9.3 mm。更快的步频也提高了 12 个关节的加速度 RMS，按 30 Hz 记录估计，从 15.6 增至 24.4 rad/s²。视频和数据保存于本地 `results/a2_stairs/go2_trot/`。

## 控制和数据流

- **地形**从仿真场景读取各踏面的水平边界、板厚和顶面标高，生成 `StairModel`。本版本的地形坐标系为纵向 +X、向左 +Y、重力向下。运动学预测只使用由该模型另建的检查场景。接入 LiDAR 时，先将结果变换到相同坐标系，再提供有序踏面和平台。
- **落足和摆腿**以四个足球中心作为轨迹点。单足步态检查支撑多边形；对角步态预测两足支撑期间的姿态、反力和关节力矩。两种步态均检查运动学与踏板间隙，先移重心，再抬腿越棱。摆动足在目标踏面实际承重后才换相，各足法向力可从日志读取。
- **MPC**每 20 ms 或换相时重新计算接触力。三足模式预测四个 80 ms 区间；对角模式预测三十个 80 ms 区间，包含本对落地、换撑和另一对起摆，并在力优化中加入依姿态估计的关节力矩边界。预测使用逐区间的接触表与力臂，施加单边接触、法向力上限和线性化摩擦锥。**WBC**每 2 ms 跟踪机身及足端任务，修正支撑反力，用浮动基座逆动力学产生 12 个受限关节力矩。`--dynamics pinocchio` 使用官方 URDF 做 RNEA，`--dynamics mujoco` 使用仿真模型的等价动力学。A2 使用这个同步 Python 实现；仓库原有 MORS C++/LCM 启动入口仍用于 MORS。
- **测量**以物理接触为准。四足须在顶部平台承重，且在零前进指令下机身线速度低于 0.05 m/s、角速度低于 0.10 rad/s，连续保持 2 秒。板侧、板底和非足端触板会导致试验失败。

`summary.json` 记录是否登顶、原因、耗时、越棱净空和饱和情况；`steps.csv` 为 30 Hz 状态与各足承重记录；`contacts.csv` 记录触地事件；`replay.npz` 保存实测关节和基座姿态供回放。`batch.csv` 和 `batch.json` 汇总全部起点。净空和支撑数据均按文件中的采样定义解释，摆腿小腿净空为采样值。模型和网格的来源见 [资产说明](assets/README.md)。
