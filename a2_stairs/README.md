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

## 控制和数据流

- **地形**从仿真场景读取各踏面的水平边界、板厚和顶面标高，生成 `StairModel`。本版本的地形坐标系为纵向 +X、向左 +Y、重力向下。运动学预测只使用由该模型另建的检查场景。接入 LiDAR 时，先将结果变换到相同坐标系，再提供有序踏面和平台。
- **落足和摆腿**以四个足球中心作为轨迹点。选步时检查支撑多边形、关节限位、静力矩和机身/腿与踏板的间隙。先移重心，再抬腿越棱。确认实际目标踏面承重后才切换。步态计划一次抬一足，实测各足法向力可从日志读取。
- **MPC**每 20 ms 或换相时重算未来四个 80 ms 区间的接触力。预测使用逐区间的接触表与力臂，施加单边接触、法向力上限和线性化摩擦锥。**WBC**每 2 ms 跟踪机身及足端任务，修正支撑反力，用浮动基座逆动力学产生 12 个受限关节力矩。`--dynamics pinocchio` 使用官方 URDF 做 RNEA，`--dynamics mujoco` 使用仿真模型的等价动力学。A2 使用这个同步 Python 实现；仓库原有 MORS C++/LCM 启动入口仍用于 MORS。
- **测量**以物理接触为准。四足须在顶部平台承重，且在零前进指令下机身线速度低于 0.05 m/s、角速度低于 0.10 rad/s，连续保持 2 秒。板侧、板底和非足端触板会导致试验失败。

`summary.json` 记录是否登顶、原因、耗时、越棱净空和饱和情况；`steps.csv` 为 30 Hz 状态与各足承重记录；`contacts.csv` 记录触地事件；`replay.npz` 保存实测关节和基座姿态供回放。`batch.csv` 和 `batch.json` 汇总全部起点。净空和支撑数据均按文件中的采样定义解释，摆腿小腿净空为采样值。模型和网格的来源见 [资产说明](assets/README.md)。
