# A2 镂空楼梯仿真

A2 从底部平地起步，登上 20 级独立薄踏板，在 4 m 高的顶部平台停稳。每级升高与进深均为 20 cm，板宽 80 cm、厚 1 cm，平台长 2 m。仿真直接提供踏面、机身状态和足端接触反馈。默认控制器是 V2。V3 预先规划连续步态，运行时用接触反馈、MPC 和全身控制器执行。

[查看 V3 运行说明与仿真验收](V3.md)。在已有环境中可用 `python -m a2_stairs.run --controller v3 --target-speed .30 --steps 20` 运行快速方案。

## 运行

在仓库根目录使用 Python 3.11。A2 无界面入口使用 MuJoCo、Pinocchio、OSQP 和 quadprog，可独立于 MORS 的 ROS 2 工作区运行。视频编码需要系统的 ffmpeg 和可用的 MuJoCo 渲染后端。

```bash
python3.11 -m venv .venv-a2
source .venv-a2/bin/activate
python -m pip install -r a2_stairs/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

python -m a2_stairs.model
python -m unittest discover -s a2_stairs -t . -p 'test_*.py'
run="logs/v2_run/$(date -u +%Y%m%dT%H%M%S.%NZ)"
python -m a2_stairs.run --steps 20 --dynamics pinocchio --out "$run"
python -m a2_stairs.replay "$run" --speed 4
python -m a2_stairs.batch --steps 20 --jobs 4
```

仿真、批跑、扰动验证、PPO 训练和独立验收省略 `--out` 时，会在工作树根目录的 `logs/<实验名>/<UTC 时间>_<唯一后缀>/` 下创建目录并打印路径。显式指定 `--out` 时请使用新的运行目录。回放视频默认与原始轨迹保存在一起。日志与模型不提交到 Git。

单次运行用 `--steps 1` 和 `--steps 4` 可分别复现单级转换和连续换级。起步偏差由 `--dx`、`--dy`（米）和 `--yaw-deg`（度）设置。`--verbose` 打印每次换相。批跑默认使用新的输出目录，执行 3×3×3 组组合，每例保存测量轨迹。任何一例失败，批跑返回非零退出码。如批跑被打断，可用相同代码、相同步数和相同输出目录追加 `--resume`，保留已生成汇总的试验，将中断试验的部分输出保留在该案例的 `interrupted_*/` 子目录，再从起点重跑该例。

旧批跑归档中的 `options.json` 可能仍记录迁移前工作树的绝对路径。若 `--resume` 校验发现配置不一致，请在新目录重新运行，保留原始记录和校验规则。

## V3 在线调权与 PPO 训练

见 [在线调参方案](RL_MPC_TUNING.md)。训练和加载策略需要在 `.venv-a2` 额外安装 PyTorch。原有无策略入口不需要 PyTorch。以下命令在仓库根目录执行，联调与长训分别使用新的输出目录。

```bash
source .venv-a2/bin/activate
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
run="logs/rl_mpc/short_$(date -u +%Y%m%dT%H%M%S.%NZ)"
python -m a2_stairs.train_tuning --device cpu --short --updates 2 --max-steps 3000 --wall-seconds 1800 --disk-mb 1024 --out "$run/train"
python -m a2_stairs.eval_tuning --policy "$run/train/latest.pt" --short --out "$run/eval"
```

正式 CPU 任务使用独立 tmux 会话。省略 ID 时脚本按 UTC 时间自动生成。显式指定时每次换用带时间的新 ID，启动脚本会拒绝重复目录和同仓库中由该脚本并发启动的任务。

```bash
id="a2_cpu_$(date -u +%Y%m%dT%H%M%SZ)"
tmux new-session -d -s "$id" -c "$PWD" "bash scripts/train_tuning_cpu.sh $id"
run="logs/rl_mpc/$id"
cat "$run/status"
tail -f "$run/console.log"
```

脚本使用单线程数值库和低优先级 CPU，种子为 0。上限为 48 小时或 20 万个策略步，包含校准和验收。脚本为完整回合与退出预留预算，每 10 次更新验收，全部课程通过后提前结束。训练目录预算 8 GiB，控制台保留前 128 MiB。运行目录记录提交、工作区状态、命令、开始与结束时间、退出码。退出码 0 也可能仅表示预算用尽，须检查 `train/status.json`、`train/updates.jsonl` 和每次验收的 `train/check-*/validation.json`。最近一次验收权重为 `train/last_evaluated.pt`，通过某一课程时保存 `train/check-*/passed.pt`。

恢复前核实原进程已停止，按终态 `train/status.json` 中的 `charged_steps` 扣减本次消耗的策略步数，并扣减已用墙钟时间。若进程异常中断且缺少终态，先核查未计入的在途回合。使用 `python -m a2_stairs.train_tuning` 加 `--resume "$run/train/latest.pt"`，指定全新的 `--out` 和剩余的 `--max-steps`、`--wall-seconds`，其余训练参数与 `command.txt` 一致。不要用全额预算直接重启。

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
python -m a2_stairs.run --steps 4 --height-bias .015 --bias-step 2 --refine-height
python -m a2_stairs.run --steps 20 --plant-friction .45
python -m a2_stairs.run --steps 20 --plant-friction .45 --map-dx .02 --height-bias .015 --bias-step 9 --yaw-deg 5 --refine-height
python -m a2_stairs.run --steps 20 --shift-time .528 --swing-time .624
```

`--map-dx` 和 `--height-bias` 只改变规划器收到的踏面，单位为米。物理楼梯不动。`--plant-friction` 只改变物理接触。可用 `--control-mu .32` 单独收紧 MPC 和 WBC 的摩擦约束，控制器不读取物理摩擦参数。可选的 `--refine-height` 使用摆腿末段足中心和载荷反馈，要求触点接近目标且远离边缘，持续 12 ms 高度一致，偏差在 6 至 25 mm 之间。每级最多修正一次，更新规划碰撞场景并保存 `corrections.json`。它无法预防首次触地之前的碰撞，也未估计水平偏移。仿真仍使用真实机身状态，未验证实机实时性。

### 同口径对比

基线为提交 `60c6cbc` 的原控制器。使用相同的评估器重跑两组网格，避免从 30 Hz CSV 推测单周期峰值。以下命令从仓库根目录执行，先激活环境并设置上述线程变量。

```bash
mkdir -p logs/comparison
baseline=$(mktemp -d)
git archive 60c6cbc a2_stairs | tar -x -C "$baseline"
cp a2_stairs/evaluation.py "$baseline/a2_stairs/"
out=$(mktemp -d "$PWD/logs/comparison/$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")
(cd "$baseline" && python -m a2_stairs.batch --jobs 6 --out "$out/original")
python -m a2_stairs.batch --jobs 6 --out "$out/qp"
python -m a2_stairs.compare "$out/original" "$out/qp" --out "$out"
```

- `under_three_s` 和 `longest_under_three_s` 为全阶段少于三足承重的累计和最长连续时间，`shift_under_three_s` 单独统计移重心阶段。法向力门槛为 1 N。
- `peak_torque_change_Nm` 为任一关节相邻 2 ms 指令的最大绝对变化，不含首帧。力矩平滑为软惩罚，未标定电机带宽。
- `max_stance_foot_drift_m` 为同一踏面连续承重期间球心相对起点的最大水平位移，含滚动。`cumulative_contact_slide_m` 分足积分接触点切向速率。`min_loaded_edge_m` 为非地面承重期间足中心至踏面边界的最小水平距离。
- `paired.csv` 保留所有起点的结果，`comparison.json` 仅对两版都成功的匹配试验统计均值和极值，另列各自通过数。
