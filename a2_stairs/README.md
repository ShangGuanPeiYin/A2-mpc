# A2 平地、上楼与倒退下楼仿真

运动规划和控制器来自 `mpc-wbc` 的 `f8bcbf7`。平地使用 ForceMPC，上楼和倒退下楼使用 PreviewMPC，共用 QP-WBC。单次上楼默认 V3 LiDAR，批跑保留 V2 默认值。需要直接读取场景时显式指定 `--terrain scene`。

## 运动入口

在工作树根目录激活环境后运行。下楼任务只要求倒退下行。同步源代码中保留了下楼入口共用的前向实验依赖。

```bash
source .venv-a2/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m a2_stairs.flat front front-left left back-left back back-right right front-right --half-steps 7
python -m a2_stairs.flat turn --yaw-rate 0.436332 --half-steps 12
python -m a2_stairs.flat front --speed 0.2 --yaw-rate -0.4
python -m a2_stairs.run --controller v3 --steps 20 --target-speed .30
python -m a2_stairs.run --controller v4 --steps 20
python -m a2_stairs.down_run --steps 20 --seed 2026
python -m a2_stairs.auto_run --steps 20 --seed 2026
```

平地 Python 接口 `flat.simulate(commands)` 按半步接收机身坐标系的 `[vx, vy, wz]`，速度单位为 m/s 和 rad/s。[自动下楼](AUTO_DOWN.md) 包含接近楼梯、转身、倒退下行和恢复平地行走。[V3](V3.md) 与 [V4](V4.md) 使用各自的上楼规划器。

原有 r4 五维 RL 调参接口面向 V3 场景反馈上楼。比较同一场景下的基础控制器和策略时，两次运行都用 `--controller v3 --terrain scene --target-speed .30`，仅策略组增加 `--policy <r4 检查点路径>`。V4 雷达上楼可加载共享 R5 策略，使用下述独立仿真入口。

## V4 自适应雷达上楼与冻结策略

用相同的 20 级楼梯、LiDAR、延迟和控制参数比较原控制器 B0 与五维策略。将 `ck` 指向 R5-B 的冻结 `policy.pt` 文件。省略 `--policy` 时直接使用原控制器。

```bash
ck=logs/r5_continue/20261229T022848Z_B9HCBB/train/check-000030/policy.pt
opts=(--controller v4 --terrain lidar --steps 20 --target-speed .30 --delay-profile stress --control-guard --sparse-cost)
python -m a2_stairs.run "${opts[@]}"
python -m a2_stairs.run "${opts[@]}" --policy "$ck"
python -m scripts.eval_v4_guard --checkpoint "$ck" --workers 2 --sparse-cost
```

- **观测与动作。** 共享 Actor 使用 `up` 任务编码，输入来自延迟反馈和指令预测。地图来自模拟 LiDAR。训练场景的真实摩擦系数不进入策略。V4 与 V3 的状态代价倍率均为 0.5–2。V4 的力和力增量代价目标取 `exp(log(2) × clip(0.16 × raw, 0, 1))`，保留原有平滑、变化限幅和历史倍率编码。`--v4-force-max 400` 可在仿真中复现 V3 的宽范围映射，有导致 WBC 无解的风险。
- **低摩擦。** 在两组命令中同时添加 `--plant-friction .35 --control-mu .25` 可固定一组低摩擦参数。后者是 MPC 与 WBC 共用的先验预算，默认 0.32。配对脚本交叉测试两种真实摩擦与两种固定预算，在 `logs/v4_guard/` 下分次保存配置、结果与差值。
- **保护与计时。** `--control-guard` 根据延迟测量请求站停，在计算 WBC 前检查力计划年龄、支撑相位和摩擦预算。`--sparse-cost` 仅改变 PreviewMPC 代价矩阵的存储和更新方式。两项均为显式开关。策略异常、超时或调参求解故障时停用调参并恢复原代价。WBC 无解时终止仿真。查看 `summary.json` 的 `control_guard.wall` 区分控制周期、MPC、WBC 和 Actor 实际耗时。仿真时间上的计划有效性不能证明实机满足时限。
- **判定。** 启用保护或加载 V4 策略后，`policy_pass` 结合关节限速、接触及控制检查判定，`v4_assessment` 记录原因，`legacy_pass` 保留原策略判定。冻结评估可调用 `eval_tuning.run_v4_episode(policy, source, folder, scenario=...)`，用 `policy=None` 运行 B0。它使用 4 ms 电机指令延迟与 2 ms 反馈延迟的 `stress` 配置，`scenario` 接收附加命令行参数。

## R5 五类运动共享调参

从工作树根目录运行 `bash scripts/train_r5_pair.sh`。脚本在 `logs/r5_pair/<UTC 时间>_<唯一后缀>/` 下为 A、B 分别建目录。A 使用中性策略，B 从本地 r4 第 40 次更新的 `passed.pt` 迁移。每组只训练一个共享 Actor，五个价值头按任务选择。B 在共享隐藏层上保留 r4 末层投影，仅上楼时启用，训练时共享特征仍会变化。每组使用 3 个 CPU 工作进程、种子 0、最多 20 次更新、2 小时、8 GiB 训练目录预算。请先确认本地有原始 r4 检查点和 PyTorch。

| 任务编码 | 运动入口 | 主要课程 |
|---|---|---|
| walk | flat | 前后、四向、八向、随机方向与变向 |
| turn | flat | 原地双向转动，逐步提高角速度 |
| arc | flat | 前进转向、后退转向、多方向转向、反向曲线 |
| up | run | V3 场景反馈，20 级，标称、低摩擦、地图误差与组合 |
| down | down_run、auto_run | 倒退下行 3、6、10、20 级，最高档混入自动转身和恢复行走 |

策略输入保留原 158 维，追加机身坐标系目标平面速度、目标偏航角速度、偏航角速度误差、任务与 MPC 类型编码、预测时域四足支撑占比，共 173 维。平地与倒退下楼的状态代价倍率为 0.8–1.25，力及力变化倍率为 1–2。V3 上楼训练保留 r4 的 0.5–2 和 1–400 倍映射。原始高斯动作标准差均为 0.25。动作先平滑限幅，再提交给原求解器。零动作从重置状态保持原始代价。自动路线切换 MPC 时清除参数偏移和观测历史，保留 10 Hz 决策时钟。运行 `python -m a2_stairs.r5_sensitivity` 可复测四个新增任务的短程倍率探针。

训练每次按累计目标每任务 220 个策略步补差，每类至少采一个完整回合。长回合可能超过配额。按任务标准化优势，以各任务回报均方根缩放价值误差，五类等权汇总。每 5 次更新进行确定性复测，独立调整各路线难度。初级通过不表示全课程通过。上楼 μ=0.35、标高 ±2 cm 属于单列边界探针，限制训练频次，完整复测仍包含原有 11 个场景。平地不套用楼梯零失载门槛。原始奖励包含参考速度投影、偏航跟踪、姿态、路径偏差、接触失载、冲击、滑移、功耗和终局项。

查看每组 `train/updates.jsonl` 的 `task_steps` 和 `actor_grad_rms`，以及 `train/check-*/validation.json`。状态文件中的 `policy_steps` 含本次进程的评估步数，`steps` 是各任务累计训练步数。每次只保留各任务最后一份完整训练轨迹，冻结复测保留各例轨迹。恢复时保持代码、种子、采样配额、评估间隔一致，使用剩余预算和新目录。以下命令中的 `ck` 指向 R5 的 `train/latest.pt`。

```bash
python -m a2_stairs.train_r5 --resume "$ck" --steps-per-task 220 --updates 5 --wall-seconds 1800
python -m a2_stairs.train_r5 --resume "$ck" --audit --updates 1 --wall-seconds 1800
```

`--audit` 只进行冻结评估，不推进课程。常规 `--resume` 续训还会校验训练源码与配置，跨版本检查点可先做冻结评估，不能绕过恢复校验。R5 策略用 `a2_stairs.r5_ppo.load_policy` 加载，平地和倒退下楼经 `motion_env.run_motion`，V3 上楼训练与课程评估经 `eval_tuning.run_episode(..., task='up')`。V4 入口单独使用冻结策略，不改变共享训练课程。

### 从 R5-B 第 20 次更新续训

在工作树根目录执行 `bash scripts/train_r5_continue.sh`。脚本只启动 B 组，日志写入 `logs/r5_continue/<UTC 时间>_<唯一后缀>/`，检查退出码、磁盘占用和 `train/status.json`。首次迁移使用 `--migrate-r5b logs/r5_pair/20261228T082804Z_oYCkEk/B/train/latest.pt`，同时校验该文件及同目录下 `check-000020/policy.pt` 的固定 SHA-256，并逐张量比对冻结 Actor。恢复 Actor、Critic、Adam、随机数状态、各任务回合数与累计步数。新课程从第 21 次更新采样，原标称上楼已完成 20 级，技能从 L3 复测。旧上楼的扰动等级与新技能等级含义不同，扰动从独立路线的首级开始。

可选 `bash scripts/train_r5_continue.sh --with-audit`。只有训练达到第 40 次更新、完成冻结复测并通过策略一致性校验，才依次运行独立审计（6 进程、1200 秒、4 GiB）和 B0/B1/R5-B 对照（单进程、3600 秒）。根目录 `exit_code` 仅对应训练，`audit/` 和 `compare/` 各自保留命令、输出和退出码。`compare/output_dir` 记录对照数据路径，须确认对应 `status.json` 的 `complete` 为真才能将报告当作完整结果。

使用种子 0、6 个低优先级 CPU 进程、最多增加 20 次更新，时间预算 2 小时，训练目录预算 16 GiB。`--steps-per-task 500` 表示每轮目标共 2500 个训练步，按行走、原地转向、行进转向、上楼、倒退下楼分别分配 15%、10%、15%、40%、20%。各任务至少一个完整回合，下一轮按迁移后的累计差额补偿。查看 `updates.jsonl` 的 `task_steps` 和 `cumulative_percent` 获取实际采样量。PPO 仍按任务等权计算损失。

上楼沿用 V3 的非失载约束，单足计划外失载累计不超过运动时间的 0.2% 且不超过 50 ms，连续不超过 30 ms，不允许少于两足支撑或同时多足计划外失载。记录关节速度告警。仿真判据不能替代实机验证。`summary.json` 保持原定义，`episode.json` 分别记录 `legacy_pass`、`passed` 与 `assessment`。默认沿用线性过程惩罚，终局奖励按新标准判定。仅在独立迁移实验中用 `--loss-mode graded` 比较分段过程惩罚。

每 5 次更新冻结评估各任务标称回归及轮换路线。摩擦覆盖五类运动，感知误差和组合扰动只用于已支持感知注入的上楼。每条被测路线有 10 个不同实例，连续两次通过至少 9 例且标称通过、无严重异常可晋级，连续两次不足 5 例触发降级。查看 `validation.json` 的 `decision` 确认每条路线的实际晋降，`passed` 只汇总各任务是否全例通过。单独 `--audit` 包括 11 个上楼场景并保留待评估状态。

续训检查点使用 `--resume`，保持种子、代码、采样预算和评估间隔一致。下面从第 35 次更新继续 5 次，`ck` 指向新版 `train/latest.pt`。待评估检查点会先执行原定的冻结评估。

```bash
.venv-a2/bin/python -m a2_stairs.train_r5 --resume "$ck" --seed 0 --workers 6 --steps-per-task 500 --eval-every 5 --updates 5 --wall-seconds 1800 --disk-mb 16384
```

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

串行课程的正式 CPU 任务使用独立 tmux 会话。省略 ID 时脚本按 UTC 时间自动生成。显式指定时每次换用带时间的新 ID，启动脚本会拒绝重复目录和同仓库中由该脚本并发启动的任务。

```bash
id="a2_cpu_$(date -u +%Y%m%dT%H%M%SZ)"
tmux new-session -d -s "$id" -c "$PWD" "bash scripts/train_tuning_cpu.sh $id"
run="logs/rl_mpc/$id"
cat "$run/status"
tail -f "$run/console.log"
```

脚本使用单线程数值库和低优先级 CPU，种子为 0。上限为 48 小时或 20 万个策略步，包含校准和验收。脚本为完整回合与退出预留预算，每 10 次更新验收，全部课程通过后提前结束。训练目录预算 8 GiB，控制台保留前 128 MiB。运行目录记录提交、工作区状态、命令、开始与结束时间、退出码。退出码 0 也可能仅表示预算用尽，须检查 `train/status.json`、`train/updates.jsonl` 和每次验收的 `train/check-*/validation.json`。最近一次验收权重为 `train/last_evaluated.pt`，通过某一课程时保存 `train/check-*/passed.pt`。

恢复前核实原进程已停止，按终态 `train/status.json` 中的 `charged_steps` 扣减本次消耗的策略步数，并扣减已用墙钟时间。若进程异常中断且缺少终态，先核查未计入的在途回合。使用 `python -m a2_stairs.train_tuning` 加 `--resume "$run/train/latest.pt"`，指定全新的 `--out` 和剩余的 `--max-steps`、`--wall-seconds`，其余训练参数与 `command.txt` 一致。不要用全额预算直接重启。

## 共享策略双路线课程

训练入口增加 `--shared`，原串行课程仍可复现。共享模式从验证过的 r4 `check-000040/passed.pt` 初始化，按 SHA-256 核对来源，继承 Actor、Critic、Adam、观测归一化与奖励尺度。沿用原训练的更新和回合编号，新实验的随机序列由 `--seed` 指定。Actor 和 Critic 均使用原有 158 维观测，训练环境的真值只用于生成场景和记录日志。控制摩擦预算仍为 0.32。

以下命令在工作树根目录运行一次 CPU 基线实验，包含 5 次更新和一次 11 场景的冻结复测。模型文件保存在工作树本地，运行前需有下列 r4 归档。

```bash
base=logs/rl_mpc/a2_r4_5d_cpu_20261227T142746Z/train/check-000040/passed.pt
run="logs/shared_paired/$(date -u +%Y%m%dT%H%M%S.%NZ)"
mkdir -p "$run"
.venv-a2/bin/python -u -m a2_stairs.train_tuning --shared --init-r4 "$base" \
  --workers 11 --device cpu --seed 0 --updates 5 --eval-every 10 \
  --max-steps 14500 --wall-seconds 750 --out "$run/train" > "$run/console.log" 2>&1
```

每批 4 个完整回合使用同一个冻结 Actor 独立采样，按任务提交顺序汇总。第一批四类环境各一次，从轻度综合扰动开始。正式训练时，若策略步数不足 512，则继续用同一策略整批补采，再联合更新 PPO。采样进程数只影响并发度。以下比例按**同一阶段每 20 个训练回合**计算，切换阶段会重排剩余配额。各回合步数可能不同，比例不等于损失权重。

| 阶段 | 两路已通过级数之和 | 标称 | 低摩擦 | 感知误差 | 综合扰动 |
|---|---|---:|---:|---:|---:|
| 初期 | 0–2 | 20% | 40% | 35% | 5% |
| 中期 | 3–4 | 20% | 30% | 30% | 20% |
| 后期 | 5 | 15% | 20% | 20% | 45% |
| 最终 | 6 | 10% | 15% | 15% | 60% |

- 低摩擦路线按 μ=0.55、0.45、0.35 递进，初始已通过两级。感知路线从零级起步，依次要求第 9 级高度偏差 ±1 cm、±2 cm 和水平偏差 ±2 cm 的正负场景都通过。同一感知档的正负误差按随机顺序成对出现，未配对的方向跨批保留。单路线抽样在有更低难度时，以 25% 概率复习较低档。
- 综合回合从已通过的摩擦系数中抽取，尚无通过记录时取 0.575。高度误差随机取正负，绝对值从 0.5 cm 到当前已通过的上限，未过第一级时固定 0.5 cm。水平偏差通过后再随机加入 ±2 cm 内的水平偏差和 ±5° 内的初始偏航。固定验收场景 `combined` 的参数不变。
- 每次正式验收及最后一次更新后，独立进程以确定性均值复测全部 11 个固定场景。每条路线按从第一级开始连续通过的级数保留进度，一次最多晋升一级，未达标时可退级。标称失败时两路线均禁止晋级，采样回到初期。仅同一次 11 项全过才保存 `passed.pt` 并宣布完成。短程联调将高度偏差移至第 1 级，只验标称，不晋级。
- `episodes.jsonl` 保存分组、实际仿真参数、回合种子和策略摘要。`events.jsonl` 保存两路进度、各场景判定和相较上次冻结复测由通过变为失败的场景。单次退化只能提示风险。验收参与课程调度，要估计泛化能力还需另设未参与调度的测试场景。
- 续训保留 `--shared`，把 `--init-r4 "$base"` 换为 `--resume "$run/train/latest.pt"`，输出到新目录，按剩余预算指定步数和时间。保持模式、种子、验收间隔和阶段上限不变。若上次检查点仍待验收，会先完成该次验收。配额、待补方向、随机状态与上次判定均保存在检查点中。当前采样规则为 v2，早期未配对的 v1 实验检查点只用于对照，不能直接续训。

上述配比、切档阈值和 0.5 cm 起始扰动是基线实验设置。特权 Critic、梯度冲突缓解、专家蒸馏与 MoE 暂未引入。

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
