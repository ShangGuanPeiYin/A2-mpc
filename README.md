# A2 四足机器人上楼时的 MPC 在线调参 · rl-based-mpc

当前任务是用共享 Actor 和 Critic 训练一个可在线调节五维 MPC 参数的策略。串行课程在低摩擦关卡停滞后，感知误差训练无法继续。新课程让两条路线独立晋级，从第一轮起混入轻度综合扰动，持续抽取标称场景，检查联合训练能否改善组合扰动下的表现并保留已有能力。部署仍只用 Actor。尚未进行实机验证。

## 当前技术路线

```text
                  已完成  r4 第 40 次更新通过 Stage 0–2
                                    │
                                    ↓
                 已完成  继承共享 Actor、Critic 和优化器
                                    │
                 ┌──────────────────┴──────────────────┐
                 ↓                                     ↓
      已实现  低摩擦独立晋级               已实现  感知误差独立晋级
                 └──────────────────┬──────────────────┘
                                    │
                                    ↓
                    已实现  混入标称与渐进式综合扰动
                                    │
                                    ↓
                 已验证  同一策略并行采样与 PPO 联合更新
                                    │
                                    ↓
                  已验证  冻结复测 11 个场景并记录退化
                                    │
                                    ↓
               计划中  扩大训练与复测，归档全场景达标策略
```

### 共享策略基线实验

双路线并行课程已接入 [PPO 训练入口](a2_stairs/train_tuning.py)。低摩擦和感知误差路线各分三级，单独晋级和退级。按标称、低摩擦、感知误差、综合扰动的顺序，初期每 20 回合分配 4、8、7、1 个回合，后续三档综合占比依次为 20%、45%、60%。配比是实验起点，尚未证明最优。详见[课程规则与复现命令](a2_stairs/README.md#共享策略双路线课程)。

**首轮 CPU 仿真已完成，严格验收仍为 6/11。** 从 r4 第 40 次更新开始，种子 0，训练 20 回合、4,555 个策略步，完成 5 次联合更新。四类实际回合数为 4、8、7、1。首回合为 μ=0.55 与第 9 级高度偏差 +0.5 cm 的组合。首次独立随机抽样的 7 个感知回合均为 +1 cm，因此改为同档正负随机配对，重新从原策略训练，覆盖 −1 cm 3 次和 +1 cm 4 次。

配对版第 45 次更新在 11 个场景中全部登顶，验收通过集合与第 40 次相同。累计计划外失载仍为 154 ms，其中 μ=0.35 占 128 ms。两路均未晋级。每场景仅复测一次，尚不能判断长期收益或负迁移。实验按设定的 5 次更新结束。对照和配对版分别归档在本工作树的 `logs/shared_block/20261228T060017Z_xOA4MF/` 和 `logs/shared_paired/20261228T060401Z_HeTM8N/`，各含 `report.md`。继续训练使用配对版的 `train/latest.pt`。

## 历史基线与验收

**r4 五维策略已依次通过 Stage 0–2 独立仿真验收。** 冻结第 40 次更新的策略，与原始 V3 权重 B0 在 11 个课程场景中配对复测，验收通过数从 **4/11 提升至 6/11**，新增 μ=0.55 和 μ=0.45。仍需消除 μ=0.35 的计划外失载，并补足第 9 级标高低估 2 cm 时的越棱净空。全课程尚未通过，**未做实机验证**。

## r4 正式训练与冻结评估

正式训练基于 `148c737`，归档在 `logs/rl_mpc/a2_r4_5d_cpu_20261227T142746Z/train/`。三个阶段的通过检查点均为对应目录中的 `passed.pt`。

| 阶段 | 通过目录 | 独立验收结果 |
|---|---|---|
| Stage 0 | `check-000010/` | 标称零失载 |
| Stage 1 | `check-000020/` | 标称与 μ=0.55 均零失载，另有 22/22 个 μ=0.55 带噪训练回合零失载 |
| Stage 2 | `check-000040/` | 标称与 μ=0.45 均零失载。第 30 次更新时 μ=0.45 曾失载 2 ms，未通过 |

第 40 次更新后晋级 Stage 3。归档的 `status.json` 在第 47 次更新后记录 `reason=error`、`completed=false`，据操作者确认，训练由人工停止，尚无 Stage 3 通过记录。

- 本次冻结文件为训练归档下的 `check-000040/passed.pt`，SHA-256 为 `ee9668f71948043d15640a2a115b5b4201d048f70cf6f01d77b276db53e2b19f`。
- 本次仿真报告、逐场景 JSON/CSV 和轨迹见 `logs/eval_r4_check40/20261227T160609Z/`。

两组均用 [run_episode](a2_stairs/eval_tuning.py) 跑完整 20 级楼梯，每场景各一次，V3、auto、0.30 m/s、控制摩擦预算 0.32。B0 五维零动作保持原始权重，r4 用 [load_policy](a2_stairs/ppo.py) 确定性推理。22 次均登顶（`success`），MPC 回退均为 0。策略接口全程启用，[快速验收](a2_stairs/validation.py)（`accepted`）与策略通过（`policy_pass`）结果一致。

**表内均为 B0 → r4**，✓ 表示通过，× 表示未通过。滑移为四足累计值之和，净空与间隙分别为足部越棱最小净空、采样小腿至踏板最小间隙。

| 场景 | 验收 | 失载 ms | 支撑足最大漂移 mm | 峰值力矩 N·m | 四足滑移 m | 越棱净空 mm | 小腿间隙 mm |
|---|:---:|---:|---:|---:|---:|---:|---:|
| nominal | ✓→✓ | 0→0 | 25.39→22.97 | 90.96→78.83 | 0.812→0.729 | 47.43→47.31 | 12.148→13.626 |
| mu0.55 | ×→✓ | 2→0 | 25.61→22.64 | 91.10→78.99 | 0.857→0.768 | 47.43→47.32 | 12.135→13.610 |
| mu0.45 | ×→✓ | 16→0 | 26.39→22.84 | 91.33→79.66 | 1.008→0.893 | 47.51→47.39 | 12.021→13.573 |
| mu0.35 | ×→× | 178→128 | 26.41→23.31 | 91.23→79.64 | 1.320→1.126 | 47.74→47.44 | 11.983→13.500 |
| height-1cm | ✓→✓ | 0→0 | 25.39→26.58 | 90.97→78.83 | 0.824→0.741 | 35.96→36.07 | 12.148→12.127 |
| height+1cm | ×→× | 30→18 | 28.97→22.97 | 90.98→78.83 | 0.832→0.740 | 37.22→47.31 | 12.148→13.211 |
| height-2cm | ×→× | 6→0 | 25.39→22.97 | 91.02→78.84 | 0.833→0.755 | 23.45→23.56 | 11.445→13.624 |
| height+2cm | ×→× | 12→4 | 25.37→22.97 | 90.96→78.83 | 0.816→0.734 | 43.34→43.16 | 11.181→10.386 |
| map-2cm | ✓→✓ | 0→0 | 25.40→22.97 | 91.02→78.84 | 0.809→0.727 | 42.80→42.73 | 12.138→13.632 |
| map+2cm | ✓→✓ | 0→0 | 25.37→22.97 | 90.96→78.82 | 0.815→0.731 | 40.98→40.15 | 12.140→13.620 |
| combined | ×→× | 26→4 | 26.39→22.85 | 91.38→79.63 | 1.016→0.899 | 38.70→38.13 | 10.670→10.074 |

计划外失载合计 **270→154 ms**，四足滑移合计 **9.941→8.843 m**。右前足在 11 个场景中滑移均增加，合计 2.297→2.604 m。r4 有 7 个场景零失载，其中 6 个通过验收。后续保留原门槛，修改后重跑全部 11 个场景。

- **μ=0.35** 下有 64 次单帧失载，右前足和左后足共占 59 次。优先核查这两足在支撑切换前后的计划加载、目标力与实测法向力。
- **`height-2cm`** 虽已零失载，越棱净空仍比 30 mm 门槛少 6.44 mm。建议先检查触地修正前的摆足轨迹和抬脚余量。
- `height+1cm`、`height+2cm`、`combined` 仍分别失载 18、4、4 ms，联合扰动下小腿采样间隙仅比 10 mm 门槛高约 0.074 mm。

## r4 单次更新验证

r3b 诊断样本中，后两维对高斯均值的对数概率梯度 RMS 是前三维的 6.31 倍。r4 将五维原始动作标准差统一为 0.25，后两维在裁剪前乘 0.16，保留 0.04 的探索尺度。学习率降至 1×10⁻⁴，暖启动按新坐标反算目标倍率 `(1, 1, 1, 200, 100)`。

使用 V3、auto、20 级楼梯、目标速度 0.30 m/s，控制摩擦预算 0.32。暖启动后 μ=0.45 带噪验收通过 6/10，种子 2、5、6、7 各失载 2 ms，标称通过 3/3。全部 13 个回合均用于更新。对比 r3b 与 r4 同种子的 2958 个策略步，后两维与前三维的高斯均值梯度 RMS 比从 6.293 降至 1.007。

PPO 日志近似 KL 为 0.002403，更新后整批解析 KL 为 0.005293，均低于 0.015。三个场景各重新加载同一个 r4 检查点，冻结均值策略全程启用，MPC 回退均为零。r4 拒绝加载或恢复 r1、r2、r3、r3b 检查点。

## r3b 探索与冻结验收

以 V3、auto、20 级、0.30 m/s 和暖启动偏置 `(0, 0, 0, 0.884311, 0.768622)` 运行仿真。μ=0.45 的两组均使用种子 0–9 和同一个未更新的 actor，仅改变探索尺度。表中倍率为各回合实际生效倍率的全程均值，再对 10 个种子计算均值和总体标准差。

| 后两维标准差 | 零失载 | 平均失载 | 力幅值倍率 | 力变化倍率 |
|---|---:|---:|---:|---:|
| 0.25 对照 | 0/10 | 3.2 ms | 182.20 ± 11.58 | 106.94 ± 10.72 |
| 0.04 r3b | 6/10 | 0.8 ms | 192.27 ± 2.69 | 96.73 ± 1.46 |

倍率从 1 开始按 10 Hz 滤波。单独统计仿真时间 ≥ 2 s 的有效倍率，r3b 两项均值为 201.80 和 100.76。力幅值原始动作超过 1 的次数由 727/2275 降至 7/2275。种子 2、5、6、7 各出现一帧失载，均计为验收失败。

将 r3b 的 10 条低摩擦轨迹和 3 条标称轨迹（种子 10–12）共 2958 个策略步用于一次 PPO 更新。重新加载同一个检查点，每个场景执行一次无噪声验收。三次均全程启用策略，满足[快速验收](a2_stairs/validation.py)全部条件。此次验证覆盖一次更新，未单独测量偏移惩罚对长期训练的影响。

## r3 闭环对照

前期 151 次仿真中，原始权重 B0 通过 11 个场景中的 4 个，从首解固定力倍率为 `(200, 100)` 通过 6 个，定时调节两项力倍率通过 7 个。r3 常值策略从全 1 倍率起步，经 10 Hz 滤波逐步接近 `(1, 1, 1, 200, 100)`。三项状态倍率范围为 [0.5, 2]，两项力倍率为 [1, 400]。

两组分别用零动作和常值动作 `(0, 0, 0, 0.884311, 0.768622)` 运行 V3、auto、20 级、0.30 m/s 仿真。各场景每组一次，统一使用标称 B0 校准的 r3 奖励尺度。

| 场景 | B0 失载 | 常值策略失载 | B0 回报 | 常值策略回报 | 回报增量 |
|---|---:|---:|---:|---:|---:|
| 标称 | 0 ms | 0 ms | −21.8555 | −18.4039 | +3.4517 |
| μ=0.55 | 2 ms | 0 ms | −25.0524 | −19.4620 | +5.5904 |
| μ=0.45 | 16 ms | 0 ms | −43.1014 | −22.8411 | +20.2603 |

r3 和 r3b 在 Stage 0 晋级 Stage 1 时将上述常值动作一次性加到 actor 输出偏置，续训沿用 `stage1_warmstart_applied` 标记。r3b 沿用 158 维观测和五维动作。

## 历史三维策略的首轮训练和验收

首轮使用提交 `82cfa7c`，共运行 814 个训练回合、271 次 PPO 更新。计入校准和独立验收后共用 199,640 个策略步，剩余 360 步不足以预留下一完整回合，训练按预算停止。

| 场景 | 独立验收 | 结论 |
|---|---|---|
| 标称摩擦系数 0.60 | 27/27 通过 | 已晋级 |
| 摩擦系数 0.55 | 26/26 登顶，0/26 通过 | 策略全程启用，MPC 无回退，每次均失载 2 ms |
| 摩擦系数 0.45、0.35，地图偏差与联合扰动 | 尚未进入 | 等待前一阶段通过 |

[快速验收](a2_stairs/validation.py)要求零计划外失载。摩擦系数为 0.55 时，失载集中发生在 5.518–5.520 s。592 个训练回合中，590 次发生在 5.518 s，2 次发生在 5.520 s。26 次独立验收均发生在 5.518 s。每次都是右前足（FR）在计划满载时失载一帧（2 ms）。后续 r2 在标称验收后加入三维低摩擦先验，暖启动的冻结策略通过了标称和摩擦系数 0.55 的仿真复验。

## 本地实验数据

本工作树的 A2 实验统一存放在 `logs/<实验名称>/<运行时间或含时间的运行编号>/`，每次运行使用新目录。配置、运行日志、指标、检查点和可视化结果按同一次运行归档。实验产物不随 Git 提交，其他工作树使用各自的 `logs/`。

- r4 的验证脚本、测试日志、轨迹与检查点见 `logs/verify_r4/20261227T142224Z_GpYfMOIb/`。r3b 课程问题的诊断见 `logs/diag_r3b_stage2_mu035/report.md`。
- r3b 的逐种子对照、单次更新和冻结验收见 `logs/verify_r3b/20261227T120723Z_wlckk8fn/summary.json`。同目录保留验证脚本、`prior.pt`、`updated.pt` 和完整轨迹。
- r3 的前期诊断见 `logs/diag_force_reg_curriculum/report.md`。闭环对照见 `logs/verify_r3/20261227T102709_345310Z/summary.json`，冒烟与恢复记录见 `logs/verify_r3/smoke/`，课程训练见 `logs/rl_mpc/a2_r3_5d_cpu_20261227T103526Z/train/`。
- V3 基线实验按批次分别归档在 `logs/v3/`，包括批量网格、扰动回归、步态对比和单次计时。最终网格结果和可视化文件见 `20261216T065532Z_final30/`。
- 首轮长训归档在 `logs/rl_mpc/a2_cpu_20261224T130844Z/`，根目录保留启动命令、控制台日志和退出状态。
- r2 训练记录见 `logs/rl_mpc/a2_r2_cpu_20261227T072310Z/`，低摩擦作用窗口和探索对照见 `logs/diag_r2_explore/report.md`。
- 暖启动晋级复验和双场景冻结验收汇总见 `logs/verify_stage1_warmstart/20261227T082559Z_Gx6yJwOv/summary.json`。
- 迁移清单保存在 `logs/migration/`。历史文件中的绝对路径仍反映当时的运行环境。

下表路径相对于首轮长训的 `train/` 子目录。

| 相对路径 | 用途 |
|---|---|
| `config.json`、`status.json` | 核对训练配置、步数和停止原因 |
| `episodes.jsonl`、`rewards.jsonl`、`updates.jsonl` | 复查回合、分项奖励和更新过程 |
| `check-000010/passed.pt` | 第 10 次更新通过标称验收的权重 |
| `last_evaluated.pt`、`check-000270/validation.json` | 第 270 次更新的冻结权重及最近一次独立验收记录 |
| `latest.pt` | 第 271 次更新的恢复检查点，尚未独立验收 |

[V3 基线](a2_stairs/V3.md) · [研究方案](a2_stairs/RL_MPC_TUNING.md) · [训练与复现](a2_stairs/README.md) · [训练入口](a2_stairs/train_tuning.py) · [冻结评估](a2_stairs/eval_tuning.py)

以下保留上游 MORS 项目的 C++ 与 ROS 2 使用说明。复现本分支的 A2 实验请使用上方的训练与复现指南。

---

# Open-Source MPC + WBIC Quadruped Locomotion Controller

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![ROS 2 Jazzy](https://img.shields.io/badge/ROS%202-Jazzy-blue)
![C++](https://img.shields.io/badge/C%2B%2B-00599C?logo=c%2B%2B&logoColor=white)
![MuJoCo](https://img.shields.io/badge/sim-MuJoCo-orange)
![Ubuntu 24.04](https://img.shields.io/badge/Ubuntu-24.04-E95420?logo=ubuntu&logoColor=white)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23662782.svg)](https://doi.org/10.5281/zenodo.23662782)

**English** | [Русский](README_rus.md) | [A2 镂空楼梯仿真与复现](a2_stairs/README.md)


An open-source C++ implementation of **Convex Model Predictive Control (MPC)** and **Whole-Body Impulse Control (WBIC)** for quadruped robots, following the approach of the Mini Cheetah controllers. The stack includes **vision-based (perceptive) locomotion** with a height map and appropriate foothold selection. The controller is simulated in **[MuJoCo](https://mujoco.org/)** and has a **[ROS 2](https://docs.ros.org/en/jazzy/index.html)** interface.

This project is a ready-to-run, has modern stack (Ubuntu 24.04, ROS 2 Jazzy, MuJoCo) and is best suitable for students and researchers who want to study, reproduce or extend MPC + WBIC locomotion (from blind walking on flat ground to perceptive stair climbing) without building everything from scratch.

Developed for the [MORS](https://docs.voltbro.ru/mors/) small-sized quadruped robot.

<table align='center'>
  <tr width="100%">
    <td width="33%"><img src="./pictures/gif_stairs.gif" width="256" height="157"/><p align='center'>Stairs</p></td>
    <td width="33%"><img src="./pictures/gif_boards.gif" width="256" height="157"/><p align='center'>Random Boards</p></td>
    <td width="33%"><img src="./pictures/gif_platform.gif" width="256" height="157"/><p align='center'>Obstacle 12 cm</p></td>
  </tr>
</table>

Here is the links to some video demonstrations:
- [WBIC+MPC Sim](https://youtu.be/28EshOERJ94?si=7QsEtfh_oUpAAv3s)
- [Perceptive Locomotion Sim](https://youtu.be/7v6B-Jk0Igc?si=pUrnqSeW1RmC9CoY)
- [Hardware Demo 1](https://youtu.be/D1mmPATnWWc?si=KQ7ofDW2pKZ5wxwb)
- [Hardware Demo 2](https://youtu.be/FQ2Tz_Jyjow?si=RDnW18rQ6wOK19I2)

The control algorithm is based on the following publications:

- Di Carlo, Jared, et al. "Dynamic locomotion in the mit cheetah 3 through convex model-predictive control." 2018 IEEE/RSJ international conference on intelligent robots and systems (IROS). IEEE, 2018. [Link](https://dspace.mit.edu/handle/1721.1/138000)

- Kim, Donghyun, et al. "Highly dynamic quadruped locomotion via whole-body impulse control and model predictive control." arXiv preprint arXiv:1909.06586, 2019. [Link](https://arxiv.org/abs/1909.06586)

- Kim, Donghyun et al. “Vision Aided Dynamic Exploration of Unstructured Terrain with a Small-Scale Quadruped Robot.” 2020 IEEE International Conference on Robotics and Automation (ICRA) (2020): 2464-2470. [Link](https://dspace.mit.edu/entities/publication/580c4721-a611-4d73-8b53-53a58434aebf)

## Features

- **Convex MPC** with a single rigid body model for ground reaction force planning
- **WBIC** converts MPC reaction forces and task-space references into joint torques based on CLIK and QP optimization
- **Perceptive locomotion** builds a height map from a depth camera (tested on Intel RealSense D435i); footholds are adjusted to terrain height and moved to steppable cells
- **Blind and vision modes** are switchable with a single config parameter
- Rigid-body kinematics and dynamics computed via **[Pinocchio](https://github.com/stack-of-tasks/pinocchio)**
- **[MuJoCo simulation](https://mujoco.org/)** with 7 test terrains: stairs, ramp, boxes, stumps, boards, patch, flat
- **[ROS 2 Jazzy](https://docs.ros.org/en/jazzy/index.html)** interface with keyboard teleoperation
- **[LCM](https://github.com/lcm-proj/lcm)** for internal communication
- Gait parameters such as body height, swing time and stride height tunable on the fly
- Telemetry logger to CSV, ready for [PlotJuggler](https://github.com/plotjuggler/plotjuggler)
- One-command install and launch (`install.sh`, `run.sh`)

## Requirements

- Ubuntu 24.
- [ROS 2 Jazzy Desktop](https://docs.ros.org/en/jazzy/index.html) (`/opt/ros/jazzy`)
- `sudo` access

## Quick Start

### Installation

```bash
cd ~
git clone https://github.com/voltdog/mors_quadruped.git
cd mors_quadruped
chmod +x install.sh run.sh
./install.sh
source ~/.bashrc
```

### Launch

Start the simulator together with the locomotion controller:

```bash
./run.sh --sim
```

Start with the logger enabled:

```bash
./run.sh --sim --log
```

If you want to watch the heightmap in rviz:

```bash
./run.sh --sim --rviz
```


After launch, wait until the following message appears in the console:
```
[LocomotionController]: Started
```

Then run the following in a second terminal:

```bash
ros2 run mors_keyboard_control mors_keyboard_control
```

Rviz-config for the heightmap visualization is located in `ros_ws/src/robot_state_viewer/rviz/rviz_config.rviz`.

## Keyboard Control

Main keys:

- `Enter` - stand up / lie down.
- `Space` - switch between `STANDING_MODE` and `LOCOMOTION_MODE`.
- `W/S` - move forward/backward.
- `Q/E` - move left/right.
- `A/D` - turn.
- `1..9` - maximum speed from `0.1` to `0.9`.
- `Arrow Up/Down` - adjust body height.
- `Ctrl + Arrow Up/Down` - adjust swing time.
- `Shift + Arrow Up/Down` - adjust step height.

## Viewing Logs

If you use the `--log` flag when starting the robot, the `MorsLogger` module is enabled during execution and continuously writes data from all LCM channels to CSV files in the `~/mors_logs` directory. Logging stops automatically after 120 seconds.
For plotting and log inspection, [plotjuggler](https://github.com/facontidavide/PlotJuggler) is convenient to use.

## Configuration

All configuration files are located in the `config` directory.
Main files:
- Locomotion controller parameters (MPC, WBIC, swing controller, gait scheduler) - `locomotion_controller.yaml`
- Simulation parameters - `simulation.yaml`
- Robot physical parameters and maximum/minimum allowed joint angles - `robot.yaml`
- Sensor parameters (contact sensors, RealSense T265 and D435i) - `sensors.yaml`

It is not recommended to modify the other config files.

The path to the configs is defined by the `CONFIGPATH` variable (it is configured automatically by `install.sh`).

## Choose the Control Algorithm

The control algorithm is selected by the `algorithm` parameter in `config/locomotion_controller.yaml`:

- `wbic` - MPC + WBIC without vision (blind locomotion).
- `vision` - MPC + WBIC with the height map from `HeightMapBuilder`: footholds are adjusted to the terrain height and moved to steppable cells.

## Render Quality

There are two render quality modes: `low` and `high`. The default is `low`. In this mode, rendering shadows, reflections and sky box is turned off. This allows to significantly increase the simulation speed on less powerful machines. If you have a good GPU and want to see better graphics, you can switch to `high` mode.

You can choose render quality in the file `config/simulation.yaml`. Simply change the parameter `render_quality` from `low` to `high`. This parameter turns on rendering shadows, reflections and sky box. 

## Choose the Robot Environment

The environment type is loaded by the `scene` parameter in `config/simulation.yaml`. You can choose one of the following environments:

- `flat`
- `stairs`
- `patch`
- `boxes`
- `ramp`
- `boards`
- `stumps`

Try different environments and motion parameters using the hotkeys and see how the robot handles various obstacles.

![Environments](./pictures/environments.png)

## Project Structure

```text
.
├── common
├── config
├── HeightMapBuilder
├── lcm_msgs
├── LocomotionController
├── MorsLogger
├── ros_ws/src/mors_keyboard_control
├── ros_ws/src/robot_mode_controller
├── ros_ws/src/mors_ros_msgs
├── ros_ws/src/robot_state_viewer
├── Simulator
├── run.sh
└── install.sh
```

## Component Overview

- `common` - shared C++ types, utility functions, leg models, and URDF files.
- `config` - YAML configs for the controller, simulation, safety limits, and channels.
- `lcm_msgs` - `.lcm` message definitions and [LCM](https://lcm-proj.github.io/lcm/) type generation (`lcm_gen.sh`).
- `HeightMapBuilder` - C++ vision-based height map builder (`height_map_builder`).
- `LocomotionController` - the main C++ controller containing MPC and WBIC(`locomotionControllerMPC`).
- `MorsLogger` - C++ telemetry logger (`mors_logger`).
- `ros_ws/src/mors_ros_msgs` - ROS 2 interfaces (`GaitParams.msg`, `RobotCmd.srv`).
- `ros_ws/src/robot_mode_controller` - ROS 2 node for modes and actions.
- `ros_ws/src/mors_keyboard_control` - ROS 2 keyboard control node.
- `ros_ws/src/robot_state_viewer` - ROS 2 node for visualizing the robot state and the height map in rviz.
- `Simulator` - MuJoCo simulator with [LCM](https://lcm-proj.github.io/lcm/) communication.
- `run.sh` - script for launching the main components.
- `install.sh` - dependency installation, build, and environment setup.

## Manual Rebuild (If Needed)

```bash
cd lcm_msgs
bash lcm_gen.sh

source /opt/ros/jazzy/setup.bash
cd ../ros_ws
colcon build --symlink-install --packages-select mors_ros_msgs robot_mode_controller mors_keyboard_control robot_state_viewer
cd ..

cmake -S LocomotionController -B LocomotionController/build -DCMAKE_BUILD_TYPE=Release
cmake --build LocomotionController/build -j"$(nproc)"

cmake -S MorsLogger -B MorsLogger/build -DCMAKE_BUILD_TYPE=Release
cmake --build MorsLogger/build -j"$(nproc)"

cmake -S HeightMapBuilder -B HeightMapBuilder/build -DCMAKE_BUILD_TYPE=Release
cmake --build HeightMapBuilder/build -j"$(nproc)"
```

## Publications

If you use this work in an academic context, please cite one of the following publications:


- Budanov V., Danilov V., Kapytov D., Klimov K. (2025). MORS: BLDC BASED SMALL SIZED QUADRUPED ROBOT. Journal of Computer and System Sciences International. no. 3, pp.152-176 DOI: 10.7868/S3034644425030146

- В. М. Буданов, В. А. Данилов, Д. В. Капытов, and К. В. Климов. Малогабаритный четырехногий шагающий робот на базе бесколлекторных моторов. Известия Российской академии наук. Теория и системы управления, (3):152–176, 2025. 

