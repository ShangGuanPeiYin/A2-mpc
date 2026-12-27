# A2 四足机器人上楼时的 MPC 在线调参 · rl-based-mpc

**本分支在 Stage 0 晋级 Stage 1 时为 PPO 加入一次性低摩擦先验，帮助策略在摩擦系数 0.55 的楼梯上保持支撑足承重。** 本次仿真中，为消除 2 ms 的计划外失载，调权最晚要在失载前 616 ms 生效。策略以 10 Hz 决策，靠零均值独立噪声很难连续 7 次提高高度权重、降低水平速度权重。

训练器在标称验收通过后保留原策略，晋级时给 actor 输出层偏置加上 `(0.67, 0.0, -1.25)`。新权重与 `stage1_warmstart_applied` 标记一同写入 `latest.pt`，续训不会重复叠加。已验证断点恢复一致性和 PPO 更新前的概率比。

在摩擦系数 0.55 的仿真对照中，r2 常值策略消除了原始 MPC 权重（B0）下的 2 ms 计划外失载，总回报提高 1.6310。标称条件下两种策略均通过，常值策略的总回报比 B0 低 0.3384。

r2 扩大动作范围、提高失载罚分、加入低法向力惩罚并降低正则成本，保持 WBC、物理约束和验收标准不变。未使用先验的 r2 策略在第 10 次更新时通过标称验收，第 20 次更新时在摩擦系数 0.55 下仍失载 2 ms。用第 10 次更新的检查点重新晋级后，暖启动的冻结策略在标称和低摩擦仿真中均零失载通过。持续训练的效果尚待验证。

## 技术路线

策略每 100 ms 读取三帧、共 156 维的运动误差、接触载荷和控制器状态，分别调节机身高度、横滚与俯仰、水平速度三组权重。倍率限制在原值的 0.5 至 2.0 倍。MPC 以 50 Hz 求解并在换相时额外更新，WBC 和物理仿真以 500 Hz 运行。策略不改变接触约束或力矩上限。

```text
              已完成  V3 规划 20 级楼梯的机身轨迹与换脚时序
                                    │
                  ┌─────────────────┴─────────────────┐
                  ↓                                   ↓
              关闭策略                            启用策略
                  │                                   │
          沿用原始 MPC 权重               PPO 根据三帧观测生成倍率
                  │                                   ↓
                  │                        限幅、滤波并限制变化率
                  └─────────────────┬─────────────────┘
                                    ↓
             已完成  PreviewMPC 求接触力，QP-WBC 求关节力矩
                                    │
                                    ↓
              已完成  MuJoCo 闭环采样、PPO 更新与检查点保存
                                    │
                                    ↓
                    已通过  冻结策略独立验收标称楼梯
                                    │
                                    ↓
              首轮训练  摩擦系数 0.55 时有 2 ms 计划外失载
                                    │
                                    ↓
                已完成  r2 常值策略闭环对照与 PPO 恢复验证
                                    │
                                    ↓
                 已完成  接触数据校验与倍率边界回归测试
                                    │
                                    ↓
             已完成  低摩擦先验暖启动、断点恢复与概率比验证
                                    │
                                    ↓
            已完成  暖启动后冻结策略通过标称和低摩擦仿真验收
                                    │
                                    ↓
               计划中  连续训练后复验标称和低摩擦两个场景
                                    │
                                    ↓
            计划中  通过后再验证更低摩擦、地图误差与联合扰动
                                    │
                                    ↓
          交付目标  通过各阶段验收的冻结策略、配置和逐场景报告
```

## 首轮训练和验收

本轮使用提交 `82cfa7c`，共运行 814 个训练回合、271 次 PPO 更新。计入校准和独立验收后共用 199,640 个策略步，剩余 360 步不足以预留下一完整回合，训练按预算停止。

| 场景 | 独立验收 | 结论 |
|---|---|---|
| 标称摩擦系数 0.60 | 27/27 通过 | 已晋级 |
| 摩擦系数 0.55 | 26/26 登顶，0/26 通过 | 策略全程启用，MPC 无回退，每次均失载 2 ms |
| 摩擦系数 0.45、0.35，地图偏差与联合扰动 | 尚未进入 | 等待前一阶段通过 |

[快速验收](a2_stairs/validation.py)要求零计划外失载。摩擦系数为 0.55 时，失载集中发生在 5.518–5.520 s。592 个训练回合中，590 次发生在 5.518 s，2 次发生在 5.520 s。26 次独立验收均发生在 5.518 s。每次都是右前足（FR）在计划满载时失载一帧（2 ms）。上述结果仅适用于仿真，尚未验证相对原始 MPC 的性能改善。

## 本地实验数据

本工作树的 A2 实验统一存放在 `logs/<实验名称>/<运行时间或含时间的运行编号>/`，每次运行使用新目录。配置、运行日志、指标、检查点和可视化结果按同一次运行归档。实验产物不随 Git 提交，其他工作树使用各自的 `logs/`。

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

