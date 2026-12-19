# M20 轮足平地与楼梯仿真

从工作树根目录运行，环境依赖见 [requirements.txt](../a2_stairs/requirements.txt)。图形回放还需要 EGL 和 ffmpeg。沿用厂商连杆和轮轴，保留 12 个腿电机、4 个轮电机和半径 9 cm 的圆柱轮。参见[资产说明](assets/PROVENANCE.md)。

## 平地

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m m20_stairs.flat front --speed .20
python -m m20_stairs.flat back
python -m m20_stairs.flat front front-left left back-left back back-right right front-right --half-steps 4 --save eight.npz
python -m m20_stairs.flat turn --yaw-rate .40 --drive differential --save turn.npz
python -m m20_stairs.replay turn.npz --stripes
python -m m20_stairs.flat front --yaw-rate -.4
python -m m20_stairs.replay eight.npz
```

速度以机头为前，左向为正，转向为正时向左。全程只有纵向速度指令时，WBC 让四轮保持接地，依据位移和速度跟踪轮角和转速。自动模式在没有横移且要求转向时使用差速驱动。包含横移的路线全程交替抬轮。平移上限 0.25 m/s，偏航速率上限 0.50 rad/s。Python 接口 `flat.simulate(commands)` 每 0.3 s 接受一个预设的 [vx, vy, wz]，保留 [vx, vy] 输入方式。4 m 方形仿真场地的参考中心限于各轴 ±1.45 m。

### 差速转向

- `--drive auto` 根据整条命令序列选一次模式。`--drive step` 保留对角抬轮转向，`--drive differential` 强制用轮行，拒绝横向速度指令。对应 Python 接口为 `flat.simulate(commands, drive="differential")`。
- 直行与差速转向使用同一站姿，前后轴距 62.82 cm，左右轮距约 45.32 cm。原地、前进和倒退转向都保持四个轮心相对机身的目标位置。固定轮轴通过左右轮速差和横向滑移转向。MPC/WBC 提供支撑，腿部阻抗抑制轮心偏移，轮速闭环跟踪各侧目标，最终限制执行器力矩。
- 轮轴为负 Y，前进时电机角速度为负。控制器根据航向、滤波后的偏航角速度和横向误差修正转向。针对模型的侧滑，差速分量使用 4 倍经验补偿，仅作用于轮速指令。参数尚未实机标定。
- 以 0.40 rad/s 原地左转 14 个半步，目标 96.26°，实测 96.22°，中心偏移 8 mm，前后轴距 62.34–63.32 cm。以 0.20 m/s 前进同时右转，实测 −96.29°，终点偏差 20 mm，轴距 62.09–63.18 cm。两次均无计划抬轮，四轮同时接触地面的采样占比分别为 43.9% 和 43.5%，存在短时接触中断。两次轮缘最大离地间隙约 0.35 mm。
- 保存的 NPZ 中，`wheelbase_m` 依次为左右两侧的前后轴距，`track_m` 依次为前后两轴的左右轮距，均由轮心实际位置在机身坐标系下计算。另有各轮实际角速度、力矩、接触状态和机身偏航角速度。

## 楼梯

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
D=results/m20_stairs/example
python -m m20_stairs.run --gait hybrid --solid --seed 2031 --out "$D/roll"
python -m m20_stairs.replay "$D/roll" --stripes --fps 15
python -m m20_stairs.bench --hybrid --seeds 2020 2026 2030 2031 2032 2099 2040 2041 2042 2043 2044 2045 2046 --out "$D/hybrid" --jobs 4
python -m m20_stairs.run --steps 20 --seed 2026 --out "$D/open"
python -m m20_stairs.run --steps 20 --seed 2026 --solid --down --out "$D/down"
python -m m20_stairs.run --steps 20 --rise .23 --solid --out "$D/high"
python -m m20_stairs.run --steps 6 --seed 2026 --down --gait crawl --out "$D/crawl"
python -m m20_stairs.replay "$D/open" --fps 15
python -m m20_stairs.replay "$D/down" --fps 15
python -m m20_stairs.bench --out "$D/paired" --jobs 4
python -m m20_stairs.bench --random-only --seeds 2030 2031 2032 --out "$D/validation" --jobs 4
python -m unittest discover -s m20_stairs -t .
```

- 默认上行、镂空、20 级、高度和进深各 20 cm。用 `--solid` 生成实心楼梯，`--seed` 生成 10–23 cm 的随机高度序列，自下而上排列。进深固定 20 cm。两种结构使用同一上行点云检测器。`--down` 从顶台静止起步，机头保持朝向上坡。下行的 `--gait crawl` 用单轮摆动，默认 `trot` 用两轮对角摆动。
- 上行依靠前向模拟扫描器，5 Hz，从无标签点云估算进深、各踏面高度、前缘、结构和顶台。下行依靠前后两个 10 Hz 扫描器，根据相邻高度带及左右落轮区回波逐级确认，识别底部平地。若首级比第二级多降 6 cm 以上，前后轮间距小于 32 cm 时将机身目标向坡上修正最多 1.5 cm。若起始三阶落差均超过 22 cm，用 20 cm 固定进深先验规整已观测边缘，并单独选择前后轮落点。边缘偏离格点超过 15 mm 时拒绝拟合。传感器安装位置为仿真假设，量程 2.5 m，距离噪声标准差 2 mm，随机丢点 5%。在线地图延迟 220 ms。初次观测在起步前完成。
- 物理场景参数用于构建环境、初始化、独立评估和回放。控制器依据配准点云重建碰撞和预测模型，用延迟轮载和轮心位置关联支撑面。模拟器提供机身、关节状态和轮载，点云配准使用准确的仿真位姿。扫描未确认下一步时终止实验。
- MPC 每 20 ms 或换支撑时求解一次，预览 12 个 80 ms 区间。WBC 每 2 ms 联合求解浮动基座动力学、轮缘反力和关节加速度，约束摩擦和电机力矩。Trot 和 Crawl 保持初始轮角，Hybrid 抬轮时保持累计轮角。楼梯默认指令延迟 2 ms，平地 4 ms，电机一阶响应时间常数 5 ms，反馈延迟 2 ms。楼梯可用 `--motor-delay-ms` 和 `--motor-tau-ms` 调整。参数为仿真测试值。
- 上行要求四轮登上顶台后再走至少 0.8 m，下行要求四轮到达底部。两者均要求停稳 2 s。对角模式另检查两轮共同离地时间、前进量和落点。发生腿部碰板、轮缘撞立面或优化无解会记录失败。成功到达和全程稳定性需要分别查看。

每次使用单独的输出目录。`settings.json` 记录配置，`summary.json` 记录结论，`loads.npz` 保存 500 Hz 轮载，`replay.npz` 保存约 30 Hz 的真实仿真位姿，`lidar_maps.json` 记录地图，`--record` 另存原始点云。批量运行要求新的输出目录，默认配对测试等高 20 cm、连续 23 cm、随机 2020、2026、2099，共 20 次，`report.csv` 包含失败原因。

平地命令与楼梯试验为独立入口，仅测试已对直的直梯。未实现自动寻找楼梯、实机定位或在线遥控。步态为 M20 独立轮心轨迹，包含移重和接触等待阶段。测试结果仅适用于仿真。

### 轮腿混合上楼

`--gait hybrid` 仅用于上行。起步后四轮沿直线滚行最多 40 cm。临近第一阶时转入对角抬轮，移重期每轮独立规划前滚量。每次在踏面最多滚动 15 mm，预留轮半径和 30 mm 净空，进入和离开高台阶时进一步限制后轮位置。落足检查、轮心预测和轮角指令使用同一段轨迹。点云确认顶台并完成最后一次落轮后，连续滚行 88 cm 再停稳。下楼仍使用原来的 Trot 或 Crawl。

`wheels.npz` 按左前、右前、左后、右后记录 500 Hz 指令转速、实际转速、轮电机力矩、轮载、接触面编号和轮心 X。轮载超过 5 N、前滚指令超过 0.05 rad/s 且在楼梯踏面上的样本计入驱动统计。正机械功是电机力矩乘关节角速度的正部积分，轮心位移还受腿部运动和滑移影响。`--stripes` 只在回放时将橙色标记固定在轮子外侧。

严格对角换步检查仍要求两轮同时离地至少半个摆动窗口，且共同离地期间各向目标推进超过 1 mm。Hybrid 额外记录 `reached_and_stopped` 和 `unverified_transfers`，保留完整回放并分别报告登顶、停稳和换步检查结果。

### Hybrid 仿真记录

在固定点云噪声种子 42、进深 20 cm、对直起步下，测试等高 20 cm、23 cm 及上述 13 组随机高度。每条路线 20 级，实心与镂空各跑一次。汇总使用开发和复测记录，末次后轮限位改动只触发了 2026 和 2042 两组已测路线，均重新仿真。30 次均登顶并停稳，用时 73.30–73.81 s，严格换步检查通过 29 次。实心 2046 的第 30 次换步左后轮空中水平推进约 0.58 mm，未超过 1 mm，实际仍登顶并在平台继续前进 0.905 m。部分路线参与调参，无法据此推断实机通过率。

## 原有步态的 MuJoCo 回归记录

每条楼梯 20 级，雷达噪声种子固定为 42，实心与镂空用相同高度序列。下表分开列开发阶段反复使用的场景和额外抽取的场景。小样本结果不代表任意随机楼梯的通过率。

| Trot 场景 | 实心上楼 | 镂空上楼 | 实心倒退下楼 | 镂空倒退下楼 |
|---|---|---|---|---|
| 等高 20 cm、23 cm 和随机 2020、2026、2099 | 5/5 | 5/5 | 5/5 | 5/5 |
| 新增随机 2030、2031、2032 | 2/3 | 2/3 | 1/3 | 1/3 |

- 开发组上楼用时 82.78–83.01 s，下楼 67.19–67.48 s，包含起步和停稳。每条成功路线分别验证了 122 和 88 次对角换步。优先留出轮缘净空，尚未达到 A2 的连续行走速度。
- 2030 镂空下楼时轮缘撞到第 14 级。2031 两种结构上楼均碰到第 3 级，镂空下楼无法规划下一步，实心下楼轮缘撞到第 8 级。2032 实心下楼右后膝碰到第 4 级。出现碰撞就终止记录，无需等到跌倒。
- 平地以 0.2 m/s 依次走八个方向，每方向 4 个半步，最大水平跟踪误差 35.9 mm，终点误差 1.8 mm。单独直行和倒退各滚动约 0.84 m，原地左转约 96°，前行右转约 96°。
- 单轮 Crawl 为实验模式。6 级短梯测试中，随机 2026 和连续 23 cm 两种结构均走通。连续 20 cm 两种结构均在约 11.66 s 发生右后膝碰撞，建议默认使用 Trot。Crawl 在入口连续陡降时将机身抬高 2.5 cm。
