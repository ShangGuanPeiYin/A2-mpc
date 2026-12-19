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

## 双向上下楼

机头和机尾均可朝向行进方向。楼梯在世界坐标里沿 +X 上升。正向指机头先行，反向指机尾先行。独立上楼默认正向 Hybrid，独立下楼默认反向 Trot。自动接近楼梯及连续转身请见[双雷达自动下楼](AUTO_DOWN.md)。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
D=results/m20_stairs/example
python -m m20_stairs.run --seed 2026 --solid --direction forward --out "$D/up"
python -m m20_stairs.run --seed 2026 --direction backward --out "$D/up_back"
python -m m20_stairs.run --seed 2026 --down --direction forward --out "$D/down_front"
python -m m20_stairs.run --seed 2026 --solid --down --direction backward --out "$D/down_back"
python -m m20_stairs.run --steps 6 --seed 2026 --solid --gait crawl --out "$D/single"
python -m m20_stairs.run --steps 6 --rise 0.23 --down --gait adaptive --out "$D/adaptive"
python -m m20_stairs.auto_run --steps 20 --turn --solid --seed 2026 --out "$D/auto"
python -m m20_stairs.replay "$D/auto" --heading --stripes
python -m unittest discover -s m20_stairs -t .
```

- 不指定高度时为 20 cm 等高楼梯。默认镂空，`--solid` 生成实心。按 `--seed` 在 10–23 cm 之间均匀独立采样，进深固定 20 cm。每次最多 20 级。Python 接口 `run.simulate` 的 `rise` 也接受自下而上排列的高度列表，单位为米。传感器噪声由 `--lidar-seed` 单独控制，默认 42。
- 规划器采用上坡朝向描述轮子次序，控制器始终使用机体实际左前、右前、左后、右后顺序。朝向改变时交换左前与右后、右前与左后，同步转换机身姿态、预测接触、落轮目标和轮速符号。仿真使用原始质量分布、关节轴和力矩限制。
- 上行选择前进方向上的一台雷达，以 5 Hz 重建进深、踏面高度、边缘、结构及顶台。下行使用双雷达，各 10 Hz，前进方向一端的扇区更密。上下楼均只向规划器提供点云地图及延迟状态，物理场景参数和碰撞面编号用于构建场景、初始化和独立验收。楼梯范围已对直，点云配准使用仿真位姿。雷达安装为仿真假设，量程 2.5 m，距离噪声标准差 2 mm，随机丢点 5%，地图延迟 220 ms。
- 下楼用多帧回波逐级确认下降带、左右轮迹与底部平面。起始三阶都超过 22 cm 时，用 20 cm 进深先验规整已观测边缘，偏差超过 15 mm 时拒绝规整。新踏面未确认时禁止往未知处规划。
- MPC 每 20 ms 或切换支撑时求解，预览 12 个 80 ms 区间。WBC 每 2 ms 联合求解浮动基座动力学、轮缘反力和关节加速度，限制摩擦和电机力矩。楼梯默认指令延迟 2 ms，平地 4 ms，电机一阶时间常数 5 ms，反馈延迟 2 ms。楼梯可用 `--motor-delay-ms` 和 `--motor-tau-ms` 调整。参数尚未实机标定。

### 步态选择

| 参数 | 用途 | 轮子控制 |
|---|---|---|
| `--gait hybrid` | 上楼，交替抬起一对对角轮 | 接近楼梯时滚行最多 40 cm，移重时有载滚动，登顶后再滚行 88 cm |
| `--gait trot` | 正反向上楼或下楼 | 上楼保持初始轮角，下楼按测得的轮体角速度补偿支撑轮滚动 |
| `--gait crawl` | 实验性单轮上楼或下楼 | 一次抬一轮，向另外三轮移重。上楼保留轮驱，下楼保持轮角 |
| `--gait adaptive` | 实验性下楼切换 | 依据已观测的相邻高台阶选择 Trot 或 Crawl，整组轮子换位结束后才切换 |

上楼时每个轮子每次移重最多滚动 15 mm，预留轮半径和 30 mm 净空。高台阶过渡区缩短下坡侧轮子的前滚量，连续大坡同时限制落点和后续滚动。下楼对角换步时，支撑轮的世界角速度包含机身俯仰和髋膝屈伸。WBC 将整轮角速度投影到轮轴，并按轮心纵向偏差限幅纠偏。换步前若机身水平跟踪误差超过 65 mm，先保持移重终点，原有支撑检查继续生效。超过 550 ms 仍未恢复则结束仿真并报告原因。

### 批量复测与验收

```bash
python -m m20_stairs.bench --slope up --seeds 2026 2020 2030 2031 2032 2099 --out "$D/up_matrix" --jobs 4
python -m m20_stairs.bench --slope down --seeds 2026 2020 2099 2030 2031 2032 2040 2041 --out "$D/down_matrix" --jobs 4
```

每次批量运行使用新目录。默认测试实心和镂空、两种行进朝向、上行和下行、等高 20 cm、等高 23 cm 及随机 2020、2026、2099，共 40 次。可用 `--direction`、`--slope`、`--random-only` 和 `--seeds` 缩小矩阵。输出按坡向、行进方向、结构和案例名分目录，根目录有 `report.csv`。

- 独立试验要求上楼四轮登顶后再前进至少 0.8 m，下楼四轮到底。两者均要求停稳 2 s。另检查每轮逐层接触，以及对角轮同时离地至少半个摆动窗口、共同离地期间各自向目标推进超过 1 mm、落到指定踏面。轮缘撞立面、腿部碰板和控制器无解会记录失败。
- `settings.json` 保存仿真配置。`summary.json` 分别报告到达并停稳、未验证的换步、漏踩的踏面及平衡等待时间。`loads.npz` 保存 500 Hz 轮载，独立试验还记录接触面编号。`wheels.npz` 记录轮子指令与实测转速、力矩、轮载、接触面和轮心 X。踏面滚动能量按朝行进方向的指令转速大于 0.05 rad/s、轮载超过 5 N 的样本计算正机械功。
- `lidar_maps.json` 保存地图演变，`--record` 另存原始点云。`replay.npz` 使用约 30 Hz 的真实仿真位姿，`--stripes` 给轮子加橙色标记，`--heading` 以青色箭头显示机头方向，两者只影响回放。
- 直梯、定位和摩擦条件固定。随机测试覆盖有限，部分路线用于调参。单轮上楼在连续 23 cm 时曾在坡顶失败。优先使用默认上楼和下楼步态。测试未覆盖实机时延抖动、侧向偏斜入梯、动态障碍物或轮胎变形。
