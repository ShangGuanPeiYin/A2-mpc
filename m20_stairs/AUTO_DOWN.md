# M20 双雷达自动下楼

[监督器](auto.py)只接收延迟点云、机身和关节状态、各轮法向载荷。仿真环境负责生成楼梯、给机器人指定起步位置、模拟测距和判定结果。路线沿世界坐标 −X，楼梯宽 80 cm，进深固定 20 cm，点云用仿真位姿配准。仿真从上平台开始，动态状态只初始化一次。

## 运行

在仓库根目录使用 [M20 的 Python 环境](README.md) 运行。每个试验使用独立的输出目录。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
D=results/m20_stairs/auto
python -m m20_stairs.auto_run --steps 3 --seed 2026 --out "$D/forward"
python -m m20_stairs.auto_run --steps 3 --seed 2026 --solid --direction backward --out "$D/backward"
python -m m20_stairs.auto_run --steps 20 --seed 2026 --solid --turn --out "$D/turn"
python -m m20_stairs.auto_run --steps 0 --out "$D/flat"
python -m unittest m20_stairs.test_auto
```

- 默认机头朝下楼方向。指定 `--direction backward` 时，机器人以尾部朝下楼方向起步并保持该朝向。指定 `--turn` 时，先向前接近边缘，差速转身 180° 后倒退下楼，离开末级后再转身 180°。两次转身均沿用平地的正常轴距和轮距。
- `--steps` 指定 0–20 级。默认等高 20 cm，`--rise` 指定统一高度，单位 m。`--seed` 按 10–23 cm 均匀采样，`--solid` 使用实心台阶。默认采用对角 Trot，`--adaptive` 依据临近连续高台阶切换单轮步态，`--crawl` 改为单轮摆动。
- `--start` 指定起步时机身中心距首边的距离，默认 1.55 m。起点需要能容纳整车。上层平台长 2.20 m，建议在 1.30–1.70 m 内测试。
- 两端均以 10 Hz 扫描，点云延迟 220 ms，接近楼梯的一端采用更密的采样。`--lidar-seed` 控制雷达噪声，`--dropout` 从指定秒数开始中断点云交付。`--record` 保存左右落脚区在内的两路 XYZ 到 `lidar_scans.npz`，键名记录采样时刻的仿真步数及扫描器序号，序号 1 为沿路线前进方向的密集扫描器。
- `summary.json` 记录阶段时间、转角误差、漂移、已识别级数和停止原因。`replay.npz` 可用 [M20 回放工具](replay.py) 渲染。`loads.npz` 为 500 Hz 实测法向载荷，`diagonal_windows.json` 记录每对轮子真实离地和落地的时间窗。差速转向的 `weak_support_ms` 统计不足两轮载荷超过 1 N 的时间。`turn_sorted_peak_gaps_mm` 为每个仿真步把四轮与平台的有符号距离从小到大排序，再分别取各列最大值，便于区分短暂失载和轮子实际离地。

## 触发与停止

1. 读取首帧点云确认水平地面后，以最高 0.22 m/s 滚动。两侧轮迹带独立估计支撑面的可见边界。停车目标在距边约 56 cm 处。纯平地最长前进 1.60 m。
2. 停稳后只用新采集的点云确认平台和至少两级连续下降的踏面。缺失回波不能启动下楼。单级落差会得到 `unconfirmed descent`，程序返回非零状态。可用 `--steps 1` 复现。
3. 选择转身时，先用点云检查转向范围。转后清空下降地图，丢弃转身前的待交付扫描，要求两次看到的前两条边相差不超过 20 mm、前三层高度差不超过 12 mm。转角误差不得超过 3°，机身中心漂移不得超过 3 cm。
4. 下楼期间按已确认的踏面更新规划模型。激光数据中断超过 550 ms 后禁止再起步，正在摆动的轮子在已知目标收步。到达宽平面后以四轮落地、低速且连续站稳 2 s 作为恢复条件。轮子滚动撤离末级约 35 cm，同时恢复平地轴距。确认通道后再走 78 cm。
5. 控制频率为 500 Hz，默认电机纯延迟 2 ms、一阶时间常数 5 ms，反馈延迟 2 ms。电机历史、预测器和 WBC 在切换时保留。记录的阶段基于同一次连续 MuJoCo 仿真。

局限包括已知直梯中线、有限回波距离、最长 24 秒的静态地面点云缓存和理想位姿配准。没有验证动态障碍物、里程计漂移、任意方向寻梯或实机部署。
