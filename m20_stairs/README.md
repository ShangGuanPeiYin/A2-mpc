# M20 镂空楼梯仿真

M20 交替抬起左前＋右后、右前＋左后两对轮，从平地登上 20 级无立板楼梯。每级高和深均为 20 cm，踏板厚 1 cm。四轮首次同时在顶台承重后继续前行至少 0.8 m，再四轮站稳两秒。

从仓库根目录使用与 A2 仿真相同的 Python 环境。以下命令运行标准起点并生成原速回放。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest m20_stairs.test_model
python -m m20_stairs.run --steps 20 --out results/m20_stairs/standard
python -m m20_stairs.replay results/m20_stairs/standard
```

规划器复用 A2 的对角换步状态机、仿真真值踏面模型和平台续走判据，按 M20 连杆和 9 cm 轮半径计算轮心落点、摆动净空与机身轨迹。轮电机在步行期间主动保持初始关节角。接触力 MPC 每 20 ms 求解一次，预测 12 个 80 ms 区间。WBC 每 2 ms 用 MuJoCo 质量矩阵、轮缘接触雅可比和轮心跟踪任务计算 12 个腿电机和 4 个轮电机的力矩。

标准起点完成 122 次对角换步，用时 82.96 s，登顶后前进 0.839 m。27 个起点组合中有 18 个通过，9 个在连续登阶中发生腿部碰板。纵向偏差为 0 或 ±10 cm，横向为 0 或 ±5 cm，偏航为 0 或 ±5°，分别由 --dx、--dy、--yaw-deg 指定。

summary.json 记录通过情况、最高支撑面、有效对角转移数和平台位移。每次完整换步要求两轮共同离地至少半个摆动窗口，并在共同离地时朝落点推进。模型和网格许可见[厂商资产说明](assets/PROVENANCE.md)。
