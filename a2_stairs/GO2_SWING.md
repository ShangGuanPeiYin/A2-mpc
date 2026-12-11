# Go2 swing measurements

The gait uses two sagittal foot trajectories fitted to a four-second recording of a Unitree Go2 climbing an indoor stairwell. The source is EN3D-Lab’s `IndoorStairwell00.bag` in the QuadSLAM dataset of Zhao et al. The authors publish their rosbag link and describe the ROS 1 message layout. [QuadSLAM dataset](https://github.com/EN3D-Lab/Quadruped-SLAM-dataset) · [IndoorStairwell00 recording](https://drive.google.com/file/d/1R5YMQNs9G2OPgxHFNUEzQhGPDbmqlMsX/view) · [Associated publication](https://doi.org/10.1016/j.isprsjprs.2026.02.010)

## Reproduce the knots

Use the 2,009 `/sport_mode_state` messages with ROS bag receipt times in the half-open Unix time interval `[1763111234.0, 1763111238.0)`. The local CSV extract is `Go2_IndoorStairwell00_ascent_4s.csv`, SHA-256 `181b749d7feb8694762c06908b262bf43a3565ef89cf0ec97315481f1dffb344`. Use relative message-header time (`stamp`), foot positions in meters (`footPosition2Body`), raw `footForce` counts in FR, FL, RR, RL order, and `imu.rpy` in radians. The fitter reads the named CSV columns listed in its source. All raw measurements come from this single topic.

```bash
python -m a2_stairs.fit_go2_swing /path/to/Go2_IndoorStairwell00_ascent_4s.csv
```

The fitter uses a seven-sample median filter. A complete swing spans an interval below 20 raw force counts for 0.10–0.50 s, with two other feet above 25 counts in median load. The IMU supplies the rotation into gravity-aligned axes. For each swing the mean position of these two supporting feet is subtracted from the swinging foot, canceling body translation under the stationary-support assumption. The median robot heading defines forward motion. A terminal rise above 8 cm identifies a change of tread in this clip.

Each arc is sampled at 11 evenly spaced phases. Forward distance is normalized by final advance, vertical distance by final rise on rising transfers and by peak lift on same-level transfers. The pointwise median is taken over all four legs. The fit retains six knots per trajectory, then imposes the known endpoint displacement. A quintic spline matches each knot and joins the stationary contact references at zero velocity and acceleration. A2 sets its own swing duration, clearance amplitude, joint limits and endpoints.

| Measured transfer | Complete swings | Median swing duration | Median forward and vertical travel |
|---|---:|---:|---:|
| Rising | 11 | 0.212 s | 159.2 mm, 143.1 mm |
| Same level | 9 | 0.272 s | 127.4 mm, −3.2 mm |

These durations are force-threshold dependent. The 143.1 mm is inferred foot displacement over this clip. The A2 simulator uses its scene geometry to set the 200 mm rise. The public QuadSLAM repository lists the data and requests a paper citation. Its root file listing and README currently give no explicit dataset license. The fitter requires the separately obtained recording or CSV. [Source repository](https://github.com/EN3D-Lab/Quadruped-SLAM-dataset)
