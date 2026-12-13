# HUSTDOG v1.1 传感器外参记录

## 当前采用的坐标链

`base` 是 MuJoCo 和 ROS2 中的机身基准坐标。SolidWorks 导出使用 CAD 坐标，仓库中的 `build_probe.py` 给出转换矩阵

```text
CAD_TO_ROBOT = [[ 0, 0,-1],
                [-1, 0, 0],
                [ 0, 1, 0]]
BASE_ORIGIN  = [-0.02143556, 0.03500000, 0.15930585]
```

`components.tsv` 中 Mid-360 总成根的 CAD 平移为

```text
[-0.0214355643749, 0.0860972227048, -0.0186941378371] m
```

按 `CAD_TO_ROBOT * (t - BASE_ORIGIN)` 计算，得到

```text
base -> livox_frame  t = [0.17799999, 0.00000000, 0.05109722] m
base -> livox_frame  R = [[-1, 0, 0],
                          [ 0, 0, 1],
                          [ 0, 1, 0]]
base -> livox_frame  rpy = [pi/2, 0, pi] rad
```

导出的 Mid-360 总成根坐标暂作为 Livox 的 `livox_frame`。Mid-360 内部光学中心相对总成根的偏置没有在当前导出记录中单独给出，因此这部分需要用厂家坐标图或实测标定补充。

Mid-360 的 IMU 集成在雷达内，当前将 `imu` 与 `livox_frame` 设为同一位姿。MuJoCo 原有 `imu_in_body` 仍位于 `[0, 0, 0]`，它代表仿真机身 IMU 采样点，不能直接当作实机 Livox IMU 外参。

## 已同步的文件

- `src/dog_sensor_bringup/config/sensors.yaml`
- `src/dog_dlio_localization/cfg/dlio.yaml`
- `src/dog_relocalization/config/relocalization.yaml`
- `src/wheel_leg_mujoco/models/hustdog_v11/urdf/hustdog_v11.xml`
- `src/wheel_leg_mujoco/models/hustdog_v11/urdf/scene_svproj.xml`

## 验证和替换方法

1. 在 SolidWorks 中建立传感器基准坐标，并分别导出雷达光学中心和 IMU 坐标。
2. 若光学中心不与总成根重合，将测得的偏置叠加到 `lidar_translation`，并按同一坐标系更新旋转。
3. 使用 TF 查看 `base -> livox_frame` 和 `base -> imu`，确认轴向与 Livox 驱动发布的消息一致。
4. 用静态场景进行平面和墙面点云检查，再用实测数据执行 DLIO 的时间同步和外参微调。

当前参数可以用于仿真和软件联调。实机启用前必须完成第 1 至第 4 步中的现场核验。
