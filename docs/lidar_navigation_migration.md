# HUSTDOG 激光定位、感知与导航迁移说明

## 当前实现

新增功能包如下。

- `dog_dlio_localization` 保留 DLIO、Nano-GICP 和关键帧建图能力。
- `dog_relocalization` 提供 Scan Context、ICP 粗配准、ICP 精配准和触发服务。
- `dog_perception` 订阅 Livox 点云，发布过滤点云、地面点云、障碍物标记和二维栅格地图。
- `dog_sensor_bringup` 启动 Livox 和传感器静态 TF。
- `dog_navigation` 提供 A* 和速度跟踪，默认只发布仿真速度。

旧 R2 的红蓝镜像、旧比赛坐标、底盘串口通信、任务决策和 `navigate2chassis` 没有直接迁移。

## 参考文件迁移关系

- R2 `src/r2_main/src/perception/lidar.cpp` 和 `lidar_obstacle_test.cpp` 的滤波、地面分割、聚类思路迁移到 `src/dog_perception/dog_perception/pointcloud_node.py`，并改为 TF 感知和统一参数。
- relocation 的 `src/dlio`、`include/dlio`、`src/nano_gicp` 和 `include/nano_gicp` 迁移到 `src/dog_dlio_localization`。
- relocation 的 `include/Scancontext` 和重定位服务迁移到 `src/dog_relocalization`。
- R2 的 A*、路径规划和路径跟踪接口由 `src/dog_navigation` 重新实现为仿真安全的 Python 节点，未复制旧任务决策和底盘控制。
- Livox 启动和静态外参入口由 `src/dog_sensor_bringup` 提供，驱动本身作为可选 vendor workspace 依赖。

## 坐标和话题

坐标树规划为 `map -> odom -> base -> livox_frame/imu`。DLIO 里程计输出为 `/dog/odometry`。Livox 输入为 `/livox/lidar` 和 `/livox/imu`。感知节点会先通过 TF 将点云转换到 `output_frame`，默认是 `base`，再发布 `/dog/perception/grid_map`、`/dog/perception/filtered_cloud`、`/dog/perception/ground_cloud` 和 `/dog/perception/obstacle_markers`。导航输出为 `/cmd_vel_navigation`，适配器默认输出 `/cmd_vel_sim`。

四足策略使用 `/cmd_vel`，单位是 m/s 和 rad/s。第一阶段不会把导航输出接到真实 `/cmd_vel`。

## 话题接口表

| 话题 | 类型 | 用途 |
|---|---|---|
| `/livox/lidar` | `sensor_msgs/msg/PointCloud2` | Mid-360 点云输入 |
| `/livox/imu` | `sensor_msgs/msg/Imu` | DLIO IMU 输入 |
| `/dog/odometry` | `nav_msgs/msg/Odometry` | DLIO 输出 |
| `/dog/perception/grid_map` | `nav_msgs/msg/OccupancyGrid` | 局部障碍栅格 |
| `/dog/perception/filtered_cloud` | `sensor_msgs/msg/PointCloud2` | 障碍点云 |
| `/dog/perception/ground_cloud` | `sensor_msgs/msg/PointCloud2` | 地面点云 |
| `/dog/perception/obstacle_markers` | `visualization_msgs/msg/MarkerArray` | RViz 障碍框 |
| `/trigger_relocalization` | `std_srvs/srv/Trigger` | 人工触发全局重定位 |
| `/cmd_vel_navigation` | `geometry_msgs/msg/Twist` | 仿真导航速度 |
| `/cmd_vel_sim` | `geometry_msgs/msg/Twist` | 安全适配输出 |

## 外参处理

`dog_sensor_bringup/config/sensors.yaml` 当前使用 SolidWorks 导出的 Mid-360 总成根外参。当前值为平移 `[0.17799999, 0, 0.05109722]` m 和 RPY `[1.57079633, 0, 3.14159265]` rad，来源与计算过程见 `docs/sensor_extrinsics.md`。实机前仍需用光学中心坐标和现场标定确认。

1. 从 SolidWorks 装配体导出雷达和 IMU 基准坐标。
2. 使用平面、角点和手眼标定重新估计外参。
3. 在 MuJoCo 中使用仿真外参完成算法链路验证。

参数来源应记录在提交说明和 YAML 注释中。重定位服务会根据 `relocalization/base_to_lidar_*` 将 Scan Context 和 ICP 得到的雷达位姿转换为 DLIO 所需的机身 `base` 初始位姿。这两组参数必须与 `sensors.yaml` 同步。

## 仿真地图

`tools/generate_sim_lidar_map.py` 使用 MuJoCo 静态几何射线扫描生成 `dlio_map.pcd`、`pose.json` 和关键帧 PCD。它需要在安装了 MuJoCo Python 包的仿真环境执行。

```bash
python3 tools/generate_sim_lidar_map.py \
  --scene src/wheel_leg_mujoco/models/hustdog_v11/urdf/scene_svproj.xml \
  --output maps/global/dlio_map.pcd \
  --database maps/relocalization_db
```

## 启动顺序

```bash
ros2 launch dog_sensor_bringup sensors.launch.py enable_livox:=true
ros2 launch dog_dlio_localization dog_dlio.launch.py
ros2 launch dog_perception perception.launch.py
ros2 launch dog_relocalization relocalization.launch.py map_dir:=/path/to/maps/relocalization_db
ros2 launch dog_navigation navigation.launch.py
```

导航启动后仍然只产生仿真输出。没有人工检查 TF、速度单位、外参和定位质量前，不得将其重映射到真实控制输入。

## 编译和验证

在 ROS 2 Jazzy 或 Humble Linux 环境中执行：

```bash
source /opt/ros/$ROS_DISTRO/setup.bash
cd /path/to/hustrc2027dog
colcon build --symlink-install --packages-select \
  dog_dlio_localization dog_relocalization dog_perception \
  dog_sensor_bringup dog_navigation
source install/setup.bash
```

本次开发环境是 Windows，未安装 ROS 2、PCL、Eigen、OpenMP 或 colcon，因此这里完成了 Python AST、XML 和 Git 检查，尚未完成 Linux ROS2 实际编译。首次 Linux 编译应优先检查 `pcl_ros`、`pcl_conversions`、`tf2_ros`、Eigen3 和 OpenMP 版本。
