# HUSTDOG 激光定位、感知与导航迁移说明

## 当前实现

新增功能包如下。

- `dog_dlio_localization` 保留 DLIO、Nano-GICP 和关键帧建图能力。
- `dog_relocalization` 提供 Scan Context、ICP 粗配准、ICP 精配准和触发服务。
- `dog_perception` 订阅 Livox 点云，发布过滤点云、地面点云、障碍物标记和二维栅格地图。
- `dog_sensor_bringup` 启动 Livox 和传感器静态 TF。
- `dog_navigation` 提供 A* 和速度跟踪，默认只发布仿真速度。

旧 R2 的红蓝镜像、旧比赛坐标、底盘串口通信、任务决策和 `navigate2chassis` 没有直接迁移。

## 坐标和话题

坐标树规划为 `map -> odom -> base -> livox_frame/imu`。DLIO 里程计输出为 `/dog/odometry`。Livox 输入为 `/livox/lidar` 和 `/livox/imu`。感知节点会先通过 TF 将点云转换到 `output_frame`，默认是 `base`，再发布 `/dog/perception/grid_map`、`/dog/perception/filtered_cloud`、`/dog/perception/ground_cloud` 和 `/dog/perception/obstacle_markers`。导航输出为 `/cmd_vel_navigation`，适配器默认输出 `/cmd_vel_sim`。

四足策略使用 `/cmd_vel`，单位是 m/s 和 rad/s。第一阶段不会把导航输出接到真实 `/cmd_vel`。

## 外参处理

`dog_sensor_bringup/config/sensors.yaml` 当前使用零外参仿真假设。实机前必须替换为以下来源之一。

1. 从 SolidWorks 装配体导出雷达和 IMU 基准坐标。
2. 使用平面、角点和手眼标定重新估计外参。
3. 在 MuJoCo 中使用仿真外参完成算法链路验证。

参数来源应记录在提交说明和 YAML 注释中。零外参不能用于实机定位。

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
