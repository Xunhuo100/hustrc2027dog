# DLIO Relocalization Server 使用说明

这个包提供一个独立的 ROS 2 重定位服务节点：

```text
dog_relocalization/relocalization_server_node
```

它的作用是：根据当前雷达点云，在离线保存的 DLIO keyframe 地图中做 ScanContext 候选匹配，再用两阶段 ICP 精配准，最后生成一个给 DLIO 定位模式使用的初始位姿参数文件。

整体流程可以理解为：

```text
建图/采集 keyframes -> 启动重定位服务 -> 触发重定位 -> 生成 initial_pose yaml -> 带 initial_pose 启动 DLIO 定位
```

## 1. 地图数据准备

重定位服务需要一个 keyframe 数据库目录。目录结构必须类似：

```text
map_dir/
  pose.json
  pcd/
    0.pcd
    1.pcd
    2.pcd
    ...
```

其中 `pose.json` 不是标准 JSON，而是按行保存的文本，每一行对应一个 keyframe 位姿：

```text
x y z qw qx qy qz
```

`pcd/0.pcd` 对应 `pose.json` 第 0 行，`pcd/1.pcd` 对应第 1 行，以此类推。

### 如何生成 keyframe 地图

在主 DLIO 包中，`dlio_odom_node` 会在非先验地图模式下保存重定位 keyframes：

```yaml
use_prior_map: false
relocalization/save_keyframes: true
relocalization/map_dir: /path/to/relocalization_map
relocalization/save_interval: 1
```

也就是说，第一次跑建图或采集轨迹时，需要关闭 `use_prior_map`。节点会把关键帧点云保存到：

```text
/path/to/relocalization_map/pcd/*.pcd
```

并把对应位姿追加到：

```text
/path/to/relocalization_map/pose.json
```

注意：当前仓库默认目录

```text
<workspace>/maps
```

目前只有 `.gitkeep`，没有 `pose.json` 和 `pcd/`，直接用默认目录启动重定位服务会加载不到 keyframes。

## 2. 编译

在工作空间根目录编译：

```bash
cd /home/hust-rc/location/dlio_ws
colcon build --packages-select dog_relocalization
source install/setup.bash
```

如果还需要同时编译 DLIO 主包，可以直接：

```bash
cd /home/hust-rc/location/dlio_ws
colcon build
source install/setup.bash
```

## 3. 启动重定位服务

确保雷达驱动或 rosbag 正在发布 `sensor_msgs/msg/PointCloud2` 点云，然后启动服务节点：

```bash
ros2 run dog_relocalization relocalization_server_node --ros-args \
  -p pointcloud_topic:=/livox/lidar \
  -p relocalization/map_dir:=/path/to/relocalization_map \
  -p relocalization/output_pose_yaml:=/tmp/dlio_initial_pose.yaml
```

常用参数：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `pointcloud_topic` | `/livox/lidar` | 当前雷达点云 topic |
| `relocalization/map_dir` | 仓库内默认 map 目录 | keyframe 数据库目录 |
| `relocalization/output_pose_yaml` | `/tmp/dlio_initial_pose.yaml` | 重定位成功后输出的 DLIO 初始位姿 yaml |
| `relocalization/icp_coarse_distance` | `2.5` | 粗 ICP 最大对应距离 |
| `relocalization/icp_fine_distance` | `0.5` | 细 ICP 最大对应距离 |
| `relocalization/max_fitness_score` | `2.0` | ICP fitness 阈值，超过则认为失败 |

启动成功时日志中会出现类似：

```text
Relocalization server ready. keyframes=xxx, topic=/livox/lidar
```

如果 `keyframes=0` 或有 `Failed to open pose file`，说明 `map_dir` 不正确或地图数据没有准备好。

## 4. 触发重定位

服务节点不会自动连续重定位，它只缓存最新一帧点云。需要主动调用服务：

```bash
ros2 service call /trigger_relocalization std_srvs/srv/Trigger {}
```

成功时：

```text
success: true
message: /tmp/dlio_initial_pose.yaml
```

失败时常见原因：

| message / 日志 | 可能原因 |
| --- | --- |
| `No pointcloud received.` | 点云 topic 不对，或雷达/rosbag 没有发布 |
| `ScanContext found no valid candidate.` | 当前场景和 keyframe 地图匹配不上 |
| `ICP rejected` | ICP 没收敛，或 fitness 大于阈值 |
| `failed to write output yaml` | 输出路径无写权限或目录不存在 |

成功后会生成类似文件：

```yaml
dlio_odom_node:
  ros__parameters:
    initial_pose:
      x: 1.23
      y: 4.56
      z: 0.00
      roll: 0.0
      pitch: 0.0
      yaw: 90.0
```

这个文件可以作为 DLIO launch 的额外参数文件。

## 5. 启动 DLIO 定位模式

主 DLIO launch 已经支持 `extra_params` 参数。重定位成功后，用生成的 yaml 启动 DLIO：

```bash
ros2 launch dog_dlio_localization dlio.launch.py \
  pointcloud_topic:=/livox/lidar \
  imu_topic:=/livox/imu \
  extra_params:=/tmp/dlio_initial_pose.yaml
```

DLIO 主参数里需要处于先验地图定位模式，例如：

```yaml
map/global_map_path: /path/to/global_map.pcd
use_prior_map: true
```

这里有两类地图要区分：

| 数据 | 用途 |
| --- | --- |
| `relocalization/map_dir` | 给重定位服务用，包含 `pose.json` 和 keyframe PCD |
| `map/global_map_path` | 给 DLIO 定位用，是完整或融合后的全局点云地图 |

重定位服务输出的是 `initial_pose.*`。DLIO 定位模式会保持全局地图在 map 坐标系中不动，用这个位姿初始化 `T/T_prior`，将当前扫描放到地图中的大致位置，再由 GICP 求小范围修正量。最终位姿为：

```text
T = T_corr * T_prior
```

## 6. 推荐操作流程

### 第一次建图/制作重定位数据库

1. 设置 `use_prior_map: false`。
2. 设置 `relocalization/save_keyframes: true`。
3. 设置 `relocalization/map_dir` 到一个固定目录。
4. 启动 DLIO，正常走一遍环境。
5. 确认生成：

```text
map_dir/pose.json
map_dir/pcd/*.pcd
```

6. 通过 `/save_pcd` 或其他方式保存完整全局地图，供 `map/global_map_path` 使用。

### 之后每次定位启动

1. 启动雷达或回放 rosbag。
2. 启动 `dog_relocalization`，指向上一步保存的 `map_dir`。
3. 调用 `/trigger_relocalization`。
4. 确认生成 `/tmp/dlio_initial_pose.yaml`。
5. 启动 DLIO，并传入：

```bash
extra_params:=/tmp/dlio_initial_pose.yaml
```

## 7. 优化思路

下面是基于当前代码结构可以考虑的优化方向，本 README 只介绍思路，不修改代码。

### 7.1 工程流程优化

当前流程需要手动启动 server、手动 call service、再手动启动 DLIO。可以做一个统一 launch 或脚本：

```text
启动传感器 -> 启动 relocalization_server -> 等待点云 -> 自动触发服务 -> 成功后启动 DLIO
```

这样可以减少人为漏步骤，尤其适合机器人上电自启动。

### 7.2 地图数据格式优化

当前 `pose.json` 实际是空格分隔文本，名字容易误导。可以考虑：

- 改名为 `poses.txt`，保持简单文本格式。
- 或改成真正 JSON/YAML，保存 index、pcd 文件名、时间戳、位姿和质量信息。
- 加载时检查 `pose` 行数和 `pcd` 数量是否一致，并打印更明确的错误。

### 7.3 点云预处理优化

当前重定位直接使用最新一帧点云。可以在匹配前增加：

- voxel downsample，降低 ScanContext 和 ICP 计算量。
- 距离裁剪，去掉太近/太远点。
- 地面或动态物体过滤，减少人、车、临时障碍物影响。
- 累积多帧点云再重定位，提高稀疏雷达或退化场景的成功率。

### 7.4 ScanContext 候选优化

当前流程只取一个候选 keyframe，然后做 ICP。可以改成 Top-K 候选：

```text
ScanContext top 3/5 candidates -> 分别 ICP -> 选择 fitness 最好的结果
```

这样对相似走廊、重复结构、局部遮挡更稳，代价是重定位耗时增加。

### 7.5 ICP 质量判断优化

当前只用 `hasConverged()` 和 `fitness_score` 判断成功。可以增加更多几何约束：

- ICP 变换量不能离 ScanContext 初值太离谱。
- z、roll、pitch 在地面机器人场景下限制到合理范围。
- fitness 使用自适应阈值，按点云密度或场景大小调整。
- 输出匹配点比例、有效对应点数量，避免少量点误匹配。

### 7.6 位姿输出和坐标系优化

当前输出的是给 `dlio_odom_node` 的参数 yaml。可以进一步：

- 同时发布 `geometry_msgs/PoseWithCovarianceStamped`，方便 RViz 和其他节点直接查看。
- 输出 `matched_id`、`fitness`、ScanContext yaw 差等诊断信息。
- 明确 map、odom、base、lidar 坐标系关系，避免正负号和 yaw 方向混淆。
- 把结果保存为带时间戳的文件，保留历史重定位记录。

### 7.7 生命周期和鲁棒性优化

可以把重定位服务做成 lifecycle node，或增加状态机：

```text
NO_MAP -> WAITING_CLOUD -> READY -> RELOCALIZING -> SUCCEEDED/FAILED
```

这样上层系统更容易判断当前是否可以触发重定位，也更容易在失败后重试。

### 7.8 性能优化

当前启动时会加载所有 keyframes 并生成 ScanContext。地图大时启动会变慢。可以考虑：

- 启动时加载缓存好的 ScanContext descriptor。
- 分区加载地图，例如按区域或楼层加载。
- keyframe 降采样和去冗余，减少相邻高度重复的 keyframes。
- ICP 使用下采样点云做粗配准，再用原始或更密点云做验证。

## 8. 快速检查清单

重定位失败时可以按这个顺序查：

1. `ros2 topic echo /livox/lidar --once` 是否有点云。
2. `map_dir/pose.json` 是否存在且非空。
3. `map_dir/pcd/0.pcd` 等文件是否存在。
4. server 启动日志中的 `keyframes` 是否大于 0。
5. 当前机器人是否在建图轨迹覆盖范围内。
6. `relocalization/max_fitness_score` 是否过严。
7. `pointcloud_topic` 是否和 DLIO 使用的点云 topic 一致。
8. DLIO 启动时是否传入了 `extra_params:=/tmp/dlio_initial_pose.yaml`。
