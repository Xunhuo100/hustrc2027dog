# RC2027 单木桥 PPO 算法

PPO 和奖励模块只依赖 PyTorch。随包提供大狗 V1.1 的 MuJoCo 三维训练入口、默认 MLP 策略和二维示例。PPO 接口也接受能独立评估每个样本的策略，例如使用定长图像历史的 Transformer。

| 文件 | 函数 | 用途 |
|---|---|---|
| `bridge_reward.py` | `bridge_reward` | R 函数，按每个环境的状态变化给分 |
| `ppo.py` | `ppo_loss` | L 函数，计算 Actor 裁剪损失、Critic 均方误差和熵项 |
| `ppo.py` | `compute_gae`、`ppo_update` | 计算优势和 Critic 目标，按多轮小批量做反向传播和更新 |

## Isaac Gym 大狗单木桥

在工程根目录的 PowerShell 运行。脚本使用本机 WSL 环境和无窗口 CPU PhysX。

```powershell
wsl -d Ubuntu-22.04 -- bash train-dog-bridge-gym.sh --seed 46 --scale-alignment-inputs --ramp-narrow-resets --updates 580 --keep-updates 60 70 80 220 320 420 500 540 580
```

运行目录位于 `runs/dog_v11_isaac_bridge`。Isaac Gym 默认用 16 个环境、每轮 256 步、学习率 0.0003、批大小 512、3 个优化轮次、`gamma=0.995` 和 `entropy_coef=0.0005`。桥宽从 0.80 米依次收窄到 0.60、0.48、0.44、0.40 米。最近 48 个完整回合的过桥率达到 80%，且其中过桥并在桥末 1 米保持横移不超过 2.5 cm、偏航不超过 2.5° 的回合占比达到 65%，才保存该档 `stage_<宽度>m.pt` 并晋级。桥宽随碰撞体更新，写入 `obs[:, 43]`。使用 `--bridge-width 0.40` 可固定桥宽。`--resume` 接受同一差速动作版本的检查点。

开局从预沉降的站姿重置。训练回合随机采样 ±6 cm 横移和 ±5° 偏航。任意轮心在桥段横向越界，或低于桥面加 4.5 cm，都会结束回合并计为跌落。策略的四个轮动作依次控制共同前进、左右差速、右侧前后轮微调和左侧前后轮微调。日志中的五项奖励为 `reward_progress`、`reward_shaping`、`reward_center`、`reward_posture` 和 `reward_terminal`，依次记录正向对齐进度、回正势差、居中和偏航阻尼、轮缘裕度和姿态对称、终止奖惩。

Isaac Gym 日志还记录 `window_success_rate`、`window_aligned_success_rate`、`entered`、`entry_rate`、`low_height_timeouts`（终帧机身距台面低于 0.225 m 的超时数）与 `timeout_final_x_m`（超时回合的平均终帧 x）。`--scale-alignment-inputs` 把策略与价值网络的横移、偏航相关姿态分量和偏航率输入乘以与奖励尺度对应的系数。检查点记录这个选项，训练恢复和探针会读取它。

`--correlate-narrow-hips` 在 0.40 m 档让四个髋关节的探索噪声按左右镜像相关，保留每个动作的边际标准差和 Actor 的确定性输出。其他档位沿用独立探索。

`--ramp-narrow-resets` 在 0.40 m 档逐步扩大训练重置扰动，从 ±4 mm、±0.7° 恢复到 ±6 cm、±5°。每次扩大范围使用相同的 48 回合双门槛，并清空两项统计。最终档的备份检查点在原训练扰动范围内判定。G2 探针始终使用规定的五个起点和独立的 64 次 ±5 cm、±4° 随机重置。

在 Isaac Gym 环境中运行 `python -m rc2027_bridge_ppo.probe_alignment g0 --seed 46 --scale-alignment-inputs` 可做未训练验收。宽桥试跑用 `g1 --checkpoint <文件>`，0.40 m 窄桥仿真用 `g2 --checkpoint <文件>`，加 `--out <文件.json>` 保存报告。加 `--backend mujoco` 可将同一检查点放入 MuJoCo 闭链动力学环境中执行 Sim2Sim 验收。窄桥报告同时记录相对桥中线的最大轮心包络，以及四轮轮心投影到机身横向轴后的最大半轮距。

## 大狗 V1.1 三维训练

解压后，在包含 `rc2027_bridge_ppo` 文件夹的目录运行。三维入口需要 PyTorch 和 MuJoCo，随包附有大狗 MJCF 与网格文件。验证环境为 Python 3.8、PyTorch 2.3.1 和 MuJoCo 3.2.3。

```sh
python -m pip install torch mujoco
python -m rc2027_bridge_ppo.train --env dog-v11 --num-envs 8 --steps 64 --epochs 2 --batch-size 128 --lr 0.0003 --updates 8 --out runs/dog_v11_bridge
```

本机项目根目录可以用已有的 WSL 环境运行同一次短训。

```powershell
wsl -d Ubuntu-22.04 -- ./.envs/unitree-rl/bin/python -m rc2027_bridge_ppo.train --env dog-v11 --num-envs 8 --steps 64 --epochs 2 --batch-size 128 --lr 0.0003 --updates 8 --out runs/dog_v11_bridge
```

场地按单木桥碰撞体的尺寸建成 **长 3 米、宽 0.4 米、高 0.1 米**的桥面，两端各有平台。桥的纵向是世界 x 轴。选填 `--bridge-width 0.65` 可在宽桥上做预训练，之后续训时省略该参数即可回到 0.4 米。MuJoCo 的仿真计算在 CPU 上运行。

每步将 16 个策略动作映射为 12 个髋、大腿和曲柄的位置指令，以及 4 个轮子的差速速度指令（与 Isaac Gym 的共同前进、左右差速及前后轮微调保持一致）。小腿和连杆沿用导出模型的联动约束。环境以预沉降并回正的参考站姿重置，默认随机采样 ±6 cm 横移与 ±5° 偏航，使用与轮轴对齐的圆柱作为轮子碰撞体，保留预览模型的轮半径、闭链约束和轮力矩上限。44 维观测与 Isaac Gym 对齐（包含世界系机身角速度、桥坐标、机身姿态、关节状态及桥宽），并使用同一套五项对齐奖励与轮心越界判定。视觉和实机状态估计留待后续接入。

地面触碰、躯干碰桥、轮心越界或下坠、失去直立姿态等情况计入跌落。经过桥段并进入桥后的终点区域计为成功。回合上限为 600 个控制步（12 秒）。日志中的成功率来自当前训练策略。短训用于检查仿真、奖励和 PPO，正式效果以更长时间训练后的过桥成功率为准。

保存三维策略后，可使用同一个环境继续训练。

```sh
python -m rc2027_bridge_ppo.train --env dog-v11 --resume runs/dog_v11_bridge/YOUR_RUN/latest.pt --num-envs 8 --updates 100 --lr 0.0003 --out runs/dog_v11_bridge
```

## 二维示例

在包含 `rc2027_bridge_ppo` 文件夹的目录运行。需要 Python 3.8 或更高版本和 PyTorch，已在 PyTorch 2.3.1 CPU 上测试。

```sh
python -m rc2027_bridge_ppo.train --updates 30 --seed 42
```

本机也可以在项目根目录的 PowerShell 使用现有的 WSL 环境。

```powershell
wsl -d Ubuntu-22.04 -- ./.envs/unitree-rl/bin/python -m rc2027_bridge_ppo.train --updates 30
```

默认示例训练一个二维点沿桥面运动，策略输入为桥坐标，输出为两个方向的运动指令。它用真实的 `bridge_reward`、GAE 和 `ppo_update` 验证训练流程。自研大狗的动力学、视觉和 16 维动作需要由机器人环境提供。

每轮终端输出已结束回合的成功、跌落和超时次数。程序启动时打印本次目录（默认在 `runs/` 下）。`metrics.csv` 每轮刷新，可用 Excel 打开。各轮回合数可以不同，汇总多轮成功率应使用总成功数除以总结束数。

| 想知道什么 | 看哪一列 |
|---|---|
| 能否过桥 | `episodes`、`success_rate`、`fall_rate`、`timeouts`。本轮没有回合结束时，比例留空。 |
| 哪一项影响得分 | `reward_progress`、`reward_center`、`reward_success`、`reward_fall` 是每个控制步的平均贡献，加起来等于 `reward_mean`。 |
| 一次尝试总共得多少分 | `episode_return` 是本轮结束的回合平均总分，会计入跨轮的前半段。 |
| 策略更新了多少 | `approx_kl` 衡量新旧动作分布的差异，`clip_fraction` 是概率比超出裁剪区间的比例，`grad_norm` 是裁剪前的梯度范数。 |

`config.json` 保存本轮训练设置。默认每 10 轮及结束时写入 `latest.pt`，可通过 `--save-every` 调整。续训时指定自己保存的检查点，例如：

```sh
python -m rc2027_bridge_ppo.train --resume runs/YOUR_RUN/latest.pt --updates 20
```

续训恢复网络、优化器状态和累计步数，重新开始环境回合，并把接下来的 20 轮写入新目录。学习率和采样参数取本次命令的设置。

## 接学长的训练框架

已有 Transformer 或 16 维动作策略时，训练端可直接使用下方原有函数接口。若使用示例的 MLP 训练器，可用 `--env 模块名:工厂名` 加载自己的环境。工厂接收 `(num_envs, device)`，返回具有 `obs_dim`、`action_dim` 的并行环境。`observe()` 返回浮点张量 `[N, obs_dim]`，`step(action)` 接收 `[N, action_dim]`，返回每个环境的 `奖励、成功、跌落、超时、分项奖励字典`。三个布尔标志互斥，字典的键在整个运行中固定，值形状均为 `[N]`。所有张量位于指定设备。训练器读取终止帧后调用 `reset(mask)`，由环境重置掩码选中的回合。

## PPO 与奖励函数的输入

1. 每次 PPO 更新前，用同一版本的当前策略采集 T 步和 N 个并行环境。将采样动作、它在当时策略下的联合 log probability、当前价值、下一状态价值、奖励、`terminated` 和 `truncated` 存入 `Rollout`。
2. 每个环境步调用 `bridge_reward(prev_x, x, y, reached_goal, fallen, reward_cfg)`。坐标单位为米，桥入口为 x=0、桥中线为 y=0，向出口为 x 正方向。用同一回合里重置前的位姿。用 `BridgeRewardConfig` 填写桥长、桥宽及目标区 x 坐标。默认权重和 0.02 s 控制周期是初始配置，后者要与实际采样频率一致。
3. 环境负责判断完整过桥并进入终点区域、跌落或超时。过桥及跌落标志只在对应结束步为真，且传为布尔张量。过桥需要经过桥段并抵达终点，按环境的接触和位置判定，避免绕桥也领到成功奖励。总奖励由前进增量、桥段内横向偏移扣分、成功奖励和跌落扣分组成。函数同时返回四项分数供日志使用。
4. 奖励、价值、旧 log probability、终止及截断张量都是 `[T, N]`，动作是 `[T, N, action_dim]`（大狗为 16）。观测可传单个张量或例如 `{"depth": depth, "proprio": proprio}`，每个张量都以 `[T, N]` 开头。所有张量和模型在同一设备上。若环境自动重置，超时步的 `next_values` 用重置前最后一帧的 Critic 值。成功和跌落属于真正终止。
5. 采集完一批后调用 `metrics = ppo_update(rollout, evaluate_actions, optimizer)`。回调 `evaluate_actions(obs, actions)` 返回三个 `[B]` 张量，依次为给定动作的联合 log probability、价值、策略熵。对普通独立高斯动作，可用 `torch.distributions.Independent(Normal(mean, std), 1)` 得到联合 log probability 和熵。采样和更新时要使用一致的动作分布及坐标，对动作变换也要一致处理概率。回调负责让计入概率的动作对应采样时存下的动作。
6. 记录各项奖励和 PPO loss。优化结束后丢弃旧 rollout，用更新后的策略采集下一批。过桥训练效果用成功率和跌落率衡量。

PPO 论文把裁剪策略目标写成最大化，这里用负号转成优化器最小化的 loss。参考 [PPO 论文](https://arxiv.org/abs/1707.06347) 和 [GAE 论文](https://arxiv.org/abs/1506.02438)。
