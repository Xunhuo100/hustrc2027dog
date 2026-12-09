# RC2027 仿真与训练

本目录包含大狗 V1.1 单木桥 PPO 训练和 Sim2Sim 验收、Go2 障碍赛与转向训练、地图转换工具，以及 Windows 和 WSL 的查看器与启动脚本。以下命令从团队仓库的 `training/rc2027` 目录执行。

## 大狗 V1.1 单木桥

安装 PyTorch 和 MuJoCo。已验证的版本为 PyTorch 2.3.1 和 MuJoCo 3.2.3。MJCF 和 URDF 引用团队仓库 `src/wheel_leg_mujoco/models/hustdog_v11/assets/` 中的网格，运行时请保留仓库目录结构。

```bash
python -m rc2027_bridge_ppo.train --env dog-v11 --num-envs 2 --steps 32 --batch-size 32 --updates 1 --out runs/dog_v11_bridge
python -m rc2027_bridge_ppo.probe_alignment g2 --backend mujoco --checkpoint /path/to/speed_28.0rads.pt --seed 46 --out runs/g2_mujoco_seed46.json
```

第一条用于验证训练入口，并创建 `runs/`。第二条使用已有策略做 0.40 m 桥面的 G2 验收。已训练检查点由团队成员自行提供。另见 [单木桥训练与评估说明](rc2027_bridge_ppo/README.md)。

## Go2 障碍赛与转向训练

安装 Isaac Gym Preview 4、PyTorch 2.3.1 和 RSL-RL 1.0.2。将 RC2027 扩展应用到开发时使用的 Unitree RL Gym 版本。

```bash
git clone https://github.com/unitreerobotics/unitree_rl_gym.git unitree_rl_gym-main
git -C unitree_rl_gym-main checkout 276801e46c5d433564f24658bac64f254b7d2d4b
git -C unitree_rl_gym-main apply ../unitree-registration.patch
cp -R unitree_rl_gym_overlay/. unitree_rl_gym-main/
python -m pip install -e ./unitree_rl_gym-main
python tools/rc2027/run_task.py --mode smoke --headless --num_envs 2 --steps 32
```

地图源文件在 `unitree_rl_gym_overlay/resources/terrains/rc2027/source/`。重建场地需要输入障碍资产及赛规 PDF。运行已导出的场地无需重建。详见 [RC2027 训练使用说明](RC2027训练使用说明.md)。默认 Windows 启动器使用 `Ubuntu-22.04` 和工作目录中的本地虚拟环境。历史 Go2/Go2W 演示另需原推理权重和模型预览资源，脚本中的路径给出了预期位置。
