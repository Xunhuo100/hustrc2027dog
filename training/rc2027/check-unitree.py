"""检查依赖、框架导入以及 CPU PhysX 的基本运行；不训练策略。"""
import importlib.metadata
import sys

import isaacgym
from isaacgym import gymapi
import torch
import mujoco
from legged_gym.envs import task_registry
from legged_gym.utils import get_args

print("Python:", sys.version.split()[0])
for name in ("isaacgym", "torch", "numpy", "mujoco", "rsl_rl", "unitree_rl_gym"):
    print(name + ":", importlib.metadata.version(name))
print("Registered tasks:", sorted(task_registry.task_classes))
assert torch.isfinite(torch.ones(2, 2) @ torch.ones(2, 2)).all()

gym = gymapi.acquire_gym()
params = gymapi.SimParams()
params.dt = 1.0 / 60.0
params.use_gpu_pipeline = False
params.physx.use_gpu = False
sim = gym.create_sim(0, -1, gymapi.SIM_PHYSX, params)
if sim is None:
    raise RuntimeError("CPU PhysX simulation creation failed")
try:
    gym.add_ground(sim, gymapi.PlaneParams())
    gym.prepare_sim(sim)
    gym.simulate(sim)
    gym.fetch_results(sim, True)
    print("CPU PhysX step: OK")
finally:
    gym.destroy_sim(sim)

# 只创建两台机器人并执行一步，不构建 PPO、不训练或保存策略。
sys.argv = [sys.argv[0], "--headless", "--sim_device=cpu", "--rl_device=cpu", "--num_envs=2"]
args = get_args()
for task in ("go2", "go2w"):
    cfg, _ = task_registry.get_cfgs(task)
    cfg.terrain.mesh_type = "plane"
    env, _ = task_registry.make_env(task, args=args, env_cfg=cfg)
    try:
        obs, *_ = env.step(torch.zeros((env.num_envs, env.num_actions), device=env.device))
        assert obs.shape == (2, env.num_obs)
        assert torch.isfinite(obs).all()
        print(task + " environment step: OK; observation shape:", tuple(obs.shape))
    finally:
        gym.destroy_sim(env.sim)
print("Environment check: OK")
