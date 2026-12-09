"""官方 Go2 的模型预览：固定机身、CPU 仿真，不加载或训练策略。"""
import sys
import time

import isaacgym
import torch
from legged_gym.envs import task_registry
from legged_gym.utils import get_args

sys.argv = [sys.argv[0], "--sim_device=cpu", "--rl_device=cpu", "--pipeline=cpu", "--num_envs=1"]
args = get_args()
cfg, _ = task_registry.get_cfgs("go2")
cfg.terrain.mesh_type = "plane"
cfg.asset.fix_base_link = True
cfg.domain_rand.push_robots = False
cfg.domain_rand.randomize_friction = False
cfg.viewer.pos = [1.8, 1.8, 1.2]
cfg.viewer.lookat = [0.0, 0.0, 0.35]
env, _ = task_registry.make_env("go2", args=args, env_cfg=cfg)
print("Official Go2 viewer ready (fixed-base model preview).", flush=True)
try:
    actions = torch.zeros((1, env.num_actions), device=env.device)
    while not env.gym.query_viewer_has_closed(env.viewer):
        env.step(actions)
        time.sleep(env.dt)
finally:
    env.gym.destroy_viewer(env.viewer)
    env.gym.destroy_sim(env.sim)
