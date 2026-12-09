"""CPU/GPU tensor environment for checking PPO and reward feedback.

Point motion on a straight bridge. No robot dynamics or visual observations.
"""

import torch

from .bridge_reward import BridgeRewardConfig, bridge_reward


class BridgeDemo:
    obs_dim = 2
    action_dim = 2

    def __init__(self, num_envs, device):
        self.config = BridgeRewardConfig(1.0, 0.4, 1.05, dt_s=0.1)
        self.position = torch.zeros(num_envs, 2, device=device)
        self.age = torch.zeros(num_envs, dtype=torch.long, device=device)

    def observe(self):
        return self.position.clone()

    def reset(self, mask):
        self.position[mask] = 0
        self.age[mask] = 0

    def step(self, action):
        # The env bounds the sampled command. PPO stores the raw Gaussian action.
        previous_x = self.position[:, 0].clone()
        self.position += action.tanh() * self.config.dt_s
        self.age += 1
        x, y = self.position.unbind(-1)
        fallen = (y.abs() > self.config.bridge_width_m / 2) | (x < -0.2)
        success = (x >= self.config.goal_x_m) & ~fallen
        timeout = (self.age >= 64) & ~(success | fallen)
        reward, terms = bridge_reward(previous_x, x, y, success, fallen, self.config)
        return reward, success, fallen, timeout, terms
