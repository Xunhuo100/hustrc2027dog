"""Per-step rewards for a straight narrow bridge in bridge-local coordinates."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class BridgeRewardConfig:
    bridge_length_m: float
    bridge_width_m: float
    goal_x_m: float
    dt_s: float = 0.02
    progress_per_m: float = 1.0
    center_cost_per_s: float = 0.25
    success_bonus: float = 5.0
    fall_penalty: float = 5.0

    def __post_init__(self) -> None:
        if min(self.bridge_length_m, self.bridge_width_m, self.dt_s) <= 0:
            raise ValueError("bridge dimensions and dt_s must be positive")
        if self.goal_x_m < self.bridge_length_m:
            raise ValueError("goal_x_m must be at or beyond the bridge exit")
        if min(self.progress_per_m, self.center_cost_per_s, self.success_bonus, self.fall_penalty) < 0:
            raise ValueError("reward coefficients and penalty magnitudes must be nonnegative")


@torch.no_grad()
def bridge_reward(
    prev_x: Tensor,
    x: Tensor,
    y: Tensor,
    reached_goal: Tensor,
    fallen: Tensor,
    config: BridgeRewardConfig,
    *,
    yaw: Tensor | None = None,
    prev_y: Tensor | None = None,
    prev_yaw: Tensor | None = None,
    yaw_rate: Tensor | None = None,
    max_wheel_y: Tensor | None = None,
    leg_action: Tensor | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Return per-environment reward and its weighted components.

    All inputs share a batch shape. Coordinates are in meters. The bridge
    starts at x=0 and ends at x=bridge_length_m, with centerline y=0.
    Measure x and y from the same body reference before the reset. Pass
    reached_goal and fallen as bool flags for the step that ends the episode.
    The environment decides success and fall using its geometry and contacts.
    Pass the previous pose, yaw rate, wheel envelope, and transformed leg
    actions together to use the five-term Isaac Gym reward.
    """
    if any(t.shape != x.shape for t in (prev_x, y, reached_goal, fallen)):
        raise ValueError("all bridge reward inputs must share a batch shape")
    if reached_goal.dtype != torch.bool or fallen.dtype != torch.bool:
        raise TypeError("reached_goal and fallen must be bool tensors")

    aligned_inputs = (prev_y, prev_yaw, yaw_rate, max_wheel_y, leg_action)
    if any(t is not None for t in aligned_inputs):
        if yaw is None or any(t is None for t in aligned_inputs):
            raise ValueError("the five-term bridge reward requires all alignment inputs")
        if any(t.shape != x.shape for t in (yaw, prev_y, prev_yaw, yaw_rate, max_wheel_y)):
            raise ValueError("all alignment state inputs must share the bridge reward batch shape")
        if leg_action.shape != x.shape + (12,):
            raise ValueError("leg_action must have 12 actions per environment")

        y_error = (y / .04).square()
        yaw_error = (yaw / .05).square()
        alignment = (-y_error - yaw_error).exp()
        prev_alignment = (-(prev_y / .04).square() - (prev_yaw / .05).square()).exp()
        delta_x = x - prev_x
        weighted_delta = torch.where(delta_x > 0, delta_x * alignment, delta_x)
        progress = config.progress_per_m * torch.where(fallen, 0., weighted_delta)
        shaping = torch.where(fallen, 0., .8 * (.995 * alignment - prev_alignment))
        center = -config.center_cost_per_s * config.dt_s * (
            y_error + yaw_error + .15 * (yaw_rate / .5).square())

        edge_error = (max_wheel_y - (config.bridge_width_m / 2 - .028)).clamp_min(0.)
        edge_error = torch.where(x >= -.30, edge_error, 0.)
        right_front, left_front, right_rear, left_rear = leg_action[..., ::3].unbind(-1)
        thigh_crank = leg_action.reshape(x.shape + (4, 3))[..., 1:]
        symmetry = ((right_front + left_front).square() + (right_rear + left_rear).square()
                    + (right_front - right_rear).square() + (left_front - left_rear).square()
                    + .5 * thigh_crank.square().sum(dim=(-1, -2)))
        posture = -config.dt_s * (1.5 * (edge_error / .02).square() + .10 * symmetry)
        terminal = ((config.success_bonus + 3. * alignment) * (reached_goal & ~fallen)
                    - config.fall_penalty * fallen)
        terms = dict(progress=progress, shaping=shaping, center=center,
                     posture=posture, terminal=terminal)
        return sum(terms.values()), terms

    delta_x = x.clamp_max(config.goal_x_m) - prev_x.clamp_max(config.goal_x_m)
    offset = y / (config.bridge_width_m / 2)
    if yaw is None:
        on_span = (x >= 0) & (x <= config.bridge_length_m)
        offset = torch.where(on_span, offset, 0.0)
    else:
        if yaw.shape != x.shape:
            raise ValueError("yaw must share the bridge reward batch shape")
        alignment = (-(y / 0.10).square() - (yaw / 0.12).square()).exp()
        delta_x = torch.where(delta_x > 0, delta_x * alignment, delta_x)
    progress = config.progress_per_m * torch.where(fallen, 0.0, delta_x)

    center = -config.center_cost_per_s * config.dt_s * offset.square()

    success = config.success_bonus * (reached_goal & ~fallen).to(x.dtype)
    fall = -config.fall_penalty * fallen.to(x.dtype)
    terms = {"progress": progress, "center": center, "success": success, "fall": fall}
    return progress + center + success + fall, terms
