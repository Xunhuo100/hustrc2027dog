"""PPO-Clip for batched, on-policy rollouts. Requires only PyTorch."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Tuple, Union

import torch
from torch import Tensor
from torch.nn import functional as F


Observations = Union[Tensor, Mapping[str, Tensor]]
# For each sample: joint action log probability, value, joint action entropy.
EvaluateActions = Callable[[Observations, Tensor], Tuple[Tensor, Tensor, Tensor]]


@dataclass
class Rollout:
    """Leading dimensions [time, env]; all tensors are on the same device.

    Scalar fields have shape [T, N]. Actions are [T, N, action_dim].
    Collect with the current policy before any optimizer steps and store the
    actual sampled actions and their log probabilities. Observations may be
    a dict, and trailing axes (e.g. image or history axes) are preserved.
    On truncation, next_values contain values of the final observations
    before any automatic reset.
    """

    observations: Observations
    actions: Tensor
    old_log_probs: Tensor
    rewards: Tensor
    values: Tensor
    next_values: Tensor
    terminated: Tensor
    truncated: Tensor


@dataclass(frozen=True)
class PPOConfig:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    value_coef: float = 1.0
    entropy_coef: float = 0.01
    epochs: int = 5
    minibatch_size: int = 256
    max_grad_norm: float = 1.0


@torch.no_grad()
def compute_gae(
    rewards: Tensor,
    values: Tensor,
    next_values: Tensor,
    terminated: Tensor,
    truncated: Tensor,
    *,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple[Tensor, Tensor]:
    """Return advantages and critic targets, both [T, N]."""
    if rewards.ndim != 2 or rewards.numel() == 0:
        raise ValueError("rewards must have nonempty shape [T, N]")
    if any(t.shape != rewards.shape for t in (values, next_values, terminated, truncated)):
        raise ValueError("all GAE inputs must have the same [T, N] shape")
    if terminated.dtype != torch.bool or truncated.dtype != torch.bool:
        raise TypeError("terminated and truncated must be bool tensors")

    bootstrap = torch.where(terminated, 0.0, next_values)
    deltas = rewards + gamma * bootstrap - values
    episode_end = terminated | truncated
    advantages = torch.empty_like(deltas)
    carry = torch.zeros_like(deltas[0])
    for t in range(rewards.shape[0] - 1, -1, -1):
        carry = deltas[t] + gamma * gae_lambda * torch.where(episode_end[t], 0.0, carry)
        advantages[t] = carry
    return advantages, advantages + values


@dataclass
class PPOLoss:
    total: Tensor
    policy: Tensor
    value: Tensor
    entropy: Tensor
    clip_fraction: Tensor


def ppo_loss(
    new_log_probs: Tensor,
    old_log_probs: Tensor,
    advantages: Tensor,
    predicted_values: Tensor,
    returns: Tensor,
    entropy: Tensor,
    config: PPOConfig = PPOConfig(),
) -> PPOLoss:
    """Compute the minimization objective on one minibatch of shape [B]."""
    if new_log_probs.ndim != 1 or new_log_probs.numel() == 0:
        raise ValueError("new_log_probs must have nonempty shape [B]")
    other = (old_log_probs, advantages, predicted_values, returns, entropy)
    if any(t.shape != new_log_probs.shape for t in other):
        raise ValueError("each loss input must have the same [B] shape")

    ratio = (new_log_probs - old_log_probs.detach()).exp()
    clipped = ratio.clamp(1 - config.clip_epsilon, 1 + config.clip_epsilon)
    advantages = advantages.detach()
    policy_loss = -torch.minimum(ratio * advantages, clipped * advantages).mean()
    value_loss = F.mse_loss(predicted_values, returns.detach())
    mean_entropy = entropy.mean()
    total = policy_loss + config.value_coef * value_loss - config.entropy_coef * mean_entropy
    clip_fraction = (ratio.detach().sub(1).abs() > config.clip_epsilon).float().mean()
    return PPOLoss(total, policy_loss, value_loss, mean_entropy, clip_fraction)


def ppo_update(
    rollout: Rollout,
    evaluate_actions: EvaluateActions,
    optimizer: torch.optim.Optimizer,
    config: PPOConfig = PPOConfig(),
) -> dict[str, float]:
    """Compute GAE, then update the supplied Actor/Critic on shuffled minibatches."""
    if config.epochs < 1 or config.minibatch_size < 1:
        raise ValueError("epochs and minibatch_size must be positive")
    advantages, returns = compute_gae(
        rollout.rewards,
        rollout.values,
        rollout.next_values,
        rollout.terminated,
        rollout.truncated,
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
    )

    time_env = rollout.rewards.shape

    def flatten(tensor: Tensor) -> Tensor:
        if tensor.shape[:2] != time_env:
            raise ValueError("rollout tensors must start with [T, N]")
        return tensor.detach().flatten(0, 1)

    if rollout.old_log_probs.shape != time_env or rollout.actions.ndim != 3:
        raise ValueError("expected old_log_probs [T, N] and actions [T, N, action_dim]")
    observations = rollout.observations
    if isinstance(observations, Tensor):
        observations = flatten(observations)
    else:
        observations = {key: flatten(value) for key, value in observations.items()}
    actions = flatten(rollout.actions)
    old_log_probs = rollout.old_log_probs.detach().flatten()
    targets = returns.flatten()
    advantages = advantages.flatten()
    if advantages.numel() > 1:
        advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-8)

    parameters = [param for group in optimizer.param_groups for param in group["params"]]
    metrics = torch.zeros(7, device=advantages.device, dtype=torch.float32)
    sample_count = advantages.numel()
    for _ in range(config.epochs):
        permutation = torch.randperm(sample_count, device=advantages.device)
        for indices in permutation.split(config.minibatch_size):
            if isinstance(observations, Tensor):
                batch_obs = observations[indices]
            else:
                batch_obs = {key: value[indices] for key, value in observations.items()}
            log_probs, values, entropy = evaluate_actions(batch_obs, actions[indices])
            loss = ppo_loss(
                log_probs, old_log_probs[indices], advantages[indices],
                values, targets[indices], entropy, config,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.total.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                parameters, config.max_grad_norm, error_if_nonfinite=True,
            )
            optimizer.step()
            log_ratio = log_probs.detach() - old_log_probs[indices]
            approx_kl = (log_ratio.expm1() - log_ratio).mean()
            metrics += torch.stack((
                loss.total.detach(), loss.policy.detach(), loss.value.detach(),
                loss.entropy.detach(), loss.clip_fraction, approx_kl, grad_norm.detach(),
            )) * indices.numel()

    keys = ("loss", "policy_loss", "value_loss", "entropy", "clip_fraction",
            "approx_kl", "grad_norm")
    averages = (metrics / (config.epochs * sample_count)).tolist()
    return dict(zip(keys, averages))
