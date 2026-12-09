"""Run with python -m rc2027_bridge_ppo.train --help."""

import argparse
from collections import deque
import csv
from dataclasses import asdict, is_dataclass
from datetime import datetime
import importlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Independent, LowRankMultivariateNormal, Normal

from .dog_config import (DIFFERENTIAL_WHEEL_MAPPING, START_X, TRIM_SPEED,
                         TURN_PRIORITY_WHEEL_MAPPING, WHEEL_SPEED, hip_inward_offset_from_checkpoint,
                         validate_wheel_speed,
                         wheel_settings_from_checkpoint)
from .ppo import PPOConfig, Rollout, ppo_update


ISAAC_ENV = "rc2027_bridge_ppo.isaac_bridge:DogBridge"
ISAAC_WHEEL_MAPPING = DIFFERENTIAL_WHEEL_MAPPING
BRIDGE_WIDTHS = (0.80, 0.60, 0.48, 0.44, 0.40)
CURRICULUM_WINDOW = 48
SUCCESS_THRESHOLD = .80
ALIGNED_SUCCESS_THRESHOLD = .65
NARROW_HIP_CORRELATION = .85
NARROW_RESET_BANDS = ((.004, .7), (.012, 1.5), (.025, 2.8), (.04, 4.), (.06, 5.))


class SpeedCurriculum:
    def __init__(self, speeds, wheel_y_limit, saved):
        self.speeds = list(speeds)
        self.wheel_y_limit = wheel_y_limit
        self.stage = saved.get("stage", 0)
        self.completed = saved.get("completed", False)
        self.windows = {name: deque(saved.get(name, []), maxlen=CURRICULUM_WINDOW)
                        for name in ("results", "aligned_results", "max_wheel_y", "low_height_timeouts")}

    @property
    def speed(self):
        return self.speeds[self.stage]

    def record(self, env, done, success, aligned, low_timeouts):
        wheel_y = torch.where(env.entered, env.episode_max_wheel_y_on_span,
                              env.config.bridge_width_m / 2.)
        for window, values in zip(self.windows.values(), (success, aligned, wheel_y, low_timeouts)):
            window.extend(values[done].tolist())

    def summarize(self):
        window = self.windows
        count = len(window["results"])
        return dict(curriculum_episodes=count,
                    window_success_rate=sum(window["results"]) / count if count else None,
                    window_aligned_success_rate=sum(window["aligned_results"]) / count if count else None,
                    window_max_wheel_y_p95=float(np.percentile(window["max_wheel_y"], 95)) if count else None,
                    window_low_height_timeouts=sum(window["low_height_timeouts"]))

    def qualifies(self, summary):
        return (not self.completed and summary["curriculum_episodes"] == CURRICULUM_WINDOW
                and summary["window_success_rate"] >= .95 and summary["window_aligned_success_rate"] >= .75
                and summary["window_max_wheel_y_p95"] <= self.wheel_y_limit
                and summary["window_low_height_timeouts"] == 0)

    def state_dict(self):
        return dict(stage=self.stage, speeds=self.speeds, completed=self.completed,
                    **{name: list(window) for name, window in self.windows.items()})

    def advance(self):
        self.stage += 1
        for window in self.windows.values():
            window.clear()


class AlignmentScaledMLP(nn.Sequential):
    def __init__(self, *layers):
        super().__init__(*layers)
        scale = torch.ones(layers[0].in_features)
        # Convert lateral position, the two yaw-sensitive rotation entries,
        # and yaw rate from the observation units to the reward's error scale.
        scale[[1, 4, 6, 14]] = torch.tensor([12.5, 20., 20., 10.])
        self.register_buffer("input_scale", scale, persistent=False)

    def forward(self, obs):
        return super().forward(obs * self.input_scale)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, action_dim, initial_std=1.0, *,
                 legacy=False, scale_alignment_inputs=False, correlate_narrow_hips=False):
        super().__init__()
        mlp = AlignmentScaledMLP if scale_alignment_inputs else nn.Sequential

        def network(out_dim, output_gain):
            hidden = [nn.Linear(obs_dim, 64), nn.Tanh()]
            if legacy:
                return mlp(*hidden, nn.Linear(64, out_dim))
            hidden.extend((nn.Linear(64, 64), nn.Tanh()))
            output = nn.Linear(64, out_dim)
            for layer in (hidden[0], hidden[2]):
                nn.init.orthogonal_(layer.weight, gain=math.sqrt(2))
                nn.init.zeros_(layer.bias)
            nn.init.orthogonal_(output.weight, gain=output_gain)
            nn.init.zeros_(output.bias)
            return mlp(*hidden, output)

        self.actor = network(action_dim, .01)
        self.critic = network(1, 1.)
        std = torch.as_tensor(initial_std, dtype=torch.float32).expand(action_dim).clone()
        self.log_std = nn.Parameter(std.log())
        hip_pattern = None
        if correlate_narrow_hips:
            hip_pattern = torch.zeros_like(std)
            hip_pattern[[0, 3, 6, 9]] = std.new_tensor([-1., 1., -1., 1.])
        self.register_buffer("hip_pattern", hip_pattern, persistent=False)

    def distribution(self, obs):
        mean = self.actor(obs)
        std = self.log_std.clamp(-5, 2).exp()
        if self.hip_pattern is not None and torch.all(obs[..., 43] == BRIDGE_WIDTHS[-1]):
            # Couple mirrored hip noise in the final stage while preserving each
            # action's marginal standard deviation and the deterministic mean.
            common = std * (NARROW_HIP_CORRELATION ** .5) * self.hip_pattern
            residual = std.square() * (1. - NARROW_HIP_CORRELATION * self.hip_pattern.square())
            return LowRankMultivariateNormal(mean, common.unsqueeze(-1), residual)
        return Independent(Normal(mean, std), 1)

    def evaluate(self, obs, actions):
        dist = self.distribution(obs)
        return dist.log_prob(actions), self.critic(obs).squeeze(-1), dist.entropy()


@torch.no_grad()
def collect(env, model, steps, episode_returns, bridge_results=None, alignment_results=None,
            speed_course=None, dog_env=False):
    """Accumulate completed episode statistics across rollout boundaries."""
    buffer = {name: [] for name in Rollout.__dataclass_fields__}
    totals = {}
    counts = torch.zeros(3, dtype=torch.long, device=episode_returns.device)
    finished_return = torch.zeros((), device=episode_returns.device)
    entry_count = low_timeouts = aligned_count = 0
    timeout_x = 0.
    success_steps = []
    obs = env.observe().detach().clone()
    for _ in range(steps):
        dist = model.distribution(obs)
        actions = dist.sample()
        value = model.critic(obs).squeeze(-1)
        reward, success, fall, timeout, terms = env.step(actions)
        terminal = success | fall
        done = terminal | timeout
        # Read final observations for time-limit bootstrapping before reset.
        next_obs = env.observe().detach().clone()
        transition = Rollout(obs, actions, dist.log_prob(actions), reward, value,
                             model.critic(next_obs).squeeze(-1), terminal, timeout)
        for name in buffer:
            buffer[name].append(getattr(transition, name).detach().clone())
        episode_returns += reward
        finished_return += torch.where(done, episode_returns, 0.).sum()
        episode_returns.masked_fill_(done, 0)
        counts += torch.stack([success.sum(), fall.sum(), timeout.sum()])
        for name, part in terms.items():
            totals[name] = totals.get(name, 0.) + part.sum()
        if done.any():
            if dog_env:
                success_steps.extend(env.age[success.cpu().numpy()].tolist())
            if bridge_results is not None or speed_course is not None:
                aligned = success & ~env.misaligned_last_meter
                low = timeout & (next_obs[:, 2] < .225)
                if speed_course is not None:
                    speed_course.record(env, done, success, aligned, low)
                else:
                    bridge_results.extend(success[done].tolist())
                    alignment_results.extend(aligned[done].tolist())
                aligned_count += aligned.sum().item()
                entry_count += (env.entered & done).sum().item()
                low_timeouts += low.sum().item()
                timeout_x += next_obs[timeout, 0].sum().item() * env.config.goal_x_m
            env.reset(done)
            obs = env.observe().detach().clone()
        else:
            obs = next_obs

    rollout = Rollout(**{key: torch.stack(rows) for key, rows in buffer.items()})
    success, fall, timeout = counts.tolist()
    completed = success + fall + timeout
    feedback = dict(episodes=completed, successes=success, falls=fall, timeouts=timeout,
                    success_rate=success / completed if completed else None,
                    fall_rate=fall / completed if completed else None,
                    episode_return=finished_return.item() / completed if completed else None,
                    reward_mean=rollout.rewards.mean().item())
    feedback.update({"reward_" + key: val.item() / rollout.rewards.numel()
                     for key, val in totals.items()})
    if bridge_results is not None or speed_course is not None:
        feedback.update(bridge_width_m=env.config.bridge_width_m, entered=entry_count,
                        entry_rate=entry_count / completed if completed else None,
                        low_height_timeouts=low_timeouts,
                        timeout_final_x_m=timeout_x / timeout if timeout else None,
                        aligned_successes=aligned_count,
                        aligned_success_rate=aligned_count / completed if completed else None)
    if bridge_results is not None:
        feedback.update(curriculum_episodes=len(bridge_results),
                        window_success_rate=sum(bridge_results) / len(bridge_results) if bridge_results else None,
                        window_aligned_success_rate=(sum(alignment_results) / len(alignment_results)
                                                     if alignment_results else None))
    if dog_env:
        distance = env.config.goal_x_m - START_X
        feedback.update(max_wheel_speed_rad_s=env.max_wheel_speed,
                        window_max_wheel_y_p95=None, window_low_height_timeouts=None,
                        mean_success_steps=float(np.mean(success_steps)) if success_steps else None,
                        mean_success_speed_m_s=(float(np.mean(distance / (np.asarray(success_steps) * env.config.dt_s)))
                                                if success_steps else None))
    if speed_course is not None:
        feedback.update(speed_course.summarize())
    return rollout, feedback


def options():
    parser = argparse.ArgumentParser(description="PPO training with per-update feedback")
    parser.add_argument("--env", default="rc2027_bridge_ppo.demo:BridgeDemo",
                        help="dog-v11, or module:factory called with (num_envs, device)")
    parser.add_argument("--bridge-width", type=float,
                        help="fixed width for dog-v11 or Isaac Gym (omit for Isaac curriculum)")
    parser.add_argument("--model-path", help="override the bundled dog-v11 preview MJCF")
    parser.add_argument("--max-wheel-speed", type=float, help="wheel speed limit in rad/s (default: 12)")
    parser.add_argument("--speed-curriculum", type=float, nargs="+",
                        help="increasing wheel speed limits in rad/s on a fixed Isaac Gym bridge")
    parser.add_argument("--speed-wheel-y-p95", type=float, default=.190,
                        help="maximum p95 episode wheel excursion in meters for speed promotion")
    parser.add_argument("--turn-priority-wheels", action="store_true",
                        help="use fixed steering and trim authority at each wheel speed limit")
    parser.add_argument("--updates", type=int, default=30, help="additional PPO updates")
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--gamma", type=float)
    parser.add_argument("--entropy-coef", type=float)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="runs", help="parent directory for new runs")
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--keep-updates", type=int, nargs="+", default=[],
                        help="also save standalone checkpoints at these update numbers")
    parser.add_argument("--scale-alignment-inputs", action="store_true",
                        help="scale lateral and yaw observations by the reward tolerances")
    parser.add_argument("--correlate-narrow-hips", action="store_true",
                        help="use mirrored hip exploration at 0.40 m in Isaac Gym")
    parser.add_argument("--ramp-narrow-resets", action="store_true",
                        help="gradually increase reset offsets at 0.40 m in the Isaac Gym curriculum")
    parser.add_argument("--resume", help="trusted checkpoint from this trainer")
    args = parser.parse_args()
    isaac = args.env == ISAAC_ENV
    if (args.max_wheel_speed is not None or args.turn_priority_wheels) and args.env not in ("dog-v11", ISAAC_ENV):
        parser.error("wheel speed and mapping options require a dog-v11 environment")
    if args.max_wheel_speed is not None:
        try:
            validate_wheel_speed(args.max_wheel_speed, turn_priority=args.turn_priority_wheels)
        except ValueError as exc:
            parser.error(str(exc))
    if args.speed_curriculum:
        speeds = args.speed_curriculum
        if not isaac or args.bridge_width is None or args.max_wheel_speed is not None:
            parser.error("--speed-curriculum requires a fixed Isaac Gym bridge and excludes --max-wheel-speed")
        if any(not math.isfinite(speed) or speed <= TRIM_SPEED for speed in speeds) or any(
                first >= second for first, second in zip(speeds, speeds[1:])):
            parser.error(f"speed curriculum limits must be finite, strictly increasing, and above {TRIM_SPEED} rad/s")
    if not math.isfinite(args.speed_wheel_y_p95) or args.speed_wheel_y_p95 <= 0:
        parser.error("--speed-wheel-y-p95 must be finite and positive")
    if args.num_envs is None:
        args.num_envs = 16 if isaac else 32
    if args.steps is None:
        args.steps = 256 if isaac else 64
    if args.epochs is None:
        args.epochs = 3 if isaac else 4
    if args.batch_size is None:
        args.batch_size = 512 if isaac else 256
    if args.lr is None:
        args.lr = 3e-4 if isaac else .001
    if args.gamma is None:
        args.gamma = .995 if isaac else PPOConfig.gamma
    if args.entropy_coef is None:
        args.entropy_coef = .0005 if isaac else PPOConfig.entropy_coef
    if min(args.steps, args.num_envs, args.updates, args.epochs, args.batch_size, args.save_every) < 1:
        parser.error("counts must be positive")
    if any(update < 1 for update in args.keep_updates):
        parser.error("--keep-updates must contain positive update numbers")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("learning rate must be finite and positive")
    if not 0 < args.gamma <= 1:
        parser.error("gamma must be in (0, 1]")
    if not math.isfinite(args.entropy_coef) or args.entropy_coef < 0:
        parser.error("entropy coefficient must be finite and nonnegative")
    if args.env not in ("dog-v11", ISAAC_ENV) and args.bridge_width is not None:
        parser.error("--bridge-width requires the MuJoCo or Isaac Gym dog-v11 environment")
    if args.env != "dog-v11" and args.model_path is not None:
        parser.error("--model-path requires --env dog-v11")
    if args.scale_alignment_inputs and args.env not in ("dog-v11", ISAAC_ENV):
        parser.error("--scale-alignment-inputs requires the MuJoCo or Isaac Gym dog-v11 environment")
    if args.correlate_narrow_hips and not isaac:
        parser.error("--correlate-narrow-hips requires the Isaac Gym dog-v11 environment")
    if args.ramp_narrow_resets and (not isaac or args.bridge_width is not None):
        parser.error("--ramp-narrow-resets requires the Isaac Gym bridge curriculum")
    if args.bridge_width is not None and (not math.isfinite(args.bridge_width) or args.bridge_width <= 0):
        parser.error("bridge width must be finite and positive")
    if args.env != "dog-v11" and ":" not in args.env:
        parser.error("--env must be dog-v11 or module:factory")
    return args


def save_checkpoint(path, checkpoint):
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def main():
    args = options()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
    isaac = args.env == ISAAC_ENV
    dog_env = args.env in ("dog-v11", ISAAC_ENV)
    curriculum = isaac and args.bridge_width is None
    state = torch.load(args.resume, map_location=device, weights_only=True) if args.resume else None
    wheel_mapping = TURN_PRIORITY_WHEEL_MAPPING if args.turn_priority_wheels else ISAAC_WHEEL_MAPPING
    max_wheel_speed = args.max_wheel_speed
    saved_speed_course = state.get("speed_curriculum", {}) if state is not None else {}
    if saved_speed_course and (list(args.speed_curriculum or []) != saved_speed_course["speeds"]
                               or args.bridge_width != state["bridge_width_m"]):
        raise ValueError("resume the speed curriculum with the checkpoint's bridge width and speed schedule")
    speed_course = (SpeedCurriculum(args.speed_curriculum, args.speed_wheel_y_p95, saved_speed_course)
                    if args.speed_curriculum else None)
    if state is not None and dog_env:
        saved_mapping, saved_speed = wheel_settings_from_checkpoint(state)
        if saved_mapping not in (ISAAC_WHEEL_MAPPING, wheel_mapping):
            raise ValueError(f"cannot resume {saved_mapping!r} wheel mapping as {wheel_mapping!r}")
        if max_wheel_speed is None:
            max_wheel_speed = saved_speed
        saved_scaling = state.get("scale_alignment_inputs", False)
        if args.scale_alignment_inputs and not saved_scaling:
            raise ValueError("start a new run to change alignment input scaling")
        args.scale_alignment_inputs = saved_scaling
    if state is not None and isaac:
        saved_correlation = state.get("correlate_narrow_hips", False)
        if args.correlate_narrow_hips and not saved_correlation:
            raise ValueError("start a new run to change narrow hip exploration")
        args.correlate_narrow_hips = saved_correlation
        saved_reset_ramp = state.get("ramp_narrow_resets", False)
        if args.ramp_narrow_resets and not saved_reset_ramp:
            raise ValueError("start a new run to change the narrow reset schedule")
        if saved_reset_ramp and not curriculum and speed_course is None:
            raise ValueError("resume the narrow reset schedule as part of the bridge curriculum")
        args.ramp_narrow_resets = saved_reset_ramp and curriculum
    if speed_course is not None:
        max_wheel_speed = speed_course.speed
    if max_wheel_speed is None:
        max_wheel_speed = WHEEL_SPEED
    wheel_options = dict(max_wheel_speed=max_wheel_speed, turn_priority_wheels=args.turn_priority_wheels)
    offset_settings = {}
    if dog_env and state is not None and "hip_inward_offset_rad" in state:
        offset_settings["hip_inward_offset_rad"] = hip_inward_offset_from_checkpoint(state)
        wheel_options.update(offset_settings)
    saved_curriculum = state.get("curriculum", {}) if state is not None and curriculum else {}
    stage = saved_curriculum.get("stage", 0)
    reset_level = saved_curriculum.get("narrow_reset_level", 0)
    bridge_results = (deque(saved_curriculum.get("results", []), maxlen=CURRICULUM_WINDOW)
                      if isaac and speed_course is None else None)
    alignment_results = (deque(saved_curriculum.get("aligned_results", []), maxlen=CURRICULUM_WINDOW)
                         if bridge_results is not None else None)
    if args.env == "dog-v11":
        from .mujoco_bridge import DEFAULT_MODEL, DogBridge

        env = DogBridge(args.num_envs, device, model_path=args.model_path or DEFAULT_MODEL,
                        bridge_width=0.4 if args.bridge_width is None else args.bridge_width,
                        seed=args.seed, **wheel_options)
    elif isaac:
        from .isaac_bridge import DogBridge

        width = BRIDGE_WIDTHS[stage] if curriculum else args.bridge_width
        env = DogBridge(args.num_envs, device, bridge_width=width, seed=args.seed + stage, **wheel_options)
        if args.ramp_narrow_resets and stage == len(BRIDGE_WIDTHS) - 1:
            env.reset_band = NARROW_RESET_BANDS[reset_level]
    else:
        module, factory = args.env.rsplit(":", 1)
        env = getattr(importlib.import_module(module), factory)(args.num_envs, device)
    initial_std = getattr(env, "initial_policy_std", 1.0)
    legacy = state is not None and "actor.4.weight" not in state["policy"]
    model = ActorCritic(env.obs_dim, env.action_dim, initial_std, legacy=legacy,
                        scale_alignment_inputs=args.scale_alignment_inputs,
                        correlate_narrow_hips=args.correlate_narrow_hips).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    config = PPOConfig(gamma=args.gamma, gae_lambda=.95, entropy_coef=args.entropy_coef,
                       epochs=args.epochs, minibatch_size=args.batch_size, max_grad_norm=1.)
    signature = (args.env, env.obs_dim, env.action_dim)
    start_update = env_steps = 0
    if state is not None:
        if tuple(state["signature"]) != signature:
            raise ValueError("checkpoint environment or dimensions do not match")
        model.load_state_dict(state["policy"])
        optimizer.load_state_dict(state["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = args.lr
        start_update, env_steps = state["update"], state["env_steps"]
    if isaac:
        noise_limit = torch.tensor(initial_std, device=device).log()

        @torch.no_grad()
        def cap_noise(*_):
            model.log_std.clamp_(min=-5., max=None)
            model.log_std.copy_(torch.minimum(model.log_std, noise_limit))

        cap_noise()
        optimizer.register_step_post_hook(cap_noise)

    folder = Path(args.out) / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True, exist_ok=False)
    print("Environment: {} | output: {}".format(args.env, folder.resolve()), flush=True)
    settings = dict(vars(args), ppo=asdict(config), obs_dim=env.obs_dim, action_dim=env.action_dim,
                    initial_policy_std=initial_std)
    if args.env == "dog-v11":
        settings["model_path"] = env.model_path
    if curriculum:
        settings["curriculum"] = dict(widths_m=BRIDGE_WIDTHS, window_episodes=CURRICULUM_WINDOW,
                                      success_threshold=SUCCESS_THRESHOLD,
                                      aligned_success_threshold=ALIGNED_SUCCESS_THRESHOLD,
                                      start_stage=stage)
        if args.ramp_narrow_resets:
            settings["curriculum"]["narrow_reset_bands"] = NARROW_RESET_BANDS
    if dog_env:
        settings.update(wheel_mapping=wheel_mapping, max_wheel_speed_rad_s=max_wheel_speed, **offset_settings)
    if is_dataclass(getattr(env, "config", None)):
        settings["environment_config"] = asdict(env.config)
    (folder / "config.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    returns = torch.zeros(args.num_envs, device=device)
    reset_all = torch.ones_like(returns, dtype=torch.bool)
    env.reset(reset_all)
    with (folder / "metrics.csv").open("x", newline="", encoding="utf-8") as log:
        writer = None
        for index in range(1, args.updates + 1):
            batch, summary = collect(env, model, args.steps, returns, bridge_results, alignment_results,
                                     speed_course, dog_env)
            qualified = (curriculum and summary["curriculum_episodes"] == CURRICULUM_WINDOW
                         and summary["window_success_rate"] >= SUCCESS_THRESHOLD
                         and summary["window_aligned_success_rate"] >= ALIGNED_SUCCESS_THRESHOLD)
            if args.ramp_narrow_resets:
                lateral_band, yaw_band = env.reset_band
                summary.update(reset_lateral_band_m=lateral_band, reset_yaw_band_deg=yaw_band,
                               reset_band_completed_episodes=summary["curriculum_episodes"])
                if stage == len(BRIDGE_WIDTHS) - 1 and reset_level + 1 < len(NARROW_RESET_BANDS):
                    if qualified:
                        reset_level += 1
                        env.reset_band = NARROW_RESET_BANDS[reset_level]
                        bridge_results.clear()
                        alignment_results.clear()
                        env.reset(reset_all)
                        returns.zero_()
                        next_lateral, next_yaw = env.reset_band
                        print(f"Narrow reset band widened to +/-{next_lateral:.3f} m "
                              f"and +/-{next_yaw:.1f} deg", flush=True)
                    # The stage checkpoint qualifies under the original reset range.
                    summary["curriculum_episodes"] = 0
                    qualified = False
            metrics = ppo_update(batch, model.evaluate, optimizer, config)
            update = start_update + index
            env_steps += batch.rewards.numel()
            row = dict(update=update, env_steps=env_steps, **summary, **metrics)
            if writer is None:
                writer = csv.DictWriter(log, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            log.flush()
            rate = summary["success_rate"]
            rate_text = "n/a" if rate is None else format(rate, ".1%")
            print("update {:4} | episodes {} (success {}, fall {}, timeout {}) | "
                  "success rate {} | reward/step {:+.4f} | loss {:.4f} | clip {:.1%}".format(
                      update, summary["episodes"], summary["successes"], summary["falls"],
                      summary["timeouts"], rate_text, summary["reward_mean"], metrics["loss"],
                      metrics["clip_fraction"]), flush=True)
            advance = qualified and stage + 1 < len(BRIDGE_WIDTHS)
            stage_path = folder / f"stage_{env.config.bridge_width_m:.2f}m.pt" if curriculum else None
            save_stage = qualified and not stage_path.exists()
            save_speed = speed_course is not None and speed_course.qualifies(summary)
            advance_speed = save_speed and speed_course.stage + 1 < len(speed_course.speeds)
            keep_update = update in args.keep_updates
            save_latest = advance or save_speed or index % args.save_every == 0 or index == args.updates
            if save_stage or keep_update or save_latest:
                checkpoint = dict(signature=signature, policy=model.state_dict(),
                                  optimizer=optimizer.state_dict(), update=update, env_steps=env_steps)
                if dog_env:
                    checkpoint.update(wheel_mapping=wheel_mapping,
                                      max_wheel_speed_rad_s=env.max_wheel_speed,
                                      bridge_width_m=env.config.bridge_width_m,
                                      scale_alignment_inputs=args.scale_alignment_inputs,
                                      **offset_settings)
                if isaac:
                    checkpoint.update(correlate_narrow_hips=args.correlate_narrow_hips,
                                      ramp_narrow_resets=args.ramp_narrow_resets)
                if curriculum:
                    checkpoint["curriculum"] = dict(stage=stage, results=list(bridge_results),
                                                    aligned_results=list(alignment_results),
                                                    narrow_reset_level=reset_level)
                if speed_course is not None:
                    if save_speed and not advance_speed:
                        speed_course.completed = True
                    checkpoint["speed_curriculum"] = speed_course.state_dict()
                if save_speed:
                    save_checkpoint(folder / f"speed_{speed_course.speed}rads.pt", checkpoint)
                    print(f"Speed curriculum qualified at {speed_course.speed:g} rad/s", flush=True)
                if save_stage:
                    save_checkpoint(stage_path, checkpoint)
                if keep_update:
                    save_checkpoint(folder / f"update_{update:04d}.pt", checkpoint)
            if advance:
                stage += 1
                env.close()
                env = DogBridge(args.num_envs, device, bridge_width=BRIDGE_WIDTHS[stage],
                                seed=args.seed + stage, **wheel_options)
                if args.ramp_narrow_resets and stage == len(BRIDGE_WIDTHS) - 1:
                    env.reset_band = NARROW_RESET_BANDS[reset_level]
                env.reset(reset_all)
                returns.zero_()
                bridge_results.clear()
                alignment_results.clear()
                checkpoint["curriculum"] = dict(stage=stage, results=[], aligned_results=[],
                                                narrow_reset_level=reset_level)
                checkpoint["bridge_width_m"] = env.config.bridge_width_m
                print(f"Curriculum advanced to {env.config.bridge_width_m:.2f} m", flush=True)
            if advance_speed:
                speed_course.advance()
                env.set_max_wheel_speed(speed_course.speed)
                env.reset(reset_all)
                returns.zero_()
                checkpoint["speed_curriculum"] = speed_course.state_dict()
                checkpoint["max_wheel_speed_rad_s"] = env.max_wheel_speed
                print(f"Speed curriculum advanced to {env.max_wheel_speed:g} rad/s", flush=True)
            if save_latest:
                save_checkpoint(folder / "latest.pt", checkpoint)
    if isaac:
        env.close()


if __name__ == "__main__":
    main()
