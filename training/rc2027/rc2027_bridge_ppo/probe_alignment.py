"""Deterministic alignment and wheel-clearance acceptance probes (Isaac Gym / MuJoCo Sim2Sim)."""

import argparse
import json
from pathlib import Path

import numpy as np


def _load_backend(backend):
    if backend == "isaac":
        import isaacgym  # Import before PyTorch to initialize the Gym bindings.
        from .isaac_bridge import DogBridge
        return DogBridge
    if backend == "mujoco":
        from .mujoco_bridge import DogBridge
        return DogBridge
    raise ValueError(f"unsupported backend: {backend}")


def g2_starts(seed):
    rng = np.random.default_rng(seed)
    return (([0., -.05, .05, 0., 0.], [0., 0., 0., -4., 4.]),
            (rng.uniform(-.05, .05, 64), rng.uniform(-4., 4., 64)))


G2_LIMITS = {"max_half_track_m_on_span": .175,
             "max_abs_y_m_last_meter": .02, "max_abs_yaw_deg_last_meter": 2.}
SPEED28_TARGET_SPEED = 1.6700
SPEED28_FINAL_COHORTS = (("isaac", 46), ("isaac", 73), ("isaac", 101), ("mujoco", 46), ("mujoco", 101))


def g2_passed(fixed_runs, random_runs):
    return (len(fixed_runs) == 5 and len(random_runs) == 64
            and all(run["outcome"] == "success"
                    and all(run[key] is not None and run[key] <= limit
                            for key, limit in G2_LIMITS.items())
                    for run in fixed_runs + random_runs))


def wheel_lateral_projection(yaw, wheel_xy):
    import torch

    wheel_x, wheel_y = torch.from_numpy(wheel_xy).unbind(-1)
    return yaw.cos()[:, None] * wheel_y - yaw.sin()[:, None] * wheel_x


def evaluate(model, width, lateral, yaw_deg, seed, *, measure_half_track=False, env_cls=None,
             wheel_options=None, target_policy=None, record_state=None):
    if env_cls is None:
        env_cls = _load_backend("isaac")
    import torch
    from .dog_config import EPISODE_STEPS, LEGS, STANCE

    count = len(lateral)
    hip_reference = torch.tensor([STANCE[leg][0] for leg in LEGS]) if measure_half_track else None
    env = env_cls(count, "cpu", bridge_width=width, seed=seed, record_wheel_xy=measure_half_track,
                  **(wheel_options or {}))
    active = torch.ones(count, dtype=torch.bool)
    paths = [[] for _ in lateral]
    outcomes = [None] * count
    first_wheel_speed = None
    try:
        with torch.no_grad():
            env.reset(active, lateral_offset=lateral, yaw_rad=np.deg2rad(yaw_deg))
            obs = env.observe()
            if record_state is not None:
                record_state(active, obs, None)
            for step in range(EPISODE_STEPS):
                actions = model.actor(obs)
                if target_policy is None:
                    _, success, fall, timeout, _ = env.step(actions)
                else:
                    _, success, fall, timeout, _ = env.step(actions, targets=target_policy(env, obs, actions))
                obs = env.observe()
                if record_state is not None:
                    record_state(active, obs, env.wheel_xy)
                if step == 0:
                    first_wheel_speed = (obs[:, 39:43] * obs.new_tensor([-10., 10., -10., 10.])).tolist()
                yaw = torch.atan2(obs[:, 6], obs[:, 3])
                values = [obs[:, 0] * env.config.goal_x_m, obs[:, 1] * .5,
                          torch.rad2deg(yaw), obs[:, 2], env.max_wheel_y, actions[:, 12].tanh()]
                if measure_half_track:
                    chassis_lateral = wheel_lateral_projection(yaw, env.wheel_xy)
                    values.append((chassis_lateral.amax(-1) - chassis_lateral.amin(-1)) / 2)
                    values.extend(actions[:, :12:3].tanh().unbind(-1))
                    values.extend((obs[:, 15:27:3] + hip_reference).unbind(-1))
                    base_lateral = yaw.cos() * values[1] - yaw.sin() * values[0]
                    values.extend((chassis_lateral - base_lateral[:, None]).unbind(-1))
                samples = torch.stack(values, dim=-1)
                for i in active.nonzero(as_tuple=True)[0].tolist():
                    paths[i].append(samples[i].tolist())
                    if success[i] or fall[i] or timeout[i]:
                        outcomes[i] = "success" if success[i] else "fall" if fall[i] else "timeout"
                active &= ~(success | fall | timeout)
                if not active.any():
                    break
    finally:
        env.close()

    results = []
    x_tolerance = 1e-6
    for i, samples in enumerate(paths):
        path = np.asarray(samples)
        x, y, yaw, height, wheel_y, fwd_action = path[:, :6].T
        span = (x >= -x_tolerance) & (x <= 3. + x_tolerance)
        last_meter = span & (x >= 2. - x_tolerance)
        to_exit = x <= 3. + x_tolerance
        outside_band = to_exit & ((np.abs(y) > .02) | (np.abs(yaw) > 2.))
        after_last_error = np.flatnonzero(outside_band)[-1] + 1 if outside_band.any() else 0
        settled = after_last_error < len(x) and to_exit[after_last_error]
        result = dict(
            start_y_m=float(lateral[i]), start_yaw_deg=float(yaw_deg[i]),
            outcome=outcomes[i], steps=len(path), final_x_m=x[-1], final_y_m=y[-1],
            final_yaw_deg=yaw[-1], final_z_above_deck_m=height[-1],
            max_x_m=x.max(), first_wheel_forward_rad_s=first_wheel_speed[i],
            settled_x_m=x[after_last_error] if settled else None,
            mean_yaw_deg_last_meter=yaw[last_meter].mean() if last_meter.any() else None,
            max_abs_y_m_last_meter=np.abs(y[last_meter]).max() if last_meter.any() else None,
            max_abs_yaw_deg_last_meter=np.abs(yaw[last_meter]).max() if last_meter.any() else None,
            max_wheel_y_m_on_span=wheel_y[span].max() if span.any() else None,
            mean_forward_action_on_span=fwd_action[span].mean() if span.any() else None)
        if measure_half_track:
            on_span = path[span]
            peak = on_span[on_span[:, 6].argmax()] if span.any() else None
            result.update(
                max_half_track_m_on_span=peak[6] if peak is not None else None,
                max_half_track_x_m=peak[0] if peak is not None else None,
                mean_hip_action_on_span=on_span[:, 7:11].mean(axis=0).tolist() if peak is not None else None,
                hip_action_at_max_half_track=peak[7:11].tolist() if peak is not None else None,
                hip_pos_at_max_half_track=peak[11:15].tolist() if peak is not None else None,
                wheel_lateral_at_max_half_track=peak[15:19].tolist() if peak is not None else None)
        results.append(result)
    return results


def g2_report(results, random_runs):
    from .dog_config import PHYSICS_DT, START_X, SUBSTEPS

    steps = np.array([run["steps"] for run in random_runs if run["outcome"] == "success"])
    random_successes = len(steps)
    times = steps * (PHYSICS_DT * SUBSTEPS)
    speeds = (3.35 - START_X) / times
    wheel_y = [run["max_wheel_y_m_on_span"] for run in random_runs if run["max_wheel_y_m_on_span"] is not None]
    fwd = [run["mean_forward_action_on_span"] for run in random_runs if run["mean_forward_action_on_span"] is not None]
    low_height_timeouts = [sum(run["outcome"] == "timeout" and run["final_z_above_deck_m"] < .225
                               for run in runs) for runs in (results, random_runs)]
    report = dict(random_successes=random_successes, random_episodes=64,
                  random_success_rate=random_successes / 64,
                  random_mean_steps=float(steps.mean()) if random_successes else None,
                  random_mean_time_s=float(times.mean()) if random_successes else None,
                  random_mean_speed_m_s=float(speeds.mean()) if random_successes else None,
                  random_median_speed_m_s=float(np.median(speeds)) if random_successes else None,
                  random_max_wheel_y_p95=float(np.percentile(wheel_y, 95)) if wheel_y else None,
                  random_max_wheel_y_max=max(wheel_y, default=None),
                  random_mean_forward_action_on_span=float(np.mean(fwd)) if fwd else None,
                  random_low_height_timeouts=low_height_timeouts[1],
                  low_height_timeouts=sum(low_height_timeouts), random_runs=random_runs)
    for metric in G2_LIMITS:
        report[metric] = max((run[metric] for run in results + random_runs if run[metric] is not None), default=None)
    worst_runs = (dict(source=source, index=index, **run)
                  for source, runs in (("fixed", results), ("random", random_runs))
                  for index, run in enumerate(runs) if run["max_half_track_m_on_span"] is not None)
    worst = max(worst_runs, key=lambda run: run["max_half_track_m_on_span"], default=None)
    report["worst_half_track_run"] = None if worst is None else {
        key: worst[key] for key in ("source", "index", "start_y_m", "start_yaw_deg",
                                    "max_half_track_x_m", "max_half_track_m_on_span")}
    report.update(passed=g2_passed(results, random_runs) and report["low_height_timeouts"] == 0, runs=results)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("g0", "g1", "g2"))
    parser.add_argument("--backend", choices=("isaac", "mujoco"), default="isaac",
                        help="physics backend for evaluation (use mujoco for Sim2Sim)")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--metrics", type=Path, help="training CSV for the G1 clip fraction")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scale-alignment-inputs", action="store_true",
                        help="use the alignment input scaling for the fresh G0 model")
    parser.add_argument("--out", type=Path, help="write the acceptance report as JSON")
    args = parser.parse_args()
    if (args.checkpoint is None) != (args.phase == "g0"):
        parser.error("G0 uses a fresh model; G1 and G2 require --checkpoint")
    if args.scale_alignment_inputs and args.checkpoint is not None:
        parser.error("G1 and G2 read alignment input scaling from the checkpoint")

    env_cls = _load_backend(args.backend)
    import torch
    from .dog_config import (DIFFERENTIAL_WHEEL_MAPPING, TURN_PRIORITY_WHEEL_MAPPING, WHEEL_SPEED,
                             hip_inward_offset_from_checkpoint,
                             wheel_settings_from_checkpoint)
    from .train import ActorCritic

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    saved = None
    wheel_mapping, max_wheel_speed = DIFFERENTIAL_WHEEL_MAPPING, WHEEL_SPEED
    hip_inward_offset_rad = 0.
    scale_inputs = args.scale_alignment_inputs
    if args.checkpoint:
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        try:
            wheel_mapping, max_wheel_speed = wheel_settings_from_checkpoint(saved)
            hip_inward_offset_rad = hip_inward_offset_from_checkpoint(saved)
        except ValueError as exc:
            parser.error(str(exc))
        if wheel_mapping is None:
            parser.error("the checkpoint must identify its wheel mapping")
        scale_inputs = saved.get("scale_alignment_inputs", False)

    model = ActorCritic(env_cls.obs_dim, env_cls.action_dim, env_cls.initial_policy_std,
                        legacy=saved is not None and "actor.4.weight" not in saved["policy"],
                        scale_alignment_inputs=scale_inputs).eval()
    wheel_options = dict(max_wheel_speed=max_wheel_speed,
                         turn_priority_wheels=wheel_mapping == TURN_PRIORITY_WHEEL_MAPPING,
                         hip_inward_offset_rad=hip_inward_offset_rad)
    width = .40 if args.phase == "g2" else .80
    report = dict(phase=args.phase, backend=args.backend, width_m=width, seed=args.seed,
                  scale_alignment_inputs=scale_inputs, max_wheel_speed_rad_s=max_wheel_speed,
                  wheel_mapping=wheel_mapping)
    if saved is not None:
        model.load_state_dict(saved["policy"])
        report.update(checkpoint=str(args.checkpoint), update=saved["update"],
                      training_width_m=saved["bridge_width_m"])
        if "hip_inward_offset_rad" in saved:
            report["hip_inward_offset_rad"] = hip_inward_offset_rad

    if args.phase == "g0":
        results = evaluate(model, width, [0.], [0.], args.seed, env_cls=env_cls)
        run = results[0]
        passed = (run["outcome"] == "success" and abs(run["final_y_m"]) < .01
                  and abs(run["final_yaw_deg"]) < 1.
                  and min(run["first_wheel_forward_rad_s"]) > 0.)
    else:
        g2 = args.phase == "g2"
        if g2:
            (lateral, yaw), (random_lateral, random_yaw) = g2_starts(args.seed)
        else:
            lateral, yaw = [-.05, .05, 0., 0.], [0., 0., -4., 4.]
        results = evaluate(model, width, lateral, yaw, args.seed,
                           measure_half_track=g2, env_cls=env_cls, wheel_options=wheel_options)
        passed = all(run["outcome"] == "success" for run in results)
        if args.phase == "g1":
            import csv

            clip = None
            metrics_path = args.metrics or args.checkpoint.with_name("metrics.csv")
            if metrics_path.is_file():
                with metrics_path.open(newline="", encoding="utf-8") as stream:
                    clip = next((float(row["clip_fraction"]) for row in csv.DictReader(stream)
                                 if int(row["update"]) == saved["update"]), None)
            report["clip_fraction"] = clip
            passed &= clip is not None and clip < .22 and all(
                run["settled_x_m"] is not None and run["settled_x_m"] <= 1.5 for run in results)
        else:
            random_runs = evaluate(model, width, random_lateral, random_yaw, args.seed,
                                   measure_half_track=True, env_cls=env_cls, wheel_options=wheel_options)
            report.update(g2_report(results, random_runs))
            passed = report["passed"]

    report.update(passed=bool(passed), runs=results)
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.out is not None:
        args.out.write_text(output, encoding="utf-8")
    print(output, end="")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
