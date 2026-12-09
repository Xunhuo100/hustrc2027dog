"""Read-only same-start hip tracking and wheel spacing diagnostics for Phase 0."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from .probe_alignment import _load_backend, wheel_lateral_projection


STARTS = tuple(itertools.product((0., -.05), (0., -4.)))
OFFSETS = (0., .01, .02, .04)
SIGNS = np.array([-1., 1., -1., 1.], dtype=np.float32)
HIP = slice(0, 12, 3)
COMPONENTS = ("asset_geometry", "other_pose", "passive_link_pose", "hip_target", "hip_tracking")


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def put_vector(row, field, vector, legs):
    row.update({f"{field}_{leg}": float(value) for leg, value in zip(legs, vector)})


def measure(backend, backend_cls, model, options, offset, seed):
    import torch
    from .dog_config import EPISODE_STEPS, LEGS, LEG_RANGE, PHYSICS_DT, SUBSTEPS, START_X

    if backend == "isaac":
        from isaacgym import gymapi

        env = backend_cls(len(STARTS), "cpu", bridge_width=.4, seed=seed, record_wheel_xy=True, **options)
        reference = env.reference[env.legs]

        def pose(i):
            world, dog = env.envs[i], env.actors[i]
            base = env.gym.get_actor_rigid_body_states(world, dog, gymapi.STATE_POS)[env.base]["pose"]
            positions = env.gym.get_actor_dof_states(world, dog, gymapi.STATE_POS)["pos"]
            return (np.r_[list(base["p"]), list(base["r"])[-1], list(base["r"])[:3]],
                    positions[env.legs + env.shanks + env.rods].copy())

        def step(action):
            from .dog_config import wheel_speeds_from_actions

            bounded = action.tanh()
            leg = reference + LEG_RANGE * bounded[:, :12].numpy()
            leg[:, HIP] += offset * SIGNS
            if not offset:
                return env.step(action), leg[:, HIP]
            wheel = wheel_speeds_from_actions(bounded[:, 12:],
                                             max_wheel_speed=options["max_wheel_speed"],
                                             turn_priority=options["turn_priority_wheels"])
            shank = torch.from_numpy(leg[:, 2::3])
            return env.step(action, targets=(torch.from_numpy(leg), shank, -shank, wheel)), leg[:, HIP]

    else:
        class HipProbe(backend_cls):
            measured_offset = 0.

            def _controls(self, leg_action, wheel_speeds):
                controls = super()._controls(leg_action, wheel_speeds)
                if self.measured_offset:
                    controls[HIP] = np.clip(
                        controls[HIP] + self.measured_offset * SIGNS,
                        self.ctrl_limits[:12:3, 0], self.ctrl_limits[:12:3, 1])
                return controls

        env = HipProbe(len(STARTS), "cpu", bridge_width=.4, seed=seed, record_wheel_xy=True, **options)
        passive_addresses = [
            env.model.joint(leg + suffix).qposadr[0]
            for suffix in ("_shank_joint", "_rod_joint") for leg in LEGS
        ]
        addresses = np.r_[env.qpos_addresses, passive_addresses]

        def pose(i):
            return env.data[i].qpos[:7].copy(), env.data[i].qpos[addresses].copy()

        def step(action):
            values = env.step(action)
            targets = np.stack([state.ctrl[env.actuator_ids[:12:3]] for state in env.data])
            return values, targets

    rows, states = [], {}
    active = torch.ones(len(STARTS), dtype=torch.bool)
    summary = [dict(backend=backend, hip_offset_rad=offset, start_y_m=y, start_yaw_deg=yaw,
                    outcome=None, steps=None, speed_m_s=None, mean_half_track_mm=None,
                    peak_half_track_mm=None) for y, yaw in STARTS]
    tracks = [[] for _ in STARTS]
    try:
        ys, yaw_degs = zip(*STARTS)
        env.reset(active, lateral_offset=ys, yaw_rad=np.deg2rad(yaw_degs))
        if backend == "mujoco":
            env.measured_offset = offset
        with torch.no_grad():
            for control_step in range(1, EPISODE_STEPS + 1):
                (_, success, fall, timeout, _), targets = step(model.actor(env.observe()))
                obs = env.observe()
                yaw = torch.atan2(obs[:, 6], obs[:, 3])
                x, y = obs[:, 0] * env.config.goal_x_m, obs[:, 1] * .5
                lateral = wheel_lateral_projection(yaw, env.wheel_xy)
                half_track = ((lateral.amax(-1) - lateral.amin(-1)) / 2).numpy()
                lateral -= (yaw.cos() * y - yaw.sin() * x)[:, None]
                for i in active.nonzero(as_tuple=True)[0].tolist():
                    on_span = -1e-6 <= x[i] <= 3. + 1e-6
                    if on_span:
                        tracks[i].append(float(half_track[i]) * 1000.)
                    if not offset:
                        root, joints = pose(i)
                        actual = joints[HIP]
                        row = dict(backend=backend, start_y_m=ys[i], start_yaw_deg=yaw_degs[i],
                                   step=control_step, x_m=float(x[i]), half_track_mm=float(half_track[i])*1000.)
                        put_vector(row, "target_hip_rad", targets[i], LEGS)
                        put_vector(row, "actual_hip_rad", actual, LEGS)
                        put_vector(row, "tracking_error_rad", actual - targets[i], LEGS)
                        put_vector(row, "wheel_lateral_m", lateral[i], LEGS)
                        rows.append(row)
                        states[i, control_step] = (root, joints, targets[i].copy(), row)
                    if success[i] or fall[i] or timeout[i]:
                        summary[i].update(
                            outcome="success" if success[i] else "fall" if fall[i] else "timeout",
                            steps=control_step,
                            speed_m_s=(env.config.goal_x_m - START_X) / (control_step * PHYSICS_DT * SUBSTEPS)
                            if success[i] else None,
                            mean_half_track_mm=float(np.mean(tracks[i])) if tracks[i] else None,
                            peak_half_track_mm=max(tracks[i], default=None))
                active &= ~(success | fall | timeout)
                if not active.any():
                    break
    finally:
        env.close()
    original = (env.model, env.wheel_bodies, addresses) if backend == "mujoco" else None
    return rows, states, summary, original


def attribute(isaac, mujoco, geometry, legs):
    import mujoco as mj

    model, wheels, addresses = geometry
    data = mj.MjData(model)

    def width(root, joints):
        data.qpos[:7] = root
        data.qpos[addresses] = joints
        mj.mj_kinematics(model, data)
        rotation = data.xmat[model.body("base_link").id].reshape(3, 3)
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
        xy = data.xpos[wheels, :2]
        return float(np.ptp(xy[:, 1] * np.cos(yaw) - xy[:, 0] * np.sin(yaw)) * 500.)

    rows = []
    for key in sorted(isaac.keys() & mujoco.keys()):
        root_i, joints_i, target_i, row_i = isaac[key]
        root_m, joints_m, target_m, row_m = mujoco[key]
        if not (0. <= row_i["x_m"] <= 3. and 0. <= row_m["x_m"] <= 3.):
            continue
        joints = joints_i.copy().astype(float)
        same_pose = width(root_i, joints)
        joints[1:12:3] = joints_m[1:12:3]
        joints[2:12:3] = joints_m[2:12:3]
        other_pose = width(root_m, joints)
        joints[12:] = joints_m[12:]
        passive_pose = width(root_m, joints)
        joints[HIP] += target_m - target_i
        target_pose = width(root_m, joints)
        joints[HIP] = joints_m[HIP]
        actual_pose = width(root_m, joints)
        row = dict(start_y_m=row_i["start_y_m"], start_yaw_deg=row_i["start_yaw_deg"],
                   step=key[1], isaac_x_m=row_i["x_m"], mujoco_x_m=row_m["x_m"],
                   isaac_half_track_mm=row_i["half_track_mm"], mujoco_half_track_mm=row_m["half_track_mm"],
                   gap_mm=row_m["half_track_mm"] - row_i["half_track_mm"])
        nodes = (row_i["half_track_mm"], same_pose, other_pose, passive_pose, target_pose, actual_pose)
        row.update({f"{field}_mm": float(delta) for field, delta in zip(COMPONENTS, np.diff(nodes))})
        row["closure_residual_mm"] = row_m["half_track_mm"] - actual_pose
        put_vector(row, "mujoco_minus_isaac_target_hip_rad", target_m - target_i, legs)
        put_vector(row, "mujoco_minus_isaac_tracking_error_rad",
                   (joints_m[HIP] - target_m) - (joints_i[HIP] - target_i), legs)
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=46)
    args = parser.parse_args()
    isaac_cls = _load_backend("isaac")
    mujoco_cls = _load_backend("mujoco")
    import torch
    from .dog_config import LEGS, TURN_PRIORITY_WHEEL_MAPPING, wheel_settings_from_checkpoint
    from .train import ActorCritic

    torch.set_num_threads(1)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    mapping, speed = wheel_settings_from_checkpoint(saved)
    if speed != 28. or mapping != TURN_PRIORITY_WHEEL_MAPPING:
        parser.error("expected a 28 rad/s turn-priority checkpoint")
    model = ActorCritic(isaac_cls.obs_dim, isaac_cls.action_dim, isaac_cls.initial_policy_std,
                        scale_alignment_inputs=saved.get("scale_alignment_inputs", False)).eval()
    model.load_state_dict(saved["policy"])
    args.out.mkdir(parents=True, exist_ok=True)
    opts = dict(max_wheel_speed=speed, turn_priority_wheels=True)
    traces, states, summary = [], {}, []
    for backend, backend_cls in (("isaac", isaac_cls), ("mujoco", mujoco_cls)):
        for offset in OFFSETS:
            trace, state, results, geometry = measure(backend, backend_cls, model, opts, offset, args.seed)
            if not offset:
                states[backend] = state
                traces.extend(trace)
                baseline = results
            for row, base in zip(results, baseline):
                for metric in ("mean_half_track_mm", "peak_half_track_mm", "speed_m_s"):
                    current, reference = row[metric], base[metric]
                    row[f"delta_{metric}"] = current - reference if None not in (current, reference) else None
                row["mean_half_track_reduction_mm_per_rad"] = (
                    -row["delta_mean_half_track_mm"] / offset
                    if offset and row["delta_mean_half_track_mm"] is not None else None)
            summary.extend(results)
    attributed = attribute(states["isaac"], states["mujoco"], geometry, LEGS)
    save_csv(args.out / "control_step_trace.csv", traces)
    save_csv(args.out / "half_track_attribution.csv", attributed)
    save_csv(args.out / "hip_sensitivity.csv", summary)
    metrics = ("gap_mm", *(f"{name}_mm" for name in COMPONENTS), "closure_residual_mm")
    means = {key: float(np.mean([row[key] for row in attributed])) for key in metrics}
    peaks = [max((row for row in attributed if (row["start_y_m"], row["start_yaw_deg"]) == start),
                 key=lambda row: row["mujoco_half_track_mm"]) for start in STARTS]
    report = dict(checkpoint=str(args.checkpoint), seed=args.seed, hip_order=LEGS,
                  sign_convention="MuJoCo minus Isaac; positive component widens MuJoCo",
                  method="Same-step bridge samples, telescoping MuJoCo forward kinematics: "
                         "same full Isaac pose, other driven joints and base pose, passive links, "
                         "difference in commanded hips, difference in hip tracking.",
                  common_span_samples=len(attributed), mean_attribution_mm=means,
                  peak_mujoco_by_start=peaks, sensitivity=summary)
    (args.out / "cross_backend_diagnostics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
