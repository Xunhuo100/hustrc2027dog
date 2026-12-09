"""Export Dog V1.1 actuator targets and verify the saved module in simulation."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Tuple

import isaacgym  # Gym must initialize before PyTorch.
import torch
from torch import nn

from .dog_config import (DECK_Z, LEG_JOINTS, LEG_RANGE, LEGS, PHYSICS_DT, STANCE, SUBSTEPS,
                         TRIM_SPEED, TURN_PRIORITY_WHEEL_MAPPING, TURN_SPEED, WHEEL_DIRECTIONS,
                         WHEEL_JOINTS, apply_hip_inward_offset, hip_inward_offset_from_checkpoint,
                         map_wheel_speeds, wheel_settings_from_checkpoint,
                         wheel_speeds_from_actions)
from .isaac_bridge import DogBridge
from .probe_alignment import SPEED28_FINAL_COHORTS, SPEED28_TARGET_SPEED, _load_backend, evaluate, g2_report, g2_starts
from .train import ActorCritic, ISAAC_ENV


class ExportPolicy(nn.Module):
    def __init__(self, actor, max_wheel_speed, turn_priority, hip_inward_offset_rad=0.):
        super().__init__()
        self.actor = nn.Sequential(*actor.children())
        self.max_wheel_speed = max_wheel_speed
        self.turn_priority = turn_priority
        self.hip_inward_offset_rad = hip_inward_offset_rad
        self.leg_range = LEG_RANGE
        self.turn_speed = TURN_SPEED
        self.trim_speed = TRIM_SPEED
        self.register_buffer("input_scale", getattr(actor, "input_scale", torch.ones(DogBridge.obs_dim)))
        self.register_buffer("stance", torch.tensor([STANCE[prefix] for prefix in LEGS]).flatten())
        self.register_buffer("crank_indices", torch.arange(2, len(LEG_JOINTS), 3))
        scale = 1. if turn_priority else max_wheel_speed
        self.register_buffer("direction", torch.tensor([scale * sign for sign in WHEEL_DIRECTIONS]))

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        actions = self.actor(obs * self.input_scale).tanh()
        leg = self.stance + self.leg_range * actions[..., :12]
        leg = apply_hip_inward_offset(leg, self.hip_inward_offset_rad)
        crank = leg.index_select(-1, self.crank_indices)
        wheel = map_wheel_speeds(actions[..., 12:], self.direction, False, self.max_wheel_speed,
                                 self.turn_priority, self.turn_speed, self.trim_speed)
        return leg, crank, -crank, wheel


def interface(checkpoint, checkpoint_sha, width, mapping, max_wheel_speed):
    fields = (
        (0, 3, "x_m/3.35, y_m/0.5, base height above deck in meters"),
        (3, 9, "R00,R01,R02,R10,R11,R12, base-to-bridge rotation matrix"),
        (9, 12, "bridge-frame base linear velocity xyz in m/s times 0.2"),
        (12, 15, "bridge-frame base angular velocity xyz in rad/s times 0.2"),
        (15, 27, "leg position in radians minus stance, in leg_positions order"),
        (27, 43, "leg and wheel velocity rad/s times 0.1, in leg_positions then wheel_velocities order"),
        (43, 44, "bridge width in meters"),
    )
    outputs = (
        ("leg_positions", "rad", LEG_JOINTS),
        ("shank_positions", "rad", tuple(f"{prefix}_shank_joint" for prefix in LEGS)),
        ("rod_positions", "rad", tuple(f"{prefix}_rod_joint" for prefix in LEGS)),
        ("wheel_velocities", "rad/s", WHEEL_JOINTS),
    )
    max_fwd = max_wheel_speed - TRIM_SPEED if mapping == TURN_PRIORITY_WHEEL_MAPPING else .90 * max_wheel_speed
    return dict(checkpoint=checkpoint.name, checkpoint_sha256=checkpoint_sha,
                torch_export_version=str(torch.__version__), bridge_width_m=width,
                policy_interval_s=PHYSICS_DT * SUBSTEPS, wheel_mapping=mapping,
                max_wheel_speed_rad_s=max_wheel_speed, max_forward_wheel_speed_rad_s=max_fwd,
                observation=dict(dtype="float32", shape="(44,) or (batch, 44)",
                                 index_convention="half-open start/end",
                                 bridge_frame=dict(x="toward bridge exit, zero at entrance",
                                                   y="left for a forward-facing robot, zero on centerline", z="up"),
                                 fields=[dict(indices=[start, end], value=value) for start, end, value in fields],
                                 stance_rad=[angle for prefix in LEGS for angle in STANCE[prefix]],
                                 nominal_deck_z_m_in_sim=DECK_Z),
                output_tuple=[dict(name=name, units=units, joints=joints) for name, units, joints in outputs])


def dump_json(data):
    return json.dumps(data, indent=2, allow_nan=False) + "\n"


@torch.no_grad()
def verify(model, deployed, width, wheel_options, seed, *, backend="isaac", full_reports=None):
    env_cls = _load_backend(backend)
    max_errors = [0.] * 4
    target_rows = 0
    checked_unbatched = False

    def compare(actual, expected):
        for i, (found, wanted) in enumerate(zip(actual, expected)):
            error = (found - wanted).abs().max().item()
            if not torch.isfinite(found).all():
                raise RuntimeError("exported policy produced non-finite targets")
            max_errors[i] = max(max_errors[i], error)

    def deployment_targets(env, obs, actions):
        nonlocal target_rows, checked_unbatched
        bounded = actions.tanh()
        reference = env.reference[env.legs] if backend == "isaac" else env.pose_angles
        leg = bounded.new_tensor(reference) + LEG_RANGE * bounded[:, :12]
        leg = apply_hip_inward_offset(leg, env.hip_inward_offset_rad)
        crank = leg[:, 2::3]
        expected = (leg, crank, -crank, wheel_speeds_from_actions(bounded[:, 12:],
                            max_wheel_speed=env.max_wheel_speed, turn_priority=env.turn_priority_wheels))
        actual = deployed(obs)
        compare(actual, expected)
        target_rows += len(obs)
        if not checked_unbatched:
            compare(deployed(obs[0]), tuple(value[0] for value in expected))
            checked_unbatched = True
        return actual

    def record_to(digest):
        def update(active, observation, wheel_xy):
            mask = active.numpy()
            digest.update(mask.tobytes())
            digest.update(observation[active].numpy().tobytes())
            if wheel_xy is not None:
                digest.update(wheel_xy[mask].tobytes())
        return update

    matches, trajectory, native_runs, scripted_runs = [], [], [], []
    full = full_reports is not None
    for lateral, yaw in g2_starts(seed):
        options = dict(env_cls=env_cls, wheel_options=wheel_options, measure_half_track=full)
        native_trace, scripted_trace = hashlib.sha256(), hashlib.sha256()
        python_runs = evaluate(model, width, lateral, yaw, seed,
                               record_state=record_to(native_trace) if full else None, **options)
        deployed_runs = evaluate(model, width, lateral, yaw, seed, target_policy=deployment_targets,
                                 record_state=record_to(scripted_trace) if full else None, **options)
        matches.append(sum((a["outcome"], a["steps"]) == (b["outcome"], b["steps"])
                           for a, b in zip(python_runs, deployed_runs)))
        if full:
            native_runs.append(python_runs)
            scripted_runs.append(deployed_runs)
            trajectory.append(dict(native_sha256=native_trace.hexdigest(), torchscript_sha256=scripted_trace.hexdigest(),
                                   all_observations_and_wheels_bitwise_equal=native_trace.digest() == scripted_trace.digest()))
    report = dict(passed=max(max_errors) < 1e-5 and matches == [5, 64] and checked_unbatched,
                  seed=seed, target_rows_compared=target_rows, unbatched_checked=checked_unbatched,
                  max_abs_target_error=max(max_errors), max_abs_target_errors=max_errors,
                  deterministic_outcomes_and_steps_matched=matches[0], random_outcomes_and_steps_matched=matches[1])
    if full:
        for mode, runs in (("native", native_runs), ("torchscript", scripted_runs)):
            probe = g2_report(*runs)
            probe.update(backend=backend, seed=seed, source=mode, width_m=width,
                         max_wheel_speed_rad_s=wheel_options["max_wheel_speed"],
                         hip_inward_offset_rad=wheel_options["hip_inward_offset_rad"])
            path = full_reports / f"{mode}_{backend}_seed{seed}.json"
            path.write_text(dump_json(probe), encoding="utf-8")
            report[mode + "_g2_report"] = path.name
            report[mode + "_g2_passed"] = probe["passed"]
            report[mode + "_random_mean_speed_m_s"] = probe["random_mean_speed_m_s"]
        report.update(backend=backend, fixed_trajectory=trajectory[0], random_trajectory=trajectory[1])
        report["passed"] &= all(item["all_observations_and_wheels_bitwise_equal"] for item in trajectory)
    return report


def verify_full_speed28(model, deployed, width, wheel_options, output):
    report_dir = output / "cohorts"
    report_dir.mkdir(exist_ok=True)
    cohorts = [verify(model, deployed, width, wheel_options, seed, backend=backend, full_reports=report_dir)
               for backend, seed in SPEED28_FINAL_COHORTS]
    return dict(passed=all(r["passed"] for r in cohorts),
                full_speed28=True, cohorts=cohorts,
                all_cohorts_g2_and_speed_passed=all(
                    r["native_g2_passed"] and r["torchscript_g2_passed"]
                    and r["native_random_mean_speed_m_s"] >= SPEED28_TARGET_SPEED
                    and r["torchscript_random_mean_speed_m_s"] >= SPEED28_TARGET_SPEED for r in cohorts),
                max_abs_target_error=max(r["max_abs_target_error"] for r in cohorts),
                target_rows_compared=sum(r["target_rows_compared"] for r in cohorts),
                deterministic_outcomes_and_steps_matched=sum(
                    r["deterministic_outcomes_and_steps_matched"] for r in cohorts),
                random_outcomes_and_steps_matched=sum(r["random_outcomes_and_steps_matched"] for r in cohorts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("--seed", type=int, default=46)
    parser.add_argument("--full-speed28", action="store_true",
                        help="verify fixed and random rollouts on Isaac 46/73/101 and MuJoCo 46/101")
    args = parser.parse_args()
    torch.set_num_threads(1)
    checkpoint_bytes = args.checkpoint.read_bytes()
    checkpoint_sha = hashlib.sha256(checkpoint_bytes).hexdigest()
    saved = torch.load(io.BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True)
    if tuple(saved["signature"]) != (ISAAC_ENV, DogBridge.obs_dim, DogBridge.action_dim):
        parser.error("checkpoint does not match the Isaac Gym Dog V1.1 policy")
    mapping, max_wheel_speed = wheel_settings_from_checkpoint(saved)
    if mapping is None:
        parser.error("the checkpoint must identify its wheel mapping")
    turn_priority = mapping == TURN_PRIORITY_WHEEL_MAPPING
    if args.full_speed28 and (max_wheel_speed != 28. or not turn_priority):
        parser.error("--full-speed28 requires the 28 rad/s turn-priority mapping")
    hip_inward_offset_rad = hip_inward_offset_from_checkpoint(saved)
    width = float(saved["bridge_width_m"])
    if width != .40:
        parser.error("G2 deployment verification requires a 0.40 m bridge checkpoint")
    model = ActorCritic(DogBridge.obs_dim, DogBridge.action_dim, DogBridge.initial_policy_std,
                        legacy="actor.4.weight" not in saved["policy"],
                        scale_alignment_inputs=saved.get("scale_alignment_inputs", False)).eval()
    model.load_state_dict(saved["policy"])
    scripted = torch.jit.script(ExportPolicy(model.actor, max_wheel_speed, turn_priority, hip_inward_offset_rad).eval())
    info = interface(args.checkpoint, checkpoint_sha, width, mapping, max_wheel_speed)
    if "hip_inward_offset_rad" in saved:
        info["hip_inward_offset_rad"] = hip_inward_offset_rad
    metadata = dump_json(info)
    stem = args.checkpoint.stem
    if stem.startswith("update_"):
        stem = stem[len("update_"):]
    stem = "bridge_targets_" + stem
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out) as directory:
        candidate = Path(directory) / (stem + ".torchscript")
        torch.jit.save(scripted, str(candidate), _extra_files={"interface.json": metadata})
        embedded = {"interface.json": ""}
        deployed = torch.jit.load(str(candidate), map_location="cpu", _extra_files=embedded).eval()
        if embedded["interface.json"] != metadata.encode("utf-8"):
            raise RuntimeError("saved TorchScript interface metadata did not round trip")
        options = dict(max_wheel_speed=max_wheel_speed, turn_priority_wheels=turn_priority,
                       hip_inward_offset_rad=hip_inward_offset_rad)
        report = (verify_full_speed28(model, deployed, width, options, args.out) if args.full_speed28
                  else verify(model, deployed, width, options, args.seed))
        report.update(file=candidate.name, sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
                      source_checkpoint_sha256=checkpoint_sha, wheel_mapping=mapping,
                      max_wheel_speed_rad_s=max_wheel_speed)
        if report["passed"]:
            candidate.replace(args.out / candidate.name)
            (args.out / (stem + "_interface.json")).write_text(metadata, encoding="utf-8")
        (args.out / (stem + "_verification.json")).write_text(dump_json(report), encoding="utf-8")
    print(dump_json(report), end="")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
