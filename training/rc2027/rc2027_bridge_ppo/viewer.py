"""Play an RC2027 policy in the Isaac Gym native Viewer."""

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import time

from isaacgym import gymapi
import torch

from rc2027_bridge_ppo.isaac_bridge import DogBridge
from rc2027_bridge_ppo.dog_config import (EPISODE_STEPS, TURN_PRIORITY_WHEEL_MAPPING,
                                          hip_inward_offset_from_checkpoint, wheel_settings_from_checkpoint)
from rc2027_bridge_ppo.probe_alignment import wheel_lateral_projection
from rc2027_bridge_ppo.train import ActorCritic, ISAAC_ENV, NARROW_RESET_BANDS


DEFAULT_CHECKPOINT = Path(
    "runs/dog_v11_isaac_bridge/narrow_reset_ramp_long/20261201-143340-798778/update_0760.pt"
)
DEFAULT_LATEST_ROOT = Path("runs/dog_v11_isaac_bridge")


@dataclass
class LoadedCheckpoint:
    path: Path
    policy: dict
    update: object
    width: float
    legacy: bool
    legacy_wheels: bool
    turn_priority_wheels: bool
    max_wheel_speed: float
    hip_inward_offset_rad: float
    scale_alignment_inputs: bool
    reset_band: tuple

    @property
    def arch_key(self):
        return (self.legacy, self.scale_alignment_inputs)

    @property
    def env_key(self):
        return (self.width, self.legacy_wheels, self.turn_priority_wheels, self.hip_inward_offset_rad)


def find_latest_checkpoint(root: Path):
    if not root.exists():
        return None
    best = None
    best_key = None
    for candidate in root.rglob("latest.pt"):
        try:
            st = candidate.stat()
        except OSError:
            continue
        key = (st.st_mtime_ns, str(candidate))
        if best_key is None or key > best_key:
            best = candidate
            best_key = key
    return best


def checkpoint_signature(path: Path):
    st = path.stat()
    return (path.resolve(), st.st_mtime_ns, st.st_size)


def load_checkpoint(path: Path, device):
    saved = torch.load(path, map_location=device, weights_only=True)
    if tuple(saved["signature"]) != (ISAAC_ENV, DogBridge.obs_dim, DogBridge.action_dim):
        raise ValueError("checkpoint does not match the Isaac Gym Dog V1.1 environment")
    wheel_mapping, max_wheel_speed = wheel_settings_from_checkpoint(saved)
    legacy_wheels = wheel_mapping is None
    width = float(saved.get("bridge_width_m", 0.40))
    policy = saved["policy"]
    legacy = "actor.4.weight" not in policy
    scale_alignment_inputs = bool(saved.get("scale_alignment_inputs", False))
    if legacy_wheels:
        reset_band = (0.0, 0.0)
    elif saved.get("ramp_narrow_resets", False) and width == 0.40:
        level = saved.get("curriculum", {}).get("narrow_reset_level", len(NARROW_RESET_BANDS) - 1)
        reset_band = NARROW_RESET_BANDS[level]
    else:
        reset_band = (0.06, 5.0)
    return LoadedCheckpoint(
        path=path,
        policy=policy,
        update=saved.get("update", "?"),
        width=width,
        legacy=legacy,
        legacy_wheels=legacy_wheels,
        turn_priority_wheels=wheel_mapping == TURN_PRIORITY_WHEEL_MAPPING,
        max_wheel_speed=max_wheel_speed,
        hip_inward_offset_rad=hip_inward_offset_from_checkpoint(saved),
        scale_alignment_inputs=scale_alignment_inputs,
        reset_band=reset_band,
    )


def build_model(bundle: LoadedCheckpoint):
    model = ActorCritic(
        DogBridge.obs_dim, DogBridge.action_dim, DogBridge.initial_policy_std,
        legacy=bundle.legacy,
        scale_alignment_inputs=bundle.scale_alignment_inputs,
    ).eval()
    model.load_state_dict(bundle.policy)
    return model


def create_scene(bundle: LoadedCheckpoint, device):
    env = DogBridge(1, device, graphics_device=0, bridge_width=bundle.width,
                    legacy_wheel_mapping=bundle.legacy_wheels, max_wheel_speed=bundle.max_wheel_speed,
                    turn_priority_wheels=bundle.turn_priority_wheels,
                    hip_inward_offset_rad=bundle.hip_inward_offset_rad)
    env.reset_band = bundle.reset_band
    gym = env.gym
    camera = gymapi.CameraProperties()
    camera.width, camera.height = 1280, 720
    viewer = gym.create_viewer(env.sim, camera)
    if viewer is None:
        env.close()
        raise RuntimeError("Native Gym viewer creation failed")
    gym.viewer_camera_look_at(viewer, env.envs[0], gymapi.Vec3(-.5, -3.8, 1.7),
                              gymapi.Vec3(1., 0., .15))
    return env, viewer


def destroy_scene(env, viewer):
    if env is not None:
        if viewer is not None:
            env.gym.destroy_viewer(viewer)
        env.close()


def resolve_target_path(explicit_checkpoint, latest_root):
    if explicit_checkpoint is not None:
        return explicit_checkpoint
    return find_latest_checkpoint(latest_root)


def record_episode(bundle, model, device, directory, lateral, yaw_deg, torchscript):
    directory.mkdir(parents=True, exist_ok=True)
    env = DogBridge(1, device, graphics_device=0, bridge_width=bundle.width, record_wheel_xy=True,
                    legacy_wheel_mapping=bundle.legacy_wheels, max_wheel_speed=bundle.max_wheel_speed,
                    turn_priority_wheels=bundle.turn_priority_wheels,
                    hip_inward_offset_rad=bundle.hip_inward_offset_rad)
    try:
        gym = env.gym
        camera_props = gymapi.CameraProperties()
        camera_props.width, camera_props.height = 960, 540
        world = env.envs[0]
        camera = gym.create_camera_sensor(world, camera_props)
        if camera < 0:
            raise RuntimeError("Isaac Gym recording camera creation failed")
        gym.set_camera_location(camera, world, gymapi.Vec3(1.35, -3.6, 3.55),
                                gymapi.Vec3(1.35, 0., .05))
        deployed = None
        if torchscript is not None:
            embedded = {"interface.json": ""}
            deployed = torch.jit.load(str(torchscript), map_location=device, _extra_files=embedded).eval()
            interface = json.loads(embedded["interface.json"])
            if interface["checkpoint_sha256"] != hashlib.sha256(bundle.path.read_bytes()).hexdigest():
                raise ValueError("TorchScript was exported from a different checkpoint")
        env.reset(torch.ones(1, dtype=torch.bool), lateral_offset=lateral, yaw_rad=math.radians(yaw_deg))
        outcome = "initial"
        with (directory / "trajectory.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["frame", "x_m", "y_m", "yaw_deg", "height_above_deck_m",
                             "half_track_m", "max_abs_wheel_y_m", "outcome"])
            for frame in range(EPISODE_STEPS + 1):
                if frame:
                    obs = env.observe()
                    targets = deployed(obs) if deployed is not None else None
                    _, success, fall, timeout, _ = env.step(model.actor(obs), targets=targets)
                    outcome = "success" if success else "fall" if fall else "timeout" if timeout else "running"
                obs = env.observe()
                yaw = torch.atan2(obs[:, 6], obs[:, 3])
                half_track = max_wheel_y = None
                if frame:
                    projected = wheel_lateral_projection(yaw, env.wheel_xy)
                    half_track = ((projected.max() - projected.min()) / 2).item()
                    max_wheel_y = env.max_wheel_y.item()
                writer.writerow([frame, (obs[0, 0] * env.config.goal_x_m).item(), (obs[0, 1] * .5).item(),
                                 torch.rad2deg(yaw).item(), obs[0, 2].item(), half_track, max_wheel_y, outcome])
                gym.step_graphics(env.sim)
                gym.render_all_camera_sensors(env.sim)
                frame_path = directory / f"frame_{frame:04d}.png"
                gym.write_camera_image_to_file(env.sim, world, camera, gymapi.IMAGE_COLOR, str(frame_path))
                if not frame_path.is_file():
                    raise RuntimeError(f"Isaac Gym did not save {frame_path}")
                if outcome in ("success", "fall", "timeout"):
                    break
        print(f"Recorded {frame + 1} frames | {outcome} | {directory}", flush=True)
        return 0 if outcome == "success" else 1
    finally:
        env.close()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="checkpoint to play (defaults to latest.pt when --watch or --latest-root is set)")
    parser.add_argument("--latest-root", type=Path, default=None,
                        help="recursively pick the newest latest.pt under this directory")
    parser.add_argument("--watch", action="store_true",
                        help="periodically check for checkpoint updates and hot-reload them")
    parser.add_argument("--watch-interval", type=float, default=2.0,
                        help="seconds between checkpoint checks in --watch mode")
    parser.add_argument("--frames", type=int, help="close after this many rendered frames")
    parser.add_argument("--record-dir", type=Path, help="render one full episode to PNG frames and trajectory CSV")
    parser.add_argument("--start-y", type=float, default=0., help="recording lateral start offset in meters")
    parser.add_argument("--start-yaw", type=float, default=0., help="recording initial yaw in degrees")
    parser.add_argument("--torchscript", type=Path, help="use this deployed model to control the recorded episode")
    args = parser.parse_args()
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be positive")
    if not math.isfinite(args.watch_interval) or args.watch_interval <= 0:
        parser.error("--watch-interval must be finite and positive")
    if args.record_dir is not None and (args.watch or args.frames is not None or args.checkpoint is None):
        parser.error("--record-dir requires --checkpoint and records a single episode without --watch or --frames")
    if args.torchscript is not None and args.record_dir is None:
        parser.error("--torchscript requires --record-dir")
    if not math.isfinite(args.start_y) or not math.isfinite(args.start_yaw):
        parser.error("recording start offsets must be finite")

    latest_root = args.latest_root
    if args.checkpoint is None:
        if args.watch or latest_root is not None:
            latest_root = latest_root or DEFAULT_LATEST_ROOT
        elif DEFAULT_CHECKPOINT.is_file():
            args.checkpoint = DEFAULT_CHECKPOINT
        else:
            latest_root = DEFAULT_LATEST_ROOT

    torch.set_num_threads(1)
    device = torch.device("cpu")

    waited = False
    while True:
        target = resolve_target_path(args.checkpoint, latest_root)
        if target is not None and target.is_file():
            try:
                loaded_sig = checkpoint_signature(target)
                bundle = load_checkpoint(target, device)
                break
            except (OSError, RuntimeError, EOFError, ValueError, KeyError) as exc:
                if not args.watch:
                    parser.error(str(exc))
                print(f"Waiting for valid checkpoint {target}: {exc}", flush=True)
        else:
            if not args.watch:
                missing = args.checkpoint if args.checkpoint is not None else latest_root
                parser.error(f"no checkpoint found at {missing}")
            if not waited:
                waiting_on = args.checkpoint if args.checkpoint is not None else f"{latest_root}/**/latest.pt"
                print(f"Waiting for checkpoint {waiting_on} ...", flush=True)
                waited = True
        time.sleep(args.watch_interval)

    model = build_model(bundle)
    if args.record_dir is not None:
        return record_episode(bundle, model, device, args.record_dir, args.start_y, args.start_yaw, args.torchscript)
    env = None
    viewer = None
    frame = 0
    last_check = time.monotonic()
    try:
        env, viewer = create_scene(bundle, device)
        print(f"Checkpoint {bundle.path} | update {bundle.update} | bridge {bundle.width:.2f} m "
              f"| limit {bundle.max_wheel_speed:g} rad/s", flush=True)
        while not env.gym.query_viewer_has_closed(viewer):
            if args.watch:
                now = time.monotonic()
                if now - last_check >= args.watch_interval:
                    last_check = now
                    candidate = resolve_target_path(args.checkpoint, latest_root)
                    if candidate is not None and candidate.is_file():
                        try:
                            sig = checkpoint_signature(candidate)
                        except OSError:
                            sig = None
                        if sig is not None and sig != loaded_sig:
                            try:
                                next_bundle = load_checkpoint(candidate, device)
                            except (OSError, RuntimeError, EOFError, ValueError, KeyError) as exc:
                                print(f"Skipping unreadable checkpoint {candidate}: {exc}", flush=True)
                            else:
                                loaded_sig = sig
                                if next_bundle.arch_key == bundle.arch_key:
                                    model.load_state_dict(next_bundle.policy)
                                else:
                                    model = build_model(next_bundle)
                                if next_bundle.env_key == bundle.env_key:
                                    env.reset_band = next_bundle.reset_band
                                    env.set_max_wheel_speed(next_bundle.max_wheel_speed)
                                else:
                                    destroy_scene(env, viewer)
                                    env = None
                                    viewer = None
                                    env, viewer = create_scene(next_bundle, device)
                                bundle = next_bundle
                                print(
                                    f"Reloaded checkpoint {bundle.path} | update {bundle.update} "
                                    f"| bridge {bundle.width:.2f} m | limit {bundle.max_wheel_speed:g} rad/s",
                                    flush=True,
                                )

            _, success, fall, timeout, _ = env.step(model.actor(env.observe()))
            env.gym.step_graphics(env.sim)
            env.gym.draw_viewer(viewer, env.sim, True)
            env.gym.sync_frame_time(env.sim)
            frame += 1
            if frame in (1, 100) or frame % 500 == 0:
                print(f"Native Gym rendered {frame} frames", flush=True)
            if frame == args.frames:
                break
            env.reset(success | fall | timeout)
    finally:
        destroy_scene(env, viewer)
    print(f"Native Gym closed after {frame} frames", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
