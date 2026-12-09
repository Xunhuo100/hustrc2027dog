"""Three-dimensional RC2027 Dog V1.1 bridge task for the PPO trainer."""

from pathlib import Path
import math
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import torch

from .bridge_reward import BridgeRewardConfig, bridge_reward

from .dog_config import (DECK_Z, PLATFORM_WIDTH, START_X, PHYSICS_DT, SUBSTEPS,
                         EPISODE_STEPS, INITIAL_POLICY_STD, WHEEL_SPEED, LEG_RANGE, STANCE, LEGS,
                         LEG_JOINTS, WHEEL_JOINTS, apply_hip_inward_offset, validate_hip_inward_offset,
                         validate_wheel_speed, wheel_speeds_from_actions)


DEFAULT_MODEL = Path(__file__).parent / "assets" / "dog_v11" / "dog_v11_preview.xml"


def _rotate_yaw_wxyz(quat, yaw):
    w, x, y, z = quat
    c, s = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    return np.array([c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w], dtype=quat.dtype)


def make_model(path, config, *, max_wheel_speed=WHEEL_SPEED):
    validate_wheel_speed(max_wheel_speed)
    path = Path(path).resolve()
    root = ET.parse(path).getroot()
    compiler = root.find("compiler")
    if compiler is None:
        raise ValueError("expected the Dog V1.1 preview MJCF compiler and assets")
    compiler.set("meshdir", (path.parent / compiler.get("meshdir", "")).as_posix())
    root.find("option").set("timestep", str(PHYSICS_DT))
    root.find("option").set("integrator", "implicitfast")
    world = root.find("worldbody")
    for name, lo, hi, width in (
        ("start_platform", -1.4, 0., PLATFORM_WIDTH),
        ("bridge_deck", 0., config.bridge_length_m, config.bridge_width_m),
        ("finish_platform", config.bridge_length_m, config.bridge_length_m + 1.0, PLATFORM_WIDTH),
    ):
        ET.SubElement(world, "geom", name=name, type="box", contype="1", conaffinity="1",
                      pos=f"{(lo + hi) / 2} 0 {DECK_Z / 2}",
                      size=f"{(hi - lo) / 2} {width / 2} {DECK_Z / 2}",
                      friction="1 0.005 0.0001", rgba="0.5 0.34 0.18 1")

    for prefix in LEGS:
        wheel = world.find(".//body[@name='" + prefix + "_wheel']")
        hinge = wheel.find("joint")
        cylinder = wheel.find("geom[@name='" + prefix + "_wheel_collision0']")
        # Align the exported collision cylinder with its rolling axis.
        cylinder.attrib.pop("quat", None)
        cylinder.set("zaxis", hinge.attrib["axis"])
        wheel.remove(wheel.find("geom[@name='" + prefix + "_wheel_toe']"))

    for servo in root.find("actuator"):
        if servo.get("joint") in WHEEL_JOINTS:
            servo.tag = "velocity"
            servo.attrib.pop("kp", None)
            servo.set("kv", "1")
            servo.set("ctrlrange", f"{-max_wheel_speed} {max_wheel_speed}")
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class DogBridge:
    """CPU physics with batched policy inputs and explicit per-episode resets."""

    action_dim = 16
    obs_dim = 44
    initial_policy_std = INITIAL_POLICY_STD

    def __init__(self, num_envs, device, *, model_path=DEFAULT_MODEL, bridge_width=0.4,
                 seed=None, record_wheel_xy=False, legacy_wheel_mapping=False,
                 max_wheel_speed=WHEEL_SPEED, turn_priority_wheels=False, hip_inward_offset_rad=0.):
        self.device = device
        self.legacy_wheel_mapping = legacy_wheel_mapping
        validate_wheel_speed(max_wheel_speed, turn_priority=turn_priority_wheels)
        self.max_wheel_speed = max_wheel_speed
        self.turn_priority_wheels = turn_priority_wheels
        validate_hip_inward_offset(hip_inward_offset_rad)
        self.hip_inward_offset_rad = hip_inward_offset_rad
        self.config = BridgeRewardConfig(
            3.0, bridge_width, 3.35, PHYSICS_DT * SUBSTEPS,
            progress_per_m=3.0, center_cost_per_s=0.8, success_bonus=3.0, fall_penalty=2.5,
        )
        self.rng = np.random.default_rng(seed)
        self.reset_band = (0.06, 5.0)
        self.model = make_model(model_path, self.config, max_wheel_speed=max_wheel_speed)
        self.model_path = str(Path(model_path).resolve())
        self.data = [mj.MjData(self.model) for _ in range(num_envs)]
        self.age = np.zeros(num_envs, dtype=np.int32)
        self.base = self.model.body("base_link").id
        self.wheel_bodies = np.array([self.model.body(name[:-len("_joint")]).id for name in WHEEL_JOINTS])
        self.ground = self.model.geom("ground").id
        self.torso = self.model.geom("base_link_collision0").id
        self.supports = frozenset(self.model.geom(name).id for name in
                                  ("start_platform", "bridge_deck", "finish_platform"))
        driven_joints = [self.model.joint(name) for name in LEG_JOINTS + WHEEL_JOINTS]
        self.qpos_addresses = np.array([joint.qposadr[0] for joint in driven_joints[:12]])
        self.dof_addresses = np.array([joint.dofadr[0] for joint in driven_joints])
        self.actuator_ids = np.array([self.model.actuator(name + "_act").id
                                      for name in LEG_JOINTS + WHEEL_JOINTS])
        self.ctrl_limits = self.model.actuator_ctrlrange[self.actuator_ids]
        self.wheel_xy = (np.empty((num_envs, len(self.wheel_bodies), 2), dtype=np.float32)
                         if record_wheel_xy else None)
        self.max_wheel_y = torch.zeros(num_envs, dtype=torch.float32, device=device)
        self.entered = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.misaligned_last_meter = torch.zeros_like(self.entered)
        self._observation = None
        self.reference = self._standing_pose()
        self.reset(torch.ones(num_envs, dtype=torch.bool), lateral_offset=0.0, yaw_rad=0.0)

    def close(self):
        return None

    def _controls(self, leg_action, wheel_speeds):
        controls = np.concatenate((self.pose_angles + LEG_RANGE * leg_action, wheel_speeds))
        return np.clip(controls, self.ctrl_limits[:, 0], self.ctrl_limits[:, 1])

    def _standing_pose(self):
        data = mj.MjData(self.model)
        mj.mj_resetDataKeyframe(self.model, data, self.model.key("home").id)
        data.qpos[:3] = (START_X, 0., DECK_Z + 0.325)
        for prefix, (hip, thigh, crank) in STANCE.items():
            for name, angle in zip(("hip", "thigh", "crank", "shank", "rod"),
                                   (hip, thigh, crank, crank, -crank)):
                index = self.model.joint(prefix + "_" + name + "_joint").qposadr[0]
                data.qpos[index] = angle
        self.pose_angles = data.qpos[self.qpos_addresses].copy()
        data.ctrl[self.actuator_ids] = self._controls(np.zeros(len(LEG_JOINTS)), np.zeros(len(WHEEL_JOINTS)))
        mj.mj_forward(self.model, data)
        mj.mj_step(self.model, data, nstep=175)
        mj.mj_forward(self.model, data)
        if self._fallen(data) or data.xmat[self.base, 8] < 0.9:
            raise RuntimeError("Dog V1.1 did not settle upright on the start platform")
        qpos = data.qpos.copy()
        orientation = data.xmat[self.base].reshape(3, 3)
        yaw = math.atan2(orientation[1, 0], orientation[0, 0])
        qpos[:2] = (START_X, 0.0)
        qpos[3:7] = _rotate_yaw_wxyz(qpos[3:7], -yaw)
        return qpos

    def _fallen(self, data):
        x, y, z = data.qpos[:3]
        if z < DECK_Z + 0.12 or data.xmat[self.base, 8] < 0.65:
            return True
        if x < -1.4 or x > self.config.bridge_length_m + 1.0 or abs(y) > PLATFORM_WIDTH / 2:
            return True
        for first, second in zip(data.contact.geom1, data.contact.geom2):
            if self.ground in (first, second):
                other = second if first == self.ground else first
                if self.model.geom_bodyid[other] != 0:
                    return True
            if ((first == self.torso and second in self.supports) or
                    (second == self.torso and first in self.supports)):
                return True
        return False

    def reset(self, mask, *, lateral_offset=None, yaw_rad=None):
        """Reset to the settled stance with random or explicit bridge-local offsets."""
        selected = mask.detach().cpu()
        indices = np.flatnonzero(selected.numpy())
        if len(indices) == 0:
            return
        self._observation = None
        count = len(indices)
        lateral_band, yaw_band = self.reset_band
        if lateral_offset is None:
            lateral = self.rng.uniform(-lateral_band, lateral_band, count)
        else:
            lateral = np.broadcast_to(np.asarray(lateral_offset, dtype=np.float64), (count,))
        if yaw_rad is None:
            yaw = np.deg2rad(self.rng.uniform(-yaw_band, yaw_band, count))
        else:
            yaw = np.broadcast_to(np.asarray(yaw_rad, dtype=np.float64), (count,))
        neutral = self._controls(np.zeros(len(LEG_JOINTS)), np.zeros(len(WHEEL_JOINTS)))
        for offset_index, env_index in enumerate(indices):
            data = self.data[env_index]
            mj.mj_resetData(self.model, data)
            data.qpos[:] = self.reference
            data.qpos[1] += float(lateral[offset_index])
            data.qpos[3:7] = _rotate_yaw_wxyz(data.qpos[3:7], float(yaw[offset_index]))
            data.ctrl[self.actuator_ids] = neutral
            mj.mj_forward(self.model, data)
            self.age[env_index] = 0
        device_mask = mask.to(self.device)
        self.entered.masked_fill_(device_mask, False)
        self.misaligned_last_meter.masked_fill_(device_mask, False)

    def observe(self):
        if self._observation is None:
            self._observation = self._read_state()[0]
        return self._observation

    def _read_state(self, *, check_wheels=False):
        observations = np.empty((len(self.data), self.obs_dim), dtype=np.float32)
        escaped = np.zeros(len(self.data), dtype=bool)
        max_wheel_y = np.empty(len(self.data), dtype=np.float32) if check_wheels else None
        for index, data in enumerate(self.data):
            if check_wheels:
                wheels = data.xpos[self.wheel_bodies]
                if self.wheel_xy is not None:
                    self.wheel_xy[index] = wheels[:, :2]
                on_span = (wheels[:, 0] >= 0.0) & (wheels[:, 0] <= self.config.bridge_length_m)
                abs_wheel_y = np.abs(wheels[:, 1])
                max_wheel_y[index] = abs_wheel_y.max()
                outside = abs_wheel_y > self.config.bridge_width_m / 2
                escaped[index] = np.any((wheels[:, 2] < DECK_Z + 0.045) | (on_span & outside))
            x, y, z = data.qpos[:3]
            orientation = data.xmat[self.base].reshape(3, 3)
            # MuJoCo freejoint qvel[3:6] is in body frame; rotate to world frame to match Isaac Gym.
            ang_vel_world = orientation @ data.qvel[3:6]
            observations[index] = np.concatenate((
                [x / self.config.goal_x_m, y / 0.5, z - DECK_Z],
                orientation[:2, :].flatten(),
                data.qvel[:3] * 0.2,
                ang_vel_world * 0.2,
                data.qpos[self.qpos_addresses] - self.pose_angles,
                data.qvel[self.dof_addresses] * 0.1,
                [self.config.bridge_width_m],
            ))
        if not np.isfinite(observations).all():
            raise RuntimeError("non-finite MuJoCo observation")
        return torch.as_tensor(observations, device=self.device), escaped, max_wheel_y

    def step(self, action, *, targets=None):
        previous = self.observe()
        transformed = action.detach().tanh()
        leg_actions = transformed[:, :12]
        if targets is None:
            wheel = wheel_speeds_from_actions(transformed[:, 12:], legacy=self.legacy_wheel_mapping,
                                             max_wheel_speed=self.max_wheel_speed,
                                             turn_priority=self.turn_priority_wheels)
            leg_targets = None
            if self.hip_inward_offset_rad:
                leg_targets = leg_actions.new_tensor(self.pose_angles) + LEG_RANGE * leg_actions
                leg_targets = apply_hip_inward_offset(leg_targets, self.hip_inward_offset_rad)
        else:
            # The closed-chain model computes its passive shank and rod motion.
            leg_targets, _, _, wheel = targets
        wheel_speeds_np = wheel.detach().cpu().numpy()
        if leg_targets is None:
            leg_actions_np = leg_actions.cpu().numpy()
            controls = [self._controls(leg, speed) for leg, speed in zip(leg_actions_np, wheel_speeds_np)]
        else:
            raw = np.concatenate((leg_targets.detach().cpu().numpy(), wheel_speeds_np), axis=1)
            controls = np.clip(raw, self.ctrl_limits[:, 0], self.ctrl_limits[:, 1])
        fallen = np.zeros(len(self.data), dtype=bool)
        for index, (data, control) in enumerate(zip(self.data, controls)):
            data.ctrl[self.actuator_ids] = control
            mj.mj_step(self.model, data, nstep=SUBSTEPS)
            mj.mj_forward(self.model, data)
            if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                raise RuntimeError(f"non-finite MuJoCo state in environment {index}")
            fallen[index] = self._fallen(data)
        obs, escaped, max_wheel_y = self._read_state(check_wheels=True)
        self._observation = obs
        self.max_wheel_y = torch.as_tensor(max_wheel_y, device=self.device)
        x, y = obs[:, 0] * self.config.goal_x_m, obs[:, 1] * 0.5
        fall = torch.as_tensor(fallen | escaped, device=self.device)
        self.age += 1
        self.entered |= (x >= 0.0) & (x <= self.config.bridge_length_m) & ~fall
        success = self.entered & (x >= self.config.goal_x_m) & (y.abs() <= 0.35) & ~fall
        timeout = torch.as_tensor(self.age >= EPISODE_STEPS, device=self.device) & ~(fall | success)
        yaw = torch.atan2(obs[:, 6], obs[:, 3])
        last_meter = (x >= 2.0) & (x <= self.config.bridge_length_m)
        self.misaligned_last_meter |= last_meter & ((y.abs() > 0.025) | (yaw.abs() > math.radians(2.5)))
        reward, terms = bridge_reward(
            previous[:, 0] * self.config.goal_x_m, x, y, success, fall, self.config,
            yaw=yaw, prev_y=previous[:, 1] * 0.5, prev_yaw=torch.atan2(previous[:, 6], previous[:, 3]),
            yaw_rate=obs[:, 14] / 0.2, max_wheel_y=self.max_wheel_y, leg_action=transformed[:, :12],
        )
        return reward, success, fall, timeout, terms
