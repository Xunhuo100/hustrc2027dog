"""Headless CPU PhysX task. Launch through train-dog-bridge-gym.sh."""
from pathlib import Path
import math

from isaacgym import gymapi, gymtorch
import numpy as np
import torch

from .bridge_reward import BridgeRewardConfig, bridge_reward
from .dog_config import (DECK_Z, EPISODE_STEPS, INITIAL_POLICY_STD, LEGS, LEG_JOINTS, LEG_RANGE,
                         START_X, STANCE, WHEEL_JOINTS, WHEEL_SPEED, apply_hip_inward_offset,
                         validate_hip_inward_offset, validate_wheel_speed, wheel_speeds_from_actions)


def pose(x, y, z):
    transform = gymapi.Transform()
    transform.p = gymapi.Vec3(x, y, z)
    return transform


def rotate_yaw(quaternion, yaw):
    x, y, z, w = quaternion.unbind(-1)
    c, s = (yaw / 2).cos(), (yaw / 2).sin()
    return torch.stack((c*x - s*y, c*y + s*x, c*z + s*w, c*w - s*z), dim=-1)


class DogBridge:
    action_dim = 16
    obs_dim = 44
    initial_policy_std = INITIAL_POLICY_STD

    def __init__(self, num_envs, device, *, graphics_device=-1, bridge_width=0.4,
                 seed=None, record_wheel_xy=False, legacy_wheel_mapping=False,
                 max_wheel_speed=WHEEL_SPEED, turn_priority_wheels=False, hip_inward_offset_rad=0.):
        self.device = device
        self.legacy_wheel_mapping = legacy_wheel_mapping
        self.turn_priority_wheels = turn_priority_wheels
        validate_hip_inward_offset(hip_inward_offset_rad)
        self.hip_inward_offset_rad = hip_inward_offset_rad
        self.set_max_wheel_speed(max_wheel_speed)
        self.config = BridgeRewardConfig(3., bridge_width, 3.35, progress_per_m=3.,
                                         center_cost_per_s=.8, success_bonus=3., fall_penalty=2.5)
        self.rng = np.random.default_rng(seed)
        self.reset_band = (.06, 5.)
        self.gym = g = gymapi.acquire_gym()
        params = gymapi.SimParams()
        params.dt = self.config.dt_s
        params.substeps = 8
        params.up_axis = gymapi.UP_AXIS_Z
        params.gravity = gymapi.Vec3(0, 0, -9.81)
        params.physx.num_threads = 1
        params.physx.contact_offset = .003
        params.physx.num_position_iterations = 8
        self.sim = g.create_sim(0, graphics_device, gymapi.SIM_PHYSX, params)
        if self.sim is None:
            raise RuntimeError("PhysX simulation creation failed")
        plane = gymapi.PlaneParams()
        plane.normal = gymapi.Vec3(0, 0, 1)
        g.add_ground(self.sim, plane)
        fixed = gymapi.AssetOptions()
        fixed.fix_base_link = True
        length = self.config.bridge_length_m
        decks = [(g.create_box(self.sim, size, width, DECK_Z, fixed), x)
                 for size, width, x in [(1.4, 1., -.7), (length, bridge_width, length / 2),
                                        (1., 1., length + .5)]]
        directory = Path(__file__).parent / "assets/dog_v11"
        options = gymapi.AssetOptions()
        options.armature = .003
        asset = g.load_asset(self.sim, str(directory.resolve()), "dog_v11_gym.urdf", options)
        names = g.get_asset_dof_names(asset)
        self.legs = [names.index(n) for n in LEG_JOINTS]
        self.wheels = [names.index(n) for n in WHEEL_JOINTS]
        self.cranks = self.legs[2::3]
        self.shanks = [names.index(p + "_shank_joint") for p in LEGS]
        self.rods = [names.index(p + "_rod_joint") for p in LEGS]
        self.reference = np.zeros(len(names), dtype=np.float32)
        self.reference[self.legs] = np.array([STANCE[p] for p in LEGS]).ravel()
        self.reference[self.shanks] = self.reference[self.cranks]
        self.reference[self.rods] = -self.reference[self.cranks]
        props = g.get_asset_dof_properties(asset)
        props["driveMode"][:] = gymapi.DOF_MODE_POS
        props["stiffness"][:] = 50.
        props["damping"][:] = 2.
        props["driveMode"][self.wheels] = gymapi.DOF_MODE_VEL
        props["stiffness"][self.wheels] = 0.
        props["damping"][self.wheels] = 1.
        self.envs = []
        self.actors = []
        actor_indices = []
        self.age = np.zeros(num_envs, dtype=int)
        self.wheel_xy = (np.empty((num_envs, len(self.wheels), 2), dtype=np.float32)
                         if record_wheel_xy else None)
        self.entered = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.misaligned_last_meter = torch.zeros_like(self.entered)
        self.episode_max_wheel_y_on_span = torch.zeros(num_envs, device=device)
        self._observation = None
        self.neutral_speed = np.zeros_like(self.reference)
        joints = np.zeros(len(self.reference), dtype=gymapi.DofState.dtype)
        joints["pos"] = self.reference
        for i in range(num_envs):
            env = g.create_env(self.sim, gymapi.Vec3(-2,-2,0), gymapi.Vec3(5,2,2),
                               max(1, int(math.sqrt(num_envs))))
            for j, (deck, x) in enumerate(decks):
                g.create_actor(env, deck, pose(x, 0, DECK_Z/2), "deck"+str(j), i)
            dog = g.create_actor(env, asset, pose(START_X, 0, DECK_Z+.325), "dog", i, 1)
            g.set_actor_dof_properties(env, dog, props)
            g.set_actor_dof_states(env, dog, joints, gymapi.STATE_ALL)
            g.set_actor_dof_position_targets(env, dog, self.reference)
            g.set_actor_dof_velocity_targets(env, dog, self.neutral_speed)
            self.envs.append(env)
            self.actors.append(dog)
            actor_indices.append(g.get_actor_index(env, dog, gymapi.DOMAIN_SIM))
        bodies = g.get_asset_rigid_body_dict(asset)
        self.base = bodies["base_link"]
        self.wheel_bodies = [bodies[name[:-len("_joint")]] for name in WHEEL_JOINTS]
        self.base_contact = g.get_actor_rigid_body_index(env, dog, self.base, gymapi.DOMAIN_ENV)
        self.gym.prepare_sim(self.sim)
        self.actor_indices = torch.tensor(actor_indices, dtype=torch.int32)
        self.root_states = gymtorch.wrap_tensor(g.acquire_actor_root_state_tensor(self.sim))
        g.refresh_actor_root_state_tensor(self.sim)
        spawn_xy = self.root_states[self.actor_indices.long(), :2].clone()
        for _ in range(100):
            g.simulate(self.sim)
            g.fetch_results(self.sim, True)
        g.refresh_actor_root_state_tensor(self.sim)
        self.initial = self.root_states.clone()
        ids = self.actor_indices.long()
        self.initial[ids, :2] = spawn_xy
        self.initial[ids, 7:] = 0.
        x, y, z, w = self.initial[ids, 3:7].unbind(-1)
        yaw = torch.atan2(2*(x*y + z*w), 1 - 2*(y*y + z*z))
        self.initial[ids, 3:7] = rotate_yaw(self.initial[ids, 3:7], -yaw)
        self.initial_joints = []
        for env, dog in zip(self.envs, self.actors):
            settled = g.get_actor_dof_states(env, dog, gymapi.STATE_ALL).copy()
            settled["vel"] = 0.
            self.initial_joints.append(settled)
        self.reset(torch.ones(num_envs, dtype=torch.bool), lateral_offset=0., yaw_rad=0.)

    def close(self):
        self.gym.destroy_sim(self.sim)

    def set_max_wheel_speed(self, speed):
        validate_wheel_speed(speed, turn_priority=self.turn_priority_wheels)
        self.max_wheel_speed = speed

    def reset(self, mask, *, lateral_offset=None, yaw_rad=None):
        """Reset to the settled stance with random or explicit bridge-local offsets."""
        selected = mask.cpu()
        ids = self.actor_indices[selected]
        if not ids.numel():
            return
        self._observation = None
        count = len(ids)
        lateral_band, yaw_band = self.reset_band
        lateral = (self.rng.uniform(-lateral_band, lateral_band, count)
                   if lateral_offset is None else lateral_offset)
        yaw = (np.deg2rad(self.rng.uniform(-yaw_band, yaw_band, count)) if yaw_rad is None else yaw_rad)
        roots = self.initial[ids.long()]
        roots[:, 1] += torch.as_tensor(lateral, dtype=roots.dtype)
        roots[:, 3:7] = rotate_yaw(roots[:, 3:7], torch.as_tensor(yaw, dtype=roots.dtype))
        self.root_states[ids.long()] = roots
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self.root_states), gymtorch.unwrap_tensor(ids), count)
        device_mask = mask.to(self.device)
        self.entered.masked_fill_(device_mask, False)
        self.misaligned_last_meter.masked_fill_(device_mask, False)
        self.episode_max_wheel_y_on_span.masked_fill_(device_mask, 0.)
        for i in np.flatnonzero(selected.numpy()):
            env, dog = self.envs[i], self.actors[i]
            self.gym.set_actor_dof_states(env, dog, self.initial_joints[i], gymapi.STATE_ALL)
            self.gym.set_actor_dof_position_targets(env, dog, self.reference)
            self.gym.set_actor_dof_velocity_targets(env, dog, self.neutral_speed)
            self.age[i] = 0

    def observe(self):
        if self._observation is None:
            self._observation = self._read_state()[0]
        return self._observation

    def _read_state(self, *, check_wheels=False):
        rows = []
        escaped = np.zeros(len(self.envs), dtype=bool)
        max_wheel_y = np.empty(len(self.envs), dtype=np.float32) if check_wheels else None
        for i, (env, dog) in enumerate(zip(self.envs, self.actors)):
            bodies = self.gym.get_actor_rigid_body_states(env, dog, gymapi.STATE_ALL)
            if check_wheels:
                wheels = bodies["pose"]["p"][self.wheel_bodies]
                if self.wheel_xy is not None:
                    self.wheel_xy[i, :, 0] = wheels["x"]
                    self.wheel_xy[i, :, 1] = wheels["y"]
                on_span = (wheels["x"] >= 0.) & (wheels["x"] <= self.config.bridge_length_m)
                abs_wheel_y = np.abs(wheels["y"])
                max_wheel_y[i] = abs_wheel_y.max()
                outside = abs_wheel_y > self.config.bridge_width_m / 2
                escaped[i] = np.any((wheels["z"] < DECK_Z + .045) | (on_span & outside))
            body = bodies[self.base]
            px, py, pz = body["pose"]["p"]
            x,y,z,w = body["pose"]["r"]
            joints = self.gym.get_actor_dof_states(env, dog, gymapi.STATE_ALL)
            rows.append(np.r_[[px/self.config.goal_x_m, py/.5, pz-DECK_Z],
                              [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                               2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                              np.array(list(body["vel"]["linear"])+list(body["vel"]["angular"]))* .2,
                              joints["pos"][self.legs]-self.reference[self.legs],
                              joints["vel"][self.legs+self.wheels]*.1, self.config.bridge_width_m])
        rows = np.asarray(rows, dtype=np.float32)
        if not np.isfinite(rows).all():
            raise RuntimeError("non-finite Isaac Gym observation")
        return torch.as_tensor(rows, device=self.device), escaped, max_wheel_y

    def step(self, action, *, targets=None):
        previous = self.observe()
        transformed = action.detach().tanh()
        if targets is None:
            wheel_speeds = wheel_speeds_from_actions(transformed[:, 12:], legacy=self.legacy_wheel_mapping,
                                                    max_wheel_speed=self.max_wheel_speed,
                                                    turn_priority=self.turn_priority_wheels)
            leg = self.reference[self.legs] + LEG_RANGE * transformed[:, :12].cpu().numpy()
            if self.hip_inward_offset_rad:
                leg = apply_hip_inward_offset(torch.from_numpy(leg), self.hip_inward_offset_rad).numpy()
            shank = leg[:, 2::3]
            rod = -shank
            wheel = wheel_speeds.cpu().numpy()
        else:
            leg, shank, rod, wheel = (value.detach().cpu().numpy() for value in targets)
        for i, (env, dog) in enumerate(zip(self.envs, self.actors)):
            target = self.reference.copy()
            target[self.legs] = leg[i]
            # Approximate the MJCF joint equalities with coupled servo targets.
            target[self.shanks] = shank[i]
            target[self.rods] = rod[i]
            speed = np.zeros_like(target)
            speed[self.wheels] = wheel[i]
            self.gym.set_actor_dof_position_targets(env, dog, target)
            self.gym.set_actor_dof_velocity_targets(env, dog, speed)
        self.gym.simulate(self.sim)
        self.gym.fetch_results(self.sim, True)
        obs, escaped, max_wheel_y = self._read_state(check_wheels=True)
        self._observation = obs
        self.max_wheel_y = torch.as_tensor(max_wheel_y, device=self.device)
        x, y = obs[:,0]*self.config.goal_x_m, obs[:,1]*.5
        upright = obs[:,3]*obs[:,7]-obs[:,4]*obs[:,6]
        fall = (obs[:,2]<.12)|(upright<.65)|(x < -1.4)|(x > 4.)|(y.abs()>.5)
        fall |= torch.as_tensor(escaped, device=self.device)
        for i, env in enumerate(self.envs):
            contacts = self.gym.get_env_rigid_contacts(env)
            a, b = contacts["body0"], contacts["body1"]
            # Decks occupy env body indices 0..2. Plane is -1.
            bad = ((a==-1)&(b>=3))|((b==-1)&(a>=3))
            bad |= ((a==self.base_contact)&(b<3))|((b==self.base_contact)&(a<3))
            if bad.any():
                fall[i] = True
        self.age += 1
        on_span = (x >= 0.) & (x <= self.config.bridge_length_m)
        torch.maximum(self.episode_max_wheel_y_on_span,
                      torch.where(on_span, self.max_wheel_y, 0.),
                      out=self.episode_max_wheel_y_on_span)
        self.entered |= on_span & ~fall
        success = self.entered & (x >= self.config.goal_x_m) & (y.abs() <= .35) & ~fall
        timeout = torch.as_tensor(self.age>=EPISODE_STEPS, device=self.device)&~(success|fall)
        yaw = torch.atan2(obs[:, 6], obs[:, 3])
        last_meter = (x >= 2.) & (x <= self.config.bridge_length_m)
        self.misaligned_last_meter |= last_meter & ((y.abs() > .025) | (yaw.abs() > math.radians(2.5)))
        reward, terms = bridge_reward(
            previous[:, 0] * self.config.goal_x_m, x, y, success, fall, self.config,
            yaw=yaw, prev_y=previous[:, 1] * .5, prev_yaw=torch.atan2(previous[:, 6], previous[:, 3]),
            yaw_rate=obs[:, 14] / .2, max_wheel_y=self.max_wheel_y, leg_action=transformed[:, :12])
        return reward, success, fall, timeout, terms
