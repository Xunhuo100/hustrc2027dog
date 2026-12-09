"""Independent CPU Isaac Gym scene for phase-compatible continuous navigation.
Robot setup and buffers adapted from the repository's LeggedRobot implementation.
"""
import math
import os
from pathlib import Path
import numpy as np
import torch
from isaacgym import gymapi, gymtorch
from isaacgym.torch_utils import *
from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs.base.legged_robot import LeggedRobot
from legged_gym.envs.rc2027.turn_env import TurnCfg
from legged_gym.utils.isaacgym_utils import get_euler_xyz as get_euler_xyz_in_tensor


class NavigationScene(LeggedRobot):
    def __init__(self,cfg,sim_params,physics_engine,sim_device,headless):
        self.pole_centers_np = np.array([[0,0],[.9,0],[1.8,0],[2.7,0],[2.7,.9],[2.7,1.8]],dtype=np.float32)
        super().__init__(cfg,sim_params,physics_engine,sim_device,headless)
        state=self.gym.acquire_rigid_body_state_tensor(self.sim)
        self.body_states=gymtorch.wrap_tensor(state).view(self.num_envs,self.num_bodies+6,13)[:,:self.num_bodies,:]
        self.refresh()

    def create_sim(self):
        self.up_axis_idx=2
        self.sim=self.gym.create_sim(self.sim_device_id,-1,gymapi.SIM_PHYSX,self.sim_params)
        self._create_ground_plane()
        # Native cylinder URDF, fixed actors; no duplicate triangle-mesh posts.
        options=gymapi.AssetOptions();options.fix_base_link=True;options.disable_gravity=True
        options.replace_cylinder_with_capsule=False
        self.post_asset=self.gym.load_asset(self.sim,str(Path(__file__).parent),'slalom_post.urdf',options)
        self._create_envs()

    def _get_env_origins(self):
        self.custom_origins=False
        self.env_origins=torch.zeros(self.num_envs,3,device=self.device)
        for i in range(self.num_envs):
            self.env_origins[i,0]=(i//4)*16
            self.env_origins[i,1]=(i%4)*16
        self.map_origins=self.env_origins.clone()

    def _reset_dofs(self,ids):
        self.dof_pos[ids]=self.default_dof_pos*(.9+.2*torch.rand(len(ids),self.num_dof,device=self.device))
        self.dof_vel[ids]=0
        actor_ids=self.robot_actor_ids[ids].contiguous()
        self.gym.set_dof_state_tensor_indexed(self.sim,gymtorch.unwrap_tensor(self.dof_state),gymtorch.unwrap_tensor(actor_ids),len(ids))

    def place(self,ids,xy,yaw):
        self._reset_dofs(ids)
        self.root_states[ids]=self.base_init_state
        self.root_states[ids,:2]=xy+self.env_origins[ids,:2]
        self.root_states[ids,2]=.36
        self.root_states[ids,3:7]=0
        self.root_states[ids,5]=torch.sin(yaw/2);self.root_states[ids,6]=torch.cos(yaw/2)
        self.root_states[ids,7:]=0
        actor_ids=self.robot_actor_ids[ids].contiguous()
        self.gym.set_actor_root_state_tensor_indexed(self.sim,gymtorch.unwrap_tensor(self.all_root_states),gymtorch.unwrap_tensor(actor_ids),len(ids))
        self.episode_length_buf[ids]=0
        self.actions[ids]=0;self.last_actions[ids]=0;self.commands[ids]=0
        self.refresh()

    def refresh(self):
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.base_quat=self.root_states[:,3:7]
        self.base_pos=self.root_states[:,:3]
        self.rpy=get_euler_xyz_in_tensor(self.base_quat)
        self.base_lin_vel=quat_rotate_inverse(self.base_quat,self.root_states[:,7:10])
        self.base_ang_vel=quat_rotate_inverse(self.base_quat,self.root_states[:,10:13])
        self.projected_gravity=quat_rotate_inverse(self.base_quat,self.gravity_vec)

    def locomotion_observation(self):
        phase=self.episode_length_buf*self.dt/.45*2*math.pi
        return torch.cat((self.base_lin_vel*self.obs_scales.lin_vel,
          self.base_ang_vel*self.obs_scales.ang_vel,self.projected_gravity,
          self.commands[:,:3]*self.commands_scale,
          (self.dof_pos-self.default_dof_pos)*self.obs_scales.dof_pos,
          self.dof_vel*self.obs_scales.dof_vel,self.actions,
          torch.sin(phase)[:,None],torch.cos(phase)[:,None]),dim=1)

    def control(self,command,policy,physics_callback=None):
        self.commands[:,:3]=command
        obs=self.locomotion_observation()
        with torch.no_grad():
            self.actions[:]=policy(obs).clamp(-self.cfg.normalization.clip_actions,self.cfg.normalization.clip_actions)
        for substep in range(self.cfg.control.decimation):
            self.torques=self._compute_torques(self.actions)
            self.gym.set_dof_actuation_force_tensor(self.sim,gymtorch.unwrap_tensor(self.torques.contiguous()))
            self.gym.simulate(self.sim);self.gym.fetch_results(self.sim,True)
            self.refresh()
            if physics_callback is not None: physics_callback()
        self.episode_length_buf+=1
        self.last_actions[:]=self.actions
        return obs

    def _create_envs(self):
        """ Creates environments:
             1. loads the robot URDF/MJCF asset,
             2. For each environment
                2.1 creates the environment,
                2.2 calls DOF and Rigid shape properties callbacks,
                2.3 create actor with these properties and add them to the env
             3. Store indices of different bodies of the robot
        """
        asset_path = self.cfg.asset.file.format(LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR)
        asset_root = os.path.dirname(asset_path)
        asset_file = os.path.basename(asset_path)

        asset_options = gymapi.AssetOptions()
        asset_options.default_dof_drive_mode = self.cfg.asset.default_dof_drive_mode
        asset_options.collapse_fixed_joints = self.cfg.asset.collapse_fixed_joints
        asset_options.replace_cylinder_with_capsule = self.cfg.asset.replace_cylinder_with_capsule
        asset_options.flip_visual_attachments = self.cfg.asset.flip_visual_attachments
        asset_options.fix_base_link = self.cfg.asset.fix_base_link
        asset_options.density = self.cfg.asset.density
        asset_options.angular_damping = self.cfg.asset.angular_damping
        asset_options.linear_damping = self.cfg.asset.linear_damping
        asset_options.max_angular_velocity = self.cfg.asset.max_angular_velocity
        asset_options.max_linear_velocity = self.cfg.asset.max_linear_velocity
        asset_options.armature = self.cfg.asset.armature
        asset_options.thickness = self.cfg.asset.thickness
        asset_options.disable_gravity = self.cfg.asset.disable_gravity

        robot_asset = self.gym.load_asset(self.sim, asset_root, asset_file, asset_options)
        self.num_dof = self.gym.get_asset_dof_count(robot_asset)
        self.num_bodies = self.gym.get_asset_rigid_body_count(robot_asset)
        dof_props_asset = self.gym.get_asset_dof_properties(robot_asset)
        rigid_shape_props_asset = self.gym.get_asset_rigid_shape_properties(robot_asset)

        # save body names from the asset
        body_names = self.gym.get_asset_rigid_body_names(robot_asset)
        self.dof_names = self.gym.get_asset_dof_names(robot_asset)
        self.num_bodies = len(body_names)
        self.num_dofs = len(self.dof_names)
        feet_names = [s for s in body_names if self.cfg.asset.foot_name in s]
        penalized_contact_names = []
        for name in self.cfg.asset.penalize_contacts_on:
            penalized_contact_names.extend([s for s in body_names if name in s])
        termination_contact_names = []
        for name in self.cfg.asset.terminate_after_contacts_on:
            termination_contact_names.extend([s for s in body_names if name in s])

        base_init_state_list = self.cfg.init_state.pos + self.cfg.init_state.rot + self.cfg.init_state.lin_vel + self.cfg.init_state.ang_vel
        self.base_init_state = to_torch(base_init_state_list, device=self.device, requires_grad=False)
        start_pose = gymapi.Transform()
        start_pose.p = gymapi.Vec3(*self.base_init_state[:3])

        self.robot_asset = robot_asset
        self.body_names = body_names
        self._get_env_origins()
        env_lower = gymapi.Vec3(0., 0., 0.)
        env_upper = gymapi.Vec3(0., 0., 0.)
        self.actor_handles = []
        self.envs = []
        for i in range(self.num_envs):
            # create env instance
            env_handle = self.gym.create_env(self.sim, env_lower, env_upper, int(np.sqrt(self.num_envs)))
            pos = self.env_origins[i].clone()
            pos[:2] += torch_rand_float(-1., 1., (2,1), device=self.device).squeeze(1)
            start_pose.p = gymapi.Vec3(*pos)

            rigid_shape_props = self._process_rigid_shape_props(rigid_shape_props_asset, i)
            self.gym.set_asset_rigid_shape_properties(robot_asset, rigid_shape_props)
            actor_handle = self.gym.create_actor(env_handle, robot_asset, start_pose, self.cfg.asset.name, i, self.cfg.asset.self_collisions, 0)
            dof_props = self._process_dof_props(dof_props_asset, i)
            self.gym.set_actor_dof_properties(env_handle, actor_handle, dof_props)
            body_props = self.gym.get_actor_rigid_body_properties(env_handle, actor_handle)
            body_props = self._process_rigid_body_props(body_props, i)
            self.gym.set_actor_rigid_body_properties(env_handle, actor_handle, body_props, recomputeInertia=True)
            # Each environment contains robot first, then six named fixed cylinders.
            for post_id, center in enumerate(self.pole_centers_np):
                pose = gymapi.Transform()
                pose.p = gymapi.Vec3(float(center[0]+self.env_origins[i,0]),
                                        float(center[1]+self.env_origins[i,1]), .05)
                self.gym.create_actor(env_handle,self.post_asset,pose,'post_'+str(post_id),i,0,0)
            self.envs.append(env_handle)
            self.actor_handles.append(actor_handle)

        self.feet_indices = torch.zeros(len(feet_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(feet_names)):
            self.feet_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], feet_names[i])

        self.penalised_contact_indices = torch.zeros(len(penalized_contact_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(penalized_contact_names)):
            self.penalised_contact_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], penalized_contact_names[i])

        self.termination_contact_indices = torch.zeros(len(termination_contact_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(termination_contact_names)):
            self.termination_contact_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], termination_contact_names[i])

    def _init_buffers(self):
        """ Initialize torch tensors which will contain simulation states and processed quantities
        """
        # get gym GPU state tensors
        actor_root_state = self.gym.acquire_actor_root_state_tensor(self.sim)
        dof_state_tensor = self.gym.acquire_dof_state_tensor(self.sim)
        net_contact_forces = self.gym.acquire_net_contact_force_tensor(self.sim)
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)

        # create some wrapper tensors for different slices
        self.all_root_states = gymtorch.wrap_tensor(actor_root_state)
        self.root_states = self.all_root_states.view(self.num_envs,7,13)[:,0,:]
        self.robot_actor_ids = torch.arange(self.num_envs,device=self.device,dtype=torch.int32)*7
        self.dof_state = gymtorch.wrap_tensor(dof_state_tensor)
        self.dof_pos = self.dof_state.view(self.num_envs, self.num_dof, 2)[..., 0]
        self.dof_vel = self.dof_state.view(self.num_envs, self.num_dof, 2)[..., 1]
        self.base_quat = self.root_states[:, 3:7]
        self.rpy = get_euler_xyz_in_tensor(self.base_quat)
        self.base_pos = self.root_states[:self.num_envs, 0:3]
        self.all_contact_forces = gymtorch.wrap_tensor(net_contact_forces).view(self.num_envs, -1, 3)
        self.contact_forces = self.all_contact_forces[:,:self.num_bodies,:] # shape: num_envs, num_bodies, xyz axis

        # initialize some data used later on
        self.common_step_counter = 0
        self.extras = {}
        self.noise_scale_vec = self._get_noise_scale_vec(self.cfg)
        self.gravity_vec = to_torch(get_axis_params(-1., self.up_axis_idx), device=self.device).repeat((self.num_envs, 1))
        self.forward_vec = to_torch([1., 0., 0.], device=self.device).repeat((self.num_envs, 1))
        self.torques = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.p_gains = torch.zeros(self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.d_gains = torch.zeros(self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.actions = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.last_actions = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.last_dof_vel = torch.zeros_like(self.dof_vel)
        self.last_root_vel = torch.zeros_like(self.root_states[:, 7:13])
        self.commands = torch.zeros(self.num_envs, self.cfg.commands.num_commands, dtype=torch.float, device=self.device, requires_grad=False) # x vel, y vel, yaw vel, heading
        self.commands_scale = torch.tensor([self.obs_scales.lin_vel, self.obs_scales.lin_vel, self.obs_scales.ang_vel], device=self.device, requires_grad=False,) # TODO change this
        self.feet_air_time = torch.zeros(self.num_envs, self.feet_indices.shape[0], dtype=torch.float, device=self.device, requires_grad=False)
        self.last_contacts = torch.zeros(self.num_envs, len(self.feet_indices), dtype=torch.bool, device=self.device, requires_grad=False)
        self.base_lin_vel = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
        self.base_ang_vel = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
        self.projected_gravity = quat_rotate_inverse(self.base_quat, self.gravity_vec)


        # joint positions offsets and PD gains
        self.default_dof_pos = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
        for i in range(self.num_dofs):
            name = self.dof_names[i]
            angle = self.cfg.init_state.default_joint_angles[name]
            self.default_dof_pos[i] = angle
            found = False
            for dof_name in self.cfg.control.stiffness.keys():
                if dof_name in name:
                    self.p_gains[i] = self.cfg.control.stiffness[dof_name]
                    self.d_gains[i] = self.cfg.control.damping[dof_name]
                    found = True
            if not found:
                self.p_gains[i] = 0.
                self.d_gains[i] = 0.
                if self.cfg.control.control_type in ["P", "V"]:
                    print(f"PD gain of joint {name} were not defined, setting them to zero")
        self.default_dof_pos = self.default_dof_pos.unsqueeze(0)
