"""Full 3-D static map per robot, with station resets and guide commands."""
import math

import numpy as np
from isaacgym import gymapi, gymtorch
import torch

from legged_gym.envs.base.legged_robot import LeggedRobot
from .map_asset import add_map, load_meshes
from .rc2027_config import STATIONS


class RC2027Go2(LeggedRobot):
    def create_sim(self):
        self.up_axis_idx = 2
        self.sim = self.gym.create_sim(self.sim_device_id,self.graphics_device_id,
                                       self.physics_engine,self.sim_params)
        if self.sim is None:
            raise RuntimeError('Isaac Gym failed to create RC2027 simulation')
        spacing = self.cfg.course.tile_spacing
        if spacing[0] < 16 or spacing[1] < 8:
            raise ValueError('Map copies need at least 16 x 8 m spacing')
        cols = max(1, math.ceil(math.sqrt(self.num_envs)))
        self.map_origins_np = np.array([(i//cols*spacing[0],i%cols*spacing[1],0.)
                                        for i in range(self.num_envs)],dtype=np.float32)
        meshes = load_meshes()
        for origin in self.map_origins_np:
            add_map(self.gym,self.sim,meshes,origin)
        self.map_mesh_count = len(meshes)*self.num_envs
        self._create_envs()

    def _get_env_origins(self):
        self.custom_origins = False
        self.env_origins = torch.tensor(self.map_origins_np,device=self.device)
        # The base creates actors with +/-1 m jitter around these origins, then
        # our reset places them at safe station poses before any simulation step.
        self.env_origins[:,2] = self.cfg.init_state.pos[2]
        self.map_origins = torch.tensor(self.map_origins_np,device=self.device)
        names = [k for k in STATIONS if k != 'flat'] if self.cfg.course.station == 'all' else [self.cfg.course.station]
        if any(k not in STATIONS for k in names):
            raise ValueError('Unknown station '+str(names))
        self.station_names = [names[i%len(names)] for i in range(self.num_envs)]
        self.station_spawns = torch.tensor([STATIONS[n]['spawn'] for n in self.station_names],device=self.device)
        max_points = max(len(STATIONS[n]['path']) for n in names)
        paths = np.zeros((self.num_envs,max_points,2),dtype=np.float32)
        counts = []
        for i,n in enumerate(self.station_names):
            route = STATIONS[n]['path']
            paths[i,:len(route)] = route
            paths[i,len(route):] = route[-1]
            counts.append(len(route))
        self.route_paths = torch.tensor(paths,device=self.device)+self.map_origins[:,:2].unsqueeze(1)
        self.route_counts = torch.tensor(counts,device=self.device)
        self.route_index = torch.zeros(self.num_envs,dtype=torch.long,device=self.device)
        self.route_distance = torch.zeros(self.num_envs,device=self.device)
        self.route_progress = torch.zeros(self.num_envs,device=self.device)
        self.waypoint_reached = torch.zeros(self.num_envs,dtype=torch.bool,device=self.device)
        self.course_success = torch.zeros_like(self.waypoint_reached)
        self.all_ids = torch.arange(self.num_envs,device=self.device)

    def _reset_root_states(self, env_ids):
        self.route_index[env_ids] = 0
        self.root_states[env_ids] = self.base_init_state
        self.root_states[env_ids,:3] = self.map_origins[env_ids]+self.station_spawns[env_ids]
        self.root_states[env_ids,2] += self.cfg.init_state.pos[2]
        jitter = self.cfg.course.spawn_jitter
        self.root_states[env_ids,:2] += (torch.rand(len(env_ids),2,device=self.device)*2-1)*jitter
        delta = self.route_paths[env_ids,0]-self.root_states[env_ids,:2]
        yaw = torch.atan2(delta[:,1],delta[:,0])
        self.root_states[env_ids,3:7] = 0
        self.root_states[env_ids,5] = torch.sin(yaw/2)
        self.root_states[env_ids,6] = torch.cos(yaw/2)
        self.root_states[env_ids,7:13] = 0
        self.route_distance[env_ids] = torch.norm(delta,dim=1)
        self.route_progress[env_ids] = 0
        self.waypoint_reached[env_ids] = False
        self.course_success[env_ids] = False
        ids = env_ids.to(torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(self.sim,gymtorch.unwrap_tensor(self.root_states),
                                                     gymtorch.unwrap_tensor(ids),len(ids))

    def _resample_commands(self, env_ids):
        target = self.route_paths[env_ids,self.route_index[env_ids]]
        delta = target-self.root_states[env_ids,:2]
        yaw = torch.atan2(2*(self.root_states[env_ids,6]*self.root_states[env_ids,5]+
                            self.root_states[env_ids,3]*self.root_states[env_ids,4]),
                          1-2*(self.root_states[env_ids,4]**2+self.root_states[env_ids,5]**2))
        error = torch.atan2(torch.sin(torch.atan2(delta[:,1],delta[:,0])-yaw),
                            torch.cos(torch.atan2(delta[:,1],delta[:,0])-yaw))
        self.commands[env_ids] = 0
        self.commands[env_ids,0] = self.cfg.course.command_speed*torch.clamp(torch.cos(error),min=0)
        self.commands[env_ids,2] = torch.clamp(2*error,-1.,1.)

    def _post_physics_step_callback(self):
        delta = self.route_paths[self.all_ids,self.route_index]-self.root_states[:,:2]
        distance = torch.norm(delta,dim=1)
        self.route_progress[:] = torch.clamp((self.route_distance-distance)/self.dt,-2.,2.)
        self.waypoint_reached[:] = distance < self.cfg.course.waypoint_radius
        self.course_success[:] = self.waypoint_reached & (self.route_index == self.route_counts-1)
        self.route_index[:] = torch.minimum(self.route_index+self.waypoint_reached.long(),self.route_counts-1)
        self.route_distance[:] = torch.norm(self.route_paths[self.all_ids,self.route_index]-self.root_states[:,:2],dim=1)
        self._resample_commands(self.all_ids)

    def check_termination(self):
        super().check_termination()
        local = self.root_states[:,:3]-self.map_origins
        outside = (torch.abs(local[:,0])>6.85) | (torch.abs(local[:,1])>2.85) | (local[:,2]<.08)
        self.time_out_buf |= self.course_success
        self.reset_buf |= outside | self.course_success

    def reset_idx(self, env_ids):
        successes = self.course_success[env_ids].float().mean() if len(env_ids) else None
        super().reset_idx(env_ids)
        if successes is not None:
            self.extras['episode']['guide_route_success'] = successes

    def _reward_route_progress(self):
        return self.route_progress

    def _reward_waypoint(self):
        return self.waypoint_reached.float()
