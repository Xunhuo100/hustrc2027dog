"""Phase-compatible transfer task for left/right 90-degree walking turns."""
import math
import numpy as np
import torch

from .rc2027_env import RC2027Go2
from .rc2027_config import RC2027Go2Cfg, RC2027Go2CfgPPO

TURN_STATIONS = {
    'turn_left': {'spawn':[0,0,0], 'path':[[1.,0],[1.,1.]], 'yaw':math.pi/2},
    'turn_right': {'spawn':[0,0,0], 'path':[[1.,0],[1.,-1.]], 'yaw':-math.pi/2},
    'flat': {'spawn':[0,0,0], 'path':[[1.6,0]], 'yaw':0.},
}


class TurnCfg(RC2027Go2Cfg):
    class env(RC2027Go2Cfg.env):
        num_envs = 12
        num_observations = 50
    class course(RC2027Go2Cfg.course):
        station = 'turn_mix'
        gait_period = .45
        heading_tolerance = .25
    class domain_rand(RC2027Go2Cfg.domain_rand):
        randomize_friction = False
    class rewards(RC2027Go2Cfg.rewards):
        base_height_target = .30
        class scales(RC2027Go2Cfg.rewards.scales):
            feet_air_time = 0.
            orientation = -1.5
            base_height = -1.
            tracking_ang_vel = 1.5
            route_progress = 5.
            time_cost = -3.


class TurnPPOCfg(RC2027Go2CfgPPO):
    class policy(RC2027Go2CfgPPO.policy):
        init_noise_std = .1
    class algorithm(RC2027Go2CfgPPO.algorithm):
        learning_rate = 1e-5
        schedule = 'fixed'
        entropy_coef = 0.
        clip_param = .1
        num_learning_epochs = 3
    class runner(RC2027Go2CfgPPO.runner):
        experiment_name = 'rc2027_turn'
        run_name = 'pretrained'
        max_iterations = 300
        save_interval = 50


class TurnEnv(RC2027Go2):
    def _reward_time_cost(self):
        return torch.ones(self.num_envs,device=self.device)

    def _get_env_origins(self):
        requested = self.cfg.course.station
        self.cfg.course.station = 'flat'
        super()._get_env_origins()
        self.cfg.course.station = requested
        names = ['turn_left','turn_right','flat'] if requested == 'turn_mix' else [requested]
        if any(n not in TURN_STATIONS for n in names):
            raise ValueError('Unknown turn station '+str(names))
        self.station_names = [names[i%len(names)] for i in range(self.num_envs)]
        paths = np.zeros((self.num_envs,2,2),dtype=np.float32)
        counts, headings = [], []
        for i,name in enumerate(self.station_names):
            route = TURN_STATIONS[name]['path']
            paths[i,:len(route)] = route
            paths[i,len(route):] = route[-1]
            counts.append(len(route))
            headings.append(TURN_STATIONS[name]['yaw'])
        self.route_paths = torch.tensor(paths,device=self.device)+self.map_origins[:,:2].unsqueeze(1)
        self.route_counts = torch.tensor(counts,device=self.device)
        self.goal_heading = torch.tensor(headings,device=self.device)

    def _yaw_error(self, ids):
        q = self.root_states[ids,3:7]
        yaw = torch.atan2(2*(q[:,3]*q[:,2]+q[:,0]*q[:,1]),1-2*(q[:,1]**2+q[:,2]**2))
        delta = self.goal_heading[ids]-yaw
        return torch.atan2(torch.sin(delta),torch.cos(delta))

    def _resample_commands(self, ids):
        super()._resample_commands(ids)
        near_goal = (self.route_index[ids] == self.route_counts[ids]-1) & (
            torch.norm(self.route_paths[ids,self.route_index[ids]]-self.root_states[ids,:2],dim=1)<self.cfg.course.waypoint_radius)
        selected = ids[near_goal]
        self.commands[selected,0] = 0
        self.commands[selected,2] = torch.clamp(2*self._yaw_error(selected),-1.,1.)

    def _post_physics_step_callback(self):
        previous_index = self.route_index.clone()
        super()._post_physics_step_callback()
        self.course_success &= torch.abs(self._yaw_error(self.all_ids)) < self.cfg.course.heading_tolerance
        self.waypoint_reached &= (self.route_index != previous_index) | self.course_success

    def compute_observations(self):
        phase = (self.episode_length_buf*self.dt)%self.cfg.course.gait_period/self.cfg.course.gait_period*2*math.pi
        self.obs_buf = torch.cat((self.base_lin_vel*self.obs_scales.lin_vel,
            self.base_ang_vel*self.obs_scales.ang_vel,self.projected_gravity,
            self.commands[:,:3]*self.commands_scale,
            (self.dof_pos-self.default_dof_pos)*self.obs_scales.dof_pos,
            self.dof_vel*self.obs_scales.dof_vel,self.actions,
            torch.sin(phase).unsqueeze(1),torch.cos(phase).unsqueeze(1)),dim=-1)
        if self.add_noise:
            self.obs_buf += (2*torch.rand_like(self.obs_buf)-1)*self.noise_scale_vec
