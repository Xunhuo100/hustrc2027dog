"""Deterministic policy evaluation with terminal states captured before reset."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import isaacgym
import numpy as np
import torch

from legged_gym.envs import task_registry
from legged_gym.envs.rc2027.map_asset import ASSET_DIR
from legged_gym.envs.rc2027.rc2027_config import STATIONS
from legged_gym.envs.rc2027.turn_env import TURN_STATIONS
from legged_gym.utils import get_args


def parse_options():
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--episodes-per-env',type=int,default=5)
    parser.add_argument('--station',choices=sorted(set(STATIONS)|set(TURN_STATIONS)),default='slalom')
    parser.add_argument('--task',choices=['rc2027_go2','rc2027_turn'],default='rc2027_go2')
    parser.add_argument('--num-envs',type=int,default=4)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--policy-format',choices=['checkpoint','torchscript-phase'],default='checkpoint')
    parser.add_argument('--phase-period',type=float,default=.45)
    return parser.parse_args()


def main(options=None):
    options = options or parse_options()
    stations = {**STATIONS,**TURN_STATIONS}
    options.output.mkdir(parents=True,exist_ok=True)
    sys.argv = [sys.argv[0],'--headless','--sim_device=cpu','--rl_device=cpu',
                '--pipeline=cpu','--num_envs='+str(options.num_envs),'--seed='+str(options.seed)]
    args = get_args()
    cfg, train_cfg = task_registry.get_cfgs(options.task)
    cfg.seed = options.seed
    train_cfg.seed = options.seed
    cfg.course.station = options.station
    cfg.noise.add_noise = False
    cfg.domain_rand.randomize_friction = False
    cfg.domain_rand.push_robots = False
    env, _ = task_registry.make_env(options.task,args=args,env_cfg=cfg)
    try:
        runner, _ = task_registry.make_alg_runner(env,args=args,train_cfg=train_cfg,log_root=None)
        if options.policy_format == 'checkpoint':
            runner.load(str(options.checkpoint),load_optimizer=False)
            policy = runner.get_inference_policy(device=env.device)
            evaluated_module = runner.alg.actor_critic
            checkpoint_iteration = runner.current_learning_iteration
        else:
            evaluated_module = torch.jit.load(str(options.checkpoint),map_location=env.device).eval()
            assert evaluated_module.state_dict()['0.weight'].shape[1] == 50
            expected_order = [leg+'_'+joint+'_joint' for leg in ('FL','FR','RL','RR')
                              for joint in ('hip','thigh','calf')]
            assert env.dof_names == expected_order, env.dof_names
            assert np.isclose(env.cfg.control.action_scale,.25) and np.isclose(env.dt,.02)
            def policy(obs):
                phase = (env.episode_length_buf*env.dt)%options.phase_period/options.phase_period
                phase = phase*2*np.pi
                obs50 = torch.cat((obs,torch.sin(phase).unsqueeze(1),torch.cos(phase).unsqueeze(1)),dim=1) if obs.shape[1] == 48 else obs
                assert obs50.shape[1] == 50
                action = evaluated_module(obs50)
                assert action.shape == (env.num_envs,12)
                return action
            checkpoint_iteration = None  # Exported actor does not encode training iteration.
        before = [p.detach().clone() for p in evaluated_module.parameters()]
        counts = np.zeros(env.num_envs,dtype=int)
        lengths = np.zeros(env.num_envs,dtype=float)
        reached = np.zeros(env.num_envs,dtype=int)
        max_forward = np.zeros(env.num_envs,dtype=float)
        first_leg = np.array(stations[options.station]['path'][0])-np.array(stations[options.station]['spawn'][:2])
        first_leg = first_leg/np.linalg.norm(first_leg)
        lateral_axis = np.array([-first_leg[1],first_leg[0]])
        previous = (env.root_states[:,:2]-env.map_origins[:,:2]).cpu().numpy().copy()
        episode_starts = previous.copy()
        records, trajectory = [], []
        original_check = env.check_termination

        def capture_terminal():
            original_check()
            local = (env.root_states[:,:3]-env.map_origins).cpu().numpy()
            done = env.reset_buf.cpu().numpy()
            route_index = env.route_index.cpu().numpy()
            for index in range(env.num_envs):
                if counts[index] >= options.episodes_per_env:
                    continue
                lengths[index] += np.linalg.norm(local[index,:2]-previous[index])
                reached[index] = max(reached[index],int(route_index[index]))
                previous[index] = local[index,:2]
                delta = local[index,:2]-episode_starts[index]
                forward = float(delta @ first_leg)
                max_forward[index] = max(max_forward[index],forward)
                if env.episode_length_buf[index]%5 == 0 or done[index]:
                    trajectory.append([index,int(counts[index]),float(env.episode_length_buf[index]*env.dt),
                                       *local[index].tolist(),int(route_index[index])])
                if not done[index]:
                    continue
                roll,pitch = env.rpy[index,:2].tolist()
                contact = bool((torch.norm(env.contact_forces[index,env.termination_contact_indices],dim=-1)>1).any())
                success = bool(env.course_success[index])
                reasons = []
                if success: reasons.append('guide_route_complete')
                if not success and bool(env.time_out_buf[index]): reasons.append('time_limit')
                if contact: reasons.append('base_contact')
                if abs(roll)>.8 or abs(pitch)>1: reasons.append('excess_tilt')
                if abs(local[index,0])>6.85 or abs(local[index,1])>2.85: reasons.append('out_of_bounds')
                if local[index,2]<.08: reasons.append('low_base')
                records.append({'env':index,'episode':int(counts[index]),'success':success,
                    'reasons':reasons,'duration_s':float(env.episode_length_buf[index]*env.dt),
                    'waypoints_reached':len(stations[options.station]['path']) if success else int(reached[index]),
                    'path_length_m':float(lengths[index]),'net_displacement_m':float(np.linalg.norm(local[index,:2]-episode_starts[index])),
                    'forward_displacement_m':forward,'max_forward_progress_m':float(max_forward[index]),
                    'lateral_displacement_m':float(delta @ lateral_axis),
                    'final_xyz':local[index].tolist(),'final_roll_pitch':[roll,pitch]})
                counts[index] += 1
                lengths[index] = 0
                reached[index] = 0
                max_forward[index] = 0
        env.check_termination = capture_terminal
        original_reset = env._reset_root_states

        def track_spawn(ids):
            original_reset(ids)
            local = (env.root_states[:,:2]-env.map_origins[:,:2]).cpu().numpy()
            for index in ids.cpu().tolist():
                previous[index] = local[index]
                episode_starts[index] = local[index]
        env._reset_root_states = track_spawn
        obs = env.get_observations()
        max_steps = options.episodes_per_env*(int(env.max_episode_length)+3)
        with torch.inference_mode():
            for step in range(max_steps):
                obs, *_ = env.step(policy(obs))
                if not torch.isfinite(obs).all():
                    raise RuntimeError('Non-finite policy observation during evaluation')
                if (counts >= options.episodes_per_env).all():
                    break
        assert len(records) == env.num_envs*options.episodes_per_env
        assert all(torch.equal(p,q) for p,q in zip(before,evaluated_module.parameters()))
        reasons = {}
        for record in records:
            for reason in record['reasons']:
                reasons[reason] = reasons.get(reason,0)+1
        report = {'checkpoint':str(options.checkpoint),'checkpoint_sha256':hashlib.sha256(options.checkpoint.read_bytes()).hexdigest(),
                  'checkpoint_iteration':checkpoint_iteration,'station':options.station,
                  'policy_format':options.policy_format,
                  'phase_period_s':options.phase_period if options.policy_format == 'torchscript-phase' else None,
                  'episodes':len(records),'successes':sum(r['success'] for r in records),
                  'success_rate':sum(r['success'] for r in records)/len(records),
                  'mean_duration_s':float(np.mean([r['duration_s'] for r in records])),
                  'mean_path_length_m':float(np.mean([r['path_length_m'] for r in records])),
                  'mean_forward_displacement_m':float(np.mean([r['forward_displacement_m'] for r in records])),
                  'max_forward_progress_m':max(r['max_forward_progress_m'] for r in records),
                  'max_waypoints_reached':max(r['waypoints_reached'] for r in records),
                  'total_waypoints':len(stations[options.station]['path']),'termination_reasons':reasons,
                  'seed':options.seed,'noise':False,'randomized_friction':False,'spawn_jitter_m':cfg.course.spawn_jitter,
                  'policy_updated':False,'episode_time_limit_s':cfg.env.episode_length_s,
                  'criterion':'Existing guide waypoints; no official competition acceptance',
                  'mesh_sha256':json.loads((ASSET_DIR/'manifest.json').read_text())['mesh_sha256'],
                  'records':records}
        (options.output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        with (options.output/'trajectory.csv').open('w',newline='',encoding='utf-8') as handle:
            writer = csv.writer(handle)
            writer.writerow(['env','episode','time_s','x','y','z','next_waypoint'])
            writer.writerows(trajectory)
        print('POLICY_EVALUATION '+json.dumps({k:v for k,v in report.items() if k!='records'}),flush=True)
        return report
    finally:
        env.gym.destroy_sim(env.sim)


if __name__ == '__main__':
    main()
