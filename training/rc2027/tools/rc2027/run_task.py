"""Train, smoke-check or play RC2027 with the existing WSL Isaac Gym stack."""
import argparse
import json
from pathlib import Path
import sys

import isaacgym  # Must be imported before torch.
import torch

from legged_gym.envs import task_registry
from legged_gym.envs.rc2027.map_asset import ASSET_DIR
from legged_gym.envs.rc2027.rc2027_config import STATIONS
from legged_gym.envs.rc2027.turn_env import TURN_STATIONS
from legged_gym.utils import get_args
from legged_gym.utils.helpers import class_to_dict
from live_state import LiveState


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--mode',choices=['train','smoke','play'],default='train')
    parser.add_argument('--station',choices=['all','turn_mix']+sorted(set(STATIONS)|set(TURN_STATIONS)),default=None)
    parser.add_argument('--steps',type=int,default=128)
    parser.add_argument('--checkpoint-path',type=Path)
    parser.add_argument('--live-state',type=Path)
    parser.add_argument('--live-real-time',action='store_true')
    opts, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0]]+remaining
    if not any(a.startswith('--sim_device') for a in remaining):
        sys.argv += ['--sim_device=cpu']
    if not any(a.startswith('--rl_device') for a in remaining):
        sys.argv += ['--rl_device=cpu']
    if not any(a.startswith('--pipeline') for a in remaining):
        sys.argv += ['--pipeline=cpu']
    if not any(a.startswith('--num_envs') for a in remaining):
        sys.argv += ['--num_envs=8']
    if (opts.mode == 'smoke' or opts.live_state) and '--headless' not in remaining:
        sys.argv += ['--headless']
    args = get_args()
    args.task = 'rc2027_turn' if args.task == 'rc2027_turn' else 'rc2027_go2'
    cfg, train_cfg = task_registry.get_cfgs(args.task)
    if args.num_envs < 1:
        raise ValueError('num_envs must be positive')
    if args.rl_device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('This PyTorch has no CUDA support; use --rl_device=cpu')
    cfg.course.station = opts.station or cfg.course.station
    train_cfg.runner.run_name = cfg.course.station
    env, _ = task_registry.make_env(args.task,args=args,env_cfg=cfg)
    report_dir = ASSET_DIR/'checks'
    report_dir.mkdir(exist_ok=True)
    live = LiveState(env,opts.live_state,opts.live_real_time) if opts.live_state else None
    live_status = 'error'
    try:
        if opts.mode == 'smoke':
            obs, _ = env.reset()
            assert tuple(obs.shape) == (env.num_envs,env.num_obs)
            max_contact = 0.
            for _ in range(opts.steps):
                obs, _, rewards, _, _ = env.step(torch.zeros(env.num_envs,12,device=env.device))
                assert torch.isfinite(obs).all() and torch.isfinite(rewards).all()
                assert torch.isfinite(env.root_states).all()
                max_contact = max(max_contact,float(env.contact_forces.norm(dim=-1).max()))
            assert max_contact > 1., 'No physical contact observed'
            # Exercise exact station reset, goal and boundary logic independently
            # of whether an untrained zero-action robot happens to reach a goal.
            ids = torch.arange(env.num_envs,device=env.device)
            env.reset_idx(ids)
            expected = env.map_origins+env.station_spawns
            assert torch.all(torch.abs(env.root_states[:,:2]-expected[:,:2]) <= cfg.course.spawn_jitter+1e-5)
            env.contact_forces[:] = 0
            env.rpy[:] = 0
            env.check_termination()
            assert not env.reset_buf.any(), 'Safe station reset was terminated'
            env.root_states[0,0] = env.map_origins[0,0]+7.1
            env.check_termination()
            assert env.reset_buf[0]
            env.reset_idx(ids)
            env.route_index[0] = env.route_counts[0]-1
            env.root_states[0,:2] = env.route_paths[0,env.route_index[0]]
            env._post_physics_step_callback()
            env.check_termination()
            assert env.course_success[0] and env.reset_buf[0] and env.time_out_buf[0]
            env.reset_idx(ids)
            train_cfg.runner.num_steps_per_env = 24
            train_cfg.algorithm.num_mini_batches = 2
            train_cfg.algorithm.num_learning_epochs = 2
            args.max_iterations = 2
        if opts.mode == 'play' and opts.checkpoint_path is None:
            raise ValueError('play requires --checkpoint-path /path/model_N.pt')
        runner, train_cfg = task_registry.make_alg_runner(env,name=args.task,args=args,train_cfg=train_cfg)
        Path(runner.log_dir).mkdir(parents=True,exist_ok=True)
        if live:
            live.attach_runner(runner)
        provenance = {'environment':class_to_dict(cfg),'training':class_to_dict(train_cfg),
                      'map_mesh_sha256':json.loads((ASSET_DIR/'manifest.json').read_text())['mesh_sha256'],
                      'station':cfg.course.station,'mode':opts.mode,'sim_device':args.sim_device,
                      'rl_device':args.rl_device,'observation_dim':env.num_obs,
                      'observation_note':'Proprioception and commands; phase included for 50-D transfer task; no terrain perception'}
        (Path(runner.log_dir)/'deployment_config.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
        if opts.mode == 'play':
            runner.load(str(opts.checkpoint_path),load_optimizer=False)
            policy = runner.get_inference_policy(device=env.device)
            with torch.inference_mode():
                obs = env.get_observations()
                for _ in range(opts.steps):
                    obs, *_ = env.step(policy(obs))
        else:
            before = [p.detach().clone() for p in runner.alg.actor_critic.parameters()]
            runner.learn(num_learning_iterations=train_cfg.runner.max_iterations,init_at_random_ep_len=False)
            if opts.mode == 'smoke':
                parameters = list(runner.alg.actor_critic.parameters())
                assert all(torch.isfinite(p).all() for p in parameters)
                assert any(not torch.equal(a,b) for a,b in zip(before,parameters)), 'PPO did not update parameters'
                checkpoint = Path(runner.log_dir)/'model_2.pt'
                runner.load(str(checkpoint))
                report = {'passed':True,'num_envs':env.num_envs,'stations':env.station_names,
                          'map_meshes':env.map_mesh_count,'finite_steps':opts.steps,
                          'observation_shape':list(obs.shape),'max_contact_force_n':max_contact,
                          'reset_boundary_and_goal_checks':True,'ppo_updates':2,
                          'checkpoint_reloaded':str(checkpoint),'sim_device':args.sim_device,
                          'rl_device':args.rl_device,'mesh_sha256':provenance['map_mesh_sha256'],
                          'note':'Infrastructure smoke test; not trained obstacle performance.'}
                (report_dir/'training_smoke.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
                print('RC2027_SMOKE_RESULT '+json.dumps(report))
        live_status = 'completed'
    except KeyboardInterrupt:
        live_status = 'stopped'
        if 'runner' in locals():
            if live:
                runner.current_learning_iteration = int(live.metrics.get('iteration',0))
            interrupted = Path(runner.log_dir)/'model_interrupted.pt'
            runner.save(str(interrupted))
            print('Training stopped; saved '+str(interrupted),flush=True)
    finally:
        if live:
            live.finish(live_status)
        if 'runner' in locals() and runner.writer is not None:
            runner.writer.close()
        if env.viewer is not None:
            env.gym.destroy_viewer(env.viewer)
        env.gym.destroy_sim(env.sim)


if __name__ == '__main__':
    main()
