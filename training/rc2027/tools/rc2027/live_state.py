"""Publish the actual Isaac Gym rollout state to a local Windows viewer."""
import json
import os
from pathlib import Path
import time


class LiveState:
    def __init__(self, env, path, realtime=False):
        self.env = env
        self.path = Path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.stop_path = self.path.with_suffix('.stop')
        self.realtime = realtime
        self.last_publish = 0.
        self.sequence = 0
        self.status = 'running'
        self.metrics = {'iteration':0}
        self.log_dir = None
        original_step = env.step

        def live_step(actions):
            start = time.monotonic()
            if self.stop_path.exists():
                raise KeyboardInterrupt('Live training window closed')
            result = original_step(actions)
            self.metrics['step_reward_mean'] = float(result[2].mean())
            self.publish()
            if self.realtime:
                time.sleep(max(0.,env.dt-(time.monotonic()-start)))
            return result
        env.step = live_step

    def attach_runner(self, runner):
        self.log_dir = runner.log_dir
        original_log = runner.log

        def live_log(values, *args, **kwargs):
            self.metrics.update(iteration=int(values['it'])+1,
                                loss_value=float(values['mean_value_loss']),
                                loss_surrogate=float(values['mean_surrogate_loss']))
            return original_log(values,*args,**kwargs)
        runner.log = live_log

    def publish(self, force=False):
        if not force and time.monotonic()-self.last_publish < 1/15:
            return
        env = self.env
        roots = env.root_states.detach().cpu().numpy().copy()
        roots[:,:3] -= env.map_origins.detach().cpu().numpy()
        self.sequence += 1
        snapshot = {'schema':1,'sequence':self.sequence,'timestamp':time.time(),
                    'status':self.status,'physics':'Isaac Gym CPU PhysX',
                    'num_envs':env.num_envs,'stations':env.station_names,
                    'sim_time':float(env.common_step_counter*env.dt),
                    'root_states_xyzw':roots.tolist(),
                    'dof_names':list(env.dof_names),
                    'joint_positions':env.dof_pos.detach().cpu().tolist(),
                    'metrics':self.metrics,'log_dir':self.log_dir}
        temporary = self.path.with_suffix('.tmp')
        try:
            temporary.write_text(json.dumps(snapshot,allow_nan=False),encoding='utf-8')
            os.replace(str(temporary),str(self.path))
            self.last_publish = time.monotonic()
        except (OSError, ValueError) as error:
            print('Live viewer state write skipped: '+str(error),flush=True)

    def finish(self, status):
        self.status = status
        self.publish(force=True)
