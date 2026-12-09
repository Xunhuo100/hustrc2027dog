"""Pretrained-actor transfer, controlled PPO fine-tuning and regression evaluation."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import isaacgym
import torch

from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs import task_registry
from legged_gym.envs.rc2027.turn_env import TurnCfg, TurnPPOCfg
from legged_gym.utils import get_args
from legged_gym.utils.helpers import class_to_dict
from evaluate_slalom import main as evaluate


def suite(checkpoint, output, policy_format):
    reports = {}
    for station in ['turn_left','turn_right','flat']:
        options = SimpleNamespace(checkpoint=Path(checkpoint),output=output/station,
            episodes_per_env=5,station=station,task='rc2027_turn',num_envs=4,seed=42,
            policy_format=policy_format,phase_period=.45)
        reports[station] = evaluate(options)
    return reports


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--iterations',type=int,default=300)
    parser.add_argument('--num-envs',type=int,default=12)
    parser.add_argument('--output-name',default='turn_finetune')
    options = parser.parse_args()
    workspace = Path(LEGGED_GYM_ROOT_DIR).parent
    source = workspace/'unitree_rl_gym_team/logs/rough_go2/exported/policies/policy_1.pt'
    output = Path(LEGGED_GYM_ROOT_DIR)/'resources/terrains/rc2027/checks'/options.output_name
    output.mkdir(parents=True,exist_ok=True)
    baseline = suite(source,output/'baseline','torchscript-phase')
    print('TURN_BASELINE_COMPLETE',flush=True)
    sys.argv = [sys.argv[0],'--headless','--sim_device=cpu','--rl_device=cpu',
                '--pipeline=cpu','--num_envs='+str(options.num_envs),'--seed=17']
    args = get_args()
    cfg, train_cfg = TurnCfg(), TurnPPOCfg()
    cfg.seed = 17
    train_cfg.seed = 17
    env, _ = task_registry.make_env('rc2027_turn',args=args,env_cfg=cfg)
    try:
        runner, train_cfg = task_registry.make_alg_runner(env,args=args,train_cfg=train_cfg)
        log = Path(runner.log_dir)
        log.mkdir(parents=True,exist_ok=True)
        source_actor = torch.jit.load(str(source),map_location='cpu').eval()
        runner.alg.actor_critic.actor.load_state_dict(source_actor.state_dict(),strict=True)
        actor = runner.alg.actor_critic.actor
        probe = torch.randn(32,50)
        with torch.no_grad():
            assert torch.max(torch.abs(actor(probe)-source_actor(probe))) < 1e-6
        runner.alg.actor_critic.std.requires_grad_(False)
        runner.alg.optimizer = torch.optim.Adam([
            {'params':actor.parameters(),'lr':1e-5},
            {'params':runner.alg.actor_critic.critic.parameters(),'lr':3e-4}])
        original_actor = [p.detach().clone() for p in actor.parameters()]
        initial = log/'model_pretrained_init.pt'
        runner.save(str(initial))
        metadata = {'source_actor':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
                    'task':'rc2027_turn','observation_dim':50,'gait_period_s':.45,
                    'actor_lr':1e-5,'critic_lr':3e-4,'fixed_action_noise_std':.1,
                    'critic_warmup_updates':20,'actor_finetune_updates':options.iterations,
                    'environment':class_to_dict(cfg),'training':class_to_dict(train_cfg)}
        (log/'transfer_config.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
        # Value-function warmup cannot modify the imported walking actor.
        for parameter in actor.parameters(): parameter.requires_grad_(False)
        runner.learn(num_learning_iterations=20,init_at_random_ep_len=False)
        assert all(torch.equal(p,q) for p,q in zip(original_actor,actor.parameters()))
        for parameter in actor.parameters(): parameter.requires_grad_(True)
        runner.learn(num_learning_iterations=options.iterations,init_at_random_ep_len=False)
        assert any(not torch.equal(p,q) for p,q in zip(original_actor,actor.parameters()))
        assert all(torch.isfinite(p).all() for p in runner.alg.actor_critic.parameters())
        final = log/('model_'+str(runner.current_learning_iteration)+'.pt')
        actor_script = log/'turn_policy.pt'
        torch.jit.script(copy.deepcopy(actor).cpu().eval()).save(str(actor_script))
        print('TURN_TRAINING_COMPLETE '+str(final),flush=True)
    finally:
        if 'runner' in locals() and runner.writer is not None: runner.writer.close()
        env.gym.destroy_sim(env.sim)
    after = suite(final,output/'finetuned','checkpoint')
    summary = {'source_actor':str(source),'initial_checkpoint':str(initial),
               'finetuned_checkpoint':str(final),'exported_actor':str(actor_script),
               'baseline':{k:{n:r[n] for n in ['episodes','successes','mean_duration_s','termination_reasons']} for k,r in baseline.items()},
               'finetuned':{k:{n:r[n] for n in ['episodes','successes','mean_duration_s','termination_reasons']} for k,r in after.items()}}
    summary['flat_regression_pass'] = after['flat']['successes'] >= baseline['flat']['successes']
    summary['turn_success_not_worse'] = sum(after[k]['successes'] for k in ['turn_left','turn_right']) >= sum(baseline[k]['successes'] for k in ['turn_left','turn_right'])
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('TURN_FINETUNE_SUMMARY '+json.dumps(summary),flush=True)


if __name__ == '__main__':
    main()
