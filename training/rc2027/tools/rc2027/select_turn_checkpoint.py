"""Compare intermediate snapshots, then validate the selected actor on another seed."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import isaacgym
import torch

from evaluate_slalom import main as evaluate
from finetune_turn import suite


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    root = args.run.parents[3]
    source = root/'unitree_rl_gym_team/logs/rough_go2/exported/policies/policy_1.pt'
    training_summary = json.loads((args.output/'summary.json').read_text())
    baseline = training_summary['baseline']
    final_name = Path(training_summary['finetuned_checkpoint']).name
    comparison = {}
    best = None
    for name in ['model_50.pt','model_100.pt','model_200.pt',final_name]:
        cached = args.output/'finetuned' if name == final_name else args.output/'candidates'/Path(name).stem
        reports = [cached/station/'report.json' for station in ['turn_left','turn_right','flat']]
        expected_hash = hashlib.sha256((args.run/name).read_bytes()).hexdigest()
        if all(p.exists() for p in reports) and all(json.loads(p.read_text())['checkpoint_sha256']==expected_hash for p in reports):
            report = {json.loads(p.read_text())['station']:json.loads(p.read_text()) for p in reports}
        else:
            report = suite(args.run/name,cached,'checkpoint')
        valid = all(report[k]['successes'] == 20 for k in report)
        ratio = sum(report[k]['mean_duration_s']/baseline[k]['mean_duration_s'] for k in report)/3
        comparison[name] = {'successes':{k:r['successes'] for k,r in report.items()},
                            'mean_duration_s':{k:r['mean_duration_s'] for k,r in report.items()},
                            'all_pass':valid,'mean_time_ratio':ratio}
        if valid and (best is None or ratio < best[1]):
            best = (name,ratio)
    selection = {'candidates':comparison,'best_candidate':best[0] if best else None,
                 'improves_training_seed_time':best is not None and best[1]<1.,'promote_candidate':False}
    if best and best[1]<1.:
        heldout = {}
        for label,checkpoint,fmt in [('original',source,'torchscript-phase'),('candidate',args.run/best[0],'checkpoint')]:
            heldout[label] = {}
            for station in ['turn_left','turn_right','flat']:
                opts = SimpleNamespace(checkpoint=checkpoint,output=args.output/'heldout'/label/station,
                    episodes_per_env=5,station=station,task='rc2027_turn',num_envs=4,seed=84,
                    policy_format=fmt,phase_period=.45)
                report = evaluate(opts)
                heldout[label][station] = {k:report[k] for k in ['successes','episodes','mean_duration_s']}
        selection['heldout_seed84'] = heldout
        selection['heldout_success_not_worse'] = all(heldout['candidate'][k]['successes']>=heldout['original'][k]['successes'] for k in heldout['candidate'])
        selection['heldout_mean_time_ratio'] = sum(heldout['candidate'][k]['mean_duration_s']/heldout['original'][k]['mean_duration_s'] for k in heldout['candidate'])/3
        selection['promote_candidate'] = bool(selection['improves_training_seed_time'] and selection['heldout_success_not_worse'] and selection['heldout_mean_time_ratio']<1.)
        # Keep the selected fine-tuned snapshot independently, even if it is not promoted.
        checkpoint = torch.load(str(args.run/best[0]),map_location='cpu')
        if best[0] != final_name:
            checkpoint['iter'] = int(Path(best[0]).stem.split('_')[-1])+1
        checkpoint['infos'] = {'selected_from':best[0],'automatic_promotion':selection['promote_candidate']}
        torch.save(checkpoint,str(args.run/'model_selected.pt'))
        selected_actor = torch.jit.load(str(source),map_location='cpu').eval()
        selected_actor.load_state_dict({key[len('actor.'):]:value for key,value in checkpoint['model_state_dict'].items() if key.startswith('actor.')},strict=True)
        selected_actor.save(str(args.run/'turn_selected_policy.pt'))
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'selection.json').write_text(json.dumps(selection,indent=2),encoding='utf-8')
    print('TURN_CHECKPOINT_SELECTION '+json.dumps(selection),flush=True)


if __name__ == '__main__':
    main()
