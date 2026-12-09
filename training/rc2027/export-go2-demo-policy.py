"""Run with the existing WSL PyTorch environment to export this MLP."""
from pathlib import Path
import numpy as np
import torch
import argparse

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--robot', choices=['go2', 'go2w'], default='go2')
args = parser.parse_args()
num_obs, num_actions = (62, 16) if args.robot == 'go2w' else (50, 12)
source = root / f'unitree_rl_gym_team/logs/rough_{args.robot}/exported/policies/policy_1.pt'
policy = torch.jit.load(str(source), map_location='cpu').eval()
arrays = {key: value.detach().numpy() for key, value in policy.state_dict().items()}
rng = np.random.RandomState(42)
assert arrays['0.weight'].shape[1] == num_obs
assert arrays['6.weight'].shape[0] == num_actions
observations = rng.normal(size=(32, num_obs)).astype(np.float32)
with torch.no_grad():
    expected = policy(torch.from_numpy(observations)).numpy()
actual = observations
for layer in (0, 2, 4, 6):
    actual = actual @ arrays[f'{layer}.weight'].T + arrays[f'{layer}.bias']
    if layer != 6:
        actual = np.where(actual > 0, actual, np.expm1(np.minimum(actual, 0)))
error = float(np.max(np.abs(actual - expected)))
assert error < 1e-4, error
out = root / f'.{args.robot}-policy-demo'
out.mkdir(exist_ok=True)
np.savez(out / 'policy.npz', **arrays)
print(f'{args.robot} policy {num_obs} -> {num_actions} verified against TorchScript: max error {error:.8g}', flush=True)
