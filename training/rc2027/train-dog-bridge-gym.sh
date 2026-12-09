#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export LD_LIBRARY_PATH="$PWD/.envs/unitree-rl/lib:/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_EXTENSIONS_DIR="$PWD/.tools/torch-extensions"
export PATH="$PWD/.envs/unitree-rl/bin:$PATH"
export MAX_JOBS=2
exec ./.envs/unitree-rl/bin/python -c 'import isaacgym; from rc2027_bridge_ppo.train import main; main()' --env rc2027_bridge_ppo.isaac_bridge:DogBridge --out runs/dog_v11_isaac_bridge "$@"
