#!/usr/bin/env bash
# 在 WSL 中执行：source ./activate-unitree-official.sh
_unitree_workspace="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$_unitree_workspace/.tools/miniforge3/etc/profile.d/conda.sh"
conda activate "$_unitree_workspace/.envs/unitree-rl"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_EXTENSIONS_DIR="$_unitree_workspace/.tools/torch-extensions"
export MAX_JOBS=2
export OMP_NUM_THREADS=4
export PYTHONPATH="$_unitree_workspace/unitree_rl_gym-main${PYTHONPATH:+:$PYTHONPATH}"
cd "$_unitree_workspace/unitree_rl_gym-main"
unset _unitree_workspace
