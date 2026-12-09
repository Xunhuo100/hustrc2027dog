#!/usr/bin/env bash
set -euo pipefail
rc_workspace="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$rc_workspace/activate-unitree-official.sh"
python "$rc_workspace/tools/rc2027/check_contacts.py"
python "$rc_workspace/tools/rc2027/run_task.py" --mode smoke --num_envs 8 --steps 128
