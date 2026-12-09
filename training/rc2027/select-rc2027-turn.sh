#!/usr/bin/env bash
set -euo pipefail
rc_workspace="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$rc_workspace/activate-unitree-official.sh"
python -u "$rc_workspace/tools/rc2027/select_turn_checkpoint.py" "$@"
