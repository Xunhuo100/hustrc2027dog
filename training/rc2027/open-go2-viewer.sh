#!/usr/bin/env bash
set -e
_unitree_workspace="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$_unitree_workspace/activate-unitree-official.sh"
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json
export LIBGL_ALWAYS_SOFTWARE=1
python -u ../view-official-go2.py
