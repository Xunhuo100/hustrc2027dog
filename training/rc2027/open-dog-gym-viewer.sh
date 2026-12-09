#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PATH="$PWD/.envs/unitree-rl/bin:$PATH"
export LD_LIBRARY_PATH="$PWD/.envs/unitree-rl/lib:/usr/lib/wsl/lib"
export TORCH_EXTENSIONS_DIR="$PWD/.tools/torch-extensions"
driver_dir="$PWD/.tools/isaac-gym-vulkan"
if [[ ! -r "$driver_dir/libvulkan_lvp.so" || ! -r "$driver_dir/lvp_icd.json" ]]; then
    printf 'Isaac Gym Viewer needs the local Mesa driver in %s\n' "$driver_dir" >&2
    exit 1
fi
# Isaac Gym bundles an older Vulkan loader. Set both variables for that loader
# and any Vulkan tools used alongside the Viewer.
export VK_ICD_FILENAMES="$driver_dir/lvp_icd.json"
export VK_DRIVER_FILES="$VK_ICD_FILENAMES"
export LP_NUM_THREADS="${LP_NUM_THREADS:-6}"
if [[ -r /mnt/wslg/weston.log ]]; then
    for _ in $(seq 1 40); do
        if grep 'use_gfxredir =' /mnt/wslg/weston.log 2>/dev/null | tail -n 1 | grep -q '= 1' \
            && [[ -S /tmp/.X11-unix/X0 ]]; then
            break
        fi
        sleep 0.25
    done
fi
ulimit -c 0
exec python -u -X faulthandler -m rc2027_bridge_ppo.viewer "$@"
