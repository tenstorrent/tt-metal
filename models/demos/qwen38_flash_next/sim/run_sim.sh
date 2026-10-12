#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Run a pytest on the 32-chip Blackhole Galaxy simulator (ttsim bh_x32), mesh (8, 4), FABRIC_2D_TORUS_XY.
# Staging follows the Gemma4 Galaxy bring-up (feat/gemma4-31b-galaxy-blackhole, scripts/run_gemma4_sim.sh).
#
# Usage (from the tt-metal root, python_env active):
#   bash models/demos/qwen38_flash_next/sim/run_sim.sh <pytest target> [pytest args...]
# Env:
#   QWEN38_SIM_VERSION  ttsim release              (default: v1.10.9)
#   QWEN38_SIM_LIB      bh_x32 simulator library   (default: sim/$QWEN38_SIM_VERSION/libttsim_bh_x32.so)
#   QWEN38_SIM_YAML     simulator cluster YAML      (default: blackhole_galaxy_ttsim_v1.10.9.yaml beside this script)
#   QWEN38_SIM_TIMEOUT  per-test timeout, seconds   (default: 1800)
# Simulator results are correctness evidence only; its timing says nothing about hardware performance.
set -euo pipefail

if [[ $# -lt 1 ]]; then
    sed -n '5,15p' "$0" >&2
    exit 2
fi
if [[ $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then
    echo 'The bh_x32 simulator requires Linux x86_64.' >&2
    exit 2
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$script_dir/../../../.." && pwd)
cd "$repo_root"

# ttsim v1.10.9, not the v1.9.8 pinned in tt_metal/ttsim-version: the v1.9.8 bh_x32 library aborts on the
# first fabric transfer of a 32-chip collective (UnimplementedFunctionality: eth_txq_regs_wr32 eth_txq_cmd=0x2).
sim_version="${QWEN38_SIM_VERSION:-v1.10.9}"
sim_library=$(realpath "${QWEN38_SIM_LIB:-$repo_root/sim/$sim_version/libttsim_bh_x32.so}")
cluster_yaml=$(realpath "${QWEN38_SIM_YAML:-$script_dir/blackhole_galaxy_ttsim_v1.10.9.yaml}")
for f in "$sim_library" "$cluster_yaml"; do
    [[ -f $f ]] || { echo "Missing: $f" >&2; exit 2; }
done

# UMD uses ONE shared multichip simulator only when the cluster descriptor sits beside libttsim.so;
# the env var alone gives isolated per-chip instances (no working fabric).
sim_dir="$repo_root/build/qwen38-sim"
mkdir -p "$sim_dir"
ln -sfn "$sim_library" "$sim_dir/libttsim.so"
cp tt_metal/soc_descriptors/blackhole_140_arch.yaml "$sim_dir/soc_descriptor.yaml"
cp "$cluster_yaml" "$sim_dir/cluster_descriptor.yaml"

export TT_METAL_HOME="$repo_root" TT_METAL_RUNTIME_ROOT="$repo_root"
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
export TT_METAL_SIMULATOR_HOME="$sim_dir" TT_METAL_SIMULATOR="$sim_dir/libttsim.so"
export TT_METAL_MOCK_CLUSTER_DESC_PATH="$sim_dir/cluster_descriptor.yaml"
export TT_METAL_DISABLE_SFPLOADMACRO=1
export TT_MESH_GRAPH_DESC_PATH="$repo_root/tt_metal/fabric/mesh_graph_descriptors/single_bh_galaxy_torus_xy_graph_descriptor.textproto"
export MESH_DEVICE=BHGLX
# The simulated ethernet handshake is far slower than hardware (default 15 s on the simulator).
export TT_METAL_FABRIC_ROUTER_SYNC_TIMEOUT_MS="${TT_METAL_FABRIC_ROUTER_SYNC_TIMEOUT_MS:-600000}"
# Fast dispatch (the CCL path needs it); inherited device filters would change the experiment.
unset TT_METAL_SLOW_DISPATCH_MODE TT_VISIBLE_DEVICES TT_METAL_VISIBLE_DEVICES TT_METAL_EMULE_MODE

echo "Simulator library: $sim_library (repo expects $(cat tt_metal/ttsim-version))"
python3 -c 'import ttnn; n = ttnn.get_num_devices(); assert n == 32, f"Expected 32 simulated chips, got {n}"'

# One pytest process per test: re-opening the simulated mesh in the same process hits the fixed 30 s
# functional-sim firmware-init timeout (risc_firmware_initializer.cpp), while a fresh process opens it fine.
mapfile -t tests < <(python3 -m pytest --collect-only -q -o addopts="" "$@" 2>/dev/null | grep '::')
[[ ${#tests[@]} -gt 0 ]] || { echo "No tests selected by: $*" >&2; exit 5; }
status=0
for t in "${tests[@]}"; do
    echo "=== RUN $t"
    if python3 -m pytest "$t" -p no:cacheprovider -sv --timeout="${QWEN38_SIM_TIMEOUT:-1800}"; then
        echo "=== OK $t"
    else
        echo "=== FAILED $t"
        status=1
    fi
done
exit $status
