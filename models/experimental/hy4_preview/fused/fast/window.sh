#!/usr/bin/env bash
# The WINDOW of the Hy4 fast server: take the Galaxy lock by priority, then become the process that has the device
# open (worker.py). Started by fastd.py only:   window.sh <tier 1|2|3> <fd of the socket to the dispatcher>
# The lock is held on descriptor 9 for as long as the process lives (as tools/run_in_ktree.sh holds it), so the
# window's end IS the lock's release. HY4_MOCK=1: the mock 32-chip Galaxy, no lock (kernels are JIT-compiled and
# resources checked, nothing executes).
# Environment as tools/run_in_ktree.sh makes it; the tree is this file's, or HY4_FAST_TREE (a request that asks for
# a window of its own tree: that tree's Python and kernels, this directory's worker), the build tree
# HY4_KBUILD (default the prefill stack's, tt-metal-ps), the JIT cache the server's own (HY4_FAST_JIT).
set -u
tier=${1:?tier}; fd=${2:?fd}
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
tree=$(readlink -f "${HY4_FAST_TREE:-$here/../../../../..}")
BUILD=${HY4_KBUILD:-/mnt/data/zni/hy4/kernel/tt-metal-ps}
LOGS=${HY4_FAST_LOGS:-/mnt/data/zni/hy4/logs}
LOCK=${HY4_FAST_LOCK:-$LOGS/galaxy.lock}
[ -f "$tree/conftest.py" ] || { echo "[fast] $tree is not a tt-metal tree"; exit 2; }
cd "$tree" || exit 2
source /mnt/data/zni/hy4/tt-metal/python_env/bin/activate
export TT_METAL_HOME=$BUILD TT_METAL_RUNTIME_ROOT=$BUILD PYTHONPATH=$tree:$BUILD/ttnn:$BUILD/tools
export TT_METAL_CACHE=${HY4_FAST_JIT:-/mnt/data/zni/hy4/kernel/jit-cache-fast}
# kernels a candidate's snapshot does not hold are the tree's (a relative kernel path resolves: cwd, this, the root)
export TT_METAL_KERNEL_PATH=$tree
export ARCH_NAME=blackhole LOGURU_DIAGNOSE=NO PYTHONDONTWRITEBYTECODE=1
export HY4_HF_MODEL=/mnt/data/zni/models/Hy4-preview HY4_GOLDEN_DIR=/mnt/data/zni/hy4/golden_interleaved
export HY4_ROPE_PAIRING=interleaved HY4_KTREE=$tree
unset TT_METAL_WATCHER TT_VISIBLE_DEVICES
echo "[fast] window $(date -u +%H:%M:%S) tier=$tier tree=$tree build=$BUILD cache=$TT_METAL_CACHE mock=${HY4_MOCK:-0}"
if [ "${HY4_MOCK:-0}" = "1" ]; then
    export TT_METAL_MOCK_CLUSTER_DESC_PATH=$BUILD/tt_metal/third_party/umd/tests/cluster_descriptor_examples/blackhole_galaxy.yaml
else
    unset TT_METAL_MOCK_CLUSTER_DESC_PATH
    export TT_METAL_OPERATION_TIMEOUT_SECONDS=${HY4_FAST_OP_TIMEOUT:-25}
    exec 9>>"$LOCK"
    source /mnt/data/zni/hy4/tools/galaxy_lock.sh || exit 2
    galaxy_lock_take 9 "$LOCK" "$tier"
    echo "[fast] the Galaxy lock is ours $(date -u +%H:%M:%S)"
    dirty=${HY4_FAST_DIRTY:-$LOGS/galaxy.kagent.dirty}
    if [ -e "$dirty" ]; then
        echo "[fast] $dirty exists with the lock free (a kernel-agent job died or hung): not opening."
        cat "$dirty"; echo
        exit 76
    fi
    me=$(id -un)
    busy=$(ps -eo user:32,pid,etime,cmd | grep -E "pytest|vllm|tt-smi|ttnn" | grep -v grep | awk -v me="$me" '$1 != me' | cut -c1-200)
    if [ -n "$busy" ]; then
        echo "[fast] the Galaxy is in use by another user; not opening."
        echo "$busy"
        exit 75
    fi
fi
exec python "$here/boot.py" "$fd"
