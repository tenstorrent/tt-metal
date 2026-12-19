#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
#
# Show which /dev/shm files a two-rank tt-metal job leaves behind under bare Open MPI 5 after a fault.
# Each rank opens a 1x2 MeshDevice through UMD (build/test/tt_metal/distributed/shm_leak_rank).
#   Case 1: rank 1 dereferences a null pointer after opening its devices.
#   Case 2: mpirun itself crashes (SIGSEGV) while both ranks hold their devices open.
# Defaults fit one host with two P300 boards. Override RANK0_DEVICES and RANK1_DEVICES for other chip pairs, and
# MPIRUN for the mpirun matching the build. Leaked files are left in /dev/shm for inspection.
#
# Usage: tests/scripts/multihost/repro_mpi_shm_leak.sh [build/test/tt_metal/distributed/shm_leak_rank]

set -u

RANK_BIN=$(realpath "${1:-build/test/tt_metal/distributed/shm_leak_rank}")
MPIRUN=${MPIRUN:-mpirun}
RANK0_DEVICES=${RANK0_DEVICES:-0,1}
RANK1_DEVICES=${RANK1_DEVICES:-2,3}
export TT_METAL_HOME=${TT_METAL_HOME:-$(git -C "$(dirname "$0")" rev-parse --show-toplevel)}

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
ulimit -c 0

# Two independent 1x2 Blackhole meshes on one host: rank 0 is mesh 0, rank 1 is mesh 1.
cat >"$WORK/mesh_graph.textproto" <<'EOF'
mesh_descriptors {
  name: "M0"
  arch: BLACKHOLE
  device_topology { dims: [ 1, 2 ] }
  host_topology   { dims: [ 1, 1 ] }
  channels { count: 2 policy: RELAXED }
}
graph_descriptors {
  name: "G0"
  type: "FABRIC"
  instances { mesh { mesh_descriptor: "M0" mesh_id: 0 } }
  instances { mesh { mesh_descriptor: "M0" mesh_id: 1 } }
}
top_level_instance { graph { graph_descriptor: "G0" graph_id: 0 } }
EOF

rank_pids() { sed -n 's/^rank [01] pid \([0-9]*\) ready$/\1/p' "$1"; }

# run_case <title> <fault_rank> <hold_seconds> <crash_launcher: 0|1>
run_case() {
    local title=$1 fault_rank=$2 hold=$3 crash_launcher=$4
    local log="$WORK/$title.log"
    echo
    echo "=== $title ==="
    ls /dev/shm >"$WORK/before"

    local common=(-x TT_METAL_HOME -x "TT_MESH_GRAPH_DESC_PATH=$WORK/mesh_graph.textproto" -x TT_MESH_HOST_RANK=0)
    local cmd=(
        "$MPIRUN" --host localhost:2 --mca pml ob1 --mca btl self,sm
        -n 1 "${common[@]}" -x TT_MESH_ID=0 -x "TT_VISIBLE_DEVICES=$RANK0_DEVICES" "$RANK_BIN" 1 2 "$fault_rank" "$hold"
        :
        -n 1 "${common[@]}" -x TT_MESH_ID=1 -x "TT_VISIBLE_DEVICES=$RANK1_DEVICES" "$RANK_BIN" 1 2 "$fault_rank" "$hold"
    )
    echo "+ ${cmd[*]}"
    "${cmd[@]}" >"$log" 2>&1 &
    local launcher=$!

    local deadline=$((SECONDS + 120))
    until [ "$(rank_pids "$log" | wc -l)" -eq 2 ]; do
        if ! kill -0 "$launcher" 2>/dev/null || [ $SECONDS -ge $deadline ]; then
            echo "Both ranks did not open their devices; mpirun output:"
            cat "$log"
            kill -KILL "$launcher" 2>/dev/null
            return 1
        fi
        sleep 0.2
    done
    local pids
    pids=$(rank_pids "$log")
    grep -a '^rank [01] pid .* maps ' "$log"

    if [ "$crash_launcher" = 1 ]; then
        echo "Sending SIGSEGV to mpirun (PID $launcher)"
        kill -SEGV "$launcher"
    fi
    wait "$launcher"
    echo "mpirun exit $?"
    grep -aE '^rank [01] pid [0-9]+ (dereferencing|closed)|Signal: |prterun has exited' "$log"

    # Ranks orphaned by a launcher crash are not children of this shell: wait for them by PID.
    deadline=$((SECONDS + hold + 60))
    for pid in $pids; do
        while kill -0 "$pid" 2>/dev/null; do
            if [ $SECONDS -ge $deadline ]; then
                echo "Rank PID $pid still running after the job; killing it"
                kill -KILL "$pid"
            fi
            sleep 0.2
        done
    done
    echo "Both ranks ($(echo $pids)) have exited"

    echo "--- /dev/shm files the ranks had mapped ---"
    local left=()
    for path in $(sed -n 's/^rank [01] pid [0-9]* maps \(.*\)$/\1/p' "$log" | sort -u); do
        if [ ! -e "$path" ]; then
            echo "removed:                     $path"
        elif grep -qxF "$(basename "$path")" "$WORK/before"; then
            echo "present before the job:      $path"
        else
            echo "LEFT BEHIND by this job:     $path"
            left+=("$path")
        fi
    done
    if [ ${#left[@]} -gt 0 ]; then
        ls -la "${left[@]}"
    fi
    echo "${#left[@]} file(s) left behind by this job"
}

run_case "rank-1-null-dereference" 1 0 0
run_case "mpirun-crash" -1 10 1
