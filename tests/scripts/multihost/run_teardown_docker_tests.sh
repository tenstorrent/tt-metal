#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
# Single-host Docker group for run_teardown_multihost_tests.sh.
set -euo pipefail

image=
interface=
build_dir=./build
hosts=localhost
while (( $# )); do
    [[ -n ${2:-} && $2 != --* ]] || { echo "Missing value for $1" >&2; exit 2; }
    case $1 in
        --image) image=$2 ;;
        --mpi-interface) interface=$2 ;;
        --image-build-dir) build_dir=$2 ;;
        --hosts) hosts=$2 ;;
        *) echo "Unknown Docker test option: $1" >&2; exit 2 ;;
    esac
    shift 2
done
case "$hosts" in
    localhost|127.0.0.1|"$(hostname)"|"$(hostname -f)") ;;
    *) echo "The Docker tests use one local host. Omit --hosts or use localhost." >&2; exit 2 ;;
esac
# mpi-docker interpolates these arguments into the remote shell command.
[[ $image =~ ^[a-zA-Z0-9][a-zA-Z0-9@:/_.-]*$ && $interface =~ ^[a-zA-Z0-9][a-zA-Z0-9_.:-]*$ &&
   $build_dir =~ ^[a-zA-Z0-9_./-]+$ && $build_dir != -* ]] || {
    echo "Use --image IMAGE --mpi-interface IFACE [--image-build-dir DIR]." >&2; exit 2;
}

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
work=$(mktemp -d)
label="tt.mpi-teardown=${work##*/}"
# Every container belongs to this invocation. Reap only this label on failure or interruption.
cleanup() {
    local ids
    ids=$(docker ps -aq --filter "label=$label") || return 1
    if [[ -n $ids ]]; then docker rm -f $ids >/dev/null; fi
    rm -rf -- "$work"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

wrapper="$build_dir/tools/scaleout/tt-run-rank"
probe="$build_dir/test/tt_metal/distributed/teardown_mpi_probe"
mpi_docker=("$root/tools/scaleout/exabox/mpi-docker" --image "$image" --empty-entrypoint
            --mpi-interface "$interface" --docker-arg "--label=$label")

run_case() {
    local name=$1 ranks=$2 expected=$3 rc=0
    shift 3
    echo "Running $name with $ranks containers"
    timeout -k 5 90 "${mpi_docker[@]}" --host "localhost:$ranks" --oversubscribe --bind-to none \
        --mca mpi_ft_enable 1 --mca pml ob1 --mca btl self,tcp -np "$ranks" \
        /usr/bin/env "$@" >"$work/log" 2>&1 || rc=$?
    cat "$work/log"
    [[ $rc -eq $expected ]] || { echo "$name exited $rc, expected $expected" >&2; return 1; }
    if grep -Eq 'forced \(SIGKILL\)|cannot connect to the PMIx server' "$work/log"; then
        echo "$name failed to shut down through PMIx" >&2; return 1
    fi
}

expect() {
    grep -Eq "$1" "$work/log" || { echo "Missing test result: $1" >&2; return 1; }
}

rank_mark() { expect "\\[probe r=$1 pid=[0-9]+ t=[0-9.]+\\] $2"; }

run_case docker_tcp 2 0 PROBE_SCENARIO=clean "$wrapper" -- "$probe"
for rank in 0 1; do
    rank_mark "$rank" "barrier_rc=MPI_SUCCESS"
    rank_mark "$rank" 'pid_namespace=pid:\[[0-9]+\]'
done
namespaces=$(grep -Eo 'pid_namespace=pid:\[[0-9]+\]' "$work/log" | sort -u | wc -l)
(( namespaces == 2 )) || { echo "The ranks shared a PID namespace" >&2; exit 1; }

run_case docker_peer_notification 2 3 PROBE_SCENARIO=job PROBE_ENDING=exit3 \
    PROBE_SURVIVOR_ACTION=handle_peer_exit "$wrapper" -- "$probe"
rank_mark 0 "event: exit 1 3 0 "
rank_mark 0 "work_done"
if grep -q '"code":503,' "$work/log"; then echo "Unexpected job-wide STOP" >&2; exit 1; fi

run_case docker_unhandled_notification 2 3 PROBE_SCENARIO=job PROBE_ENDING=exit3 "$wrapper" -- "$probe"
expect '"code":503,.*"rank":0[,}]'
rank_mark 0 "caught signal 15; exiting gracefully"

context_probe="$build_dir/test/tt_metal/distributed/teardown_rank_probe"
run_case docker_context_recover 3 1 PROBE_SCENARIO=exit1 PROBE_COLL=recover_receive PROBE_ON_ERROR=continue \
    "$wrapper" -- "$context_probe"
for rank in 0 2; do
    rank_mark "$rank" receive_buffer_released
    rank_mark "$rank" "recover_size=2 rank=$((rank / 2))"
    rank_mark "$rank" coll_barrier_after_shrink_rc=SUCCESS
done

run_case docker_context_stop_during_shrink 3 137 PROBE_SCENARIO=sigkill PROBE_COLL=mixed_recovery \
    "$wrapper" --stop-grace 5 -- "$context_probe"
expect '\[rank 1\] was killed by signal 9'
rank_mark 0 coll_revoke_and_shrink_enter
rank_mark 2 peer_recovery_revoked
expect '"code":503,.*"rank":2[,}]'
expect '\[rank 0\] teardown initiated: SIGTERM; exiting with code 143'

# Docker removes each --rm container asynchronously, even after mpirun has returned.
for ((i=0; i<50; ++i)); do
    ids=$(docker ps -aq --filter "label=$label")
    [[ -n $ids ]] || break
    sleep 0.1
done
[[ -z $ids ]] || { echo "Containers left after MPI exited: $ids" >&2; exit 1; }
echo "Single-host MPI Docker teardown tests passed."
