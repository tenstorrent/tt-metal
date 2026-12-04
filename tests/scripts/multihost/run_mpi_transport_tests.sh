#!/usr/bin/env bash
# MPI transport: does data arrive between ranks over each transport? On this host alone, or one rank per host with
# --hosts. The cases, one command each below:
#   raw_mpi_tcp     mpirun (pml ob1, btl self,tcp) runs mpi_transport_raw_tests
#   raw_mpi_ucx     one host only: mpirun (pml ucx, UCX_TLS=sm,self), the UCX path without RDMA
#   tt_metal_tcp    tt-run --transport tcp runs mpi_transport_distributed_context_tests (two ranks)
#   raw_mpi_roce    mpirun (pml ucx, UCX_TLS=rc,self: only RDMA can carry it) runs mpi_transport_raw_tests
#   tt_metal_roce   tt-run --transport roce runs mpi_transport_distributed_context_tests, and must stay on RoCE
# The roce cases are never skipped. When a host has no RDMA port they check the fallback instead: under tt-run-rank the
# raw job must stop with that host's E101, and tt-run must report it and pass over TCP. A host the check cannot reach
# fails the run. With an Open MPI without the UCX PML, tt-run must fall back to TCP (no raw roce case can run).
# The tests are gtest binaries: every rank checks every byte it receives (tests/tt_metal/multihost/mpi_transport).
# Every case also checks the transport it ran on, from MPI's own report (pml_base_verbose: the PML each rank selected;
# UCX_PROTO_INFO: the UCX transport of each send): ob1 for tcp, ucx with rc (rc_mlx5/rc_verbs) for roce.
#
# Run it from the repository root:
#   ./tests/scripts/multihost/run_mpi_transport_tests.sh [--hosts host1,host2[,...]] [--dry-run]
# Across hosts it needs the repository and its build at the same path on every host, and passwordless ssh between them
# (MPI_TRANSPORT_REMOTE_USER=user reaches another account), or MPI_TRANSPORT_REMOTE=srun inside a Slurm allocation, for
# the RDMA check. tt-run: MPI_TRANSPORT_TTRUN, else tt-run on PATH, else the ttnn module. TT_RUN_ROCE_HOME names a
# separate UCX-capable Open MPI (as tt-run's --roce-home). --dry-run prints each case's command and runs nothing.
set -uo pipefail

HOSTS=""
DRY_RUN=0
while [ $# -gt 0 ]; do
  case "$1" in
    --hosts) HOSTS="$2"; shift 2;;
    --dry-run) DRY_RUN=1; shift;;
    -h|--help) sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; exit 0;;
    *) echo "unknown argument: $1 (try --help)"; exit 2;;
  esac
done
HOST_LIST=$(tr ',' ' ' <<<"$HOSTS")
NUM_HOSTS=$(wc -w <<<"$HOST_LIST")
[ "$NUM_HOSTS" -ne 1 ] || { echo "::error::--hosts needs at least two hosts (none: this host alone)"; exit 2; }
TESTS="$(pwd)/build/test/tt_metal/multihost"
[ "$DRY_RUN" -eq 1 ] || [ -x "$TESTS/mpi_transport_raw_tests" ] \
  || { echo "::error::no $TESTS/mpi_transport_raw_tests (build the tests; run from the repository root)"; exit 2; }

######################################
# The launchers. tcp: tt-run's Open MPI (the install mpirun-ulfm resolves into, as get_mpi_launcher finds it, else the
# mpirun on PATH); the tests were built against it. roce: TT_RUN_ROCE_HOME's mpirun and libraries when set.
######################################
if command -v mpirun-ulfm >/dev/null; then MPIRUN="$(dirname "$(readlink -f "$(command -v mpirun-ulfm)")")/mpirun"
else MPIRUN=$(readlink -f "$(command -v mpirun)"); fi
ROCE_MPIRUN="$MPIRUN" ROCE_LD="${LD_LIBRARY_PATH:-}"
if [ -n "${TT_RUN_ROCE_HOME:-}" ]; then
  ROCE_MPIRUN="$TT_RUN_ROCE_HOME/ompi-ucx/bin/mpirun"
  ROCE_LD="$TT_RUN_ROCE_HOME/ucx/lib:$TT_RUN_ROCE_HOME/ompi-ucx/lib:$ROCE_LD"
fi
if [ -n "${MPI_TRANSPORT_TTRUN:-}" ]; then read -r -a TTRUN <<<"$MPI_TRANSPORT_TTRUN"
elif command -v tt-run >/dev/null 2>&1; then TTRUN=(tt-run)
else TTRUN=(python3 -m ttnn.distributed.ttrun); fi
ROOT=""; [ "$(id -u)" -ne 0 ] || ROOT="--allow-run-as-root"

######################################
# Placement. One host: three raw ranks here, tt-run's two ranks here. Across hosts: one raw rank per host, tt-run's two
# ranks on the first two hosts through a rankfile (relative to the repository root, as tt-run hands it to PRRTE).
######################################
WORK=$(mktemp -d)
if [ "$NUM_HOSTS" -eq 0 ]; then
  NP=3 SLOTS="$(hostname):3"
  trap 'rm -rf "$WORK"' EXIT
  TTRUN_MPI_ARGS="$ROOT --oversubscribe --tag-output"
else
  NP=$NUM_HOSTS SLOTS=$(for h in $HOST_LIST; do printf '%s:1,' "$h"; done); SLOTS=${SLOTS%,}
  mkdir -p generated/mpi_transport
  RANKFILE="generated/mpi_transport/rankfile_$$"
  r=0; for h in $(cut -d' ' -f1-2 <<<"$HOST_LIST"); do echo "rank $r=$h slot=0"; r=$((r + 1)); done >"$RANKFILE"
  trap 'rm -rf "$RANKFILE" "$WORK"; rmdir generated/mpi_transport 2>/dev/null' EXIT
  TTRUN_MPI_ARGS="$ROOT --rankfile $RANKFILE --oversubscribe --tag-output"  # the rankfile sets the binding
fi
# each rank reports its PML and each UCX send its transport (what the cases check)
REPORT="--mca pml_base_verbose 10 -x UCX_PROTO_INFO=y"
TTRUN_MPI_ARGS="$TTRUN_MPI_ARGS $REPORT"
RAW_ARGS=($ROOT --oversubscribe --host "$SLOTS" -np "$NP" --bind-to none --tag-output $REPORT)
OB1="component ob1 selected" UCX="component ucx selected" RC="rc_(mlx5|verbs)/"
BINDING=tests/tt_metal/distributed/config/dual_bh_galaxy_rank_binding.yaml
# tcp's interface: the site's (OMPI_MCA_btl_tcp_if_*) when it chose one, else everything but docker0 and lo
TCP_IFACE=(); env | grep -q '^OMPI_MCA_btl_tcp_if_' || TCP_IFACE=(--mca btl_tcp_if_exclude docker0,lo)

# The hosts without an ACTIVE RDMA port (space-separated; empty when every host has one). Exits non-zero, naming it,
# on a host the check cannot reach.
hosts_without_rdma() {
  local opts=(-o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=5)
  # an ACTIVE port whose own verbs device is in /dev/infiniband (as tt-run's RoceTransport.detect_nic)
  local check='for s in /sys/class/infiniband/*/ports/*/state; do grep -q ACTIVE "$s" 2>/dev/null || continue
    d=${s#/sys/class/infiniband/}; d=${d%%/*}
    for u in /dev/infiniband/uverbs*; do [ -e "$u" ] && [ "$(cat "/sys/class/infiniband_verbs/${u##*/}/ibdev" 2>/dev/null)" = "$d" ] && exit 0; done
  done; exit 3'
  local h rc missing=""
  for h in ${HOST_LIST:-$(hostname)}; do
    if [ "$NUM_HOSTS" -eq 0 ]; then bash -c "$check"
    elif [ "${MPI_TRANSPORT_REMOTE:-ssh}" = srun ]; then srun --overlap -N1 -n1 -w "$h" bash -c "$check" 2>/dev/null
    else ssh "${opts[@]}" "${MPI_TRANSPORT_REMOTE_USER:+$MPI_TRANSPORT_REMOTE_USER@}$h" "$check"; fi
    rc=$?
    case $rc in 0) ;; 3) missing="$missing $h" ;; *) echo "cannot reach $h to check for RDMA (exit $rc)"; return 1 ;; esac
  done
  echo "${missing# }"
}

######################################
# run_case <name> [--fails] [--require <regex>]... [--reject <regex>]... <command...>: prints the command, runs it under
# a 2-minute cap, and passes when it exits 0 (the tests' exit code is the job's: every rank agrees on every test; with
# --fails, non-zero), its output matches every <require> and no <reject>.
######################################
FAILS=0
fail() { echo "::error::  FAIL  $1"; FAILS=$((FAILS + 1)); }
run_case() {
  local name="$1" fails=0 requires=() rejects=() p; shift
  while :; do case "$1" in
    --fails) fails=1; shift ;; --require) requires+=("$2"); shift 2 ;; --reject) rejects+=("$2"); shift 2 ;; *) break ;;
  esac; done
  echo "+ [$name] $(printf '%q ' "$@")"
  [ "$DRY_RUN" -eq 1 ] && return 0
  timeout 120 "$@" >"$WORK/$name.log" 2>&1
  local rc=$? why=""
  if [ "$fails" -eq 1 ]; then [ "$rc" -ne 0 ] && [ "$rc" -ne 124 ] || why="exit $rc, expected a stop"
  else [ "$rc" -eq 0 ] || why="exit $rc"; fi
  for p in "${requires[@]}"; do grep -qE "$p" "$WORK/$name.log" || why="${why:+$why; }no '$p' in its output"; done
  for p in "${rejects[@]}"; do ! grep -qE "$p" "$WORK/$name.log" || why="${why:+$why; }'$p' in its output"; done
  if [ -z "$why" ]; then echo "  PASS  $name"
  else fail "$name ($why)"; tail -40 "$WORK/$name.log" | sed 's/^/    /'; fi
}

echo "=== hosts: ${HOSTS:-$(hostname) (this host alone)}  mpirun: $MPIRUN  tt-run: ${TTRUN[*]}"

######################################
# tcp: the ob1 PML over the TCP BTL; ucx on one host: the UCX PML over shared memory
######################################
run_case raw_mpi_tcp --require "$OB1" --reject "$UCX" "$MPIRUN" --mca pml ob1 --mca btl self,tcp "${TCP_IFACE[@]}" "${RAW_ARGS[@]}" \
  "$TESTS/mpi_transport_raw_tests"

if [ "$NUM_HOSTS" -eq 0 ]; then
  run_case raw_mpi_ucx --require "$UCX" --reject "$OB1" --reject "$RC" "$MPIRUN" --mca pml ucx --mca pml_ucx_tls any --mca pml_ucx_devices any -x UCX_TLS=sm,self \
    "${RAW_ARGS[@]}" "$TESTS/mpi_transport_raw_tests"
fi

run_case tt_metal_tcp --require "$OB1" --reject "$UCX" "${TTRUN[@]}" --transport tcp --rank-binding "$BINDING" --mpi-args "$TTRUN_MPI_ARGS" \
  "$TESTS/mpi_transport_distributed_context_tests"

######################################
# roce: the UCX PML over RC verbs (the raw case allows rc only, so the data has to cross RDMA). Hosts without RDMA:
# the same launches must stop with each such host's E101 (tt-run-rank's check) and tt-run must fall back to TCP.
######################################
ROCE_PML_OK=1
[ "$DRY_RUN" -eq 1 ] || LD_LIBRARY_PATH=$ROCE_LD "$(dirname "$ROCE_MPIRUN")/ompi_info" --parsable 2>/dev/null \
  | grep -q "mca:pml:ucx:" || ROCE_PML_OK=0
NO_RDMA=""
[ "$DRY_RUN" -eq 1 ] || NO_RDMA=$(hosts_without_rdma) || { fail "roce: $NO_RDMA"; NO_RDMA=unreachable; }
if [ "$NO_RDMA" = unreachable ]; then
  :
elif [ "$ROCE_PML_OK" -eq 0 ]; then
  # no raw roce case without the UCX PML (its MPI_Init cannot load it); tt-run must say so and run over TCP
  echo "  roce: $ROCE_MPIRUN has no UCX PML: checking that tt-run falls back to TCP (the raw roce case needs the PML)"
  run_case tt_metal_roce_falls_back --require "runs over TCP instead" --require "$OB1" --reject "$UCX" "${TTRUN[@]}" --transport roce \
    --rank-binding "$BINDING" --mpi-args "$TTRUN_MPI_ARGS" "$TESTS/mpi_transport_distributed_context_tests"
elif [ -z "$NO_RDMA" ]; then
  run_case raw_mpi_roce --require "$UCX" --require "$RC" --reject "$OB1" env LD_LIBRARY_PATH="$ROCE_LD" "$ROCE_MPIRUN" --mca pml ucx -x UCX_TLS=rc,self -x LD_LIBRARY_PATH \
    "${RAW_ARGS[@]}" "$TESTS/mpi_transport_raw_tests"

  # a job tt-run ran again over TCP passed without RoCE: that is a failure here
  # across hosts its sends go over rc; on one host its two ranks share memory (UCX_TLS=rc,sm,self), so only the PML counts
  [ "$NUM_HOSTS" -eq 0 ] && CROSS="$UCX" || CROSS="$RC"
  run_case tt_metal_roce --require "$UCX" --require "$CROSS" --reject "$OB1" --reject "runs over TCP instead" "${TTRUN[@]}" --transport roce --rank-binding "$BINDING" \
    --mpi-args "$TTRUN_MPI_ARGS" "$TESTS/mpi_transport_distributed_context_tests"
else
  echo "  roce: no ACTIVE RDMA port on $NO_RDMA: checking that the RoCE launches stop there and tt-run falls back to TCP"
  # no rank may reach MPI_Init: the check stops it first
  run_case raw_mpi_roce_stops --fails --require "E101 ROCE_NO_RDMA_PORT" --reject "$UCX" env LD_LIBRARY_PATH="$ROCE_LD" "$ROCE_MPIRUN" \
    --mca pml ucx -x UCX_TLS=rc,self -x LD_LIBRARY_PATH "${RAW_ARGS[@]}" \
    "$(pwd)/build/tools/scaleout/tt-run-rank" -- "$TESTS/mpi_transport_raw_tests"

  # the RoCE attempt stops before MPI_Init; only the TCP rerun selects a PML, and it is ob1
  run_case tt_metal_roce_falls_back --require "runs over TCP instead.*E101" --require "$OB1" --reject "$UCX" "${TTRUN[@]}" --transport roce \
    --rank-binding "$BINDING" --mpi-args "$TTRUN_MPI_ARGS" "$TESTS/mpi_transport_distributed_context_tests"
fi

if [ "$DRY_RUN" -eq 1 ]; then echo "=== dry run: nothing was run"
elif [ "$FAILS" -eq 0 ]; then echo "=== MPI transport: all cases passed"
else echo "::error::=== MPI transport: $FAILS case(s) failed"; fi
exit "$FAILS"
