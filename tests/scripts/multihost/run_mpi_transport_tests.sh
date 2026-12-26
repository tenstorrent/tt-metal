#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# MPI transport: does data arrive between ranks over each transport? On this host alone, or one rank per host with
# --hosts. The cases, one command each below:
#   raw_mpi_tcp     mpirun (pml ob1, btl self,tcp) runs mpi_transport_raw_tests
#   raw_mpi_ucx     one host, with the UCX PML: mpirun (pml ucx, UCX_TLS=sm,self), the UCX path without RDMA
#   tt_metal_tcp    tt-run --transport tcp runs mpi_transport_distributed_context_tests (two ranks)
#   raw_mpi_roce    mpirun (pml ucx, UCX_TLS=rc,self: only RDMA can carry it) runs mpi_transport_raw_tests
#   raw_mpi_roce_ulfm  mpirun (pml ob1, btl self,sm,uct on the RDMA devices, mpi_ft_enable 1): RDMA with ULFM
#   tt_metal_roce   tt-run --transport roce (ob1 over the UCT BTL, ULFM on) runs
#                   mpi_transport_distributed_context_tests, and must stay on RoCE
#   tt_metal_roce_ucx  the same with --mpi-args "--mca mpi_ft_enable 0": the UCX PML, fault tolerance off
#   tt_metal_roce_relaxed  tt-run --transport roce-relaxed on hosts that carry RoCE: launched as RoCE, it stays there
# On one host, each transport it has is tested: roce only when it has an ACTIVE RDMA port and the Open MPI has the UCX
# PML. Across hosts roce is required: a host without an RDMA port or one the check cannot reach fails the run, and so
# does a rank whose own Open MPI has no UCX PML (the launcher's may differ and is not checked). --roce-optional reports
# hosts without RoCE as not tested instead (a host the check cannot reach still fails).
# The tests are gtest binaries: every rank checks every byte it receives (tests/tt_metal/multihost/mpi_transport).
# Every case also checks the transport it ran on, from MPI's own report (pml_base_verbose: the PML each rank selected;
# UCX_PROTO_INFO: the UCX transport of each send; btl_base_verbose: the BTL of each send): ob1 over the tcp BTL for
# tcp, ob1 over the uct BTL for roce, ucx with rc (rc_mlx5/rc_verbs) for roce without fault tolerance.
#
# Run it from the repository root:
#   ./tests/scripts/multihost/run_mpi_transport_tests.sh [--hosts host1,host2[,...]] [--roce-optional] [--dry-run]
# The Docker jobs select one required data test with --case tt_metal_tcp or --case raw_mpi_roce.
# Across hosts it needs the repository and its build at the same path on every host, and passwordless ssh between them
# (MPI_TRANSPORT_REMOTE_USER=user reaches another account), or MPI_TRANSPORT_REMOTE=srun inside a Slurm allocation, for
# the RDMA check. tt-run: MPI_TRANSPORT_TTRUN, else tt-run on PATH, else the ttnn module. TT_RUN_ROCE_HOME names a
# separate UCX-capable Open MPI (as tt-run's --roce-home). --dry-run prints each case's command and runs nothing.
set -uo pipefail

HOSTS=""
CASE=""
DRY_RUN=0
ROCE_OPTIONAL=0
while [ $# -gt 0 ]; do
  case "$1" in
    --hosts) HOSTS="$2"; shift 2;;
    --case) CASE="${2:?expected a case name}"; shift 2;;
    --dry-run) DRY_RUN=1; shift;;
    --roce-optional) ROCE_OPTIONAL=1; shift;;
    -h|--help) sed -n '/^# MPI transport:/,/^# separate UCX-capable/p' "$0" | sed 's/^# \{0,1\}//'; exit 0;;
    *) echo "unknown argument: $1 (try --help)"; exit 2;;
  esac
done
HOST_LIST=$(tr ',' ' ' <<<"$HOSTS")
NUM_HOSTS=$(wc -w <<<"$HOST_LIST")
[ "$NUM_HOSTS" -ne 1 ] || { echo "::error::--hosts needs at least two hosts (none: this host alone)"; exit 2; }
TESTS="$(pwd)/build/test/tt_metal/multihost"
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
  NP=3
  [[ $CASE == raw_mpi_roce* ]] && NP=2
  SLOTS="$(hostname):$NP"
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
REPORT="--mca pml_base_verbose 10 --mca btl_base_verbose 10 -x UCX_PROTO_INFO=y"
TTRUN_MPI_ARGS="$TTRUN_MPI_ARGS $REPORT"
RAW_ARGS=($ROOT --oversubscribe --host "$SLOTS" -np "$NP" --bind-to none --tag-output $REPORT)
OB1="component ob1 selected" UCX="component ucx selected" RC="rc_(mlx5|verbs)/"
UCT_SEND="Using uct btl for send" TCP_SEND="Using tcp btl for send" UCT_UP="init of component uct returned success"
BINDING=tests/tt_metal/distributed/config/dual_bh_galaxy_rank_binding.yaml
# tcp's interface: the site's (OMPI_MCA_btl_tcp_if_*) when it chose one, else everything but docker0 and lo
TCP_IFACE=(); env | grep -q '^OMPI_MCA_btl_tcp_if_' || TCP_IFACE=(--mca btl_tcp_if_exclude docker0,lo)

# The usable RDMA device of each host that has one (comma-separated, duplicates folded: the UCT BTL's memory domains),
# left in $WORK/roce_devices by hosts_without_rdma (it runs in a command substitution, so a variable would not survive).
ROCE_DEVICES=""
# The hosts that cannot carry RoCE (space-separated; empty when every host can): no ACTIVE RDMA port, or a hard
# locked-memory limit below 64 MiB, noted as host(memlock=<KiB>), as the ranks' account sees it (tt-run-rank reports the
# same as E101 / E104 and the job would otherwise hang in UCX's first registration). Exits non-zero, naming it, on a host
# the check cannot reach.
hosts_without_rdma() {
  local opts=(-o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=5)
  # an ACTIVE port whose own verbs device is in /dev/infiniband (as tt-run's RoceTransport.detect_nic)
  local check='l=$(ulimit -Hl); { [ "$l" = unlimited ] || [ "$l" -ge 65536 ] 2>/dev/null; } || { echo "$l"; exit 4; }
  for s in /sys/class/infiniband/*/ports/*/state; do [ "$(cat "${s%/state}/link_layer" 2>/dev/null)" = Ethernet ] && grep -qw ACTIVE "$s" 2>/dev/null || continue
    d=${s#/sys/class/infiniband/}; d=${d%%/*}
    for u in /dev/infiniband/uverbs*; do [ -e "$u" ] && [ "$(cat "/sys/class/infiniband_verbs/${u##*/}/ibdev" 2>/dev/null)" = "$d" ] && { echo "$d"; exit 0; }; done
  done; exit 3'
  local h rc out missing=""
  for h in ${HOST_LIST:-$(hostname)}; do
    if [ "$NUM_HOSTS" -eq 0 ]; then out=$(bash -c "$check")
    elif [ "${MPI_TRANSPORT_REMOTE:-ssh}" = srun ]; then out=$(srun --overlap -N1 -n1 -w "$h" bash -c "$check" 2>/dev/null)
    else out=$(ssh "${opts[@]}" "${MPI_TRANSPORT_REMOTE_USER:+$MPI_TRANSPORT_REMOTE_USER@}$h" "$check"); fi
    rc=$?
    case $rc in 0) ROCE_DEVICES="${ROCE_DEVICES:+$ROCE_DEVICES,}$out" ;; 3) missing="$missing $h" ;; 4) missing="$missing $h(memlock=${out}KiB)" ;;
      *) echo "cannot reach $h to check for RDMA (exit $rc)"; return 1 ;; esac
  done
  tr ',' '\n' <<<"$ROCE_DEVICES" | awk '!seen[$0]++' | paste -sd, - >"$WORK/roce_devices"
  echo "${missing# }"
}

######################################
# Require exit zero, every required output pattern and none of the rejected patterns.
######################################
FAILS=0
fail() { echo "::error::  FAIL  $1"; FAILS=$((FAILS + 1)); }
run_case() {
  local name="$1" requires=() rejects=() p; shift
  while :; do case "$1" in
    --require) requires+=("$2"); shift 2 ;; --reject) rejects+=("$2"); shift 2 ;; *) break ;;
  esac; done
  echo "+ [$name] $(printf '%q ' "$@")"
  [ "$DRY_RUN" -eq 1 ] && return 0
  timeout 120 "$@" >"$WORK/$name.log" 2>&1
  local rc=$? why=""
  [ "$rc" -eq 0 ] || why="exit $rc"
  for p in "${requires[@]}"; do grep -qE "$p" "$WORK/$name.log" || why="${why:+$why; }no '$p' in its output"; done
  for p in "${rejects[@]}"; do ! grep -qE "$p" "$WORK/$name.log" || why="${why:+$why; }'$p' in its output"; done
  if [ -z "$why" ]; then
    if [ -n "$CASE" ]; then
      for p in "${requires[@]}"; do grep -m1 -E "$p" "$WORK/$name.log"; done
    fi
    echo "  PASS  $name"
  else fail "$name ($why)"; tail -40 "$WORK/$name.log" | sed 's/^/    /'; fi
}

# The bridge test uses the real tt-run launch and validates the BTL used for sends between ranks.
tt_metal_tcp() {
  run_case tt_metal_tcp --require "$OB1" --require 'Using tcp btl for send' --require '\[  PASSED  \]' --reject "$UCX" \
    "${TTRUN[@]}" --transport tcp --rank-binding "$BINDING" --mpi-args "$TTRUN_MPI_ARGS" \
    "$TESTS/mpi_transport_distributed_context_tests"
}

raw_mpi_roce() {
  local port nic devices ports=() net_devices=()
  if [[ $CASE == raw_mpi_roce && $NUM_HOSTS == 0 && $DRY_RUN == 0 ]]; then
    for port in /sys/class/infiniband/*/ports/*; do
      [[ -r $port/link_layer && $(<"$port/link_layer") == Ethernet ]] && grep -qw ACTIVE "$port/state" || continue
      nic=${port%/ports/*}
      ports+=("${nic##*/}:${port##*/}")
    done
    if (( ${#ports[@]} == 0 )); then fail "raw_mpi_roce: no active Ethernet RDMA port"; return; fi
    devices=$(IFS=,; echo "${ports[*]}")
    net_devices=(-x "UCX_NET_DEVICES=$devices")
    echo "Ethernet RDMA ports: $devices"
  fi
  run_case raw_mpi_roce --require "$UCX" --require "$RC" --require '\[  PASSED  \]' --reject "$OB1" \
    env LD_LIBRARY_PATH="$ROCE_LD" "$ROCE_MPIRUN" --mca pml ucx --mca pml_ucx_tls any --mca pml_ucx_devices any \
    -x UCX_TLS=rc,self -x UCX_PROTO_ENABLE=y "${net_devices[@]}" -x LD_LIBRARY_PATH "${RAW_ARGS[@]}" "$TESTS/mpi_transport_raw_tests"
}

# ob1 over the UCT BTL with ULFM on (tt-run --transport roce's default line): the ranks' sends go through uct, on
# the RDMA devices the probe found (one host: the two ranks share memory, so uct only has to come up).
raw_mpi_roce_ulfm() {
  local cross="$UCT_SEND"; [ "$NUM_HOSTS" -gt 0 ] || cross="$UCT_UP"
  run_case raw_mpi_roce_ulfm --require "$OB1" --require "$cross" --require '\[  PASSED  \]' --reject "$TCP_SEND" \
    env LD_LIBRARY_PATH="$ROCE_LD" "$ROCE_MPIRUN" --mca pml ob1 --mca btl self,sm,uct \
    --mca btl_uct_memory_domains "${ROCE_DEVICES:?no RDMA device found by the host probe}" --mca mpi_ft_enable 1 -x LD_LIBRARY_PATH "${RAW_ARGS[@]}" \
    "$TESTS/mpi_transport_raw_tests"
}

# tt-run's RoCE: ob1 over the UCT BTL with ULFM on (tt-run says so when it picks it). Across hosts its sends go
# through uct; on one host its two ranks share memory, so uct only has to come up.
tt_metal_roce() {
  local cross="$UCT_SEND"; [ "$NUM_HOSTS" -gt 0 ] || cross="$UCT_UP"
  run_case tt_metal_roce --require "$OB1" --require "$cross" --require "ULFM on" --reject "$TCP_SEND" \
    --reject "runs over TCP instead" "${TTRUN[@]}" \
    --transport roce --rank-binding "$BINDING" --mpi-args "$TTRUN_MPI_ARGS" "$TESTS/mpi_transport_distributed_context_tests"
}

# roce-relaxed on hosts that can carry RoCE: launched as RoCE (ob1 over UCT), the ranks' host checks pass, no TCP rerun.
tt_metal_roce_relaxed() {
  local cross="$UCT_SEND"; [ "$NUM_HOSTS" -gt 0 ] || cross="$UCT_UP"
  run_case tt_metal_roce_relaxed --require "$OB1" --require "$cross" --require "MPI transport: roce-relaxed" \
    --reject "$TCP_SEND" --reject "runs over TCP instead" "${TTRUN[@]}" \
    --transport roce-relaxed --rank-binding "$BINDING" --mpi-args "$TTRUN_MPI_ARGS" "$TESTS/mpi_transport_distributed_context_tests"
}

# fault tolerance off: the UCX PML. Across hosts its sends go over rc; on one host its two ranks share memory
# (UCX_TLS=rc,sm,self), so only the PML counts.
tt_metal_roce_ucx() {
  local cross="$RC"; [ "$NUM_HOSTS" -gt 0 ] || cross="$UCX"
  run_case tt_metal_roce_ucx --require "$UCX" --require "$cross" --reject "$OB1" --reject "runs over TCP instead" "${TTRUN[@]}" \
    --transport roce --rank-binding "$BINDING" --mpi-args "$TTRUN_MPI_ARGS --mca mpi_ft_enable 0" \
    "$TESTS/mpi_transport_distributed_context_tests"
}

echo "=== hosts: ${HOSTS:-$(hostname) (this host alone)}  mpirun: $MPIRUN  tt-run: ${TTRUN[*]}"


######################################
# tcp: the ob1 PML over the TCP BTL; ucx on one host: the UCX PML over shared memory
######################################
raw_mpi_tcp() {
  run_case raw_mpi_tcp --require "$OB1" --reject "$UCX" "$MPIRUN" --mca pml ob1 --mca btl self,tcp "${TCP_IFACE[@]}" \
    "${RAW_ARGS[@]}" "$TESTS/mpi_transport_raw_tests"
}

# the UCX PML: in the roce Open MPI (TT_RUN_ROCE_HOME's, else tt-run's)
UCX_PML=1
[ "$DRY_RUN" -eq 1 ] || LD_LIBRARY_PATH=$ROCE_LD "$(dirname "$ROCE_MPIRUN")/ompi_info" --parsable 2>/dev/null \
  | grep -q "mca:pml:ucx:" || UCX_PML=0
raw_mpi_ucx() {
  if [ "$NUM_HOSTS" -gt 0 ]; then return; fi  # one host only: UCX over shared memory, the UCX path without RDMA
  if [ "$UCX_PML" -eq 0 ]; then echo "  ucx: $ROCE_MPIRUN has no UCX PML: not tested"; return; fi
  run_case raw_mpi_ucx --require "$UCX" --reject "$OB1" --reject "$RC" env LD_LIBRARY_PATH="$ROCE_LD" "$ROCE_MPIRUN" \
    --mca pml ucx --mca pml_ucx_tls any --mca pml_ucx_devices any -x UCX_TLS=sm,self -x LD_LIBRARY_PATH "${RAW_ARGS[@]}" \
    "$TESTS/mpi_transport_raw_tests"
}
# One case by name (a CI container runs one transport). A missing device or library fails the selected case.
case "$CASE" in
  raw_mpi_tcp|raw_mpi_ucx|tt_metal_tcp|raw_mpi_roce|raw_mpi_roce_ulfm|tt_metal_roce|tt_metal_roce_relaxed|tt_metal_roce_ucx)
    "$CASE"; exit "$FAILS" ;;
  "") ;;
  *) echo "Unknown --case '$CASE' (one of raw_mpi_tcp raw_mpi_ucx tt_metal_tcp raw_mpi_roce raw_mpi_roce_ulfm tt_metal_roce tt_metal_roce_relaxed tt_metal_roce_ucx)" >&2; exit 2 ;;
esac

raw_mpi_tcp
raw_mpi_ucx

tt_metal_tcp

######################################
# roce: the UCX PML over RC verbs (the raw case allows rc only, so the data has to cross RDMA)
######################################
WHY_NOT=""
[ "$DRY_RUN" -eq 0 ] || ROCE_DEVICES="<the RDMA devices the host probe finds>"
if [ "$DRY_RUN" -eq 0 ]; then
  # one host: this Open MPI is the ranks' too; across hosts the ranks load their own (on SC4 the launcher's differs)
  [ "$UCX_PML" -eq 1 ] || [ "$NUM_HOSTS" -gt 0 ] || WHY_NOT="$ROCE_MPIRUN has no UCX PML (TT_RUN_ROCE_HOME names one that has)"
  NO_RDMA=$(hosts_without_rdma) || { fail "roce: $NO_RDMA"; WHY_NOT=unreachable; }
  ROCE_DEVICES=$(cat "$WORK/roce_devices" 2>/dev/null)
  [ -n "$WHY_NOT" ] || [ -z "$NO_RDMA" ] || WHY_NOT="no ACTIVE RDMA port with its verbs device, or a locked-memory limit under 64 MiB, on $NO_RDMA"
fi
if [ "$WHY_NOT" = unreachable ]; then
  :
elif [ -n "$WHY_NOT" ] && { [ "$NUM_HOSTS" -eq 0 ] || [ "$ROCE_OPTIONAL" -eq 1 ]; }; then
  echo "  roce: not available on ${HOSTS:-this host} ($WHY_NOT): not tested"
elif [ -n "$WHY_NOT" ]; then
  fail "roce: $WHY_NOT"
else
  raw_mpi_roce
  raw_mpi_roce_ulfm
  tt_metal_roce
  tt_metal_roce_relaxed
  tt_metal_roce_ucx
fi

if [ "$DRY_RUN" -eq 1 ]; then echo "=== dry run: nothing was run"
elif [ "$FAILS" -eq 0 ]; then echo "=== MPI transport: all cases passed"
else echo "::error::=== MPI transport: $FAILS case(s) failed"; fi
exit "$FAILS"
