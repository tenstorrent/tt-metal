#!/usr/bin/env bash
# MPI transport, multi-host: does data arrive between hosts over each transport? Every rank sends 1 B .. 16 MiB and
# checks every byte it receives. The cases (the list at the bottom, one command each):
#   tcp   layer 1  raw_mpi_tcp             mpirun (pml ob1, btl self,tcp) runs mpi_transport_probe.cpp, one rank per host
#   tcp   layer 2  ttrun_mpi_context_tcp   tt-run --transport tcp runs two tt-metal ranks (ttrun_transport_probe.py)
#   roce  layer 1  raw_mpi_roce            mpirun (pml ucx, UCX_TLS=rc,self: only RDMA can carry it) runs the probe
#   roce  layer 2  ttrun_mpi_context_roce  tt-run --transport roce runs the two tt-metal ranks
# Layer 1 is MPI alone (no tt-run, no tt-metal); layer 2 is tt-run and tt-metal's MPI context. The roce cases are
# skipped, with the reason, when a host has no RDMA device or the Open MPI has no UCX PML.
#
# Run it from the repository root:
#   ./tests/scripts/multihost/run_mpi_transport_multihost_tests.sh --hosts host1,host2[,...] [--dry-run]
# Needs: the repository and its build at the same path on every host; passwordless ssh between the hosts
# (MPI_TRANSPORT_REMOTE_USER=user reaches another account), or MPI_TRANSPORT_REMOTE=srun inside a Slurm allocation;
# tt-run (MPI_TRANSPORT_TTRUN, else tt-run on PATH, else the ttnn module); TT_RUN_ROCE_HOME for a separate
# UCX-capable Open MPI (as tt-run's --roce-home). --dry-run prints each case's command and runs nothing.
set -uo pipefail

######################################
# Arguments and hosts
######################################
HOSTS=""
DRY_RUN=0
while [ $# -gt 0 ]; do
  case "$1" in
    --hosts) HOSTS="$2"; shift 2;;
    --dry-run) DRY_RUN=1; shift;;
    -h|--help) sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'; exit 0;;
    *) echo "unknown argument: $1 (try --help)"; exit 2;;
  esac
done
HOST_LIST=$(tr ',' ' ' <<<"$HOSTS")
NUM_HOSTS=$(wc -w <<<"$HOST_LIST")
[ "$NUM_HOSTS" -ge 2 ] || { echo "::error::--hosts needs at least two hosts (got: '$HOSTS')"; exit 2; }
HERE="$(pwd)/tests/ttnn/distributed/mpi_transport"
[ -f "$HERE/mpi_transport_probe.cpp" ] || { echo "::error::run it from the repository root"; exit 2; }

# A command on a host: ssh, or srun --overlap inside a Slurm allocation.
SSH_OPTS=(-o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=5)
remote_sh() {  # usage: remote_sh host command
  local host="$1"; shift
  if [ "${MPI_TRANSPORT_REMOTE:-ssh}" = srun ]; then srun --overlap -N1 -n1 -w "$host" bash -c "$*"
  else ssh "${SSH_OPTS[@]}" "${MPI_TRANSPORT_REMOTE_USER:+$MPI_TRANSPORT_REMOTE_USER@}$host" "$*"; fi
}

######################################
# The Open MPI. The launcher is tt-run's (the install mpirun-ulfm resolves into, as get_mpi_launcher finds it, else
# the mpirun on PATH). The ranks load the libmpi tt-metal itself links on the hosts (libtt_metal.so's, as the tt-run
# layer's ranks do): its directory goes first in their LD_LIBRARY_PATH and in the probe's runpath. An Open MPI 4 and 5
# both name their library libmpi.so.40, so a rank that loads another one dies in MPI_Init or runs as a job of its own.
# roce with TT_RUN_ROCE_HOME runs entirely on that install.
######################################
if command -v mpirun-ulfm >/dev/null; then MPI=$(dirname "$(readlink -f "$(command -v mpirun-ulfm)")")
else MPI=$(dirname "$(readlink -f "$(command -v mpirun)")"); fi
FIRST_HOST=$(cut -d' ' -f1 <<<"$HOST_LIST")
[ "$DRY_RUN" -eq 1 ] || LIB=$(remote_sh "$FIRST_HOST" \
  "ldd '$(pwd)/build/lib/libtt_metal.so' 2>/dev/null | awk '/libmpi\\.so/ && \$3 ~ /^\\// {print \$3; exit}'" 2>/dev/null)
LIB=$( [ -n "${LIB:-}" ] && dirname "$LIB" || "$MPI/ompi_info" --parsable --path libdir 2>/dev/null | sed -n 's/^path:libdir://p')
TCP_LD="$LIB:${LD_LIBRARY_PATH:-}"
if [ -n "${TT_RUN_ROCE_HOME:-}" ]; then
  ROCE_MPI="$TT_RUN_ROCE_HOME/ompi-ucx/bin" ROCE_LIB="$TT_RUN_ROCE_HOME/ompi-ucx/lib"
  ROCE_LD="$TT_RUN_ROCE_HOME/ucx/lib:$ROCE_LIB:${LD_LIBRARY_PATH:-}"
else
  ROCE_MPI="$MPI" ROCE_LIB="$LIB" ROCE_LD="$TCP_LD"
fi

if [ -n "${MPI_TRANSPORT_TTRUN:-}" ]; then read -r -a TTRUN <<<"$MPI_TRANSPORT_TTRUN"
elif command -v tt-run >/dev/null 2>&1; then TTRUN=(tt-run)
else TTRUN=(python3 -m ttnn.distributed.ttrun); fi

######################################
# Placement: layer 1 puts one rank on every host; layer 2's two tt-metal ranks go on the first two hosts through a
# rankfile (relative to the repository root, as tt-run hands it to PRRTE).
######################################
SLOTS=$(for h in $HOST_LIST; do printf '%s:1,' "$h"; done); SLOTS=${SLOTS%,}
WORK=$(mktemp -d)
mkdir -p generated/mpi_transport
RANKFILE="generated/mpi_transport/rankfile_$$"
r=0; for h in $(cut -d' ' -f1-2 <<<"$HOST_LIST"); do echo "rank $r=$h slot=0"; r=$((r + 1)); done >"$RANKFILE"
BINDING=tests/tt_metal/distributed/config/dual_bh_galaxy_rank_binding.yaml
TTRUN_MPI_ARGS="--rankfile $RANKFILE --oversubscribe --bind-to none --tag-output"
# tcp's interface: the site's (OMPI_MCA_btl_tcp_if_*) when it chose one, else everything but docker0 and lo
TCP_IFACE=(); env | grep -q '^OMPI_MCA_btl_tcp_if_' || TCP_IFACE=(--mca btl_tcp_if_exclude docker0,lo)
cleanup() {
  [ "$DRY_RUN" -eq 1 ] || for h in $HOST_LIST; do remote_sh "$h" "rm -rf '$WORK'" >/dev/null 2>&1; done
  rm -rf "$WORK" "$RANKFILE"
}
trap cleanup EXIT

######################################
# The probe for layer 1, built with one Open MPI and copied to the same path on every host. A host where that build
# does not load (an older glibc there) builds its own from the source. usage: build_probe <mpi bin dir> <libdir> <LD path>
######################################
build_probe() {
  local mpi="$1" lib="$2" ld="$3" dir; dir="$WORK/$(basename "$(dirname "$mpi")")"
  local probe="$dir/mpi_transport_probe" build
  build="cxx=$mpi/mpicxx; [ -x \$cxx ] || cxx=mpicxx; LD_LIBRARY_PATH=$ld \$cxx -O2 -Wl,-rpath,$lib -o $probe $dir/mpi_transport_probe.cpp"
  mkdir -p "$dir" && cp "$HERE/mpi_transport_probe.cpp" "$dir/"
  [ "$DRY_RUN" -eq 1 ] && { echo "$probe"; return 0; }
  bash -c "$build" >&2 || { echo "::error::the probe did not compile: $build" >&2; return 1; }
  for h in $HOST_LIST; do
    for f in "$probe" "$dir/mpi_transport_probe.cpp"; do
      remote_sh "$h" "mkdir -p '$dir' && cat > '$f.$$' && chmod +x '$f.$$' && mv -f '$f.$$' '$f'" <"$f" >&2 \
        || { echo "::error::could not copy the probe to $h" >&2; return 1; }
    done
    remote_sh "$h" "ldd '$probe' | grep -q 'not found'" 2>/dev/null && remote_sh "$h" "$build" >&2
  done
  echo "$probe"
}

# Why the hosts cannot run roce (nothing when they can).
roce_unavailable() {
  for h in $HOST_LIST; do
    remote_sh "$h" "ls /dev/infiniband/uverbs* >/dev/null 2>&1 && grep -qs ACTIVE /sys/class/infiniband/*/ports/*/state" 2>/dev/null \
      || { echo "no RDMA verbs device with an ACTIVE port on $h"; return; }
  done
  LD_LIBRARY_PATH=$ROCE_LD "$ROCE_MPI/ompi_info" --parsable 2>/dev/null | grep -q "mca:pml:ucx:" \
    || echo "$ROCE_MPI/mpirun has no UCX PML (set TT_RUN_ROCE_HOME to one that has)"
}

######################################
# run_case <name> <ranks that must report ok> <their marker> <a line the log must hold, or -> <command...>
# Prints the command, runs it under a 90 s cap (each case takes seconds), and passes when it exits 0, the log holds the line, and every
# rank printed "[<marker> r=R ...] ok".
######################################
FAILS=0
run_case() {
  local name="$1" ranks="$2" marker="$3" line="$4"; shift 4
  echo "+ [$name] $(printf '%q ' "$@")"
  [ "$DRY_RUN" -eq 1 ] && return 0
  local log="$WORK/$name.log" rc ok
  timeout 90 "$@" >"$log" 2>&1; rc=$?
  ok=$(grep -aoE "\[$marker r=[0-9]+[^]]*\] ok" "$log" | grep -oE "r=[0-9]+" | sort -u | wc -l)
  if [ "$rc" -eq 0 ] && [ "$ok" -eq "$ranks" ] && { [ "$line" = - ] || grep -q "$line" "$log"; }; then
    echo "  PASS  $name  ($ok/$ranks ranks intact)"
  else
    echo "::error::  FAIL  $name  (exit $rc, $ok/$ranks ranks intact)"; tail -40 "$log" | sed 's/^/    /'
    FAILS=$((FAILS + 1))
  fi
}

echo "=== hosts: $HOSTS  tt-run: ${TTRUN[*]}  launcher: $MPI/mpirun  ranks' libmpi: $LIB"

######################################
# tcp: the ob1 PML over the TCP BTL
######################################
TCP_PROBE=$(build_probe "$MPI" "$LIB" "$TCP_LD") || exit 1

run_case raw_mpi_tcp "$NUM_HOSTS" mpi_transport - env LD_LIBRARY_PATH="$TCP_LD" "$MPI/mpirun" \
  --mca pml ob1 --mca btl self,tcp "${TCP_IFACE[@]}" -x LD_LIBRARY_PATH \
  --host "$SLOTS" -np "$NUM_HOSTS" --bind-to none --tag-output "$TCP_PROBE"

run_case ttrun_mpi_context_tcp 2 transport "MPI transport: tcp" "${TTRUN[@]}" --transport tcp \
  --rank-binding "$BINDING" --mpi-args "$TTRUN_MPI_ARGS" python3 "$HERE/ttrun_transport_probe.py"

######################################
# roce: the UCX PML over RC verbs (layer 1 allows rc only, so the data has to cross RDMA)
######################################
WHY=$( [ "$DRY_RUN" -eq 1 ] || roce_unavailable )
if [ -n "$WHY" ]; then
  echo "  SKIP  roce: $WHY"
else
  ROCE_PROBE=$(build_probe "$ROCE_MPI" "$ROCE_LIB" "$ROCE_LD") || exit 1

  run_case raw_mpi_roce "$NUM_HOSTS" mpi_transport - env LD_LIBRARY_PATH="$ROCE_LD" "$ROCE_MPI/mpirun" \
    --mca pml ucx -x UCX_TLS=rc,self -x LD_LIBRARY_PATH \
    --host "$SLOTS" -np "$NUM_HOSTS" --bind-to none --tag-output "$ROCE_PROBE"

  run_case ttrun_mpi_context_roce 2 transport "MPI transport: roce" "${TTRUN[@]}" --transport roce \
    --rank-binding "$BINDING" --mpi-args "$TTRUN_MPI_ARGS" python3 "$HERE/ttrun_transport_probe.py"
fi

if [ "$DRY_RUN" -eq 1 ]; then echo "=== dry run: nothing was run"
elif [ "$FAILS" -eq 0 ]; then echo "=== MPI transport multihost: all cases passed"
else echo "::error::=== MPI transport multihost: $FAILS case(s) failed"; fi
exit "$FAILS"
