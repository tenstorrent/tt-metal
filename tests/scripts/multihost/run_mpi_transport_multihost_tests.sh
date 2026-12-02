#!/usr/bin/env bash
# MPI transport, multi-host: does data arrive between hosts over each transport? One rank per host.
#   layer 1, raw MPI: mpirun with the transport's line runs mpi_transport_probe.cpp directly (no tt-run, no tt-metal);
#            roce allows only RC verbs (UCX_TLS=rc,self), so a pass means the data crossed RDMA.
#   layer 2, tt-run + tt-metal's MPI context: tt-run --transport <t> runs two tt-metal ranks (ttrun_transport_probe.py,
#            no device opened) on the first two hosts; they exchange data through the distributed context.
# Every rank sends 1 B .. 16 MiB and checks every byte. A transport the launch host cannot run is skipped and says why.
#
# Run it yourself, from the repository root:
#   ./run_mpi_transport_multihost_tests.sh --hosts host1,host2[,...] [--transports "tcp roce"]
# Needs: the repository and its build at the same path on every host; passwordless ssh between the hosts
# (MPI_TRANSPORT_REMOTE_USER=user reaches another account), or MPI_TRANSPORT_REMOTE=srun inside a Slurm allocation;
# tt-run (MPI_TRANSPORT_TTRUN, else tt-run on PATH, else the ttnn module); TT_RUN_ROCE_HOME for a separate
# UCX-capable Open MPI.
set -uo pipefail

hosts=""
transports="tcp roce"
while [ $# -gt 0 ]; do
  case "$1" in
    --hosts) hosts="$2"; shift 2;;
    --transports) transports="$2"; shift 2;;
    -h|--help) sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; exit 0;;
    *) echo "unknown argument: $1 (try --help)"; exit 2;;
  esac
done
host_list=$(tr ',' ' ' <<<"$hosts")
num_hosts=$(wc -w <<<"$host_list")
[ "$num_hosts" -ge 2 ] || { echo "::error::--hosts needs at least two hosts (got: '$hosts')"; exit 2; }
here="$(pwd)/tests/ttnn/distributed/mpi_transport"
[ -f "$here/mpi_transport_probe.cpp" ] || { echo "::error::run it from the repository root"; exit 2; }

REMOTE_USER="${MPI_TRANSPORT_REMOTE_USER:-}"
SSH_OPTS=(-o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=5)
remote_sh() {  # usage: remote_sh host command
  local host="$1"; shift
  if [ "${MPI_TRANSPORT_REMOTE:-ssh}" = srun ]; then srun --overlap -N1 -n1 -w "$host" bash -c "$*"
  else ssh "${SSH_OPTS[@]}" "${REMOTE_USER:+$REMOTE_USER@}$host" "$*"; fi
}
stage() {  # copy a file to the same path on a host, executable. usage: stage host file
  local host="$1" f="$2"
  remote_sh "$host" "mkdir -p '$(dirname "$f")' && cat > '$f.$$' && chmod +x '$f.$$' && mv -f '$f.$$' '$f'" <"$f"
}

if [ -n "${MPI_TRANSPORT_TTRUN:-}" ]; then read -r -a ttrun <<<"$MPI_TRANSPORT_TTRUN"
elif command -v tt-run >/dev/null 2>&1; then ttrun=(tt-run)
else ttrun=(python3 -m ttnn.distributed.ttrun); fi

work=$(mktemp -d)
mkdir -p generated/mpi_transport
rankfile="generated/mpi_transport/rankfile_$$"  # relative to the repository root, as tt-run hands it to PRRTE
r=0; for h in $(echo "$host_list" | cut -d' ' -f1-2); do echo "rank $r=$h slot=0"; r=$((r + 1)); done >"$rankfile"
cleanup() {
  for h in $host_list; do remote_sh "$h" "rm -rf '$work'" >/dev/null 2>&1; done
  rm -rf "$work" "$rankfile"
}
trap cleanup EXIT

# The Open MPI a transport runs on: TT_RUN_ROCE_HOME's for roce, else PATH's (as transport_common.py).
# The Open MPI a transport runs on: TT_RUN_ROCE_HOME's for roce, else tt-run's own (the install mpirun-ulfm resolves
# into, as get_mpi_launcher finds it), else the mpirun on PATH. Every tool comes from that launcher's directory, and its
# libdir goes first for the probe and the ranks: an Open MPI 4 and 5 both name their library libmpi.so.40, so a probe
# that loads the other one dies in MPI_Init.
mpi_dir() {
  if [ "$1" = roce ] && [ -n "${TT_RUN_ROCE_HOME:-}" ]; then echo "$TT_RUN_ROCE_HOME/ompi-ucx/bin"
  elif command -v mpirun-ulfm >/dev/null; then dirname "$(readlink -f "$(command -v mpirun-ulfm)")"
  else dirname "$(readlink -f "$(command -v mpirun)")"; fi
}
mpi_bin() { echo "$(mpi_dir "$1")/$2"; }
mpi_libdir() { "$(mpi_bin "$1" ompi_info)" --parsable --path libdir 2>/dev/null | sed -n 's/^path:libdir://p'; }
mpi_ld() {
  local ld; ld="$(mpi_libdir "$1"):${LD_LIBRARY_PATH:-}"
  if [ "$1" = roce ] && [ -n "${TT_RUN_ROCE_HOME:-}" ]; then ld="$TT_RUN_ROCE_HOME/ucx/lib:$ld"; fi
  echo "$ld"
}
unavailable() {  # why the hosts cannot run the transport (nothing when they can)
  [ "$1" = roce ] || return 0
  for h in $host_list; do
    remote_sh "$h" "ls /dev/infiniband/uverbs* >/dev/null 2>&1 && grep -qs ACTIVE /sys/class/infiniband/*/ports/*/state" 2>/dev/null \
      || { echo "no RDMA verbs device with an ACTIVE port on $h"; return; }
  done
  LD_LIBRARY_PATH=$(mpi_ld roce) "$(mpi_bin roce ompi_info)" --parsable 2>/dev/null | grep -q "mca:pml:ucx:" \
    || echo "$(mpi_bin roce mpirun) has no UCX PML (set TT_RUN_ROCE_HOME to one that has)"
}
raw_line() {
  case "$1" in
    tcp) echo "--mca pml ob1 --mca btl self,tcp$(env | grep -q '^OMPI_MCA_btl_tcp_if_' || echo ' --mca btl_tcp_if_exclude docker0,lo')";;
    roce) echo "--mca pml ucx -x UCX_TLS=rc,self";;
  esac
}

fails=0
result() {  # usage: result name rc log expected-ok-ranks tag
  local ok; ok=$(grep -aoE "\[$5 r=[0-9]+[^]]*\] ok" "$3" | grep -oE "r=[0-9]+" | sort -u | wc -l)
  if [ "$2" -eq 0 ] && [ "$ok" -eq "$4" ]; then echo "  PASS  $1  ($ok/$4 ranks intact)"
  else echo "::error::  FAIL  $1  (exit $2, $ok/$4 ranks intact)"; tail -40 "$3" | sed 's/^/    /'; fails=$((fails + 1)); fi
}

echo "=== hosts: $hosts  transports: $transports  tt-run: ${ttrun[*]}"
for transport in $transports; do
  why=$(unavailable "$transport")
  if [ -n "$why" ]; then echo "  SKIP  $transport: $why"; continue; fi

  echo "--- $transport, layer 1: raw mpirun across $num_hosts hosts"
  probe="$work/$transport/mpi_transport_probe"
  mkdir -p "$(dirname "$probe")"
  LD_LIBRARY_PATH=$(mpi_ld "$transport") "$(mpi_bin "$transport" mpicxx)" -O2 -Wl,-rpath,"$(mpi_libdir "$transport")" -o "$probe" "$here/mpi_transport_probe.cpp" \
    || { echo "::error::the probe did not compile"; exit 1; }
  # a probe built here may not load on a host (an older glibc there): that host builds its own from the source
  cp "$here/mpi_transport_probe.cpp" "$(dirname "$probe")/"
  for h in $host_list; do
    stage "$h" "$probe" && stage "$h" "$(dirname "$probe")/mpi_transport_probe.cpp" \
      || { echo "::error::could not stage the probe on $h"; exit 1; }
    remote_sh "$h" "ldd '$probe' | grep -q 'not found'" 2>/dev/null \
      && remote_sh "$h" "LD_LIBRARY_PATH=$(mpi_ld "$transport") $(mpi_bin "$transport" mpicxx) -O2 -Wl,-rpath,$(mpi_libdir "$transport") -o '$probe' '$(dirname "$probe")/mpi_transport_probe.cpp'"
  done
  slots=$(for h in $host_list; do printf '%s:1,' "$h"; done); slots=${slots%,}
  log="$work/raw_$transport.log"
  # shellcheck disable=SC2046
  LD_LIBRARY_PATH=$(mpi_ld "$transport") timeout 120 "$(mpi_bin "$transport" mpirun)" $(raw_line "$transport") \
    -x LD_LIBRARY_PATH --host "$slots" -np "$num_hosts" --bind-to none --tag-output "$probe" >"$log" 2>&1
  result "raw_mpi_$transport" $? "$log" "$num_hosts" mpi_transport

  echo "--- $transport, layer 2: tt-run --transport $transport, two tt-metal ranks on two hosts"
  log="$work/ttrun_$transport.log"
  timeout 600 "${ttrun[@]}" --transport "$transport" \
    --rank-binding tests/tt_metal/distributed/config/dual_bh_galaxy_rank_binding.yaml \
    --mpi-args "--rankfile $rankfile --oversubscribe --bind-to none --tag-output" \
    python3 "$here/ttrun_transport_probe.py" >"$log" 2>&1
  rc=$?
  grep -q "MPI transport: $transport" "$log" || { echo "::error::tt-run did not choose $transport"; rc=1; }
  result "ttrun_mpi_context_$transport" "$rc" "$log" 2 transport
done

if [ "$fails" -eq 0 ]; then echo "=== MPI transport multihost: all cases passed"; else echo "::error::=== MPI transport multihost: $fails case(s) failed"; fi
exit "$fails"
