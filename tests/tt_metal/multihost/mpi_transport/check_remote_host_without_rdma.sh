#!/usr/bin/env bash
# --transport roce with a remote host that has no RDMA: each rank's tt-run-rank checks its own host before the program
# starts, so the job stops at once and names the host and the cause, instead of failing inside MPI_Init. The remote
# host ("nowhere") is this one, reached through agents/ssh_no_rdma; the ranks get tt-run's RoCE line (pml ucx,
# UCX_TLS=rc,sm,self) through tt-run-rank. Needs a host without RDMA (the fabric CPU-only lane). Run from the repo root.
set -uo pipefail
here=$(dirname "$(readlink -f "$0")")
if ls /dev/infiniband/uverbs* >/dev/null 2>&1; then echo "SKIP: this host has an RDMA device; the check needs one without"; exit 0; fi
if command -v mpirun-ulfm >/dev/null; then MPIRUN="$(dirname "$(readlink -f "$(command -v mpirun-ulfm)")")/mpirun"; else MPIRUN=mpirun; fi
log=$(mktemp); trap 'rm -f "$log"' EXIT
start=$(date +%s)
timeout 60 "$MPIRUN" --allow-run-as-root --host nowhere:2 --oversubscribe --prtemca plm_ssh_agent "$here/agents/ssh_no_rdma" \
  --mca pml ucx -x UCX_TLS=rc,sm,self ./build/tools/scaleout/tt-run-rank -- ./build/test/tt_metal/multihost/mpi_transport_raw_tests \
  >"$log" 2>&1
rc=$? took=$(( $(date +%s) - start ))
cat "$log"
fail() { echo "FAIL: $*"; exit 1; }
[ "$rc" -ne 0 ] && [ "$rc" -ne 124 ] || fail "exit $rc; expected the job to stop at once with a non-zero code"
[ "$took" -lt 30 ] || fail "took ${took} s; expected the job to stop at once"
grep -q -- "--transport roce: no ACTIVE RDMA port with its verbs device (/dev/infiniband) on this host (on " "$log" \
  || fail "no line naming the host and the missing RDMA device"
grep -q "PASSED\|RUN  " "$log" && fail "a test ran on the host without RDMA"
echo "PASS: the job stopped in ${took} s (exit $rc), naming the host without RDMA"
