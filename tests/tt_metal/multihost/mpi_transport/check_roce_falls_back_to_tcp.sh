#!/usr/bin/env bash
# tt-run --transport roce on a host without RDMA (the fabric CPU-only lane). Every rank's tt-run-rank finds no RDMA port
# and stops the RoCE launch before its program starts (E101); the guard passes the reports to tt-run, which warns and
# runs the job again over TCP, where the tests pass. Run from the repo root.
set -uo pipefail
log=$(mktemp); trap 'rm -f "$log"' EXIT
fail() { echo "FAIL: $*"; exit 1; }
# never a skip: on a host with RDMA the fallback is not what runs, so the lane is wrong for this check
! ls /dev/infiniband/uverbs* >/dev/null 2>&1 || fail "this host has an RDMA device; the check needs a host without one"

timeout 120 tt-run --transport roce --rank-binding tests/tt_metal/distributed/config/dual_bh_galaxy_rank_binding.yaml \
  --mpi-args "--allow-run-as-root --oversubscribe" ./build/test/tt_metal/multihost/mpi_transport_distributed_context_tests \
  >"$log" 2>&1
rc=$?
cat "$log"
[ "$rc" -eq 0 ] || fail "exit $rc; expected the job to pass over TCP"
for r in 0 1; do grep -q "\[rank $r\] E101 ROCE_NO_RDMA_PORT" "$log" || fail "rank $r did not report E101"; done
grep -q "WARNING: RoCE is not usable for this job, so the WHOLE job runs over TCP instead\. .*E101" "$log" \
  || fail "no warning naming E101"
[ "$(grep -c "PASSED" "$log")" -ge 2 ] || fail "the tests did not pass on both ranks over TCP"
echo "PASS: both ranks reported E101, tt-run warned and the job passed over TCP"
