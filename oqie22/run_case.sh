#!/bin/bash
# oqie.22: one device job = one pytest process running exact real-data perf items on the Galaxy 4x4 subtorus, with
# the op-alone plugin (oqie22_opalone.py), through the checkout's scripts/run_safe_pytest.sh.
#
# Usage: oqie22/run_case.sh <worktree> <variant-label> <item-suffix> [<item-suffix> ...]
#   item-suffix: the parameter id after "test_sparse_mla_real_data_perf[", e.g.
#   galaxy-4x4-subtorus-kimi_k3_1-L11-max-64k
# Env: OQIE22_LOG_DIR (default the orchestrator's oqie.22 log dir), OQIE22_RESULTS (JSON root),
#      OQIE22_PRIO (marker name, default P2a-oqie22), TT_DEVICE_PRIORITY_DIR.
# The job waits (host side) while a priority marker that sorts before its own exists; it never queues on the lock
# for that. Each run writes a new log with timestamped lines and a heartbeat every 60 s.
set -uo pipefail
WT=$1 VARIANT=$2
shift 2
LOG_DIR=${OQIE22_LOG_DIR:-/home/mvasilijevic/repos/sparse-sdpa-orch/logs/oqie.22}
RESULTS=${OQIE22_RESULTS:-/data/mvasilijevic/experiments/2026-12-07-oqie/oqie.22/runs}
PRIO=${OQIE22_PRIO:-P2a-oqie22}
PDIR=${TT_DEVICE_PRIORITY_DIR:-}
HARNESS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TEST=models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py::test_sparse_mla_real_data_perf
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
LOG="$LOG_DIR/run-$VARIANT-$STAMP.log"
# One JIT cache per variant: a knob that lives only in a kernel header must not reuse another variant's binaries.
JIT=${OQIE22_JIT_ROOT:-$HOME/.cache/oqie22-jit}/$VARIANT
mkdir -p "$LOG_DIR" "$RESULTS/$VARIANT"
chmod g+rx "$RESULTS" "$RESULTS/$VARIANT" 2>/dev/null
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
say() { echo "[$(ts)] $*" | tee -a "$LOG"; }

cd "$WT" || exit 3
items=()
for s in "$@"; do items+=("$TEST[$s]"); done
say "stage start variant=$VARIANT worktree=$WT head=$(git rev-parse HEAD) items=$*"
say "jit cache: $JIT"
say "dirty files: $(git diff --name-only HEAD -- . ':!oqie22' | tr '\n' ' ')"
say "dirty diff sha1: $(git diff HEAD -- . ':!oqie22' | sha1sum | cut -c1-40)"
say "host lib: $(stat -c '%y' build/lib/_ttnncpp.so 2>/dev/null) factory src: $(stat -c '%y' ttnn/cpp/ttnn/operations/transformer/sdpa/device/sparse_sdpa_program_factory.cpp) tuning src: $(stat -c '%y' ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/sparse_sdpa_tuning.hpp)"

# Refuse a stale host: any sparse_sdpa host source or the tuning header newer than the library.
stale=$(find ttnn/cpp/ttnn/operations/transformer/sdpa/device -maxdepth 1 -name 'sparse_sdpa*' -newer build/lib/_ttnncpp.so; \
        find ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels -name 'sparse_sdpa_tuning.hpp' -newer build/lib/_ttnncpp.so)
if [[ -n "$stale" ]]; then say "STALE HOST LIBRARY, not running: $stale"; exit 3; fi

if [[ -n "$PDIR" ]]; then
  while true; do
    # Compare priorities (the name up to the first '-'), not whole names: equal priorities follow lock order.
    higher=$(ls "$PDIR" 2>/dev/null | LC_ALL=C sort | awk -F- -v me="${PRIO%%-*}" '$1 < me')
    [[ -z "$higher" ]] && break
    say "waiting: higher-priority marker(s): $higher"
    sleep 30
  done
fi

say "stage pytest (waits for the device lock first)"
( while sleep 60; do echo "[$(ts)] heartbeat" >> "$LOG"; done ) &
HB=$!
TT_VISIBLE_DEVICES=2,3,6,7,10,11,14,15,18,19,22,23,26,27,30,31 \
TT_MESH_GRAPH_DESC_PATH=$WT/models/demos/deepseek_v3_d_p/experimental_descriptors/single_bh_galaxy_subtorus_xy4_graph_descriptor.textproto \
TT_METAL_SHM_TRACKING_DISABLED=1 \
HF_HUB_OFFLINE=1 TT_METAL_CACHE="$JIT" TT_METAL_HOME="$WT" \
PYTHONPATH="$HARNESS${PYTHONPATH:+:$PYTHONPATH}" \
OQIE22_OUT_DIR="$RESULTS/$VARIANT" OQIE22_VARIANT="$VARIANT" \
  scripts/run_safe_pytest.sh --run-all "${items[@]}" -p oqie22_opalone -s -vv --durations=0 2>&1 \
  | while IFS= read -r line; do echo "[$(ts)] $line"; done >> "$LOG"
rc=${PIPESTATUS[0]}
kill $HB 2>/dev/null
say "stage done rc=$rc $(grep -o 'SAFE_PYTEST_RESULT:.*' "$LOG" | tail -1)"
grep -h "OQIE22_SUMMARY\|OQIE22_PLAN \|OQIE22_RECORD" "$LOG" | sed 's/^/  /' | tee -a /dev/null
chmod -R g+rX "$RESULTS/$VARIANT" 2>/dev/null
echo "LOG $LOG"
exit $rc
