#!/bin/bash
# prefill_table.sh [n:rounds,..]: all that REPORT.md's prefill table needs, on the tree this file is in: seconds at each length on the build as served
# (tests/test_p_table.py), then the profile of layers 0 to 5 at 128 and 2048 tokens (tests/test_p_time.py chain). For tools/djob.sh, -w 900 for a cold kernel
# cache. Its log is the input of tools/prefill_gap.py. PROFILE_DIR: where the profiler's files go (up to 1 GB, removed again)
T=$(cd "$(dirname "$0")/.." && pwd); D=${PROFILE_DIR:-$(mktemp -d)}; bad=0
echo "RES ==== seconds"; python -u "$T/tests/test_p_table.py" "$@" || { rc=$?; bad=1; [ $rc -ge 124 ] && exit $rc; }
for t in 128 2048; do
  mkdir -p "$D/$t/.logs"; echo "RES ==== profile $t"
  TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_DIR="$D/$t" TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT=2000 python -u "$T/tests/test_p_time.py" chain $t mixed4k || { rc=$?; bad=1; [ $rc -ge 124 ] && exit $rc; }
  rm -rf "${D:?}/$t"
done
exit $bad
