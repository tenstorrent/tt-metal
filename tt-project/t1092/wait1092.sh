#!/bin/bash
# t1092 wait probe: exit 0 when the device chain (chain1092, run 3944) has ended, whatever its outcome; else 1.
# Read-only, model-free. The chain: turbo-49 job, base-lo job, exports, then the CPU-only measures of the new rows.
D=/home/smarton/fasth3/tt-metal/tt-project/t1092
RC=/home/smarton/fasth3/tt-metal/tt-project/state/runs/3944/chain1092.rc
out=$(/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check $RC 2>&1); rc=$?
case $rc in
  0|4) echo "t1092: chain ended (check $rc; chain's own code $(cat $D/chain1092.done 2>/dev/null || echo none)): $(tail -n 1 $D/chain1092.results 2>/dev/null | cut -c1-140)"; exit 0 ;;
  1) echo "t1092: waiting on chain1092 (blx04 broker jobs, then CPU measures): $(tail -n 1 $D/chain1092.results 2>/dev/null | cut -c1-120) | $(tail -n 1 $D/chain1092.log 2>/dev/null | cut -c1-100)"; exit 1 ;;
  *) echo "t1092: detach check answered $rc: $out" | cut -c1-200; exit $rc ;;
esac
