#!/bin/bash
# wake1267.sh: task #1267's wait probe, read-only. Exit 0 once the CPU chain has ended (whatever its outcome), or once
# the twin chain has ended without its "chain done fail=0" line (a failed twin job is handled at once); else 1.
G=/home/smarton/fasth3/tt-metal; R=$G/tt-project/state/runs
c=$R/4607/chain1267.rc; t=$R/4613/twin1267.rc
if $G/tt-project/harness/bin/ttp detach --check $c >/dev/null 2>&1; then echo "t1267: the CPU chain has ended"; exit 0; fi
if $G/tt-project/harness/bin/ttp detach --check $t >/dev/null 2>&1 && ! grep -q 'chain done fail=0' $G/tt-project/t1267/twin1267.results 2>/dev/null; then
  echo "t1267: the twin chain ended without a clean result"; exit 0
fi
echo "t1267: waits on the CPU chain (chain1267, 448x256 then 1344x768 x 39 frames on CPU)"; exit 1
