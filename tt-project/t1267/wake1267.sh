#!/bin/bash
# Task 1267: the wait probe of the hand-off. Exit 0 once the CPU chain has ended (whatever its outcome), or the twin
# chain ended without a clean result; 1 while the CPU chain runs. Read-only.
G=/home/smarton/fasth3/tt-metal; R=$G/tt-project/state/runs
c=$R/4645/chain1267.rc; t=$R/4613/twin1267.rc
if $G/tt-project/harness/bin/ttp detach --check $c >/dev/null 2>&1; then echo "t1267: the CPU chain has ended"; exit 0; fi
if $G/tt-project/harness/bin/ttp detach --check $t >/dev/null 2>&1 && ! grep -q 'chain done fail=0' $G/tt-project/t1267/twin1267.results 2>/dev/null; then
  echo "t1267: the twin chain ended without a clean result"; exit 0
fi
echo "t1267: waits on the CPU chain (chain1267, 1344x768 x 39 frames on CPU, then the read of both parts)"; exit 1
