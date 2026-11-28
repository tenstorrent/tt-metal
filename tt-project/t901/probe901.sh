#!/bin/bash
# t901 wait probe: 0 once both device chains ended (or the first died without its end marker), 1 while they run.
D=/home/smarton/fasth3/tt-metal/tt-project/state/runs/3326
T=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t901/tt-project/t901
ttp=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
if $ttp detach --check $D/chain901e.rc >/dev/null 2>&1; then echo "t901: both chains ended"; exit 0; fi
if $ttp detach --check $D/chain901d.rc >/dev/null 2>&1 && [ ! -e $T/chain901.done ]; then
  echo "t901: chain901d ended without its end marker"; exit 0; fi
echo "t901: waits on its blx04 chains ($(tail -1 $T/chain901.state 2>/dev/null | tr '\t' ' '))"; exit 1
