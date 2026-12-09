#!/bin/bash
# wake6420.sh: the model-free wake check of task 1659 after run 6420. Read-only. Exit 0 when a chain has ended (either
# way) or the 19:25 EST guard has set the stop file; 1 while both chains still run. It prints the same line each time.
t=/home/smarton/fasth3/tt-metal/tt-project; d=/home/smarton/fasth3/data/t1659
if [ ! -e "$d/wake6420.bf16-read" ]; then  # the bf16 forward (chain bf16c31-1659 of run 6408) is read once
  "$t/harness/bin/ttp" detach --check "$t/state/runs/6408/bf16c31-1659.rc" > /dev/null 2>&1
  case $? in 0|2|4) echo "chain bf16c31-1659 ended"; exit 0 ;; esac
  grep -qE '^(STOPPED|STOP-FAILED)' "$d/guard1925.out" 2> /dev/null && { echo "guard1925-1659 set the stop file"; exit 0; }
fi
"$t/harness/bin/ttp" detach --check "$t/state/runs/6420/hf1659.rc" > /dev/null 2>&1
case $? in 0|2|4) echo "chain hf1659 ended"; exit 0 ;; esac
echo "waiting: the bf16 forward on yyz2-c31u02 (chain bf16c31-1659) and the HyperFlow twin on yyz2-c21u08 (chain hf1659)"; exit 1
