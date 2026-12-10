#!/bin/bash
# Read only: has a detached chain of task 1700 ended? Exit 0 when it ended (its end line is printed), 1 while it runs.
#   probe1700.sh <the chain's .rc file as `ttp detach` printed it, or its name, e.g. job1-1700> [<lane, default yyz2-c21u08>]
# Exit 2: no such job was ever recorded (a wrong name).
# It reads the rc file, asks `ttp detach --check` and prints the chain's last line on this host. It touches no box,
# takes no lock and sends nothing, so it is safe as a retry_when probe.
RC=${1:?the rc file or the name of the detached chain}; BOX=${2:-yyz2-c21u08}
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
C=${T1700_ROOT:-/home/smarton/fasth3/data/t1700}/chain/$BOX
last() { tail -n 1 "$C/state" 2> /dev/null | cut -c1-120; }
if [ -e "$RC" ]; then
  r=$(head -c 16 "$RC" | tr -cd '0-9')
  case $r in 0) w="CHAIN_DONE" ;; 6) w="an arm FAILED" ;; 75) w="LOCK-NOT-OURS-15MIN: the lane stayed busy, launch again later" ;; *) w="CHAIN_FAIL or killed" ;; esac
  echo "chain ended rc=${r:-?} ($w); last job line: $(last)"; exit 0
fi
"$TTP" detach --check "$RC" > /dev/null 2>&1; rc=$?
case $rc in
0) echo "chain ended rc=0 (CHAIN_DONE); last job line: $(last)"; exit 0 ;;
4) echo "chain ended, not with rc 0 (an arm FAILED, CHAIN_FAIL, the lock wait of 15 min, or killed: see its .log); last job line: $(last)"; exit 0 ;;
1) echo "chain still runs; last job line: $(last)"; exit 1 ;;
*) echo "no detached job is recorded at $RC (ttp detach --check: $rc)"; exit 2 ;;
esac
