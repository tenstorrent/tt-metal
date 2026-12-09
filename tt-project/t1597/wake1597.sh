#!/bin/bash
# t1597: the retry_when probe of the wait on the f201 chains of run 6147: chain1597c (leaf builds, first proof job)
# and chain1597d (waits for chain1597c, then sends the second proof job and writes ROWS.txt with both).
# The chain itself honours other owners of f201: every 2 minutes it reads gate1597.sh check (the holders of f201, the
# broker's job rows, Quad's processes, sulphur's idle check, all live) and sends nothing and asks for no lock while
# another owner shows. This probe wakes the task when chain1597c ended with a failure, when chain1597d is over,
# whatever its exit code, read from the live job record (`ttp detach --check`: a chain that died without an exit
# code reads as gone and wakes too), or when the chain in turn is alive but has written nothing for 15 minutes while
# a live read of f201 (the same gate: its holders and broker job rows) says the box is free: a hung chain. The chain
# writes a line only when the gate's text changes, so silence alone, while another owner holds the box, is no sign
# of a hang. No clock and no marker file. Read-only; exit 0 = the wait is over, 1 = not yet.
set -uo pipefail
cd /home/smarton/fasth3/tt-metal || exit 1
TTP=tt-project/harness/bin/ttp; R=tt-project/state/runs/6147
since=0
for N in chain1597c chain1597d; do
  RC=$R/$N.rc; LOG=$R/$N.log
  out=$($TTP detach --check $RC 2>&1); rc=$?
  case $rc in
    1) m=$(stat -c %Y $LOG 2> /dev/null || echo 0); [ "$m" -ge "$since" ] || m=$since
       age=$(( $(date +%s) - m ))
       if [ "$age" -ge 900 ]; then
         g=$(timeout 45 tt-project/t1597/gate1597.sh check 2> /dev/null)
         case $g in GO*) echo "$N is alive, silent for $((age / 60)) min, and f201 reads free: $g"; exit 0 ;; esac
       fi
       echo "not yet: the f201 chain is alive; it waits on another owner of f201 (read live from the box's holders and broker rows) or runs its own broker jobs"
       exit 1 ;;
    0|4) code=$(head -n 1 $RC 2> /dev/null | tr -dc '0-9')
       if [ $N = chain1597d ] || [ "${code:-1}" != 0 ]; then
         echo "$N ended rc=${code:-?}: $(printf '%s' "$out" | head -n 1 | cut -c1-120)"; exit 0
       fi
       since=$(stat -c %Y $RC 2> /dev/null || echo 0) ;;
    *) echo "$N has no live record (ttp detach --check rc $rc): $(printf '%s' "$out" | head -n 1 | cut -c1-120)"; exit 0 ;;
  esac
done
exit 0
