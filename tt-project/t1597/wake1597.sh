#!/bin/bash
# t1597: the retry_when probe of the wait on the f201 chain (chain1597b, launched in run 6061).
# The chain itself honours Quad's hold on f201: every 2 minutes it reads gate1597.sh check (the holders of f201, the
# broker's job rows, Quad's processes, sulphur's idle check, all live) and sends nothing and asks for no lock while
# another owner shows. This probe wakes the task when the chain is over, whatever its exit code, read from the live
# job record (`ttp detach --check`: a chain that died without an exit code reads as gone and wakes too), or when the
# chain is alive but has written nothing for 15 minutes while a live read of f201 (the same gate: its holders and
# broker job rows) says the box is free: a hung chain. The chain writes a line only when the gate's text changes, so
# silence alone, while another owner holds the box, is no sign of a hang. No clock, no marker file and no wait on
# sulphur's answer (the coordinator's updates of 02:45 and 02:52 EST 12-09). Read-only; exit 0 = the wait is over,
# 1 = not yet.
set -uo pipefail
cd /home/smarton/fasth3/tt-metal || exit 1
TTP=tt-project/harness/bin/ttp; R=tt-project/state/runs/6061; RC=$R/chain1597b.rc; LOG=$R/chain1597b.log
out=$($TTP detach --check $RC 2>&1); rc=$?
case $rc in
  1) ;;
  0|4) echo "chain1597b ended: $(printf '%s' "$out" | head -n 1 | cut -c1-120)"; exit 0 ;;
  *) echo "chain1597b has no live record (ttp detach --check rc $rc): $(printf '%s' "$out" | head -n 1 | cut -c1-120)"; exit 0 ;;
esac
age=$(( $(date +%s) - $(stat -c %Y $LOG 2> /dev/null || echo 0) ))
if [ "$age" -ge 900 ]; then
  g=$(timeout 45 tt-project/t1597/gate1597.sh check 2> /dev/null)
  case $g in GO*) echo "chain1597b is alive, silent for $((age / 60)) min, and f201 reads free: $g"; exit 0 ;; esac
fi
echo "not yet: chain1597b is alive; it waits on Quad's hold of f201 (read live from the box's holders and broker rows) or runs its own broker jobs"
exit 1
