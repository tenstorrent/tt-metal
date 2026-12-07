#!/bin/bash
# t1442 wait probe (read-only, model-free, run from the project root): exit 0 when a chain's clips are measured and
# not yet judged (log/post-<chain>.done without log/judged-<chain>), when a chain ended with a failure code or is
# gone without a result, when the post watch ended, or at the check-in time in log/wake-by; exit 1 while not.
T=/home/smarton/fasth3/tt-metal/tt-project; D=$T/t1442; R=/home/smarton/fasth3/private/eros-adapters
for N in cL cH cLo; do
  if [ -e "$R/log/post-$N.done" ] && [ ! -e "$R/log/judged-$N" ]; then echo "t1442: chain $N's clips are measured and wait for their look"; exit 0; fi
done
for N in cL cH cLo; do
  if [ -e "$D/$N.done" ]; then
    rc=$(head -c 8 "$D/$N.done" | tr -dc 0-9)
    if [ "$rc" != 0 ] && [ ! -e "$R/log/seen-fail-$N" ]; then echo "t1442: chain $N ended with code ${rc:-none}"; exit 0; fi
  else
    p=$(head -c 12 "$D/$N.pid" 2>/dev/null | tr -dc 0-9)
    if [ -n "$p" ] && [ ! -d "/proc/$p" ]; then echo "t1442: chain $N is gone without a result"; exit 0; fi
  fi
done
if [ ! -e "$R/log/judged-all" ]; then
  for rc in $T/state/runs/5240/postwatch1442.rc $T/state/runs/5277/postwatch1442.rc; do  # no glob over every run folder: it took minutes under host load
    if [ -e "$rc" ]; then echo "t1442: the post watch ended (rc $(head -c 8 "$rc" | tr -dc 0-9))"; exit 0; fi
  done
fi
w=$(head -c 12 "$R/log/wake-by" 2>/dev/null | tr -dc 0-9)
if [ -n "$w" ] && [ "$(date +%s)" -ge "$w" ]; then echo "t1442: check-in time"; exit 0; fi
echo "t1442: waits on the blx04 broker for the adapter clips (chains cL, cH, cLo) and their post step"
exit 1
