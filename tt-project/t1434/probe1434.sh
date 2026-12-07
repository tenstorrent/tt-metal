#!/bin/bash
# t1434 wait probe (read-only, model-free): exit 0 when both chains ended (all.done), one ended with a failure, the
# launcher is gone or the check-in time came; exit 1 while not.
D=/home/smarton/fasth3/tt-metal/tt-project/t1434
if [ -e $D/all.done ]; then echo "t1434: both chains ended: $(cat $D/all.done)"; exit 0; fi
for s in hh oe; do
  if [ -e $D/$s.done ] && [ "$(cat $D/$s.done)" != 0 ]; then echo "t1434: the chain of $s ended with a failure"; exit 0; fi
done
# the detached launcher (chains1434, run 5245) gone without all.done: a reboot or a crash
timeout 40 /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/5245/chains1434.rc > /dev/null 2>&1
case $? in 0 | 4) echo "t1434: the launcher ended without all.done"; exit 0 ;; esac
# a check-in time (epoch in wake-by) so a stalled queue still gets a look
if [ -s $D/wake-by ] && [ "$(date +%s)" -ge "$(cat $D/wake-by)" ]; then echo "t1434: check-in time reached"; exit 0; fi
echo "t1434: waiting on the blx04 broker jobs of the two cells"
exit 1
