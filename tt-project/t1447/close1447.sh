#!/bin/bash
# close1447.sh: ends task 1447's clean-up without a model run (stop order of 11:05 PST 12-07). Waits for the detached
# delete of the task's scratch folder (job rm1447 of run 5270) to end, deletes what is left if that job died, then
# closes machine change 7903. Writes close.log beside itself; exit 0 only when the folder is gone and the entry closed.
#   ttp detach close1447 --idle-ok "waits on the delete of task 1447's scratch folder" -- bash tt-project/t1447/close1447.sh
set -u
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project; L=$P/t1447/close.log
RC=$P/state/runs/5270/rm1447.rc
now() { TZ=America/Los_Angeles date '+%m-%d %H:%M PST'; }
cd $G || exit 1
for i in $(seq 1 720); do [ -e $RC ] && break; sleep 10; done  # at most 2 h
if [ ! -e $RC ]; then echo "$(now) rm1447 has not ended after 2 h; nothing closed" >> $L; exit 1; fi
echo "$(now) rm1447 ended: $(cat $RC)" >> $L
if [ -e /home/smarton/fasth3/data/t1447 ]; then
  rm -rf /home/smarton/fasth3/data/t1447 >> $L 2>&1
fi
if [ -e /home/smarton/fasth3/data/t1447 ]; then echo "$(now) /home/smarton/fasth3/data/t1447 is still there; change 7903 left open" >> $L; exit 1; fi
echo "$(now) /home/smarton/fasth3/data/t1447 is gone" >> $L
$P/harness/bin/ttp machines change close 7903 --why "stop order of 11:05 PST 12-07 for task 1447: folder deleted (rm -rf /home/smarton/fasth3/data/t1447), no clip was ever rendered into it" >> $L 2>&1
r=$?
echo "$(now) change 7903 close: rc $r" >> $L
exit $r
