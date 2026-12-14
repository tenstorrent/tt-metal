#!/bin/bash
# stagebf16-1792.sh (task 1792, run 7165): puts the bf16 control on the box without touching the running render:
# copies job1792.sh (DTYPE option), after1792.sh and cmpref1792.py under temporary names, moves them into place and
# starts after1792.sh detached. Refuses when an after script runs already. Run under `ttp lock --cpu yyz2-c21u08 --`.
set -euo pipefail
R=/home/smarton/fasth3/tt-metal; X=$R/tt-project/t1792; A=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-t1792
SSH="ssh -n -o BatchMode=yes -o ConnectTimeout=20"
bash -n $X/job1792.sh; bash -n $X/after1792.sh
S=$(mktemp -d); trap 'rm -rf $S' EXIT
for f in job1792.sh after1792.sh cmpref1792.py; do cp $X/$f $S/$f.new; done
$R/tt-project/harness/bin/ttp copy -- rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=20" $S/job1792.sh.new $S/after1792.sh.new $S/cmpref1792.py.new $A:$T/bin/
H=$(cd $S && sha256sum job1792.sh.new after1792.sh.new cmpref1792.py.new)
timeout 90 $SSH $A "set -e; cd $T; Q=detach
  [ ! -e \$Q/after.pid ] || [ ! -d /proc/\$(cat \$Q/after.pid) ] || { echo 'an after script runs already'; exit 7; }
  (cd bin && echo '$H' | sha256sum -c --quiet) || { echo 'the copies differ'; exit 8; }
  cp -p bin/job1792.sh bin/job1792.sh.before-bf16
  for f in job1792.sh after1792.sh cmpref1792.py; do mv bin/\$f.new bin/\$f; done
  { setsid nohup bash $T/bin/after1792.sh > \$Q/after.out 2>&1 < /dev/null & }
  sleep 2; echo \"after pid \$(cat \$Q/after.pid) alive \$([ -d /proc/\$(cat \$Q/after.pid) ] && echo yes || echo no)\"; tail -1 \$Q/after.log
  tail -3 \$Q/queue.log; tail -c 300 \$Q/ref-text-f4.log | tr '\r' '\n' | tail -2 | cut -c1-200
  ps -o pid,ni,etimes,rss,args --no-headers -p \$(cat ref-text-s42-f4/pid) | cut -c1-110; df -h --output=avail /mnt/raid | tail -1; cut -d' ' -f1-3 /proc/loadavg"
