#!/bin/bash
# reorder1792.sh   (task 1792, order of 17:46 PST 12-13): text 6 (running) -> text 4 -> fl 4 -> fl 6, without
# touching the running render. Copies the new job1792.sh (with the defer check) and tail1792.sh to the box under
# temporary names, moves them into place, writes the file defer (fl:6) and starts tail1792.sh detached.
# Refuses when the queue is already past the text 6 render or a tail runs. Run under `ttp lock --cpu yyz2-c21u08 --`.
set -euo pipefail
R=/home/smarton/fasth3/tt-metal; X=$R/tt-project/t1792; A=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-t1792
SSH="ssh -n -o BatchMode=yes -o ConnectTimeout=20"
bash -n $X/job1792.sh; bash -n $X/tail1792.sh
S=$(mktemp -d); trap 'rm -rf $S' EXIT
cp $X/job1792.sh $S/job1792.sh.new; cp $X/tail1792.sh $S/tail1792.sh.new
$R/tt-project/harness/bin/ttp copy -- rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=20" $S/job1792.sh.new $S/tail1792.sh.new $A:$T/bin/
H1=$(sha256sum $X/job1792.sh | cut -c1-64); H2=$(sha256sum $X/tail1792.sh | cut -c1-64)
timeout 90 $SSH $A "set -e; cd $T; Q=detach
  [ -d /proc/\$(cat \$Q/queue.pid) ] || { echo 'the queue does not run: nothing to reorder'; exit 7; }
  [ \"\$(grep -c ' start ' \$Q/queue.log)\" = 1 ] || { echo 'the queue is past its first render: not reordered'; tail -3 \$Q/queue.log; exit 7; }
  [ ! -e \$Q/tail.pid ] || [ ! -d /proc/\$(cat \$Q/tail.pid) ] || { echo 'a tail runs already'; exit 7; }
  [ \"\$(sha256sum bin/job1792.sh.new | cut -c1-64)\" = $H1 ] && [ \"\$(sha256sum bin/tail1792.sh.new | cut -c1-64)\" = $H2 ] || { echo 'the copies differ'; exit 8; }
  cp -p bin/job1792.sh bin/job1792.sh.before-reorder
  echo fl:6 > defer.tmp; mv defer.tmp defer
  mv bin/job1792.sh.new bin/job1792.sh; mv bin/tail1792.sh.new bin/tail1792.sh
  { setsid nohup bash $T/bin/tail1792.sh > \$Q/tail.out 2>&1 < /dev/null & }
  sleep 2; echo \"defer: \$(cat defer); tail pid \$(cat \$Q/tail.pid) alive \$([ -d /proc/\$(cat \$Q/tail.pid) ] && echo yes || echo no)\"; tail -2 \$Q/queue.log
  ps -o pid,ni,etimes,args --no-headers -p \$(cat ref-text-s42/pid) | cut -c1-120"
