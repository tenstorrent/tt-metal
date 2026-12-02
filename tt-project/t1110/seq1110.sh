#!/bin/bash
# t1110: the device jobs left, in order, each with its CPU step (17:05 PST update: the Turbo control first, it decides
# a run of hours; then the per-forward job, the original budget's second job).
#   seq1110.sh <commit>
# 1. chain `turbo` (one 600 s job and at most one retry): the Mystic control's cells with the plain Turbo file, all dense.
#    Then its exports, strips and bgkept lines (post1110.sh, in the background: its steps take turns with the reference).
# 2. chain `ctl2`: the picked cell twice with the rows read back after each forward. Then devfwd1110.sh.
# Detached: ttp detach dev1110 --idle-ok "waits on the blx04 broker, then fasth3-cpu steps" -- bash seq1110.sh <commit>
set -u
SHA=${1:?commit}
R=/home/smarton/fasth3/tt-metal; D=$R/tt-project/t1110
cd $R
rc=0
bash $D/chain1110.sh $SHA turbo || { rc=$?; echo "chain turbo ended rc=$rc"; }
T1110_ARM=turbo T1110_DROP_YUV_MB=100 bash $D/post1110.sh > $D/post1110-turbo.log 2>&1 &
post=$!
bash $D/chain1110.sh $SHA ctl2 || { rc2=$?; echo "chain ctl2 ended rc=$rc2"; rc=$rc2; }
wait $post || echo "post turbo rc=$?"
echo "$(TZ=America/Los_Angeles date '+%H:%M PST') turbo post done: $(ls /home/smarton/fasth3/private/fine-noise/repaint-reference/strips | grep -c '^dev-turbo-dense-.*png$') strips"
[ ! -s /home/smarton/fasth3/data/t1110/dev/10s-448x256-s44-fwd.fwd1.pt ] || bash $D/devfwd1110.sh 10s-448x256-s44 || rc=$?
echo "$(TZ=America/Los_Angeles date '+%H:%M PST') seq1110 done rc=$rc"
exit $rc
