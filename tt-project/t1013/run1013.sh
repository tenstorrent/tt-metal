#!/bin/bash
# t1013 device chain (user msg 1613: 20 seeds, full steps against the step cache, 10 s clips of 10Eros-Max Non-Turbo):
# the three parts one after another, each as chain1013e.sh's 600 s preemptable blx04 broker jobs, one at a time.
#   a  image cell, first+last-frame jobs on the two still prompts (task 932's test): 15 new seeds and seed 0 again
#   t  text cell, camera prompts cam1-cam4: 15 new seeds and cam1 seed 0 again
#   b  image cell, start-frame jobs on the camera prompts: 20 seeds; the start frame of seeds 5-19 is frame 0 of
#      part t's full-steps clip of the same prompt and seed (seeds 0-4: task 932's start frames)
# After each part's first job: the kernel-cache files linked from task 932 must still hold what they held
# (jit.sums); if not, the cache becomes a reflink copy, so nothing more is written through the links.
# Stops at the first part that does not complete. Relaunch unchanged: finished clips and submitted jobs are kept.
#   ttp detach chain1013 --step none --resumable --idle-ok "waits on the blx04 broker" -- bash <this folder>/run1013.sh <commit>
set -o pipefail
COMMIT=${1:?commit}
D=$(cd "$(dirname "$0")" && pwd); P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1013
L=$D/run1013.log
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M PST') $*" | tee -a "$L"; }
jit_check() {
  [ -e $R/jit.sums ] && [ ! -e $R/jit.checked ] || return 0
  if (cd $R/jit && sha256sum -c --quiet $R/jit.sums) > $R/jit.check.out 2>&1; then
    say "kernel cache: the $(wc -l < $R/jit.sums) checked files linked from task 932 are unchanged"; echo ok > $R/jit.checked
  else
    say "kernel cache: a linked file changed ($(head -1 $R/jit.check.out)): back to a reflink copy"
    cp -r --reflink=always $R/jit $R/jit.reflink && mv $R/jit $R/jit.links && mv $R/jit.reflink $R/jit && rm -rf $R/jit.links
    echo reflink > $R/jit.checked
  fi
}
for part in a t b; do
  if [ $part = b ]; then
    for cs in $(tr ',' '\n' < $D/plan.b | awk -F: '{print $2 "_s" $3}' | sort -u); do
      [ -e $R/cases/$cs.png ] && continue
      src=$R/e2e/t/t2v_${cs}_off.mp4
      [ -r $src ] || { say "part b: no $src for the start frame"; exit 3; }
      $P/harness/bin/fasth3-cpu ffmpeg -nostdin -v error -y -i $src -frames:v 1 $R/cases/.$cs.png < /dev/null \
        && mv $R/cases/.$cs.png $R/cases/$cs.png || { say "part b: no start frame from $src"; exit 3; }
    done
  fi
  say "part $part: $(tr ',' '\n' < $D/plan.$part | wc -l) clips planned, $({ ls $R/e2e/$part/gen_*_s*.json 2>/dev/null || true; } | wc -l) done"
  ( # the check runs once the part's first job has ended
    while [ ! -s $D/chain1013-e2e-$part.results ] && [ ! -e $D/chain1013-e2e-$part.done ]; do sleep 30; done; jit_check ) &
  bash $D/chain1013e.sh $COMMIT 243 $part || say "part $part: chain rc=$?"
  wait
  [ -e $R/e2e/$part/complete ] || { say "part $part incomplete: stopped"; exit 3; }
  say "part $part complete"
done
say "all parts complete"
