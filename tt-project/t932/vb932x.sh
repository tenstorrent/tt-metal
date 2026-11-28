#!/bin/bash
# t932: sends the 6 s and then the 10 s clips that still have no VBench row to the exabox scoring route, which takes
# jobs again since 10:57 PST 11-28. The lists vb158r and vb243r fell back to blx04's 4 places before that (2 rows in
# 2.5 h); they keep the row they are on and skip the rows this list holds (fasth3-score locks each row's log).
# A rerun skips scored clips.
#   ttp detach --step none --idle-ok "waits on exabox Slurm jobs or a scoring place" vb932x -- bash tt-project/t932/vb932x.sh
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$D/../.." && pwd)
DIMS=subject_consistency,background_consistency,motion_smoothness,imaging_quality
worst=0
for n in 158 243; do
  O=/home/smarton/fasth3/data/t932/out/f$n
  : > $O/vb4x.list
  for m in t2v fl2v; do
    while read -r f tag _ log; do
      case $tag in ${m}_*) grep -qs '^VB ' "$log" || echo "$f $tag $DIMS $log" >> $O/vb4x.list ;; esac
    done < $O/vb.list
  done
  $ROOT/tt-project/harness/bin/fasth3-score --exabox --list $O/vb4x.list > $O/vb4x.out 2>&1; rc=$?
  python3 -I $D/sum932.py $n > $O/summary.txt 2>&1
  echo "[t932] f$n exabox rescoring rc=$rc: $(grep -ls '^VB ' $O/vb/*.log | wc -l) of 20 scored ($(TZ=America/Los_Angeles date '+%H:%M PST'))"
  date > $O/vb4x.done # this length's list is over, whatever its exit code
  [ $rc -le $worst ] || worst=$rc
done
exit $worst
