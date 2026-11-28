#!/bin/bash
# t932: rescores the 6 s clips whose VBench rows died at 07:10 PST 11-28 (the VBench environment was deleted under
# them), text jobs first, on the four dimensions task 774 judged, then rewrites the summary. A rerun skips scored clips.
#   ttp detach vb243r --idle-ok "waits on a scoring place" -- bash tt-project/t932/vb243r.sh
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$D/../.." && pwd); O=/home/smarton/fasth3/data/t932/out/f243
DIMS=subject_consistency,background_consistency,motion_smoothness,imaging_quality
: > $O/vb4.list
for m in t2v fl2v; do
  while read -r f tag _ log; do
    case $tag in ${m}_*) grep -qs '^VB ' "$log" || echo "$f $tag $DIMS $log" >> $O/vb4.list ;; esac
  done < $O/vb.list
done
$ROOT/tt-project/harness/bin/fasth3-score --list $O/vb4.list > $O/vb4.out 2>&1; rc=$?
python3 -I $D/sum932.py 243 > $O/summary.txt 2>&1
echo "[t932] f243 rescoring rc=$rc: $(grep -ls '^VB ' $O/vb/*.log | wc -l) of 20 scored ($(TZ=America/Los_Angeles date '+%H:%M PST'))"
exit $rc
