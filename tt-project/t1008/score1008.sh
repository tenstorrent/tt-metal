#!/bin/bash
# t1008: scores one 6 s step-cache cell's camera-motion pairs (clips of task 932, cache off beside the default) with
# VBench's three fast dimensions through fasth3-score, then applies task 932's fixed rule (t932/gate932.py, unchanged).
#   ttp detach --step none --idle-ok "waits on exabox Slurm jobs or a scoring place" vb1008-<cell> -- \
#     bash tt-project/t1008/score1008.sh <text|image>
# Rows: <clip folder>/vb/<clip>_<off|default>.log. Rule output: <clip folder>/gate1008.out, its exit code in
# gate1008.rc (0 pass, 3 fail, 4 borderline, 2 rows missing). Exit: the scoring list's code; a rerun skips scored clips.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project
case ${1:?text or image} in
  text) E=/home/smarton/fasth3/data/t932/e2e/d67148c10_f158 ;;
  image) E=/home/smarton/fasth3/data/t932/e2e/4625c3e96_f158 ;;
  *) echo "cell: text or image" >&2; exit 2 ;;
esac
mkdir -p $E/vb
: > $E/vb1008.list
for f in $E/*_off.mp4 $E/*_default.mp4; do
  tag=$(basename $f .mp4)
  echo "$f $tag subject_consistency,background_consistency,imaging_quality $E/vb/$tag.log" >> $E/vb1008.list
done
$P/harness/bin/fasth3-score --list $E/vb1008.list; rc=$?
n=$(grep -ls '^VB ' $E/vb/*.log | wc -l)
if [ $rc != 0 ] || [ $n != 10 ]; then
  $P/harness/bin/ttp progress report failure --key vb1008-$1 "scoring list rc $rc, $n of 10 rows" || true
  [ $rc != 0 ] || rc=6
  exit $rc
fi
python3 -I $P/t932/gate932.py $E/vb off default > $E/gate1008.out 2>&1; g=$?
echo $g > $E/gate1008.rc
cat $E/gate1008.out
$P/harness/bin/ttp progress report result --key vb1008-$1 "$(grep -h '^GATE' $E/gate1008.out | tail -1) | $(grep -h '^MEAN' $E/gate1008.out | tail -1)" || true
exit 0
