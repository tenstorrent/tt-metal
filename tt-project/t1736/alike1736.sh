#!/usr/bin/env bash
# task 1736, project host: item 3 of the 00:22 PST order. Cuts the frames where stock's and the all-6 arm's text clips
# move alike (alike1736.py --cut, through fasth3-cpu) and scores VBench imaging_quality of the cuts (fasth3-score only).
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; T=$P/t1736; D=/home/smarton/fasth3/data/flash-sol/post
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') alike1736: $*"; }
cd /home/smarton/fasth3/tt-metal || exit 2
mkdir -p $D/alike $D/vb
$P/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I $T/alike1736.py --cut > $D/alike/alike.txt 2>&1; say "ALIKE1736_CUT rc=$?"
L=$D/vb/vb-list-alike.txt; : > $L
for f in $D/alike/fl1736-*-mos-s4?-al*.mp4; do
  [ -s "$f" ] || continue; n=$(basename $f .mp4)
  echo "$f $n-iq imaging_quality $D/vb/$n-iq.log" >> $L
done
say "ALIKE1736_LIST rows=$(wc -l < $L)"
$P/harness/bin/fasth3-score --list $L > $D/alike/vb.out 2>&1; say "ALIKE1736_VB rc=$?, logs with a VB line: $(grep -l '^VB ' $D/vb/fl1736-*-al*-iq.log 2> /dev/null | wc -l) of $(wc -l < $L)"
say "ALIKE1736_END rc=0"
