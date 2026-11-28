#!/bin/bash
# finish912.sh <run>: fetch and reduce t912's exabox run (finish891.sh: markers, balance marks, bucket tables), then
# the K/Q wait split of each profiled arm into <arm>/kq.txt. Safe to rerun. Run it detached: it takes minutes.
ROOT=/home/smarton/fasth3/tt-metal; RUN=${1:?run name}; D=/home/smarton/fasth3/data/exabox/$RUN
cd $ROOT || exit 2
tt-project/t891/finish891.sh $RUN || exit $?
for o in out_rtprofb out_rtprofb2 out_mprofb; do
  [ -s $D/$o/results.jsonl ] || continue
  tt-project/harness/bin/fasth3-cpu python3 tt-project/t912/kq912.py $D/$o > $D/$o/kq.txt 2>&1 \
    || { echo "== $o: kq912 failed"; tail -5 $D/$o/kq.txt; continue; }
  echo "== $o: K/Q wait split $D/$o/kq.txt ($(grep -c . $D/$o/kq.txt) lines)"
done
