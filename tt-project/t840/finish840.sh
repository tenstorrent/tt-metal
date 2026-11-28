#!/bin/bash
# finish840.sh [<run>]: fetch the exabox run of task #840, reduce its profile arms and print the bucket tables.
# Safe to rerun: a reduced.json newer than its CSVs is kept. Run from anywhere on the project host.
ROOT=/home/smarton/fasth3/tt-metal; T=$ROOT/tt-project/t840; RUN=${1:-t840-prof-1127T171601}
D=/home/smarton/fasth3/data/exabox/$RUN
cd $ROOT || exit 2
timeout 300 tt-project/exabox/submit.sh fetch $RUN > /dev/null 2>&1 || echo "[finish840] fetch failed: using what is on disk"
echo "== markers: $(cd $D && ls done.* fail.* try.* 2>/dev/null | tr '\n' ' ')"
grep -h 'session arm=.*rc=\|unit \|job .* ends\|job .* host' $D/exa840.log | cut -c1-200
for o in out_rt out_cut out_base; do
  [ -s $D/$o/results.jsonl ] || { echo "== $o: no rows"; continue; }
  echo "== $o (unprofiled: case, traced op_ms, eager op_ms, density)"
  python3 -c "
import json, sys
for l in open(sys.argv[1]):
    r = json.loads(l); print('  %-28s %7.3f %7.3f %s' % (r['case'], r['op_ms'], r.get('eager_op_ms', float('nan')), r.get('density', '')))" $D/$o/results.jsonl
done
for o in out_rtprof out_mprofg; do
  [ -s $D/$o/results.jsonl ] || { echo "== $o: no rows"; continue; }
  new=$(find $D/$o -name 'profile_log_device.*.csv.gz' -newer $D/$o/reduced.json 2>/dev/null | head -1)
  if [ ! -s $D/$o/reduced.json ] || [ -n "$new" ]; then
    tt-project/harness/bin/fasth3-cpu python3 $T/reduce840.py $D/$o > $D/$o/reduce.log 2>&1 || { echo "== $o: reduce failed"; tail -5 $D/$o/reduce.log; continue; }
  fi
  u=$D/out_rt/results.jsonl; [ $o = out_mprofg ] && u=$D/out_base/results.jsonl
  echo "== $o against $u"
  python3 $T/table840.py $D/$o --unprof $u --json $D/$o/table.json --chips sol:s5l24 > $D/$o/table.txt 2>&1
  echo "   table: $D/$o/table.txt ($(grep -c . $D/$o/table.txt) lines)"
done
