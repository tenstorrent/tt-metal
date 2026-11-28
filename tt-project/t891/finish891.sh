#!/bin/bash
# finish891.sh [<run>]: fetch the exabox run of task #891, reduce its profile arms and print where the tables are.
# First step of the wake after the Slurm job ended. Safe to rerun: a balance.json newer than its CSVs is kept.
# It writes no hand-off (so it is no on_pass_cmd): the woken run reads the tables and writes ANSWER.md.
ROOT=/home/smarton/fasth3/tt-metal; T=$ROOT/tt-project/t891; RUN=${1:-t891-balmarks-1128T015503}
D=/home/smarton/fasth3/data/exabox/$RUN
cd $ROOT || exit 2
timeout 300 tt-project/exabox/submit.sh fetch $RUN > /dev/null 2>&1 || echo "[finish891] fetch failed: using what is on disk"
[ -d $D ] || { echo "[finish891] no fetched run at $D"; exit 3; }
echo "== markers: $(cd $D && ls done.* fail.* job-*.rc 2>/dev/null | tr '\n' ' ')"
grep -h 'session arm=.*rc=\|unit \|job .* ends\|job .* host' $D/exa891.log 2>/dev/null | cut -c1-200
for o in out_rt out_base; do
  [ -s $D/$o/results.jsonl ] || { echo "== $o: no rows"; continue; }
  echo "== $o (unprofiled: case, traced op_ms, eager op_ms, density)"
  python3 -c "
import json, sys
for l in open(sys.argv[1]):
    r = json.loads(l); print('  %-28s %7.3f %7.3f %s' % (r['case'], r['op_ms'], r.get('eager_op_ms', float('nan')), r.get('density', '')))" $D/$o/results.jsonl
done
for o in out_rtprofb out_rtprofb2 out_mprofb; do
  [ -d $D/$o ] || continue
  if [ ! -s $D/$o/results.jsonl ]; then
    echo "== $o: no rows; first error line and last 20 lines of its run.log:"
    grep -a -n -m1 'error\|Error\|FAILED\|Traceback\|refus' $D/$o/run.log | cut -c1-300
    tail -20 $D/$o/run.log | cut -c1-300
    continue
  fi
  new=$(find $D/$o -name 'profile_log_device.*.csv.gz' -newer $D/$o/balance.json 2>/dev/null | head -1)
  if [ ! -s $D/$o/balance.json ] || [ -n "$new" ]; then
    tt-project/harness/bin/fasth3-cpu python3 $T/reduce891.py $D/$o --chips sol:s5l24 > $D/$o/balance.txt 2>&1 \
      || { echo "== $o: reduce failed"; tail -5 $D/$o/balance.txt; continue; }
  fi
  u=$D/out_rt/results.jsonl; [ $o = out_mprofb ] && u=$D/out_base/results.jsonl
  a=(); [ ! -s $u ] || a=(--unprof $u)
  python3 $ROOT/tt-project/t840/table840.py $D/$o "${a[@]}" --json $D/$o/table.json --chips sol:s5l24 > $D/$o/table.txt 2>&1
  echo "== $o: balance marks $D/$o/balance.txt ($(grep -c . $D/$o/balance.txt) lines; $(head -1 $D/$o/balance.txt))"
  echo "   buckets $D/$o/table.txt ($(grep -c . $D/$o/table.txt) lines), unprofiled rows: ${a[1]:-none on this node}"
done
exit 0
