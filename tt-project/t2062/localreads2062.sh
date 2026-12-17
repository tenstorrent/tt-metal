#!/bin/bash
# Task 2062: the clip rows (pic2062.py measure) and the still-pixel flicker (flk2062.py) of a job's pairs, read on the
# project host while the routes to yyz2-c31u02 and yyz2-c21u08 are down; then judge2062.py's lines (rows only, no
# verdict of ours). after2062.sh's remote parts without the copy; no sheet (localpairs2062.sh made the pairs).
#   ttp detach t2062-reads --idle-ok "one read at a time, waits while a job of ours is timed" -- \
#     bash tt-project/t2062/localreads2062.sh <job> <arm> [<arm> ...]
# One read at a time through harness/bin/fasth3-cpu (nice 19, cores 16-23), never beside a timed job of ours: it waits
# while the chain's state file ends in a job line. An arm whose rows exist is kept.
set -uo pipefail
ROOT=/home/smarton/fasth3/tt-metal; T=$ROOT/tt-project/t2062; D=/home/smarton/fasth3/data/t2062
PY=$ROOT/python_env/bin/python; CPU=$ROOT/tt-project/harness/bin/fasth3-cpu
STATE=${T2062_STATE:-$D/c3.state}
JOB=$1; shift
W=$D/read/.localreads; mkdir -p $W/kit
cp $T/pic2062.py $T/flk2062.py $W/kit/; rm -rf $W/kit/h3tools; cp -r $T/../t1966/h3tools $W/kit/h3tools
quiet() {  # a job of ours is on the device while the state file's last line is '<step> job <id>'
  while [ -s $STATE ] && [ "$(tail -n 1 $STATE | cut -f2)" = job ]; do sleep 20; done
}
rc=0
for ARM in "$@"; do
  R=$D/read/$ARM; P=$R/pairs-srv-$ARM.tsv
  [ -s $P ] || { echo "localreads2062: no $P"; rc=2; continue; }
  if [ ! -s $R/rows-$ARM.jsonl ]; then
    quiet; t0=$(date +%s)
    FASTH3_CPU_THREADS=1 $CPU $PY -I $W/kit/pic2062.py measure --label $ARM --names srv $ARM --out $W/out-$ARM \
      --bgpy $PY --pairs-file $P > $R/measure.log 2>&1 \
      && cp -f $W/out-$ARM/rows-$ARM.jsonl $W/out-$ARM/table-$ARM.md $R/ \
      || { echo "localreads2062: measure failed for $ARM: $(tail -n 1 $R/measure.log | cut -c1-200)"; rc=2; continue; }
    echo "rows $R/rows-$ARM.jsonl $(( $(date +%s) - t0 )) s load1 $(cut -d' ' -f1 /proc/loadavg)"
  fi
  if [ ! -s $R/flk-$ARM.jsonl ]; then
    quiet; t0=$(date +%s)
    FASTH3_CPU_THREADS=2 $CPU $PY -I $W/kit/flk2062.py $P > $W/flk-$ARM.jsonl 2> $R/flk.log \
      && [ "$(grep -c . $W/flk-$ARM.jsonl)" = "$(grep -c . $P)" ] && cp -f $W/flk-$ARM.jsonl $R/flk-$ARM.jsonl \
      || { echo "localreads2062: flicker failed for $ARM: $(tail -n 1 $R/flk.log | cut -c1-200)"; rc=2; }
    echo "flk $R/flk-$ARM.jsonl $(( $(date +%s) - t0 )) s"
  fi
  python3 $T/judge2062.py $ARM --forwards --vb-left "$D/score/$JOB-srv-s%s.log" --vb-right "$D/score/$JOB-$ARM-s%s.log" \
    > $R/judge-$ARM.txt 2> $R/judge.err || { echo "localreads2062: judge failed for $ARM: $(tail -n 1 $R/judge.err | cut -c1-200)"; rc=2; }
  echo "judge $R/judge-$ARM.txt $(grep -c . $R/judge-$ARM.txt) lines"
done
echo "localreads2062: rc $rc"
exit $rc
