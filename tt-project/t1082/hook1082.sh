#!/bin/bash
# t1082: the scoring after the chain's last job (chain1082.sh calls `hook1082.sh all-done <commit>`; by hand the same
# call resumes it: every stage skips what is on disk). The stages run through harness/bin/fasth3-cpu (one process,
# 4 threads, CPUs 16-23) in slices of about 5 minutes; VBench runs beside them as one list, one clip at a time, through
# harness/bin/fasth3-score --local (the 4 scoring places, CPUs 24-31; no exabox for this task). No device, no kill.
# Ends with the table judged on what is measured: the look (by AI on stills, t1082/look.json) and the verdict
# notes are the task's own last steps, not this script's.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1082; P=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
stages() {  # slices of about 5 minutes until nothing is left (exit 3 = more left); three failures in a row end it
  local bad=0 rc n=0
  while :; do
    rc=0; $P/harness/bin/fasth3-cpu $PY -I $D/score1082.py work $1 || rc=$?
    n=$((n + 1)); ttp progress report result --key t1082-score-$n "scoring slice $n ended $(now) (rc $rc; 3 = more left)" > /dev/null 2>&1 || true
    [ $rc = 0 ] && return 0
    if [ $rc = 3 ]; then bad=0; else bad=$((bad + 1)); echo "work $1 rc=$rc ($bad) $(now)"; [ $bad -lt 3 ] || return 1; fi
    sleep 15
  done
}
vb() {  # one list, one clip at a time; a second caller waits for the first
  $PY -I $D/score1082.py lists || return 1
  flock $R/vbench.lock $P/harness/bin/fasth3-score --local --list $R/vbench.list >> $R/vbench.out 2>&1
  echo "vbench list ended rc=$? $(now): $(ls $R/vb/*.log 2>/dev/null | wc -l) logs"
}
case $1 in
  all-done)
    vb & v=$!
    s=0; stages measure,frames,bg4,bg10,pairs,pages || s=$?
    echo "stages rc=$s $(now)"
    for o in o359 o361; do ttp obligation progress $o "t1082: measures, stills and pairs ended $(now) (rc $s): $(wc -l < /home/smarton/fasth3/private/streaming/stack/measures.jsonl) measure rows, $(ls /home/smarton/fasth3/private/streaming/stack/pairs/*.mp4 2>/dev/null | wc -l) pairs; VBench list still runs" || true; done
    wait $v
    $PY -I $D/score1082.py judge > $R/judge.out 2>&1; echo "judge rc=$? $(now)"
    $PY -I $D/score1082.py brief
    for o in o359 o361; do ttp obligation progress $o "t1082: scoring ended $(now): $(ls $R/vb/*.log 2>/dev/null | wc -l) VBench logs, table judged on the measures in $R/judge.out; the look on the stills and the verdict notes are left" || true; done ;;
  *) echo "usage: hook1082.sh all-done <commit>"; exit 2 ;;
esac
