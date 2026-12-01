#!/bin/bash
# t1082: the scoring. `hook1082.sh all-done <commit>` is what chain1082.sh calls after its last job; `hook1082.sh early`
# scores the clips that are on disk before that (the 10 s clips while the 4 s job waits in the queue); by hand either
# call resumes: every stage skips what is on disk. One run at a time (a lock: a second call waits for the first).
# Stage export comes first (message 2086): every clip's x264 veryfast crf 17 export from its crc-checked lossless copy;
# all measures, pairs and VBench read that export. The stages run through harness/bin/fasth3-cpu (one process, 4 threads,
# CPUs 16-23) in slices of about 2 minutes; VBench runs beside them one clip at a time through harness/bin/fasth3-score
# --local (the 4 scoring places, CPUs 24-31; no exabox for this task). Nothing of this starts a slice or a clip while
# this task's own device job is the broker's running job (its decode times are not taken beside our own scoring).
# No device, no kill. all-done ends with the table judged on what is measured: the look (by AI on stills,
# t1082/look.json), the all-dense 4-forward clips (t1082/dense4.json) and the verdict notes are the task's own last steps.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1082; P=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; O=/home/smarton/fasth3/private/streaming/stack
export T1082_SLICE_S=${T1082_SLICE_S:-120}
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
ours_running() { tt-device-mcp status 2>/dev/null | awk '/^RUNNING/ { r = 1; next } /^QUEUED/ { r = 0 } (r || / running /) && /t1082\/run1082/ { f = 1 } END { exit !f }'; }
gate() { local n=0; while ours_running && [ $n -lt 40 ]; do n=$((n + 1)); sleep 30; done; }
stages() {  # slices until nothing is left (exit 3 = more left); three failures in a row end it
  local bad=0 rc n=0
  while :; do
    gate
    rc=0; $P/harness/bin/fasth3-cpu $PY -I $D/score1082.py work $1 || rc=$?
    n=$((n + 1)); ttp progress report result --key t1082-score-$n "scoring slice $n of $1 ended $(now) (rc $rc; 3 = more left)" > /dev/null 2>&1 || true
    [ $rc = 0 ] && return 0
    if [ $rc = 3 ]; then bad=0; else bad=$((bad + 1)); echo "work $1 rc=$rc ($bad) $(now)"; [ $bad -lt 3 ] || return 1; fi
    sleep 5
  done
}
vb() {  # the list's clips one at a time, each its own one-line list; a clip whose log holds its VB line is skipped
  local clip tag dims log
  $PY -I $D/score1082.py lists || return 1
  mkdir -p $R/vb
  while read -r clip tag dims log; do
    [ -n "$log" ] || continue
    grep -q '^VB ' "$log" 2>/dev/null && continue
    gate
    echo "$clip $tag $dims $log" > $R/vb/one-$tag.list
    flock $R/vbench.lock $P/harness/bin/fasth3-score --local --list $R/vb/one-$tag.list >> $R/vbench.out 2>&1 < /dev/null || echo "vbench $tag rc=$? $(now)"
  done < $R/vbench.list
  echo "vbench list ended $(now): $(grep -l '^VB ' $R/vb/*.log 2>/dev/null | wc -l) of $(wc -l < $R/vbench.list) clips scored"
}
run() {  # $1 = the stages after export
  local s=0 v
  stages export || { echo "export failed $(now)"; return 1; }
  vb & v=$!
  stages $1 || s=$?
  echo "stages $1 rc=$s $(now)"
  for o in o359 o361; do ttp obligation progress $o "t1082: crf 17 exports, measures, stills and pairs of the clips on disk ended $(now) (rc $s): $(ls $O/clips/*.mp4 2>/dev/null | wc -l) exports, $(wc -l < $O/measures.jsonl) measure rows, $(ls $O/pairs/*.mp4 2>/dev/null | wc -l) pairs; VBench still runs" || true; done
  wait $v
  return $s
}
mkdir -p $R; exec 9> $R/hook.lock; flock 9
case $1 in
  early)
    run measure,frames,bg10,pairs,pages; echo "early scoring ended rc=$? $(now)" ;;
  all-done)
    run measure,frames,bg4,bg10,pairs,pages; echo "scoring ended rc=$? $(now)"
    $PY -I $D/score1082.py judge > $R/judge.out 2>&1; echo "judge rc=$? $(now)"
    $PY -I $D/score1082.py brief
    for o in o359 o361; do ttp obligation progress $o "t1082: scoring ended $(now): $(grep -l '^VB ' $R/vb/*.log 2>/dev/null | wc -l) VBench logs, table judged on the measures in $R/judge.out; the look on the stills and the verdict notes are left" || true; done ;;
  *) echo "usage: hook1082.sh early | all-done <commit>"; exit 2 ;;
esac
