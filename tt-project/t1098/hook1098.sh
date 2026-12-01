#!/bin/bash
# t1098 hook, run by chain1098.sh once its jobs ended: `hook1098.sh all-done <commit>`. The scoring, CPU only, on blx04:
#   1. score1098.py work export,lists          through fasth3-cpu: every clip's export, the VBench list
#   2. fasth3-score --list <vbench.list>       beside step 3 (its own 4 places, or the exabox CPUs by itself)
#   3. score1098.py work measure,frames,bg,pairs   through fasth3-cpu (one process, at most 4 threads)
#   4. score1098.py judge                      TABLE.txt, verdict.json, index.html; first without VBench if it still
#      runs (hook1098.judged1), again once it ended. Parts 8 and 9 (the look) stay open until look.json is written.
# One line a step in hook1098.steps (PST). A failed step does not stop the later ones: the table names what is not taken.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1098
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; DEST=/home/smarton/fasth3/private/streaming/dense-lowres
[ "$1" = all-done ] || exit 0
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
step() { local n=$1 rc=0; shift; "$@" || rc=$?; echo "$n rc=$rc $(now)" >> $D/hook1098.steps; }
export T1098_SLICE_S=0
[ -s $R/out/${2:0:12}-all/results.jsonl ] || { echo "no decode records: nothing to score $(now)" >> $D/hook1098.steps; exit 0; }
step export $P/harness/bin/fasth3-cpu $PY -I $D/score1098.py work export,lists
V=
if [ -s $R/vbench.list ]; then
  ( rc=0; $P/harness/bin/fasth3-score --list $R/vbench.list > $D/hook1098.vbench.log 2>&1 || rc=$?; echo "vbench rc=$rc $(now)" >> $D/hook1098.steps ) &
  V=$!
fi
step measure $P/harness/bin/fasth3-cpu $PY -I $D/score1098.py work measure,frames,bg,pairs
step judge1 $P/harness/bin/fasth3-cpu $PY -I $D/score1098.py judge
touch $D/hook1098.judged1
B=$($PY -I $D/score1098.py brief 2>> $D/hook1098.steps) || B="(no lines: see $D/hook1098.steps)"
ttp note "task #1098 (all dense with a low-res first forward and VAE tile overlap 32), INTERIM shimmer rows at $(now), by RULE.txt (written before any clip); export: x264 veryfast crf 17, no sharpen, every row dense x4, prompt reuse off; the look (parts 8, 9) and VBench are not in yet, so no call is final: $B. Table: $DEST/TABLE.txt" || true
ttp obligation progress o364 "task #1098: shimmer, band, background and sound rows measured at $(now): $DEST/TABLE.txt (interim: the look and VBench not in yet); $(echo "$B" | tr '|' '\n' | grep LEAD | tr '\n' ';' | cut -c1-900)" || true
if [ -n "$V" ]; then wait $V; step judge2 $P/harness/bin/fasth3-cpu $PY -I $D/score1098.py judge; fi
echo "hook done $(now)" >> $D/hook1098.steps
