#!/bin/bash
# post1018.sh <commit> [label]: the model-free steps after the job, run by chain1018.sh at its end (#750): the timing
# tables of the job's results.jsonl (sum1018.py, fasth3_ab.py table, the reconcile of the two arms on the forwards) and
# the first-pass compare of its clips with job 276's (cmp1018.py, one process through fasth3-cpu). Nothing is judged
# here: the worker reads sum.txt, table.txt, reconcile.txt, cmp.txt and the strips under /home/smarton/fasth3/data/t1018.
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; T=$R/tt-project/t1018; D=/home/smarton/fasth3/data/t1018
REF=/home/smarton/fasth3/data/t1006/out/0d828f26e65b-land
W=$(ls -d $D/tree-"${1:?commit}"* 2>/dev/null | head -1); [ -n "$W" ] || W=$(ls -d $D/tree-"${1:0:12}"* 2>/dev/null | head -1)
S=${W##*/tree-}; O=$D/out/$S-${2:-land}; rc=0
[ -s "$O/results.jsonl" ] || { echo "post1018: no results.jsonl under $O"; exit 3; }
( cd "$T" && python3 sum1018.py "$O/results.jsonl" > "$D/sum.txt" && python3 fasth3_ab.py table "$O/results.jsonl" > "$D/table.txt" \
  && { python3 fasth3_ab.py table "$O/results.jsonl" --reconcile def sol forwards | "$R/tt-project/harness/bin/fasth3-reconcile" > "$D/reconcile.txt" 2>&1; echo "reconcile rc=$?" >> "$D/reconcile.txt"; } ) || { rc=1; echo "failed: timing tables"; }
"$R/tt-project/harness/bin/fasth3-cpu" "$R/python_env/bin/python" -I "$T/cmp1018.py" "$O" "$REF" "$D/cmp" > "$D/cmp.txt" 2> "$D/cmp.err" || { rc=1; echo "failed: compare ($(tail -1 "$D/cmp.err"))"; }
echo "post1018 finished rc=$rc $(TZ=America/Los_Angeles date '+%H:%M PST')"
exit $rc
