#!/bin/bash
# t767 blx04 broker job: one same-job A/B. Runs run767.sh timing sessions base, <arm>..., base, <arm>... one after
# the other in this job, so every arm is compared with a base measured minutes apart on the same box state.
#   ab767.sh <rows:logical_n> <tag> <cases> <base-only cases|-> <arm>...
# Results: $R/out_<snapshot>_<tag>_<job start epoch>_r<1|2>/results.jsonl. The job ends before 600 s; a session that
# does not fit is not started (T767_AB_LEFT= names what is missing; the next job redoes the whole A/B).
D=$(cd "$(dirname "$0")" && pwd)
ROWS=${1:?rows}; TAG=${2:?tag}_$(date +%s); CASES=${3:?cases}; EXTRA=${4:?base-only cases or -}; shift 4
JEND=$(( $(date +%s) + 570 )); rc=0; miss=
for r in 1 2; do
  for s in base "$@"; do
    c=$CASES; [ $s != base ] || [ $r != 1 ] || [ "$EXTRA" = - ] || c=$EXTRA,$CASES
    b=$((JEND - $(date +%s)))
    if [ $b -lt 130 ] || [ -n "$miss" ]; then miss="$miss ${s}_r$r"; continue; fi
    T767_BUDGET=$b bash $D/run767.sh $s $ROWS $c ${TAG}_r$r 2>&1 | tee /tmp/ab767.$$.log; x=${PIPESTATUS[0]}
    [ $x = 0 ] || rc=$x
    [ -z "$(grep -a '^T767_LEFT=' /tmp/ab767.$$.log | tail -1 | cut -d= -f2)" ] || miss="$miss ${s}_r$r"
    rm -f /tmp/ab767.$$.log
  done
done
echo "T767_AB_TAG=$TAG"; echo "T767_AB_LEFT=${miss# }"
[ $rc = 0 ] || { echo "T767_AB_EXIT=$rc"; exit $rc; }
[ -z "$miss" ] || { echo "T767_AB_EXIT=75"; exit 75; }
echo "T767_AB_EXIT=0"
