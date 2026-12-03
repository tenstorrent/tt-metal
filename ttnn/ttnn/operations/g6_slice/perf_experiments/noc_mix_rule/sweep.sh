#!/usr/bin/env bash
# usage: sweep.sh <rep> "<rules>" "<cases>" [ENV=VAL ...]  -> runs every (case, rule), rule order reversed on even reps
rep=$1; rules=$2; cases=$3; shift 3
[ $((rep % 2)) -eq 0 ] && rules=$(echo $rules | tr ' ' '\n' | tac | tr '\n' ' ')
pre=${SWEEP_PREFIX:-lead}
for c in $cases; do for r in $rules; do
  ./run.sh ${r}_${pre}_${c}_$rep $c NOC_RULE=$r "$@" | grep -E "rc=|new/stock"
done; done
