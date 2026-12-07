#!/bin/bash
# t1422: judging material for one-switch arms, once their post step is done: thin-line rows (crisp.py v2)
# and crop sheets beside S and O. usage: mat_bis.sh TAG ARM [ARM...]   e.g. mat_bis.sh bis1 bv bs
# writes R/ladder/crisp-TAG.jsonl, R/ladder/crisp-all.txt, R/crops/*-TAG-s*.jpg and, at the end, R/log/mat-TAG.done.
# Every CPU step goes through fasth3-cpu (one process at a time for the task).
set -u
ROOT=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/private/fast-vs-full; T=$ROOT/tt-project/t1422
TAG=$1; shift
out=$R/log/mat-$TAG.out
labels=()
for a in "$@"; do for s in 44 42 43; do labels+=("$a-ex4fl-10-f4-eu-s$s"); done; done
rm -f "$R/ladder/crisp-$TAG.jsonl"
bash "$T/crisp1422.sh" "$R/ladder/crisp-$TAG.jsonl" "${labels[@]}" > "$out" 2>&1; echo "crisp rc=$?" >> "$out"
"$ROOT/tt-project/harness/bin/fasth3-cpu" "$ROOT/python_env/bin/python" -I "$T/crispsum1422.py" \
  "$R/ladder/crisp.jsonl" "$R"/ladder/crisp-bis*.jsonl > "$R/ladder/crisp-all.txt" 2>> "$out"; echo "crispsum rc=$?" >> "$out"
bash "$T/tmp/look_bis.sh" "$TAG" "$@" > "$R/log/look-$TAG.out" 2>&1; echo "look rc=$?" >> "$out"
TZ=America/Los_Angeles date '+%F %T PST' > "$R/log/mat-$TAG.done"
