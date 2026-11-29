#!/bin/bash
# t1020: the cause job of spec step 8, started by the worker once the look said the cell misses (rule (iii): new
# artifacts in the default arm); post1020.sh starts it only when the numbers alone leave the cell open.
#   1. chain1020.sh <commit> cause: arms F (MINIMAX_H3_LOWRES_STEPS=0 only), L (H3_SOL_COUNT_LOWRES=0 only) and
#      T (MINIMAX_H3_LOWRES_STEPS=2 with MINIMAX_H3_LOWRES_SCALE=2/3) on the same 20 seeds, two 600 s blx04 jobs.
#   2. score1020.sh per arm against the same dense clips (no motion rows: the rule does not use them), with the
#      sheets <sheet>/cause-F, cause-L and cause-T.
#   3. blind1020.py per arm: the A/B sheets for the look, the keys beside the out folder.
# Nothing is judged here. The end marker is <out>/<commit>-cause/cause.rc.
#   ttp detach cause1020 --idle-ok "waits on the blx04 broker and on scoring places" -- \
#     bash <this folder>/cause1020.sh <commit, 12 characters> [<sheet folder>]
set -o pipefail
SHA=${1:?commit}; S=${2:-/home/smarton/fasth3/private/lowres-v1t-10s-20seeds}
D=$(cd "$(dirname "$0")" && pwd); P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1020
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
O=$R/out/$SHA-ab; C=$R/out/$SHA-cause
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M PST') $*"; }
mkdir -p "$C"
bash "$D/chain1020.sh" "$SHA" cause >> "$C/chain.log" 2>&1; echo $? > "$C/chain.rc"
say "cause chain rc=$(cat "$C/chain.rc"): $(tail -1 "$D/chain1020cause.results" 2>/dev/null)"
pids=; bad=0
for a in F L T; do
  date > "$C/first5.$a.sent"   # the first-pairs report is for dense against def only
  T1020_MS=0 bash "$D/score1020.sh" "$C/chain.rc" "$C" $a "$O" "$S/cause-$a" > "$C/score.$a.log" 2>&1 & pids="$pids $a:$!"
done
for ap in $pids; do
  wait ${ap##*:}; r=$?; [ $r = 0 ] || bad=1
  say "cause scoring ${ap%%:*}: rc=$r ($(tail -1 "$C/score.${ap%%:*}.log"))"
done
k=0
for a in F L T; do
  k=$((k + 1)); mkdir -p "$C/blind-$a"
  "$P/harness/bin/fasth3-cpu" $PY -I "$D/blind1020.py" "$O" "$C" $a "$C/blind-$a" "$C/blind-key.$a.json" $((1020 + k)) \
    || { say "blind sheets $a: rc=$?"; bad=1; }
done
echo $bad > "$C/cause.rc"
say "cause job done rc=$bad"
exit $bad
