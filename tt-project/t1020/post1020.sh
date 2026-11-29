#!/bin/bash
# t1020: all that follows the device chain of the pair dense / def, as one detached job.
#   1. score1020.sh: the scores, the first-5-pairs report, the tables and the sheet of dense against def.
#   2. Only when all 20 pairs are scored and the numbers alone leave the cell open to a miss (rule (i) by numbers, or
#      the imaging mean delta at or under -0.010, where the look decides): the cause job of spec step 8 (arms F, L
#      and T on the same seeds, user msg 1656; two blx04 jobs through chain1020.sh, the second resumes), then its
#      scores against the same dense clips, with the sheets <sheet>/cause-F, cause-L and cause-T: F says whether Sol
#      on the last forward holds at full resolution, L whether the first 3 forwards low-res hold, T whether the
#      first 2 do. It starts here, not after the look, because the task is urgent and a miss needs these clips for
#      the removal anyway; when the look says the cell holds, the job only names the stage behind the numbers.
# score1020.sh ends 5 or 6 before any scoring when a clip did not run its arm's path (the path proof): this job
# ends with it, and nothing is scored or reported until the worker has rendered the arm again.
# Nothing is judged here.
#   ttp detach post1020 --idle-ok "waits on the blx04 broker and on scoring places" -- \
#     bash <this folder>/post1020.sh <the ab chain's rc file> <commit, 12 characters> [<sheet folder>]
# T1020_DATA, T1020_DONE, T1020_CHAIN and T1020_PAIRS replace the data folder, the ab chain's end marker, the chain
# script and the 20 pairs (tests).
set -o pipefail
RC=${1:?the ab chain rc file}; SHA=${2:?commit}; S=${3:-/home/smarton/fasth3/private/lowres-v1t-10s-20seeds}
D=$(cd "$(dirname "$0")" && pwd); R=${T1020_DATA:-/home/smarton/fasth3/data/t1020}
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
DONE=${T1020_DONE:-$D/chain1020ab.done}; CHAIN=${T1020_CHAIN:-$D/chain1020.sh}
O=$R/out/$SHA-ab; C=$R/out/$SHA-cause
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M PST') $*"; }

bash "$D/score1020.sh" "$RC" "$O" def "$O" "$S"; r1=$?
echo $r1 > "$O/score.def.rc"   # the worker's wake: the tables and the sheet of dense against def are there
say "dense against def: score1020 rc=$r1"
[ $r1 = 0 ] || exit $r1
[ "$(cat "$DONE" 2>/dev/null)" = 0 ] || { say "the ab chain did not end 0 ($DONE): no cause job"; exit 4; }
need=$($PY -I - "$S/numbers.json" "${T1020_PAIRS:-20}" <<'PYE'
import json, sys
r = json.load(open(sys.argv[1]))["rule"]
d = (r.get("imaging_quality") or {}).get("mean_delta")
print("yes" if r.get("pairs_scored") == int(sys.argv[2]) and (r.get("bg_misses") or (d is not None and d <= -0.010)) else "no")
PYE
)
say "cause job by the numbers (20 pairs, background over its line or imaging mean delta at or under -0.010): $need"
[ "$need" = yes ] || exit 0
mkdir -p "$C"
bash "$CHAIN" "$SHA" cause >> "$C/chain.log" 2>&1; echo $? > "$C/chain.rc"
say "cause chain: $(tail -1 "$D/chain1020cause.results" 2>/dev/null)"
pids=; bad=0
for a in F L T; do
  date > "$C/first5.$a.sent"   # the first-pairs report is for dense against def only
  bash "$D/score1020.sh" "$C/chain.rc" "$C" $a "$O" "$S/cause-$a" > "$C/score.$a.log" 2>&1 & pids="$pids $a:$!"
done
for ap in $pids; do
  wait ${ap##*:}; r=$?; [ $r = 0 ] || bad=1
  say "cause scoring ${ap%%:*}: rc=$r ($(tail -1 "$C/score.${ap%%:*}.log"))"
done
[ $bad = 0 ]
