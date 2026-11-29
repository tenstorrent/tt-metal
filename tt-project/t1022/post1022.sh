#!/bin/bash
# t1022: all that follows the device chain (one blx04 job at <commit>: arm A = the head's default with no switch set
# on 8 seeds, arm S = the same with H3_SOL_COUNT_LOWRES=1 on 20 seeds), as one detached job. It waits for the chain's
# rc file, so nothing here loads the host while the job times its decodes (#866). Nothing is judged here.
#   1. arm A: the path proof (report1022.py --proof), how close its clips are to job 409's clips of the same seeds
#      (close1022.py), the timing table (fasth3_ab.py table) -> <out>/A.txt, then the marker <out>/A.ready: the
#      worker's wake, the first-2 table entry lands on it and never waits for arm S's scores.
#   2. arm S: blind sheets of its 20 pairs against job 349's dense clips (centre crops and whole frames, each with its
#      mirror; keys in <data>/blindkeys, apart from the sheets), then score1022.sh (VBench quick rows through
#      fasth3-score, sharpness, audio level, background rows, the tables and the sheet <sheet>/sol) -> <out>/score.S.rc
#   ttp detach post1022 --idle-ok "waits on the blx04 broker and on exabox Slurm jobs" -- \
#     bash <this folder>/post1022.sh <the chain's rc file> <commit, 12 characters> [<sheet folder>]
set -o pipefail
RC=${1:?the chain rc file}; SHA=${2:?commit}; S=${3:-/home/smarton/fasth3/private/lowres-first2-v1t-10s}
D=$(cd "$(dirname "$0")" && pwd); P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1022
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$P/harness/bin/fasth3-cpu
O=$R/out/$SHA-first2; K=$R/blindkeys
BO=/home/smarton/fasth3/data/t1020/out/1bdbeebd963c-ab      # job 349: dense, full resolution, 20 seeds
TO=/home/smarton/fasth3/data/t1020/out/1bdbeebd963c-cause   # jobs 395 and 409: arm T, 20 seeds
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M PST') $*"; }

until [ -e "$RC" ]; do sleep 30; done
say "the device chain ended rc=$(cat "$RC"): $(tail -2 "$D/chain1022first2.results" 2>/dev/null | tr '\n' ' ')"
[ -s "$O/results.jsonl" ] || { say "no clip on record in $O"; exit 3; }
{
  echo "== chain: $(cat "$D/chain1022first2.results" 2>/dev/null | tr '\n' ';')"
  echo "== path proof, arm A (D = job 349's dense clips)"
  $PY -I "$D/report1022.py" "$O" --arms dense,A --base-out "$BO" --proof; echo "proof rc=$?"
  echo "== path proof, arm S"
  $PY -I "$D/report1022.py" "$O" --arms dense,S --base-out "$BO" --proof | tail -1; echo "proof rc=${PIPESTATUS[0]}"
  echo "== arm A against job 409's clips of the same seeds"
  timeout 280 "$CPU" $PY -I "$D/close1022.py" "$O" "$TO"; echo "close rc=$?"
  echo "== timing (fasth3_ab.py table)"
  $PY "$D/fasth3_ab.py" table "$O/results.jsonl"; echo "table rc=$?"
} > "$O/A.txt" 2>&1
date > "$O/A.ready"
say "arm A: $(grep -E 'rc=|^A against' "$O/A.txt" | tr '\n' ' ' | cut -c1-400)"

mkdir -p "$K" "$S/blind/passS" "$S/blind/passSm" "$S/blind/passSf" "$S/blind/passSfm" "$S/sol"
if [ "$(ls "$O"/S_s*.mp4 2>/dev/null | wc -l)" = 20 ]; then
  timeout 250 "$CPU" $PY -I "$P/t1020/blind1020.py" "$BO" "$O" S "$S/blind/passS" "$K/key-passS.json" 6066
  timeout 250 "$CPU" $PY -I "$D/blind1022.py" "$BO" "$O" S "$S/blind/passSm" "$K/key-passSm.json" "$K/key-passS.json" 7077
  timeout 250 "$CPU" $PY -I "$D/full1022.py" "$BO" "$O" S "$S/blind/passSf" "$K/key-passSf.json" 8088 0.78
  timeout 250 "$CPU" $PY -I "$D/full1022.py" "$BO" "$O" S "$S/blind/passSfm" "$K/key-passSfm.json" 9099 0.78 "$K/key-passSf.json"
  say "blind sheets: $(ls "$S"/blind/passS*/pair*.png 2>/dev/null | wc -l) of 80"
else
  say "arm S has $(ls "$O"/S_s*.mp4 2>/dev/null | wc -l) of 20 clips: no blind sheets"
fi
date > "$O/first5.S.sent"   # no first-pairs report for this arm
T1022_MS=0 bash "$D/score1022.sh" "$RC" "$O" S "$BO" "$S/sol" > "$O/score.S.log" 2>&1; r=$?
echo $r > "$O/score.S.rc"
say "arm S against dense: score1022 rc=$r ($(tail -1 "$O/score.S.log"))"
exit $r
