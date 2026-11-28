#!/bin/bash
# t808: the steps after chain a, in order, so no model run is spent on starting each one:
#   quality rows of the trilinear arms (no VBench) -> chain b on the blx04 broker (arms 2u,5u, from the learned
#   upscales saved in $R/lat; RESULT.md names the commit with the code that made them) -> quality rows of all four
#   arms and the rows file -> VBench, one clip at a time (the scoring cap), and the rows file again.
# Launch: ttp detach pipe808 --cores 4 --idle-ok "VBench, with waits on the blx04 broker between"
#         -- bash /home/smarton/fasth3/tt-metal/tt-project/t808/pipe808.sh
# Writes pipe808.done (exit code), pipe808.steps (one line per step) and pipe808.quality (the arms that have quality
# rows: only the trilinear ones when chain b failed) in the task folder. A rerun skips the device cells and post results that exist.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t808; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
M=$D/pipe808.done; S=$D/pipe808.steps; rm -f $M $D/pipe808.quality
FRAMES=${FRAMES:-158}; FW=${FW:-8}; ROWS=$D/rows-f${FRAMES}_fw$FW.txt
step() { echo "$(TZ=America/Los_Angeles date '+%m-%d %H:%M PST') $*" | tee -a $S; ttp progress report result --key "t808-pipe-$(date +%s)" "$*" > /dev/null 2>&1 || true; }
end() { step "pipe808 exit $1: $2"; echo $1 > $M; [ $1 = 0 ] || ttp progress report failure --key t808-pipe "pipe808 exit $1: $2" || true; exit $1; }
post() { FRAMES=$FRAMES FW=$FW ARMS="$1" VB=$2 bash $D/post808.sh; }
while [ ! -s $D/a.done ]; do sleep 30; done
[ "$(cat $D/a.done)" = 0 ] || end 1 "chain a ended $(cat $D/a.done)"
step "chain a done: $(wc -l < $R/out/f${FRAMES}_fw$FW/results.jsonl) gens, $(ls $R/lat/lowres_*.npy | wc -l) low-res latents"
post "2t 5t" 0 > $D/post808-tri.log 2>&1; step "quality rows of the trilinear arms rc=$?"
bash $D/chain808.sh b $FRAMES $FW 2u,5u 5 5 > $D/chainb.out 2>&1
step "chain b ended $(cat $D/b.done 2>/dev/null): $(tail -1 $D/b.results 2>/dev/null)"
ARMS="2t 5t"; [ "$(cat $D/b.done 2>/dev/null)" = 0 ] && ARMS="2t 5t 2u 5u"
post "$ARMS" 0 > $D/post808-quality.log 2>&1; rc=$?
$PY $D/post808.py rows $FRAMES $FW > $ROWS 2>&1 || rc=$((rc ? rc : 5))
step "quality rows ($ARMS) rc=$rc"; echo "$ARMS rc=$rc" > $D/pipe808.quality
[ "$(cat $D/b.done 2>/dev/null)" = 0 ] || end 4 "chain b not done; quality rows of the trilinear arms only (rc=$rc)"
post "$ARMS" 1 > $D/post808.log 2>&1; rc=$?
step "VBench ($ARMS) rc=$rc"
$PY $D/post808.py rows $FRAMES $FW > $ROWS 2>&1 || rc=$((rc ? rc : 5))
end $rc "all steps ran"
