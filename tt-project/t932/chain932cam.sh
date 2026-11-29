#!/bin/bash
# t932 camera-motion check of a default-on commit (user msg 1532; the 13:50 PST 11-28 update): a pan and a
# tracking prompt, 5 seeds, MINIMAX_H3_STEP_CACHE=0 against the variable unset, on the commit's own code
# (chain932e.sh: 600 s preemptable blx04 broker jobs, one at a time), then the background rows (t990/bgstab.py),
# the sheets (post932.sh) and cam932.py's table in <out folder>/summary.txt.
#   chain932cam.sh <text|image|text10|image10> <commit> [a file to wait for before the first job: the cell before's .end marker]
# text and image are the 6 s cells (158 frames), text10 and image10 the 10 s cells (243 frames).
# text = t2v jobs on the two prompts; image = start-frame jobs (i2v) on the same prompts, the start frames in
# /home/smarton/fasth3/data/t932/cases-cam (frame 0 of t940's dense clips of the same prompt and seed).
# Launch: ttp detach --step none --idle-ok "waits on the blx04 broker" cam932<cell> -- bash <this folder>/chain932cam.sh ...
set -o pipefail
CELL=${1:?text, image, text10 or image10}; COMMIT=${2:?commit}; AFTER=${3:-}
D=$(cd "$(dirname "$0")" && pwd); P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t932
CAM=$R/cases-cam; L=$D/cam932-$CELL.log; E=$D/cam932-$CELL.end; rm -f "$E"
case $CELL in text) M=t2v FR=158 ;; image) M=i2v FR=158 ;; text10) M=t2v FR=243 ;; image10) M=i2v FR=243 ;;
  *) echo "cell $CELL: text, image, text10 or image10"; exit 2 ;; esac
sha=$(git -C $P/worktrees/t932 rev-parse "$COMMIT^{commit}") || exit 2
O=$R/e2e/${sha:0:9}_f$FR; S=/home/smarton/fasth3/private/t932-stepcache-nt/cam-$CELL
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M PST') $*" | tee -a "$L"; }
trap 'echo $? > "$E"' EXIT
if [ -n "$AFTER" ]; then # the cell before goes first: at most 3 h
  for _ in $(seq 360); do [ -e "$AFTER" ] && break; sleep 30; done
  [ -e "$AFTER" ] || { say "$CELL: no $AFTER after 3 h: stopped"; exit 4; }
fi
PL=; for cs in cam1:0 cam2:1 cam1:2 cam2:3 cam1:4; do for a in off default; do PL="$PL${PL:+,}$M:$cs:$a"; done; done
say "$CELL: commit $sha, out $O, plan $PL"
bash $D/chain932e.sh $sha $FR "$PL" $CAM || say "$CELL: chain rc=$?"
[ -e $O/complete ] || { say "$CELL: clips incomplete: $({ ls $O/gen_*.json 2>/dev/null || true; } | wc -l) records"; exit 3; }
C=$P/harness/bin/fasth3-cpu; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
mkdir -p $S/bgstab; rm -f $O/bg.jsonl; : > $O/bg.pairs
for f in $O/*_off.mp4; do b=$(basename $f _off.mp4); echo "$b $f $O/${b}_default.mp4" >> $O/bg.pairs; done
$C $PY $P/t990/bgstab.py $O $O --pairs $O/bg.pairs --out $O/bg.jsonl --viz $S/bgstab > $O/bg.log 2>&1 || say "$CELL: bgstab rc=$?"
python3 -I $D/cam932.py $O > $O/summary.txt 2>&1 || say "$CELL: summary rc=$?"
T932_O=$O T932_P=$S T932_CASES=$CAM $C bash $D/post932.sh $FR > $O/post.log 2>&1 || say "$CELL: post932 rc=$?"
cat > $S/README.txt <<TXT
10Eros-Max Non-Turbo (v1n, mode h3-10eros-max-nt, 50 steps, 1344x768, $FR frames), $CELL jobs on two camera-motion
prompts (cam1 = a pan, cam2 = a tracking shot), code $sha. Columns left to right: off (MINIMAX_H3_STEP_CACHE=0),
default (the variable unset). over_*: 6 frames at 384x216; det_*: 3 frames, window 384x384 at (480,192), full size;
sbs_*: the arms side by side; bgstab/: the background tool's mask and swim pictures (off beside default).
TXT
say "$CELL: post done"
