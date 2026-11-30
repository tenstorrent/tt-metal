#!/bin/bash
# t1046, after the device chain (model-free; from t983's after983.sh): for the 6 s start-frame out folder (base
# MiniMax H3, 50 steps, arms `off` = MINIMAX_H3_STEP_CACHE=0 and `on` = 0.06276): first-pass numbers and sheets
# (t927/post927.sh), LPIPS, background rows (t990/bgstab.py), per-clip sharpness and audio (t1013/measure1013.py),
# VBench's three gate dimensions through fasth3-score, the camera gate (t932/gate932.py) -> <out>/gate.txt, the
# background table (t932/cam932.py) -> cam.txt, the cell's table (table1046.py) -> table.txt and pick.json, and the
# playable pairs (pairs1046.sh). Every CPU step runs under nice -n 15 (coordinator rule 04:25 PST 11-30).
# A rerun resumes: scored clips and built pairs are skipped.
#   bash after1046.sh <plan name>        (go1046.sh runs it after the chain)
set -o pipefail
N=${1:?plan name}
D=$(cd "$(dirname "$0")" && pwd); P=/home/smarton/fasth3/tt-metal/tt-project; H=$P/harness/bin; T=$P/t927
R=/home/smarton/fasth3/data/t927; S=/home/smarton/fasth3/private/t927-stepcache/6s-keyframe; O=$R/out_${N}_f158
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
DIMS=subject_consistency,background_consistency,imaging_quality
C="nice -n 15 $H/fasth3-cpu"
[ -e $O/complete ] || { echo "[t1046] $O is not complete: no post-processing"; exit 1; }
mkdir -p $S/bgstab
$C bash $T/post927.sh $O $S 158 "Base MiniMax H3, 50 steps, 1344x768 start-frame (image) jobs, 158 frames" > $O/post.log 2>&1
echo "Base MiniMax H3, 50 steps, 1344x768, 6 s (158 frames), start-frame (image) jobs on two camera-motion prompts (cam1 = a pan, even seeds; cam2 = a tracking shot, odd seeds), task 1046. Each seed's start frame is frame 0 of its cache-off 6 s text clip (/home/smarton/fasth3/data/t927/cases-kf6/). Columns left to right: off (no step cache, MINIMAX_H3_STEP_CACHE=0), on (the step cache at 0.06276). over_*: every 26th frame from 0 at 384x216; det_*: frames 19, 79, 138, window 384x384 at (480,192), full size; sbs_*: the clips side by side, the uncached clip's audio; pair_s*.mp4: the playable pairs (README-pairs.txt); bgstab/: background pictures." > $S/README.txt
(cd $R && TORCH_HOME=$R/torch $C $PY -I $T/lpips927.py $O 158 > $O/lpips.txt 2>> $O/post.log)
rm -f $O/bg.jsonl; : > $O/bg.pairs
for f in $O/*_off.mp4; do b=$(basename $f _off.mp4); [ -r $O/${b}_on.mp4 ] && echo "$b $f $O/${b}_on.mp4" >> $O/bg.pairs; done
$C $PY $P/t990/bgstab.py $O $O --pairs $O/bg.pairs --out $O/bg.jsonl --viz $S/bgstab > $O/bg.log 2>&1
(cd /home/smarton/fasth3/tt-metal && $C python_env/bin/python -I $P/t1013/measure1013.py $O) > $O/measure.log 2>&1
: > $R/vb-$N.list
for f in $O/*_off.mp4 $O/*_on.mp4; do b=$(basename $f .mp4); echo "$f $b $DIMS $O/vb/$b.log" >> $R/vb-$N.list; done
# exabox only while /data there has room for files (no job under 200,000 free inodes); else blx04's 4 places
route=--local
free=$($H/fasth3-exabox-conn ssh 'df -i --output=iavail /data | tail -1' 2> /dev/null | tr -d ' ')
[[ $free =~ ^[0-9]+$ ]] && [ "$free" -ge 200000 ] && route=
echo "[t1046] scoring $(wc -l < $R/vb-$N.list) clips, route ${route:-by fasth3-score}, exabox /data free inodes: ${free:-unread}" > $R/vb-$N.log
nice -n 15 $H/fasth3-score $route --list $R/vb-$N.list >> $R/vb-$N.log 2>&1
echo "[t1046] score rc=$?" >> $R/vb-$N.log
python3 -I $P/t932/cam932.py $O > $O/cam.txt 2>&1
python3 -I $P/t932/gate932.py $O/vb off on > $O/gate.txt 2>&1; echo "gate rc=$?" >> $O/gate.txt
python3 -I $D/table1046.py $O > $O/table.txt 2>&1; echo "[t1046] table rc=$?"
cp $O/table.txt $O/gate.txt $O/cam.txt $O/pick.json $S/ 2> /dev/null
bash $D/pairs1046.sh $O $S > $O/pairs.log 2>&1; echo "[t1046] pairs rc=$?"
ttp progress report result --key t1046-post-$N "post-processing of $N: table $O/table.txt, sheets and pairs under $S" || true
