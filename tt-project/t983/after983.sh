#!/bin/bash
# t983, after the device chain (model-free; from t927's after927.sh and t932's chain932cam.sh): waits for the
# chain to end, then for each camera-motion out folder (base MiniMax H3, 50 steps, cache off against the default):
# first-pass numbers and sheets (t927/post927.sh), frame-difference motion, LPIPS, background rows (t990/bgstab.py),
# VBench's three gate dimensions through fasth3-score, the camera-motion gate (t932/gate932.py) -> <out>/gate.txt,
# and the tables (t932/cam932.py -> cam.txt, t927/sum927.py -> summary.txt). Then background rows of task 927's
# standard-prompt clips (10 s seeds 0-4, 6 s seeds 0-1) -> data/t927/bg-std-<length>.jsonl.
# A rerun resumes: scored clips are skipped.
#   ttp detach post983 --idle-ok "waits on the chain, then on scoring" -- bash after983.sh <plan name> <chain rc file>
set -o pipefail
N=${1:?plan name}; RC=${2:?rc file of the detached chain}
D=$(cd "$(dirname "$0")" && pwd); P=/home/smarton/fasth3/tt-metal/tt-project; H=$P/harness/bin; T=$P/t927
R=/home/smarton/fasth3/data/t927; S=/home/smarton/fasth3/private/t927-stepcache
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
DIMS=subject_consistency,background_consistency,imaging_quality
while [ ! -e $D/$N.done ] && [ ! -e "$RC" ]; do sleep 60; done
: > $R/vb-$N.list
for spec in "cam10 243 cam-10s" "cam6 158 cam-6s"; do
  set -- $spec; O=$R/out_$1_f$2
  grep -q "^$1 " $D/$N.plan && ls $O/*_off.mp4 > /dev/null 2>&1 || continue  # only the cells of this plan
  $H/fasth3-cpu bash $T/post927.sh $O $S/$3 $2 \
    "Base MiniMax H3, 50 steps, 1344x768 text-to-video, $2 frames, two camera-motion prompts (cam1 = a pan, cam2 = a tracking shot): dense beside the step cache at 0.06276 (task 983)" > $O/post.log 2>&1
  $H/fasth3-cpu bash $T/motion927.sh $O > $O/motion.txt 2>> $O/post.log
  (cd $R && TORCH_HOME=$R/torch $H/fasth3-cpu $PY -I $T/lpips927.py $O $2 > $O/lpips.txt 2>> $O/post.log)
  mkdir -p $S/$3/bgstab; rm -f $O/bg.jsonl; : > $O/bg.pairs
  for f in $O/*_off.mp4; do b=$(basename $f _off.mp4); [ -r $O/${b}_default.mp4 ] && echo "$b $f $O/${b}_default.mp4" >> $O/bg.pairs; done
  $H/fasth3-cpu $PY $P/t990/bgstab.py $O $O --pairs $O/bg.pairs --out $O/bg.jsonl --viz $S/$3/bgstab > $O/bg.log 2>&1
  # the gate reads three dimensions: its own list, not post927.sh's five-dimension one
  for f in $O/*_off.mp4 $O/*_default.mp4; do b=$(basename $f .mp4); echo "$f $b $DIMS $O/vb/$b.log" >> $R/vb-$N.list; done
done
# exabox only while /data there has room for files (no job under 200,000 free inodes); else blx04's 4 places
route=--local
free=$($H/fasth3-exabox-conn ssh 'df -i --output=iavail /data | tail -1' 2> /dev/null | tr -d ' ')
[[ $free =~ ^[0-9]+$ ]] && [ "$free" -ge 200000 ] && route=
echo "[t983] scoring $(wc -l < $R/vb-$N.list) clips, route ${route:-by fasth3-score}, exabox /data free inodes: ${free:-unread}" > $R/vb-$N.log
[ ! -s $R/vb-$N.list ] || $H/fasth3-score $route --list $R/vb-$N.list >> $R/vb-$N.log 2>&1
echo "[t983] score rc=$?" >> $R/vb-$N.log
for spec in "cam10 243" "cam6 158" "warmtop 158"; do
  set -- $spec; O=$R/out_$1_f$2
  [ -d $O ] || continue
  python3 -I $P/t932/cam932.py $O > $O/cam.txt 2>&1
  python3 $T/sum927.py $O > $O/summary.txt 2>&1
  [ $1 = warmtop ] && continue
  python3 -I $P/t932/gate932.py $O/vb off default > $O/gate.txt 2>&1; echo "gate rc=$?" >> $O/gate.txt
done
# the standard prompts of task 927: the background row beside each cell's speed (user msg 1532)
mkdir -p $S/bgstab-std
bgstd() {  # <length> <arm suffix> <out folder>...
  local len=$1 arm=$2 o f b; shift 2; : > $R/bg-std-$len.pairs; rm -f $R/bg-std-$len.jsonl
  for o in "$@"; do for f in $o/*_off.mp4; do b=$(basename $f _off.mp4)
    [ -r $o/${b}_$arm.mp4 ] && echo "${len}_$b $f $o/${b}_$arm.mp4" >> $R/bg-std-$len.pairs; done; done
  $H/fasth3-cpu $PY $P/t990/bgstab.py $R $R --pairs $R/bg-std-$len.pairs --out $R/bg-std-$len.jsonl \
    --viz $S/bgstab-std --cell base-$len-text > $R/bg-std-$len.log 2>&1
}
[ -n "${T983_SKIP_STD:-}" ] || bgstd 10s 0.06276 $R/out_q10_f243 $R/out_q10b_f243
[ -n "${T983_SKIP_STD:-}" ] || bgstd 6s default $R/out_check6b_f158
ttp progress report result --key t983-post-$N "post-processing after chain $N: sheets under $S/cam-*, gate in $R/out_cam*/gate.txt" || true
