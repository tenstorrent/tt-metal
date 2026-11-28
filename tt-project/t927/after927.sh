#!/bin/bash
# t927, after the device chain (model-free): waits for the chain to end, then for each out folder that has clips:
# first-pass numbers and the side-by-side sheet (post927.sh), frame-difference motion, LPIPS, VBench through
# fasth3-score, and the tables (sum927.py) -> <out>/summary.txt. A rerun resumes: scored clips are skipped.
#   ttp detach post927 --idle-ok "waits on the chain, then on scoring" -- bash after927.sh <plan name> <chain rc file>
set -o pipefail
N=${1:?plan name}; RC=${2:?rc file of the detached chain}
D=$(cd "$(dirname "$0")" && pwd); H=/home/smarton/fasth3/tt-metal/tt-project/harness/bin
R=/home/smarton/fasth3/data/t927; S=/home/smarton/fasth3/private/t927-stepcache
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
while [ ! -e $D/$N.done ] && [ ! -e "$RC" ]; do sleep 60; done
: > $R/vb-$N.list
for spec in "check 158 6s" "q10 243 10s" "check6b 158 6s-landed" "q10b 243 10s-seeds2-4"; do
  set -- $spec; O=$R/out_$1_f$2
  ls $O/*_off.mp4 > /dev/null 2>&1 || continue
  # a folder whose clips are all older than its last pass keeps its sheets; its scoring list still resumes
  if [ -e $O/lpips.txt ] && [ -s $O/vb.list ] && [ -z "$(find $O -maxdepth 1 -name '*.mp4' -newer $O/lpips.txt)" ]; then cat $O/vb.list >> $R/vb-$N.list; continue; fi
  $H/fasth3-cpu bash $D/post927.sh $O $S/$3 $2 \
    "Base MiniMax H3, 50 steps, $3 1344x768 text-to-video: dense beside the step cache at 0.06276 (task 927)" > $O/post.log 2>&1
  $H/fasth3-cpu bash $D/motion927.sh $O > $O/motion.txt 2>> $O/post.log
  (cd $R && TORCH_HOME=$R/torch $H/fasth3-cpu $PY -I $D/lpips927.py $O $2 > $O/lpips.txt 2>> $O/post.log)
  cat $O/vb.list >> $R/vb-$N.list
done
# exabox only while /data there has room for files (no job under 200,000 free inodes); else blx04's 4 places
route=--local
free=$($H/fasth3-exabox-conn ssh 'df -i --output=iavail /data | tail -1' 2> /dev/null | tr -d ' ')
[[ $free =~ ^[0-9]+$ ]] && [ "$free" -ge 200000 ] && route=
echo "[t927] scoring $(wc -l < $R/vb-$N.list) clips, route ${route:-by fasth3-score}, exabox /data free inodes: ${free:-unread}" > $R/vb-$N.log
[ ! -s $R/vb-$N.list ] || $H/fasth3-score $route --list $R/vb-$N.list >> $R/vb-$N.log 2>&1
echo "[t927] score rc=$?" >> $R/vb-$N.log
for spec in "check 158" "q10 243" "check6b 158" "q10b 243"; do
  set -- $spec; O=$R/out_$1_f$2
  [ -d $O ] && python3 $D/sum927.py $O > $O/summary.txt 2>&1
done
ttp progress report result --key t927-post-$N "post-processing after chain $N: sheets under $S, tables in $R/out_*/summary.txt" || true
