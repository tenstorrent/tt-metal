#!/bin/bash
# t983, the 20-seed extension of the 10 s camera cell. Its 5 pairs hold on the gate's numbers (mean imaging -0.0010),
# but the 6 s cell's 20 pairs show the tracking prompt softer (-0.0103 over 10 seeds) and the 10 s cell has only 2
# tracking seeds: seeds 5-19 are rendered into the same out folder (same tree, arms and prompts, `complete` removed
# so the jobs resume after the 5 pairs done), then after983.sh runs over the 20 pairs (sheets, LPIPS, background
# rows, VBench, gate) and t1013's measure adds the per-clip sharpness and audio records. Safe to relaunch.
#   ttp detach ext983b --idle-ok "waits on the blx04 broker, then on scoring" -- bash ext983b.sh
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t927
O=$R/out_cam10_f243
pairs=$(for s in $(seq 0 19); do printf 't2v:cam%d:%d,' $((s % 2 + 1)) $s; done); pairs=${pairs%,}
[ -e $D/camy.plan ] || {
  rm -f $O/complete
  echo "cam10 9d82648ceb4d cam10 243 $pairs off:default /home/smarton/fasth3/data/t932/cases-cam 73728" > $D/camy.plan.tmp
  mv $D/camy.plan.tmp $D/camy.plan
}
ttp progress report result --key t983-ext10 "20-seed extension of the 10 s camera cell starts" || true
T983_TRIES=24 bash $D/chain983.sh $D/camy.plan; echo "[ext983b] chain rc=$? marker=$(cat $D/camy.done 2> /dev/null)"
T983_SKIP_STD=1 bash $D/after983.sh camy $D/camy.done; echo "[ext983b] post rc=$?"
(cd /home/smarton/fasth3/tt-metal && $P/harness/bin/fasth3-cpu python_env/bin/python -I $P/t1013/measure1013.py $O) | tail -3
echo "[ext983b] measure rc=$?"
