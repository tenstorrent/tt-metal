#!/bin/bash
# t774: the batched A/B (plan c3), then first-pass numbers, sheets, VBench, the summary table and LPIPS (if the
# scoring environment has it). Launched detached; a relaunch adopts the chain's jobs and skips scored clips.
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t774; H=/home/smarton/fasth3/tt-metal/tt-project/harness/bin
bash $D/chain774.sh $D/c3.plan
echo "[t774] chain c3 ended $(cat $D/c3.done 2>/dev/null)"
O=$R/out_ab_f158
$H/fasth3-cpu bash $D/post774.sh $O /home/smarton/fasth3/private/t774-stepcache
[ ! -s $O/vb.list ] || $H/fasth3-score --list $O/vb.list
python3 $D/sum774.py $O $R/out_ab_f243 > $R/summary_c3.txt 2>&1
$H/fasth3-score --py $D/lpips774.py $O > $O/lpips.txt 2>&1 || true
echo "[t774] drive c3 done"
