#!/bin/bash
# fin1876.sh: after `final50` (the 50-block table) and the large push of device rows (hop-ptext) both ended: if the
# table lacks blocks (the push came after the compare), make it again; then RESULT.md from it (finish1876.sh).
R=/home/smarton/fasth3/tt-metal/tt-project/state/runs/7342
H=/home/smarton/fasth3/tt-metal/tt-project/t1876
D=/home/smarton/fasth3/data/lightx2v-block-read
end=$(( $(date +%s) + 14400 ))
until [ -e $R/final50.rc ] && [ -e $R/hop-ptext.rc ]; do
  [ "$(date +%s)" -ge $end ] && { echo "fin1876: final50 or hop-ptext not done after 4 h"; break; }
  sleep 30
done
echo "fin1876: final50 rc $(cat $R/final50.rc 2>/dev/null), hop-ptext rc $(cat $R/hop-ptext.rc 2>/dev/null)"
n=$(python3 -I -c "import json;print(json.load(open('$D/tables/T-blocks-all.rule.json'))['blocks_with_all_three_arms'])" 2>/dev/null || echo 0)
echo "fin1876: T-blocks-all has $n blocks with all three arms"
if [ "$n" -lt 50 ] && [ -e $R/final50.rc ]; then
  FINAL_WAIT_S=600 bash $H/final1876.sh T-blocks-all detach/blk-fp32.rc 2>&1 | grep -v "mux_client\|ControlSocket" | tail -2 | cut -c1-300
fi
bash $H/finish1876.sh
echo "fin1876 done rc $? at $(TZ=America/Los_Angeles date '+%H:%M PST')"
