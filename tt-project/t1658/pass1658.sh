#!/bin/bash
# t1658 steps after a wait: model-free, safe to run twice.
#   pass1658.sh f201    restage f201's pair under FastH3's f201 lock (restage1658.sh reads occupancy and the gate itself)
#   pass1658.sh lanes   read each lane's first ended stop-path log; every line there -> the final hand-off in $TTP_RESULT;
#                       a miss -> the log's last 20 lines and exit 1 (a run then judges; the undo is restage1649.sh <lane> undo)
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; RES=/home/smarton/fasth3/data/t1658/stage-1597/RESULT
case ${1:?f201 or lanes} in
  f201) L=$P/state/runs/6333; grep -q 'LANDALL rc 0' $L/land1658c.log && grep -q 'DRYALL rc 0' $L/dry1658.log || { echo "the four source bodies did not all land, or a dry case missed:"; grep -E 'miss|DRYALL|LAND' $L/dry1658.log $L/land1658c.log | tail -n 20 | cut -c1-200; exit 1; }
    cd $R && $P/harness/bin/ttp lock --timeout 240 f201 -- bash $P/t1658/restage1658.sh f201; rc=$?
    [ $rc != 0 ] || $P/harness/bin/ttp note "t1658: f201's job body and driver restaged with the stop path: $(cut -c1-160 $RES 2> /dev/null)" > /dev/null 2>&1
    exit $rc ;;
  lanes) rows=; ok=1
    [ -s $RES ] || { echo "f201 is not restaged yet (no $RES)"; exit 1; }
    for hf in yyz2-c21u08:/mnt/raid/smarton/fasth3-c21u08 yyz2-d30u08:/mnt/raid/smarton/fasth3-d30u08; do
      a=${hf%%:*}; r=$(bash $P/t1658/wait1658.sh lane $a ${hf#*:}) || { echo "$a: no ended log with the gate line"; exit 1; }
      tag=${r%% *}; out=$(ls /home/smarton/fasth3/data/t*/jobs/$tag.out /home/smarton/fasth3/data/t*/*/jobs/$tag.out 2> /dev/null | head -n 1)
      d=; [ -z "$out" ] || d=$(grep -aE ': (RESULT )?DONE( |$)' $out | tail -n 1 | cut -c1-120)
      rows="$rows $a: job $r, body's line: ${d:-not found (caller log ${out:-not found})}."
      case "$r" in *" gate=1 body=1 passed=1") [ -n "$d" ] || ok=0 ;; *) ok=0 ;; esac
      [ $ok = 1 ] || timeout 25 ssh -o BatchMode=yes -o ConnectTimeout=10 $a "tail -n 20 ${hf#*:}/jobs/$tag/flash.log | cut -c1-220" < /dev/null
    done
    echo "NORMAL PATH:$rows"
    [ $ok = 1 ] || exit 1
    python3 - "$rows" "$(cut -c1-200 $RES)" <<'PY'
import json, os, sys
d = json.load(open("/home/smarton/fasth3/tt-metal/tt-project/t1658/handoff-final.json"))
d["summary"] = d["summary"].replace("{rows}", sys.argv[1].strip()).replace("{f201}", sys.argv[2].strip())
json.dump(d, open(os.environ["TTP_RESULT"], "w"), indent=1)
PY
    ;;
esac
