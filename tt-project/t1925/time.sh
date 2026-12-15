#!/bin/bash
# t1925 seconds cells (spec step 3): one broker job a pass on yyz2-d30u08, sent with the quiet option, the ltx-rt tip and the
# change as two capture-first processes in it (jobt1925.sh, time1925.py); then the same pair with the DiT weights sharded.
# A pass counts only when both arms give three timed clips and compile no kernel; else it is sent again (a warm pass).
# usage: time.sh [sec|secf ...]   (under `ttp detach --step none --idle-ok ...`; rows in tt-project/t1925/rows/)
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); K=/home/smarton/fasth3/tt-metal/tt-project/harness/templates/broker-box
export BROKER_BOX_STATE=$D/broker BROKER_BOX_QUIET=1
BOX=yyz2-d30u08; L=/mnt/raid/smarton/fasth3-d30u08; Q=$L/t1925; B=$L/build-a29b7b89691c
mkdir -p $D/broker $D/rows
for base in ${@:-sec secf}; do
  [ -e $D/rows/$base.ok ] && continue
  fsdp=; want="7af952b15179b38c f57fadb103cc8f24"; [ $base = secf ] && { fsdp=1; want=; }
  pass=0; closed=0; ok=0
  while [ $pass -lt 5 ]; do
    pass=$((pass + 1)); ptag=$base-p$pass
    # the broker's own view before each send: no answer means the box is closed to us for now
    if ! timeout 40 ssh -n -o BatchMode=yes -o ConnectTimeout=15 $BOX "tt-device-mcp status" > $D/rows/$ptag.status 2> /dev/null; then
      [ $closed -lt 30 ] || { echo "time: $base no broker answer after $closed tries"; exit 75; }
      closed=$((closed + 1)); pass=$((pass - 1)); sleep 90; continue
    fi
    $K/send.sh run $BOX 1925 $ptag 570 "t1925 seconds tip against tables-first $base pass $pass" -- env T1916_PAIRS=3 T1916_FSDP=$fsdp bash $Q/bin/jobt1925.sh $B tip,tab fl serving lx < /dev/null
    rc=$?; echo "time: $ptag rc $rc at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
    if [ $rc = 75 ] && [ $closed -lt 30 ]; then closed=$((closed + 1)); pass=$((pass - 1)); rm -f $D/broker/$ptag.job; sleep 90; continue; fi
    [ $rc = 0 ] || exit $rc
    sleep 5
    timeout 60 ssh -n -o BatchMode=yes -o ConnectTimeout=15 $BOX "cat $Q/out/$ptag/rows.jsonl; grep -E \"^job1925|^jobt1925|=== arm|adaLN tables|^JIT cache stats|QUIET \" $Q/out/$ptag/job.log | cut -c1-600; grep t1925-$ptag $L/quiet/rows.log | tail -n 30" > $D/rows/$ptag.txt 2> /dev/null
    python3 -I $D/tread.py $D/rows/$ptag.txt $base $pass $want > $D/rows/$ptag.read 2>&1
    cat $D/rows/$ptag.read >> $D/time.log; v=$(tail -n 1 $D/rows/$ptag.read)
    echo "time: $ptag $v"
    case "$v" in "VERDICT ok") touch $D/rows/$base.ok; echo "SECONDS $base PASS after $pass passes" >> $D/time.log; ok=1; break ;;
      "VERDICT unequal") echo "SECONDS $base UNEQUAL at pass $pass" >> $D/time.log; exit 9 ;;
      "VERDICT again") ;;
      *) echo "time: $ptag no verdict"; exit 8 ;; esac
  done
  [ $ok = 1 ] || { echo "SECONDS $base not steady after $pass passes" >> $D/time.log; exit 10; }
done
echo "time: done at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
