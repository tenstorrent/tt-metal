#!/bin/bash
# chain1770.sh: task 1770's port arms (message 5326) on yyz2-d30u08, one process per arm, both seeds in it, 243 frames:
# stock, then arm a (attention multiplies at HiFi4), then arm a2 (QKV and FF_UP too) only if arm a's bright end stays
# at or over +2.0. Each job at most 570 s under the lane's lock (go1740.sh, send1740.sh); the reads run on the
# project host through fasth3-cpu, one at a time. Rows: /home/smarton/fasth3/data/t1740/swap/read/port-<label>.txt.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; S=$P/t1740/swap; D=/home/smarton/fasth3/data/t1740/swap
export T1740_BOXES=yyz2-d30u08 T1740_PLAN=lex4s-n243-f4-a-s44,lex4s-n243-f4-a-s42 T1740_TASK=1770 T1740_RESENDS=2
say() { echo "chain1770 $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*"; }
job() { T1740_LABEL=$1 T1740_WHAT="port arms, LightX2V v1.3 10 s as served, seeds 44 and 42: $3" bash $S/go1740.sh $2; rc=$?; say "$1 ($2) rc $rc"; return $rc; }
job t1770lx-served port-stock "stock" || exit $?
bash $S/read1770.sh t1770lx-served > $D/read/port-read-stock.log 2>&1 &
job t1770lx-served-mm4 port-mm4 "attention multiplies at HiFi4"; ra=$?
wait; say "stock read: $(grep -a '^MAX' $D/read/port-t1770lx-served.txt | tr '\n' ' ')"
[ $ra = 0 ] || exit $ra
bash $S/read1770.sh t1770lx-served-mm4 > $D/read/port-read-mm4.log 2>&1
say "arm a read: $(grep -a '^MAX' $D/read/port-t1770lx-served-mm4.txt | tr '\n' ' ')"
over=$(awk '/^MAX /{ n++; if ($4 + 0 >= 2.0) o++ } END { if (n < 2) print "unread"; else print o + 0 }' $D/read/port-t1770lx-served-mm4.txt)
say "arm a: seeds at or over +2.0: $over"
[ "$over" = 0 ] && { say "arm a holds on both seeds: no arm a2"; exit 0; }
[ "$over" = unread ] && { say "arm a not read on both seeds: no arm a2"; exit 5; }
job t1770lx-served-mm4all port-mm4all "attention, QKV and FF_UP multiplies at HiFi4" || exit $?
bash $S/read1770.sh t1770lx-served-mm4all > $D/read/port-read-mm4all.log 2>&1
say "arm a2 read: $(grep -a '^MAX' $D/read/port-t1770lx-served-mm4all.txt | tr '\n' ' ')"
