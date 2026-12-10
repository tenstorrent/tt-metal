#!/bin/bash
# probe-ref1678.sh: one read of task 1678's CPU reference job on yyz2-c31u02, from the project host.
# Exit 0 when ref/DONE is there or the job ended without it (failed, paused); exit 1 while it waits or runs, with one
# fixed line; no answer from the box counts as not done.
R=/home/smarton/fasth3/tt-metal; TTP=$R/tt-project/harness/bin/ttp; A=yyz2-c31u02; BOX=bh-glx-803-c31u02
T=/mnt/raid/smarton/fasth3-t1678
out=$(timeout 150 $TTP lock --shared $A -- timeout 100 ssh -o BatchMode=yes -o ConnectTimeout=20 $A \
  "[ \"\$(hostname -s)\" = $BOX ] && bash $T/bin/statusref1678.sh" < /dev/null 2> /dev/null) || out=""
case $out in
  done*) echo "REF1678 done: $out"; exit 0 ;;
  failed*) echo "REF1678 ended: $out"; exit 0 ;;
esac
echo "REF1678 not done"
exit 1
