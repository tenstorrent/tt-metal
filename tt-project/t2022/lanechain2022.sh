#!/bin/bash
# Task 2022 (review): the device proof on the ErosMax lane of yyz2-c21u08 (spec step 3: job j3 of task 1991 ran on a tree without the refine-sound commits). Sends
# lane2022.sh through the broker with send.sh (q1, then q2, q3 while the job stops on time, true rc 7), copies the rows
# back and judges them (judge2022.py). Task 1999's chain1999.sh without its build wait. State: $D/lane.state.
#   ttp detach t2022-lane --step none --idle-ok "waits on the c21u08 broker" -- bash <this file>
# Exit: 0 done and judged, 7 three jobs and not done, 75 nothing sent, 6 a job failed.
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
T=/home/smarton/fasth3/data/t2022 B=yyz2-c21u08 L=/mnt/raid/smarton/fasth3-c21u08 D=/home/smarton/fasth3/data/t2022
SEND=tt-project/harness/templates/broker-box/send.sh
SSH="ssh -o BatchMode=yes -o ConnectTimeout=30"
LEAF=$L/cache/dit/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln
ST=$D/lane.state; export BROKER_BOX_STATE=$T/broker GIB=1073741824
mkdir -p $D/out/lane-r3 $T/broker
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M PST') $*" | tee -a $ST; }
code() { sed -n '1s/^RC \([0-9]*\) .*/\1/p' $T/broker/$1.rec 2> /dev/null; }
box() { # one read of the box, one retry; prints: avail chips leaf staging holdfiles held load1
  local c="echo \$(df -B1 --output=avail /mnt/raid | tail -n 1) \$(ls /sys/class/tenstorrent 2> /dev/null | wc -l) \$(ls -d $LEAF/[!.]*/ 2> /dev/null | wc -l) \$(ls -d $LEAF/.*.staging-* 2> /dev/null | wc -l) \$(ls -d $L/HOLD* /mnt/raid/smarton/HOLD* 2> /dev/null | wc -l) \$(tt-device-mcp status 2>&1 | grep -m1 ' hold ' | grep -c HELD) \$(cut -d' ' -f1 /proc/loadavg)"
  $SSH -n $B "$c" 2> /dev/null || { sleep 20; $SSH -n $B "$c" 2> /dev/null; }
}
pre() { # pre <tag>: 0 a job may go, 75 not now
  local a chips leaf stag hf held load
  read -r a chips leaf stag hf held load <<< "$(box)"
  [[ ${a:-} =~ ^[0-9]+$ ]] || { say "$1: no answer from $B: nothing sent"; return 75; }
  say "$1 pre: free $((a / GIB)) GiB, chips $chips, leaf $leaf, staging $stag, HOLD files $hf, broker held $held, load1 $load"
  [ "$chips" = 32 ] || { say "$1: $chips chips show, not 32: nothing sent"; return 75; }
  [ "$hf" = 0 ] && [ "$held" = 0 ] || { say "$1: a HOLD file or the broker's hold: nothing sent"; return 75; }
  [ "$leaf" -ge 1 ] && [ "$stag" = 0 ] || { say "$1: the ErosMax leaf is not there or a staging folder is left: nothing sent"; return 3; }
  [ "$a" -ge $((201 * GIB + GIB / 2)) ] || { say "$1: under 201.5 GiB free ($((a / 1048576)) MiB): nothing sent"; return 75; }
}
for tag in q2 q3 q4; do # q1 (broker job 341) was refused by the job's own 202 GiB line
  c=$(code $tag)
  if [ -z "$c" ]; then
    pre $tag || exit $?
    $SEND run $B 2022 $tag 570 "LCM device step default proof" -- bash $L/t2022/job/lane2022.sh 570 $tag >> $D/chain-$tag.log 2>&1
    c=$?; r=$(code $tag); say "$tag ended: send.sh rc $c, $(head -n 1 $T/broker/$tag.rec 2> /dev/null || echo no rec file)"; c=${r:-$c}
  else say "$tag: collected before, rc $c"; fi
  case $c in 0) break ;; 7) ;; 75) say "$tag: nothing opened"; exit 75 ;; *) say "$tag: failed"; exit 6 ;; esac
done
[ "$c" = 0 ] || { say "three proof jobs and the block is not done"; exit 7; }
rsync -a --max-size=400m -e "$SSH" "$B:$L/t2022/out/r3/" $D/out/lane-r3/ >> $D/chain-copy.log 2>&1 || { sleep 20; rsync -a --max-size=400m -e "$SSH" "$B:$L/t2022/out/r3/" $D/out/lane-r3/ >> $D/chain-copy.log 2>&1; }
say "copy back: rc $?, $(ls $D/out/lane-r3 | wc -l) files"
tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python $D/job/judge2022.py $D/out/lane-r3/rows.jsonl > $D/judge-lane.txt 2>&1
say "judge: rc $?, $(tail -n 1 $D/judge-lane.txt)"
read -r a chips leaf stag hf held load <<< "$(box)"
say "after: free ${a:-?} bytes ($(( ${a:-0} / GIB )) GiB), chips ${chips:-?}, staging ${stag:-?}, load1 ${load:-?}"
exit 0
