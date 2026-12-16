#!/bin/bash
# Task 1999: after the leaf build job b1 has ended, send the proof block (p1, then p2, p3 while the job stops on
# time, true rc 7) through the broker with send.sh, copy the rows and exports back and compare them with the blx04
# twin (cmp1999.py). Before each submit one read of the box: free space, chips, the leaf, a HOLD file, the broker's
# newest hold row. Nothing is sent when one of them says no (exit 75). Steps and results: $D/chain.state, $D/cmp.txt.
#   ttp detach chain --step none --idle-ok "waits on the c21u08 broker" -- bash tt-project/t1999/chain1999.sh <b1's rc file>
# Exit: 0 proof block done and compared (the verdict is in cmp.txt), 7 three jobs and still not done, 75 nothing
# sent (the state file's last line says why), 6 a job failed, 3 the build job left no leaf.
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
T=tt-project/t1999 B=yyz2-c21u08 L=/mnt/raid/smarton/fasth3-c21u08 D=/home/smarton/fasth3/data/t1999
SEND=tt-project/harness/templates/broker-box/send.sh
SSH="ssh -o BatchMode=yes -o ConnectTimeout=30"
LEAF=$L/cache/dit/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln
B1RC=${1:?the rc file of the detached build job}
ST=$D/chain.state GIB=1073741824
mkdir -p $D/out/j1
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
  [ "$a" -ge $((202 * GIB)) ] || { say "$1: under 202 GiB free: nothing sent"; return 75; }
}
n=0; until [ -s "$B1RC" ]; do n=$((n + 1)); [ $n -le 200 ] || { say "b1: no rc file after 66 minutes"; exit 75; }; sleep 20; done
say "b1 ended: detach rc $(tr -d '\n' < "$B1RC" | cut -c1-40), $(head -n 1 $T/broker/b1.rec 2> /dev/null || echo no rec file)"
case $(code b1) in 7 | 0) ;; *) say "b1: the build job did not end as planned: nothing sent"; exit 6 ;; esac
for tag in p1 p2 p3; do
  c=$(code $tag)
  if [ -z "$c" ]; then
    pre $tag || exit $?
    $SEND run $B 1999 $tag 570 "ErosMax 8+3 proof clip" -- bash $L/t1999/job/run1999.sh 570 $tag >> $D/chain-$tag.log 2>&1
    c=$?; r=$(code $tag); say "$tag ended: send.sh rc $c, $(head -n 1 $T/broker/$tag.rec 2> /dev/null || echo no rec file)"; c=${r:-$c}
  else say "$tag: collected before, rc $c"; fi
  case $c in 0) break ;; 7) ;; 75) say "$tag: nothing opened"; exit 75 ;; *) say "$tag: failed"; exit 6 ;; esac
done
[ "$c" = 0 ] || { say "three proof jobs and the block is not done"; exit 7; }
rsync -a --max-size=400m -e "$SSH" "$B:$L/t1999/out/j1/" $D/out/j1/ >> $D/chain-copy.log 2>&1 || { sleep 20; rsync -a --max-size=400m -e "$SSH" "$B:$L/t1999/out/j1/" $D/out/j1/ >> $D/chain-copy.log 2>&1; }
say "copy back: rc $?, $(ls $D/out/j1 | wc -l) files"
tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python $T/cmp1999.py $D/out/j1 > $D/cmp.txt 2>&1
say "compare: rc $?, $(grep -m1 'equal clips' $D/cmp.txt)"
read -r a chips leaf stag hf held load <<< "$(box)"
say "after: free ${a:-?} bytes ($(( ${a:-0} / GIB )) GiB), chips ${chips:-?}, staging ${stag:-?}, load1 ${load:-?}"
exit 0
