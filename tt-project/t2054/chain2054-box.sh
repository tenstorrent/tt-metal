#!/bin/bash
# Task 2054 on FastH3's ErosMax lane of yyz2-c21u08:
#   bash tt-project/t2054/chain2054-box.sh [j1 tries]     (launch from the worktree: ttp detach t2054-j1 --step none --idle-ok ...)
# The task's one job, through tt-buddy's broker with templates/broker-box/send.sh (which runs device-lint.sh and
# `ttp occupancy` itself), 570 s, BROKER_BOX_QUIET=1 (timed clips). A try that ends with 7 (out of time) is sent again
# as j1-<next try>; its done-<group> files skip what is finished (group d cut mid-way runs again whole). It waits
# for no other task's job: the broker queues it.
# After each try the rows, logs and exported clips come back to blx04 and the exports leave the box.
# The broker's records land in this worktree's tt-project/t2054/broker (BROKER_BOX_STATE below; send.sh's own default
# is the project root's tt-project/t2054/broker). The readers are not run here and there is no gate step.
# Exit: 0 the job is done, 6 it failed, 7 not done in its tries, 75 the box cannot take a job now (no answer, HOLD,
# broker hold, room, chips), 3 the lane lacks the leaf or the tree.
set -uo pipefail
cd /home/smarton/fasth3/tt-metal/tt-project/worktrees/t2054 || exit 2
H=tt-project/t2054; B=yyz2-c21u08; L=/mnt/raid/smarton/fasth3-c21u08; D=/home/smarton/fasth3/data/t2054
SEND=/home/smarton/fasth3/tt-metal/tt-project/harness/templates/broker-box/send.sh # the worktree holds this task's folder only
export BROKER_BOX_STATE=$PWD/$H/broker
SSH="ssh -o BatchMode=yes -o ConnectTimeout=30"
LEAF=cache/dit/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln
TREE=tree-d6bd9cd803a3
NEED=206848 # MiB: 202 GiB free before a send (the job's own guard is 201 GiB)
mkdir -p $D/out $D/box $H/broker
say() { echo "$(TZ=America/Los_Angeles date '+%m-%d %H:%M:%S PST') $*" | tee -a $D/box-chain.state; }
code() { sed -n '1s/^RC \([0-9]*\) .*/\1/p' $H/broker/$1.rec 2> /dev/null; }
box() { # one read: MiB free, chips, leaf folders, staging folders, HOLD files, broker hold, load1, the tree's COMMIT file
  local c="S=\$(tt-device-mcp status 2>&1); echo \$(df --output=avail -BM /mnt/raid | tail -n 1 | tr -dc 0-9) \$(ls /sys/class/tenstorrent 2> /dev/null | wc -l) \$(ls -d $L/$LEAF/[!.]*/ 2> /dev/null | wc -l) \$(ls -d $L/$LEAF/.*.staging-* 2> /dev/null | wc -l) \$(ls -d $L/HOLD* /mnt/raid/smarton/HOLD* 2> /dev/null | wc -l) \$(echo \"\$S\" | grep -m1 ' hold ' | grep -c HELD) \$(cut -d' ' -f1 /proc/loadavg) \$(ls $L/$TREE/COMMIT 2> /dev/null | wc -l)"
  timeout 60 $SSH $B "$c" 2> /dev/null || { sleep 20; timeout 60 $SSH $B "$c" 2> /dev/null; }
}
pre() { # $1 tag -> 0 the box can take the job, 75 not now, 3 the lane lacks something
  local t=$1 r; r=$(box) || { say "$t: $B does not answer: not sent"; return 75; }
  set -- $r
  [ $# = 8 ] || { say "$t: the box read is not 8 fields ($r): not sent"; return 75; }
  say "$t pre: free $1 MiB, chips $2, leaf $3, staging $4, HOLD $5, broker hold $6, load1 $7, tree $8"
  [ "$2" = 32 ] || { say "$t: $2 chips, not 32: not sent"; return 75; }
  { [ "$5" = 0 ] && [ "$6" = 0 ]; } || { say "$t: a HOLD file or a broker hold: not sent"; return 75; }
  [ "$1" -ge $NEED ] || { say "$t: $1 MiB free, under $NEED (202 GiB): not sent"; return 75; }
  { [ "$3" -ge 1 ] && [ "$4" = 0 ]; } || { say "$t: the v1t leaf is missing or a staging folder is left: not sent"; return 3; }
  [ "$8" = 1 ] || { say "$t: $L/$TREE is missing: not sent"; return 3; }
}
back() { # $1 job: its exports come here and leave the box, then the rows and logs; the QUIET rows of the lane beside them
  local job=$1 o=$D/out/$1 n
  mkdir -p $o
  rsync -a --remove-source-files --exclude='*.part.mp4' --include='clip-*.mp4' --include='ykeys-*.npy' --include='audio-*.npy' --exclude='*' -e "$SSH" $B:$L/t2054/out/$job/ $o/ || return 1
  rsync -a --delete --max-size=400m --exclude='check/' --exclude='clip-*' --exclude='ykeys-*' --exclude='audio-*' -e "$SSH" $B:$L/t2054/out/$job/ $o/ || return 1
  n=$(timeout 60 $SSH $B "ls $L/t2054/out/$job | grep -c '^\(clip\|ykeys\|audio\)-'; df --output=avail -BM /mnt/raid | tail -n 1 | tr -dc 0-9; echo; grep -a 't2054\|2054' $L/quiet/rows.log 2> /dev/null | tail -n 40 > $L/t2054/quiet-rows.txt; wc -l < $L/t2054/quiet-rows.txt" | tr '\n' ' ')
  scp -q -o BatchMode=yes -o ConnectTimeout=30 $B:$L/t2054/quiet-rows.txt $D/box/quiet-rows.txt 2> /dev/null
  say "$job: copied to $o ($(ls $o | grep -c '^clip-.*mp4$') clips, $(grep -c . $o/clips.jsonl 2> /dev/null) clip rows here); exports left on the box, MiB free there, QUIET rows: $n"
}
runjob() { # $1 job, $2 tries, $3 what -> 0 done; 6, 7, 75 or 3 as in the head
  local job=$1 tries=$2 what=$3 n=0 tag c r
  while :; do
    n=$((n + 1)); tag=$job-$n
    [ $n -le "$tries" ] || { say "$job: not done after $tries tries"; return 7; }
    [ ! -e $H/broker/$tag.skip ] || continue # a try that failed for a cause fixed since (the .skip file says which)
    r=$(code $tag)
    if [ -z "$r" ]; then
      if [ ! -s $H/broker/$tag.job ]; then # not sent yet: look at the box first
        pre $tag || return $?
      fi
      BROKER_BOX_QUIET=1 $SEND run $B 2054 $tag 570 "$what" -- bash $L/t2054/job/run2054-box.sh 570 $tag >> $D/box/chain-$tag.log 2>&1
      c=$?; r=$(code $tag); c=${r:-$c}
    else
      c=$r
    fi
    say "$tag: code $c ($(sed -n '1p' $H/broker/$tag.rec 2> /dev/null | cut -c1-80))"
    back $job || { sleep 30; back $job; } || say "$tag: the copy back failed"
    case $c in 0) return 0 ;; 7) ;; 75) return 75 ;; *) return 6 ;; esac
  done
}
J1=${1:-3}
say "chain start (tries $J1), tree $TREE, broker records in $BROKER_BOX_STATE"
runjob j1 "$J1" "ErosMax web default 10 s: as served (decode tile overlap 32, decoder attn precision) against decoder precision off and against overlap 64, same noise, then the fine-text cell"; rc=$?
[ $rc = 0 ] || say "j1 ended with $rc"
say "chain done rc=$rc"
exit $rc
