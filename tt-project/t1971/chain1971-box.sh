#!/bin/bash
# Task 1971: the chain for the ErosMax lane on yyz2-c21u08 (update of 15:32 PST 12-16: the unsent jobs of chain c9 go
# there, not to blx04). Run under `ttp detach t1971-c21 --step none --idle-ok "waits on the yyz2-c21u08 broker"`:
#   chain1971-box.sh j17:5 j19:7        <job>:<tries>, in this order
# j20 (update of 16:03 and 16:08 PST 12-16): seeds 45-50 of fl10p4 and st6, behind the jobs of task 2019 as well; its
# cells done: after-j20.sh (the CPU read on yyz2-c31u02 and the written lines into c21-j20.verdict.txt), no sound rows.
# Before each submit the broker's queue is read into the state file: the broker runs jobs in the order they came, so
# a job that waits there is ahead of this one.
# One job at a time, each through tt-buddy's broker with templates/broker-box/send.sh (device-lint.sh and
# `ttp occupancy` are in it), 570 s a job. A try's tag is <job>-c<try>; a tag with a broker record is adopted, never
# sent twice. Before a submit: the box's room (201 GiB free: the floor is 200, and a job of ours now leaves at most about 0.4 GiB there until its rows are back), 32 chips, the ErosMax leaf, no HOLD file, no broker hold;
# and the jobs of tasks 2010, 2017 and 2019 go first (one of theirs sent or being sent: 30 s, so it is in the queue ahead of
# this one; one of their jobs ended in the last 2 minutes: up to 90 s for their next one), read from their senders'
# state files (tt-project/t<task>/broker or /home/smarton/fasth3/data/t<task>/broker).
# After every job (update of 17:02 PST 12-16: the copy back of about 300 MB took 15 min a job): a sound job's rows
# are made on the box's host cores (boxsound1971.py, nice 19) and only rows, logs and the done and warm files are
# copied; a pair's clips, picture keys and sound tracks are removed on the box once its row is here (the clips of a
# seed at 1 LU or more come back first). j20: its clips come back, their keys and tracks are removed on the box.
# A job whose cells are all done: the sound rows through fasth3-cpu into c21-<job>.sound.txt.
# Exit: 0 all done, 7 a job's tries are used up, 75 nothing sent now (room, chips, hold, no answer), 6 a job failed.
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
T=tt-project/t1971 B=yyz2-c21u08 L=/mnt/raid/smarton/fasth3-c21u08 D=/home/smarton/fasth3/data/t1971
Q=$L/t1971
SEND=tt-project/harness/templates/broker-box/send.sh
SSH="ssh -o BatchMode=yes -o ConnectTimeout=30"
LEAF=$L/cache/dit/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln
ST=$D/c21.state GIB=1073741824 MIB=1048576
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
PYB=$L/venv/bin/python # the lane's own venv on the box (numpy, scipy)
# where the senders of tasks 2010, 2017 and 2019 keep their state (BROKER_BOX_STATE or the default)
THEIR="tt-project/t2010/broker tt-project/t2017/broker tt-project/t2019/broker /home/smarton/fasth3/data/t2010/broker /home/smarton/fasth3/data/t2017/broker /home/smarton/fasth3/data/t2019/broker"
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M PST') $*" | tee -a $ST; }
code() { sed -n '1s/^RC \([0-9]*\) .*/\1/p' $T/broker/$1.rec 2> /dev/null; }
box() { # one read of the box, one retry; prints: avail chips leaf staging holdfiles held load1
  local c="echo \$(df -B1 --output=avail /mnt/raid | tail -n 1) \$(ls /sys/class/tenstorrent 2> /dev/null | wc -l) \$(ls -d $LEAF/[!.]*/ 2> /dev/null | wc -l) \$(ls -d $LEAF/.*.staging-* 2> /dev/null | wc -l) \$(ls -d $L/HOLD* /mnt/raid/smarton/HOLD* 2> /dev/null | wc -l) \$(tt-device-mcp status 2>&1 | grep -m1 ' hold ' | grep -c HELD) \$(cut -d' ' -f1 /proc/loadavg)"
  $SSH -n $B "$c" 2> /dev/null || { sleep 20; $SSH -n $B "$c" 2> /dev/null; }
}
pre() { # pre <tag>: 0 a job may go, 75 not now, 3 the lane is not as staged
  local a chips leaf stag hf held load
  read -r a chips leaf stag hf held load <<< "$(box)"
  [[ ${a:-} =~ ^[0-9]+$ ]] || { say "$1: no answer from $B: nothing sent"; return 75; }
  say "$1 pre: free $((a / MIB)) MiB, chips $chips, leaf $leaf, staging $stag, HOLD files $hf, broker held $held, load1 $load"
  [ "$chips" = 32 ] || { say "$1: chips $chips, not 32: nothing sent"; return 75; }
  [ "$hf" = 0 ] && [ "$held" = 0 ] || { say "$1: a HOLD file or the broker's hold: nothing sent"; return 75; }
  [ "$leaf" -ge 1 ] && [ "$stag" = 0 ] || { say "$1: the ErosMax leaf is not there or a staging folder is left: nothing sent"; return 3; }
  [ "$a" -ge $((201 * GIB)) ] || { say "$1: under 201 GiB free: nothing sent"; return 75; }
}
theirs() { # a job of task 2010, 2017 or 2019 that is sent or being sent and has not ended (their senders' state files, read only)
  local f t
  for f in $(ls -d $THEIR 2> /dev/null | sed 's#$#/*.job#') $(ls -d $THEIR 2> /dev/null | sed 's#$#/*.submit#'); do
    [ -e "$f" ] || continue
    t=${f%.*}
    [ -e "$t.rec" ] || { echo "$t"; return 0; }
  done
  return 1
}
justended() { # a job of theirs ended in the last 2 minutes: their chain may be about to send its next one
  [ -n "$(find $THEIR -maxdepth 1 -name '*.rec' -mmin -2 2> /dev/null | head -n 1)" ]
}
giveway() { # giveway <tag>: the jobs of tasks 2010, 2017 and 2019 go first (nothing of theirs is touched)
  local i t
  if ! theirs > /dev/null && justended; then
    for i in 1 2 3 4 5 6; do sleep 15; theirs > /dev/null && break; done
  fi
  if t=$(theirs); then
    say "$1: $t is sent or being sent: 30 s, so it is in the broker's queue first"
    sleep 30
  fi
}
queue() { # queue <tag>: the broker's queue right before the submit (read only): what runs, how many wait, task 2019's among them
  local s w
  s=$($SSH -n $B "tt-device-mcp status 2>&1 | sed -n '/^RUNNING/,/^RECENT/p'" 2> /dev/null) || s=
  w=$(echo "$s" | sed -n '/^QUEUED/,$p')
  say "$1 queue: running $(echo "$s" | sed -n '/^RUNNING/,/^QUEUED/p' | grep -o -E '/t[0-9]+/job.sh|ttp-bench-[a-z]+' | tr '\n' ' '); waiting $(echo "$w" | grep -c -E '^ +[0-9]+ '), of task 2019: $(echo "$w" | grep -c '/t2019/') (a waiting job runs before this one)"
}
big() { # big <job>: the names of the job's exports still on the box
  $SSH -n $B "ls $Q/out/$1 2> /dev/null" 2> /dev/null | grep -E '^(clip|ykeys|audio)-[a-z0-9]+-(off|on)-s[0-9]+\.(mp4|npy)$'
}
back() { # back <job>: rows made on the box, rows and small files copied, a pair's exports removed there once its row is here
  local J=$1 O=$D/out/c21-$1 i ok=1 a
  for i in 1 2; do
    if [ $J = j20 ]; then # its lines are read from clips: only the clips come back
      rsync -a --remove-source-files --include='clip-*.mp4' --exclude='*' -e "$SSH" "$B:$Q/out/$J/" $O/ || { sleep 20; continue; }
    else # the shared CPU lock only to start, at most 5 min of waiting; no rows: the exports of a done cell come back as before
      timeout 420 ttp lock --cpu --timeout 300 $B -- $SSH -n $B "nice -n 19 $PYB $Q/job/boxsound1971.py $Q/out/$J" >> $D/c21-boxsound-$J.log 2>&1 \
        || say "$J: no rows made on the box (rc $?, log $D/c21-boxsound-$J.log)"
    fi
    rsync -a --max-size=400m --exclude='clip-*' --exclude='ykeys-*' --exclude='audio-*' -e "$SSH" "$B:$Q/out/$J/" $O/ || { sleep 20; continue; }
    big $J > $O/.box.names
    $PY $T/boxlists1971.py $J $O/.box.names $O/.box >> $D/c21-boxsound-$J.log 2>&1 || { sleep 20; continue; }
    if [ -s $O/.box.get ]; then
      rsync -a --remove-source-files --files-from=$O/.box.get -e "$SSH" "$B:$Q/out/$J/" $O/ || { sleep 20; continue; }
    fi
    if [ -s $O/.box.rm ]; then # bare names of this job's own exports (boxlists1971.py's pattern), in its own folder
      $SSH $B "cd $Q/out/$J && xargs -r rm -f --" < $O/.box.rm || { sleep 20; continue; }
    fi
    ok=0; break
  done
  a=$($SSH -n $B "df -B1 --output=avail /mnt/raid | tail -n 1; ls $Q/out/$J | grep -c -E '^(clip|ykeys|audio)-'" 2> /dev/null | tr '\n' ' ')
  say "$J back: rc $ok, here $(ls $O | grep -c '^clip-.*mp4$') clips, $(ls $O | grep -c '^audio-') tracks, rows made on the box $(cat $O/boxsound.jsonl 2> /dev/null | wc -l), cells done $(ls $O | grep -c '^done-'); box free and exports left: $(echo $a | awk '{printf "%d MiB, %s", $1 / 1048576, $2}')"
  return $ok
}
mkdir -p $D/out || exit 2
[ $# -ge 1 ] || { echo "usage: chain1971-box.sh <job>:<tries> ..."; exit 2; }
for spec in "$@"; do
  J=${spec%%:*}; MAX=${spec##*:}; O=$D/out/c21-$J
  case "$J" in j17 | j19) WHAT="LCM device step sound cells $J" ;; j20) WHAT="LCM device step seeds 45-50 fl10p4 st6" ;; j21) WHAT="LCM device step seeds 45-50 tx10 sound" ;; *) echo "job $J is not j17, j19, j20 or j21"; exit 2 ;; esac
  mkdir -p $O || exit 2
  if [ -e $O/done ]; then say "$J: done already"; continue; fi
  try=1
  while [ $try -le $MAX ]; do
    tag=$J-c$try
    c=$(code $tag); fresh=0
    if [ -n "$c" ]; then
      say "$tag: ended in an earlier launch with code $c"
    else
      if [ ! -s $T/broker/$tag.job ]; then
        pre $tag || exit $?
        giveway $tag
        queue $tag
      fi
      fresh=1
      $SEND run $B 1971 $tag 570 "$WHAT" -- bash $Q/job/run1971-box.sh 570 $tag >> $D/c21-chain-$tag.log 2>&1
      c=$?; r=$(code $tag); c=${r:-$c}
      say "$tag: code $c ($(sed -n '1p' $T/broker/$tag.rec 2> /dev/null), broker job $(cat $T/broker/$tag.job 2> /dev/null | tr '\n' ' '))"
    fi
    back $J || say "$J: the copy back failed twice"
    case $c in
      0) break ;;
      7) ;;
      75) [ $fresh = 0 ] || exit 75 ;; # nothing started: an earlier launch's try is passed over, a fresh one ends the chain
      *) exit 6 ;;
    esac
    try=$((try + 1))
  done
  if [ ! -e $O/done ]; then
    back $J > /dev/null
    [ -e $O/done ] || { say "$J: $MAX tries used up, cells done $(ls $O | grep -c '^done-')"; exit 7; }
  fi
  if [ $J = j20 ]; then
    bash $T/after-j20.sh > $D/c21-j20.after.log 2>&1
    say "$J: all cells done, read rc $? (log $D/c21-j20.after.log, lines in $D/c21-j20.verdict.txt)"
    continue
  fi
  tt-project/harness/bin/fasth3-cpu $PY $T/sound1971.py c21-$J > $D/c21-$J.sound.txt 2>&1
  say "$J: all cells done, sound rows rc $? in $D/c21-$J.sound.txt"
done
say "all jobs done"
exit 0
