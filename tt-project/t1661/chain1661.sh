#!/usr/bin/env bash
# t1661: this task's device jobs as one chain. A job is one take of one lane's lock and at most 570 s in all; a pair
# job runs both arms, each a process of its own, in that one take. The chain takes the lane that is free first and
# waits in no lane's queue: it probes, takes with a short timeout and sleeps between rounds. Records and logs (no
# clips, frames or noise) come back to /home/smarton/fasth3/data/t1661/out; the clips stay on the lane.
#   chain1661.sh <tag> <commit>        relaunch with the same tag: jobs marked DONE in the state file are skipped
set -u
tag=$1; commit=$2
H=/home/smarton/fasth3/tt-metal/tt-project/t1661; D=/home/smarton/fasth3/data/t1661; ST=$D/chain-$tag.state
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30"
now() { TZ=America/Toronto date '+%H:%M:%S EST'; }
mkdir -p $D/out; touch $ST
BOXES=""
for box in ${T1661_BOXES:-yyz2-d30u08}; do
  out=$($H/stage1661.sh $box $commit 2>&1); echo "STAGE $box rc=$? $(now): $(echo "$out" | tail -n 6 | tr '\n' ' ' | cut -c1-400)"
  if echo "$out" | grep -q '^STAGED'; then BOXES="$BOXES $box"; else echo "CHAIN $(now): $box not staged, left out"; fi
done
[ -n "$BOXES" ] || { echo "CHAIN_END no lane staged $(now)"; exit 3; }
state() { $SSH $1 "for l in $2; do if [ -e $3/out/\$l/done ]; then echo \$l done; elif [ -e $3/out/\$l/stopped ]; then echo \$l stopped; else echo \$l open; fi; done" 2> /dev/null; }
fetch() { mkdir -p $D/out/$3; nice -n 19 rsync -a -e "$SSH" --exclude '*.tmp*' --exclude 'frames/' --exclude 'noise/' \
  --exclude '*.rows.npy' --exclude '*.mp4' $1:$2/out/$3/ $D/out/$3/ || echo "FETCH $3 rc=$?"; }
# job <name> (<budget> <label> <plan> <env file under the lane's tasks/>)...
job() {
  local name=$1; shift; local specs=("$@") round=0 sent=0
  grep -q "^DONE $name " $ST && { echo "JOB $name: done before"; return 0; }
  while [ $round -lt 12 ] && [ $sent -lt 3 ]; do
    round=$((round + 1))
    for box in $BOXES; do
      # a pair that ran one arm stays on its box: both arms of a seconds row are one job on one box
      local pin; pin=$(grep "^BOX $name " $ST | tail -n 1 | cut -d' ' -f3); [ -z "$pin" ] || [ "$pin" = $box ] || continue
      local T=/mnt/raid/smarton/fasth3-${box#yyz2-} cmd="" labels="" n=0 total=0
      ttp occupancy $box --step test > /dev/null 2>&1 || continue
      set -- "${specs[@]}"
      while [ $# -ge 4 ]; do
        n=$((n + 1)); labels="$labels $2"; total=$((total + $1))
        cmd="$cmd $T/t1661/job1661.sh flash $tag-$name-$n-s$sent $1 $2 $3 $4; echo \"PROC $name $2 rc=\$? load1 \$(cut -d' ' -f1 /proc/loadavg) \$(TZ=America/Toronto date +%H:%M:%S) EST\";"
        shift 4
      done
      [ $total -le 570 ] || { echo "JOB $name: $total s is over 570"; return 2; }
      echo "TAKE $name on $box, send $sent, $(now)"
      # the staged driver and body move into place here: under the lane's lock and its job lock, so no job runs
      local put="if [ -e $T/t1661/new/job1661.sh ]; then flock -n $T/job.lock mv -f $T/t1661/new/job1661.sh $T/t1661/new/drive_flash1661.py $T/t1661/ || exit 75; fi;"
      # one lane is left (yyz2-c21u08 is out), so the job waits its turn in the lock's queue, up to 15 minutes a round
      ttp lock --timeout 900 $box -- $SSH $box "$put $cmd exit 0"; local rc=$?
      [ $rc = 75 ] && continue
      sent=$((sent + 1)); echo "BOX $name $box" >> $ST
      # an ssh that dropped leaves the job running on the lane: wait for its end before anything else
      local w=0 st; st=$(state $box "$labels" $T)
      while [ $rc = 255 ] && echo "$st" | grep -q ' open$\|^$' && [ $w -lt 20 ]; do w=$((w + 1)); sleep 30; st=$(state $box "$labels" $T); done
      for l in $labels; do fetch $box $T $l; done
      echo "JOB $name on $box rc=$rc: $(echo $st) $(now)"
      if ! echo "$st" | grep -qv ' done$'; then echo "DONE $name $box $(now)" >> $ST; return 0; fi
      continue 2
    done
    sleep 45
  done
  echo "JOB $name: not done after $sent sends and $round rounds $(now)"; return 1
}
A=ex4s-n243-f6-e-s44
# one canvas of the pins pairs: an untimed clip of each arm first, then B (the tree's gate: table pins) and BAL (-b) as
# blocks of seeds 44, 42, 43; the same noise per seed
arms() { local c=$1 o="w$A-c$1,w$A-c$1-b" x s; for x in "" -b; do for s in 44 42 43; do o="$o,ex4s-n243-f6-e-s$s-c$c$x"; done; done; echo $o; }
# the proof of the warm-up change, and the same first-request check at 768x1344 (rung 82688), in one process
job warm 570 fl1661w5 $A-c1536x672,$A,$A-c1536x672-r2,mos-n243-f6-t-s44,$A-c768x1344,$A-c768x1344-r2 t1661-warm.env
# both canvases' pairs in one process: 16 clips
job pins 570 fl1661a5 $(arms 768x1344),$(arms 1536x672) t1661-arms.env
echo "CHAIN_END $(now)"
