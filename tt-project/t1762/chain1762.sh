#!/bin/bash
# chain1762.sh (task 1762): the still-camera text clips st1, st2, st3 on seeds 42 and 43, Flash 10 s (243 frames),
# 1344x768, 6 forwards, on yyz2-c21u08 (lane folder /mnt/raid/smarton/fasth3-c21u08), staged tree 3dba04a274bc, build
# a29b7b89691c: stock (job1762.sh, dense Flash as served) and the arm sol5d1 (job1762c.sh: first forward dense,
# forwards 2-6 sparse, tau 1.25) one after the other in ONE lock hold with a budget of 560 s, the way
# t1739/flashc1739.sh ran them: same plan, same prompts, same noise for both.
# It does only this:
#  1. stage: the kit into the lane's own folder <lane>/t1762 (tasks/, out/, jobs/) under the CPU lock, and the tree
#     <lane>/t1762/tree-3dba04a274bc as a hard-link copy of task 1757's (read there, never written; made only when
#     it is not there). The lane's in/cases.json and the folders of other tasks are not written.
#  2. the device hold: stock, then the arm with the seconds that are left of 560. Before each send: ttp occupancy,
#     fasth3-warm-cover, and on the lane READY and no HOLD. A hold that ends 7, 75 or 255 is sent again (finished
#     clips and caches stay), five sends at most.
#  3. fetch, for both labels, into $D/out/<label>/: the clips (.mp4), their .json records, results.jsonl and the
#     other rows files, run.log. No frames, no noise, no .npy (the link gives about 250 KiB/s).
# No encode, no pairs, no scoring. No reset, no kill by name, no note to anyone: a job that reads like a device that
# did not open or answer stops the chain and $C/STOPPED says so (Quad is told by whoever started the chain).
# Last stdout line, and the one line of $D/CHAIN-DONE (also on a stop): CHAIN1762 DONE rc=<stock rc>/<arm rc>
#   the two codes are the last hold's (0 done, 7 stopped on time or, for the arm, not started in that hold, 6 failed,
#   75 busy, 76 soak, 4 fewer than 32 chips, 3 a file is missing, 255 ssh); `none` = no job gave one.
# Exit: 0 both jobs done and the clips fetched, 5 jobs done and a fetch is not whole (start it again: only the fetch
# runs), 1 stopped (why: $C/STOPPED), 143 a signal.
# Started by: ttp detach chain1762 --idle-ok "<why>" -- bash /home/smarton/fasth3/tt-metal/tt-project/t1762/chain1762.sh
set -u
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; K=$P/t1762
D=/home/smarton/fasth3/data/flash-still; C=$D/chain1762; LOG=$C/chain.log
BOX=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08; X=$T/t1762
TREE=tree-3dba04a274bc; SRC=$T/t1757/$TREE
SERVED=served-3dba04a274bc-a29b7b89691c.env; ARMENV=served-sol5d1-3dba04a274bc-a29b7b89691c.env
FL=t1762fl-served; FA=t1762fa-served
PL=wst1s-n243-f6-t-s42,st1s-n243-f6-t-s42,st1s-n243-f6-t-s43,st2s-n243-f6-t-s42,st2s-n243-f6-t-s43,st3s-n243-f6-t-s42,st3s-n243-f6-t-s43
NT=6   # the plan's timed clips (the first token is the warm-up clip)
KIT="job1762.sh job1762c.sh drive1762.py drive1762c.py cases1762.json"
SSH="ssh -n -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=4"
RSH="ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=4"
cd $R || exit 2
mkdir -p $C $D/joblogs $D/out || exit 2
DEADLINE=$(( $(date +%s) + 6 * 3600 ))
R1=none; R2=none; CUR=

now(){ TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
say(){ echo "$(now) $*" | tee -a $LOG; }
timed(){ python3 -I $P/t1739/tclips.py "$D/out/$1/results.jsonl" | wc -w; }   # the timed clips a label has rows for
whole(){ # whole <label>: 0 when every clip of the plan is here as an .mp4
  local k; for k in ${PL//,/ }; do [ -s $D/out/$1/$1-$k.mp4 ] || return 1; done; return 0
}
fetch(){ # fetch <label> [mp4]: the label's records, rows and logs into $D/out/<label>/; with mp4 also the clips.
  # Only files of the label folder itself: its frames/ and noise/ folders (frame packs, .npy) are not walked.
  local label=$1 n=0; local inc=(--include='*.json' --include='*.jsonl' --include='run.log' --include='ROWS-FAILED' --include='ARM-sol5d1' --include='done' --include='stopped')
  [ "${2:-}" = mp4 ] && inc+=(--include='*.mp4')
  mkdir -p $D/out/$label
  while [ $n -lt 3 ]; do
    nice -n 19 rsync -a --partial --rsync-path="nice -n 19 ionice -c3 rsync" -e "$RSH" "${inc[@]}" --exclude='*' \
      $BOX:$X/out/$label/ $D/out/$label/ >> $LOG 2>&1 && return 0
    n=$((n+1)); sleep 20
  done
  say "fetch $label${2:+ with clips} failed"; return 1
}
finish(){ # finish <exit code> [why the chain stops]: the clips of what ran, then the DONE line (stdout and $D/CHAIN-DONE)
  local ec=$1 why=${2:-} line l
  [ -n "$why" ] && { echo "$why" >> $C/FAILED; echo "$(now) $why" > $C/STOPPED; say "chain stops: $why"; }
  for l in $FL $FA; do [ -s $D/out/$l/results.jsonl ] && fetch $l mp4; done
  say "here: $(ls $D/out/$FL/*.mp4 2>/dev/null | wc -l) stock and $(ls $D/out/$FA/*.mp4 2>/dev/null | wc -l) arm clips in $D/out, timed rows $(timed $FL) and $(timed $FA)"
  line="CHAIN1762 DONE rc=$R1/$R2"
  if [ $ec -eq 0 ]; then
    if whole $FL && whole $FA; then echo "$line" > $C/DONE; else ec=5; say "jobs done but a clip of the plan is not here: start the chain again, only the fetch runs"; fi
  fi
  echo "$line" >> $LOG; echo "$line" > $D/CHAIN-DONE
  echo "$line"; exit $ec
}
on_signal(){ # a signal to the chain: the hold's job is told to stop by its own stop mode (by pid, its own body only)
  trap '' TERM INT HUP
  [ -n "$CUR" ] && timeout 40 $SSH $BOX "$X/job1762.sh stop ${CUR}s; $X/job1762c.sh stop ${CUR}a" >> $LOG 2>&1
  echo "$(now) a signal ended the chain${CUR:+ in hold $CUR (its job was told to stop)}" > $C/STOPPED
  say "chain stops: a signal${CUR:+ in hold $CUR}"
  echo "CHAIN1762 DONE rc=$R1/$R2" > $D/CHAIN-DONE
  echo "CHAIN1762 DONE rc=$R1/$R2"; exit 143
}
job(){ # job <tag> <what ran> <remote command>: one device hold on the lane under its lock; returns the remote exit code
  local tag=$1 what=$2; shift 2; local rc n=0 t0 t1 s
  while :; do   # pre-submit: a live stream on the box (occupancy) or the serving project's warm-cover says not now: stay off
    ttp occupancy $BOX --step test >> $LOG 2>&1; rc=$?
    [ $rc -ne 75 ] && { $P/harness/bin/fasth3-warm-cover $BOX >> $LOG 2>&1 || rc=75; }
    [ $rc -ne 75 ] && break
    n=$((n+1)); [ $n -ge 30 ] && { say "$tag: occupancy or warm-cover said not now for 30 min, step skipped"; return 75; }
    sleep 60
  done
  n=0
  while :; do
    say "$tag start"; t0=$(date +%s)
    ttp lock --timeout 900 $BOX -- $SSH $BOX "$*" >> $D/joblogs/$tag.log 2>&1; rc=$?; t1=$(date +%s)
    if [ $rc -eq 75 ] || [ $rc -eq 255 ]; then
      n=$((n+1)); { [ $n -ge 40 ] || [ $t1 -ge $DEADLINE ]; } && break
      say "$tag: rc $rc (lock busy, lane closed or ssh), try $n"; [ $rc -eq 255 ] && sleep 90; sleep 30; continue
    fi
    break
  done
  s=$(grep -aoE 'end [^ ]+ after [0-9]+ s' $D/joblogs/$tag.log 2>/dev/null | tail -n 1 | grep -oE '[0-9]+ s$' | grep -oE '[0-9]+')
  [ -n "$s" ] || { if [ $rc -eq 75 ] || [ $rc -eq 255 ]; then s=0; else s=$((t1 - t0)); fi; }
  [ "$s" -gt 0 ] && $P/harness/bin/fasth3-box-hours add $BOX 1762 $s "$what ($tag, rc $rc)" >> $C/note.log 2>&1
  say "$tag rc=$rc ($s s on the device)"; return $rc
}
cpujob(){ # cpujob <tag> <remote command>: a CPU-only lane step under the shared lock
  local tag=$1; shift; local rc n=0
  while :; do
    ttp lock --cpu --timeout 900 $BOX -- $SSH $BOX "$*" >> $D/joblogs/$tag.log 2>&1; rc=$?
    if [ $rc -eq 75 ] || [ $rc -eq 255 ]; then n=$((n+1)); [ $n -ge 24 ] && break; say "$tag: rc $rc (lock busy, lane closed or ssh), try $n"; sleep 30; continue; fi
    break
  done
  say "$tag rc=$rc"; return $rc
}
calm(){ # before a timed job: the lane host's 1-minute load under 16 (20 min at most, then the job runs and its rows carry the load)
  local n=0 l
  while [ $n -lt 20 ]; do
    l=$($SSH $BOX "cut -d' ' -f1 /proc/loadavg" 2>/dev/null); l=${l%%.*}
    case $l in ''|*[!0-9]*) return 0 ;; esac
    [ $l -lt 16 ] && return 0
    [ $n -eq 0 ] && say "host load $l on $BOX: waiting for under 16"
    n=$((n+1)); sleep 60
  done
  say "host load still $l after 20 min: the job runs, its rows carry the load"
}
devfail(){ # devfail <tag>: 0 when the job's log reads like a device that did not open or answer
  grep -aqiE 'fewer than 32|failed to open|could not open|open_mesh|unreadable|ARC (core|timeout)|Timed out waiting|device hang|Device .* not found' $D/joblogs/$1.log 2>/dev/null
}

say "chain1762 starts (pid $$)"
if [ -e $C/DONE ]; then say "done before"; cp $C/DONE $D/CHAIN-DONE; cat $C/DONE; exit 0; fi
rm -f $C/STOPPED $D/CHAIN-DONE
trap on_signal TERM INT HUP

# 1. the kit into the lane's own folder t1762, and the tree as a hard-link copy of task 1757's (CPU lock)
if [ ! -e $C/STAGED ]; then
  ST=$(date +%m%d-%H%M%S)
  (cd $K && sha256sum $KIT tasks/$SERVED tasks/$ARMENV) > $C/kit.sha256 2>> $LOG || finish 1 "a file of the kit is missing in $K"
  n=0
  while :; do   # the same pre-submit checks as before a device hold
    ttp occupancy $BOX --step test >> $LOG 2>&1; rc=$?
    [ $rc -ne 75 ] && { $P/harness/bin/fasth3-warm-cover $BOX >> $LOG 2>&1 || rc=75; }
    [ $rc -ne 75 ] && break
    n=$((n+1)); [ $n -ge 30 ] && finish 1 "occupancy or warm-cover said not now for 30 min; nothing staged on $BOX"
    sleep 60
  done
  cpujob stage1-$ST "[ -e $T/READY ] && [ ! -e $T/HOLD ] || exit 75; mkdir -p $X/tasks $X/out $X/jobs && echo MKDIR-OK"
  grep -aq MKDIR-OK $D/joblogs/stage1-$ST.log || finish 1 "the lane is closed (no READY, or HOLD) or $X could not be made on $BOX (see $D/joblogs/stage1-$ST.log)"
  ok=0
  for i in 1 2 3; do
    ttp lock --cpu --timeout 900 $BOX -- rsync -a -e "$RSH" $K/job1762.sh $K/job1762c.sh $K/drive1762.py $K/drive1762c.py $K/cases1762.json $BOX:$X/ >> $D/joblogs/stage-$ST.log 2>&1 &&
    ttp lock --cpu --timeout 900 $BOX -- rsync -a -e "$RSH" $K/tasks/$SERVED $K/tasks/$ARMENV $BOX:$X/tasks/ >> $D/joblogs/stage-$ST.log 2>&1 && { ok=1; break; }
    sleep 60
  done
  [ $ok -eq 1 ] || finish 1 "the kit could not be copied to $BOX:$X (see $D/joblogs/stage-$ST.log)"
  # the tree: made only when it is not there, under another name first so a cut copy never has the tree's name
  cpujob stage2-$ST "cd $X && chmod +x job1762.sh job1762c.sh && { [ -e $TREE ] || { [ -s $SRC/COMMIT ] && cp -al $SRC $TREE.tmp-$ST && mv $TREE.tmp-$ST $TREE; }; } && [ -s $TREE/COMMIT ] && grep -q '^3dba04a274bc' $TREE/COMMIT && [ -s $TREE/pytest.ini ] && [ -d $TREE/models/tt_dit/tests/models/minimax_h3 ] && echo TREE-OK \$(cat $TREE/COMMIT) links \$(stat -c %h $TREE/COMMIT) && sha256sum $KIT tasks/$SERVED tasks/$ARMENV && echo STAGED-OK"
  grep -aq STAGED-OK $D/joblogs/stage2-$ST.log || finish 1 "the kit or the tree $TREE is not whole in $BOX:$X (see $D/joblogs/stage2-$ST.log)"
  grep -aE '^[0-9a-f]{64}  ' $D/joblogs/stage2-$ST.log | cmp -s - $C/kit.sha256 || finish 1 "the staged files are not the kit's by sha256 ($D/joblogs/stage2-$ST.log against $C/kit.sha256)"
  now > $C/STAGED; say "kit staged in $BOX:$X: $(grep -a TREE-OK $D/joblogs/stage2-$ST.log | tail -n 1)"
fi

# 2. the device jobs: stock, then the arm with the seconds that are left, in one lock hold; a hold that ends 7 is sent again
i=0; n6=0
while [ ! -e $C/JOBS_DONE ] && [ $i -lt 5 ]; do i=$((i+1))
  [ "$(date +%s)" -lt $DEADLINE ] || finish 1 "the chain's time (6 h) is over (see $C/RCS)"
  calm; tag=c1762fl$i-$(date +%H%M%S); CUR=$tag
  job $tag "Flash still-camera text, stock and the Sol arm, st1 st2 st3 on seeds 42 43" "[ -e $T/READY ] && [ ! -e $T/HOLD ] || exit 75; t0=\$(date +%s); $X/job1762.sh flash ${tag}s 560 $FL $PL $SERVED flash; r1=\$?; left=\$((560-(\$(date +%s)-t0))); r2=7; if [ \$r1 -eq 0 ] && [ \$left -ge 150 ]; then $X/job1762c.sh flash ${tag}a \$left $FA $PL $ARMENV flash; r2=\$?; fi; echo RC1762 \$r1 \$r2 left \$left; [ \$r1 -ne 0 ] && exit \$r1; exit \$r2"; rc=$?
  CUR=
  rcl=$(grep -a '^RC1762 ' $D/joblogs/$tag.log 2>/dev/null | tail -n 1)
  if [ -n "$rcl" ]; then read -r _ R1 R2 _ <<< "$rcl"; else R1=$rc; R2=none; fi
  echo "$tag stock+arm $rc $rcl" >> $C/RCS
  s1=$(grep -aoE "end ${tag}s after [0-9]+ s" $D/joblogs/$tag.log 2>/dev/null | tail -n 1 | grep -oE '[0-9]+ s$' | grep -oE '[0-9]+')
  if grep -aqE "end ${tag}a after [0-9]+ s" $D/joblogs/$tag.log 2>/dev/null && [ -n "${s1:-}" ] && [ "$s1" -gt 0 ]; then
    $P/harness/bin/fasth3-box-hours add $BOX 1762 $s1 "Flash still-camera text stock (${tag}s, same lock hold as the arm)" >> $C/note.log 2>&1
  fi
  for l in $FL $FA; do   # the small records of a label whose job started here or before
    { grep -aq "start ${tag}[sa] .* label $l," $D/joblogs/$tag.log 2>/dev/null || [ -s $D/out/$l/results.jsonl ]; } && fetch $l
  done
  if [ $rc -eq 4 ] || { [ $rc -ne 0 ] && [ $rc -ne 7 ] && [ $rc -ne 76 ] && [ $rc -ne 75 ] && [ $rc -ne 255 ] && devfail $tag; }; then
    finish 1 "job $tag ended $rc and its log reads like a device that did not open or answer ($(grep -aiE 'fewer than 32|open|unreadable|ARC|Timed out|hang' $D/joblogs/$tag.log | head -n 1 | cut -c1-200)); nothing reset and no note sent from here, Quad is to be told; log $D/joblogs/$tag.log"
  fi
  case $rc in
    0) if [ "$(timed $FL)" -ge $NT ] && [ "$(timed $FA)" -ge $NT ]; then now > $C/JOBS_DONE; else say "$tag: rc 0 but clips are missing, sent again"; fi ;;
    7|75|255) say "$tag: rc $rc, sent again" ;;
    6) n6=$((n6+1)); [ $n6 -ge 2 ] && finish 1 "job $tag failed twice (rc 6): $(tail -n 20 $D/joblogs/$tag.log | grep -aiE 'error|refus|Traceback|FAILED' | head -n 1 | cut -c1-200)" ;;
    *) finish 1 "job $tag ended $rc: $(grep -aiE 'error|refus|Traceback|FAILED|missing|SOAK' $D/joblogs/$tag.log | head -n 1 | cut -c1-200) (log $D/joblogs/$tag.log)" ;;
  esac
done
[ -e $C/JOBS_DONE ] || finish 1 "the Flash jobs did not finish in 5 sends (see $C/RCS)"
[ "$R1" = none ] && { R1=0; R2=0; }   # started again after the jobs were done: only the fetch runs
say "device jobs done: stock $(timed $FL) and arm $(timed $FA) timed clips"

# 3. the clips of both labels, then the DONE line
finish 0
