#!/bin/bash
# task 1420: the coordinator's decision of 04:30 PST 12-07 (the charter reads one render per host): the moment seed 42's
# last forward is kept on yyz2-d30u08, seed 44 leaves yyz2-d35u02 (where it shares the cores of seed 43) and goes on
# alone on yyz2-d30u08 from its kept forwards; seed 43 then has yyz2-d35u02 alone. If seed 44's next forward would be
# kept within 10 minutes, the move waits for it. After the move this job becomes seed 44's watcher on yyz2-d30u08
# (bean/watch1420.sh). Until the move it copies each kept forward of seed 44 through blx04 to yyz2-d30u08 (sha256 equal
# on the three), so the move itself copies one file at most.
# CPUs on yyz2-d30u08: 36-63, the second threads of the cores 4-31 seed 42 has. While seed 42 decodes the two share
# those cores without sharing a logical CPU; once seed 42 has ended seed 44 has the 28 cores alone (off weka's CPUs 1-2).
# A file /home/smarton/fasth3/data/t1420/move-s44.hold (made by a run of task 1420, e.g. when Quad asks for
# yyz2-d30u08) keeps seed 44 paired. Safe to rerun from the start: each step leaves a marker in data/t1420/move-s44/.
# Exit: the watcher's code after the move; 3 seed 42 ended without its last forward; 4 held or no move by the deadline;
# 5 a step failed after seed 44 was stopped (it runs nowhere then: the next run of the task restarts it).
#   ttp detach move-s44 --resumable --idle-ok "waits on CPU renders on two Beanfield boxes" -- bash tt-project/t1420/bean/move1420.sh
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; E=$R/tt-project/t1420; TTP=$R/tt-project/harness/bin/ttp; D=/home/smarton/fasth3/data/t1420
FROM=yyz2-d35u02; TO=yyz2-d30u08; S=44; T=/home/smarton/fasth3-ref1420; M=$D/move-s44; LOG=$D/move-s44.log
CPUS=${CPUS:-36-63}; THREADS=28; PAIRED_BLOCK_S=59
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
pst() { TZ=America/Los_Angeles date +"%H:%M PST %m-%d"; }
field() { echo "$1" | grep -o "$2=[^ ]*" | head -1 | cut -d= -f2; }
rsh() {  # rsh HOST COMMAND: the remote command's own code; 255 after four ssh failures or timeouts
  local t rc
  for t in 1 2 3 4; do
    timeout 120 $SSH "$1" "$2" < /dev/null; rc=$?
    [ $rc = 255 ] || [ $rc = 124 ] || return $rc
    sleep 20
  done
  return 255
}
mkdir -p $M/ref-s$S
[ -e $M/deadline ] || echo $(( $(date +%s) + 4 * 3600 )) > $M/deadline
DEADLINE=$(head -n 1 $M/deadline)

Q42='T=/home/smarton/fasth3-ref1420; i=$(grep -h "\"stage\": \"forward\"" $T/ref-s42/progress.jsonl 2> /dev/null | tail -n 1 | grep -o "\"index\": [0-9]*" | grep -o "[0-9]*$"); echo "idx=${i:-0} done=$([ -e $T/ref-s42/DONE ] && echo 1 || echo 0) rc=$(head -n 1 $T/detach/bean-s42.rc 2> /dev/null | cut -c1-10)"'
Q44='O=/home/smarton/fasth3-ref1420/ref-s44; b=$(grep -h "\"stage\": \"block\"" $O/progress.jsonl 2> /dev/null | tail -n 1); f=$(echo "$b" | grep -o "\"forward\": [0-9]*" | grep -o "[0-9]*$"); k=$(echo "$b" | grep -o "\"block\": [0-9]*" | grep -o "[0-9]*$"); u=$(echo "$b" | grep -o "\"unix\": [0-9]*" | grep -o "[0-9]*$"); n=$(find $O -maxdepth 1 -name "forward[0-9][0-9].pt" -mmin +0.3 | wc -l); p=$(head -n 1 $O/pid 2> /dev/null); echo "fwd=${f:-0} blk=${k:-0} age=$(( $(date +%s) - ${u:-0} )) kept=$n alive=$([ -n "$p" ] && [ -d /proc/$p ] && echo 1 || echo 0)"'
# Seed 44's render on yyz2-d35u02 is ended by its own process group: the pid the job wrote, checked to be that render.
QSTOP='T=/home/smarton/fasth3-ref1420; p=$(head -n 1 $T/ref-s44/pid 2> /dev/null); g=$(head -n 1 $T/detach/bean-s44.pid 2> /dev/null); [ -n "$p" ] && [ -n "$g" ] || { echo "no pid on record"; exit 3; }; [ -d /proc/$p ] || { echo "gone already (pid $p)"; exit 0; }; tr "\0" " " < /proc/$p/cmdline | grep -q "ref1420.py.*ref-s44" || { echo "pid $p is not the render of seed 44"; exit 3; }; [ "$(ps -o pgid= -p $p | tr -d " ")" = "$g" ] || { echo "the group of pid $p is not $g"; exit 3; }; kill -- -$g; for i in $(seq 30); do [ -d /proc/$p ] || break; sleep 2; done; [ -d /proc/$p ] && { kill -9 -- -$g; sleep 5; }; [ -d /proc/$p ] && { echo "pid $p still runs"; exit 4; }; echo "stopped pid $p (group $g)"'

prestage() {  # the start noise from blx04 and the text state (the same file for every seed) into the new folder
  [ -e $M/prestage.ok ] && return 0
  rsh $TO "test -e $T/setup.ok && mkdir -p $T/noise-s$S $T/ref-s$S" || return 1
  timeout 600 rsync -a -e "$SSH" $D/noise-s$S/audio.pt $D/noise-s$S/condition.pt $D/noise-s$S/noise.json $D/noise-s$S/video.pt \
    "$TO:$T/noise-s$S/" < /dev/null || return 1
  grep ' ./noise-s' $D/stage-bean/yyz2-d35u02-s44.sha256 > $M/noise.sha256 || return 1
  timeout 120 $SSH $TO "cd $T && sha256sum -c --quiet" < $M/noise.sha256 || return 1
  local a b
  a=$(rsh $FROM "sha256sum $T/ref-s$S/text-state.pt | cut -c1-64") || return 1
  b=$(rsh $TO "cp -n $T/ref-s42/text-state.pt $T/ref-s$S/text-state.pt && sha256sum $T/ref-s$S/text-state.pt | cut -c1-64") || return 1
  [ -n "$a" ] && [ "$a" = "$b" ] || { say "text-state.pt differs: $FROM ${a:0:16} $TO ${b:0:16}"; return 1; }
  touch $M/prestage.ok; say "prestage ok on $TO: start noise of seed $S (4 files, sha256 equal blx04's) and text-state.pt (${a:0:16})"
}
sync_fwd() {  # every kept forward of seed 44: FROM -> blx04 -> TO, sha256 equal on the three
  local list f a b c
  list=$(rsh $FROM "find $T/ref-s$S -maxdepth 1 -name 'forward[0-9][0-9].pt' -mmin +0.3 -printf '%f\n' | sort") || return 1
  for f in $list; do
    [ -e $M/ok-$f ] && continue
    timeout 900 rsync -a --partial -e "$SSH" "$FROM:$T/ref-s$S/$f" $M/ref-s$S/ < /dev/null || return 1
    timeout 900 rsync -a --partial -e "$SSH" $M/ref-s$S/$f "$TO:$T/ref-s$S/" < /dev/null || return 1
    a=$(rsh $FROM "sha256sum $T/ref-s$S/$f | cut -c1-64") || return 1
    b=$(sha256sum $M/ref-s$S/$f | cut -c1-64)
    c=$(rsh $TO "sha256sum $T/ref-s$S/$f | cut -c1-64") || return 1
    [ -n "$a" ] && [ "$a" = "$b" ] && [ "$b" = "$c" ] || { say "sha256 of $f differs: $FROM ${a:0:16} blx04 ${b:0:16} $TO ${c:0:16}"; return 1; }
    echo "$a  $f" >> $M/forwards.sha256; touch $M/ok-$f; say "kept $f of seed $S copied to $TO (sha256 ${a:0:16}, equal on $FROM, blx04 and $TO)"
  done
  return 0
}
fail5() { say "FAILED after the stop: $1"; "$TTP" note "t1420: the move of seed 44 from $FROM to $TO failed at $(pst) after its render was stopped: $1. Seed 44 runs nowhere; its kept forwards are on $FROM and in $M/ref-s$S. The next run of task 1420 restarts it (log $LOG)." > /dev/null 2>&1; exit 5; }

if [ ! -e $M/moved ]; then
  say "mover starts: seed $S goes from $FROM to $TO (CPUs $CPUS) when seed 42's last forward is kept there"
  bad=0
  while :; do
    [ -e $D/move-s44.hold ] && { say "held by $D/move-s44.hold: seed 44 stays paired on $FROM"; exit 4; }
    prestage || say "prestage not done yet"
    [ -e $M/prestage.ok ] && { sync_fwd || say "the forward copy failed this round"; }
    s42=$(rsh $TO "$Q42") || { sleep 60; continue; }
    idx=$(field "$s42" idx); idx=${idx:-0}
    { [ "$idx" -ge 8 ] || [ "$(field "$s42" done)" = 1 ]; } && [ -e $M/prestage.ok ] && break
    if [ -n "$(field "$s42" rc)" ] && [ "$idx" -lt 8 ]; then
      bad=$((bad + 1)); [ $bad -ge 2 ] && { say "seed 42's job on $TO ended ($s42) without its last forward: no move"; exit 3; }
    fi
    [ "$(date +%s)" -ge "$DEADLINE" ] && { say "no move by the deadline ($s42)"; "$TTP" note "t1420: seed 42's last forward was not kept on $TO by $(pst) ($s42): seed 44 stays on $FROM, no move." > /dev/null 2>&1; exit 4; }
    sleep 45
  done
  say "trigger: seed 42 on $TO: $s42"
  [ -e $M/trigger ] || date +%s > $M/trigger
  s44=$(rsh $FROM "$Q44") || s44=""
  say "seed 44 on $FROM at the trigger: $s44"
  f=$(field "$s44" fwd); k=$(field "$s44" blk); age=$(field "$s44" age); kept=$(field "$s44" kept)
  if [ "$(field "$s44" alive)" = 1 ] && [ -n "$f" ] && [ "${kept:-0}" -lt "${f:-0}" ]; then
    left=$(( (50 - ${k:-0}) * PAIRED_BLOCK_S - ${age:-0} ))
    if [ $left -le 600 ]; then
      say "forward $f of seed 44 is about $left s from being kept: the move waits for it (16 min at most)"
      for i in $(seq 48); do
        sleep 20; s44=$(rsh $FROM "$Q44") || continue
        [ "$(field "$s44" kept)" -ge "$f" ] && break
        [ "$(field "$s44" alive)" = 1 ] || break
      done
      say "after the wait: $s44"
    fi
  fi
  "$TTP" detach --stop $R/tt-project/state/runs/5165/beanw3-s44.rc --why "task 1420, coordinator's decision of 04:30 PST 12-07: seed 44 moves from $FROM to $TO; its watcher there is this run's move-s44" >> "$LOG" 2>&1
  out=$(rsh $FROM "$QSTOP"); rc=$?
  say "stop of seed 44 on $FROM: rc $rc: $out"
  [ $rc = 0 ] || { "$TTP" note "t1420: seed 44's render on $FROM was not stopped at $(pst) (rc $rc: $out): no move, it stays where it is; its watcher beanw3-s44 was stopped (log $LOG)." > /dev/null 2>&1; exit 4; }
  date +%s > $M/stopped
  ok=0; for try in 1 2 3 4 5; do sync_fwd && { ok=1; break; }; sleep 30; done
  [ $ok = 1 ] || fail5 "the kept forwards were not copied to $TO"
  nf=$(rsh $FROM "find $T/ref-s$S -maxdepth 1 -name 'forward[0-9][0-9].pt' | wc -l"); nt=$(rsh $TO "find $T/ref-s$S -maxdepth 1 -name 'forward[0-9][0-9].pt' | wc -l")
  [ -n "$nf" ] && [ "$nf" = "$nt" ] && [ "$nf" = "$(ls $M/ok-forward*.pt 2> /dev/null | wc -l)" ] || fail5 "forward files: $nf on $FROM, $nt on $TO"
  if rsh $TO "p=\$(head -n 1 $T/ref-s$S/pid 2> /dev/null); [ -n \"\$p\" ] && [ -d /proc/\$p ]"; then
    say "a render of seed $S already runs on $TO: not started again"
  else
    "$TTP" detach --remote $TO --dir $T/detach bean-s$S -- env CPUS=$CPUS THREADS=$THREADS bash $T/bin/job1420.sh $S >> "$LOG" 2>&1 \
      || fail5 "ttp detach --remote $TO did not start the render (rc $?)"
  fi
  back=""; for i in $(seq 20); do
    sleep 15
    back=$(rsh $TO "grep -c 'read back from' $T/ref-s$S/run.log 2> /dev/null; grep -h -m 3 -E 'differs|Traceback|Error|refused|STOP' $T/ref-s$S/run.log $T/detach/bean-s$S.log 2> /dev/null | cut -c1-200") || continue
    [ "$(echo "$back" | head -n 1)" = "$nf" ] && break
    echo "$back" | tail -n +2 | grep -q . && break
  done
  say "start on $TO: $nf forward files there; read back: $(echo "$back" | tr '\n' ' ')"
  touch $M/moved
  now=$(pst); lost=$(field "$s44" blk)
  "$TTP" note "t1420: seed 44 moved at $now, as the coordinator decided at 04:30 PST: its render on $FROM was stopped by its process group ($out) once seed 42's last forward was kept on $TO ($s42); its $nf kept forwards went through blx04 to $TO (sha256 equal on the three, $M/forwards.sha256) and it goes on there with 28 threads on CPUs $CPUS (the second threads of cores 4-31: no logical CPU shared with seed 42's decode, the 28 cores alone once that ends). Read back on $TO: $(echo "$back" | head -n 1) of $nf forwards$(echo "$back" | tail -n +2 | grep -q . && echo "; log lines: $(echo "$back" | tail -n +2 | tr '\n' '|' | cut -c1-300)"). Lost: the part of forward $((nf + 1)) done on $FROM (block ${lost:-0} of 50 at the last read). Seed 43 has $FROM alone now." > /dev/null 2>&1
  "$TTP" obligation progress o569 "seed 44's CPU reference moved from $FROM to $TO at $now with $nf kept forwards (sha256 equal); seed 43 alone on $FROM" --task 1420 > /dev/null 2>&1
  "$TTP" note --to Quad "FastH3 task 1420, for your record (nothing asked): since $now yyz2-d30u08 carries seed 42's decode and then seed 44's CPU render (one python process each, host CPU only, no device access) and yyz2-d35u02 carries seed 43's render alone; both folders are removed when the renders are fetched, by 15:00 PST 12-07 as said. [Authored by AI]" > /dev/null 2>&1
  "$TTP" machines change edit 7757 --what "task 1420: CPU-only reference renders of the authors' HyperFlow code (order o569, message id 3618): files under /home/smarton/fasth3-ref1420 (about 80 GB); seed 42 on CPUs 4-31 until its decode ends, and since $now seed 44 (moved from yyz2-d35u02) on CPUs 36-63, 28 threads, about 150 GB memory each; no device access" > /dev/null 2>&1
  "$TTP" machines change edit 7758 --what "task 1420: CPU-only reference render of the authors' HyperFlow code (order o569, message id 3618): files under /home/smarton/fasth3-ref1420 (about 80 GB); since $now one python process (seed 43, CPUs 4-31, 28 threads, about 150 GB memory; seed 44 moved to yyz2-d30u08); no device access" > /dev/null 2>&1
fi
say "the move is done: this job is seed 44's watcher on $TO from here"
exec env PROG=1 CPUS=$CPUS bash $E/bean/watch1420.sh $TO $S
