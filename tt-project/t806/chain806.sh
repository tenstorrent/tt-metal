#!/bin/bash
# t806 chain (runs here, detached: `ttp detach --idle-ok ... --step none chain806`; it touches no device of blx04).
# Every mechanical step of the profile resubmit, model-free: wait for the project's shared exabox connection and the
# exabox lock, submit once (resubmit.sh), wait for the run to end (wait806b.sh), fetch it and write FF up's zone table
# (read806.sh). The task's wake only reads the table and judges it. It opens no ssh connection of its own: every
# exabox call goes through tt-project/exabox/submit.sh over harness/bin/fasth3-exabox-conn (msg #1120).
# State in /home/smarton/fasth3/data/t806: run.txt (the submitted run: a relaunch adopts it, never a second submit),
# submit.started without run.txt (a submit was cut midway: read submit.log before clearing it), chain.log,
# table-after.md (the result).
# Exit 0 = table-after.md is written; 3 = the submit needs a look; 4 = no run recorded; 5 = the run ended without a
# table (the reason is in chain.log); 6 = the connection, the submit or the run did not come in time.
R=/home/smarton/fasth3/tt-metal; D=$R/tt-project/t806; O=/home/smarton/fasth3/data/t806; X=/home/smarton/fasth3/data/exabox
T=$R/tt-project/harness/bin/ttp; L=$O/chain.log
mkdir -p $O; cd $R || exit 3
say() { echo "[chain806 $(TZ=America/Los_Angeles date '+%m-%d %H:%M') PST] $*" | tee -a $L; }
fail() {  # <exit code> <why>
  say "stopped: $2"
  $T note "t806 chain stopped before the profile table: $2 (log $L)" > /dev/null 2>&1 || true
  $T progress report failure --key t806-profile "$2" > /dev/null 2>&1 || true
  exit $1
}
# 1. submit, once the shared connection is up, the wrapper uses it and the exabox lock is ours
end=$(( $(date +%s) + ${T806_WAIT_S:-43200} )); tries=0; prev=
until [ -s $O/run.txt ]; do
  [ ! -e $O/submit.started ] || fail 3 "a submit started and recorded no run: read $O/submit.log"
  [ "$(date +%s)" -lt $end ] || fail 6 "no submit within $(( ${T806_WAIT_S:-43200} / 3600 )) h: $prev"
  bash $D/resubmit.sh > $O/resubmit.last 2>&1; rc=$?
  why=$(tail -n 1 $O/resubmit.last)
  case $rc in
    0) cat $O/resubmit.last >> $L; break;;
    1) if [ "$why" != "$prev" ]; then
         say "not submitted yet: $why"; $T progress report refusal --key t806-profile "$why" > /dev/null 2>&1 || true
       fi
       case $why in *"shared connection yet"*)
         ! $T task FastH3 show 818 2> /dev/null | sed -n 2p | grep -q 'status: done' ||
           fail 3 "task #818 is done and tt-project/exabox/submit.sh still does not name the shared connection: check how it connects, then relaunch";;
       esac;;
    2) cat $O/resubmit.last >> $L; tries=$((tries + 1))
       [ $tries -lt 6 ] || fail 6 "6 submits stopped in the wrapper before queueing: see $O/submit.log";;
    *) cat $O/resubmit.last >> $L; fail 3 "resubmit.sh rc $rc: $why";;
  esac
  prev=$why; sleep 180
done
run=$(cat $O/run.txt 2>/dev/null); [ -n "$run" ] || fail 4 "no run recorded in $O/run.txt"
say "run $run: waiting for it to end"
# 2. wait for the run (its jobs end by themselves on the cluster; a dropped connection only delays the read)
end=$(( $(date +%s) + ${T806_RUN_S:-28800} ))
while :; do
  bash $D/wait806b.sh > $O/status.txt 2>&1; rc=$?
  [ $rc != 0 ] || break
  [ $rc != 2 ] || fail 4 "wait806b.sh found no recorded run"
  [ "$(date +%s)" -lt $end ] || fail 6 "run $run did not end within $(( ${T806_RUN_S:-28800} / 3600 )) h of the submit: $(tail -n 1 $O/status.txt)"
  sleep 120
done
say "run $run ended: fetching"
# 3. fetch and table; a fetch that brought no run folder (lock busy, connection down) is tried again, a fetched run
# without a table is a result to read
for i in 1 2 3 4 5 6 7 8; do
  bash $D/read806.sh > $O/read.log 2>&1; rc=$?
  [ $rc != 0 ] || break
  [ ! -e $X/$run/run.rc ] || break
  say "fetch try $i brought no run folder: $(tail -n 1 $O/fetch.log 2>/dev/null)"; sleep 180
done
cat $O/read.log >> $L
[ $rc = 0 ] && [ -s $O/table-after.md ] || fail 5 "run $run ended without a zone table: $(grep -h 'no table\|T791_EXIT\|TT_THROW' $O/read.log | tail -n 2 | cut -c1-200 | tr '\n' ' ')"
jobs=$(ls $X/$run/job-*.out 2>/dev/null | sed 's/.*job-//; s/\.out//' | paste -sd,)
node=$(ls $X/$run/node-*.txt 2>/dev/null | sed 's/.*node-//; s/\.txt//' | paste -sd+)
nozone=$(grep -h 'the same, ms per step' $O/table-after.md | head -n 1 | cut -c1-160)
say "table written: $O/table-after.md (jobs $jobs on $node)"
$T note "t806: FF up zone profile read: exabox run $run, Slurm jobs $jobs on $node; $nozone; table $O/table-after.md, the wake applies the 20 ms per step rule" > /dev/null 2>&1 || true
$T progress report result --key t806-profile "run $run ended with a zone table (jobs $jobs on $node)" > /dev/null 2>&1 || true
exit 0
