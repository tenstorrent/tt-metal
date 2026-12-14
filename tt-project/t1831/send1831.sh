#!/bin/bash
# t1831 sender (from tt-project/t1818/send1818.sh): device jobs on yyz2-d35u02, one arm per job, each sent through the
# box's broker (tt-device-mcp run-bg, preemptable, -t 600) while the shared box lock is held; the lock is released
# between jobs. LightX2V, reference sheet + anchored start picture as it is, seeds 42-44, 8 forwards. No reset, no
# sudo, nothing outside our own folder on the box ($Q) but reads of the lane's build, venv, models and cache.
# An arm's first job builds its device weights and may give no clip: a job that ends with state 7 is sent again and
# goes on from its `done` files (at most 3 sends an arm). State 3, 4 or 6 ends the chain (no retry of a failed run).
# Order: e6, s7 always; v11, then ep, only while no arm before kept the level on 3 of 3 by the numbers (an arm that
# did waits for the look read, which a person-like read of the frames gives, not this script).
# Use: send1831.sh chain [arm ...]
#      send1831.sh _job <arm> <n>    (the part that runs while the lock is held)
set -u
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; C=$P/t1831; TTP=$P/harness/bin/ttp
BOX=yyz2-d35u02; T=/mnt/raid/smarton/fasth3-d35u02; Q=/mnt/raid/smarton/fasth3-t1831
D=/home/smarton/fasth3/data/ref-8step-arms; J=$D/jobs; OUT=$D/out
BUDGET=570
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
LUMA="luma lines are read on raw clips; the serving host corrects them for users"
say() { echo "[send1831] $(TZ=America/Los_Angeles date '+%F %H:%M:%S PST') $*"; }
armname() {
  case $1 in
  e6) echo "8-step v1.0 file, strength 1.0, shifts 6 / 3" ;;
  s7) echo "8-step v1.0 file, strength 0.7, shifts 12 / 3" ;;
  v11) echo "8-step v1.1 file, strength 1.0, shifts 12 / 3" ;;
  ep) echo "8-step v1.0 file, strength 1.0, shifts 12 / 3, the lightx2v-ref sparse values forced (H3_SOL_ATTN=1)" ;;
  esac
}

room() { # on the box: room for the arm's device weights with 42 GB left free; only our own (non-link) entries go
  $SSH $BOX bash -s "$1" <<'EOS'
ARM=$1; M=/mnt/raid/smarton/fasth3-t1831/cache/dit/minimax-h3
case $ARM in e6 | ep) PAT='*8step_v1.0_768p*_x1.0*' ;; s7) PAT='*8step_v1.0_768p*_x0.7*' ;; v11) PAT='*8step_v1.1_768p*_x1.0*' ;; *) exit 3 ;; esac
free() { df -BG --output=avail /mnt/raid | tail -n 1 | tr -dc 0-9; }
own() { for d in $M/transformer*; do [ -d "$d" ] && [ ! -L "$d" ] && echo "$d"; done; }
for d in $M/.*.staging-*; do # what a cut build of ours left (a build is kept only whole); no job of ours runs now
  [ -d "$d" ] && [ ! -L "$d" ] && case $d in /mnt/raid/smarton/fasth3-t1831/cache/dit/minimax-h3/.*.staging-*) echo "ROOM removes a cut build's leftover $(basename $d | cut -c1-90)"; rm -rf "$d" ;; esac
done
mine=$(own | while read -r d; do case $(basename $d) in $PAT) echo $d ;; esac; done | head -n 1)
if [ -n "$mine" ]; then echo "ROOM arm $ARM: its entry is there ($(basename $mine | cut -c1-90)), free $(free)G"; exit 0; fi
one=$(own | head -n 1); need=65; [ -z "$one" ] || need=$(($(timeout 120 du -s -BG $one | cut -f1 | tr -dc 0-9) + 5))
for pat in '*_x0.7*' '*8step_v1.1_768p*' '*'; do
  [ $(free) -ge $((need + 42)) ] && break
  own | while read -r d; do
    case $(basename $d) in $pat)
      [ $(free) -ge $((need + 42)) ] || { case $d in /mnt/raid/smarton/fasth3-t1831/cache/dit/minimax-h3/transformer*) echo "ROOM removes our own $(basename $d | cut -c1-90)"; rm -rf "$d" ;; esac; } ;;
    esac
  done
done
echo "ROOM arm $ARM: need ${need}G + 42G, free $(free)G"
[ $(free) -ge $((need + 42)) ]
EOS
}

job() {
  ARM=$1; JT=t1831-$1-$2
  date +%s > $J/$JT.held
  [ "$($SSH $BOX hostname -s 2> /dev/null)" = bh-glx-803-d35u02 ] || { say "the box did not answer"; exit 75; }
  bash $C/setup1831.sh > $J/$JT.setup 2>&1 || { say "setup failed: $(tail -n 2 $J/$JT.setup | tr '\n' ' ' | cut -c1-200)"; exit 3; }
  grep -q INPUTS-EQUAL-TO-BLX04 $J/$JT.setup || { say "the inputs on the box are not blx04's: nothing started"; exit 3; }
  room $ARM > $J/$JT.room 2>&1; rrc=$?; say "$(tail -n 1 $J/$JT.room | cut -c1-200)"
  [ $rrc = 0 ] || { say "no room for the device weights of arm $ARM with 42 GB left free: nothing started"; exit 3; }
  $SSH $BOX "rm -f $Q/jobs/job-$JT.rc; cd $Q/cwd && tt-device-mcp run-bg -w $Q/cwd -e $Q/job.env -t 600 --preemptable 'bash $Q/job1831.sh $ARM $BUDGET $JT'" > $J/$JT.submit 2>&1
  ID=$(grep -o -E "Job [0-9]+" $J/$JT.submit | head -n 1 | awk '{print $2}')
  [ -n "$ID" ] || { say "the broker took no job: $(tr '\n' ' ' < $J/$JT.submit | cut -c1-240)"; exit 75; }
  echo "$JT broker job $ID $(grep -o -E 'Log: .*' $J/$JT.submit | head -n 1)" >> $C/state-jobs.txt
  say "job $JT is broker job $ID on the box"
  [ -e $C/JOB-$ARM.noted ] || $TTP note "JOB lightx2v 8-step arms: $(TZ=America/Los_Angeles date +%H:%M) PST on yyz2-d35u02 through its broker (job $ID), arm $ARM ($(armname $ARM); sheet + start picture as it is, seeds 42-44, at most 600 s a job; the first job of an arm builds its device weights)" > /dev/null 2>&1
  date > $C/JOB-$ARM.noted
  rc=""; t1=$(date +%s)
  while [ $(($(date +%s) - t1)) -lt $((BUDGET + 150)) ]; do
    sleep 15 &
    wait $!
    rc=$($SSH $BOX cat $Q/jobs/job-$JT.rc 2> /dev/null) && [ -n "$rc" ] && break
    rc=""
  done
  if [ -z "$rc" ]; then # no state in time: stay in the lock until the broker says the job is over
    for i in $(seq 1 40); do
      $SSH $BOX "tt-device-mcp status -j $ID" > $J/$JT.status 2>&1
      grep -q -i -E "^Status: *(completed|failed|killed|cancel|timeout|preempt)" $J/$JT.status && break
      sleep 15 &
      wait $!
    done
    rc=$($SSH $BOX cat $Q/jobs/job-$JT.rc 2> /dev/null)
  fi
  sleep 5 &
  wait $!
  $SSH $BOX "tt-device-mcp status -j $ID" > $J/$JT.status 2>&1
  for i in 1 2 3; do rsync -a --timeout=120 -e "$SSH" $BOX:$Q/jobs/job-$JT.log $J/$JT.log && break; sleep 10 & wait $!; done
  for i in 1 2 3; do rsync -a -z --timeout=300 --exclude frames.yuv -e "$SSH" $BOX:$Q/out/ $OUT/ && break; sleep 10 & wait $!; done
  secs=$(grep -o -E "job1831 run rc [0-9]+ after [0-9]+ s" $J/$JT.log 2> /dev/null | tail -n 1 | awk '{print $6}')
  load=$(grep -o -E "after [0-9]+ s load [0-9.]+" $J/$JT.log 2> /dev/null | tail -n 1 | awk '{print $5}')
  echo "${rc:-none} ${secs:-0} ${load:-?} $ID" > $J/$JT.res
  say "job $JT (broker job $ID) over: state ${rc:-none}, ${secs:-?} s, box load1 ${load:-?}, broker: $(grep -i -E '^(Status|Exit):' $J/$JT.status | tr '\n' ' ' | cut -c1-80)"
  exit 0
}

middles() { # prints "<n kept> <n clips> | s42 M, s43 M, s44 M" for an arm
  python3 - "$OUT/$1/results.jsonl" <<'PY'
import json, sys
out, kept = [], 0
try:
    for line in open(sys.argv[1]):
        r = json.loads(line)
        if r.get("kind") == "clip" and r.get("level"):
            lv = r["level"]
            m = sum(lv[60:181]) / 121
            kept += abs(m - 128.5) <= 20
            out.append(f"s{r['seed']} {m:.1f}")
except OSError:
    pass
print(kept, len(out), "|", ", ".join(out) or "no clip")
PY
}

one_arm() { # sends an arm's jobs; returns 0 when the arm's clips are done, else the state that ended it
  ARM=$1; jrc=""
  for n in 1 2 3; do
    JT=t1831-$ARM-$n; rc=75; w0=$(date +%s)
    [ ! -e $J/$JT.res ] || mv $J/$JT.res $J/$JT.res.old
    for try in $(seq 1 90); do
      bash $P/t1731/gate1731.sh > $J/$JT.gate 2>&1; rc=$?; [ $rc = 0 ] || rc=75
      if [ $rc = 0 ]; then timeout 40 $TTP occupancy $BOX --step test > $J/$JT.occ 2>&1; rc=$?; [ $rc = 0 ] || rc=75; fi
      if [ $rc = 0 ]; then
        say "lock before the submit of $JT: $($TTP lock --probe --json $BOX 2>&1 | tr -d '\n' | cut -c1-200)"
        $TTP lock --timeout 1800 $BOX -- bash $C/send1831.sh _job $ARM $n; rc=$?
      fi
      [ $rc = 75 ] || break
      waited=$((($(date +%s) - w0) / 60))
      say "$JT try $try: the box is not free (rc 75), $waited min so far"
      if [ $waited -ge 15 ] && [ ! -e $C/WAIT.noted ]; then
        $TTP note "WAIT lightx2v 8-step arms: $waited minutes at yyz2-d35u02 ($($TTP lock --probe --json $BOX 2>&1 | tr -d '\n' | cut -c1-160))" > /dev/null 2>&1; date > $C/WAIT.noted
      fi
      sleep 60 &
      wait $!
    done
    [ -e $J/$JT.res ] || { say "END: no job ran for arm $ARM (rc $rc)"; return $([ $rc = 75 ] && echo 75 || echo 6); }
    read -r jrc secs load id < $J/$JT.res
    [ "${secs:-0}" -gt 0 ] 2> /dev/null && $P/harness/bin/fasth3-box-hours add $BOX 1831 $secs \
      "LightX2V reference sheet + anchored start picture, arm $ARM ($(armname $ARM)), seeds 42-44, tree b5fe2096ada7, broker job $id ($JT), state $jrc, box load1 $load, host process on CPUs 0-7,56-63" > /dev/null 2>&1
    grep -E "T1831 (ROW|LEVEL|loaded|stops|FAILED)|job1831 run rc|job1831: |job1831 state|own cache entry|turbo adapter|CHIPS|chips held" $J/$JT.log | cut -c1-500
    say "arm $ARM send $n: state $jrc"
    [ "$jrc" = 7 ] || break
  done
  m=$(middles $ARM)
  [ -e $C/FIRST-$ARM.noted ] || $TTP note "FIRST lightx2v 8-step arms: arm $ARM ($(armname $ARM)) middles ${m#*| } against the picture's 128.5 (arm a: s42 67.5, s43 83.2, s44 78.7; arm e: 120.3, 119.8, 122.3), last job state $jrc; the look read follows; $LUMA" > /dev/null 2>&1
  date > $C/FIRST-$ARM.noted
  say "arm $ARM middles: $m"
  echo "$ARM $jrc $m" >> $C/state-arms.txt
  [ "$jrc" = 0 ] && return 0
  [ "$jrc" = 7 ] && return 7
  return ${jrc:-6}
}

chain() {
  mkdir -p $J $OUT
  shift
  ARMS=${*:-e6 s7 v11 ep}; auto=1; [ $# -gt 0 ] && auto=0
  kept=0; i=0
  for ARM in $ARMS; do
    i=$((i + 1))
    if [ $auto = 1 ] && [ $i -gt 2 ] && [ $kept = 1 ]; then
      say "END: an arm kept the level on 3 of 3 by the numbers: arm $ARM waits for the look read"; exit 0
    fi
    one_arm $ARM; a=$?
    [ $a = 0 ] || { say "END: arm $ARM ended with state $a: the chain stops here"; exit $a; }
    set -- $(middles $ARM); [ "$1" = 3 ] && [ "$2" = 3 ] && kept=1
  done
  say "END chain over"
  exit 0
}

case ${1:-} in
chain) chain "$@" ;;
_job) job "$2" "$3" ;;
*) echo "use: send1831.sh chain [arm ...]"; exit 2 ;;
esac
