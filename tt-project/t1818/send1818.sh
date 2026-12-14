#!/bin/bash
# t1818 sender: two device jobs on yyz2-d30u08, one arm each (LightX2V, reference sheet + anchored start picture as it
# is, seeds 42-44: arm e = the ref2v 8-step adapter at 8 forwards, arm w = the ref2v 4-step adapter at strength 0.7),
# each a direct run under the box lock (from tt-project/t1810/send1810.sh). No reset, no sudo, nothing outside our
# folder on the box; the tip's tree is already staged there (task 1786). The job runs detached on the box. The lock is
# released between the two jobs. A job that ends with 7 (its budget ran out at a clip boundary) is sent once more and
# goes on from its `done` files.
# The box goes to another project's 12 h run after 20:40 PST: a job is sent only while it can end by then; else one
# HELD note and nothing sent. The lock is taken in arrival order; while another job waits at it, ours stays out.
# The lock is taken in arrival order (ttp lock queues): ours joins the line and takes its turn.
# Use: send1818.sh chain
#      send1818.sh _job <arm> <n>    (the part that runs while the lock is held)
set -u
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; C=$P/t1818; TTP=$P/harness/bin/ttp
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1818; W=$T/tree-b5fe2096ada7
D=/home/smarton/fasth3/data/ref-cells-base; IN=$D/in-novel; J=$D/jobs; OUT=$D/out/carry-lx
BUDGET=540
ADE=$T/models/lightx2v-h3-turbo/minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors
END_BY=1797223200 # 2026-12-13 20:40:00 PST: the job must have ended by then
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
LUMA="luma lines are read on raw clips; the serving host corrects them for users"
say() { echo "[send1818] $(TZ=America/Los_Angeles date '+%F %H:%M:%S PST') $*"; }
intime() { [ $(($(date +%s) + BUDGET + ${1:-45})) -le $END_BY ]; }
held() {
  say "HELD: $1"
  [ -e $C/HELD.noted ] || $TTP note "HELD lightx2v level-carry: $1" > /dev/null 2>&1
  date > $C/HELD.noted
}
armname() { [ "$1" = e ] && echo "the ref2v 8-step adapter at 8 forwards" || echo "the ref2v 4-step adapter at strength 0.7, 4 forwards"; }

job() {
  ARM=$1; JT=t1818-$1-$2
  date +%s > $J/$JT.held
  intime 20 || { say "too late inside the lock: a $BUDGET s job would not end by 20:40 PST"; exit 9; }
  [ "$($SSH $BOX hostname -s 2> /dev/null)" = bh-glx-803-d30u08 ] || { say "the box did not answer"; exit 75; }
  $SSH $BOX test -e $W/COMMIT || { say "the tip's tree is not on the box"; exit 3; }
  $SSH $BOX "mkdir -p $Q/in $Q/out $T/jobs" || exit 75
  rsync -a --timeout=120 -e "$SSH" $IN/ $BOX:$Q/in/ && rsync -a --timeout=60 -e "$SSH" $C/drive1818.py $C/job1818.sh $BOX:$Q/ ||
    { say "copy of inputs or scripts failed"; exit 3; }
  $SSH $BOX "cd $Q/in && sha256sum first.png last.png prompt.txt sheet.png > $Q/in.sha256 && (cd $T/t1810/in && sha256sum first.png last.png prompt.txt sheet.png) > $Q/in1810.sha256; cmp -s $Q/in.sha256 $Q/in1810.sha256 && echo INPUTS-EQUAL-TO-T1810 || echo INPUTS-DIFFER" > $J/$JT.inputs 2>&1
  say "inputs against task 1810's on the box: $(cat $J/$JT.inputs)"
  grep -q INPUTS-EQUAL-TO-T1810 $J/$JT.inputs || { say "the inputs are not task 1810's: nothing started"; exit 3; }
  $SSH $BOX ": > $T/jobs/job-$JT.rc; setsid nohup bash -c 'bash $Q/job1818.sh $ARM $BUDGET > $T/jobs/job-$JT.log 2>&1; echo \$? > $T/jobs/job-$JT.rc' < /dev/null > /dev/null 2>&1 &"
  say "job $JT started on the box"
  [ -e $C/JOB-$ARM.noted ] || $TTP note "JOB lightx2v level-carry: $(TZ=America/Los_Angeles date +%H:%M) PST on yyz2-d30u08, arm $ARM ($(armname $ARM); sheet + start picture as it is, seeds 42-44, at most $BUDGET s; one arm per job, each arm builds its device weights first)" > /dev/null 2>&1
  date > $C/JOB-$ARM.noted
  rc=""; t1=$(date +%s)
  while [ $(($(date +%s) - t1)) -lt $((BUDGET + 120)) ]; do
    sleep 15 & wait $!
    rc=$($SSH $BOX cat $T/jobs/job-$JT.rc 2> /dev/null) && [ -n "$rc" ] && break
    rc=""
  done
  if [ -z "$rc" ]; then # no exit code in time: stay in the lock until our job's own lock on the box is free
    for i in $(seq 1 30); do $SSH $BOX "flock -n $T/job.lock true" && break; sleep 15 & wait $!; done
    rc=$($SSH $BOX cat $T/jobs/job-$JT.rc 2> /dev/null)
  fi
  for i in 1 2 3; do rsync -a --timeout=120 -e "$SSH" $BOX:$T/jobs/job-$JT.log $J/$JT.log && break; sleep 10 & wait $!; done
  for i in 1 2 3; do rsync -a -z --timeout=300 --exclude frames.yuv -e "$SSH" $BOX:$Q/out/ $OUT/ && break; sleep 10 & wait $!; done
  secs=$(grep -o -E "job1818 run rc [0-9]+ after [0-9]+ s" $J/$JT.log 2> /dev/null | tail -n 1 | awk '{print $6}')
  load=$(grep -o -E "after [0-9]+ s load [0-9.]+" $J/$JT.log 2> /dev/null | tail -n 1 | awk '{print $5}')
  echo "${rc:-none} ${secs:-0} ${load:-?}" > $J/$JT.res
  say "job $JT over: rc ${rc:-none}, ${secs:-?} s, box load1 ${load:-?}"
  exit 0
}

first() { # the FIRST note of an arm: the middle of each seed's clip against the picture's 128.5
  m=$(python3 - "$OUT/$1/results.jsonl" <<'PY'
import json, sys
out = []
try:
    for line in open(sys.argv[1]):
        r = json.loads(line)
        if r.get("kind") == "clip" and r.get("level"):
            lv = r["level"]
            out.append(f"s{r['seed']} {sum(lv[60:181]) / 121:.1f}")
except OSError:
    pass
print(", ".join(out) or "no clip")
PY
  )
  [ -e $C/FIRST-$1.noted ] || $TTP note "FIRST lightx2v level-carry: arm $1 ($(armname $1)) middles $m against the picture's 128.5 (arm (a), same measure: s42 67.5, s43 83.2, s44 78.7); $LUMA" > /dev/null 2>&1
  date > $C/FIRST-$1.noted
  say "arm $1 middles: $m"
}

chain() {
  mkdir -p $J $OUT
  for ARM in w e; do # w first: it needs no new file; the 8-step file of arm e is still on its way to the box
    jrc=""
    for n in 1 2; do
      JT=t1818-$ARM-$n; rc=75; w0=$(date +%s)
      [ ! -e $J/$JT.res ] || mv $J/$JT.res $J/$JT.res.old
      for try in $(seq 1 120); do
        if ! intime 45; then
          held "the box lock did not come free in time for a $BUDGET s job of arm $ARM to end by 20:40 PST (last: $($TTP lock --probe --json $BOX 2>&1 | tr -d '\n' | cut -c1-200)); arm $ARM not sent; needed: blx04 through its broker, about 6 box-minutes an arm"
          say "END: arm $ARM not sent"; exit 9
        fi
        timeout 40 $TTP occupancy $BOX --step test > $J/$JT.occ 2>&1; rc=$?; [ $rc = 1 ] && rc=75
        if [ $rc = 0 ] && [ $ARM = e ] && [ "$($SSH $BOX stat -c %s $ADE 2> /dev/null)" != 1383677808 ]; then
          say "$JT try $try: the 8-step file is not whole on the box yet (copy1818 still runs)"; rc=75
        fi
        if [ $rc = 0 ]; then
          probe=$($TTP lock --probe --json $BOX 2>&1 | tr -d '\n')
          waiting=$(echo "$probe" | python3 -c 'import json,sys; print(int(json.load(sys.stdin).get("waiting") or 0))' 2> /dev/null || echo 0)
          # the lock is given in arrival order: ours joins the line behind the $waiting that wait and takes its turn
          # (several FastH3 tasks share the box until 20:40 PST; staying out while any waits would never get a turn)
          say "lock queue before the submit of $JT ($waiting waiting): $(echo "$probe" | cut -c1-300)"
          $TTP lock --timeout $((END_BY - BUDGET - 30 - $(date +%s))) $BOX -- bash $C/send1818.sh _job $ARM $n; rc=$?
        fi
        [ $rc = 75 ] || break
        waited=$((($(date +%s) - w0) / 60))
        say "$JT try $try: the box is busy (rc 75), $waited min so far"
        if [ $waited -ge 15 ] && [ ! -e $C/WAIT.noted ]; then
          holder=$($TTP lock --probe --json $BOX 2>&1 | tr -d '\n' | cut -c1-160)
          $TTP note "WAIT lightx2v level-carry: $waited minutes behind $holder" > /dev/null 2>&1; date > $C/WAIT.noted
        fi
        sleep 60 & wait $!
      done
      if [ $rc = 9 ]; then
        held "the lock came too late for a $BUDGET s job of arm $ARM to end by 20:40 PST; arm $ARM not sent; needed: blx04 through its broker, about 6 box-minutes an arm"
        say "END: arm $ARM not sent"; exit 9
      fi
      [ -e $J/$JT.res ] || { say "END: no job ran for arm $ARM (rc $rc)"; exit $([ $rc = 75 ] && echo 75 || echo 6); }
      read -r jrc secs load < $J/$JT.res
      [ "${secs:-0}" -gt 0 ] 2> /dev/null && $P/harness/bin/fasth3-box-hours add $BOX 1818 $secs \
        "LightX2V reference sheet + anchored start picture, arm $ARM ($(armname $ARM)), seeds 42-44, tip tree, direct run $JT under the box lock, rc $jrc, box load1 $load" > /dev/null 2>&1
      grep -E "T1818 (ROW|LEVEL|loaded|stops|FAILED)|job1818 run rc|job1818: |turbo adapter" $J/$JT.log | cut -c1-700
      say "arm $ARM send $n: job rc $jrc"
      [ "$jrc" = 7 ] || break
    done
    first $ARM
    [ "$jrc" = 0 ] || say "arm $ARM: the job ended with rc $jrc"
  done
  say "END chain over"
  exit 0
}

case ${1:-} in
chain) chain ;;
_job) job "$2" "$3" ;;
*) echo "use: send1818.sh chain"; exit 2 ;;
esac
