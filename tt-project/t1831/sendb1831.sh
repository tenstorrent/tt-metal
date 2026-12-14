#!/bin/bash
# t1831 sender for yyz2-d30u08 (from tt-project/t1818/send1818.sh; order o913 opened the box to this task after a
# device-weight build did not fit a 600 s job on yyz2-d35u02). One device job per arm of the 8-step reference adapter
# (LightX2V, reference sheet + anchored start picture as it is, seeds 42-44), each sent through the box's broker
# (tt-device-mcp run-bg, preemptable, -t 600; a broker runs there since 12-13) while the shared box lock is held. The lock is taken per job, in arrival order, and freed between jobs, so other tasks get their
# turn. A job that ends with 7 (its budget ran out at a clip boundary) is sent once more and goes on from its `done`
# files. No reset, no sudo, nothing outside our lane folder on the box.
# Use: sendb1831.sh chain
#      sendb1831.sh _fetch           (under the lock, CPU only: the v1.1 file from Hugging Face, no token)
#      sendb1831.sh _job <arm> <n>   (the part that runs while the lock is held)
set -u
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; C=$P/t1831; TTP=$P/harness/bin/ttp
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1831; W=$T/tree-b5fe2096ada7
D=/home/smarton/fasth3/data/ref-8step-arms; IN=/home/smarton/fasth3/data/ref-cells-base/in-novel; J=$D/jobs; OUT=$D/out
BUDGET=570
V11=minimax_h3_ref2v_turbo_8step_v1.1_768p_bf16.safetensors
V11SHA=46c64fc94509489f18dd1f545172e30c8df7d4cc50a30e96744409b4288c937d
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
LUMA="luma lines are read on raw clips; the serving host corrects them for users"
say() { echo "[sendb1831] $(TZ=America/Los_Angeles date '+%F %H:%M:%S PST') $*"; }
armname() {
  case $1 in
  e6) echo "8-step v1.0 file, strength 1.0, shifts 6 / 3" ;;
  s7) echo "8-step v1.0 file, strength 0.7, shifts 12 / 3" ;;
  v11) echo "8-step v1.1 file, strength 1.0, shifts 12 / 3" ;;
  ep) echo "8-step v1.0 file, strength 1.0, shifts 12 / 3, lightx2v-ref sparse values forced" ;;
  esac
}

fetch() { # the file is data from a public source: a folder of its own that holds nothing else, size and sha256 checked
  [ "$($SSH $BOX hostname -s 2> /dev/null)" = bh-glx-803-d30u08 ] || { say "the box did not answer"; exit 75; }
  got=$($SSH $BOX "mkdir -p $Q/models-v11 && cd $Q/models-v11 && { [ \"\$(stat -c %s $V11 2> /dev/null)\" = 1383677808 ] || { timeout 900 curl -sS -L --fail -o $V11.part https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/main/$V11 && mv $V11.part $V11; }; } && stat -c %s $V11 && sha256sum $V11 | cut -c1-64" 2>&1 | tr '\n' ' ')
  say "v1.1 file on the box: $got"
  echo "$got" | grep -q "1383677808 $V11SHA" || { say "the v1.1 file is not whole on the box"; exit 3; }
  date > $J/v11-file.ok
  exit 0
}

job() {
  ARM=$1; JT=t1831b-$1-$2
  [ "$($SSH $BOX hostname -s 2> /dev/null)" = bh-glx-803-d30u08 ] || { say "the box did not answer"; exit 75; }
  $SSH $BOX test -e $W/COMMIT || { say "the tip's tree is not on the box"; exit 3; }
  $SSH $BOX "mkdir -p $Q/in $Q/out $T/jobs" || exit 75
  rsync -a --timeout=120 -e "$SSH" $IN/ $BOX:$Q/in/ && rsync -a --timeout=60 -e "$SSH" $C/drive1831.py $C/jobb1831.sh $BOX:$Q/ &&
    rsync -a --timeout=60 -e "$SSH" $OUT/sharp-a.json $BOX:$Q/out/ || { say "copy of inputs or scripts failed"; exit 3; }
  $SSH $BOX "cd $Q/in && sha256sum first.png last.png prompt.txt sheet.png > $Q/in.sha256 && (cd $T/t1810/in && sha256sum first.png last.png prompt.txt sheet.png) > $Q/in1810.sha256; cmp -s $Q/in.sha256 $Q/in1810.sha256 && echo INPUTS-EQUAL-TO-T1810 || echo INPUTS-DIFFER" > $J/$JT.inputs 2>&1
  say "inputs against task 1810's on the box: $(cat $J/$JT.inputs)"
  grep -q INPUTS-EQUAL-TO-T1810 $J/$JT.inputs || { say "the inputs are not task 1810's: nothing started"; exit 3; }
  $SSH $BOX "command -v tt-device-mcp" > /dev/null 2>&1 || { say "no broker answers on the box: nothing started"; exit 3; }
  $SSH $BOX "echo TT_METAL_HOME=$T/build-a29b7b89691c > $Q/job.env; mkdir -p $Q/cwd; rm -f $T/jobs/job-$JT.rc; cd $Q/cwd && tt-device-mcp run-bg -w $Q/cwd -e $Q/job.env -t 600 --preemptable 'bash $Q/jobb1831.sh $ARM $BUDGET $JT'" > $J/$JT.submit 2>&1
  ID=$(grep -o -E "Job [0-9]+" $J/$JT.submit | head -n 1 | awk '{print $2}')
  [ -n "$ID" ] || { say "the broker took no job: $(tr '\n' ' ' < $J/$JT.submit | cut -c1-240)"; exit 75; }
  echo "$JT broker job $ID $(grep -o -E 'Log: .*' $J/$JT.submit | head -n 1)" >> $C/state-jobs-b.txt
  say "job $JT is broker job $ID on the box"
  rc=""; t1=$(date +%s)
  while [ $(($(date +%s) - t1)) -lt $((BUDGET + 150)) ]; do
    sleep 15 & wait $!
    rc=$($SSH $BOX cat $T/jobs/job-$JT.rc 2> /dev/null) && [ -n "$rc" ] && break
    rc=""
  done
  if [ -z "$rc" ]; then # no exit code in time: stay in the lock until the broker says the job is over
    for i in $(seq 1 40); do
      $SSH $BOX "tt-device-mcp status -j $ID" > $J/$JT.status 2>&1
      grep -q -i -E "^Status: *(completed|failed|killed|cancel|timeout|preempt)" $J/$JT.status && break
      sleep 15 & wait $!
    done
    rc=$($SSH $BOX cat $T/jobs/job-$JT.rc 2> /dev/null)
  fi
  sleep 5 & wait $!
  $SSH $BOX "tt-device-mcp status -j $ID" > $J/$JT.status 2>&1
  for i in 1 2 3; do rsync -a --timeout=120 -e "$SSH" $BOX:$T/jobs/job-$JT.log $J/$JT.log && break; sleep 10 & wait $!; done
  for i in 1 2 3; do rsync -a -z --timeout=300 --exclude frames.yuv -e "$SSH" $BOX:$Q/out/ $OUT/ && break; sleep 10 & wait $!; done
  secs=$(grep -o -E "jobb1831 run rc [0-9]+ after [0-9]+ s" $J/$JT.log 2> /dev/null | tail -n 1 | awk '{print $6}')
  load=$(grep -o -E "after [0-9]+ s load [0-9.]+" $J/$JT.log 2> /dev/null | tail -n 1 | awk '{print $5}')
  echo "${rc:-none} ${secs:-0} ${load:-?} $ID" > $J/$JT.res
  say "job $JT (broker job $ID) over: rc ${rc:-none}, ${secs:-?} s, box load1 ${load:-?}, broker: $(grep -i -E '^(Status|Exit):' $J/$JT.status | tr '\n' ' ' | cut -c1-80)"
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
  [ -e $C/FIRSTB-$1.noted ] || $TTP note "FIRST lightx2v 8-step arms: arm $1 ($(armname $1)) on yyz2-d30u08, middles $m against the picture's 128.5 (arm a: 67.5 / 83.2 / 78.7, arm e: 120.3 / 119.8 / 122.3); the held and look reads follow; $LUMA" > /dev/null 2>&1
  date > $C/FIRSTB-$1.noted
  say "arm $1 middles: $m"
}

locked() { # locked <job tag> <lock options> <step...>: wait for the box (occupancy, then the lock in arrival order)
  JT=$1; LOPT=$2; shift 2; rc=75; w0=$(date +%s)
  for try in $(seq 1 180); do
    timeout 40 $TTP occupancy $BOX --step test > $J/$JT.occ 2>&1; rc=$?; [ $rc = 1 ] && rc=75
    if [ $rc = 0 ]; then
      say "lock before $JT: $($TTP lock --probe --json $BOX 2>&1 | tr -d '\n' | cut -c1-300)"
      $TTP lock $LOPT --timeout 5400 $BOX -- bash $C/sendb1831.sh "$@"; rc=$?
    fi
    [ $rc = 75 ] || break
    waited=$((($(date +%s) - w0) / 60))
    say "$JT try $try: the box is busy (rc 75), $waited min so far"
    if [ $waited -ge 20 ] && [ ! -e $C/WAITB.noted ]; then
      $TTP note "WAIT lightx2v 8-step arms: $waited minutes behind $($TTP lock --probe --json $BOX 2>&1 | tr -d '\n' | cut -c1-160)" > /dev/null 2>&1; date > $C/WAITB.noted
    fi
    sleep 60 & wait $!
  done
  return $rc
}

chain() {
  mkdir -p $J $OUT
  [ -e $J/v11-file.ok ] || locked t1831b-fetch --cpu _fetch || say "the v1.1 file did not arrive (rc $?): arm v11 will say so"
  for ARM in e6 s7 v11 ep; do
    jrc=""
    if [ $ARM = v11 ] && [ ! -e $J/v11-file.ok ]; then say "arm v11 left out: its file is not on the box"; continue; fi
    for n in 1 2; do
      JT=t1831b-$ARM-$n
      [ ! -e $J/$JT.res ] || mv $J/$JT.res $J/$JT.res.old
      locked $JT "" _job $ARM $n; rc=$?
      [ -e $J/$JT.res ] || { say "END: no job ran for arm $ARM (rc $rc)"; exit $([ $rc = 75 ] && echo 75 || echo 6); }
      read -r jrc secs load bid < $J/$JT.res
      [ "${secs:-0}" -gt 0 ] 2> /dev/null && $P/harness/bin/fasth3-box-hours add $BOX 1831 $secs \
        "LightX2V reference sheet + anchored start picture, 8-step arm $ARM ($(armname $ARM)), seeds 42-44, tip tree, broker job ${bid:-?} ($JT) under the box lock, rc $jrc, box load1 $load" > /dev/null 2>&1
      grep -E "T1831 (ROW|LEVEL|loaded|stops|FAILED)|jobb1831 run rc|jobb1831: |turbo adapter|cut build" $J/$JT.log | cut -c1-700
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
_fetch) fetch ;;
_job) job "$2" "$3" ;;
*) echo "use: sendb1831.sh chain"; exit 2 ;;
esac
