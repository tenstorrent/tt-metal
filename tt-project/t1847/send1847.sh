#!/bin/bash
# send1847.sh stage | send <name> (task 1847): stages the tree and the kit on yyz2-c21u08 and sends one job through its
# broker (never a direct device job). The job's true code is read from jobs/<name>.rc on the box.
set -u
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; G=$P/worktrees/t1847; C=$G/tt-project/t1847; TTP=$P/harness/bin/ttp
BOX=${BOX1847:-yyz2-c21u08}; T=/mnt/raid/smarton/fasth3-${BOX#yyz2-}; Q=$T/t1847  # BOX1847=yyz2-d30u08: the same check on that lane
FULL=33060df8d39f; TREE=tree-33060df8d39f; BASE=${BASE1847:-$Q/tree-616ae9fff066}
SSH="ssh -n -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=4"
RSH="ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=4"
RS=(nice -n 19 rsync -a --partial --timeout=120 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$RSH")
say() { echo "[send1847] $(TZ=America/Los_Angeles date '+%F %H:%M:%S PST') $*"; }

stage() {
  local full W TS
  full=$(git -C $G rev-parse $FULL) || exit 3
  W=$G/tmp/stage1847/$TREE; rm -rf $G/tmp/stage1847; mkdir -p $W.new
  git -C $G archive $full models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $W.new || exit 3
  echo $full > $W.new/COMMIT; mv $W.new $W
  cp $P/t1839/drive1839.py $G/tmp/stage1847/drive1847.py; cp $P/t1839/cases1839.json $G/tmp/stage1847/cases1847.json
  TS=$($SSH $BOX "[ -e $T/READY ] && [ ! -e $T/HOLD ] && [ ! -e $T/NOT-USABLE ] && [ -s $BASE/COMMIT ] && mkdir -p $Q/out $Q/jobs $Q/stop $Q/tasks && stat -c %Y $BASE/pytest.ini" | tail -n 1)
  case $TS in ''|*[!0-9]*) say "the lane is closed or the base tree is gone"; exit 75 ;; esac
  find $W -exec touch -h -d @$TS {} +
  "${RS[@]}" -c --link-dest=$BASE --stats $W/ $BOX:$Q/$TREE/ | grep -E "transferred|Total transferred file size" | cut -c1-120
  "${RS[@]}" $C/job1847.sh $C/run1847.sh $G/tmp/stage1847/drive1847.py $G/tmp/stage1847/cases1847.json $BOX:$Q/ || exit 3
  "${RS[@]}" $C/tasks/ $BOX:$Q/tasks/ || exit 3
  $SSH $BOX "cd $Q && chmod +x job1847.sh run1847.sh && echo TT_METAL_HOME=$T/build-a29b7b89691c > job.env && echo ${LOADMAX1847:-48} > loadmax && sha256sum job1847.sh run1847.sh drive1847.py cases1847.json tasks/*.env | cut -c1-16,65- && echo TREE \$(cat $TREE/COMMIT) links \$(stat -c %h $TREE/pytest.ini) && echo NDIFF \$(diff -rq $BASE $TREE | grep -c .) && diff -rq $BASE $TREE | cut -c1-160 | head -n 20 && echo STAGED-OK"
}

send() {
  local name=$1 J=$C/jobs D=$C/out rc ID t1 secs load; [ $BOX = yyz2-c21u08 ] || D=$C/out-${BOX#yyz2-}
  mkdir -p $J $D
  [ -e $J/$name.res ] && { say "$name was sent before: $(cat $J/$name.res)"; exit 0; }
  timeout 40 $TTP occupancy $BOX --step test > $J/$name.occ 2>&1 || { say "the box is held: $(tail -n 1 $J/$name.occ | cut -c1-200)"; exit 75; }
  [ "$($SSH $BOX "[ -e $T/READY ] && [ ! -e $T/HOLD ] && [ ! -e $T/NOT-USABLE ] && [ -s $Q/$TREE/COMMIT ] && hostname -s" 2> /dev/null)" = bh-glx-803-${BOX#yyz2-} ] || { say "the lane is closed, or the tree is not staged"; exit 75; }
  $P/harness/bin/fasth3-warm-cover $BOX > $J/$name.cover 2>&1 || { say "warm cover says no submit now: $(tail -n 1 $J/$name.cover | cut -c1-200)"; exit 75; }
  $SSH $BOX "rm -f $Q/jobs/$name.rc; cd $Q && tt-device-mcp run-bg -w $Q -e $Q/job.env -t 600 --preemptable 'bash $Q/run1847.sh $name'" > $J/$name.submit 2>&1
  ID=$(grep -o -E "Job [0-9]+" $J/$name.submit | head -n 1 | awk '{print $2}')
  [ -n "$ID" ] || { say "the broker took no job: $(tail -n 2 $J/$name.submit | cut -c1-300)"; exit 75; }
  say "job $name is broker job $ID on $BOX"
  rc=""; t1=$(date +%s)
  while [ $(($(date +%s) - t1)) -lt 3000 ]; do  # the wait in the broker's queue counts too
    sleep 20 & wait $!
    rc=$($SSH $BOX cat $Q/jobs/$name.rc 2> /dev/null) && [ -n "$rc" ] && break
    rc=""
    $SSH $BOX "timeout 15 tt-device-mcp status -j $ID" 2> /dev/null | grep -q -i -E "^Status: *(completed|failed|killed|cancel|timeout|preempt)" && break
  done
  [ -n "$rc" ] || rc=$($SSH $BOX cat $Q/jobs/$name.rc 2> /dev/null)
  "${RS[@]}" $BOX:$Q/jobs/$name.log $J/$name.log
  $SSH $BOX "grep -a -E 'device mask|T1205 (ROW|CLIP|FAILED|stops)|ROWS|Error|FAILED|Traceback|passed|failed' $Q/jobs/t1847$name/flash.log | cut -c1-600 | tail -n 80; echo ---; tail -n 20 $Q/jobs/t1847$name/flash.log | cut -c1-300" > $J/$name.flash.txt 2>&1
  "${RS[@]}" --include '*.json' --exclude '*' $BOX:$Q/out/t1847b-served/ $D/ 2> /dev/null
  secs=$(awk '/^T1847 start/ {s=$3} /^T1847 end/ {e=$4} END {if (s && e) print e - s; else print 0}' $J/$name.log)
  load=$(awk '/^T1847 start/ {print $5}' $J/$name.log | tail -n 1)
  echo "${rc:-none} ${secs:-0} ${load:-?} $ID $BOX" > $J/$name.res
  [ "${secs:-0}" -gt 0 ] 2> /dev/null && $P/harness/bin/fasth3-box-hours add $BOX 1847 $secs \
    "Flash two-thirds key device check on tree 33060df8d39f: text and first + last seed 42 with and without the keys, broker job $ID, rc ${rc:-none}, box load1 ${load:-?}" > /dev/null 2>&1
  grep -E "^T1847 (start|end|not started)" $J/$name.log | cut -c1-300
  python3 -I - $D <<'PY'
import glob, json, os, sys
for p in sorted(glob.glob(sys.argv[1] + "/t1847b-served-*.json")):
    r = json.load(open(p))
    print("CLIP", os.path.basename(p)[13:-5], str(r.get("frames_sha256"))[:16], "buckets", r.get("buckets_seen"), "lowres", r.get("lowres_clip"), "call_s", r.get("call_s"))
PY
  say "END $name: job rc ${rc:-none}, ${secs:-?} s, broker job $ID"
  exit 0
}

case ${1:-} in
stage) stage ;;
send) send ${2:?job name} ;;
*) echo "usage: send1847.sh stage | send <name>"; exit 2 ;;
esac
