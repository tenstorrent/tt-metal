#!/bin/bash
# t1856: stage the A/B job on yyz2-d30u08 (FastH3's own folders), send it through the box's broker (tt-device-mcp, at most
# 600 s, preemptable), wait for its exit code file, pull the rows and read them. ONE job, both arms in one process.
# Rerun: it adopts the job named in $O/sent instead of sending a second one.
set -u
LAND=bd5ff4ccf50eb7234ecdc47f401e9c4c3e2b77ae; c=${LAND:0:12}; LABEL=ab
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1856; BASE=$T/tree-721c4cfd08d2
P=/home/smarton/fasth3/tt-metal/tt-project; G=$P/worktrees/t1856; HERE=$G/tt-project/t1856; TTP=$P/harness/bin/ttp
D=/home/smarton/fasth3/data/t1856; S=$D/stage; O=$D/out/$LABEL; SRC=/home/smarton/fasth3/data/split-voice-newrefs/stage1833/in/t1833
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -o ServerAliveCountMax=4"
RS=(nice -n 19 rsync -a --partial --timeout=120 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*"; }
nap() { sleep "$1" & wait $!; }
mkdir -p "$S/in/t1856" "$S/bin" "$O/log" || exit 3

if [ ! -s $O/sent ]; then
  # 1. stage the inputs and the head's tree: our own folders on the box, no box lock needed
  cp -a $SRC/cases.json $SRC/frames $HERE/job.procs $S/in/t1856/ || exit 3
  python3 -I $HERE/patch1856.py $P/t1833 $S/bin $LAND && mv $S/bin/drive1856.py $S/in/t1856/ || exit 3
  bash -n $S/bin/job1856.sh && python3 -I -m py_compile $S/in/t1856/drive1856.py || exit 3
  TS=$($SSH -n $BOX "[ -e $T/READY ] && [ ! -e $T/HOLD ] && [ ! -e $T/NOT-USABLE ] && grep -q '^721c4cfd08d2' $BASE/COMMIT && mkdir -p $T/in $T/bin $Q/cwd \
    && echo TT_METAL_HOME=$T/build-a29b7b89691c > $Q/job.env && stat -c %Y $BASE/pytest.ini" | tail -n 1)
  case $TS in ''|*[!0-9]*) say "the box does not answer, is held or has no base tree"; exit 75 ;; esac
  W=$S/tree-$c
  if [ ! -s $W/COMMIT ]; then
    rm -rf $W.new; mkdir -p $W.new || exit 3
    git -C $G archive $LAND models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $W.new || exit 3
    echo $LAND > $W.new/COMMIT; echo a29b7b89691c > $W.new/BUILD; mv $W.new $W
  fi
  find $W -exec touch -h -d @$TS {} +
  "${RS[@]}" -c --link-dest=$BASE --stats $W/ $BOX:$Q/tree-$c/ > $O/log/tree.rsync 2>&1 || { say "tree copy failed: $(tail -n 1 $O/log/tree.rsync)"; exit 75; }
  say "tree $c staged: $(grep -E 'Total transferred file size' $O/log/tree.rsync)"
  "${RS[@]}" -c $S/in/t1856 $BOX:$T/in/ && "${RS[@]}" -c $S/bin/job1856.sh $BOX:$T/bin/ || { say "copy to the box failed"; exit 75; }
  LIST=$(cd $S && find in/t1856 bin/job1856.sh -type f | sort | tr '\n' ' ')
  PIPE=models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py
  ( cd $S && sha256sum $LIST && cd tree-$c && sha256sum $PIPE COMMIT BUILD ) > $S/here.sha256
  $SSH -n $BOX "cd $T && sha256sum $LIST && cd $Q/tree-$c && sha256sum $PIPE COMMIT BUILD" > $S/box.sha256
  cmp -s $S/here.sha256 $S/box.sha256 || { say "the staged files differ from ours"; exit 6; }
  say "staged $(wc -l < $S/here.sha256) files, sha256 equal"
fi

send() { # one broker job; prints "TAG ID" into $O/sent
  timeout 60 python3 /home/smarton/tt-buddy-work/tt-project/harness/bin/beanfield-pick --json > $O/log/pick.json 2>&1; say "picker: $(head -c 300 $O/log/pick.json | tr '\n' ' ')"
  $P/harness/bin/fasth3-checks-spill-pre $BOX > $O/log/pre.txt 2>&1 || {
    grep -q -E "a FastH3 device job holds $BOX's lock|the 1-minute load of [a-z0-9]+ is [0-9.]+, at or over the line" $O/log/pre.txt || { say "fasth3-checks-spill-pre refuses the box: $(tail -n 1 $O/log/pre.txt)"; return 75; }
    say "fasth3-checks-spill-pre names only a FastH3 lock or the load line (the spec: no load bar; the broker orders the jobs): $(tail -n 1 $O/log/pre.txt | cut -c1-200)"; }
  timeout 40 $TTP occupancy $BOX --step test > $O/log/occ.txt 2>&1 || { say "occupancy says stay off: $(tail -n 1 $O/log/occ.txt)"; return 75; }
  FASTH3_LINT_CALLER=$HERE/send1856.sh bash $P/harness/templates/device-lint.sh $BOX --timeout 600 t1856 bash $T/bin/job1856.sh run $LABEL > $O/log/lint.txt 2>&1 \
    || { c=$?; say "device-lint refuses (exit $c): $(tail -n 1 $O/log/lint.txt | cut -c1-300)"; [ $c = 75 ] && return 75; return 6; }
  TAG=t1856-$LABEL-$(date +%H%M%S)
  # The broker runs its command under `set -e` and resets the box after an exit that is not 0: 75 (nothing opened) and
  # 7 (stopped on time, the driver closed the device) end as 0 for the broker; the true code is in $Q/rc-$TAG.
  $SSH -n $BOX "rm -f $Q/rc-$TAG; cd $Q/cwd && tt-device-mcp run-bg -w $Q/cwd -e $Q/job.env -t 600 --preemptable 'c=0; bash $T/bin/job1856.sh run $TAG 570 $LABEL job.procs || c=\$?; case \$c in 7|75) exit 0 ;; esac; exit \$c'" > $O/log/$TAG.submit 2>&1
  ID=$(grep -o -E "Job [0-9]+" $O/log/$TAG.submit | head -n 1 | grep -o -E "[0-9]+")
  [ -n "$ID" ] || { say "no job id from the broker: $(head -c 300 $O/log/$TAG.submit)"; return 6; }
  echo "$TAG $ID" > $O/sent; echo "$TAG $ID $(date +%s)" >> $O/sent.all
  say "sent $TAG as broker job $ID"
  $TTP note "JOB t1856 $TAG: broker job $ID on $BOX (-t 600, preemptable), table keeping A/B, both arms in one process" > /dev/null 2>&1
  return 0
}

if [ -s $O/sent ]; then read -r TAG ID < $O/sent; say "adopting $TAG, broker job $ID"; else send || exit $?; fi
END=$(($(date +%s) + 3300)); X=
while [ "$(date +%s)" -lt $END ]; do
  X=$($SSH -n $BOX "cat $Q/rc-$TAG 2> /dev/null || tt-device-mcp status -j $ID 2>&1 | grep -i -E '^Status: *(completed|failed|killed|cancel|timeout|preempt)'" 2> /dev/null)
  [ -n "$X" ] && break
  nap 20
done
[ -n "$X" ] || { say "job $ID not over after 55 min: left as it is"; exit 75; }
say "job $ID over: $X"
mkdir -p $O/log/$TAG
nice -n 19 timeout 200 rsync -a --timeout=60 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH" --include='*.jsonl' --include='*.json' --include='done*' --include='stopped*' --exclude='*' $BOX:$Q/out/$LABEL/ $O/
nice -n 19 timeout 200 rsync -a --timeout=60 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH" --include='*.log' --exclude='*' $BOX:$T/jobs/$TAG/ $O/log/$TAG/
$SSH -n $BOX "tt-device-mcp logs -n 80 $ID 2>&1 | tail -n 80" > $O/log/$TAG.broker 2>&1
RT=$($SSH -n $BOX "tt-device-mcp status -j $ID 2>&1 | grep -i '^Runtime:' | grep -o -E '[0-9]+(\.[0-9]+)?' | head -n 1" 2> /dev/null)
$P/harness/bin/fasth3-box-hours add $BOX 1856 "${RT:-600}" "table keeping A/B, $TAG (broker job $ID)" > /dev/null 2>&1
BX=$($SSH -n $BOX "for i in 1 2 3 4; do s=\$(tt-device-mcp status -j $ID 2>&1); echo \"\$s\" | grep -q -i -E '^Status: *(running|queued)' || break; sleep 5; done; echo \"\$s\" | grep -i '^Exit:' | grep -o -E '[0-9]+' | head -n 1" 2> /dev/null)
say "the broker saw exit ${BX:-?} for a job that ended $X (run time ${RT:-?} s)"
mv $O/sent $O/sent.$TAG
# our own frames and clips on the box are no longer needed
$SSH -n $BOX "rm -rf $Q/out/$LABEL/frames; rm -f $Q/out/$LABEL/*.mp4 $Q/out/$LABEL/*.wav" 2> /dev/null
python3 -I $HERE/rows1856.py $O/results.jsonl > $O/read.txt 2>&1
say "read: $(grep -c . $O/read.txt) lines in $O/read.txt; job exit $X"
grep -E "^ROWS|^DIFFERS" $O/read.txt
exit 0
