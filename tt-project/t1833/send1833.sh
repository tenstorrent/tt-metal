#!/bin/bash
# t1833: stage the measure job on yyz2-d30u08, send it through the box's broker (tt-device-mcp, at most 600 s,
# preemptable), wait for its exit code file, pull the rows and read them. Usage: send1833.sh [label]  (default nr2)
# Rerun: it adopts the job named in $O/sent instead of sending a second one.
set -u
LABEL=${1:-nr2}
# 1-minute host load the job must be under (empty: no check; nr2 ran with none)
case $LABEL in nr2) MAXLOAD= ;; *) MAXLOAD=${T1833_MAX_LOAD:-20} ;; esac
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1833
P=/home/smarton/fasth3/tt-metal/tt-project; HERE=$P/t1833; TTP=$P/harness/bin/ttp
D=/home/smarton/fasth3/data/split-voice-newrefs; S=$D/stage1833; O=$D/out1833/$LABEL
SRC=/home/smarton/fasth3/data/split-voice/stage/in5/t1783; SRC4=/home/smarton/fasth3/data/split-voice/stage/in/t1783
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
RS=(nice -n 19 rsync -a --partial --timeout=120 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*"; }
nap() { sleep "$1" & wait $!; }
mkdir -p "$S/in/t1833/frames" "$S/bin" "$O/log" || exit 3

# 1. stage: our own folders on the box, no box lock needed
cp -a $SRC/cases.json $HERE/drive1833.py $HERE/job.procs $S/in/t1833/ || exit 3
cp -a $SRC/frames/man-first.png $SRC/frames/man-last.png $SRC/frames/wom-first.png $SRC/frames/wom-last.png \
  $SRC4/frames/ex4-first.png $SRC4/frames/ex4-last.png \
  /home/smarton/fasth3/data/t1360/frames/ex2-first.png /home/smarton/fasth3/data/t1360/frames/ex2-last.png $S/in/t1833/frames/ || exit 3
cp -a $HERE/job1833.sh $S/bin/ || exit 3
$SSH $BOX "grep -q '^9d749251aa44' $T/tree-9d749251aa44/COMMIT && mkdir -p $T/in $T/bin $Q/cwd && echo TT_METAL_HOME=$T/build-a29b7b89691c > $Q/job.env" \
  || { say "the box does not answer or the staged tree is not 9d749251aa44"; exit 75; }
"${RS[@]}" -c $S/in/t1833 $BOX:$T/in/ && "${RS[@]}" -c $S/bin/job1833.sh $BOX:$T/bin/ || { say "copy to the box failed"; exit 75; }
LIST=$(cd $S && find in/t1833 bin/job1833.sh -type f | sort | tr '\n' ' ')
( cd $S && sha256sum $LIST ) > $S/here.sha256
$SSH $BOX "cd $T && sha256sum $LIST" > $S/box.sha256
cmp -s $S/here.sha256 $S/box.sha256 || { say "the staged files differ from ours"; exit 6; }
say "staged $(wc -l < $S/here.sha256) files, sha256 equal"

send() { # one broker job; prints "TAG ID" into $O/sent
  # Another FastH3 task's hold of the box lock is no refusal: the broker orders the device jobs (update of 21:33 PST).
  $P/harness/bin/fasth3-checks-spill-pre $BOX > $O/log/pre.txt 2>&1 || {
    grep -q "a FastH3 device job holds $BOX's lock" $O/log/pre.txt || { say "fasth3-checks-spill-pre refuses the box: $(tail -n 1 $O/log/pre.txt)"; return 75; }
    say "fasth3-checks-spill-pre names only another FastH3 task's lock: sent through the broker, which orders the jobs"; }
  timeout 40 $TTP occupancy $BOX --step test > $O/log/occ.txt 2>&1 || { say "occupancy says stay off: $(tail -n 1 $O/log/occ.txt)"; return 75; }
  # t1852: a broker box takes a device job only after the lint passes (broker line, at most 600 s, exit mapping)
  FASTH3_LINT_CALLER=$HERE/send1833.sh bash $P/harness/templates/device-lint.sh $BOX --timeout 600 t1833 bash $T/bin/job1833.sh run $LABEL > $O/log/lint.txt 2>&1 \
    || { c=$?; say "device-lint refuses (exit $c): $(tail -n 1 $O/log/lint.txt | cut -c1-300)"; [ $c = 75 ] && return 75; return 6; }
  # t1852: a repeat goes out only with the box's 1-minute load under $MAXLOAD (the job checks it again at its start)
  if [ -n "$MAXLOAD" ]; then
    LD=$($SSH $BOX "cut -d' ' -f1 /proc/loadavg") || { say "no load read from the box"; return 75; }
    awk -v l="$LD" -v m="$MAXLOAD" 'BEGIN {exit !(l < m)}' || { say "host load $LD is not under $MAXLOAD: nothing sent"; return 75; }
    say "host load $LD, under $MAXLOAD"
  fi
  TAG=t1833-$LABEL-$(date +%H%M%S)
  $SSH $BOX "rm -f $Q/rc-$TAG; cd $Q/cwd && tt-device-mcp run-bg -w $Q/cwd -e $Q/job.env -t 600 --preemptable 'c=0; T1833_MAX_LOAD=$MAXLOAD bash $T/bin/job1833.sh run $TAG 570 $LABEL job.procs || c=\$?; case \$c in 7|75) exit 0 ;; esac; exit \$c'" > $O/log/$TAG.submit 2>&1
  # the broker resets the mesh after a job that ends without exit 0 (job 008's exit 75 cost the box a reset and a
  # 4 min hold): 75 (nothing opened) and 7 (stopped on time, the driver closed the device) end as 0 for the broker;
  # the true code is in $Q/rc-$TAG, which the wait below reads.
  # The broker runs its command under `set -e`: the code is caught with `|| c=$?`. As `<command>; c=$?` the shell
  # ended at the failing command and the mapping never ran (job 028, 22:42 PST 12-13: exit 75 reached the broker and
  # cost the box one more reset and a 3 min hold).
  ID=$(grep -o -E "Job [0-9]+" $O/log/$TAG.submit | head -n 1 | grep -o -E "[0-9]+")
  [ -n "$ID" ] || { say "no job id from the broker: $(head -c 300 $O/log/$TAG.submit)"; return 6; }
  echo "$TAG $ID" > $O/sent; echo "$TAG $ID $(date +%s)" >> $O/sent.all
  say "sent $TAG as broker job $ID"
  $TTP note "JOB t1833 $TAG: broker job $ID on $BOX (-t 600, preemptable), split voice between forwards, label $LABEL" > /dev/null 2>&1
  return 0
}

N=0
while :; do
  if [ -s $O/sent ]; then read -r TAG ID < $O/sent; say "adopting $TAG, broker job $ID"; else send || exit $?; fi
  END=$(($(date +%s) + 3300)); X=
  while [ "$(date +%s)" -lt $END ]; do
    X=$($SSH $BOX "cat $Q/rc-$TAG 2> /dev/null || tt-device-mcp status -j $ID 2>&1 | grep -i -E '^Status: *(completed|failed|killed|cancel|timeout|preempt)'" 2> /dev/null)
    [ -n "$X" ] && break
    nap 20
  done
  [ -n "$X" ] || { say "job $ID not over after 55 min: left as it is"; exit 75; }
  say "job $ID over: $X"
  mkdir -p $O/log/$TAG
  nice -n 19 timeout 200 rsync -a --timeout=60 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH" --include='*.jsonl' --include='*.json' --include='done*' --include='stopped*' --exclude='*' $BOX:$Q/out/$LABEL/ $O/
  nice -n 19 timeout 200 rsync -a --timeout=60 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH" --include='*.log' --exclude='*' $BOX:$T/jobs/$TAG/ $O/log/$TAG/
  $SSH $BOX "tt-device-mcp logs -n 80 $ID 2>&1 | tail -n 80" > $O/log/$TAG.broker 2>&1
  SECS=$(grep -h -o -E "end $TAG after [0-9]+ s" $O/log/$TAG.broker $O/log/$TAG/*.log 2> /dev/null | grep -o -E "[0-9]+ s" | grep -o -E "[0-9]+" | tail -n 1)
  # the broker's own run time first: the job's `end` line is not in the logs pulled above (rows 216 and 220 of 12-13
  # logged 600 s for jobs of 5.8 s and 462 s)
  RT=$($SSH $BOX "tt-device-mcp status -j $ID 2>&1 | grep -i '^Runtime:' | grep -o -E '[0-9]+(\.[0-9]+)?' | head -n 1" 2> /dev/null)
  [ -n "$RT" ] && SECS=$RT
  $P/harness/bin/fasth3-box-hours add $BOX 1833 "${SECS:-600}" "split voice between forwards, $TAG (broker job $ID)" > /dev/null 2>&1
  # t1852: a job that stopped on time (7) or opened nothing (75) must have ended 0 for the broker. If the broker saw
  # another code the mapping did not hold and the box paid a reset: say so and send nothing more.
  BX=$($SSH $BOX "for i in 1 2 3 4; do s=\$(tt-device-mcp status -j $ID 2>&1); echo \"\$s\" | grep -q -i -E '^Status: *(running|queued)' || break; sleep 5; done; echo \"\$s\" | grep -i '^Exit:' | grep -o -E '[0-9]+' | head -n 1" 2> /dev/null)
  MAPFAIL=
  case $X in 7|75) [ "${BX:-0}" = 0 ] || { say "the exit mapping did not hold: the broker saw exit $BX for a job that ended $X; nothing more is sent"; MAPFAIL=1; } ;; esac
  mv $O/sent $O/sent.$TAG
  [ -z "$MAPFAIL" ] || exit 6
  N=$((N + 1))
  # exit code 7: the job stopped on its time with clips left; one more job continues the plan (kept rows are skipped)
  if [ "$X" = 7 ] && [ $N -lt 2 ]; then say "stopped on time with clips left: one more job"; continue; fi
  break
done
# our own frames and clips on the box are no longer needed (the driver keeps a row only while its frames exist)
$SSH $BOX "rm -rf $Q/out/$LABEL/frames; rm -f $Q/out/$LABEL/*.mp4 $Q/out/$LABEL/*.wav" 2> /dev/null
python3 $HERE/read1833.py $LABEL > $O/read.txt 2>&1
say "read: $(grep -c . $O/read.txt) lines in $O/read.txt; last job exit $X"
grep -E "^ROWS|^verdict|rows left out" $O/read.txt
exit 0
