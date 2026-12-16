#!/bin/bash
# Word errors (whisper) and the spoken-span voice measure of task 1952's clips, on yyz2-c31u02 host cores at nice 19
# (task 1947's route: scripts/extra1946.py and scripts/measure1735.py of /mnt/raid/smarton/fasth3-t1735 there).
# measure1952.sh <not-before epoch> <spec>...   a spec is <out dir>[:<arm>], e.g. b2-r or r2:sd-af
# Rows come back to out/<dir>/measures-e1952-<dir>[-<arm>].jsonl; the remote clip folder and rows are removed after.
# Safe to rerun: a spec whose rows are back is skipped, and measure1735.py skips the clips it has rows for.
NB=${1:?not-before epoch}; shift
Q=/home/smarton/fasth3/data/t1952; R=/mnt/raid/smarton/fasth3-t1735; H=yyz2-c31u02
S="ssh -o BatchMode=yes -o ConnectTimeout=20"
B=/home/smarton/fasth3/tt-metal/tt-project/harness/bin
now=$(date +%s); [ "$now" -lt "$NB" ] && { echo "waiting $((NB - now)) s for the host's open time"; sleep $((NB - now)); }
T=$(mktemp -d -p $Q/tmp); trap 'rm -rf "$T"' EXIT
for spec in "$@"; do
  L=${spec%%:*}; A=""; [ "$spec" != "$L" ] && A=${spec#*:}
  E=e1952-$L${A:+-$A}; O=$Q/out/$L/voice; D=$Q/out/$L/measures-$E.jsonl
  [ -e $D.done ] && { echo "MEASURE_SKIP $E"; continue; }
  rm -rf $T/wav; mkdir $T/wav
  for f in $O/audio-${A:+$A-s}*.npy; do [ -e "$f" ] || continue; n=$(basename $f); cp $f $T/wav/${n#audio-}; done
  n=$(ls $T/wav | wc -l); [ "$n" -gt 0 ] || { echo "no sound files for $spec in $O"; exit 3; }
  echo "MEASURE_START $E $n clips $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
  $S $H "mkdir -p $R/clips/$E/wav" || exit 255
  rsync -a -e "$S" $T/wav/ $H:$R/clips/$E/wav/ || exit 255
  $B/ttp lock --cpu $H -- $S $H "cd $R && nice -n 19 venv/bin/python -I scripts/extra1946.py clips/$E work/extra-$E.jsonl && nice -n 19 venv/bin/python -I scripts/measure1735.py clips set dl-ecapa dl-whisper work clips/$E work/measures-$E.jsonl > work/measures-$E.log 2>&1"
  rc=$?
  if [ $rc -ne 0 ]; then
    echo "measure of $E ended rc $rc; last lines of its log:"; $S $H "tail -20 $R/work/measures-$E.log" 2>&1 | cut -c1-300
    [ $rc -eq 75 ] && exit 75; exit 1
  fi
  rsync -a -e "$S" $H:$R/work/extra-$E.jsonl $H:$R/work/measures-$E.jsonl $Q/out/$L/ || exit 255
  [ "$(wc -l < $D)" -ge "$n" ] || { echo "rows short for $E: $(wc -l < $D) of $n"; exit 1; }
  $S $H "rm -rf $R/clips/$E $R/work/extra-$E.jsonl $R/work/measures-$E.jsonl $R/work/measures-$E.log" || exit 255
  touch $D.done
  echo "MEASURE_END $E $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
done
$B/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I $Q/job/wer1952.py $Q/out > $Q/out/wer-rows.txt 2> $Q/out/wer-rows.err || { echo "wer table failed"; tail -5 $Q/out/wer-rows.err; exit 1; }
cat $Q/out/wer-rows.txt
echo MEASURE_DONE
