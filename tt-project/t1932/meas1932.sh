#!/bin/bash
# meas1932.sh (task 1932, runs on yyz2-c21u08, CPU only, nice 19): the two measures of the tracks in
# clips/t1932/wav16: span1841.py (fixed windows: the line 5.08-9.96 s, the first 5 s, the whole clip) and the clips
# mode of measure1735.py (task 1735's measure, read only), side by side, 8 threads each. Rows already there are
# skipped, so a second start resumes (it waits for the first to end). Writes work/done.<token> when both have ended.
# Use: meas1932.sh <token>
set -uo pipefail
R=/mnt/raid/smarton/fasth3-t1735; S=/mnt/raid/smarton/fasth3-t1932; L=t1932
mkdir -p $S/work/w-span $S/work/w-clips && cd $S/work || exit 3
TOK=${1:-run}
exec 9> $S/work/meas.lock; flock -w 1500 9 || { echo "another meas1932 still runs after 25 min"; exit 75; }
export HF_HOME=$R/hf-home HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
rm -f $S/work/span.rc $S/work/clips.rc
files=""
for n in $(cat $S/clips/$L/ORDER); do
  grep -q "\"name\": \"$n\"" $S/work/span.jsonl 2> /dev/null || files="$files $S/clips/$L/wav16/$n.wav"
done
( rc=0; [ -z "$files" ] || { nice -n 19 $R/venv/bin/python -I $S/bin/span1841.py $R/scripts $R/set $R/dl-ecapa $R/dl-whisper \
    $S/work/w-span $S/work/span.jsonl $files > $S/work/span.out 2> $S/work/span.err; rc=$?; }; echo $rc > $S/work/span.rc ) &
p1=$!
( nice -n 19 $R/venv/bin/python -I $R/scripts/measure1735.py clips $R/set $R/dl-ecapa $R/dl-whisper $S/work/w-clips \
    $S/clips/$L $S/work/measures.jsonl >> $S/work/measure.log 2>&1; echo $? > $S/work/clips.rc ) &
p2=$!
wait $p1; wait $p2
date -u +%FT%TZ > $S/work/done.$TOK
