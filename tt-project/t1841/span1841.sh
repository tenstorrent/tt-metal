#!/bin/bash
# span1841.sh (task 1841): fixed-window likeness rows (span1841.py) of the early read's tracks on yyz2-c21u08, CPU,
# nice 19, 8 threads, about 2-4 min. Rows: /home/smarton/fasth3/data/flash-voice-authors/snd-early/span.jsonl
# Use: span1841.sh [name ...]   (default: every track in wav16 not yet in span.jsonl)
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project
W=/home/smarton/fasth3/data/flash-voice-authors/snd-early; L=t1841-early
H=yyz2-c21u08; R=/mnt/raid/smarton/fasth3-t1735; T=/mnt/raid/smarton/fasth3-t1841; S=$T/snd
SSH="ssh -o BatchMode=yes -o ConnectTimeout=12"
touch $W/span.jsonl
names="$*"
[ -n "$names" ] || names=$(for w in $W/$L/wav16/*.wav; do n=$(basename $w .wav); grep -q "\"name\": \"$n\"" $W/span.jsonl || echo $n; done)
[ -n "$names" ] || { echo "span1841: nothing new"; exit 0; }
files=""; for n in $names; do files="$files $S/clips/$L/wav16/$n.wav"; done
rsync -a --timeout=120 -e "$SSH" $W/$L/ $H:$S/clips/$L/ || { echo "span1841: copy to $H failed"; exit 3; }
rsync -a --timeout=120 -e "$SSH" $P/t1841/span1841.py $H:$T/bin/span1841.py || { echo "span1841: script copy failed"; exit 3; }
$SSH $H "cd $S/work && export HF_HOME=$R/hf-home HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 && flock -w 600 $S/work/measure.lock nice -n 19 $R/venv/bin/python -I $T/bin/span1841.py $R/scripts $R/set $R/dl-ecapa $R/dl-whisper $S/work $S/work/span-early.jsonl $files 2> $S/work/span-early.err | grep SPANROW" > $W/span.new
rc=${PIPESTATUS[0]}
sed 's/^SPANROW //' $W/span.new >> $W/span.jsonl; cat $W/span.new | cut -c1-600
[ -s $W/span.new ] || { echo "span1841: no rows (rc $rc): $($SSH $H "tail -n 5 $S/work/span-early.err" | cut -c1-500)"; exit 6; }
echo "span1841: END rows $(wc -l < $W/span.jsonl)"
