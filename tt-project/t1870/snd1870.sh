#!/bin/bash
# snd1870.sh: the voice likeness of task 1870's five clips (seed 42), the route of tt-project/t1842/snd1842.sh:
# ECAPA cosine with tt-project/t1735/measure1735.py on yyz2-c31u02's CPUs (one process, nice 19, 8 threads), plus the
# cosine against this case's own reference voice file (snd1870.py). CPU only. Files on that host: under
# /mnt/raid/smarton/fasth3-t1809 (clips/t1870-voice, work/*t1870*), as tasks 1809 and 1842 kept theirs.
# Run as: ttp lock --cpu yyz2-c31u02 -- bash tt-project/t1870/snd1870.sh
set -u
C=/home/smarton/fasth3/tt-metal/tt-project/t1870
P=/home/smarton/fasth3/data/flash-fl-voice-packet/reads; V=/home/smarton/fasth3/data/flash-voice-authors/in/voice/voice.wav
H=yyz2-c31u02; R=/mnt/raid/smarton/fasth3-t1735; R6=/mnt/raid/smarton/fasth3-t1809
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
say() { echo "snd1870 $(TZ=America/Los_Angeles date '+%H:%M:%S') PST: $*"; }
L=t1870-voice; W=$P/snd; mkdir -p $W/wav
for M in v6 t6 v4 t4 p6; do
  [ -e $W/wav/$M-s42.npy ] || cp $P/audio/$M/s42/audio.npy $W/wav/$M-s42.npy || { say "no audio of $M"; exit 3; }
done
$SSH $H "mkdir -p $R6/clips/$L/wav $R6/clips/$L/bin $R6/work" || { say "no ssh to $H"; exit 75; }
rsync -a --timeout=120 -e "$SSH" $W/wav/ $H:$R6/clips/$L/wav/ || { say "copy to $H failed"; exit 1; }
rsync -a --timeout=120 -e "$SSH" $C/snd1870.py $V $H:$R6/clips/$L/bin/ || { say "copy to $H failed"; exit 1; }
$SSH $H "cd $R6/work && export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 && flock -n $R6/work/measure-$L.lock nice -n 19 timeout 250 $R/venv/bin/python -I $R6/clips/$L/bin/snd1870.py $R/scripts $R/set $R/dl-ecapa $R/dl-whisper $R6/work $R6/clips/$L $R6/clips/$L/bin/voice.wav $R6/work/measures-$L.jsonl $R6/work/voice-$L.jsonl >> $R6/work/measure-$L.log 2>&1" \
  || { say "measure failed: $($SSH $H "tail -n 5 $R6/work/measure-$L.log" | cut -c1-400)"; exit 1; }
rsync -a --timeout=120 -e "$SSH" $H:$R6/work/measures-$L.jsonl $W/measures.jsonl || exit 1
rsync -a --timeout=120 -e "$SSH" $H:$R6/work/voice-$L.jsonl $W/voice.jsonl || exit 1
say "$(wc -l < $W/measures.jsonl) likeness rows"
