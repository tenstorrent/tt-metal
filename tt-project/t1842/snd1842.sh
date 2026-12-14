#!/bin/bash
# snd1842.sh: RULE-1809's line 8 on the 4-forward voice pair of task 1842 (c4o against c4, tree 721c4cfd08d2): the
# likeness of each clip's voice to the reference voice, measured as tt-project/t1809/snd1809.sh does (ECAPA cosine,
# tt-project/t1735/measure1735.py on yyz2-c31u02's CPUs, one process at nice 19), into $D/4f/snd/t1809-voice/measures.jsonl
# (the path judge1809.py reads). Run as: ttp lock --cpu yyz2-c31u02 -- bash tt-project/t1842/snd1842.sh
set -u
D=/home/smarton/fasth3/data/flash-ref-overhead; O=$D/out/tree-721c4cfd08d2
H=yyz2-c31u02; R=/mnt/raid/smarton/fasth3-t1735; R6=/mnt/raid/smarton/fasth3-t1809
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
say() { echo "snd1842 $(TZ=America/Los_Angeles date '+%H:%M:%S') PST: $*"; }
L=t1842-voice; W=$D/4f/snd/t1809-voice; mkdir -p $W/wav
for M in c4o c4; do for S in 42 43 44; do
  [ -e $W/wav/$M-s$S.npy ] || cp $O/$M/s$S/audio.npy $W/wav/$M-s$S.npy || { say "no audio of $M s$S"; exit 3; }
done; done
$SSH $H "mkdir -p $R6/clips/$L/wav $R6/work" || { say "no ssh to $H"; exit 75; }
rsync -a --timeout=120 -e "$SSH" $W/wav/ $H:$R6/clips/$L/wav/ || { say "copy to $H failed"; exit 1; }
$SSH $H "cd $R6/work && export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 && flock -n $R6/work/measure-$L.lock nice -n 19 $R/venv/bin/python -I $R/scripts/measure1735.py clips $R/set $R/dl-ecapa $R/dl-whisper $R6/work $R6/clips/$L $R6/work/measures-$L.jsonl >> $R6/work/measure-$L.log 2>&1" \
  || { say "measure failed: $($SSH $H "tail -n 5 $R6/work/measure-$L.log" | cut -c1-300)"; exit 1; }
rsync -a --timeout=120 -e "$SSH" $H:$R6/work/measures-$L.jsonl $W/measures.jsonl || exit 1
say "$(wc -l < $W/measures.jsonl) likeness rows"
