#!/bin/bash
# snd1793.sh: the sound rows of task 1793's two cells (labels t1793-voice, t1793-pics; cell = ref, twin = fl; seeds 42-44).
#  1 tracks  the pipeline's track of each clip ($D/out/<cell>/<mode>/s<seed>/audio.npy, float32 [2, 324000] at 32 kHz)
#            as $D/snd/t1793-<cell>/wav/<mode>-s<seed>.npy
#  2 spk     likeness (ECAPA cosine to the man's reference, `sA`) and the recognised words with task 1735's measure on
#            yyz2-c31u02 at nice 19 (the way of t1783/snd1783.sh), rows back as $D/snd/t1793-<cell>/measures.jsonl
#  3 lufs    loudness (BS.1770) with t1760/tmp/lufs1763.py there, rows in $D/snd/lufs.jsonl
# Steps that are done are skipped. Nothing runs on a device and nothing on blx04 but the copies.
P=/home/smarton/fasth3/tt-metal/tt-project
D=/home/smarton/fasth3/data/flash-ref-weights
H=yyz2-c31u02; R=/mnt/raid/smarton/fasth3-t1735; R6=/mnt/raid/smarton/fasth3-t1793
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
say() { echo "snd1793 $(TZ=America/Los_Angeles date '+%H:%M:%S') PST: $*"; }
rc=0
for J in voice pics; do
  L=t1793-$J; W=$D/snd/$L; mkdir -p $W/wav
  for M in ref fl; do for S in 42 43 44; do
    [ -e $W/wav/$M-s$S.npy ] || cp $D/out/$J/$M/s$S/audio.npy $W/wav/$M-s$S.npy || rc=1
  done; done
  if [ "$(cat $W/measures.jsonl 2> /dev/null | wc -l)" -lt 6 ]; then
    $SSH $H "mkdir -p $R6/clips/$L/wav $R6/work" || { say "$J: no ssh to $H"; rc=1; continue; }
    rsync -a --timeout=120 -e "$SSH" $W/wav/ $H:$R6/clips/$L/wav/ || { say "$J: copy to $H failed"; rc=1; continue; }
    $SSH $H "cd $R6/work && export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 && flock -n $R6/work/measure-$L.lock nice -n 19 $R/venv/bin/python -I $R/scripts/measure1735.py clips $R/set $R/dl-ecapa $R/dl-whisper $R6/work $R6/clips/$L $R6/work/measures-$L.jsonl >> $R6/work/measure-$L.log 2>&1" \
      || { say "$J: measure failed: $($SSH $H "tail -n 5 $R6/work/measure-$L.log" | cut -c1-300)"; rc=1; continue; }
    rsync -a --timeout=120 -e "$SSH" $H:$R6/work/measures-$L.jsonl $W/measures.jsonl || rc=1
  fi
  say "$J: $(cat $W/measures.jsonl 2> /dev/null | wc -l) likeness rows"
done
if [ ! -s $D/snd/lufs.jsonl ] || [ "$(grep -c '"lufs"' $D/snd/lufs.jsonl)" -lt 12 ]; then
  $SSH $H "nice -n 19 $R/venv/bin/python -I - $R6/clips t1793-voice t1793-pics" < $P/t1760/tmp/lufs1763.py > $D/snd/lufs.tmp 2> $D/snd/lufs.err \
    && mv $D/snd/lufs.tmp $D/snd/lufs.jsonl || { say "lufs failed: $(tail -n 2 $D/snd/lufs.err | cut -c1-300)"; rc=1; }
fi
say "lufs rows: $(grep -c '"label"' $D/snd/lufs.jsonl 2> /dev/null)"
say "END rc=$rc"
exit $rc
