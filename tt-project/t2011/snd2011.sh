#!/bin/bash
# snd2011.sh <label> <arm>:<seed> [<arm>:<seed> ...]: speech and voice rows of t2011's clips (from t1808/snd1808.sh).
#  1 tracks  the pipeline's track of each clip ($Q/out/<arm>/s<seed>/audio.npy, float32 [2, 324000] at 32 kHz)
#            as $Q/snd/<label>/wav/<arm>-s<seed>.npy
#  2 spk     likeness (ECAPA cosine to the man's reference, `sA`) and the recognised words with task 1735's measure on
#            yyz2-c31u02 (host CPUs only, nice 19), rows back as $Q/snd/<label>/measures.jsonl
#  3 lufs    loudness (BS.1770) with t1760/tmp/lufs1763.py there, rows in $Q/snd/<label>/lufs.jsonl
# One label per batch of clips (a label is measured once). Nothing runs on a device and nothing on blx04 but the copies.
# Before a call: `ttp occupancy yyz2-c31u02 --step test` must not exit 75.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project
Q=/home/smarton/fasth3/data/t2011
H=yyz2-c31u02; R=/mnt/raid/smarton/fasth3-t1735; R6=/mnt/raid/smarton/fasth3-t1793
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
say() { echo "snd2011 $(TZ=America/Los_Angeles date '+%H:%M:%S') PST: $*"; }
L=${1:?label}; shift
case $L in t2011-*) ;; *) echo "label t2011-*"; exit 2 ;; esac
W=$Q/snd/$L; mkdir -p $W/wav; rc=0; n=0
for AS in "$@"; do
  A=${AS%%:*}; S=${AS##*:}
  [ -e $Q/out/$A/s$S/audio.npy ] || { say "no track for $A seed $S"; continue; }
  [ -e $W/wav/$A-s$S.npy ] || cp $Q/out/$A/s$S/audio.npy $W/wav/$A-s$S.npy || rc=1
  n=$((n + 1))
done
[ $n -gt 0 ] || { say "END no tracks"; exit 3; }
if [ "$(cat $W/measures.jsonl 2> /dev/null | wc -l)" -lt $n ]; then
  $SSH $H "mkdir -p $R6/clips/$L/wav $R6/work" || { say "END no ssh to $H"; exit 75; }
  rsync -a --timeout=120 -e "$SSH" $W/wav/ $H:$R6/clips/$L/wav/ || { say "END copy to $H failed"; exit 3; }
  $SSH $H "cd $R6/work && export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 && flock -n $R6/work/measure-$L.lock nice -n 19 $R/venv/bin/python -I $R/scripts/measure1735.py clips $R/set $R/dl-ecapa $R/dl-whisper $R6/work $R6/clips/$L $R6/work/measures-$L.jsonl >> $R6/work/measure-$L.log 2>&1" \
    || { say "measure failed: $($SSH $H "tail -n 5 $R6/work/measure-$L.log" | cut -c1-300)"; rc=1; }
  rsync -a --timeout=120 -e "$SSH" $H:$R6/work/measures-$L.jsonl $W/measures.jsonl || rc=1
fi
say "$(cat $W/measures.jsonl 2> /dev/null | wc -l) likeness rows of $n"
if [ ! -s $W/lufs.jsonl ] || [ "$(grep -c '"label"' $W/lufs.jsonl)" -lt $n ]; then
  $SSH $H "nice -n 19 $R/venv/bin/python -I - $R6/clips $L" < $P/t1760/tmp/lufs1763.py > $W/lufs.tmp 2> $W/lufs.err \
    && mv $W/lufs.tmp $W/lufs.jsonl || { say "lufs failed: $(tail -n 2 $W/lufs.err | cut -c1-300)"; rc=1; }
fi
say "lufs rows: $(grep -c '"label"' $W/lufs.jsonl 2> /dev/null)"
say "END rc=$rc"
exit $rc
