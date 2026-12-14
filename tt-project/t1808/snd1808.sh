#!/bin/bash
# snd1808.sh <label> <set/arm> [<set/arm> ...]: the sound rows of t1808's arms (from tt-project/t1793/snd1793.sh).
#  1 tracks  the pipeline's track of each clip ($D/out/<set>/<arm>/s<seed>/audio.npy, float32 [2, 324000] at 32 kHz)
#            as $D/snd/<label>/wav/<arm>-s<seed>.npy
#  2 spk     likeness (ECAPA cosine to the man's reference, `sA`) and the recognised words with task 1735's measure on
#            yyz2-c31u02 at nice 19, rows back as $D/snd/<label>/measures.jsonl
#  3 lufs    loudness (BS.1770) with t1760/tmp/lufs1763.py there, rows in $D/snd/<label>/lufs.jsonl
# One label per batch of arms (a label is measured once). Nothing runs on a device and nothing on blx04 but the copies.
# No FastH3 CPU job on yyz2-c31u02 after 20:15 PST 12-13: nothing is started after 20:00 PST.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project
D=/home/smarton/fasth3/data/flash-voice-arms
H=yyz2-c31u02; R=/mnt/raid/smarton/fasth3-t1735; R6=/mnt/raid/smarton/fasth3-t1793
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
say() { echo "snd1808 $(TZ=America/Los_Angeles date '+%H:%M:%S') PST: $*"; }
L=${1:?label}; shift
case $L in t1808-*) ;; *) echo "label t1808-*"; exit 2 ;; esac
[ "$(date +%s)" -lt 1797220800 ] || { say "END after 20:00 PST: nothing started on $H"; exit 8; }
W=$D/snd/$L; mkdir -p $W/wav; rc=0; n=0
for SA in "$@"; do
  A=${SA#*/}
  for S in 42 43 44; do
    [ -e $D/out/$SA/s$S/audio.npy ] || { say "no track for $SA seed $S"; continue; }
    [ -e $W/wav/$A-s$S.npy ] || cp $D/out/$SA/s$S/audio.npy $W/wav/$A-s$S.npy || rc=1
    n=$((n + 1))
  done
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
