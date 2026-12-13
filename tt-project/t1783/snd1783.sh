#!/bin/bash
# snd1783.sh: the sound rows of task 1783's two jobs (sv1: served file B, A, C, A-w; sv2: card file D0 to D3).
#  1 tracks  the 16-bit wav beside each clip ($D/out/<job>/<clip>.wav) as float32 [2, 324000] in
#            $D/snd/t1783-<job>/wav/<clip>.npy (no lane: its float copies are not waited for)
#  2 spk     likeness (ECAPA cosine) and WER with task 1735's measure on yyz2-c31u02 at nice 19 (the way of
#            t1760/spk1760.sh, labels t1783-sv1 and t1783-sv2), rows back as $D/snd/t1783-<job>/measures.jsonl
#  3 lufs    loudness (BS.1770) with t1760/tmp/lufs1763.py there, rows in $D/snd/lufs.jsonl
#  4 local   peak, clipped share, noise floor, hiss and the spectrogram pictures (snd1783.py, through fasth3-cpu)
# Steps that are done are skipped, so a second call goes on. Nothing runs on a device and nothing on blx04 but step 4.
P=/home/smarton/fasth3/tt-metal/tt-project; HERE=$(cd "$(dirname "$0")" && pwd)
D=/home/smarton/fasth3/data/split-voice; BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08/t1783
H=yyz2-c31u02; R=/mnt/raid/smarton/fasth3-t1735; R6=/mnt/raid/smarton/fasth3-t1756
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"; TTP=$P/harness/bin/ttp; CPU=$P/harness/bin/fasth3-cpu
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
say() { echo "snd1783 $(date '+%H:%M:%S %Z'): $*"; }
rc=0
for J in sv1 sv2; do
  L=t1783-$J; W=$D/snd/$L; mkdir -p $W/wav
  want=$(ls $D/out/$J/*.wav 2> /dev/null | wc -l)
  # the tracks: the 16-bit wav the tree wrote beside each clip (what a user hears), as float [2, n] for the measure.
  # The float copies on the lane ($T/out/$J/frames/<clip>.audio.npy) are not fetched: the lane is not waited for.
  $PY -I - $D/out/$J $W/wav <<'PYEOF' || { say "$J: wav to npy failed"; rc=1; continue; }
import sys, glob, os, wave
import numpy as np
for f in sorted(glob.glob(sys.argv[1] + "/*.wav")):
    o = os.path.join(sys.argv[2], os.path.basename(f)[:-4] + ".npy")
    if os.path.exists(o):
        continue
    w = wave.open(f)
    assert w.getsampwidth() == 2 and w.getframerate() == 32000, f
    x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").reshape(-1, w.getnchannels()).T
    np.save(o + ".tmp.npy", (x / 32768.0).astype(np.float32))
    os.replace(o + ".tmp.npy", o)
PYEOF
  say "$J: $(ls $W/wav | wc -l) tracks of $want here"
  if [ "$(cat $W/measures.jsonl 2> /dev/null | wc -l)" -lt "$want" ]; then
    $SSH $H "mkdir -p $R6/clips/$L/wav $R6/work" || { say "$J: no ssh to $H"; rc=1; continue; }
    rsync -a --timeout=120 -e "$SSH" $W/wav/ $H:$R6/clips/$L/wav/ || { say "$J: copy to $H failed"; rc=1; continue; }
    $SSH $H "cd $R6/work && export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 && flock -n $R6/work/measure-$L.lock nice -n 19 $R/venv/bin/python -I $R/scripts/measure1735.py clips $R/set $R/dl-ecapa $R/dl-whisper $R6/work $R6/clips/$L $R6/work/measures-$L.jsonl >> $R6/work/measure-$L.log 2>&1" \
      || { say "$J: measure failed: $($SSH $H "tail -n 5 $R6/work/measure-$L.log" | cut -c1-300)"; rc=1; continue; }
    rsync -a --timeout=120 -e "$SSH" $H:$R6/work/measures-$L.jsonl $W/measures.jsonl || rc=1
  fi
  say "$J: $(cat $W/measures.jsonl 2> /dev/null | wc -l) likeness rows"
done
if [ ! -s $D/snd/lufs.jsonl ] || [ "$(grep -c '"lufs"' $D/snd/lufs.jsonl)" -lt 23 ]; then
  $SSH $H "nice -n 19 $R/venv/bin/python -I - $R6/clips t1783-sv1 t1783-sv2" < $P/t1760/tmp/lufs1763.py > $D/snd/lufs.tmp 2> $D/snd/lufs.err \
    && mv $D/snd/lufs.tmp $D/snd/lufs.jsonl || { say "lufs failed: $(tail -n 2 $D/snd/lufs.err | cut -c1-300)"; rc=1; }
fi
say "lufs rows: $(grep -c '"label"' $D/snd/lufs.jsonl 2> /dev/null)"
$CPU $PY $HERE/snd1783.py $D > $D/snd/local.log 2>&1 || { say "snd1783.py failed: $(tail -n 3 $D/snd/local.log | cut -c1-300)"; rc=1; }
say "END rc=$rc; table: $D/rows/SOUND.md"
exit $rc
