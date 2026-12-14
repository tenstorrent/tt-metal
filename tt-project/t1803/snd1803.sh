#!/bin/bash
# snd1803.sh [label ...]: the voice, speech and loudness rows of this task's device jobs (labels of $D/out1803;
# default lh1), the way of t1783/snd5-1783.sh: the tracks go to yyz2-c31u02 as float32 arrays, task 1735's measure
# reads them at nice 19, t1760/tmp/lufs1763.py gives the loudness. Nothing runs on a device.
P=/home/smarton/fasth3/tt-metal/tt-project
D=/home/smarton/fasth3/data/split-voice
H=yyz2-c31u02; R=/mnt/raid/smarton/fasth3-t1735; R6=/mnt/raid/smarton/fasth3-t1756
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"; CPU=$P/harness/bin/fasth3-cpu
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
say() { echo "snd1803 $(TZ=America/Los_Angeles date '+%H:%M:%S %Z'): $*"; }
rc=0; have=""
for J in ${@:-lh1}; do
  L=t1803-$J; W=$D/snd/$L
  want=$(ls $D/out1803/$J/*.wav 2> /dev/null | wc -l)
  [ "$want" -gt 0 ] || { say "$J: no tracks here yet"; continue; }
  mkdir -p $W/wav; have="$have $L"
  $CPU $PY -I - $D/out1803/$J $W/wav <<'PYEOF' || { say "$J: wav to npy failed"; rc=1; continue; }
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
    $SSH $H "cd $R6/work && rm -f $R6/work/measures-$L.jsonl && export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 && flock -n $R6/work/measure-$L.lock nice -n 19 $R/venv/bin/python -I $R/scripts/measure1735.py clips $R/set $R/dl-ecapa $R/dl-whisper $R6/work $R6/clips/$L $R6/work/measures-$L.jsonl >> $R6/work/measure-$L.log 2>&1" \
      || { say "$J: measure failed: $($SSH $H "tail -n 5 $R6/work/measure-$L.log" | cut -c1-300)"; rc=1; continue; }
    rsync -a --timeout=120 -e "$SSH" $H:$R6/work/measures-$L.jsonl $W/measures.jsonl || rc=1
  fi
  say "$J: $(cat $W/measures.jsonl 2> /dev/null | wc -l) likeness rows"
done
[ -n "$have" ] || { say "nothing to read"; exit 1; }
$SSH $H "nice -n 19 $R/venv/bin/python -I - $R6/clips $have" < $P/t1760/tmp/lufs1763.py > $D/snd/lufs1803.tmp 2> $D/snd/lufs1803.err \
  && mv $D/snd/lufs1803.tmp $D/snd/lufs1803.jsonl || { say "lufs failed: $(tail -n 2 $D/snd/lufs1803.err | cut -c1-300)"; rc=1; }
say "lufs rows: $(grep -c '"label"' $D/snd/lufs1803.jsonl 2> /dev/null)"
say "done rc=$rc"
exit $rc
