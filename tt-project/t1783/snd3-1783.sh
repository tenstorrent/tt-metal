#!/bin/bash
# snd3-1783.sh: likeness (ECAPA cosine) and WER rows of job 3 (label sv3, the man scene), the way of snd1783.sh steps 1-2,
# and the table $D/rows/LIKENESS-sv3.md. Nothing runs on a device; the measure runs on yyz2-c31u02 at nice 19.
P=/home/smarton/fasth3/tt-metal/tt-project; HERE=$(cd "$(dirname "$0")" && pwd)
D=/home/smarton/fasth3/data/split-voice; BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08/t1783
H=yyz2-c31u02; R=/mnt/raid/smarton/fasth3-t1735; R6=/mnt/raid/smarton/fasth3-t1756
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"; TTP=$P/harness/bin/ttp; CPU=$P/harness/bin/fasth3-cpu
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
say() { echo "snd3-1783 $(date '+%H:%M:%S %Z'): $*"; }
rc=0
for J in sv3; do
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
$PY -I - $D/snd/t1783-sv3/measures.jsonl > $D/rows/LIKENESS-sv3.md <<'PYEOF' || rc=1
import sys, json, re, collections
arms = collections.OrderedDict([("em-manfl-10-f2r2-2p-va", "A  served, 2 + 2"), ("em-manfl-10-f4-eu-va", "C  served, one pass 4"),
                                ("ec-manfl-10-f2r2-2p-va", "D1 card, 2 + 2"), ("ec-manfl-10-f6-eu-va", "D0 card, one pass 6")])
rows = {}
for l in open(sys.argv[1]):
    r = json.loads(l)
    m = re.match(r"(.*)-s(\d+)(-w)?$", r["name"])
    if m and not m.group(3):
        rows[(m.group(1), int(m.group(2)))] = r
print("Likeness to the man's reference (line 0.68) and WER against the man set's line, job 3 (sv3), the man scene, seeds 42, 43, 44\n")
print("| arm | likeness 42 | 43 | 44 | mean | of 3 at 0.68 | to the woman (mean) | WER 42 | 43 | 44 | words |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for stem, name in arms.items():
    rs = [rows.get((stem, s)) for s in (42, 43, 44)]
    if not all(rs):
        print("| %s | missing: %s |" % (name, [s for s, r in zip((42, 43, 44), rs) if not r])); continue
    v = [r["sA"] for r in rs]
    print("| %s | %.3f | %.3f | %.3f | %.3f | %d | %.3f | %.2f | %.2f | %.2f | %s |" % (
        name, v[0], v[1], v[2], sum(v) / 3, sum(x >= 0.68 for x in v), sum(r["sB"] for r in rs) / 3,
        rs[0]["wer_line"], rs[1]["wer_line"], rs[2]["wer_line"], "/".join(str(r["words"]) for r in rs)))
PYEOF
say "END rc=$rc; table: $D/rows/LIKENESS-sv3.md"
exit $rc
