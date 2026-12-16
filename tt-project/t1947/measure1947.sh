#!/bin/bash
# The voice measure of one job's sound, on yyz2-c31u02 host cores at nice 19 (task 1946's route: extra1946.py and
# measure1735.py clips). measure1947.sh <label> [chain name to wait for]. Rows come back to out/<label>/.
L=${1:?label}; WAITFOR=${2:-}
Q=/home/smarton/fasth3/data/t1947; O=$Q/out/$L/voice; R=/mnt/raid/smarton/fasth3-t1735; E=e1947-$L
H=yyz2-c31u02; S="ssh -o BatchMode=yes -o ConnectTimeout=20"
if [ -n "$WAITFOR" ]; then while [ ! -e $Q/$WAITFOR.done ]; do sleep 20; done; fi
ls $O/audio-*.npy > /dev/null 2>&1 || { echo "no sound files in $O"; exit 3; }
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
mkdir $T/wav; for f in $O/audio-*.npy; do n=$(basename $f); cp $f $T/wav/${n#audio-}; done
$S $H "mkdir -p $R/clips/$E/wav" || exit 1
rsync -a -e "$S" $T/wav/ $H:$R/clips/$E/wav/ || exit 1
$S $H "cd $R && nice -n 19 venv/bin/python -I scripts/extra1946.py clips/$E work/extra-$E.jsonl && nice -n 19 venv/bin/python -I scripts/measure1735.py clips set dl-ecapa dl-whisper work clips/$E work/measures-$E.jsonl > work/measures-$E.log 2>&1" || { echo "measure failed"; exit 1; }
rsync -a -e "$S" $H:$R/work/extra-$E.jsonl $H:$R/work/measures-$E.jsonl $Q/out/$L/ || exit 1
python3 - $Q/out/$L/measures-$E.jsonl <<'PY'
import json, sys
for l in open(sys.argv[1]):
    r = json.loads(l)
    print("MEASURE", r["name"], "sB", r.get("sB"), "sA", r.get("sA"), "sB_whole", r.get("sB_whole"), "words", r.get("words"), "wer_line", r.get("wer_line"))
PY
echo MEASURE_DONE
