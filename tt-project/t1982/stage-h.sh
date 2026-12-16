#!/bin/bash
# Task 1982: after job H (hybrid short voice twins, seeds 42/45/47): copy the 6 short-prompt tracks (3 card from task 1966's job Q, 3 hybrid) to yyz2-c31u02,
# read there on CPU (nice 19; run it under ttp lock --cpu yyz2-c31u02): whose1959 (voice B on the span and the line), read1966.py (words, LUFS, peak), extra1946 (clipped share);
# rows fetched to data/t1982/rows; wav pairs (32 kHz, 16-bit) to private/t1966-card-file/short-prompt/.
set -eu
D=/home/smarton/fasth3/data/t1966; K=/home/smarton/fasth3/tt-metal/tt-project; Z=/home/smarton/fasth3/data/t1982
H=yyz2-c31u02; B=/mnt/raid/smarton/fasth3-t1735; R=$B/t1982
S=$Z/stage; rm -rf "$S"; mkdir -p "$S/cardv" "$S/hybv" "$Z/rows" /home/smarton/fasth3/private/t1966-card-file/short-prompt
: > $S/list.tsv
for s in 42 45 47; do
  cp $D/out/q/card-voice4/audio-short-f4-s$s.npy $S/cardv/short-f4-s$s.npy
  cp $D/out/h/hybrid-voice4/audio-short-f4-s$s.npy $S/hybv/short-f4-s$s.npy
  printf 'card-short-f4-s%s\tt1982/wav/cardv/short-f4-s%s.npy\t-\t-\tvoice\t%s\t4\tshort\tcard ref2va file\n' $s $s $s >> $S/list.tsv
  printf 'hybrid-short-f4-s%s\tt1982/wav/hybv/short-f4-s%s.npy\t-\t-\tvoice\t%s\t4\tshort\thybrid v1t file\n' $s $s $s >> $S/list.tsv
done
[ "$(ls $S/cardv $S/hybv | grep -c npy)" = 6 ]
ssh -o BatchMode=yes $H "rm -rf $R; mkdir -p $R/wav $R/out"
rsync -a -e "ssh -o BatchMode=yes" "$S/cardv" "$S/hybv" $H:$R/wav/
rsync -a -e "ssh -o BatchMode=yes" $K/t1959/whose1959.py $S/list.tsv $K/t1966/read1966.py $K/t1946/extra1946.py /home/smarton/fasth3/data/t1942/in/voiceB-ref.wav $H:$R/
ssh -o BatchMode=yes $H "cd $B && nice -n 19 venv/bin/python -I $R/whose1959.py $B $R/list.tsv $R/out > $R/whose.log 2>&1; echo whose rc=\$?"
ssh -o BatchMode=yes $H "cd $B && nice -n 19 venv/bin/python -I $R/read1966.py $R/voiceB-ref.wav $R/readv.jsonl card=$R/out/rows.jsonl=$R/wav/cardv hybrid=$R/out/rows.jsonl=$R/wav/hybv > $R/readv.log 2>&1; echo readv rc=\$?"
ssh -o BatchMode=yes $H "mkdir -p $R/x/wav; cp $R/wav/cardv/*.npy $R/x/wav/ 2>/dev/null; for f in $R/wav/cardv/*.npy; do mv $R/x/wav/\$(basename \$f) $R/x/wav/card-\$(basename \$f); done; for f in $R/wav/hybv/*.npy; do cp \$f $R/x/wav/hybrid-\$(basename \$f); done; cd $B && nice -n 19 venv/bin/python -I $R/extra1946.py $R/x $R/extra.jsonl; echo extra rc=\$?"
rsync -a -e "ssh -o BatchMode=yes" $H:$R/out $H:$R/whose.log $H:$R/readv.jsonl $H:$R/readv.log $H:$R/extra.jsonl "$Z/rows/"
/home/smarton/fasth3/tt-metal/python_env/bin/python -I - <<'P'
import numpy as np, wave, glob, os
Z="/home/smarton/fasth3/data/t1982/stage"; O="/home/smarton/fasth3/private/t1966-card-file/short-prompt"
for f in ("card","hybrid"):
    for s in (42,45,47):
        x=np.load(f"{Z}/{'cardv' if f=='card' else 'hybv'}/short-f4-s{s}.npy",allow_pickle=False).astype(np.float64)
        x=np.atleast_2d(x); nch=x.shape[0]
        x=np.clip(x,-1,1); pcm=(x.T*32767).astype("<i2")
        with wave.open(f"{O}/{f}-short-s{s}.wav","wb") as w:
            w.setnchannels(nch); w.setsampwidth(2); w.setframerate(32000); w.writeframes(pcm.tobytes())
print("wavs", len(glob.glob(O+"/*.wav")))
P
echo staged-h-done
