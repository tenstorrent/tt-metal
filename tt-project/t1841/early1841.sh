#!/bin/bash
# early1841.sh (task 1841): the early read of the authors' voice likeness, from the forwards arm A has saved so far.
# For each saved forwardNN.pt of arm A (yyz2-d26u08) and for the same forwards of our port's device dump (arm a2,
# seed 42): the model's clean-sound estimate at that forward (xa + sigma * va), decoded with the authors' audio
# decoder in the rig on yyz2-d30u08 (CPU only, 4 threads, nice 19, under `ttp lock --cpu` if it is free within 15 s), then the voice likeness
# on yyz2-c21u08 with the measure of task 1735 (as finish1841.sh does it). Our port's rows say how far an estimate at
# forward k is from the final number (0.518): that is the calibration of the authors' early rows.
# Run again after each new forward: finished decodes and measures are kept. Rows: EARLYROW <name> likeness ...
# Not a render: it runs no forward. Nothing here touches arm A's process.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project
D=/home/smarton/fasth3/data/flash-voice-authors; F=$D/full; W=$D/snd-early; L=t1841-early
A=yyz2-d26u08; AO=/home/smarton/fasth3-t1841/ref-voice-s42
B=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-t1841; E=$T/early
H=yyz2-c21u08; R=/mnt/raid/smarton/fasth3-t1735; S=/mnt/raid/smarton/fasth3-t1841/snd
SSH="ssh -o BatchMode=yes -o ConnectTimeout=12"
cpu=$P/harness/bin/fasth3-cpu
say() { echo "[early1841 $(date -u +%FT%TZ)] $*"; }
mkdir -p $F $W/raw $W/$L/wav16
exec 9> $D/early.lock; flock -n 9 || { say "another early1841 runs"; exit 75; }
cd $P; export PATH=$P/harness/bin:$PATH TTP_PROJECT=${TTP_PROJECT:-$P}  # the daemon runs this as a step of pass1841.sh too
# 1. the forwards arm A has saved (a box that does not answer: go on with what is here)
ttp copy -- rsync -a --timeout=300 -e "$SSH" --include='forward0?.pt' --include='progress.jsonl' --exclude='*' $A:$AO/ $F/ \
  || say "no copy from $A now: using the forwards in $F"
items=""
for f in $F/forward0?.pt; do
  [ -s "$f" ] || continue
  n=$(basename $f .pt); k=$((10#${n#forward} + 1))
  items="$items authors-s42-est$k=pt:$E/in/$n.pt"
done
[ -n "$items" ] || { say "END no saved forward of arm A here"; exit 3; }
for k in 1 2 3 4 5 6; do items="$items ours-a2-s42-est$k=npy:$T/dev/out/a2-s42:$((k - 1))"; done
items="$items ours-a2-s42-dec=rows:$T/dev/out/a2-s42/final-audio.npy"
# 2. decode in the rig on yyz2-d30u08
$SSH $B "mkdir -p $E/in $E/wav" || { say "END no ssh to $B"; exit 75; }
ttp copy -- rsync -a --timeout=300 -e "$SSH" --include='forward0?.pt' --exclude='*' $F/ $B:$E/in/ || { say "END copy to $B failed"; exit 3; }
rsync -a --timeout=120 -e "$SSH" $P/t1841/early1841.py $B:$E/early1841.py || { say "END copy to $B failed"; exit 3; }
rcmd="cd $E && todo=''; for it in $items; do n=\${it%%=*}; [ -s wav/\$n.wav ] || todo=\"\$todo \$it\"; done; \
  [ -z \"\$todo\" ] && { echo 'nothing new to decode'; exit 0; }; \
  nice -n 19 env -i PATH=/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  $T/venv/bin/python -I $E/early1841.py --audio-vae $T/model/audio_vae --out $E/wav \$todo >> $E/early.log 2> $E/early.err; rc=\$?; \
  grep EARLY $E/early.log | tail -n 20 | cut -c1-420; [ \$rc = 0 ] || { echo \"decode rc \$rc\"; tail -n 20 $E/early.err | cut -c1-300; }; exit \$rc"
# The box lock only to start (bin/fasth3-lanes.txt, BROKER BOXES: CPU-only work never waits on it more than 5 minutes,
# then runs without it at nice 19 with a note). Quad's 12 h job holds it since 22:14 PST 12-14 and run 7614 waited
# over 5 min from 22:25 PST: from then on the wait here is 15 s (LOCKWAIT), so the read fits the daemon's 600 s.
ttp lock --timeout ${LOCKWAIT:-15} --cpu yyz2-d30u08 -- $SSH $B "$rcmd"; rc=$?
if [ $rc = 75 ]; then say "NOLOCK the lock of $B is busy: the decode runs without it (CPU only, 4 threads, nice 19)"; $SSH $B "$rcmd"; rc=$?; fi
[ $rc = 0 ] || { say "END decode on $B: rc $rc"; exit $([ $rc = 75 ] && echo 75 || echo 3); }
rsync -a --timeout=300 -e "$SSH" --include='*.wav' --exclude='*' $B:$E/wav/ $W/raw/ || { say "END no tracks back from $B"; exit 3; }
rsync -a --timeout=60 -e "$SSH" $B:$E/early.log $W/early.log
# 3. 16 kHz mono tracks, then the measure on yyz2-c21u08
for w in $W/raw/*.wav; do
  n=$(basename $w)
  [ -s $W/$L/wav16/$n ] || $cpu ffmpeg -y -loglevel error -i $w -vn -ac 1 -ar 16000 $W/$L/wav16/$n || say "no 16 kHz track of $n"
done
if [ "$(cat $W/measures.jsonl 2> /dev/null | wc -l)" -lt "$(ls $W/$L/wav16 | grep -c '\.wav$')" ]; then
  $SSH $H "mkdir -p $S/clips/$L $S/work" || { say "END no ssh to $H"; exit 75; }
  rsync -a --timeout=120 -e "$SSH" $W/$L/ $H:$S/clips/$L/ || { say "END copy to $H failed"; exit 3; }
  $SSH $H "cd $S/work && export HF_HOME=$R/hf-home HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 && flock -n $S/work/measure.lock nice -n 19 $R/venv/bin/python -I $R/scripts/measure1735.py clips $R/set $R/dl-ecapa $R/dl-whisper $S/work $S/clips/$L $S/work/measures-early.jsonl >> $S/work/measure-early.log 2>&1" \
    || say "measure failed: $($SSH $H "tail -n 5 $S/work/measure-early.log" | cut -c1-400)"
  rsync -a --timeout=120 -e "$SSH" $H:$S/work/measures-early.jsonl $W/measures.jsonl || { say "END no measures back"; exit 3; }
fi
python3 -I - $W/measures.jsonl << 'E'
import json, sys
rows = {}
for l in open(sys.argv[1]):
    r = json.loads(l)
    rows[r["name"]] = r
for n in sorted(rows):
    r = rows[n]
    print("EARLYROW", n, "likeness", r.get("sA"), "whole", r.get("sA_whole"), "other voice", r.get("sB"), "wer", r.get("wer_line"),
          "seconds", r.get("dur_s"), "| text:", (r.get("text") or "")[:120])
E
say "END rows: $(cat $W/measures.jsonl | wc -l); tracks in $W/raw"
