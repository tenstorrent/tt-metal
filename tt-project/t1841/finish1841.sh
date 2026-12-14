#!/bin/bash
# finish1841.sh: on the project host, after arm A of task 1841 has ended (the authors' Flash code as released, the
# reference voice run, 6 forwards and the decode, on yyz2-d26u08): fetch its clip and records, make the 16 kHz
# tracks, measure the voice likeness on yyz2-c21u08 (host CPUs only, nice 19, 8 threads, the measure of task 1735)
# and print the rows. A second call goes on where the first stopped. No chip access, no token.
# Rows: authors-s42 (the authors' track, out of their export's AAC), ours-a2-s42 (our port's track as measured in
# task 1808: 0.5184) and ours-a2-s42-aac<rate> (the same track through the same AAC step: what the codec alone moves).
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project
D=/home/smarton/fasth3/data/flash-voice-authors; F=$D/full; W=$D/snd; L=t1841-authors
A=yyz2-d26u08; AO=/home/smarton/fasth3-t1841/ref-voice-s42
H=yyz2-c21u08; R=/mnt/raid/smarton/fasth3-t1735; S=/mnt/raid/smarton/fasth3-t1841/snd
OURS=/home/smarton/fasth3/data/flash-voice-arms/out/vpic/a2/s42
SSH="ssh -o BatchMode=yes -o ConnectTimeout=12"
cpu=$P/harness/bin/fasth3-cpu
say() { echo "[finish1841 $(date -u +%FT%TZ)] $*"; }
mkdir -p $F $W/$L/wav16 $W/$L/wav
exec 9> $D/finish.lock; flock -n 9 || { say "another finish1841 runs"; exit 75; }
cd $P
# PRE=1: only our own rows (a check of the measure on this box before arm A ends)
PRE=${PRE:-0}
if [ $PRE != 1 ]; then
if [ ! -e $F/DONE ] || [ ! -s $F/authors-export.mp4 ]; then
  $SSH $A "test -e $AO/DONE" || { say "END arm A has no DONE; its log ends: $($SSH $A "tail -n 3 $AO/run.log" 2>&1 | cut -c1-400)"; exit 3; }
  ttp copy -- rsync -a --timeout=300 -e "$SSH" --include='authors-export.mp4' --include='*.json' --include='*.jsonl' \
    --include='run.log' --include='final-*.pt' --include='noise-*.pt' --include='forward0?.pt' --include='frames/' \
    --include='frames/0000.png' --include='frames/0008.png' --include='frames/0024.png' --include='frames/0120.png' \
    --include='frames/0242.png' --include='DONE' --exclude='*' $A:$AO/ $F/ || { say "END copy from $A failed"; exit 3; }
fi
[ -s $F/authors-export.mp4 ] || { say "END no authors-export.mp4 (the export failed? see $F/run.log; the track can be decoded again from final-audio-latents.pt)"; exit 3; }
say "fetched: $(ls $F | tr '\n' ' ' | cut -c1-300)"
info=$(ffprobe -v error -select_streams a:0 -show_entries stream=codec_name,sample_rate,channels,bit_rate,duration -of csv=p=0 $F/authors-export.mp4)
say "authors' sound stream (codec, rate, channels, seconds, bit rate): $info"
br=$(echo "$info" | awk -F, '{print $NF}'); case $br in ''|*[!0-9]*) br=128000 ;; esac
[ -s $W/$L/wav16/authors-s42.wav ] || $cpu ffmpeg -y -loglevel error -i $F/authors-export.mp4 -vn -ac 1 -ar 16000 $W/$L/wav16/authors-s42.wav || { say "END no track out of the export"; exit 3; }
fi
br=${br:-128000}; k=$((br / 1000))k
[ -s $W/$L/wav/ours-a2-s42.npy ] || cp $OURS/audio.npy $W/$L/wav/ours-a2-s42.npy
if [ ! -s $W/$L/wav16/ours-a2-s42-aac$k.wav ]; then
  $cpu ffmpeg -y -loglevel error -i $OURS/audio.wav -c:a aac -b:a $br $W/ours-a2-s42-$k.m4a \
    && $cpu ffmpeg -y -loglevel error -i $W/ours-a2-s42-$k.m4a -vn -ac 1 -ar 16000 $W/$L/wav16/ours-a2-s42-aac$k.wav || say "no AAC control (the row is left out)"
fi
if [ "$(cat $W/measures.jsonl 2> /dev/null | wc -l)" -lt "$(ls $W/$L/wav $W/$L/wav16 | grep -c '\.npy$\|\.wav$')" ]; then
  $SSH $H "mkdir -p $S/clips/$L $S/work" || { say "END no ssh to $H"; exit 75; }
  rsync -a --timeout=120 -e "$SSH" $W/$L/ $H:$S/clips/$L/ || { say "END copy to $H failed"; exit 3; }
  $SSH $H "cd $S/work && export HF_HOME=$R/hf-home HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 && flock -n $S/work/measure.lock nice -n 19 $R/venv/bin/python -I $R/scripts/measure1735.py clips $R/set $R/dl-ecapa $R/dl-whisper $S/work $S/clips/$L $S/work/measures.jsonl >> $S/work/measure.log 2>&1" \
    || say "measure failed: $($SSH $H "tail -n 5 $S/work/measure.log" | cut -c1-400)"
  rsync -a --timeout=120 -e "$SSH" $H:$S/work/measures.jsonl $W/measures.jsonl || { say "END no measures back"; exit 3; }
fi
python3 -I - $W/measures.jsonl << 'E'
import json, sys
for l in open(sys.argv[1]):
    r = json.loads(l)
    w = r.get("word_times") or []
    print("ROW", r["name"], "likeness", r.get("sA"), "whole", r.get("sA_whole"), "other voice", r.get("sB"), "wer", r.get("wer_line"),
          "seconds", r.get("dur_s"), "speech", r.get("span"), "words", len(w), "last word ends", w[-1][2] if w else None,
          "| text:", (r.get("text") or "")[:240])
E
say "END rows: $(cat $W/measures.jsonl | wc -l); frames in $F/frames, clip $F/authors-export.mp4"
