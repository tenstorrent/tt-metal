#!/bin/bash
# t811: print what a worker needs to judge the e2e job of chain811.sh (read-only on the job's files; it opens no
# device). It also writes two frames of the head arm's first clip as PNGs for the tile-seam look.
# Usage: bash judge811.sh    (from anywhere; takes under a minute)
O=/home/smarton/fasth3/data/t811/out; T=/home/smarton/fasth3/tt-metal/tt-project
echo "== chain"; tail -4 $T/t811/chain811.log | cut -c1-200; echo "chain811.done=$(cat $T/t811/chain811.done 2>/dev/null)"
for a in head base; do
  L=$(ls -t $O/run-$a.*.log 2>/dev/null | head -1); [ -n "$L" ] || { echo "== $a: no log"; continue; }
  echo "== $a: $L ok=$([ -e $O/$a.ok ] && echo yes || echo no)"; sed -n 1p $L | cut -c1-200
  grep -nE -m1 'error|Error|ERROR|FAILED|Traceback|refus' $L | cut -c1-240
  grep -E '^=+ .* in [0-9.]+s' $L | tail -1; grep -E '^\[t811\]' $L | tail -2
  [ -s $O/rows-$a.jsonl ] && python3 - $O/rows-$a.jsonl <<'PY'
import json, sys
K = ("run label frames steps create_s warmup_s generate_s files_s prompt_to_files_s mp4_mux_s stage_encoder_s "
     "stage_denoising_s stage_vae_s stage_audio_s other_s step_median_s step_min_s step_max_s deterministic clip_mean").split()
for line in open(sys.argv[1]):
    r = json.loads(line)
    print({k: r[k] for k in K if k in r}); print("  other keys:", sorted(set(r) - set(K)))
PY
  echo "-- md5 $a"; cat $O/md5-$a.txt 2>/dev/null
done
cmp -s $O/md5-head.txt $O/md5-base.txt && echo "== head and base md5 files: same" || echo "== head and base md5 files: differ or missing"
if [ -s $O/head-run0.y4m ]; then
  head -c 80 $O/head-run0.y4m | head -1 | cut -c1-80
  $T/harness/bin/fasth3-cpu ffmpeg -v error -y -i $O/head-run0.y4m -vf "select='eq(n,20)+eq(n,120)'" -vsync 0 $O/head-frame-%d.png
  ls -la $O/head-frame-*.png
fi
