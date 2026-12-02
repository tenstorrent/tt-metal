#!/bin/bash
# pair1112.sh <seed>...   the playable pair of a seed: the Mystic 0.25 end of this box (task #1109's clip of the same
# commit, start noise, length and export) left, the fix candidate right, each 640 px wide under a label bar
# (1280x394), x264 veryfast crf 17, no sound. Host CPU only, through fasth3-cpu (cores 16-23, one process of this
# task at a time); run from the data folder's tmp. PAIR_RIGHT / PAIR_OUT / PAIR_T are for a dry run only.
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1112
O=/home/smarton/fasth3/private/fine-noise/repaint-layers
E=/home/smarton/fasth3/private/fine-noise/repaint-ltx-rt/clips
F=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf
export TTP_TASK_ID=${TTP_TASK_ID:-1112}
mkdir -p $R/tmp $O/pairs; cd $R/tmp
# PAIR_STRENGTH=050 or 100: the strength ladder's clip on the right instead of the 0.25 candidate (default 025)
N=${PAIR_STRENGTH:-025}; case $N in 025) ST=0.25 ;; 050) ST=0.5 ;; 100) ST=1.0 ;; *) echo "pair1112: PAIR_STRENGTH $N" >&2; exit 2 ;; esac
for s in "$@"; do
  l=$E/s025-f8-d-s$s.mp4
  r=${PAIR_RIGHT:-$O/clips/cand-mlpfile$N-ex4-i2v-10s-f8-dense-s$s.mp4}
  out=${PAIR_OUT:-$O/pairs/pair-mystic025-left-cand-mlpfile$N-right-ex4-s$s.mp4}
  [ -s "$l" ] && [ -s "$r" ] || { echo "pair1112: seed $s: a clip is missing ($l, $r)" >&2; exit 3; }
  box="pad=640:394:0:28:black,drawtext=fontfile=$F:x=8:y=6:fontsize=15:fontcolor=white:text"
  $P/harness/bin/fasth3-cpu ffmpeg -v error -y -i "$l" -i "$r" ${PAIR_T:+-t $PAIR_T} -filter_complex \
    "[0:v]scale=640:366,$box='Mystic 0.25 as served - seed $s - blx04'[a];[1:v]scale=640:366,$box='candidate - MLP-only Mystic file at $ST - seed $s - blx04'[b];[a][b]hstack=inputs=2[v]" \
    -map "[v]" -an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -threads 4 "$out.tmp.mp4"
  mv "$out.tmp.mp4" "$out"
  echo "pair1112: seed $s: $out ($(ffprobe -v error -select_streams v:0 -show_entries stream=width,height,nb_frames -of csv=p=0 "$out"))"
done
