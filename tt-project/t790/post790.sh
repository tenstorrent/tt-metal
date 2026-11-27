#!/bin/bash
# t790 quality step (CPU only, niced; no device): for every clip the chain made (data/t790/out/<model>_f<frames>/
# seed<k>.mp4), VBench with #707's env and model cache (tt-project/t444/vb444.py, one clip per process, 4 at a
# time), contact sheets (8 frames of fasth3 over the same 8 of eros4, per length and seed), a full-size middle frame
# side by side, audio levels, then sum790.py's table. Clips with a result are skipped: it can be rerun.
set -o pipefail
P=/home/smarton/fasth3/tt-metal; D=$P/tt-project/t790; R=/home/smarton/fasth3/data/t790; C=/home/smarton/fasth3/data/t707
V=$C/vbench_env; O=$R/vb; Q=$R/sheets; PAR=${T790_PAR:-4}
export VBENCH_CACHE_DIR=$C/vbench_cache TORCH_HOME=$C/vbench_cache/torch_hub HF_HOME=$C/vbench_cache/hf XDG_CACHE_HOME=$C/vbench_cache/xdg
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp
mkdir -p $O $Q $R/tmp; cd $R
say() { echo "[post790 $(TZ=America/Los_Angeles date '+%H:%M:%S %Z')] $*"; }
one() { # one <unit> <seed>
  local tag=$1_s$2 f=$R/out/$1/seed$2.mp4
  grep -qs '^VB ' $O/$tag.log && return 0
  [ -s $f ] || return 0
  nice -n 19 $V/bin/python $P/tt-project/t444/vb444.py $f $tag > $O/$tag.log 2>&1
  grep -qs '^VB ' $O/$tag.log && say "$tag done" || say "$tag FAILED: $(tail -1 $O/$tag.log | cut -c1-200)"
}
for pass in 1 2; do
  for s in 0 1 2 3 4; do for u in fasth3_f158 eros4_f158 fasth3_f243 eros4_f243 fasth3sol_f158 fasth3sol_f243; do
    while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do wait -n; done
    one $u $s &
  done; done; wait
done
for fr in 158 243; do for s in 0 1 2 3 4; do
  a=$R/out/fasth3_f$fr/seed$s.mp4; b=$R/out/eros4_f$fr/seed$s.mp4; [ -s $a ] && [ -s $b ] || continue
  n=$((fr / 8)); m=$((fr / 2))
  nice -n 19 ffmpeg -v error -y -i $a -i $b -filter_complex \
    "[0:v]select='not(mod(n\,$n))',scale=448:256,tile=8x1[a];[1:v]select='not(mod(n\,$n))',scale=448:256,tile=8x1[b];[a][b]vstack" \
    -frames:v 1 -q:v 3 $Q/f${fr}_s$s.jpg < /dev/null
  nice -n 19 ffmpeg -v error -y -i $a -i $b -filter_complex \
    "[0:v]select='eq(n\,$m)'[a];[1:v]select='eq(n\,$m)'[b];[a][b]hstack" -frames:v 1 -q:v 3 $Q/mid_f${fr}_s$s.jpg < /dev/null
done; done
for fr in 158 243; do for s in 0 1 2 3 4; do  # dense over Sol, the same checkpoint and seed
  a=$R/out/fasth3_f$fr/seed$s.mp4; c=$R/out/fasth3sol_f$fr/seed$s.mp4; [ -s $a ] && [ -s $c ] || continue
  n=$((fr / 8))
  nice -n 19 ffmpeg -v error -y -i $a -i $c -filter_complex \
    "[0:v]select='not(mod(n\,$n))',scale=448:256,tile=8x1[a];[1:v]select='not(mod(n\,$n))',scale=448:256,tile=8x1[b];[a][b]vstack" \
    -frames:v 1 -q:v 3 $Q/sol_f${fr}_s$s.jpg < /dev/null
done; done
: > $Q/audio.txt
for f in $R/out/*/seed*.mp4; do
  echo "$f $(ffmpeg -hide_banner -nostats -i $f -vn -af volumedetect -f null - 2>&1 < /dev/null | grep -oE '(mean|max)_volume: [-0-9.]+ dB' | tr '\n' ' ')" >> $Q/audio.txt
done
python3 $D/sum790.py > $R/summary.txt 2>&1
say "sheets $(ls $Q/*.jpg 2>/dev/null | wc -l), VBench results $(grep -ls '^VB ' $O/*.log 2>/dev/null | wc -l), summary $R/summary.txt"
