#!/bin/bash
# t789 spike post-processing, CPU only (no device): contact sheets, VBench and the audio check of
# each low-res arm in ARMS (<k> or <k>s<scale digits>, e.g. "1 2 2s23") against the default schedule (k=0). 10Eros-Max, 6 s, dense, fox prompt, seeds 0-4.
# Output under /home/smarton/fasth3/data/t789/cmp: sheets/s<seed>.png (rows k=0, then ARMS in order; every 31st frame),
# sheets/detail_s<seed>.png (same rows; full-resolution centre crops of frames 62 and 124), vb/k<k>/vbench.txt,
# k<k>/audio.txt and k<k>/listen/*.wav. A rerun skips what is done.
set -u
P=/home/smarton/fasth3/tt-metal; D=$P/tt-project/t789; R=/home/smarton/fasth3/data/t789
C=/home/smarton/fasth3/data/t707; V=$C/vbench_env; O=$R/cmp; PAR=${PAR:-6}; PY=$P/python_env/bin/python
export VBENCH_CACHE_DIR=$C/vbench_cache TORCH_HOME=$C/vbench_cache/torch_hub HF_HOME=$C/vbench_cache/hf XDG_CACHE_HOME=$C/vbench_cache/xdg
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp
ARMS=${ARMS:-"1 2"}; first=${ARMS%% *}
mkdir -p $O/sheets $O/tmp $R/tmp; for k in $ARMS; do mkdir -p $O/vb/k$k; done
clip() { echo $R/out/eros8_f158_dense_k$1/t2v_fox_s$2.mp4; }
say() { echo "[post789 $(TZ=America/Los_Angeles date '+%H:%M PST')] $*"; }
for s in 0 1 2 3 4; do
  [ -s $O/sheets/s$s.png ] && [ -s $O/sheets/detail_s$s.png ] && continue
  ok=1
  for k in 0 $ARMS; do
    f=$(clip $k $s); [ -s $f ] || { say "no clip k$k s$s"; ok=0; break; }
    ffmpeg -v error -y -i $f -vf "select='not(mod(n\,31))',scale=448:256,tile=6x1" -frames:v 1 $O/tmp/row_k${k}_s$s.png < /dev/null || ok=0
    ffmpeg -v error -y -i $f -vf "select='eq(n\,62)+eq(n\,124)',crop=672:384,tile=2x1" -frames:v 1 $O/tmp/det_k${k}_s$s.png < /dev/null || ok=0
  done
  [ $ok = 1 ] || { say "sheet s$s skipped"; continue; }
  for n in row det; do
    o=$O/sheets/s$s.png; [ $n = det ] && o=$O/sheets/detail_s$s.png
    in=(); for k in 0 $ARMS; do in+=(-i $O/tmp/${n}_k${k}_s$s.png); done
    ffmpeg -v error -y "${in[@]}" -filter_complex vstack=inputs=$(( ${#in[@]} / 2 )) -frames:v 1 $o < /dev/null || say "sheet $n s$s failed"
  done
done
say "sheets: $(ls $O/sheets | wc -l) files"
one() { # <arm> <k> <tag> <dir>: one clip per process
  local arm=$1 k=$2 tag=$3 dir=$4 f t0; f=$(clip $k ${tag##*_s}); t0=$(date +%s)
  grep -qs '^VB ' $dir/${arm}_$tag.log && return 0
  [ -s $f ] || { say "no mp4 for k$k $tag"; return 1; }
  nice -n 19 $V/bin/python $P/tt-project/t444/vb444.py $f ${arm}_$tag > $dir/${arm}_$tag.log 2>&1 < /dev/null
  grep -qs '^VB ' $dir/${arm}_$tag.log && say "k$k $tag done in $(( $(date +%s) - t0 )) s" || say "k$k $tag FAILED: $(tail -1 $dir/${arm}_$tag.log | cut -c1-200)"
}
for pass in 1 2; do
  for s in 0 1 2 3 4; do
    for k in 0 $ARMS; do
      while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do wait -n; done
      if [ $k = 0 ]; then one hifi2 0 t2v_fox_s$s $O/vb/k$first & else one lofi $k t2v_fox_s$s $O/vb/k$k & fi
    done
  done
  wait
done
for k in $ARMS; do
  [ $k = $first ] || cp $O/vb/k$first/hifi2_*.log $O/vb/k$k/ 2>/dev/null
  mkdir -p $O/k$k; ln -sfn $R/out/eros8_f158_dense_k0 $O/k$k/out_hifi2; ln -sfn $R/out/eros8_f158_dense_k$k $O/k$k/out_lofi
  $PY $D/post789.py vb $k > $O/vb/k$k/sum.log 2>&1 || say "vbsum k$k rc=$?"
  ionice -c3 nice -n 15 $PY -u $D/post789.py audio $k > $O/k$k/audio.log 2>&1 || say "audio k$k rc=$?"
done
say "done"
