#!/bin/bash
# t808 post-processing, CPU only (no device), from t789's post789.sh: contact sheets, stills, the quality check and
# VBench of each arm in ARMS (e.g. "2t 2u 5t 5u") against the full-size default schedule (k0) of the same folder.
#   FRAMES=158 FW=8 ARMS="2t 5t" post808.sh
# Output under /home/smarton/fasth3/data/t808/cmp/f<frames>_fw<forwards>: sheets/k<arm>.png (one per arm: a row per
# seed, every 31st frame), sheets/detail_s<seed>.png (rows k0 then ARMS; full-resolution centre crops of two
# frames), stills/k<arm>_s0.png (the mid frame), quality.json + quality.txt, vb/k<arm>/vbench.txt. A rerun skips
# what is done; post.done holds the exit code.
set -u
P=/home/smarton/fasth3/tt-metal; D=$P/tt-project/t808; R=/home/smarton/fasth3/data/t808
C=/home/smarton/fasth3/data/t707; V=$C/vbench_env; PAR=${PAR:-1}; PY=$P/python_env/bin/python
FRAMES=${FRAMES:-158}; FW=${FW:-8}; ARMS=${ARMS:-"2t 5t"}; first=${ARMS%% *}
O=$R/cmp/f${FRAMES}_fw$FW; OUT=$R/out/f${FRAMES}_fw$FW
export VBENCH_CACHE_DIR=$C/vbench_cache TORCH_HOME=$C/vbench_cache/torch_hub HF_HOME=$C/vbench_cache/hf XDG_CACHE_HOME=$C/vbench_cache/xdg
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp
mkdir -p $O/sheets $O/stills $O/tmp $R/tmp; for k in $ARMS; do mkdir -p $O/vb/k$k; done
rm -f $O/post.done; FAIL=0
# blx04 serves users: the frame grabs and the quality rows run at nice 19 on CPUs 16-23 with 4 threads (the
# coordinator's rule of 06:20 PST 11-27); VBench goes through harness/bin/fasth3-score (CPUs 24-31, 4 places)
taskset -cp 16-23 $$ > /dev/null; renice -n 19 $$ > /dev/null
clip() { echo $OUT/k$1/t2v_fox_s$2.mp4; }
say() { echo "[post808 $(TZ=America/Los_Angeles date '+%H:%M PST')] $*"; }
mid=$((FRAMES / 2)); q1=$((FRAMES * 2 / 5)); q2=$((FRAMES * 4 / 5))
for k in 0 $ARMS; do
  for s in 0 1 2 3 4; do
    f=$(clip $k $s); [ -s $f ] || { say "no clip k$k s$s"; FAIL=1; continue; }
    [ -s $O/tmp/row_k${k}_s$s.png ] || ffmpeg -v error -y -i $f -vf "select='not(mod(n\,31))',scale=448:256,tile=6x1" -frames:v 1 $O/tmp/row_k${k}_s$s.png < /dev/null || FAIL=1
    [ -s $O/tmp/det_k${k}_s$s.png ] || ffmpeg -v error -y -i $f -vf "select='eq(n\,$q1)+eq(n\,$q2)',crop=672:384,tile=2x1" -frames:v 1 $O/tmp/det_k${k}_s$s.png < /dev/null || FAIL=1
  done
  [ -s $O/stills/k${k}_s0.png ] || ffmpeg -v error -y -i $(clip $k 0) -vf "select='eq(n\,$mid)'" -frames:v 1 $O/stills/k${k}_s0.png < /dev/null || FAIL=1
  in=(); for s in 0 1 2 3 4; do [ -s $O/tmp/row_k${k}_s$s.png ] && in+=(-i $O/tmp/row_k${k}_s$s.png); done
  [ ${#in[@]} -lt 4 ] || ffmpeg -v error -y "${in[@]}" -filter_complex vstack=inputs=$(( ${#in[@]} / 2 )) -frames:v 1 $O/sheets/k$k.png < /dev/null || FAIL=1
done
for s in 0 1 2 3 4; do
  in=(); for k in 0 $ARMS; do [ -s $O/tmp/det_k${k}_s$s.png ] && in+=(-i $O/tmp/det_k${k}_s$s.png); done
  [ ${#in[@]} -lt 4 ] || ffmpeg -v error -y "${in[@]}" -filter_complex vstack=inputs=$(( ${#in[@]} / 2 )) -frames:v 1 $O/sheets/detail_s$s.png < /dev/null || FAIL=1
done
say "sheets: $(ls $O/sheets | wc -l) files, stills: $(ls $O/stills | wc -l)"
$P/tt-project/harness/bin/fasth3-cpu $PY $D/post808.py quality $FRAMES $FW $ARMS > $O/quality.txt 2>&1 || { say "quality rc=$?"; FAIL=1; }
say "quality: $(grep -c 'per seed' $O/quality.txt) arms"
one() { # <hifi2|lofi> <arm> <tag> <dir>: one clip per process
  local name=$1 k=$2 tag=$3 dir=$4 f t0; f=$(clip $k ${tag##*_s}); t0=$(date +%s)
  grep -qs '^VB ' $dir/${name}_$tag.log && return 0
  [ -s $f ] || { say "no mp4 for k$k $tag"; return 1; }
  $P/tt-project/harness/bin/fasth3-score $f ${name}_$tag > $dir/${name}_$tag.log 2>&1 < /dev/null
  grep -qs '^VB ' $dir/${name}_$tag.log && say "k$k $tag done in $(( $(date +%s) - t0 )) s" || say "k$k $tag FAILED: $(tail -1 $dir/${name}_$tag.log | cut -c1-200)"
}
if [ "${VB:-1}" = 0 ]; then # sheets and quality rows only; VBench comes in a later run
  say "done without VBench fail=$FAIL"
  ttp progress report $([ $FAIL = 0 ] && echo result || echo failure) --key t808-quality-$FW-${ARMS// /+} "post808 f$FRAMES fw$FW $ARMS quality rows, no VBench, fail=$FAIL" || true
  exit $FAIL
fi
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
  $PY $D/post808.py vb $FRAMES $FW $k > $O/vb/k$k/sum.log 2>&1 || { say "vbsum k$k rc=$?"; FAIL=1; }
done
say "done fail=$FAIL"; echo $FAIL > $O/post.done
ttp progress report $([ $FAIL = 0 ] && echo result || echo failure) --key t808-post-$FW-${ARMS// /+} "post808 f$FRAMES fw$FW $ARMS fail=$FAIL" || true
exit $FAIL
