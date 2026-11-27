#!/bin/bash
# t790 quality step (CPU only, niced; no device): for every clip the chain made (data/t790/out/<model>_f<frames>/
# seed<k>.mp4), VBench through harness/bin/fasth3-score (one clip after another),
# contact sheets (8 frames of fasth3 over the same 8 of eros4, per length and seed), a full-size middle frame
# side by side, audio levels, then sum790.py's table. Clips with a result are skipped: it can be rerun.
set -o pipefail
P=/home/smarton/fasth3/tt-metal; D=$P/tt-project/t790; R=/home/smarton/fasth3/data/t790; C=/home/smarton/fasth3/data/t707
O=$R/vb; Q=$R/sheets; export TMPDIR=$R/tmp
# blx04 serves users (user msg 1108): VBench goes through harness/bin/fasth3-score (4 places, CPUs 24-31); the
# ffmpeg sheets run at nice 19 on CPUs 16-23
taskset -cp 16-23 $$ > /dev/null; renice -n 19 $$ > /dev/null
mkdir -p $O $Q $R/tmp; cd $R
say() { echo "[post790 $(TZ=America/Los_Angeles date '+%H:%M:%S %Z')] $*"; }
L=$O/.list; [ -z "$T790_NOSCORE" ] || L=/dev/null  # T790_NOSCORE=1: sheets and summary only
: > $L
# A unit is scored once its job is done. 10Eros-Max and Sol clips get four dimensions (dynamic_degree doubles a clip's
# time and was 1.0 on every FastH3 clip). Sol at 243 frames is not scored (#794: pre-fix runs do not repeat, speed only).
V4=subject_consistency,background_consistency,imaging_quality,motion_smoothness
for u in eros4_f158 eros4_f243 fasth3sol_f158 fasth3_f158 fasth3_f243; do for s in 0 1 2 3 4; do
  [ -e $R/out/$u/done.r5 ] && [ -s $R/out/$u/seed$s.mp4 ] || continue
  [ $u$s = fasth3_f2434 ] && [ -d /proc/3897145 ] && continue  # run 3028's scorer still has this clip
  case $u in fasth3_*) d=-;; *) d=$V4;; esac
  echo "$R/out/$u/seed$s.mp4 ${u}_s$s $d $O/${u}_s$s.log" >> $L
done; done
[ -n "$T790_NOSCORE" ] || for pass in 1 2; do  # the second pass retries the clips that failed
  $P/tt-project/harness/bin/fasth3-score --list $O/.list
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
