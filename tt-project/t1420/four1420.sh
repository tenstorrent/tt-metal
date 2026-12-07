#!/bin/bash
# four1420.sh: the four-way table of the model accuracy method, part 4, at 4 s (107 frames), hedgehog ex4, seeds 42 43 44:
# authors' code on CPU | tt-metal main | ours with the speed defaults off (O) | ours as served (S), one start noise per seed.
# Per seed one folder four-s<seed> with all four clips measured by one call of post1420.sh (the difference videos and crops
# of ref, O and S are linked from the seed's post folder, main's are made), then the before-encode notes with main beside.
# Clips: task 1419's (tt-project/t1419/run1419.sh; main = tree 87a83b29395d, blx04 job 505). No device job.
set -u
ROOT=/home/smarton/fasth3/tt-metal; T=$ROOT/tt-project/t1420
D=/home/smarton/fasth3/data/t1420; C=/home/smarton/fasth3/data/t1419/post/clips; Y=/home/smarton/fasth3/data/t1419/out
PY="/home/smarton/fasth3/data/t1124/venv-ref/bin/python -I"
rc=0
for pair in 42:post2-yyz2-d30u08-s42:ref-yyz2-d30u08-s42 43:post-yyz2-d35u02-s43:ref-yyz2-d35u02-s43 44:post-yyz2-d30u08-s44:ref-yyz2-d30u08-s44; do
  IFS=: read -r s P R <<< "$pair"
  O=$D/four-s$s; mkdir -p "$O"
  for n in ref hfo hfs; do
    for f in stack-$n-s$s.mp4 diff-$n-s$s.mp4 crops-$n-s$s.png; do [ -e "$O/$f" ] || ln -s "$D/$P/$f" "$O/$f"; done
  done
  n=ex4s-n107-f8-a-s$s
  if [ ! -f "$O/DONE" ]; then
    OUT=$O REFDIR=$D/$R REFCLIP=$D/$P/ref-s$s.mp4 "$T/post1420.sh" "$s" main-s$s=$C/main-hf-$n-raw.mp4 \
      hfo-s$s=$C/hfo-$n-raw.mp4 hfs-s$s=$C/hfs-$n-raw.mp4 > "$O/post.log" 2>&1 || rc=1
  fi
  tw=(main=$Y/mhf/frames/main-hf-$n.yuv hfo=$Y/hfo/hfo-$n.yuv hfs=$Y/hfs/hfs-$n.yuv hfa=$Y/hfa/hfa-$n.yuv)
  [ -s "$O/more.txt" ] || { "$ROOT/tt-project/harness/bin/fasth3-cpu" $PY "$T/more1420.py" "$O/more.json" "$D/$R/frames" \
    "${tw[@]}" > "$O/more.tmp" 2> "$O/more.err" && mv "$O/more.tmp" "$O/more.txt" || rc=1; }
  [ -s "$O/dcurve.txt" ] || { "$ROOT/tt-project/harness/bin/fasth3-cpu" $PY "$T/dcurve1420.py" "$D/$R/frames" \
    "${tw[@]}" > "$O/dcurve.tmp" 2> "$O/dcurve.err" && mv "$O/dcurve.tmp" "$O/dcurve.txt" || rc=1; }
  echo "seed $s: rc so far $rc"
  [ -n "${TTP_RUN_DIR:-}" ] && "$ROOT/tt-project/harness/bin/ttp" progress report result --key "four-s$s" "four-way inputs of seed $s (rc $rc)" > /dev/null 2>&1
done
$PY "$T/rows1420.py" "$D/four-s42" "$D/four-s43" "$D/four-s44" > "$D/TABLE-fourway.tmp" && mv "$D/TABLE-fourway.tmp" "$D/TABLE-fourway.txt" || rc=1
exit $rc
