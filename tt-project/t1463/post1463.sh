#!/bin/bash
# post1463.sh: task #1463, the rows of arms M-dev, M-host and M-dev2 against the author's clip A (task 1445), after
# the device job. CPU only, one process at a time through fasth3-cpu; a rerun skips what exists. From t1456/post1456.sh.
# post1463.sh [<k of the arms, default 1>]. Rows: Y (dark.py on the raw export), L and the step rows (steps1429.py),
# P and the per-frame luma and sheets (post1463.py). Ends with 'post1463: done rc=<n>'.
set -o pipefail
K=${1:-1}; T=/home/smarton/fasth3/tt-metal/tt-project; D=$T/t1463; Q=/home/smarton/fasth3/data/t1463; R=$Q/post
[ "$K" != 2 ] || R=$Q/post2   # label 2: the swaps' jobs of chain c1463b (arms flashw2a, e2e2b, flashx2b)
[ "$K" != 3 ] || R=$Q/post3   # label 3: the one job of chain c1463c on the head after the release() fix (arms e2e3c, flashw3c)
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$T/harness/bin/fasth3-cpu; CHAT=/home/smarton/chat-run
PIC=$CHAT/chili/ex4-first.jpg; M5=$T/t1345/measure1345.py; FR=/home/smarton/fasth3/data/t1444/frames; E=ex4s-n243-f6-e-s44
A=/home/smarton/fasth3/data/t1445/out/flasha1
mkdir -p $R/fr $R/clips $R/dark $R/steps $R/tmp $R/log
log() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*" | tee -a $R/log/post.log; }
fail=0; ARGS=()
arm() {  # <short name> <arm folder>: links, raw export, row Y
  local s=$1 dir=$2 e=${3:-$E} y n c
  y=$(ls $dir/frames/*-$e.yuv 2>/dev/null | head -1)
  [ -s "$y" ] || { log "MISSING $s: no frames in $dir"; fail=1; return; }
  n=$(basename $y .yuv)
  ln -sf "$y" "$R/fr/$n.yuv"; ln -sf "$dir/frames/$n.audio.npy" "$R/fr/$n.aud.npy"
  ARGS+=("$s=$y=$dir/$n.rows.npy"); eval "Y_$s=$R/fr/$n.yuv"
  c=$R/clips/$n-raw.mp4
  [ -s "$c" ] || "$CPU" "$PY" -I "$M5" export "$R/fr/$n.yuv" "$FR/ex4-first.png" "$R/clips" --arms raw >> "$R/log/export.log" 2>&1 </dev/null \
    || { log "FAILED export $n"; fail=1; return; }
  [ -s "$R/dark/$s.txt" ] || { env T1419=1 "$CPU" "$PY" -I "$CHAT/dark.py" "$PIC" "$c" > "$R/tmp/$s.dark.txt" 2>> "$R/log/dark.err" </dev/null \
    && mv -f "$R/tmp/$s.dark.txt" "$R/dark/$s.txt" || { log "FAILED dark $s"; fail=1; }; }
  log "Y $s: $(grep -a 'mean Y' "$R/dark/$s.txt" 2>/dev/null | head -1 | cut -c1-200)"
}
steps() {  # <out name> <reference yuv> <arm yuv>
  [ -s "$2" ] && [ -s "$3" ] || return 0
  [ -s "$R/steps/$1.json" ] || { "$CPU" "$PY" -I "$T/t1429/steps1429.py" rows "$R/tmp/$1.json" "$2" "$3" "$FR/ex4-first.png" "$FR/ex4-last.png" >> "$R/log/steps.log" 2>&1 </dev/null \
    && mv -f "$R/tmp/$1.json" "$R/steps/$1.json" || { log "FAILED steps $1"; fail=1; return; }; }
  log "steps $1: $("$PY" -I -c "
import json, sys
d = json.load(open(sys.argv[1]))
print({k: d[k] for k in ('psnr_last_vs_last_picture', 'psnr_first_vs_start_picture', 'pcc_vs_S', 'psnr_vs_S_mean') if k in d})" "$R/steps/$1.json" 2>&1 | cut -c1-300)"
}
if [ "$K" = 3 ]; then
  # The head after the release() fix: W1 with no hand step in the rig (H1 against H0), Flash after the way back (F2
  # against F1), and each clip against the same clip of job 748 on the head before the fix: that job's lossless frames
  # are gone, so by the denoised latents (rows.npy) and the mp4's sha256 (summary). No export and no luma rows here.
  WC=$Q/out/flashw3c; WA=$Q/out/flashw2a; H=hex4s-n243-f8-e-s44
  PAIRS=("H1-vs-H0=$WC/frames/flashw3c-$H-H1.yuv=$WC/frames/flashw3c-$H-H0.yuv=$WC/flashw3c-$H-H1.rows.npy=$WC/flashw3c-$H-H0.rows.npy"
    "F2-vs-F1=$WC/frames/flashw3c-$E-F2.yuv=$WC/frames/flashw3c-$E-F1.yuv=$WC/flashw3c-$E-F2.rows.npy=$WC/flashw3c-$E-F1.rows.npy"
    "F1-vs-job748=$WC/frames/flashw3c-$E-F1.yuv=$WA/frames/flashw2a-$E-F1.yuv=$WC/flashw3c-$E-F1.rows.npy=$WA/flashw2a-$E-F1.rows.npy"
    "F2-vs-job748=$WC/frames/flashw3c-$E-F2.yuv=$WA/frames/flashw2a-$E-F2.yuv=$WC/flashw3c-$E-F2.rows.npy=$WA/flashw2a-$E-F2.rows.npy"
    "H0-vs-job748=$WC/frames/flashw3c-$H-H0.yuv=$WA/frames/flashw2a-$H-H0.yuv=$WC/flashw3c-$H-H0.rows.npy=$WA/flashw2a-$H-H0.rows.npy"
    "H1-vs-job748=$WC/frames/flashw3c-$H-H1.yuv=$WA/frames/flashw2a-$H-H1.yuv=$WC/flashw3c-$H-H1.rows.npy=$WA/flashw2a-$H-H1.rows.npy")
  "$CPU" "$PY" -I "$D/post1463.py" pairs "$R/tmp/pairs.json" "${PAIRS[@]}" > "$R/tmp/pairs.out" 2>> "$R/log/measure.err" </dev/null \
    && mv -f "$R/tmp/pairs.json" "$R/pairs.json" || { log "FAILED pairs: $(tail -2 $R/log/measure.err | cut -c1-300)"; fail=1; }
  crc=$(cat $D/c1463c.done 2>/dev/null || echo none)
  note="kept in out/flashw3c (chain rc $crc, rows rc $fail: a rerun needs them)"
  if [ "$crc" = 0 ] && [ $fail = 0 ] && [ -s "$R/pairs.json" ]; then
    [ ! -d "$WC/frames" ] || rm -rf "$WC/frames"
    note="deleted (out/flashw3c)"
  fi
  "$CPU" "$PY" -I "$D/post1463.py" summary3 "$R" "$Q/out" "$D/c1463c" "$note" > "$R/tmp/summary.txt" 2>> "$R/log/measure.err" </dev/null \
    || echo "post1463 3: the summary script failed: see $R/log/measure.err, $R/pairs.json" > "$R/tmp/summary.txt"
  mv -f "$R/tmp/summary.txt" "$R/summary.txt"
  log "post1463: done rc=$fail"
  exit $fail
fi
if [ "$K" = 2 ]; then
  # F1 (the land head's row-Y clip) against A by job 1's rows; then clip against clip, frame for frame: F1 and job 1's
  # mhost1, H1 and H0 (W1), F2 and F1 (rule 5.6), F3 and F1 (W2); a one-screen summary; then the lossless frames of
  # both jobs go (only when the chain and these rows ended clean: a rerun needs them otherwise).
  WA=$Q/out/flashw2a; WX=$Q/out/flashx2b; H=hex4s-n243-f8-e-s44; J1=$Q/out/mhost1
  arm A $A; arm F1 $WA $E-F1; arm F2 $WA $E-F2
  steps F1-vs-A "$Y_A" "$Y_F1"; steps F2-vs-A "$Y_A" "$Y_F2"
  "$CPU" "$PY" -I "$D/post1463.py" "$R" "${ARGS[@]}" > "$R/tmp/measure.out" 2>> "$R/log/measure.err" </dev/null \
    && mv -f "$R/tmp/measure.out" "$R/measure.out" || { log "FAILED post1463.py: $(tail -2 $R/log/measure.err | cut -c1-300)"; fail=1; }
  PAIRS=("F1-vs-mhost1=$WA/frames/flashw2a-$E-F1.yuv=$J1/frames/mhost1-$E.yuv=$WA/flashw2a-$E-F1.rows.npy=$J1/mhost1-$E.rows.npy"
    "H1-vs-H0=$WA/frames/flashw2a-$H-H1.yuv=$WA/frames/flashw2a-$H-H0.yuv=$WA/flashw2a-$H-H1.rows.npy=$WA/flashw2a-$H-H0.rows.npy"
    "F2-vs-F1=$WA/frames/flashw2a-$E-F2.yuv=$WA/frames/flashw2a-$E-F1.yuv=$WA/flashw2a-$E-F2.rows.npy=$WA/flashw2a-$E-F1.rows.npy"
    "F3-vs-F1=$WX/frames/flashx2b-$E-F3.yuv=$WA/frames/flashw2a-$E-F1.yuv=$WX/flashx2b-$E-F3.rows.npy=$WA/flashw2a-$E-F1.rows.npy")
  "$CPU" "$PY" -I "$D/post1463.py" pairs "$R/tmp/pairs.json" "${PAIRS[@]}" > "$R/tmp/pairs.out" 2>> "$R/log/measure.err" </dev/null \
    && mv -f "$R/tmp/pairs.json" "$R/pairs.json" || { log "FAILED pairs: $(tail -2 $R/log/measure.err | cut -c1-300)"; fail=1; }
  crc=$(cat $D/c1463b.done 2>/dev/null || echo none)
  note="kept (chain rc $crc, rows rc $fail: a rerun needs them)"
  if [ "$crc" = 0 ] && [ $fail = 0 ] && [ -s "$R/pairs.json" ]; then
    for d in $Q/out/mdev1 $Q/out/mhost1 $Q/out/mdevb1 $WA $WX; do [ ! -d "$d/frames" ] || rm -rf "$d/frames"; done
    note="deleted for both jobs (out/mdev1, mhost1, mdevb1, flashw2a, flashx2b)"
  fi
  "$CPU" "$PY" -I "$D/post1463.py" summary "$R" "$Q/out" "$D/c1463b" "$note" > "$R/tmp/summary.txt" 2>> "$R/log/measure.err" </dev/null \
    || echo "post1463 2: the summary script failed: see $R/log/measure.err, $R/pairs.json, $R/measure.out" > "$R/tmp/summary.txt"
  mv -f "$R/tmp/summary.txt" "$R/summary.txt"
  log "post1463: done rc=$fail"
  exit $fail
fi
arm A $A; arm mdev $Q/out/mdev$K; arm mhost $Q/out/mhost$K; arm mdevb $Q/out/mdevb$K
steps mdev-vs-A "$Y_A" "$Y_mdev"; steps mhost-vs-A "$Y_A" "$Y_mhost"; steps mdevb-vs-A "$Y_A" "$Y_mdevb"
steps mdevb-vs-mdev "$Y_mdev" "$Y_mdevb"; steps mhost-vs-mdev "$Y_mdev" "$Y_mhost"
"$CPU" "$PY" -I "$D/post1463.py" "$R" "${ARGS[@]}" > "$R/tmp/measure.out" 2>> "$R/log/measure.err" </dev/null \
  && mv -f "$R/tmp/measure.out" "$R/measure.out" || { log "FAILED post1463.py: $(tail -2 $R/log/measure.err | cut -c1-300)"; fail=1; }
for j in $Q/out/m*$K/readback.json $Q/out/m*$K/readback.error.json; do [ -s "$j" ] && log "read-back record: $j ($(wc -c < $j) bytes)"; done
log "post1463: done rc=$fail"
exit $fail
