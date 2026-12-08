#!/bin/bash
# post1463.sh: task #1463, the rows of arms M-dev, M-host and M-dev2 against the author's clip A (task 1445), after
# the device job. CPU only, one process at a time through fasth3-cpu; a rerun skips what exists. From t1456/post1456.sh.
# post1463.sh [<k of the arms, default 1>]. Rows: Y (dark.py on the raw export), L and the step rows (steps1429.py),
# P and the per-frame luma and sheets (post1463.py). Ends with 'post1463: done rc=<n>'.
set -o pipefail
K=${1:-1}; T=/home/smarton/fasth3/tt-metal/tt-project; D=$T/t1463; Q=/home/smarton/fasth3/data/t1463; R=$Q/post
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$T/harness/bin/fasth3-cpu; CHAT=/home/smarton/chat-run
PIC=$CHAT/chili/ex4-first.jpg; M5=$T/t1345/measure1345.py; FR=/home/smarton/fasth3/data/t1444/frames; E=ex4s-n243-f6-e-s44
A=/home/smarton/fasth3/data/t1445/out/flasha1
mkdir -p $R/fr $R/clips $R/dark $R/steps $R/tmp $R/log
log() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*" | tee -a $R/log/post.log; }
fail=0; ARGS=()
arm() {  # <short name> <arm folder>: links, raw export, row Y
  local s=$1 dir=$2 y n c
  y=$(ls $dir/frames/*-$E.yuv 2>/dev/null | head -1)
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
arm A $A; arm mdev $Q/out/mdev$K; arm mhost $Q/out/mhost$K; arm mdevb $Q/out/mdevb$K
steps mdev-vs-A "$Y_A" "$Y_mdev"; steps mhost-vs-A "$Y_A" "$Y_mhost"; steps mdevb-vs-A "$Y_A" "$Y_mdevb"
steps mdevb-vs-mdev "$Y_mdev" "$Y_mdevb"; steps mhost-vs-mdev "$Y_mdev" "$Y_mhost"
"$CPU" "$PY" -I "$D/post1463.py" "$R" "${ARGS[@]}" > "$R/tmp/measure.out" 2>> "$R/log/measure.err" </dev/null \
  && mv -f "$R/tmp/measure.out" "$R/measure.out" || { log "FAILED post1463.py: $(tail -2 $R/log/measure.err | cut -c1-300)"; fail=1; }
for j in $Q/out/m*$K/readback.json $Q/out/m*$K/readback.error.json; do [ -s "$j" ] && log "read-back record: $j ($(wc -c < $j) bytes)"; done
log "post1463: done rc=$fail"
exit $fail
