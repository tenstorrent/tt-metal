#!/bin/bash
# t940: waits for each length's clips (the chain's `complete` marker, or the chain's end), then runs post940.sh, the
# VBench list and the summary for that length, and leaves <out folder>/post.done. Launched detached:
#   ttp detach post940 --idle-ok "waits on the t940 chain's clips" -- bash tt-project/t940/postwait940.sh
# A rerun is safe: post940.sh rewrites its files and fasth3-score --list skips clips already scored.
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$D/../.." && pwd); R=/home/smarton/fasth3/data/t940
for fr in ${T940_LENGTHS:-158 243}; do
  O=$R/out/f$fr
  until [ -e $O/complete ] || [ -e $D/chain940.done ]; do sleep 60; done
  n=$({ ls $O/*_off.mp4 2>/dev/null || true; } | wc -l)
  if [ "$n" -eq 0 ]; then echo "[t940] f$fr: no clips ($(TZ=America/Los_Angeles date '+%H:%M PST'))"; continue; fi
  $ROOT/tt-project/harness/bin/fasth3-cpu bash $D/post940.sh $fr > $O/post.log 2>&1; echo "[t940] f$fr post rc=$? ($(TZ=America/Los_Angeles date '+%H:%M PST'))"
  $ROOT/tt-project/harness/bin/fasth3-score --list $O/vb.list > $O/vb.out 2>&1; echo "[t940] f$fr vbench rc=$? ($(TZ=America/Los_Angeles date '+%H:%M PST'))"
  python3 -I $D/sum940.py $fr > $O/summary.txt 2>&1; echo "[t940] f$fr summary rc=$?"
  [ -e $O/complete ] && touch $O/post.done
done
