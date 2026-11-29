#!/bin/bash
# verdict1006.sh <clip folder>: the CPU part of t1006's verdict, one process at a time through fasth3-cpu (cores 16-23):
# timing tables, sheet images, audio (raw and after sulphur's export) and the background-stability rows (t990/bgstab.py)
# of sol against def, sol against full and def against full, then the page. VBench is apart (fasth3-score --list); run
# `vbsum1006.py /home/smarton/fasth3/data/t1006` and `sheet1006.py html` again when it is in. A rerun resumes.
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; T=$R/tt-project/t1006; D=/home/smarton/fasth3/data/t1006
S=/home/smarton/fasth3/private/t1006-sol-fullres; O=${1:?clip folder}
CPU=$R/tt-project/harness/bin/fasth3-cpu; PY=$R/python_env/bin/python
mkdir -p "$D/bg" "$S"
rc=0
( cd "$T" && python3 sum1006.py "$O/results.jsonl" > "$D/sum.txt" && python3 fasth3_ab.py table "$O/results.jsonl" > "$D/table.txt" \
  && { python3 fasth3_ab.py table "$O/results.jsonl" --reconcile def sol forwards | "$R/tt-project/harness/bin/fasth3-reconcile" > "$D/reconcile.txt" 2>&1; echo "reconcile rc=$?" >> "$D/reconcile.txt"; } ) || { rc=1; echo "failed: timing tables"; }
"$CPU" "$PY" -I "$T/sheet1006.py" frames "$O" || { rc=1; echo "failed: sheet images"; }
"$CPU" "$PY" -I "$T/audio1006.py" "$O" > "$D/audio.log" 2>&1 || { rc=1; echo "failed: audio: $(tail -1 "$D/audio.log")"; }
for pair in sol-vs-def sol-vs-full def-vs-full; do
  arm=${pair%%-vs-*}; ref=${pair##*-vs-}
  [ -s "$D/bg/$pair.done" ] && continue
  mkdir -p "$S/bg/$pair"
  if "$CPU" "$PY" "$R/tt-project/t990/bgstab.py" "$O" "$O" --dense-glob "${ref}_s*.mp4" --arm-glob "${arm}_s*.mp4" --cell "$pair" \
      --out "$D/bg/$pair.jsonl" --viz "$S/bg/$pair" > "$D/bg/$pair.log" 2>&1; then
    wc -l < "$D/bg/$pair.jsonl" > "$D/bg/$pair.done"; echo "done: $pair $(cat "$D/bg/$pair.done") rows"
  else
    rc=1; echo "failed: $pair: $(tail -1 "$D/bg/$pair.log")"
  fi
done
python3 "$T/bgsum1006.py" "$D" > /dev/null || { rc=1; echo "failed: bgsum"; }
python3 "$T/vbsum1006.py" "$D" > /dev/null 2>&1 || echo "vbsum: no scores yet"
python3 "$T/sheet1006.py" html || rc=1
echo "verdict1006 finished rc=$rc"
exit $rc
