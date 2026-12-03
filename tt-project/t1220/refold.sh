#!/bin/bash
# refold.sh: CPU-only re-measure for task #1220, run again each time clips land. Reads task #1205's and task #1216's kept
# clips (read only) and writes only under /home/smarton/fasth3/private/lx-chain-runaway. Over 2 minutes with 20 clips:
# start it detached, never in a foreground tool call.
# usage (project root): ttp detach refold1220 -- tt-project/harness/bin/fasth3-cpu bash tt-project/t1220/refold.sh
set -u
ROOT=/home/smarton/fasth3/tt-metal
OUT=/home/smarton/fasth3/private/lx-chain-runaway
PY="/home/smarton/sulphur/ltx-server/.venv/bin/python3 -I"
HF=/home/smarton/fasth3/private/hyperflow-chain8/clips
cd "$ROOT" || exit 1
$PY tt-project/t1220/fold1220.py > "$OUT/t1205/.chatscale.new" 2> "$OUT/t1205/chatscale.err" && mv "$OUT/t1205/.chatscale.new" "$OUT/t1205/chatscale.txt"
dirs=(); tones=()
for a in a lev085 mlev085 m lev10 b06 b09 bf06 c95 c85 d e9 e3; do
  [ -e "$OUT/t1205/$a/c1.mp4" ] && dirs+=("$OUT/t1205/$a") && tones+=("blx04-$a=$OUT/t1205/$a")
done
if [ -e "$HF/c1.mp4" ]; then
  tones+=("blx04-hyperflow=$HF")
  $PY tt-project/t1215/stat8.py "$HF" > "$OUT/.t1216-stat.new" 2> "$OUT/t1216-stat.err" && mv "$OUT/.t1216-stat.new" "$OUT/t1216-stat.txt"
  $PY tt-project/t1215/flick.py "$HF" > "$OUT/.t1216-flick.new" 2> "$OUT/t1216-flick.err" && mv "$OUT/.t1216-flick.new" "$OUT/t1216-flick.txt"
fi
[ ${#tones[@]} -gt 0 ] && OUT="$OUT/t1205/tone.json" $PY tt-project/t1220/tone1220.py "${tones[@]}" > "$OUT/t1205/.tone.new" 2> "$OUT/t1205/tone.err" && mv "$OUT/t1205/.tone.new" "$OUT/t1205/tone.txt"
[ ${#dirs[@]} -gt 0 ] && $PY tt-project/t1215/flick.py "${dirs[@]}" > "$OUT/t1205/.flick.new" 2> "$OUT/t1205/flick.err" && mv "$OUT/t1205/.flick.new" "$OUT/t1205/flick.txt"
echo "refold done $(TZ=America/Los_Angeles date '+%H:%M:%S %Z')"; cat "$OUT/t1205/chatscale.txt"; cat "$OUT/t1205/tone.txt"; cat "$OUT/t1205/flick.txt"
[ -e "$OUT/t1216-stat.txt" ] && tail -n 8 "$OUT/t1216-stat.txt"
exit 0
