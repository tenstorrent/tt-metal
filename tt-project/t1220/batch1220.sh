#!/bin/bash
# batch1220.sh: one CPU batch of task #1220 (03:35 PST 12-03), run detached through fasth3-cpu. No device, no request.
# 1. contrast and colour of every front-door chain's clip ends (tone1220.py) -> tone.txt, tone.json
# 2. the ramp row as re-encoded clips: ramp.py writes all 8 clips of the level 1.0 chain with the levelling ramped over
#    each clip (x264 crf 12), then stat8.py, tone1220.py and flick.py read those clips -> ramp-lxlev1-reencoded.txt
set -u
ROOT=/home/smarton/fasth3/tt-metal
OUT=/home/smarton/fasth3/private/lx-chain-runaway
CHAT=/home/smarton/chat-run/fl
PY="/home/smarton/sulphur/ltx-server/.venv/bin/python3 -I"
cd "$ROOT" || exit 1
OUT="$OUT/tone.json" $PY tt-project/t1220/tone1220.py "as served=$CHAT/chain8-lx" "chat blur 1.2=$CHAT/chain8-lxb12" \
  "chat level 1.0=$CHAT/chain8-lxl10" "level 1.0 sigma 3=$OUT/chain8-lxlev1" "level 1.0 four bands=$OUT/chain8-lxlev3" \
  "level 0.85=$OUT/chain8-lxlev085" "HyperFlow 8=$OUT/chain8-hf" > "$OUT/.tone.new" 2> "$OUT/tone.err" && mv "$OUT/.tone.new" "$OUT/tone.txt"
echo "tone done $(TZ=America/Los_Angeles date '+%H:%M:%S %Z')"; cat "$OUT/tone.txt"
CLIPS=1,2,3,4,5,6,7,8 $PY tt-project/t1215/ramp.py "$OUT/chain8-lxlev1" "$OUT/chain8-lxlev1r" > "$OUT/.ramp1r.new" 2> "$OUT/ramp1r.err"
echo "ramp re-encode rc $? $(TZ=America/Los_Angeles date '+%H:%M:%S %Z')"; ls "$OUT/chain8-lxlev1r"
{ $PY tt-project/t1215/stat8.py "$OUT/chain8-lxlev1r"; $PY tt-project/t1220/tone1220.py "level 1.0 + ramp, re-encoded=$OUT/chain8-lxlev1r";
  $PY tt-project/t1215/flick.py "$OUT/chain8-lxlev1r"; } > "$OUT/.ramp-reenc.new" 2> "$OUT/ramp-reenc.err" && mv "$OUT/.ramp-reenc.new" "$OUT/ramp-lxlev1-reencoded.txt"
echo "batch done $(TZ=America/Los_Angeles date '+%H:%M:%S %Z')"; cat "$OUT/ramp-lxlev1-reencoded.txt"
exit 0
