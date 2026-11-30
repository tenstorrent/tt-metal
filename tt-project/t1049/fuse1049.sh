#!/bin/bash
# t1049: fuse the Mystic LoRA into v1t at 0.25 (control), 0.15 and 0.20 with sulphur's fuse_det.py
# (copy beside this script, sha256 9cdd754a...99a2), same torch build as the served file's build
# (2.14.1+cpu, one thread). The control must hash to the served v1tm025 file; only then are the
# two test strengths fused. Files only under /home/smarton/fasth3/data/t1049/w. CPU: fasth3-cpu
# (nice 19, CPUs 16-23), one fuse at a time. Rerun resumes: a strength with a row is skipped.
set -uo pipefail
T=/home/smarton/fasth3/tt-metal/tt-project/t1049; D=/home/smarton/fasth3/data/t1049; W=$D/w
PY=/home/smarton/sulphur/ltx-server/.venv/bin/python3   # read only: torch 2.14.1+cpu, safetensors 0.8.0
BASE=/home/sulphur/models/v1/v1t.safetensors
LORA=/home/sulphur/models/mystic-h3/MysticXXX_MMH3-V5.safetensors
SERVED_SHA=947beb869c9dc680c3e50d4fb67d10c36c46eae79052d985af992b939b95a421
ROWS=$D/fuse_rows.jsonl
fuse() { # fuse <strength> <stem>
  grep -q "\"name\":\"$2\"" "$ROWS" 2>/dev/null && { echo "$2: row exists, skipped"; return 0; }
  local t0=$(date +%s)
  /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu ionice -c3 "$PY" -I -B "$T/fuse_det.py" "$BASE" "$LORA" "$1" "$W/$2.safetensors" > "$D/tmp/$2.row" || { echo "$2: fuse failed"; return 1; }
  sed "s/^{/{\"name\":\"$2\",\"fuse_s\":$(( $(date +%s) - t0 )),/" "$D/tmp/$2.row" >> "$ROWS"; tail -1 "$ROWS"
}
fuse 0.25 ctl025 || exit 1
got=$(grep '"name":"ctl025"' "$ROWS" | tail -1 | sed 's/.*"sha256": *"\([0-9a-f]*\)".*/\1/')
if [ "$got" != "$SERVED_SHA" ]; then echo "CONTROL DIFFERS: fused 0.25 sha256 $got, served $SERVED_SHA; file kept for the max-abs-diff check"; exit 3; fi
echo "control equal: sha256 $got = served v1tm025"; echo "$got" > "$D/control.equal"
[ -f "$W/ctl025.safetensors" ] && rm -f /home/smarton/fasth3/data/t1049/w/ctl025.safetensors
fuse 0.15 v1tm015 || exit 1
fuse 0.20 v1tm020 || exit 1
echo "fuses done"
