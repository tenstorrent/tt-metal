#!/bin/bash
# afterface1448.sh: waits for postface1448.sh's marker, then writes what the note needs: the eye summary, the digest
# (one line per arm) and four 3x crop sheets (seeds 44, 42; S,F,R,X and S,A,B,L beside the start picture). CPU only.
set -u
cd /home/smarton/fasth3/tt-metal || exit 1
D=tt-project/t1448
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=tt-project/harness/bin/fasth3-cpu
R=/home/smarton/fasth3/private/fast-vs-full/headturn/face
RC=${1:?rc file of postface1448}
while [ ! -e "$R/postface.done" ]; do
    [ -e "$RC" ] && [ "$(cat "$RC")" != 0 ] && { echo "postface failed rc=$(cat "$RC")"; exit 1; }
    sleep 20
done
"$PY" -I "$D/eyes1448.py" "$R/series.txt" 44,42 > "$R/eyes-s44-42.txt" || exit 1
"$PY" -I "$D/eyes1448.py" "$R/series.txt" > "$R/eyes-all-seeds.txt" || exit 1
"$PY" -I "$D/digest1448.py" "$R" > "$R/digest.txt" || exit 1
mkdir -p "$R/sheets"
for s in 44 42; do
    "$CPU" "$PY" -I "$D/facesheet1448.py" "$R/sheets/main-s$s.jpg" "$s" S,F,R,X 24,120 </dev/null || exit 1
    "$CPU" "$PY" -I "$D/facesheet1448.py" "$R/sheets/rest-s$s.jpg" "$s" S,A,B,L 24,120 </dev/null || exit 1
done
echo "afterface done $(TZ=America/Los_Angeles date '+%H:%M %Z')" > "$R/afterface.done"
echo "AFTERFACE1448 DONE"
