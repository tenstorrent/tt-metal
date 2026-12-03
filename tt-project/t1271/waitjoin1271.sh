#!/bin/bash
# waitjoin1271.sh: task #1271. Waits for vaecrop1271 (the VAE round trip of the start pictures on a window) to end,
# then runs joinwin1271.py (T, G, V, R per window) and post1271.sh clean through fasth3-cpu, so the wake finds D's
# table on disk. Run: ttp detach waitjoin1271 --idle-ok "waits on this task's CPU place" -- bash tt-project/t1271/waitjoin1271.sh <rc>
ROOT=/home/smarton/fasth3/tt-metal
T=$ROOT/tt-project/t1271
OUT=/home/smarton/fasth3/private/stream-split/dip
RC=${1:?rc file of vaecrop1271}
while [ ! -e "$RC" ]; do sleep 30; done
echo "WAITJOIN: vaecrop rc $(cat "$RC")"
[ -s "$OUT/vae/rows-vaecrop.json" ] || { echo "WAITJOIN: no VAE rows, no join table"; exit 0; }
cd "$ROOT" || exit 1
"$ROOT/tt-project/harness/bin/fasth3-cpu" "$ROOT/python_env/bin/python" -I "$T/joinwin1271.py" > "$OUT/joinwin.txt.tmp" 2> "$OUT/joinwin.err"
rc=$?
[ $rc = 0 ] && mv "$OUT/joinwin.txt.tmp" "$OUT/joinwin.txt"
echo "WAITJOIN: join rc $rc"; tail -n 5 "$OUT/joinwin.err" | cut -c1-300
"$ROOT/tt-project/harness/bin/fasth3-cpu" bash "$T/post1271.sh" clean 2>&1 | tail -n 3 | cut -c1-200
echo "WAITJOIN: clean rc $?"
"$ROOT/tt-project/harness/bin/ttp" progress report result --key d-join "task 1271 join split with the VAE share on disk: $OUT/joinwin.txt (join rc $rc)" 2>&1 | tail -n 1 | cut -c1-200
exit 0
