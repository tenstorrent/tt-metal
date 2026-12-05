#!/usr/bin/env bash
# post1324.sh <label>: after a job of task #1324. measure1324.py post (exports, lossless frames 0-12 kept, head
# rows, the whole lossless dumps of our data folder removed), then the table and the page. Run it through
# harness/bin/fasth3-cpu (one process, nice 19, CPUs 16-23). Each step is skipped for a clip that has it.
set -u
L=${1:?label}
D=$(cd "$(dirname "$0")" && pwd)
R=${T1324_R:-/home/smarton/fasth3/data/t1324}
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
O=$R/out/$L
[ -d "$O" ] || { echo "POST1324 no folder $O"; exit 3; }
"$PY" -I "$D/measure1324.py" post "$O" || { echo "POST1324 post failed for $L"; exit 1; }
"$PY" -I "$D/measure1324.py" table > /dev/null || { echo "POST1324 table failed"; exit 1; }
"$PY" -I "$D/measure1324.py" page || { echo "POST1324 page failed"; exit 1; }
n=0; w=0
for f in "$O"/*.yuv; do
  [ -e "$f" ] || continue
  case "$f" in *.f0-12.yuv) n=$((n + 1)) ;; *) w=$((w + 1)) ;; esac
done
echo "POST1324 ok $L: $n clips with frames 0-12 kept, $w whole dumps left"
# The harness reads one result per finished post step (order o497 stays on time while results come).
T=${T1324_X:-/home/smarton/fasth3/private/head-dip-rate}
ttp progress report result --key "post-$L-$n" "task 1324 post step $L: $n clips measured, table $T/table.txt" > /dev/null 2>&1 || true
# The stream pair's rows go out as the ROWS: note once, when both arms have their 10 seeds.
if [ "$L" = srv ] && [ ! -e "$D/rows-note.sent" ]; then
  a=$(ls "$T"/rows/srv-ex4fl-10-f4-eu-s*.json 2>/dev/null | grep -c . || true)
  b=$(ls "$T"/rows/srv-ex4fl-10-f3r1-2e-s*.json 2>/dev/null | grep -c . || true)
  if [ "$a" -ge 10 ] && [ "$b" -ge 10 ]; then
    # The per-seed head row first, as its own HEAD10: note (update of 05:40 PST 12-05; RULE-RATE A8).
    if [ ! -e "$D/head10-note.sent" ]; then
      more=$("$PY" -I -c 'import json, sys
p = json.load(open(sys.argv[1]))["part4"]["3+1"]
a, s = p["ducks_arm"], p["ducks_srv"]
yn = "YES" if a > s else "NO"
print("3 small + 1 full ducks on more seeds than as served: %s (%d of 10 against %d of 10); head row: %s" % (yn, a, s, p["verdict"]))' "$T/table.json" 2>/dev/null)
      head=$(awk '/^STREAM PAIR/{p=1} /^SECONDS PER CLIP/{p=0} p' "$T/table.txt" | head -c 3000)
      if [ -n "$more" ] && [ -n "$head" ] && ttp note "HEAD10: [task #1324](https://github.com/tenstorrent/tt-metal/tree/fasth3-opt/tt-project/t1324) stream pair, head row per seed on 10 seeds (hedgehog ex4, first + last picture, 10 s 1344x768, ErosMax v1t, Euler, blx04, tree f08d45a1ebf1; D = downward head shift, a duck at 3 px; T = head travel in frames 1-8), measured by the post step, not yet read by the worker. $more
$head"; then
        date -u +%FT%TZ > "$D/head10-note.sent"
        echo "POST1324 HEAD10 note sent"
      fi
    fi
    body=$(awk '/^STREAM PAIR/{p=1} /^D PER SEED/{p=0} p' "$T/table.txt" | head -c 3300)
    if [ -n "$body" ] && ttp note "ROWS: [task #1324](https://github.com/tenstorrent/tt-metal/tree/fasth3-opt/tt-project/t1324) stream pair on 10 seeds (hedgehog ex4, first + last picture, 10 s 1344x768, ErosMax v1t, blx04, tree f08d45a1ebf1), measured by the post step, not yet read by the worker; table $T/table.txt
$body"; then
      date -u +%FT%TZ > "$D/rows-note.sent"
      echo "POST1324 ROWS note sent"
    fi
  fi
fi
exit 0
