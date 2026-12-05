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
