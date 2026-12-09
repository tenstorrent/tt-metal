#!/bin/bash
# job1624.sh   on the CPU host, in the folder cpu1624.sh staged (RD)
# Task 1624's measure off blx04: qual1624.sh (task 1616's rule rows) on the author's-branch Flash clips of task 1445,
# arm a4 (4 forwards) against base a6 (6 forwards), seeds 44, 42 and 43. One process per seed, each on 4 CPUs of its
# own at nice 19, then one pass that finds every output there and writes the table.
# Reads $RD/data/out/flasha and the staged exports and frame-step records in $RD/data/post/a4-vs-a6/{clips,steps};
# writes only under $RD/data/post. A rerun skips what is there. Last line: JOB1624 DONE rc=<n>.
set -u
RD=/mnt/raid/smarton/fasth3-t1624
T=$RD/tt-project
export PATH=/mnt/raid/smarton/ttproject-cache/ffmpeg/bin:$PATH
PY=
for p in /mnt/raid/smarton/fasth3-checks/venv/bin/python /mnt/raid/smarton/fasth3-score/venv/bin/python; do
    "$p" -I -c "import numpy, PIL, scipy.ndimage, cv2" 2>/dev/null && { PY=$p; break; }
done
[ -n "$PY" ] || { echo "no python with numpy, PIL, scipy and cv2"; echo "JOB1624 DONE rc=3"; exit 3; }
echo "job1624 start $(date -u '+%F %T') UTC, python $PY ($("$PY" -I -c 'import numpy, scipy, cv2, PIL; print(numpy.__version__, scipy.__version__, cv2.__version__, PIL.__version__)')), $(ffmpeg -version | head -1 | cut -c1-60), load $(cut -d' ' -f1-3 /proc/loadavg)"
export Q_T=$T Q_PY=$PY Q_CPU=$T/t1624/cpu/cpu19 Q_CHAT=$RD/chat-run Q_SC=$RD/sharp-chili Q_FR=$RD/frames \
    Q_FONT=$RD/fonts/DejaVuSans.ttf T1624_ROOT=$RD/data
pids=
i=0
for s in 44 42 43; do
    lst=$((44 + 4 * i))-$((47 + 4 * i)); i=$((i + 1))
    CPU19_LIST=$lst QUAL_ONLY="*-s$s" bash "$T/t1624/qual1624.sh" a4=flasha:f4 a6=flasha:f6 > "$RD/log/qual-s$s.log" 2>&1 &
    pids="$pids $!"
done
for p in $pids; do wait "$p"; done    # each also tries the table (not whole yet): the pass below writes it
rm -f "$RD/data/post/QUAL-a4-vs-a6.txt"
CPU19_LIST=44-47 bash "$T/t1624/qual1624.sh" a4=flasha:f4 a6=flasha:f6 > "$RD/log/qual-table.log" 2>&1
rc=$?
grep -h 'FAILED' "$RD/data/post/a4-vs-a6/log/qual.log" | tail -20
echo "JOB1624 DONE rc=$rc $(date -u '+%F %T') UTC, load $(cut -d' ' -f1-3 /proc/loadavg)"
