#!/bin/bash
# waitposts1280.sh <case>: task #1280 arm S. Waits for the scene's chain (s-ex4 / s-ex2) to end, then runs
# posts1280.sh <case> all (exports, rows by RULE-EULER.txt, background rows, pairs and strips, table, page) through
# fasth3-cpu, and the scene's VBench list (E11) through fasth3-score, so the wake finds every row on disk.
# Run: ttp detach post-ex2 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1280/waitposts1280.sh ex2
ROOT=/home/smarton/fasth3/tt-metal
T=$ROOT/tt-project/t1280
C=${1:?case}; N=s-$C
O=/home/smarton/fasth3/data/t1280/out/v1te
X=/home/smarton/fasth3/private/stream-split/euler
while [ ! -e "$T/$N.done" ]; do sleep 20; done
echo "WAITPOSTS $N: chain rc $(cat "$T/$N.done"), jobs $(sort -u "$T/$N.ran" 2>/dev/null | tr '\n' ' ')"
tail -n 3 "$T/$N.results" 2>/dev/null | cut -c1-300
ls "$O"/v1te-${C}fl-10-*.yuv >/dev/null 2>&1 || { echo "WAITPOSTS $N: no clip kept, no post"; tail -n 20 "$O/run.log" 2>/dev/null | cut -c1-300; exit 0; }
"$ROOT/tt-project/harness/bin/fasth3-cpu" bash "$T/posts1280.sh" "$C" all
rc=$?
echo "WAITPOSTS $N: post rc $rc"
"$ROOT/python_env/bin/python" -I "$T/ks1280.py" vblist "$C" && "$ROOT/tt-project/harness/bin/fasth3-score" --list "$X/rows/vb/vb-s-$C.list"
echo "WAITPOSTS $N: scoring list rc $?"
"$ROOT/tt-project/harness/bin/fasth3-cpu" "$ROOT/python_env/bin/python" -I "$T/ks1280.py" table && "$ROOT/tt-project/harness/bin/fasth3-cpu" "$ROOT/python_env/bin/python" -I "$T/ks1280.py" page
echo "WAITPOSTS $N: table and page rc $?"
exit 0
