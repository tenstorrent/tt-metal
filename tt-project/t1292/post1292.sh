#!/bin/bash
# post1292.sh: task 1292's stage compare (cmp1292.py), then its table and page (post1292.py), over what exists. CPU only:
#   tt-project/harness/bin/fasth3-cpu bash tt-project/t1292/post1292.sh
# The chain runs it at its end; a rerun rewrites the table and page (exports, stills and difference videos that exist are kept).
D=/home/smarton/fasth3/tt-metal/tt-project/t1292
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
X=/home/smarton/fasth3/data/t1292/out/cmp
L=$X/post1292.log
mkdir -p $X
"$PY" -I "$D/cmp1292.py" "$X" > "$X/cmp1292.log" 2>&1
rc1=$?
"$PY" -I "$D/post1292.py" > "$L" 2>&1
rc=$?
tail -n 3 "$L" | cut -c1-300
V=$(grep -m1 '^VERDICT-A' "$X/stages.txt" 2>/dev/null | cut -c1-200)
B=$(cut -c1-260 "$X/bracket-line.txt" 2>/dev/null | head -1)
if [ "$rc" = 0 ] && [ "$rc1" = 0 ]; then
  /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp progress report --key t1292-post result "task 1292 table and page written (/home/smarton/fasth3/private/lx-ref-dark/bracket/TABLE-BRACKET.txt); $V; $B" > /dev/null 2>&1
else
  /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp progress report --key t1292-post failure "cmp1292.py rc $rc1, post1292.py rc $rc: $(grep -m1 -n 'Error\|Traceback' "$X/cmp1292.log" "$L" | cut -c1-200)" > /dev/null 2>&1
fi
echo "POST1292 cmp rc=$rc1 page rc=$rc log=$L"
[ "$rc1" = 0 ] && exit "$rc"
exit "$rc1"
