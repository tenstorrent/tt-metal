#!/bin/bash
# post1288.sh: task 1288's stage compare (cmp1288.py), then its table and page (post1288.py), over what exists. CPU only:
#   tt-project/harness/bin/fasth3-cpu bash tt-project/t1288/post1288.sh
# The chain runs it at its end; a rerun rewrites the table and page (exports and difference videos that exist are kept).
D=/home/smarton/fasth3/tt-metal/tt-project/t1288
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
X=/home/smarton/fasth3/data/t1288/out/cmp
L=$X/post1288.log
mkdir -p $X
"$PY" -I "$D/cmp1288.py" "$X" > "$X/cmp1288.log" 2>&1
rc1=$?
"$PY" -I "$D/post1288.py" > "$L" 2>&1
rc=$?
tail -n 3 "$L" | cut -c1-300
V=$(grep -m1 '^VERDICT' "$X/stages.txt" 2>/dev/null | cut -c1-240)
if [ "$rc" = 0 ] && [ "$rc1" = 0 ]; then
  /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp progress report --key t1288-post result "task 1288 table and page written (/home/smarton/fasth3/private/lx-ref-dark/size/TABLE-SIZE.txt); $V" > /dev/null 2>&1
else
  /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp progress report --key t1288-post failure "cmp1288.py rc $rc1, post1288.py rc $rc: $(grep -m1 -n 'Error\|Traceback' "$X/cmp1288.log" "$L" | cut -c1-200)" > /dev/null 2>&1
fi
echo "POST1288 cmp rc=$rc1 page rc=$rc log=$L"
[ "$rc1" = 0 ] && exit "$rc"
exit "$rc1"
