#!/bin/bash
# post1275.sh: task 1275's reads, table and page (post1275.py) over the clips that exist. CPU only: run it as
#   tt-project/harness/bin/fasth3-cpu bash tt-project/t1275/post1275.sh
# The chain runs it at its end; a rerun after look.json is written folds the eye read into rule 3's rows.
D=/home/smarton/fasth3/tt-metal/tt-project/t1275
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
L=/home/smarton/fasth3/data/t1275/out/cmp/post1275.log
mkdir -p /home/smarton/fasth3/data/t1275/out/cmp
"$PY" -I "$D/post1275.py" > "$L" 2>&1
rc=$?
tail -n 3 "$L" | cut -c1-300
if [ "$rc" = 0 ]; then
  /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp progress report --key post1275 result "task 1275 table and page written: $(grep -c . /home/smarton/fasth3/private/lx-ref-dark/shift/TABLE.txt) lines in TABLE.txt" > /dev/null 2>&1
else
  /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp progress report --key post1275 failure "post1275.py rc $rc: $(grep -m1 -n 'Error\|Traceback' "$L" | cut -c1-200)" > /dev/null 2>&1
fi
echo "POST1275 rc=$rc log=$L"
exit "$rc"
