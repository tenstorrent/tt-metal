#!/bin/bash
# wait1124.sh: the model-free wake check of task #1124 (a retry_when). Exit 0 once one of the paths listed in
# /home/smarton/fasth3/data/t1124/wait.list exists (a line is "<path> <what ended>", '#' starts a comment), 1 while
# none does. The list names only jobs that are alive when it is written: a reference's DONE file and the rc file of
# its detached launch, a device twin label's <name>.done.
L=/home/smarton/fasth3/data/t1124/wait.list
[ -r "$L" ] || { echo "t1124: no wait list ($L)"; exit 2; }
left=0
while read -r p what; do
  case "$p" in '' | '#'*) continue ;; esac
  if [ -e "$p" ]; then echo "t1124: $what ($p exists)"; exit 0; fi
  left=$((left + 1))
done < "$L"
echo "t1124: waiting on live jobs, $left end markers not there yet (authors' CPU references, device twins)"
exit 1
