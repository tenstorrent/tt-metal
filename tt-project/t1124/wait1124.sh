#!/bin/bash
# wait1124.sh: the model-free wake check of task #1124 (a retry_when). Exit 0 once one of the lines of
# /home/smarton/fasth3/data/t1124/wait.list is over, 1 while none is ('#' starts a comment). A line is either
#   <path> <what ended>              over once the path exists (a reference's DONE file, the rc file of a
#                                    detached launch, a device twin label's <name>.done)
#   job:<chain state file> <what>    a device wait: the last job id in the chain's state file, read live from the
#                                    blx04 broker's job row; over once that row says neither queued nor running.
#                                    A row that cannot be read keeps the wait (exit 1), never ends it.
# The list names only jobs that are alive when it is written.
L=/home/smarton/fasth3/data/t1124/wait.list
[ -r "$L" ] || { echo "t1124: no wait list ($L)"; exit 2; }
left=0
while read -r p what; do
  case "$p" in
    '' | '#'*) continue ;;
    job:*)
      f=${p#job:}
      id=$(awk -F'\t' '$2 == "job" { id = $3 } END { print id }' "$f" 2>/dev/null)
      if [ -n "$id" ]; then
        st=$(timeout 30 tt-device-mcp status -j "$id" 2>/dev/null | awk '$1 == "Status:" { print $2; exit }')
        case "$st" in
          '') echo "t1124: job $id: the broker's row could not be read" ;;
          queued | running) echo "t1124: job $id is $st on blx04 ($what)" ;;
          *) echo "t1124: job $id is $st ($what)"; exit 0 ;;
        esac
      fi
      left=$((left + 1))
      continue ;;
  esac
  if [ -e "$p" ]; then echo "t1124: $what ($p exists)"; exit 0; fi
  left=$((left + 1))
done < "$L"
echo "t1124: waiting on live jobs, $left not over yet (authors' CPU references, device twins)"
exit 1
