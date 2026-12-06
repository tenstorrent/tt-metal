#!/bin/bash
# Wait probe of task #1380's motion rows: exit 0 when a shape not yet posted has its 6 dynamic_degree scores,
# or when the scoring list (detached t1380b of run 4981) has ended; exit 1 while neither. Read-only.
BT=/home/smarton/fasth3/private/blur-textonly
R=/home/smarton/fasth3/tt-metal
for s in st31 st4 ero4; do
  [ -e "$BT/$s/sulphur-note-row.posted" ] && continue
  n=$(grep -l '"dynamic_degree"' "$BT/$s"/vb/*.dd.log 2>/dev/null | wc -l)
  if [ "$n" -ge 6 ]; then echo "t1380: shape $s has its 6 scores"; exit 0; fi
done
if "$R/tt-project/harness/bin/ttp" detach --check "$R/tt-project/state/runs/4981/t1380b.rc" >/dev/null 2>&1; then
  echo "t1380: the scoring list ended"; exit 0
fi
echo "t1380: waiting for the 6 dynamic_degree scores of the next shape"; exit 1
