#!/bin/bash
# wait1486.sh: model-free, read-only wake check of task 1486 (coordinator's update of 23:05 PST 12-07).
# Exit 0 once the loopback forward to yyz2-d35u08 (127.0.0.1:2253, opened by the user's Mac) listens and
# task 1467's note `ROWS lane beanfield broker` shows in a run's progress file; else one fixed line and exit 1.
# It opens no connection and writes nothing.
P=/home/smarton/fasth3/tt-metal/tt-project
ss -ltn 2>/dev/null | awk '$4 ~ /^(127\.0\.0\.1|\[::1\]|\*|0\.0\.0\.0):2253$/ { f = 1 } END { exit !f }' ||
  { echo "task 1486 waits: the loopback forward to yyz2-d35u08 (127.0.0.1:2253) does not listen"; exit 1; }
f=$(grep -lsF 'PST ROWS lane beanfield broker' "$P"/state/runs/5[3-9]??/progress.md "$P"/state/runs/[6-9]???/progress.md 2>/dev/null | tail -n 1)
[ -n "$f" ] || { echo "task 1486 waits: task 1467's note 'ROWS lane beanfield broker' is not posted"; exit 1; }
echo "task 1486: the forward to yyz2-d35u08 listens and the lane note is in $f"
exit 0
