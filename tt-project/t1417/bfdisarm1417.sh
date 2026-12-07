#!/bin/bash
# Task 1417, on a Beanfield box: the served seed-43 clip and the reference-picture clip (q7r) left this task (update of
# 05:55 PST 12-07), so take them out of this box's lists: stop the waiting bfnext1417.sh (its recorded pid), empty
# arms-later.txt and drop their lines from arms.txt (the driver reads arms.txt again after each arm). The render that runs is
# not touched. A clip that already kept a forward here is left alone and named. Safe to run twice.
B=/home/smarton/fasth3-ref1417
cd $B || exit 1
p=$(cat job/next.pid 2> /dev/null || echo 0)
if [ "$p" != 0 ] && grep -qa bfnext1417 /proc/$p/cmdline 2> /dev/null; then
  kill -TERM -- -$p 2> /dev/null || kill -TERM $p
  sleep 1
  if grep -qa bfnext1417 /proc/$p/cmdline 2> /dev/null; then echo "bfnext still runs (pid $p)"; else echo "bfnext stopped (pid $p)"; fi
else
  echo "no bfnext waits here"
fi
if [ -e arms-later.txt ]; then : > arms-later.txt; echo "arms-later.txt emptied"; fi
for k in ex4-s43-f107-served4-olderos ex4-s44-f107-r2v4-olderos; do
  if ls ref/$k 2> /dev/null | grep -q -- '-fwd-'; then echo "KEPT-CANDIDATE $k: forwards kept here, line left"; continue; fi
  if grep -q "^$k " arms.txt; then grep -v "^$k " arms.txt > arms.txt.tmp && mv arms.txt.tmp arms.txt; echo "dropped $k from arms.txt"; fi
done
echo "arms now: $(grep -v '^#' arms.txt | cut -d' ' -f1 | tr '\n' ' ')"
d=$(cat job/driver.pid 2> /dev/null || echo 0)
if grep -qa bf1417 /proc/$d/cmdline 2> /dev/null; then echo "driver $d runs"; else echo "driver $d ended"; fi
tail -n 2 rows.txt 2> /dev/null | cut -c1-200
