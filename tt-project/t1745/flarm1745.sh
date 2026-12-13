#!/bin/bash
# flarm1745.sh: RULE.txt's lines A, B1, B2 and B3 on the first+last clips of task 1736's two Flash arms (all 6 = sol6,
# first dense = sol5d1) and their stock twin, as delivered (one crf-17 encode, the -raw.mp4 files), with the measures of
# lines1745.sh unchanged (first.py, dark.py against the start picture, t1712/tmp/b3.py against the last picture), so
# the three Flash rows read against TT Console on every line (messages 5176, 5177). One process at a time through
# fasth3-cpu; CPU only. Writes measures/flarm.rule.txt (blocks "== <arm>-e-s<seed>") and measures/flarm.b3.txt.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/console-lines
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$P/harness/bin/fasth3-cpu
PIC=/home/smarton/fasth3/data/t1431/frames/ex4-first.png; LAST=/home/smarton/fasth3/data/t1431/frames/ex4-last.png
F=/home/smarton/fasth3/data/flash-sol/post; M=$D/measures; cd $P/t1745
for arm in ${ARMS:-fl1736-sol5d1 fl1736-sol6 fl1736-stock}; do
  dir=$F/$arm-vs-fl1736-stock/clips; [ $arm = fl1736-stock ] && dir=$F/fl1736-sol6-vs-fl1736-stock/clips
  for s in 44 42 43; do
    c=$arm-e-s$s; f=$dir/$arm-ex4s-n243-fx-e-s$s-raw.mp4
    [ -s $f ] || { echo "flarm1745: no file for $c"; continue; }
    grep -qx "== $c" $M/flarm.rule.txt 2>/dev/null && continue
    {
      echo "== $c"
      echo "-- first.py"; $CPU $PY -I /home/smarton/chat-run/first.py $PIC $f
      echo "-- dark.py"; $CPU $PY -I /home/smarton/chat-run/dark.py $PIC $f
    } >> $M/flarm.rule.txt 2>> $M/flarm.err
    $CPU $PY -I $P/t1712/tmp/b3.py $LAST $f 2>> $M/flarm.err | sed "s|^[^ ]*$arm-ex4s-n243-fx-e-s$s-raw\(\.mp4\)\?|$c|" >> $M/flarm.b3.txt
    echo "flarm1745: $c $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
  done
done
echo "FLARM-END $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
