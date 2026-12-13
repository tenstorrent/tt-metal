#!/bin/bash
# hold1773.sh <run dir>: task #1773, inside one hold of yyz2-d30u08 (ttp lock yyz2-d30u08 -- this): the stage with the
# levelled references (about half a minute, no device; once), then job g through task 1760's send1760.sh --held.
# Exit: the job's (0 done, 7 send again), 75 not now, 255 not started, 4 the stage failed.
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
R=${1:?run dir}; W=tt-project/t1773
if ! grep -q '^stage ok' $R/t1773stage.log 2> /dev/null; then
  $W/stage1773.sh > $R/t1773stage.log 2>&1; s=$?
  [ $s = 0 ] && [ "$(grep -c '^level ' $R/t1773stage.log)" = 2 ] || { echo "hold: stage failed rc=$s: $(tail -n 2 $R/t1773stage.log | cut -c1-240)"; exit 4; }
  echo "stage ok $(date '+%H:%M:%S %Z')" >> $R/t1773stage.log
fi
T1760_TASK=1773 exec bash /home/smarton/fasth3/tt-metal/tt-project/t1760/send1760.sh --held g 570 g.txt "card level 2: references at -17.2 LUFS with the -6 dBFS peak limit, card file, 6 forwards"
