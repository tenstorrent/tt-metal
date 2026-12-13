#!/bin/bash
# hold1775.sh <run dir>: task #1775, inside one hold of yyz2-d30u08 (ttp lock yyz2-d30u08 -- this): the stage with the
# references levelled to -18.0 LUFS (about half a minute, no device; once), then job g18 through task 1760's
# send1760.sh --held (body 570 s). Exit: the job's (0 done, 7 send again), 75 not now, 255 not started, 4 stage failed.
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
R=${1:?run dir}; W=tt-project/t1775
if ! grep -q '^stage ok' $R/t1775stage.log 2> /dev/null; then
  $W/stage1775.sh > $R/t1775stage.log 2>&1; s=$?
  [ $s = 0 ] && [ "$(grep -c '^level ' $R/t1775stage.log)" = 2 ] || { echo "hold: stage failed rc=$s: $(tail -n 2 $R/t1775stage.log | cut -c1-240)"; exit 4; }
  echo "stage ok $(date '+%H:%M:%S %Z')" >> $R/t1775stage.log
fi
[ -e $R/t1775rate.note ] || ttp note "RATE: card level 3 $(TZ=America/Los_Angeles date '+%H:%M %Z'): job g18 has yyz2-d30u08 (references staged at -18.0 LUFS with the -6 dBFS limit; body 570 s)" > $R/t1775rate.note 2>&1
T1760_TASK=1775 exec bash /home/smarton/fasth3/tt-metal/tt-project/t1760/send1760.sh --held g18 570 g18.txt "card level 3: references at -18.0 LUFS with the -6 dBFS peak limit, card file, 6 forwards"
