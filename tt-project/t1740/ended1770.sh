#!/bin/bash
# ended1770.sh: the first command of task 1770's wake after its wait (probe wait1770.sh). Safe to run twice.
# Not an on_pass_cmd (the steps after it need a model run, so the wait has none): the woken run starts it by hand.
# When the render lxlong243b on yyz2-c31u02 ended with rc 0 it sends ttproject the one note the coordinator's update of
# 14:15 PST 12-13 orders (ttproject holds its candidate-kernel jobs on that box until we say the render has ended; its
# note d8d9ace1cb29aefc) and notes `SENT render-ended: <id>`. Exit 3: note sent (or sent before), go on with lx243.sh.
# Exit 4: render failed or gone, no note sent (the run decides on a relaunch and tells ttproject). Exit 5: the render
# still runs. Exit 6: the render ended but the note did not go out (the run sends it itself).
cd /home/smarton/fasth3/tt-metal || exit 1
T=tt-project/harness/bin/ttp; D=/home/smarton/fasth3/data/t1740/lx243; mkdir -p $D
$T detach --check --host yyz2-c31u02 --mirror /home/smarton/fasth3/tt-metal/tt-project/state/runs/7070 \
  /mnt/raid/smarton/fasth3-t1740/detach/lxlong243b.rc > $D/ended.out 2>&1; r=$?
case $r in
  0) ;;
  1) echo "render lxlong243b still runs past 21:30 PST 12-13: the wake reads its forwards, sends ttproject the new end time once (ttp note --to ttproject) and then touches $D/slip.sent"; exit 5 ;;
  *) echo "render lxlong243b failed, is gone or its host does not answer (check exit $r): $(tail -n 2 $D/ended.out | tr '\n' ' ' | cut -c1-240). No note to ttproject sent: the wake decides (relaunch or not) and tells ttproject"; exit 4 ;;
esac
if [ ! -s $D/ttproject-note.id ]; then
  now=$(TZ=America/Los_Angeles date '+%H:%M PST %m-%d')
  text="FastH3 task 1770, on your note d8d9ace1cb29aefc: our CPU render lxlong243b on yyz2-c31u02 has ended (exit 0, seen at $now). FastH3 has nothing left on yyz2-c31u02 that a host crash would cost: the results are files on its disk, and only a file fetch and the removal of our own folder /mnt/raid/smarton/fasth3-t1740 follow. Your candidate-kernel jobs on that box need not wait for us any more. [Authored by AI]"
  $T note --to ttproject "$text" > $D/ttproject-note.out 2>&1; nr=$?
  id=$(sed -n 's/.* as \([0-9a-f]\{16\}\).*/\1/p' $D/ttproject-note.out | head -n 1)
  [ -n "$id" ] || id=$(grep -o -E '[0-9a-f]{16}' $D/ttproject-note.out | head -n 1)
  if [ $nr != 0 ] || [ -z "$id" ]; then
    echo "render lxlong243b ended with rc 0, but the note to ttproject was not sent (rc $nr): $(tail -n 3 $D/ttproject-note.out | tr '\n' ' ' | cut -c1-300). The wake sends it first"; exit 6
  fi
  echo "$id" > $D/ttproject-note.id
  $T note "SENT render-ended: $id (to ttproject at $now: render lxlong243b on yyz2-c31u02 ended, nothing of FastH3's left there that a host crash would cost)" 2>&1 | cut -c1-200
fi
echo "render lxlong243b ended with rc 0; note to ttproject $(cat $D/ttproject-note.id) sent and noted as SENT render-ended. Next for the wake: bash tt-project/t1740/lx243.sh, then the read against the 2.0 bar"
exit 3
