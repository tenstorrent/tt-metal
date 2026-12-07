#!/bin/bash
# wakewatch1418.sh: waits for the post step of the prompt arms (post.p.done), runs wake1418.sh and writes
# wake.p.done; then waits for the post step of chain c (post.final.done), runs wake1418.sh again and writes
# wake.final.done. CPU only; touches no device and no broker. Stops after 6 hours.
T=/home/smarton/fasth3/tt-metal/tt-project/t1418
end=$(( $(date +%s) + 21600 ))
for k in p final; do
  [ -e "$T/wake.$k.done" ] && continue
  until [ -e "$T/post.$k.done" ]; do
    [ "$(date +%s)" -ge "$end" ] && { echo "wakewatch1418: 6 h over, post.$k.done never came"; exit 3; }
    sleep 30
  done
  echo "wakewatch1418 $(TZ=America/Los_Angeles date '+%H:%M PST'): post.$k.done, running wake1418.sh"
  bash "$T/wake1418.sh"; echo "wake1418 rc $?"
  cp /home/smarton/fasth3/private/mystic-chili/rows/WAKE.txt "/home/smarton/fasth3/private/mystic-chili/rows/WAKE.$k.txt"
  touch "$T/wake.$k.done"
done
