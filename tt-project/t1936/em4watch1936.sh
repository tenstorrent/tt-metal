#!/bin/bash
# Task 1936: adds the exported clips of the three boxes' jobs to the owner's agent's folder em4 as they come
# (em4_1936.py, order o948 / message id 6358), every 2 minutes for at most CAP seconds. Writes only inside em4.
# Detached: ttp detach t1936-em4 --idle-ok "waits for the clips of the device jobs" --step none -- tt-project/t1936/em4watch1936.sh
cd /home/smarton/fasth3/tt-metal || exit 2
CAP=${CAP:-21600}; T0=$(date +%s); D=/home/smarton/fasth3/data/t1936
while [ $(( $(date +%s) - T0 )) -lt "$CAP" ]; do
  o=$(nice -n 19 python3 tt-project/t1936/em4_1936.py 2>&1 | tail -n 1 | cut -c1-900)
  case $o in "EM4 new 0 "*|"EM4 nothing"*) ;; *) echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $o"; date +%s > $D/em4.new ;; esac
  sleep 120
done
echo "EM4_WATCH_CAP after $CAP s"; exit 75
