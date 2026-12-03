#!/bin/bash
# post1203.sh <give-up epoch>: model-free tail of task #1203's chained test. Waits for finish1203.done (both chains read),
# then the hedgehog tiles of the h3-10eros arm (snap.sh), the early-clip readings of both arms (flip1203.py) and the job
# rows of this task from the broker. Touches post1203.done at its end whatever the outcome.
B=/home/smarton/fasth3/tt-metal/tt-project; D=$B/t1203; X=/home/smarton/fasth3/private/lightx2v-served/chain4
until [ -e $D/finish1203.done ]; do
  [ "$(date +%s)" -lt "$1" ] || { echo "post1203: gave up waiting at $(TZ=America/Los_Angeles date '+%H:%M PST')"; break; }
  sleep 20
done
[ ! -e $X/erd-ex4s-n243-f4-e-s44-k1.mp4 ] || $B/harness/bin/fasth3-cpu bash $D/snap.sh erd er
/home/smarton/fasth3/tt-metal/python_env/bin/python -I $D/flip1203.py $X/read > $X/read/flip.txt 2>&1
{ echo "broker rows at $(TZ=America/Los_Angeles date '+%H:%M PST %m-%d') (start, id, owner, run s, wait s, status, exit)"
  tt-device-mcp status 2>&1 | grep -E '^[0-9]{2} [0-9:]{8} +(371|372|377) '; } > $D/jobs.txt
touch $D/post1203.done
