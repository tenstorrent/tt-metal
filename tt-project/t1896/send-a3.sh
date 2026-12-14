#!/bin/bash
# tt-project/t1896/send-a3.sh: sends job a3 (arms D,R: the check h re-read, forwards 5 and 6 of 6) to the
# yyz2-d30u08 broker once no job of tasks 1891 / 1893 runs or waits there (they go first). After 15 min of that it
# sends nothing and ends with 75.
set -u
cd /home/smarton/fasth3/tt-metal || exit 75
busy() { # 0 while a job of task 1891 or 1893 is in the broker's RUNNING or QUEUED list; 2: the box gave no answer
  local out
  out=$(timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=15 yyz2-d30u08 "tt-device-mcp status" 2> /dev/null) || return 2
  awk '/^RECENT/{exit} /t1891|t1893/{f=1} END{exit !f}' <<< "$out"
}
end=$(($(date +%s) + 900))
while :; do
  busy
  [ $? = 1 ] && break
  [ "$(date +%s)" -lt "$end" ] || { echo "send-a3: a job of 1891 / 1893 runs or waits (or no answer) for 15 min: nothing sent"; exit 75; }
  sleep 20
done
echo "send-a3: no job of 1891 / 1893 runs or waits: sending $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
exec tt-project/harness/templates/broker-box/send.sh run yyz2-d30u08 1896 a3 570 "voice-row control check h re-read D/R" \
  -- bash /mnt/raid/smarton/fasth3-d30u08/t1896/bin/arm1896.sh a3 D,R
