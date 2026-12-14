#!/bin/bash
# tt-project/t1870/send-p1.sh: sends the ONE job p1 (the bound D and R pair at forward 0, one forward each, cap 2,
# contract ltx-rt-mac note 9309bb51d2fda920) to the yyz2-d30u08 broker, with the quiet option, once no job of
# task 1908 or 1916 runs or waits there. After 90 min of that it sends nothing and ends with 75. It never sends a
# second job: a job p1 that ran, runs or waits (or a used ledger) ends it with 75.
set -u
cd /home/smarton/fasth3/tt-metal || exit 75
B=yyz2-d30u08
Q=/mnt/raid/smarton/fasth3-d30u08/t1870
S="timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=15 $B"
used=$($S "ls -d $Q/rc/p1 $Q/p/out/p1 $Q/p/forwards-p.log 2>/dev/null | wc -l; tt-device-mcp status | awk '/^RECENT/{exit} /t1870/{f=1} END{print f+0}'" 2> /dev/null | tr '\n' ' ')
[ "$used" = "0 0 " ] || { echo "send-p1: job p1 was sent before, or no answer from the box ('$used'): nothing sent"; exit 75; }
busy() { # 0 while a job of task 1908 or 1916 is in the broker's RUNNING or QUEUED list; 2: the box gave no answer
  local out
  out=$($S "tt-device-mcp status" 2> /dev/null) || return 2
  awk '/^RECENT/{exit} /t1908|t1916/{f=1} END{exit !f}' <<< "$out"
}
end=$(($(date +%s) + 5400))
while :; do
  busy
  [ $? = 1 ] && break
  [ "$(date +%s)" -lt "$end" ] || { echo "send-p1: a job of 1908 / 1916 runs or waits (or no answer) for 90 min: nothing sent"; exit 75; }
  sleep 30
done
echo "send-p1: no job of 1908 / 1916 runs or waits: sending $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
exec env BROKER_BOX_QUIET=1 tt-project/harness/templates/broker-box/send.sh run $B 1870 p1 570 \
  "Flash voice matched ref: bound D/R pair, forward 0" -- bash $Q/p/bin/arm1870p.sh p1 D,R
