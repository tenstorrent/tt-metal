#!/bin/bash
# t997: model-free progress lines for obligations o225 and o93 while the task waits on sulphur's blx04 window
# and on its own watchers (the obligations want a line at least every 2 h; no model run is needed to say where
# the renders are).
#   tick997.sh <HH:MM PST today>...
# At each time it records the probe's line (wait997.sh) and the last line of the newest chain log as progress on
# both obligations, for task 997. Read-only apart from those lines; touches no device and no job.
# Launch: ttp detach --step none --idle-ok "sleeps between progress lines" tick997b -- bash tt-project/t997/tick997.sh 15:40 17:40 19:40
# (`--task` goes before `progress`: after it the 12:40 PST 11-29 tick was refused as "unrecognized arguments".)
set -uo pipefail
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project; D=$P/t997
cd $G
for at in "$@"; do
  t=$(date -d "TZ=\"America/Los_Angeles\" $at" +%s) || exit 2
  now=$(date +%s); [ $t -gt $now ] && sleep $((t - now))
  probe=$(bash $D/wait997.sh 2>&1 | tail -1 | cut -c1-300)
  log=$(ls -t $D/chain997x20.log $D/chain997mb.log 2> /dev/null | head -1)
  last=$(tail -1 "$log" 2> /dev/null | cut -c1-200)
  line="$(TZ=America/Los_Angeles date '+%H:%M %Z %m-%d') (model-free line of tick997.sh): $probe | $(basename "${log:-no chain log}"): $last"
  ttp obligation --task 997 progress o225 "$line" || true
  ttp obligation --task 997 progress o93 "$line" || true
  echo "$line"
done
