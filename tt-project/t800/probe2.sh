#!/bin/bash
# retry_when of task #800 (run 3070): exit 0 once run 2 and the a07u08 receipt run are over and the stage driver
# has ended; from 05:40 PST (13:40 UTC) on, the receipt run alone is enough (the o124 receipt is due 06:00 PST).
# Read-only. 1 = not yet (also when the login node does not answer).
cd /home/smarton/fasth3/tt-metal || exit 2
T=tt-project/t800; over=1
for r in $(cat $T/b08.run) $(grep -v '^FAILED' $T/run2.run); do
  o=$(timeout 25 tt-project/exabox/submit.sh status $r 2>&1); rc=$?; echo "[t800] $r: $(tail -1 <<<"$o" | cut -c1-120)"
  if [ $rc != 0 ]; then case $r in t800-b08*) exit 1;; *) over=0;; esac; fi
done
[ -e tt-project/state/runs/3070/t800-stage4.rc ] || { echo "[t800] the stage driver still runs: $(tail -1 tt-project/state/runs/3070/t800-stage4.log | cut -c1-120)"; over=0; }
[ $over = 1 ] || [ "$(date +%s)" -ge "$(date -u -d '2026-11-27 13:40' +%s)" ] || exit 1
echo "[t800] ready for the last wake"; exit 0
