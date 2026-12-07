#!/bin/bash
# task 1436 wake probe, second form (read-only, run from the project root; it writes nothing): first the pause of render A on
# yyz2-d35u08 for Quad's tray-test smoke (bfresume1436.sh keeps /home/smarton/fasth3/data/t1436/pause/), then probe1436.sh.
# exit 0 (wake) when the watcher paused the render a second time, one of its steps failed (the RATE note, the change entry, the
# continue), it ended or went silent with the render still paused, or the render is still paused at 09:50 PST; else
# probe1436.sh's line and exit code. Handled events are marked by the task's runs under .../t1436/probe/ (pause-<what>.seen).
R=/home/smarton/fasth3/tt-metal; D=/home/smarton/fasth3/data/t1436; P=$D/pause; PR=$D/probe
RRC=${PROBE1436_RRC:-$R/tt-project/state/runs/5225/resume1436.rc}
now=$(date +%s)
if [ -d "$P" ]; then
  st=$(cat "$P/state" 2> /dev/null)
  for f in repaused rate2.fail ledger.fail cont.fail gone; do
    [ -e "$P/$f" ] && [ ! -e "$PR/pause-$f.seen" ] && { echo "t1436: render A's pause watcher: $f ($(head -c 160 "$P/$f" | tr '\n' ' ')); see $P/events.log"; exit 0; }
  done
  if [ "$st" = paused ]; then
    [ -e "$RRC" ] && [ ! -e "$PR/pause-ended.seen" ] && { echo "t1436: the resume watcher ended (rc $(cat "$RRC")) with render A still paused"; exit 0; }
    [ "$now" -ge "$(date -u -d '2026-12-07 17:50' +%s)" ] && [ ! -e "$PR/pause-0950.seen" ] && { echo "t1436: render A is still paused at 09:50 PST or later: read $P/looks.log"; exit 0; }
    [ $(( now - $(stat -c %Y "$P/looks.log" 2> /dev/null || echo "$now") )) -gt 900 ] && [ ! -e "$PR/pause-silent.seen" ] && { echo "t1436: the resume watcher took no look in 15 minutes with render A paused"; exit 0; }
  fi
fi
exec bash "$R/tt-project/t1436/probe1436.sh"
