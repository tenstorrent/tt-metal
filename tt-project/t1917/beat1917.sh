#!/bin/bash
# tt-project/t1917/beat1917.sh: run 7630. A progress note with no model run every BEAT_EVERY seconds (100 minutes;
# the spec wants one at least every 2 hours) while task 1917 waits on the route and the CPU runs. Facts only: which
# boxes answer one `ssh <box> true`, which awaited rows are on the project host, which watchers are alive.
# Run detached (run 7644: as t1917-beat2): ttp detach t1917-beat --step none --idle-ok "posts a progress note every 100 minutes" -- bash tt-project/t1917/beat1917.sh
# It ends after BEAT_S seconds (10 h), or once /home/smarton/fasth3/private/t1917/beat.stop exists, or once every
# watcher has ended. A later run of task 1917 may stop it by the pid in its .started file. BEAT_ONCE=1: one line, not posted.
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
P=/home/smarton/fasth3/private/t1917; D=/home/smarton/fasth3/data/t1917; R=tt-project/state/runs
END=$(( $(date +%s) + ${BEAT_S:-36000} ))
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
have() { [ -s "$1" ] && echo "$2" || echo "not yet"; }
ended() {  # ended STEM TEXT [STEM of its restart job (again1917.sh, r5c2.sh)]: a 75 with a live restart job reads "not yet"
  local x=$1
  [ -e "$1.rc" ] || { echo "not yet"; return; }
  if [ "$(tr -dc 0-9 < "$1.rc")" = 75 ] && [ -n "${3:-}" ]; then [ -e "$3.rc" ] || { echo "not yet (its wait was started again)"; return; }; x=$3; fi
  echo "$2 (code $(tr -dc 0-9 < "$x.rc"))"
}
line() {
  local up="" down="" b w gone="" live=0
  for b in yyz2-d30u08 yyz2-c21u08 yyz2-d35u02 yyz2-c31u02; do
    if timeout 45 ssh -o BatchMode=yes -o ConnectTimeout=25 $b true 2> /dev/null; then up="$up $b"; else down="$down $b"; fi
  done
  for w in 7644/t1917-fw3-r3 7644/t1917-fw3-twin 7596/t1917-sheetw 7596/t1917-r5c 7581/t1917-r5-start 7630/t1917-r5d 7644/t1917-r5c2 7644/t1917-r5d2 7644/t1917-sheetw2; do
    [ -e $R/$w.rc ] && continue
    if [ -s $R/$w.started ] && [ -d /proc/$(tr -dc 0-9 < $R/$w.started) ]; then live=$(( live + 1 )); else gone="$gone ${w#*/t1917-}"; fi
  done
  :
  echo "ROWS per-forward read, progress: $(now), a timed note with no model run. Route from the project host, one ssh a box: answering:${up:- none}; not answering:${down:- none}. On the project host: lxr-fl half precision forward 4 $(have $D/r3/forward03.pt here), its sheet column $(ended $R/7596/t1917-sheetw ended $R/7644/t1917-sheetw2); ErosMax stream half-precision bar $(have $P/note-r5-half.txt posted), its feed check (job r5d) $(have $P/note-r5d.txt posted); fl243 row $(ended $R/7596/t1917-r5c "sender ended" $R/7644/t1917-r5c2); fl107 half precision forwards 2-4: $(ls $D/r4h/forward0[123].pt 2> /dev/null | wc -l) of 3 here. Each row posts by itself when its file arrives. Watchers alive: $live${gone:+; GONE with no exit code:$gone}."
}
if [ "${BEAT_ONCE:-0}" = 1 ]; then line; exit 0; fi
while :; do
  sleep ${BEAT_EVERY:-6000}
  [ -e $P/beat.stop ] && exit 0
  [ "$(date +%s)" -ge $END ] && exit 0
  X=$(line); X=${X:0:880}
  echo "$X"
  ttp note "$X" > /dev/null 2>&1
  ttp obligation progress o942 "timed progress note $(now): $(echo "$X" | cut -c60-400)" > /dev/null 2>&1
  case "$X" in *"Watchers alive: 0"*) exit 0 ;; esac  # run 7644: line runs in a subshell, so its count is read from the text (LIVE was unbound here: the job of run 7630 ended after one note)
done
